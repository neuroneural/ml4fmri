"""
Metric, the Trainer's spec for metrics, and Meter, which keeps their running values over a
pass; classification metrics on predicted probabilities and on logits; merge_metrics, which
joins the metric dicts of an experiment, its dataset and its model.
"""

import warnings

import numpy as np
import torch
from accelerate.utils import concatenate, recursively_apply
from scipy.special import softmax
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    roc_auc_score, confusion_matrix,
)

from .utils import arg_names, pick


class Metric:
    """
    A metric computed from named batch values (dataset fields and model outputs).
    It's computed by one or two functions; which ones it has decides how a pass combines it:
        - per_batch_fn only ("mean"): returns a batch average, e.g. accuracy; averaged over
          all samples, batches and processes.
        - per_set_fn only ("gather"): runs once on all samples, collected from every batch
          and process, e.g. AUC.
        - both ("sum"): per_batch_fn returns values to add up: numbers or tensors, or a
          tuple or dict of them, e.g. (hits, count); added up over batches and processes,
          then per_set_fn(totals), the totals in the same shape, as numpy, e.g. hits / count.
    The logged value comes from per_set_fn or per_batch_fn: it can be a number,
    logged as `<set>_<metricName>`, or a dict of numbers, logged as `<set>_<key>`. 
    Its inputs are its first function's required arguments, by name; for a function with
    other argument names, pass a lambda that names the batch values instead.

    Examples (inputs are batch fields and model outputs, by argument name):
        - accuracy, averaged over samples:
              Metric(per_batch_fn=lambda logits, label: (logits.argmax(1) == label).float().mean())
        - correct predictions, counted over the set (the same values, summed):
              Metric(per_batch_fn=lambda logits, label: (logits.argmax(1) == label).sum(), per_set_fn=int)
        - another way to compute accuracy by adding up over batches (a tuple works too):
              Metric(per_batch_fn=lambda logits, label: {
                  "hits": (logits.argmax(1) == label).sum(), "count": len(label)},
                  per_set_fn=lambda totals: totals["hits"] / totals["count"])
        - AUC, on all samples at once (as numpy arrays):
              Metric(per_set_fn=lambda logits, label: roc_auc_score(
                  label, softmax(logits, axis=1)[:, 1]))
        - RMSE, from squared errors and counts added up over batches:
              Metric(per_batch_fn=lambda prediction, target: torch.stack(
                  [((prediction - target) ** 2).sum(), target.new_tensor(target.numel())]),
                  per_set_fn=lambda totals: (totals[0] / totals[1]) ** 0.5)
        - several scores at once, as a dict logged by its keys (<set>_accuracy, <set>_auc,
          <set>_f1_macro, ...), on all samples like AUC:
              Metric(per_set_fn=classification)

    A Meter class below keeps the names and running values of metrics over a pass.
    """

    def __init__(self, *, per_batch_fn=None, per_set_fn=None):
        if per_batch_fn is None and per_set_fn is None:
            raise ValueError("a Metric needs per_batch_fn, per_set_fn or both")
        self.per_batch_fn, self.per_set_fn = per_batch_fn, per_set_fn
        self.inputs = arg_names(per_batch_fn or per_set_fn)


class Meter:
    """
    Command center for keeping track of metrics over a dataloader pass (the trainer adds the
    loss as one of them). It keeps their running values in two ways:
        - added up over batches and processes (metric_sums): per_batch_fn results, times
          batch size when per_batch_fn is alone (to be averaged);
        - kept per sample (sample_fields): the fields that per_set_fn takes when it is
          alone, the `collect` names (extra fields to return, as predict() does) and "index".
    A pass on a dataloader calls reset(), update(batch) for each batch, sync(accelerator),
    then compute(). sample_values holds the kept fields needed for the final compute.
    """

    def __init__(self, metrics=None, collect=()):
        self.metrics = metrics or {}
        gathered = {name for metric in self.metrics.values() if metric.per_batch_fn is None
                    for name in metric.inputs}
        self.sample_fields = (
            sorted({*gathered, *collect, "index"}) if gathered or collect else []
        )
        self.reset()

    def reset(self):
        """Clear the running values, before a pass."""
        self.n_samples, self.metric_sums, self.sample_values = 0, {}, []

    @torch.no_grad()  # metrics may read the weights, e.g. an L1 term; no graph to keep
    def update(self, batch):
        """Process metrics for a batch of tensors, adding them to the running values."""
        index = pick(batch, ["index"], needed_by="the meter")[0]
        self.n_samples += len(index)

        # add up per_batch_fn values; alone, they are batch means, weighted by batch size
        for name, metric in self.metrics.items():
            if metric.per_batch_fn is None:  # per_set_fn alone: its fields are collected below
                continue
            inputs = pick(batch, metric.inputs, needed_by=f"metric {name}")
            value = metric.per_batch_fn(*inputs)
            if metric.per_set_fn is not None:  # values to add up, e.g. (hits, count)
                running = self.metric_sums.get(name)
                self.metric_sums[name] = _add_up(running, value, index.device)
                continue

            # a batch mean is a number, or a dict of numbers averaged one by one
            sums = self.metric_sums.setdefault(name, {})
            for key, number in (value.items() if isinstance(value, dict) else [(name, value)]):
                number = torch.as_tensor(number, dtype=torch.float32, device=index.device)
                sums[key] = sums.get(key, 0) + number * len(index)

        # keep the fields to gather, per sample
        if self.sample_fields:
            values = pick(batch, self.sample_fields,
                          needed_by="a gather metric (or predict's keep)")
            self.sample_values.append(dict(zip(self.sample_fields, values)))

    def sync(self, accelerator=None):
        """Combine the running values over processes (given an accelerator); kept values become numpy."""
        if accelerator is not None:
            n_samples = torch.tensor(float(self.n_samples), device=accelerator.device)
            n_samples, self.metric_sums = accelerator.reduce([n_samples, self.metric_sums], "sum")
            self.n_samples = n_samples.item()
        if not self.sample_values:
            return

        # gather the kept values from all processes; gathering needs equal sizes, so each
        # pads with index -1
        values = concatenate(self.sample_values)
        if accelerator is not None:
            values = accelerator.gather(accelerator.pad_across_processes(values, pad_index=-1))

        # keep one row per sample, dropping padding and repeated samples
        index = values["index"].cpu().numpy()
        _, first_rows = np.unique(index, return_index=True)
        first_rows = first_rows[index[first_rows] >= 0]
        self.sample_values = recursively_apply(lambda t: t.cpu().numpy()[first_rows], values)

    def compute(self):
        """Return the scores: averaged metrics per sample, the others by per_set_fn."""
        scores = {}
        for name, metric in self.metrics.items():
            if metric.per_batch_fn is None:  # on all kept samples
                value = metric.per_set_fn(*[self.sample_values[key] for key in metric.inputs])
            elif metric.per_set_fn is None:  # batch means, averaged per sample
                sums = self.metric_sums[name]
                value = {key: (total / self.n_samples).item() for key, total in sums.items()}
            else:  # on the added-up values, as numpy in the shape per_batch_fn gave them
                totals = recursively_apply(lambda t: t.cpu().numpy(), self.metric_sums[name])
                value = metric.per_set_fn(totals)

            # numbers go by the metric's name, dicts by their keys
            for key, v in (value.items() if isinstance(value, dict) else [(name, value)]):
                if key in scores:
                    raise ValueError(f"metric name {key!r} is used twice")
                scores[key] = v
        return scores


def _add_up(total, value, device):
    """Add a batch's values to the total: numbers or tensors, or tuples or dicts of them."""
    if isinstance(value, dict):
        return {key: _add_up(None if total is None else total[key], item, device)
                for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return tuple(_add_up(None if total is None else total[i], item, device)
                     for i, item in enumerate(value))
    value = torch.as_tensor(value, device=device)
    return value if total is None else total + value


def compute_classification_metrics(
    y_prob, y_pred, y_true, compute_auc=True, compute_confusion=True
):
    """
    Compute accuracy, balanced accuracy, AUC (one-vs-rest macro for multiclass), macro F1,
    and optionally confusion counts.

    y_prob : array (N, C), y_pred : array (N,), y_true : array (N,)
    """
    log = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }
    if compute_auc:
        try:
            if y_prob.shape[1] == 2:
                log["auc"] = roc_auc_score(y_true, y_prob[:, 1])
            else:
                log["auc"] = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
        except ValueError:  # a single class present
            log["auc"] = float("nan")
    log["f1_macro"] = f1_score(y_true, y_pred, average="macro")

    if compute_confusion:
        log.update(confusion_counts(y_pred, y_true, n_classes=y_prob.shape[1]))
    return log


def confusion_counts(y_pred, y_true, n_classes):
    """
    Flatten the confusion matrix into counts; for binary tasks with class 1 positive:
        cm_true0_pred0 = TN    cm_true0_pred1 = FP
        cm_true1_pred0 = FN    cm_true1_pred1 = TP
    """
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    return {
        f"cm_true{i}_pred{j}": int(cm[i, j])
        for i in range(n_classes)
        for j in range(n_classes)
    }


def classification(logits, label, confusion=False):
    """Compute classification metrics from logits (softmax first), e.g. in "gather" mode."""
    probs = softmax(np.asarray(logits, dtype=np.float64), axis=1)
    return compute_classification_metrics(
        probs, probs.argmax(1), label, compute_confusion=confusion
    )


def merge_metrics(metrics, more, source):
    """
    Return the metrics plus those `source` adds (the dataset's or a model's). A name used
    twice raises an error, or only warns when both metrics use the same functions.
    """
    merged = dict(metrics)
    for name, metric in more.items():
        taken = merged.get(name)
        if taken is None:
            merged[name] = metric
        elif (taken.per_batch_fn, taken.per_set_fn) == (metric.per_batch_fn, metric.per_set_fn):
            warnings.warn(f"{source} defines the metric {name!r} again, with the same "
                          "functions; it is scored once")
        else:
            raise ValueError(f"{source} defines a metric {name!r} that is already defined "
                             "differently; rename one of them")
    return merged


# the metric names an experiment config uses in experiment.metrics (several stack)
METRICS = {"classification": Metric(per_set_fn=classification)}
