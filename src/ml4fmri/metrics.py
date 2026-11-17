"""
Metric, the Trainer's spec for metrics; classification metrics on predicted probabilities and
on logits; metrics recomputed from saved predictions.
"""

import re

import numpy as np
import pandas as pd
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
        - both ("sum"): per_batch_fn returns values to add up, e.g. [squared error sum,
          count]; added up over batches and processes, then per_set_fn(totals), e.g. RMSE.
    The logged value comes from per_set_fn or per_batch_fn: it can be a number,
    logged as `<set>_<metricName>`, or a dict of numbers, logged as `<set>_<key>`. 
    `inputs`default to the names of the first function's required arguments.

    Examples (inputs are batch fields and model outputs, by argument name):
        - accuracy, averaged over samples:
              Metric(per_batch_fn=lambda logits, label: (logits.argmax(1) == label).float().mean())
        - correct predictions, counted over the set (the same values, summed):
              Metric(per_batch_fn=lambda logits, label: (logits.argmax(1) == label).sum(), per_set_fn=int)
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

    def __init__(self, *, per_batch_fn=None, per_set_fn=None, inputs=None):
        if per_batch_fn is None and per_set_fn is None:
            raise ValueError("a Metric needs per_batch_fn, per_set_fn or both")
        self.per_batch_fn, self.per_set_fn = per_batch_fn, per_set_fn
        self.inputs = list(inputs) if inputs is not None else arg_names(per_batch_fn or per_set_fn) # TODO when do we want to pass inputs in the args?


class Meter:
    """
    Command center for keeping track of metrics over a dataloader pass (the trainer adds the
    loss as one of them). It keeps their running values in two ways:
        - added up over batches and processes (metric_sums): per_batch_fn results, times
          batch size when per_batch_fn is alone (to be averaged);
        - collected as rows (row_fields): the fields that per_set_fn takes when it is alone,
          the `collect` names (extra fields to return, as predict() does) and "index".
    A pass on a dataloader calls reset(), update(batch) for each batch, sync(accelerator),
    then compute(). After sync(), `rows` holds one numpy row per sample.
    """

    def __init__(self, metrics=None, collect=()):
        self.metrics = metrics or {}
        gathered = {name for metric in self.metrics.values() if metric.per_batch_fn is None
                    for name in metric.inputs}
        self.row_fields = sorted({*gathered, *collect, "index"}) if gathered or collect else [] # TODO self.row_fields and self.rows need a better name, it's not clear what it is. 
        self.reset()

    def reset(self):
        """Clear the running values, before a pass."""
        self.n_samples, self.metric_sums, self.rows = 0, {}, []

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
            if metric.per_set_fn is not None:  # values to add up as they are, e.g. counts
                self.metric_sums[name] = self.metric_sums.get(name, 0) + value # TODO what if value is a tuple or a dict, can it happen? does it need special handling here?
                continue

            # a batch mean is a number, or a dict of numbers averaged one by one
            sums = self.metric_sums.setdefault(name, {})
            for key, number in (value.items() if isinstance(value, dict) else [(name, value)]):
                number = torch.as_tensor(number, dtype=torch.float32, device=index.device)
                sums[key] = sums.get(key, 0) + number * len(index)

        # collect the fields to gather
        if self.row_fields:
            values = pick(batch, self.row_fields, needed_by="a gather metric (or predict's keep)")
            self.rows.append(dict(zip(self.row_fields, values)))

    def sync(self, accelerator=None):
        """Combine the running values over processes (given an accelerator); rows become numpy."""
        if accelerator is not None:
            n_samples = torch.tensor(float(self.n_samples), device=accelerator.device)
            n_samples, self.metric_sums = accelerator.reduce([n_samples, self.metric_sums], "sum")
            self.n_samples = n_samples.item()
        if not self.rows:
            return

        # gather rows from all processes; gathering needs equal sizes, so each pads with index -1
        rows = concatenate(self.rows)
        if accelerator is not None:
            rows = accelerator.gather(accelerator.pad_across_processes(rows, pad_index=-1))

        # keep one row per sample, dropping padding and repeated samples
        index = rows["index"].cpu().numpy()
        _, first_rows = np.unique(index, return_index=True)
        first_rows = first_rows[index[first_rows] >= 0]
        self.rows = recursively_apply(lambda t: t.cpu().numpy()[first_rows], rows)

    def compute(self):
        """Return the scores: averaged metrics per sample, the others by per_set_fn."""
        scores = {}
        for name, metric in self.metrics.items():
            if metric.per_batch_fn is None:  # on all collected samples
                value = metric.per_set_fn(*[self.rows[key] for key in metric.inputs])
            elif metric.per_set_fn is None:  # batch means, averaged per sample
                sums = self.metric_sums[name]
                value = {key: (total / self.n_samples).item() for key, total in sums.items()}
            else:  # on the added-up values
                value = metric.per_set_fn(self.metric_sums[name].cpu().numpy())

            # numbers go by the metric's name, dicts by their keys
            for key, v in (value.items() if isinstance(value, dict) else [(name, value)]):
                if key in scores:
                    raise ValueError(f"metric name {key!r} is used twice")
                scores[key] = v
        return scores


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


def output_table(values): # TODO make this name actionable (tabulate_something?)
    """
    Tabulate predicted values, a row per sample: a column per value, or per entry of a value
    with several (e.g. logits_0, logits_1); "index" is left out. `values` is what
    Trainer.predict returns: numpy arrays of the model's outputs and of the batch fields its
    loss and metrics take, e.g. {"logits", "label", "index"}.
    """
    columns = {}
    for name, value in values.items():
        if name == "index":
            continue
        value = np.asarray(value).reshape(len(value), -1)
        if value.shape[1] == 1:
            columns[name] = value[:, 0]
        else:
            columns.update({f"{name}_{i}": value[:, i] for i in range(value.shape[1])})
    return pd.DataFrame(columns)


def from_predictions(predictions, by=("model", "fold", "selection"), confusion=False): # TODO what is using this, do we need it?
    """
    Recompute metrics per group from predictions (a DataFrame or a CSV path, e.g.
    cvbench_predictions.csv), using their y_true and p_* columns.
    """
    df = predictions if isinstance(predictions, pd.DataFrame) else pd.read_csv(predictions)
    p_cols = [c for c in df.columns if re.fullmatch(r"p_\d+", c)]
    rows = []
    for key, group in df.groupby(list(by)):
        probs = group[p_cols].to_numpy()
        y_true = group["y_true"].to_numpy()
        metrics = compute_classification_metrics(
            probs, probs.argmax(1), y_true, compute_confusion=confusion
        )
        rows.append({**dict(zip(by, key)), **metrics})
    return pd.DataFrame(rows)


# the metric names an experiment config uses in experiment.metrics (several stack)
METRICS = {"classification": Metric(per_set_fn=classification)}
