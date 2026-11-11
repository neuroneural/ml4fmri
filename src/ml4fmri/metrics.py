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
    A metric of named batch values (dataset fields and model outputs): its function, the
    names it takes, and how a pass combines it over batches and processes (its mode).

    Modes:
        "mean":   does fn(*inputs) on each batch; averaged over samples, batches and
                  processes (e.g. accuracy).
        "gather": collects inputs from all batches and processes; fn(*inputs) once on 
                  all samples (e.g. AUC).
        "sum":    for metrics built from counts, e.g. IoU from a confusion matrix. On each # TODO let's think of a different simpler example that will exemplify this mode to explain it quickly  (preferably in 2 lines max, as the modes above)
                  batch, per_batch(*inputs) counts that batch (its unnormalized confusion
                  matrix); the counts are added up over batches and processes, and fn(total
                  counts) runs once per pass, as numpy. Exact like "gather", while keeping
                  only the counts, not the outputs.
    fn returns a number, logged as `<set>_<name>`, or a dict of numbers, logged as
    `<set>_<key>` ("gather" and "sum" modes # TODO only in these modes? what if we want to return a couple of values for mean? hust asking how it works, maybe it's a good thing to make them equal). `inputs` default to the names of fn's required
    arguments (per_batch's in "sum" mode).

    Example: Metric(miou, mode="sum", per_batch=confusion), with confusion(logits, mask)
    returning a [classes, classes] tensor of pixel counts and miou(counts) a number.

    A Meter keeps the running values of metrics over a pass.
    """

    def __init__(self, fn, inputs=None, mode="mean", per_batch=None):
        if mode not in ("mean", "gather", "sum"):
            raise ValueError(f"mode must be 'mean', 'gather' or 'sum', got {mode!r}")
        if (mode == "sum") != (per_batch is not None):
            raise ValueError("per_batch goes with mode='sum', and only with it")
        self.fn, self.mode, self.per_batch = fn, mode, per_batch
        self.inputs = list(inputs) if inputs is not None else arg_names(per_batch or fn)


class Meter:
    """
    Data structure for keeping track of metrics and loss over a dataloader pass.
    It collects and manages running values for the metrics and the loss, kept in two ways:
        - added up over batches and processes, like the loss and "mean" values times batch size,
          and "sum" counts (loss_sums, metric_sums);
        - collected as rows: the fields "gather" metrics take, the `collect` names and
          "index" (row_fields). # TODO this explanation will need a bit of clarification too once I understand modes and how we'll handle loss
    A pass on a dataloader calls reset(), update(batch, loss_values) for each batch, sync(accelerator), then
    compute(). After sync(), `rows` holds one numpy row per sample.
    """

    def __init__(self, metrics=None, collect=()):
        self.metrics = metrics or {}
        gathered = {name for metric in self.metrics.values() if metric.mode == "gather"
                    for name in metric.inputs}
        self.row_fields = sorted({*gathered, *collect, "index"}) if gathered or collect else []
        self.reset()

    def reset(self):
        """Clear the running values, before a pass."""
        self.n_samples, self.loss_sums, self.metric_sums, self.rows = 0, {}, {}, []

    def update(self, batch, loss_values=None):
        """Add a batch of named tensors, with "index", and the loss values computed on it."""
        index = pick(batch, ["index"], needed_by="the meter")[0]
        self.n_samples += len(index)

        # add up the loss and "mean" values, weighted by batch size, and "sum" counts
        for key, value in (loss_values or {}).items():
            self.loss_sums[key] = self.loss_sums.get(key, 0) + value.float() * len(index)
        for name, metric in self.metrics.items():
            if metric.mode == "gather":
                continue
            inputs = pick(batch, metric.inputs, needed_by=f"metric {name}")
            if metric.mode == "mean":
                value = torch.as_tensor(metric.fn(*inputs), dtype=torch.float32)
                value = value.to(index.device) * len(index)
            else:
                value = metric.per_batch(*inputs)
            self.metric_sums[name] = self.metric_sums.get(name, 0) + value

        # collect the fields to gather
        if self.row_fields:
            values = pick(batch, self.row_fields, needed_by="a gather metric (or predict's keep)")
            self.rows.append(dict(zip(self.row_fields, values)))

    def sync(self, accelerator=None):
        """Combine the running values over processes (given an accelerator); rows become numpy."""
        if accelerator is not None:
            n_samples = torch.tensor(float(self.n_samples), device=accelerator.device)
            n_samples, self.loss_sums, self.metric_sums = accelerator.reduce(
                [n_samples, self.loss_sums, self.metric_sums], "sum"
            )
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
        """Return the scores: the loss values and "mean" metrics per sample, the others by fn."""
        scores = {key: (total / self.n_samples).item() for key, total in self.loss_sums.items()}
        for name, metric in self.metrics.items():
            if metric.mode == "mean":
                value = (self.metric_sums[name] / self.n_samples).item()
            elif metric.mode == "sum":
                value = metric.fn(self.metric_sums[name].cpu().numpy())
            else:
                value = metric.fn(*[self.rows[key] for key in metric.inputs])

            # numbers go by the metric's name, dicts by their keys
            for key, v in (value.items() if isinstance(value, dict) else [(name, value)]):
                if key in scores:
                    raise ValueError(f"metric name {key!r} is used twice")
                scores[key] = v
        return scores


def compute_clf_metrics(y_prob, y_pred, y_true, compute_auc=True, compute_confusion=True): #TODO I renamed this function to clf specific. is it a good idea for later (when we add more regression and other problems) or not? update it elsewhere in code?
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
    """Compute metrics from logits ("gather" mode in the Trainer): softmax, then compute_metrics."""
    probs = softmax(np.asarray(logits, dtype=np.float64), axis=1)
    return compute_metrics(probs, probs.argmax(1), label, compute_confusion=confusion)


def from_predictions(predictions, by=("model", "fold", "selection"), confusion=False):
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
        metrics = compute_metrics(probs, probs.argmax(1), y_true, compute_confusion=confusion)
        rows.append({**dict(zip(by, key)), **metrics})
    return pd.DataFrame(rows)
