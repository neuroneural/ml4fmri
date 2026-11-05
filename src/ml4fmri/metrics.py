"""
Metric, the Trainer's spec for metrics and the loss; classification metrics on predicted
probabilities and on logits; metrics recomputed from saved predictions.
"""

import inspect
import re

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    roc_auc_score, confusion_matrix,
)

from .utils import name_of


class Metric:
    """
    A class for metrics (or the loss) computed from named batch values: dataset fields and
    model outputs.

    Modes:
        "mean":   fn(*inputs) on each batch, as tensors; averaged over samples, batches and
                  processes (e.g. loss, accuracy).
        "gather": inputs collected from all batches and processes; fn(*inputs) once per pass,
                  on all samples as numpy (e.g. AUC).
        "sum":    for metrics built from counts, e.g. IoU from a confusion matrix. On each
                  batch, per_batch(*inputs) counts that batch (its unnormalized confusion
                  matrix); the counts are added up over batches and processes, and fn(total
                  counts) runs once per pass, as numpy. Exact like "gather", while keeping
                  only the counts, not the outputs.
    fn returns a number, logged as `<set>_<name>`, or a dict of numbers, logged as
    `<set>_<key>` ("gather" and "sum" modes).

    Example: Metric(miou, mode="sum", per_batch=confusion), with confusion(logits, mask)
    returning a [classes, classes] tensor of pixel counts and miou(counts) a number.
    """

    def __init__(self, fn, inputs=None, mode="mean", per_batch=None):
        if mode not in ("mean", "gather", "sum"):
            raise ValueError(f"mode must be 'mean', 'gather' or 'sum', got {mode!r}")
        if (mode == "sum") != (per_batch is not None):
            raise ValueError("per_batch goes with mode='sum', and only with it")
        self.fn, self.mode, self.per_batch = fn, mode, per_batch

        # default inputs: the names of fn's required arguments (per_batch's in "sum" mode)
        if inputs is None:
            kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            params = inspect.signature(per_batch or fn).parameters.values()
            inputs = [p.name for p in params if p.kind in kinds and p.default is p.empty]
        self.inputs = list(inputs)

    def describe(self):
        """Describe the metric with plain values, for config.json."""
        info = {"fn": name_of(self.fn), "inputs": self.inputs, "mode": self.mode}
        return {**info, "per_batch": name_of(self.per_batch)} if self.per_batch else info


def compute_metrics(y_prob, y_pred, y_true, compute_auc=True, compute_confusion=True):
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
