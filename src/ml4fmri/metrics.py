"""
Classification metrics on predicted probabilities, the Trainer's metric on logits,
and metrics recomputed from saved predictions.
"""

import re

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    roc_auc_score, confusion_matrix,
)


def compute_metrics(y_prob, y_pred, y_true, compute_auc=True, compute_confusion=True):
    """
    Accuracy, balanced accuracy, AUC (one-vs-rest macro for multiclass), macro F1,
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
    Confusion matrix as flat counts; for binary tasks with class 1 positive:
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
    """Trainer metric ("gather" mode): softmax over raw logits, then compute_metrics."""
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
