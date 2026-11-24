"""
Losses an Experiment can name in loss.name (the LOSSES registry), besides the default, each
model's criterion. A loss takes batch fields and model outputs by argument name, e.g.
loss(logits, label), returns one tensor, and gets its keyword arguments from loss.params.
"""

import torch
import torch.nn.functional as F


def cross_entropy(logits, label, weight=None, label_smoothing=0.0):
    """
    Compute cross-entropy with torch's options, set in loss.params:
        - weight: one weight per class, e.g. [1.0, 3.0] to count class 1 three times; sklearn's
          "balanced" weights are n_samples / (n_classes * class_counts) of the training labels;
        - label_smoothing: e.g. 0.1.
    """
    if weight is not None:
        weight = torch.as_tensor(weight, dtype=logits.dtype, device=logits.device)
    return F.cross_entropy(logits, label, weight=weight, label_smoothing=label_smoothing)


def balanced_cross_entropy(logits, label):
    """
    Compute cross-entropy averaged within each class of the batch, then over its classes, so
    every class weighs the same, as in balanced accuracy; noisy when a class has few samples
    in a batch.
    """
    losses = F.cross_entropy(logits, label, reduction="none")
    _, inverse, counts = label.unique(return_inverse=True, return_counts=True)
    return (losses / counts[inverse]).sum() / len(counts)


LOSSES = {"cross_entropy": cross_entropy, "balanced_cross_entropy": balanced_cross_entropy}
