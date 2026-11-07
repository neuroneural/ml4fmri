"""
Model inputs from fMRI time series [batch, time, features] by name: "timeseries" (z-scored)
and "fnc" (functional connectivity matrices), and loaders of named batches for the Trainer.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, StackDataset


def zscore(x, axis=1, eps=1e-8):
    """Z-score along `axis` (time, for [batch, time, features])."""
    x = np.asarray(x)
    return (x - x.mean(axis, keepdims=True)) / (x.std(axis, keepdims=True) + eps)


def corrcoef(x, eps=1e-8):
    """Compute Pearson correlations between features over time: [B, T, D] -> [B, D, D]."""
    z = zscore(x, axis=1, eps=eps)
    c = np.einsum("btd,bte->bde", z, z) / z.shape[1]

    # make it exactly symmetric, with a unit diagonal
    c = 0.5 * (c + c.transpose(0, 2, 1))
    c[:, np.arange(c.shape[1]), np.arange(c.shape[1])] = 1.0
    return c


def make_inputs(data, names):
    """Build model inputs by name (the fields a model's forward takes), as {name: array}."""
    builders = {"timeseries": zscore, "fnc": corrcoef}
    unknown = [name for name in names if name not in builders]
    if unknown:
        raise ValueError(f"unknown inputs {unknown}; available: {list(builders)}")
    return {name: builders[name](data) for name in names}


def make_loader(fields, batch_size=64, shuffle=False):
    """Build a DataLoader of named batches, {name: tensor}, from same-length arrays."""
    tensors = {}
    for name, x in fields.items():
        x = torch.as_tensor(np.asarray(x))
        tensors[name] = x.float() if x.is_floating_point() else x.long()
    return DataLoader(StackDataset(**tensors), batch_size=batch_size, shuffle=shuffle)
