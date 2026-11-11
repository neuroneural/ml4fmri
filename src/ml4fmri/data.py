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


def make_loader(fields, batch_size=64, shuffle=False, ids=None): # TODO explain what and where uses make_loader. will this seamlessly work with mongo datasets? because they pull batches from mongoDB, they use a speciall batch sampler that pulls multiple indices at once to save on networking. will it slot in here?
    """
    Build a DataLoader of named batches, {name: tensor}, from same-length arrays.
        - fields: {name: array}, one row per sample, e.g. {"timeseries": ..., "label": ...};
        - ids: the samples' ids, of any type, e.g. subject codes; default: their positions;
        - batch_size, shuffle: as in DataLoader.
    Batches also carry "index", each sample's position in the dataset, which the trainer
    uses to count, de-duplicate and order samples; dataset.ids[index] gives their ids.
    """
    if "index" in fields:
        raise ValueError("make_loader adds 'index' itself; pass the samples' ids as ids=")
    tensors = {}
    for name, x in fields.items():
        x = torch.as_tensor(np.asarray(x))
        tensors[name] = x.float() if x.is_floating_point() else x.long()

    # positions go into batches; the ids, of any type, stay with the dataset
    n_samples = len(next(iter(tensors.values())))
    dataset = StackDataset(**tensors, index=torch.arange(n_samples))
    dataset.ids = np.arange(n_samples) if ids is None else np.asarray(ids)
    if len(dataset.ids) != n_samples:
        raise ValueError(f"{len(dataset.ids)} ids for {n_samples} samples")
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
