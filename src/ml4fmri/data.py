"""
Model inputs from fMRI time series [batch, time, features] by name: "timeseries" (z-scored)
and "fnc" (functional connectivity matrices), and loaders of named batches for the Trainer.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, StackDataset

from .utils import pick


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


def make_inputs(data, names): # TODO what uses this function, cvbench and its models? I think it can be moved to cvbench in this case
    """Build model inputs by name (the fields a model's forward takes), as {name: array}."""
    builders = {"timeseries": zscore, "fnc": corrcoef}
    unknown = [name for name in names if name not in builders]
    if unknown:
        raise ValueError(f"unknown inputs {unknown}; available: {list(builders)}")
    return {name: builders[name](data) for name in names}


def make_loader(fields, batch_size=64, shuffle=False, ids=None):
    """
    Build a DataLoader of named batches, {name: tensor}, from same-length arrays.
        - fields: {name: array}, one row per sample, e.g. {"timeseries": ..., "label": ...};
        - ids: the samples' ids, of any type, e.g. subject codes; default: their positions;
        - batch_size, shuffle: as in DataLoader.
    Batches also carry "index", each sample's position in the dataset, which the trainer
    uses to count, de-duplicate and order samples; dataset.ids[index] gives their ids.
    
    This is not the only possible dataloader design: the Trainer takes any
    loader of dict batches with "index", e.g. from MongoDB with its batchsampler.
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


class ArrayDataset:
    """
    Samples held in memory as named arrays, one row per sample, as an Experiment reads them:
        - variable(name): one variable's values, e.g. labels or sites for the splits;
        - loader_for(sample_indices, batch_size, shuffle, fields): a loader over those samples
          whose batches hold the named fields and "index" (make_loader).
    Arrays pickle, so the dataset can travel to worker processes with its experiment.
    """

    def __init__(self, **variables):
        self.variables = {name: np.asarray(values) for name, values in variables.items()}
        lengths = {name: len(values) for name, values in self.variables.items()}
        if len(set(lengths.values())) > 1:
            raise ValueError(f"variables of different lengths: {lengths}")

    def __len__(self):
        return len(next(iter(self.variables.values())))

    def variable(self, name):
        """Return one variable's values, a row per sample."""
        return pick(self.variables, [name], needed_by="the experiment")[0]

    def loader_for(self, sample_indices, batch_size, shuffle=False, fields=None):
        """Build a loader over some samples, with the named fields (default: all)."""
        names = list(self.variables) if fields is None else list(fields)
        arrays = pick(self.variables, names, needed_by="the batches")
        batch_fields = {name: array[sample_indices] for name, array in zip(names, arrays)}
        return make_loader(batch_fields, batch_size, shuffle, ids=sample_indices)
