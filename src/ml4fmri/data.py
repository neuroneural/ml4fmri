"""
Data for the Trainer and the Experiment:
    - make_loader: a DataLoader of named batches from arrays, for the Trainer;
    - Dataset: an optional base for an Experiment's datasets, with with_splits() and report();
    - ArrayDataset: arrays in memory, with the splits an Experiment runs on.
"""

import copy

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, StackDataset

from .splits import check_splits
from .utils import pick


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


class Dataset:
    """
    An optional base for the datasets an Experiment runs on; any object with splits and
    loader_for works as well. A subclass sets:
        - splits: a list of {part: spec}, one per run, with parts train, valid and test*;
        - loader_for(spec, batch_size, shuffle, fields): the DataLoader for one part, of dict
          batches with those fields and "index";
        - metrics (optional): {name: Metric} that score every model run on it.
    It adds with_splits(), a copy with other splits, and report(), the size of every part.
    """

    metrics = {}

    def with_splits(self, splits):
        """Return a copy of the dataset with other splits, e.g. inner folds for nested CV."""
        dataset = copy.copy(self)
        dataset.splits = splits
        return dataset

    def report(self):
        """Return a table of the number of samples in each part, a row per split."""
        sizes = [{part: self.size(spec) for part, spec in split.items()} for split in self.splits]
        return pd.DataFrame(sizes).rename_axis("split")

    def size(self, spec):
        """Return the number of samples in one part, from its loader; subclasses may count faster."""
        return len(self.loader_for(spec, batch_size=1).dataset)


class ArrayDataset(Dataset):
    """
    Samples held in memory as named arrays, one row per sample, with the splits an Experiment
    runs on:
        - splits: a list of {part: sample indices}, e.g. from splits.make_splits; checked
          for missing parts and overlaps;
        - loader_for(sample_indices, batch_size, shuffle, fields): a loader over those samples
          whose batches hold the named fields and "index" (make_loader);
        - metrics (optional): {name: Metric} that score every model run on it;
        - sample_ids (optional): the samples' ids, e.g. subject codes, which name them in
          predictions.csv; default: their positions.
    Arrays pickle, so the dataset can travel to worker processes with its experiment.
    """

    def __init__(self, splits, metrics=None, sample_ids=None, **arrays):
        self.arrays = {name: np.asarray(values) for name, values in arrays.items()}
        lengths = {name: len(values) for name, values in self.arrays.items()}
        if len(set(lengths.values())) > 1:
            raise ValueError(f"arrays of different lengths: {lengths}")
        check_splits(splits, len(self))
        self.splits = splits
        self.metrics = metrics or {}

        # the samples' ids: one per row and unique, so predictions name each sample once
        self.sample_ids = np.arange(len(self)) if sample_ids is None else np.asarray(sample_ids)
        if len(self.sample_ids) != len(self):
            raise ValueError(f"sample_ids has {len(self.sample_ids)} entries for "
                             f"{len(self)} samples")
        if len(np.unique(self.sample_ids)) != len(self):
            raise ValueError("sample_ids must be unique; duplicates would make predictions "
                             "ambiguous")

    def __len__(self):
        return len(next(iter(self.arrays.values())))

    def with_splits(self, splits):
        """Return a copy with other splits, checked as in __init__; the arrays are shared."""
        check_splits(splits, len(self))
        return super().with_splits(splits)

    def size(self, sample_indices):
        """Return the number of samples in one part."""
        return len(sample_indices)

    def loader_for(self, sample_indices, batch_size, shuffle=False, fields=None):
        """Build a loader over some samples, with the named fields (default: all)."""
        names = list(self.arrays) if fields is None else list(fields)
        arrays = pick(self.arrays, names, needed_by="the loader")
        batch_fields = {name: array[sample_indices] for name, array in zip(names, arrays)}
        return make_loader(batch_fields, batch_size, shuffle, ids=self.sample_ids[sample_indices])
