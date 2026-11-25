"""Splits: make_splits and check_splits, and the datasets that hold them (data.Dataset)."""
import numpy as np
import pytest
from torch.utils.data import DataLoader

from ml4fmri.data import ArrayDataset, Dataset
from ml4fmri.splits import check_splits, make_splits


def test_make_splits_groups_and_strata():
    rng = np.random.default_rng(0)
    labels, sites = rng.integers(0, 2, 120), rng.integers(0, 4, 120)

    # leave one site out: each test part is one whole site
    splits = make_splits(labels, groups=sites, n_folds=None)
    assert len(splits) == 4 and all(len(set(sites[split["test"]])) == 1 for split in splits)

    # the test site stays out of train and valid, and each split covers every sample once
    for split in splits:
        rest = np.concatenate([split["train"], split["valid"]])
        assert not set(sites[split["test"]]) & set(sites[rest])
        assert sorted(np.concatenate(list(split.values()))) == list(range(120))

    # groups with a fold count raise: grouped k-fold comes as ready splits
    with pytest.raises(ValueError, match="n_folds must be None"):
        make_splits(labels, groups=sites, n_folds=2)

    # label and site rows: one stratum each; ready splits are checked
    assert len(make_splits(np.stack([labels, sites], axis=1), n_folds=3)) == 3
    with pytest.raises(ValueError, match="distinct sample indices"):
        check_splits([{"train": [0, 1], "valid": [1], "test": [2]}], 120)


def test_make_splits_within_some_samples():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 60)
    within = np.sort(rng.choice(60, 40, replace=False))
    for split in make_splits(labels, within=within, n_folds=4):
        assert sorted(np.concatenate(list(split.values()))) == within.tolist()


class Sized(Dataset):
    """A Dataset whose parts are sizes; its loaders count them."""

    def __init__(self):
        self.splits = [{"train": 8, "valid": 3, "test": 5}]

    def loader_for(self, spec, batch_size, shuffle=False, fields=None):
        return DataLoader(range(spec), batch_size=batch_size)


def test_datasets_copy_and_report_their_splits():
    assert Sized().report().to_dict("records") == [{"train": 8, "valid": 3, "test": 5}]

    # an ArrayDataset checks new splits; its copy shares the arrays
    labels = np.arange(30) % 2
    dataset = ArrayDataset(make_splits(labels, n_folds=3), label=labels)
    copy = dataset.with_splits(make_splits(labels, n_folds=2))
    assert len(copy.splits) == 2 and len(dataset.splits) == 3 and copy.arrays is dataset.arrays
    with pytest.raises(ValueError, match="distinct sample indices"):
        dataset.with_splits([{"train": [0, 1], "valid": [1], "test": [2]}])

    # its sample ids name the samples its loaders yield
    named = ArrayDataset(make_splits(labels, n_folds=3), sample_ids=[f"s{i}" for i in range(30)],
                         label=labels)
    assert list(named.loader_for([4, 2], batch_size=2).dataset.ids) == ["s4", "s2"]
