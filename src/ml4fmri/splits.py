"""
Folds for cross-validation: sample indices for each fold's train, valid and test parts.
    - make_splits: stratified folds, or one group left out per fold;
    - check_splits: check that ready folds have the three parts, without overlaps.
"""

import numpy as np
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, StratifiedShuffleSplit


def make_splits(strata, *, groups=None, n_folds=10, val_ratio=0.2, cv_seed=42, val_seed=42):
    """
    Split samples into folds, each a dict of sample indices: "test", and "train"/"valid"
    carved from the rest of the fold.
        - strata: what every part keeps in proportion, one value per sample: labels, binned
          regression targets, or rows of several variables (e.g. label and site), each
          distinct row a stratum;
        - groups: what to keep whole, one value per sample (e.g. site): each fold then tests
          one group (leave one group out), with n_folds=None; for folds of several whole
          groups, pass ready splits instead;
        - val_ratio: the share of the rest that goes to valid, stratified by sample.
    """
    strata = np.asarray(strata)
    if strata.ndim > 1:  # several variables: one stratum per distinct row
        strata = np.unique(strata, axis=0, return_inverse=True)[1].ravel()
    samples = np.arange(len(strata))

    # test parts: stratified folds, or one group each
    if groups is None:
        fold_splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=cv_seed)
    elif n_folds is None:
        fold_splitter = LeaveOneGroupOut()
    else:
        raise ValueError(
            "groups leave one group out per fold, so n_folds must be None (null); for folds "
            "of several whole groups, pass ready splits"
        )
    valid_splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=val_ratio, random_state=val_seed
    )

    splits = []
    for rest, test in fold_splitter.split(samples, strata, groups):
        train, valid = next(valid_splitter.split(rest, strata[rest]))
        splits.append({"train": rest[train], "valid": rest[valid], "test": test})
    return splits


def check_splits(splits, n_samples): # TODO what uses this function, do we need it here? train/val/test sounds like something relevant to the experiment class
    """Check ready splits: train, valid and test parts of distinct sample indices in range."""
    for k, split in enumerate(splits):
        missing = {"train", "valid", "test"} - set(split)
        if missing:
            raise ValueError(f"split {k} has no {sorted(missing)} part")
        parts = [np.asarray(split[part]) for part in ("train", "valid", "test")]
        indices = np.concatenate(parts)
        in_range = indices.min() >= 0 and indices.max() < n_samples
        if len(np.unique(indices)) < len(indices) or not in_range:
            raise ValueError(
                f"split {k}: its parts must hold distinct sample indices below {n_samples}"
            )
