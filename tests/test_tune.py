"""tune: the search space, its sampling and budgets, and tuning an Experiment's folds."""
import json

import numpy as np
import pandas as pd
import pytest

from ml4fmri.data import ArrayDataset
from ml4fmri.experiment import Experiment
from ml4fmri.splits import make_splits
from ml4fmri.tune import _budgets, _parse, _sample, load_config, tune

SPACE = {
    "model.params.hidden_size": {"type": "int", "range": [8, 128], "scale": "log"},
    "model.params.dropout": {"type": "float", "range": [0.0, 0.6], "step": 0.1},
    "optimizer.params.lr": {"type": "float", "range": ["1e-4", "3e-2"], "scale": "log"},
    "scheduler.name": {"type": "choice", "values": [None, "onecycle"]},  # None: no schedule
    "scheduler.params.pct_start": {"type": "float", "range": [0.1, 0.5],
                                   "when": {"scheduler.name": "onecycle"}},
}


def experiment(toy_data, n_folds=3):
    """A small meanMLP experiment on the toy data, whose folds tune runs on."""
    X, y = toy_data
    config = {
        "model": {"name": "meanMLP", "params": {"input_size": X.shape[2], "output_size": 2}},
        "experiment": {"epochs": 2, "patience": 2, "batch_size": 8,
                       "metrics": ["classification"]},
    }
    return Experiment(config, ArrayDataset(make_splits(y, n_folds=n_folds), timeseries=X, label=y))


def test_load_config(tmp_path):
    path = tmp_path / "tune.yaml"
    path.write_text("space:\n  optimizer.params.lr: {type: float, range: [1.0e-4, 1.0e-2]}\n"
                    "trials: 4\n")
    space = {"optimizer.params.lr": {"type": "float", "range": [1e-4, 1e-2]}}
    assert load_config(path) == {"space": space, "trials": 4}


def test_budgets():
    assert _budgets(5, 3) == [1, 3, 5]
    assert _budgets(10, 3) == [1, 3, 9, 10]
    assert _budgets(4, None) == [4]


def test_sampled_configs_follow_the_space():
    space = {name: _parse(name, spec) for name, spec in SPACE.items()}
    configs = _sample(space, 32, "sobol", seed=0)
    assert configs == _sample(space, 32, "sobol", seed=0)  # deterministic
    assert len({json.dumps(c, sort_keys=True) for c in configs}) == len(configs)

    for c in configs:
        hidden_size = c["model.params.hidden_size"]
        assert 8 <= hidden_size <= 128 and isinstance(hidden_size, int)
        assert c["model.params.dropout"] in [round(0.1 * k, 1) for k in range(7)]
        assert 1e-4 <= c["optimizer.params.lr"] <= 3e-2
        assert ("scheduler.params.pct_start" in c) == (c["scheduler.name"] == "onecycle")


def test_tune_end_to_end(toy_data, tmp_path):
    res = tune(experiment(toy_data), SPACE, trials=6, halving=3, select=("valid_auc", "max"),
               save_dir=tmp_path)

    # 6 configs on fold 0, the best 2 on folds 1 and 2
    folds = pd.read_csv(tmp_path / "tuning_folds.csv")
    assert len(folds) == res["trials"].shape[0] + 2 * 2
    assert set(folds["fold"]) == {0, 1, 2}

    best = json.loads((tmp_path / "best.json").read_text())
    assert best["objective"] == "test_auc" and best["best"]["folds"] == 3
    assert set(best["best"]["params"]) <= set(SPACE)
    assert all("scheduler.name" in trial["params"] for trial in best["top"])  # None kept
    assert best["one_se"]["n_params"] <= best["best"]["n_params"]
    for name in ("tune_meta.json", "tuning_log.csv", "tuning_params.png"):
        assert (tmp_path / name).exists()


def test_failed_fits_rank_last_and_params_keep_their_types(toy_data, tmp_path):
    """A fit that fails (dropout above 1) scores NaN; best.json keeps ints as ints."""
    space = {"model.params.hidden_size": SPACE["model.params.hidden_size"],
             "model.params.dropout": {"type": "float", "range": [0.0, 2.0], "step": 0.5}}
    with pytest.warns(UserWarning, match="failed on fold"):
        res = tune(experiment(toy_data), space, trials=8, halving=None,
                   objective=("test_auc", "max"), save_dir=tmp_path)
    failed = res["folds"]["error"].notna()
    assert failed.any() and res["folds"].loc[failed, "score"].isna().all()
    assert res["objective"] == "test_auc" and res["best"]["params"]["model.params.dropout"] <= 1
    assert isinstance(res["best"]["params"]["model.params.hidden_size"], int)


def test_tune_on_inner_folds(toy_data, tmp_path):
    """Nested CV: tune on folds within an outer fold's train and valid parts."""
    _, y = toy_data
    outer = experiment(toy_data)
    split = outer.dataset.splits[0]
    inner = outer.dataset.with_splits(
        make_splits(y, within=np.concatenate([split["train"], split["valid"]]), n_folds=2)
    )
    space = {"optimizer.params.lr": SPACE["optimizer.params.lr"]}
    res = tune(outer.replace(dataset=inner), space, trials=2, halving=None, save_dir=tmp_path)
    assert set(res["folds"]["fold"]) == {0, 1}


def test_optuna_sampler(toy_data, tmp_path):
    pytest.importorskip("optuna")
    res = tune(experiment(toy_data), SPACE, trials=4, halving=3, sampler="optuna",
               save_dir=tmp_path)
    assert res["best"]["folds"] == 3 and (tmp_path / "best.json").exists()
