"""cvbench: models × folds on arrays, its results folder and its tables."""
import json
import os

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from omegaconf.errors import ConfigKeyError
from sklearn.metrics import confusion_matrix, roc_auc_score

from ml4fmri.cvbench import cvbench, make_inputs
from ml4fmri.splits import make_splits

FAST = {"experiment.epochs": 2, "experiment.patience": 2}
SELECTIONS = [("valid_loss", "min"), ("valid_auc", "max")]


@pytest.fixture(scope="module")
def bench(toy_data, tmp_path_factory):
    """One small run shared by most tests: LR and meanMLP, 2 folds, two selections."""
    X, y = toy_data
    out = tmp_path_factory.mktemp("bench")
    report = cvbench(X, y, models=["LR", "meanMLP"], n_folds=2, params=FAST,
                     selection=SELECTIONS, save_dir=out)
    return report, out


def test_tables_start_with_their_keys(bench):
    report, _ = bench
    assert not report.history.empty and "epoch" in report.history
    assert list(report.history.columns[:2]) == ["model", "fold"]
    assert list(report.tests.columns[:3]) == ["model", "fold", "selection"]
    assert report.keys == ["model", "fold"] and report.meta["status"] == "completed"


def test_results_directory_layout(bench):
    _, out = bench
    for name in ("cvbench_meta.json", "cvbench_train.csv", "cvbench_test.csv",
                 "cvbench_predictions.csv", "references.bib"):
        assert (out / name).exists(), f"missing {name}"
    # sample_order.csv is conditional on sample_ids=, which was not passed here
    assert not (out / "fold_records/sample_order.csv").exists()

    # every model's runs have folders, LR's (fit without a Trainer) included
    for fold in range(2):
        assert (out / "fold_records" / f"fold_{fold:02d}" / "indices.json").exists()
        for model in ("LR", "meanMLP"):
            run = out / "runs" / model / f"split_{fold:02d}"
            for name in ("config.yaml", "epochs.csv", "tests.csv", "predictions.csv"):
                assert (run / name).exists(), f"missing {run / name}"
        run = out / "runs" / "meanMLP" / f"split_{fold:02d}"
        assert (run / "log.txt").exists() and (run / "checkpoints/best_valid_loss.pt").exists()


def test_fold_indices_are_disjoint_and_complete(bench, toy_data):
    _, out = bench
    _, y = toy_data
    seen_test = []
    for fold in range(2):
        with open(out / "fold_records" / f"fold_{fold:02d}" / "indices.json") as f:
            idx = json.load(f)
        train, valid, test = set(idx["train"]), set(idx["valid"]), set(idx["test"])
        assert not (train & valid) and not (train & test) and not (valid & test)
        assert train | valid | test == set(range(len(y)))
        seen_test.extend(idx["test"])

    # every sample is tested exactly once across folds
    assert sorted(seen_test) == list(range(len(y)))


def test_predictions_reproduce_logged_auc(bench):
    """The point of saving probabilities: metrics must be rederivable, per selection."""
    report, out = bench
    preds, tests = pd.read_csv(out / "cvbench_predictions.csv"), report.tests
    for (model, fold, selection), group in preds.groupby(["model", "fold", "selection"]):
        rederived = roc_auc_score(group["y_true"], group["p_1"])
        logged = tests.loc[(tests["model"] == model) & (tests["fold"] == fold)
                           & (tests["selection"] == selection), "test_auc"].iloc[0]
        assert rederived == pytest.approx(logged, abs=1e-9), (model, fold, selection)


def test_each_sample_predicted_once_with_its_label(bench, toy_data):
    report, _ = bench
    _, y = toy_data
    preds = report.predictions
    for _, group in preds.groupby(["model", "selection"]):
        assert sorted(group["sample_id"]) == list(range(len(y)))
    assert np.array_equal(y[preds["sample_id"].to_numpy()], preds["label"].to_numpy())


def test_confusion_counts_are_consistent(bench):
    report, _ = bench
    for _, row in report.tests.iterrows():
        total = sum(row[f"test_cm_true{i}_pred{j}"] for i in range(2) for j in range(2))
        correct = row["test_cm_true0_pred0"] + row["test_cm_true1_pred1"]
        assert correct / total == pytest.approx(row["test_accuracy"])


def test_multiclass_confusion_matches_predictions(toy_data_multiclass, tmp_path):
    """Counts are oriented [true, predicted] and agree with the predictions file."""
    X, y = toy_data_multiclass
    C = len(np.unique(y))
    cvbench(X, y, models=["LR", "meanMLP"], n_folds=3, params=FAST, save_dir=tmp_path)
    preds = pd.read_csv(tmp_path / "cvbench_predictions.csv")
    tests = pd.read_csv(tmp_path / "cvbench_test.csv")
    for (model, fold), g in preds.groupby(["model", "fold"]):
        row = tests[(tests["model"] == model) & (tests["fold"] == fold)].iloc[0]
        truth = confusion_matrix(g["y_true"], g["y_pred"], labels=list(range(C)))
        for i in range(C):
            for j in range(C):
                assert row[f"test_cm_true{i}_pred{j}"] == truth[i, j], (model, fold, i, j)


def test_checkpoints_can_be_disabled(toy_data, tmp_path):
    X, y = toy_data
    cvbench(X, y, models="meanMLP", n_folds=2, params=FAST, save_dir=tmp_path,
            save_checkpoints=False)
    assert not (tmp_path / "runs" / "meanMLP" / "split_00" / "checkpoints").exists()


def test_no_disk_writes_when_save_dir_false(toy_data, tmp_path):
    X, y = toy_data
    cwd = os.getcwd()
    os.chdir(tmp_path)  # so a stray timestamped dir would land here and be caught
    try:
        report = cvbench(X, y, models=["LR", "meanMLP"], n_folds=2, params=FAST, save_dir=False)
    finally:
        os.chdir(cwd)
    assert list(tmp_path.iterdir()) == []
    assert not report.predictions.empty  # still collected in memory


def test_string_sample_ids(toy_data, tmp_path):
    X, y = toy_data
    ids = np.array([f"sub-{i:03d}" for i in range(len(y))])
    report = cvbench(X, y, models="LR", n_folds=2, sample_ids=ids, save_dir=tmp_path)
    assert set(report.predictions["sample_id"]) == set(ids)
    order = pd.read_csv(tmp_path / "fold_records/sample_order.csv")
    assert list(order.columns) == ["pos", "sample_id"]


def test_bad_sample_ids_raise(toy_data):
    X, y = toy_data
    with pytest.raises(ValueError, match="unique"):
        cvbench(X, y, models="LR", n_folds=2, sample_ids=np.zeros(len(y)), save_dir=False)
    with pytest.raises(ValueError, match="entries"):
        cvbench(X, y, models="LR", n_folds=2, sample_ids=np.arange(3), save_dir=False)


def test_params_set_the_config(toy_data, tmp_path):
    X, y = toy_data
    params = {"meanMLP": {**FAST, "model.params.hidden_size": 8, "optimizer.params.lr": 1e-2,
                          "scheduler.name": "onecycle", "scheduler.params.pct_start": 0.2}}
    cvbench(X, y, models="meanMLP", n_folds=2, params=params, save_dir=tmp_path)
    config = OmegaConf.load(tmp_path / "runs/meanMLP/split_00/config.yaml")
    assert config.model.params.hidden_size == 8 and config.optimizer.params.lr == 1e-2
    assert config.scheduler.name == "onecycle" and config.scheduler.params.pct_start == 0.2
    assert config.runtime.split_idx == 0 and config.run.processes == 1

    # misspelled params fail before any fit: a model argument, and a config key
    with pytest.raises(ValueError, match="takes no params"):
        cvbench(X, y, models="meanMLP", params={"model.params.hiden_size": 8}, save_dir=False)
    with pytest.raises(ConfigKeyError, match="not in struct"):
        cvbench(X, y, models="meanMLP", params={"experiment.epoch": 2}, save_dir=False)


def test_parallel_workers_match_sequential(toy_data, tmp_path):
    """devices= runs fits in worker processes (CPU here); seeds make results identical."""
    X, y = toy_data
    kwargs = dict(models=["LR", "meanMLP"], n_folds=2, params=FAST)
    seq = cvbench(X, y, save_dir=tmp_path / "seq", **kwargs).tests
    par = cvbench(X, y, devices=[0, 1], save_dir=tmp_path / "par", **kwargs).tests
    cols = ["model", "fold", "selection", "test_loss", "test_auc"]
    pd.testing.assert_frame_equal(seq[cols], par[cols])


def test_named_inputs_pick_the_models(toy_data):
    """Inputs by name are used as given; the default models are those they can feed."""
    X, y = toy_data
    fnc = make_inputs(X, ["fnc"])["fnc"]
    report = cvbench({"fnc": fnc}, y, models="fnc", n_folds=2, params=FAST, save_dir=False)
    assert sorted(report.tests["model"].unique()) == ["BNT", "BrainNetCNN", "LR"]  # no FBNetGen
    report = cvbench({"timeseries": X}, y, models="lite", n_folds=2, params=FAST, save_dir=False)
    assert sorted(report.tests["model"].unique()) == ["MILC", "meanMLP"]

    with pytest.raises(ValueError, match="take inputs the data lacks"):
        cvbench({"fnc": fnc}, y, models=["LSTM"], save_dir=False)
    with pytest.raises(ValueError, match="looks like FNC matrices"):
        cvbench(fnc, y, models="LR", save_dir=False)


def test_cvbench_takes_ready_splits(toy_data):
    X, y = toy_data
    sites = np.arange(len(y)) % 3
    report = cvbench(X, y, models="LR", splits=make_splits(y, groups=sites, n_folds=None),
                     save_dir=False)
    assert sorted(report.tests["fold"].unique()) == [0, 1, 2]
