"""Report: the tables of runs, from cvbench or from run folders, and their plots."""
import numpy as np
import pytest

from ml4fmri.cvbench import cvbench
from ml4fmri.report import Report, from_predictions

FAST = {"experiment.epochs": 2, "experiment.patience": 2}


@pytest.fixture(scope="module")
def bench(toy_data_multiclass, tmp_path_factory):
    """A small cvbench run on 4 classes (LR and meanMLP, 3 folds), and its folder."""
    X, y = toy_data_multiclass
    out = tmp_path_factory.mktemp("bench")
    return cvbench(X, y, models=["LR", "meanMLP"], n_folds=3, params=FAST, save_dir=out), out


def test_from_runs_reads_the_run_folders(bench):
    report, out = bench
    runs = Report.from_runs(out / "runs", levels=["model"])
    assert runs.keys == ["model", "split"] and list(runs.tests.columns[:2]) == ["model", "split"]
    assert len(runs.history) == len(report.history)
    assert len(runs.predictions) == len(report.predictions)
    assert np.allclose(runs.tests["test_auc"], report.tests["test_auc"])  # the same order

    # one model's runs: the splits name them
    one = Report.from_runs(out / "runs" / "meanMLP")
    assert one.keys == ["split"] and sorted(one.tests["split"]) == [0, 1, 2]


def test_plots(bench, toy_data_multiclass):
    report, _ = bench
    _, y = toy_data_multiclass
    assert report.plot_scores("test_auc", chance=0.5, show=False) is not None
    assert report.plot_scores("test_auc", horizontal=True, show=False) is not None

    # curves: a panel per model with more than one epoch (LR's one fit has one)
    curves = report.plot_curves("loss", show=False)
    assert [ax.get_title() for ax in curves.axes] == ["meanMLP: loss"]
    with pytest.raises(KeyError, match="no \\['train_nope', 'valid_nope'\\]"):
        report.plot_curves("nope", show=False)

    # confusion: pooled over folds, the counts cover every sample once per model
    for normalize in ("true", "pred", None):
        assert report.plot_confusion(normalize=normalize, show=False) is not None
    with pytest.raises(ValueError, match="normalize must be"):
        report.plot_confusion(normalize="nonsense", show=False)
    fig = report.plot_confusion(normalize=None, show=False)
    assert sum(float(t.get_text()) for t in fig.axes[0].texts) == len(y)
    with pytest.raises(KeyError, match="needs 'y'"):
        report.plot_confusion(true="y", show=False)


def test_metrics_from_predictions(bench):
    """Test metrics recomputed from the predictions file match the logged ones."""
    report, out = bench
    again = from_predictions(out / "cvbench_predictions.csv")
    merged = again.merge(report.tests, on=["model", "fold", "selection"])
    assert len(merged) == len(report.tests)
    assert np.allclose(merged["auc"], merged["test_auc"])
    assert np.allclose(merged["balanced_accuracy"], merged["test_balanced_accuracy"])
