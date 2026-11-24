"""Experiment: its tools used one by one (train, test, replace) and together (fit)."""
import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf
from sklearn.metrics import roc_auc_score
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, StackDataset

from ml4fmri.data import ArrayDataset
from ml4fmri.experiment import Experiment
from ml4fmri.metrics import Metric
from ml4fmri.models import MODELS
from ml4fmri.splits import make_splits


def experiment(toy_data, logdir, splits=None, config=None, data_metrics=None, **inputs):
    """A small meanMLP experiment on the toy data (3 folds by default), logging to logdir."""
    X, y = toy_data
    base = {
        "model": {"name": "meanMLP", "params": {"input_size": X.shape[2], "output_size": 2}},
        "experiment": {"epochs": 2, "batch_size": 8, "metrics": ["classification"],
                       "predictions_csv": ["logits", "label"], "logdir": str(logdir)},
    }
    splits = make_splits(y, n_folds=3) if splits is None else splits
    dataset = ArrayDataset(splits, metrics=data_metrics, timeseries=X, label=y)
    return Experiment(OmegaConf.merge(base, config or {}), dataset, **inputs)


def test_fit_is_train_then_test_and_test_reloads_the_run(toy_data, tmp_path):
    exp = experiment(toy_data, tmp_path)
    fitted = exp.fit(0)
    trainer = exp.train(0)
    tested = exp.test(0, trainer)
    reloaded = exp.test(0)  # a rebuilt Trainer loads the best weights from split_00
    for result in (tested, reloaded):
        assert result["tests"] == fitted["tests"]
        pd.testing.assert_frame_equal(result["predictions"], fitted["predictions"])

    written = pd.read_csv(tmp_path / "split_00" / "predictions.csv")
    assert list(written.columns[:3]) == ["selection", "part", "sample_index"]
    assert len(written) == len(exp.dataset.splits[0]["test"])

    # a trainer tests only the split it ran
    with pytest.raises(ValueError, match="ran split 0, not split 1"):
        exp.test(1, trainer)


def nan_loss(logits, label):
    """A loss that is never finite, as when training diverges."""
    return logits.mean() * float("nan")


def test_no_best_epoch_warns_and_tests_nothing(toy_data, tmp_path):
    exp = experiment(toy_data, tmp_path, loss=nan_loss)
    with pytest.warns(UserWarning, match="never finite"):
        result = exp.fit(0)
    assert result["tests"] == [] and result["predictions"].empty


def test_run_fits_the_target_splits(toy_data, tmp_path):
    exp = experiment(toy_data, tmp_path, config={"experiment": {"target_splits": [2, 0]}})
    assert sorted(exp.run()) == [0, 2]


def test_inputs_come_from_the_model_and_a_loss_is_needed(toy_data, tmp_path):
    """data.inputs defaults to the model's forward arguments; no criterion needs a loss."""
    X, y = toy_data
    fnc = np.stack([np.corrcoef(x.T) for x in X])
    dataset = ArrayDataset(make_splits(y, n_folds=3), fnc=fnc, label=y)
    params = {"input_size": X.shape[2], "output_size": 2}
    config = {"model": {"name": "BrainNetCNN", "params": params},
              "experiment": {"epochs": 1, "logdir": str(tmp_path)}}
    exp = Experiment(config, dataset)
    assert exp.fields == ["fnc", "label"] and exp.config.data.inputs == ["fnc"]  # recorded
    assert "test_loss" in exp.fit(0)["tests"][0]

    with pytest.raises(TypeError, match="Linear has no criterion"):
        Experiment({"model": {"params": {"in_features": 4, "out_features": 2}}}, dataset,
                   model=torch.nn.Linear)


def test_scikit_learn_models_go_through_fit(toy_data, tmp_path):
    """LR: one fit on train, every part scored batch by batch; train() refuses it."""
    X, y = toy_data
    fnc = np.stack([np.corrcoef(x.T) for x in X])
    dataset = ArrayDataset(make_splits(y, n_folds=3), fnc=fnc, label=y)
    config = {"model": {"name": "LR", "params": {"input_size": X.shape[2], "output_size": 2}},
              "experiment": {"batch_size": 3, "metrics": ["classification"],
                             "logdir": str(tmp_path)}}
    exp = Experiment(config, dataset)
    results = exp.run()
    assert sorted(results) == [0, 1, 2] and (tmp_path / "split_02" / "tests.csv").exists()

    # the batches add up: the test AUC from the predictions table, valid scores for tune
    test, table = results[0]["tests"][0], results[0]["predictions"]
    assert test["epochs_run"] == 1 and "valid_loss" in test
    assert sorted(table["sample_index"]) == sorted(dataset.splits[0]["test"])
    margin = table["logits_1"] - table["logits_0"]
    assert roc_auc_score(table["label"], margin) == pytest.approx(test["test_auc"])

    with pytest.raises(TypeError, match="fit\\(\\) fits it"):
        exp.train(0)


def test_every_test_part_is_tested(toy_data, tmp_path):
    # splits with a second test part: scored and tabulated by part
    _, y = toy_data
    splits = [
        {**split, "test": split["test"][::2], "test_extra": split["test"][1::2]}
        for split in make_splits(y, n_folds=3)
    ]
    result = experiment(toy_data, tmp_path, splits).fit(0)
    assert {"test_loss", "test_extra_loss"} <= set(result["tests"][0])
    assert set(result["predictions"]["part"]) == {"test", "test_extra"}


def weighted_ce(logits, label, weight_one=2.0):
    """A loss of your own: cross-entropy with class 1 weighted."""
    weight = torch.tensor([1.0, weight_one])
    return torch.nn.functional.cross_entropy(logits, label, weight=weight)


def halve_every(optimizer, total_steps, every=2):
    """An LR schedule of your own: halve the lr every few steps."""
    return StepLR(optimizer, step_size=every, gamma=0.5)


def test_loss_optimizer_and_scheduler_from_code(toy_data, tmp_path):
    exp = experiment(
        toy_data, tmp_path, loss=weighted_ce, optimizer=torch.optim.SGD, scheduler=halve_every
    )
    trainer = exp.train(0)
    assert trainer.loss.func is weighted_ce and isinstance(trainer.scheduler, StepLR)
    assert type(trainer.optimizer.optimizer) is torch.optim.SGD  # inside accelerate's wrapper

    # the config records them, with their params' defaults
    assert exp.config.loss.name.endswith("weighted_ce")
    assert exp.config.loss.params == {"weight_one": 2.0}
    assert exp.config.optimizer.name == "torch.optim.sgd.SGD"
    assert exp.config.scheduler.params == {"every": 2}

    # by name, a misspelled param fails at setup
    loss = {"name": "test_experiment.weighted_ce", "params": {"wieght_one": 3.0}}
    with pytest.raises(ValueError, match="loss weighted_ce takes no params"):
        experiment(toy_data, tmp_path, config={"loss": loss})


class AnnealedCE:
    """A loss with a curriculum: class 1's weight grows from 1 to weight_one."""

    def __init__(self, weight_one=3.0, warmup=2):
        self.weight_one, self.warmup, self.epochs_seen = weight_one, warmup, []
        self.weight = 1.0  # epoch 0's, so a rebuilt loss works before any set_epoch

    def set_epoch(self, epoch):
        self.epochs_seen.append(epoch)
        self.weight = 1 + (self.weight_one - 1) * min(1.0, epoch / self.warmup)

    def __call__(self, logits, label):
        weight = torch.tensor([1.0, self.weight])
        return torch.nn.functional.cross_entropy(logits, label, weight=weight)


class EpochMLP(MODELS["meanMLP"]):
    """meanMLP told the epoch, as a model with its own curriculum would be."""

    def set_epoch(self, epoch):
        self.epoch = epoch


def test_loss_class_and_model_follow_the_epochs(toy_data, tmp_path):
    exp = experiment(toy_data, tmp_path, model=EpochMLP, loss=AnnealedCE,
                     config={"experiment": {"epochs": 3}})
    trainer = exp.train(0)
    assert exp.config.loss.params == {"weight_one": 3.0, "warmup": 2}

    # a rebuilt Trainer's loss is as built (class 1 weighted 1, not 3): only test_loss differs
    reloaded, trained = exp.test(0)["tests"][0], exp.test(0, trainer)["tests"][0]
    assert reloaded["test_loss"] != trained["test_loss"]
    assert {**reloaded, "test_loss": 0} == {**trained, "test_loss": 0}

    # each Trainer has its own loss object, told every epoch, as is the model
    assert trainer.loss.epochs_seen == [0, 1, 2] and trainer.model.epoch == 2

    # an object instead of its class fails at setup, naming the fix
    with pytest.raises(TypeError, match="loss= takes a class or function"):
        experiment(toy_data, tmp_path, loss=AnnealedCE())


def test_replace_and_nested_cv(toy_data, tmp_path):
    exp = experiment(toy_data, tmp_path)
    trial = exp.replace(
        {"optimizer": {"params": {"lr": 0.01}}, "scheduler": {"name": "onecycle"}}
    )
    assert trial.config.optimizer.params.lr == 0.01 and trial.schedule.__name__ == "onecycle"
    assert trial.dataset is exp.dataset and exp.schedule.__name__ == "cosine"

    # nested CV: inner folds within outer fold 0's train and valid parts, on a copy of the data
    _, y = toy_data
    outer = exp.dataset.splits[0]
    within = np.concatenate([outer["train"], outer["valid"]])
    inner = exp.replace(dataset=exp.dataset.with_splits(make_splits(y, within=within, n_folds=2)))
    for split in inner.dataset.splits:
        assert sorted(np.concatenate(list(split.values()))) == sorted(within)
    assert len(exp.dataset.splits) == 3 and inner.dataset.arrays is exp.dataset.arrays

    # the dataset's report: each part's size, a row per split
    report = exp.dataset.report()
    assert list(report.columns) == ["train", "valid", "test"] and len(report) == 3
    assert (report.sum(axis=1) == len(y)).all()

    # a new name replaces the object passed in code
    passed = experiment(toy_data, tmp_path, model=EpochMLP)
    assert passed.replace({"model": {"name": "meanLSTM"}}).model_cls is MODELS["meanLSTM"]

    # dotted keys aren't config keys
    with pytest.raises(Exception, match="not in struct"):
        exp.replace({"optimizer.params.lr": 0.01})


class RunsDataset:
    """
    A dataset that makes its own splits, one per run, and loads the parts they name with
    plain torch loaders, which have no sample ids.
    """

    PARTS = ["train", "valid", "test", "test_extra"]

    def __init__(self, n_runs=2):
        self.splits = [{part: (part, run) for part in self.PARTS} for run in range(n_runs)]

    def loader_for(self, spec, batch_size, shuffle=False, fields=None):
        part, run = spec
        rng = np.random.default_rng([run, self.PARTS.index(part)])
        label = rng.integers(0, 2, 24)
        timeseries = (rng.normal(size=(24, 20, 6)) + label[:, None, None]).astype("float32")
        samples = StackDataset(timeseries=torch.as_tensor(timeseries),
                               label=torch.as_tensor(label), index=torch.arange(24))
        return DataLoader(samples, batch_size=batch_size, shuffle=shuffle)


def test_a_dataset_with_splits_of_its_own():
    config = {
        "model": {"name": "meanMLP", "params": {"input_size": 6, "output_size": 2}},
        "experiment": {"epochs": 2, "batch_size": 8, "predictions_csv": ["label"]},
    }
    exp = Experiment(config, RunsDataset(n_runs=2))
    assert exp.config.data.name == "test_experiment.RunsDataset"  # recorded
    assert exp.dataset.splits[1]["train"] == ("train", 1)
    result = exp.fit(1)
    assert {"test_loss", "test_extra_loss"} <= set(result["tests"][0])
    tested = result["predictions"].query("part == 'test'")["sample_index"]
    assert sorted(tested) == list(range(24))  # no ids: positions in the part

    # a copy keeps the dataset
    assert exp.replace({"experiment": {"epochs": 1}}).dataset is exp.dataset

    # a dataset without splits fails at setup
    with pytest.raises(TypeError, match="needs splits"):
        Experiment(config, object())


def hits(logits, label):
    """Return the share of correct predictions in a batch."""
    return (logits.argmax(1) == label).float().mean()


class ScoredMLP(MODELS["meanMLP"]):
    """meanMLP with a metric of its own."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.metrics = {"hits": Metric(per_batch_fn=hits)}


def test_dataset_and_model_metrics_join(toy_data, tmp_path):
    shares = {"share": Metric(per_batch_fn=hits)}
    exp = experiment(toy_data, tmp_path, model=ScoredMLP, data_metrics=shares)
    assert {"valid_share", "valid_hits"} <= set(exp.fit(0)["history"][0])

    # a name used twice: a warning when both use the same functions, else an error
    same = {"hits": Metric(per_batch_fn=hits)}
    with pytest.warns(UserWarning, match="again, with the same functions"):
        experiment(toy_data, tmp_path, model=ScoredMLP, data_metrics=same).train(0)
    other = {"hits": Metric(per_batch_fn=lambda logits, label: logits.mean())}
    with pytest.raises(ValueError, match="already defined differently"):
        experiment(toy_data, tmp_path, model=ScoredMLP, data_metrics=other).train(0)
