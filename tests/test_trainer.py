"""
Trainer with named batches: Metric modes, loss terms as metrics, predict, evaluate, names,
resume.
"""
import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader, TensorDataset

from ml4fmri.data import make_loader
from ml4fmri.metrics import Metric
from ml4fmri.schedulers import cosine
from ml4fmri.trainer import Trainer


def ce(logits, label):  # inputs bound by argument names
    return cross_entropy(logits, label)


def accuracy(logits, label):  # per batch, on tensors
    return (logits.argmax(1) == label).float().mean()


def gathered_accuracy(logits, label):  # once per pass, on numpy
    return float((logits.argmax(1) == label).mean())


def correct(logits, label):  # counts: [correct, seen]
    return torch.stack([(logits.argmax(1) == label).sum(), label.new_tensor(len(label))])


def hits_and_count(logits, label):  # to add up: a tuple of a tensor and a number
    return (logits.argmax(1) == label).sum(), len(label)


def hits_by_name(logits, label):  # the same, as a dict
    return {"hits": (logits.argmax(1) == label).sum(), "count": len(label)}


class Linear(torch.nn.Linear):
    """A linear model that takes the batch field x and returns named logits."""

    def forward(self, x):
        return {"logits": super().forward(x)}


def setup(tmp_path, model=None, lr=0.05, shuffle=True, **kwargs):
    """A Trainer on a toy task, and its validation loader."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 4)).astype("float32")
    fields = {"x": x, "label": (x[:, 0] > 0).astype(int)}
    valid = make_loader(fields, batch_size=7)
    torch.manual_seed(0)
    model = model or Linear(4, 2)
    kwargs = {"loss": ce, "epochs": 2, **kwargs}
    trainer = Trainer(
        model, make_loader(fields, batch_size=7, shuffle=shuffle), valid,
        optimizer=torch.optim.Adam(model.parameters(), lr=lr),
        logdir=str(tmp_path), verbose=False, **kwargs,
    )
    return trainer, valid


def test_metric_modes_agree(tmp_path):
    metrics = {
        "acc_mean": Metric(per_batch_fn=accuracy),
        "acc_gather": Metric(per_set_fn=gathered_accuracy),
        "acc_sum": Metric(per_batch_fn=correct, per_set_fn=lambda counts: counts[0] / counts[1]),
        "acc_tuple": Metric(per_batch_fn=hits_and_count, per_set_fn=lambda t: t[0] / t[1]),
        "acc_dict": Metric(per_batch_fn=hits_by_name,
                           per_set_fn=lambda totals: totals["hits"] / totals["count"]),
    }
    row = setup(tmp_path, metrics=metrics)[0].fit()["bests"]["valid_loss"]["row"]
    for name in ("acc_mean", "acc_sum", "acc_tuple", "acc_dict"):
        assert row[f"valid_{name}"] == pytest.approx(row["valid_acc_gather"])


def test_predict_then_evaluate(tmp_path):
    metrics = {"acc_mean": Metric(per_batch_fn=accuracy),
               "acc_gather": Metric(per_set_fn=gathered_accuracy)}
    trainer, valid = setup(tmp_path, metrics=metrics)
    best = trainer.fit()["bests"]["valid_loss"]["row"]
    values = trainer.predict(valid, selection="valid_loss", keep=["logits", "label"])
    scores = trainer.evaluate(values)
    assert np.array_equal(values["index"], np.arange(30))
    assert scores["acc_gather"] == pytest.approx(best["valid_acc_gather"])
    assert scores["acc_mean"] == pytest.approx(best["valid_acc_mean"])
    assert scores["loss"] == pytest.approx(best["valid_loss"], rel=1e-5)


def test_patience_stops_early(tmp_path):
    """No improvement for `patience` epochs stops a run; with lr 0, none after epoch 0."""
    trainer = setup(tmp_path, lr=0.0, epochs=5, patience=1)[0]
    assert trainer.fit()["stopped_early"] and len(trainer.history) == 2


def test_resume_continues_an_interrupted_run(tmp_path):
    """A run interrupted after epoch 1 resumes from last.pt and ends as an uninterrupted one."""
    def stop_at_epoch_2(epoch):  # a model's set_epoch, interrupting the run
        if epoch == 2:
            raise RuntimeError("interrupted")

    # an uninterrupted run, and one interrupted before epoch 2 (unshuffled, so they can agree)
    settings = {"epochs": 4, "shuffle": False, "scheduler_fn": cosine}
    full = setup(tmp_path / "full", **settings)[0]
    full.fit()
    interrupted = setup(tmp_path / "run", **settings)[0]
    interrupted.model.set_epoch = stop_at_epoch_2
    with pytest.raises(RuntimeError, match="interrupted"):
        interrupted.fit()
    interrupted.writer.wait()  # last.pt is written in the background

    # resume it: another schedule is refused, the same one ends as the full run
    with pytest.raises(ValueError, match="schedule"):
        setup(tmp_path / "run", **{**settings, "epochs": 5})[0].fit(resume=True)
    resumed = setup(tmp_path / "run", **settings)[0]
    resumed.fit(resume=True)
    columns = ["epoch", "lr", "train_loss", "valid_loss"]
    assert [[row[c] for c in columns] for row in resumed.history] == \
        [[row[c] for c in columns] for row in full.history]
    assert pd.read_csv(tmp_path / "run" / "epochs.csv")["epoch"].tolist() == [0, 1, 2, 3]
    assert "resumed" in (tmp_path / "run" / "log.txt").read_text()
    assert not (tmp_path / "run" / "checkpoints" / "last.pt").exists()


def test_loader_ids():
    loader = make_loader({"x": np.zeros((3, 2))}, batch_size=2, ids=["a", "b", "c"])
    index = np.concatenate([batch["index"].numpy() for batch in loader])
    assert index.tolist() == [0, 1, 2] and loader.dataset.ids[index].tolist() == ["a", "b", "c"]
    with pytest.raises(ValueError, match="adds 'index' itself"):
        make_loader({"x": np.zeros(3), "index": np.arange(3)})
    with pytest.raises(ValueError, match="2 ids for 3 samples"):
        make_loader({"x": np.zeros(3)}, ids=["a", "b"])


def test_loss_terms_as_metric_and_config(tmp_path):
    def terms(logits, label):  # a "mean" metric may return a dict, averaged key by key
        return {"ce": cross_entropy(logits, label), "l2": 1e-2 * logits.square().mean()}

    def loss(logits, label):
        return sum(terms(logits, label).values())

    metrics = {"terms": Metric(per_batch_fn=terms)}
    trainer = setup(tmp_path, loss=loss, metrics=metrics, config={"note": "toy"})[0]
    trainer.fit()
    row = trainer.history[-1]
    assert row["valid_loss"] == pytest.approx(row["valid_ce"] + row["valid_l2"])
    config = OmegaConf.load(tmp_path / "config.yaml")
    assert config.note == "toy" and config.run.samples.train == 30


def test_metrics_loss_replaces_its_logging(tmp_path):
    def summed_ce(logits, label):  # reduction="sum": the default logging assumes a batch mean
        return cross_entropy(logits, label, reduction="sum")

    metrics = {
        "loss": Metric(per_batch_fn=lambda loss, index: loss / len(index)),  # per-sample mean
        "loss_total": Metric(per_batch_fn=lambda loss: loss, per_set_fn=float),  # set total
    }
    trainer, valid = setup(tmp_path, loss=summed_ce, metrics=metrics)
    best = trainer.fit()["bests"]["valid_loss"]["row"]
    values = trainer.predict(valid, selection="valid_loss")  # keeps no "loss": evaluate redoes it
    scores = trainer.evaluate(values)
    assert best["valid_loss_total"] == pytest.approx(30 * best["valid_loss"], rel=1e-5)
    assert scores["loss"] == pytest.approx(best["valid_loss"], rel=1e-5)


def test_wrong_names_raise(tmp_path):
    def loss(logits, labels):
        return cross_entropy(logits, labels)

    with pytest.raises(KeyError, match="needs \\['labels'\\]"):
        setup(tmp_path, loss=loss)[0].fit()

    class TupleOutput(torch.nn.Linear):
        def forward(self, x):
            return super().forward(x), x

    class ScoresOutput(torch.nn.Linear):
        def forward(self, x):
            return {"scores": super().forward(x)}

    class LabelOutput(torch.nn.Linear):
        def forward(self, x):
            return {"logits": super().forward(x), "label": x}

    with pytest.raises(KeyError, match="the model needs \\['input'\\]"):  # Linear's forward(input)
        setup(tmp_path, model=torch.nn.Linear(4, 2))[0].fit()
    with pytest.raises(TypeError, match="one tensor"):
        setup(tmp_path, loss=lambda logits, label: {"ce": cross_entropy(logits, label)})[0].fit()
    with pytest.raises(TypeError, match="dict of named outputs"):
        setup(tmp_path, model=TupleOutput(4, 2))[0].fit()
    with pytest.raises(KeyError, match="the loss needs \\['logits'\\]"):
        setup(tmp_path, model=ScoresOutput(4, 2))[0].fit()
    with pytest.raises(ValueError, match="names of batch fields"):
        setup(tmp_path, model=LabelOutput(4, 2))[0].fit()
    tuples = DataLoader(TensorDataset(torch.randn(8, 4), torch.randint(0, 2, (8,))), batch_size=4)
    model = torch.nn.Linear(4, 2)
    trainer = Trainer(model, tuples, optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
                      loss=ce, epochs=1, logdir=str(tmp_path), verbose=False)
    with pytest.raises(TypeError, match="from a dict, not from a list"):
        trainer.fit()
    clash = {"scores": Metric(per_set_fn=lambda logits: {"loss": 0.0})}  # a key named "loss"
    with pytest.raises(ValueError, match="used twice"):
        setup(tmp_path, metrics=clash)[0].fit()
    with pytest.raises(ValueError, match="needs per_batch_fn, per_set_fn or both"):
        Metric()
