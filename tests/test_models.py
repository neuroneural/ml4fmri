"""
Models: every bundled one is exported, follows the module contract and trains for an epoch
with the Trainer; cite() and the model sets cvbench selects from.
"""
import importlib
import pkgutil

import numpy as np
import pytest
import torch
from scipy.special import softmax

import ml4fmri.models
from ml4fmri.cvbench import make_inputs
from ml4fmri.data import make_loader
from ml4fmri.metrics import Metric, classification
from ml4fmri.models import MODEL_SETS, MODELS, cite, input_names, select_models
from ml4fmri.trainer import Trainer

TORCH_MODELS = [name for name, cls in MODELS.items() if hasattr(cls, "forward")]


def test_every_model_module_is_exported():
    for info in pkgutil.iter_modules(ml4fmri.models.__path__):
        module = importlib.import_module(f"ml4fmri.models.{info.name}")
        assert info.name in MODELS, f"{info.name} is missing from ml4fmri.models.MODELS"
        assert module.BIB.strip().startswith("@"), f"{info.name} has no BIB"


@pytest.mark.parametrize("name", list(MODELS))
def test_module_contract(name):
    cls = MODELS[name]
    assert set(input_names(cls)) <= {"timeseries", "fnc"}
    assert cite(name).startswith("@")
    if name != "LR":
        assert issubclass(cls, torch.nn.Module)
        assert "lr" in cls.OPTIMIZER


@pytest.mark.parametrize("name", TORCH_MODELS)
def test_one_epoch_with_trainer(name, toy_data, dims, tmp_path):
    X, y = toy_data
    D, C = dims
    cls = MODELS[name]
    fields = {**make_inputs(X, input_names(cls)), "label": y}
    train = make_loader(fields, batch_size=8, shuffle=True)
    valid = make_loader(fields, batch_size=8)

    torch.manual_seed(0)
    model = cls(D, C)
    trainer = Trainer(
        model, train, valid,
        optimizer=torch.optim.Adam(model.parameters(), **cls.OPTIMIZER),
        loss=model.criterion,
        metrics={"classification": Metric(per_set_fn=classification),
                 **getattr(model, "metrics", {})},  # e.g. its loss terms
        epochs=1, logdir=str(tmp_path), verbose=False,
    )
    report = trainer.fit()
    row = trainer.history[-1]
    terms = [value for key, value in row.items() if key.startswith("valid_loss_")]
    assert not terms or row["valid_loss"] == pytest.approx(sum(terms), rel=1e-5)
    values = trainer.predict(valid, selection="valid_loss")  # keeps what evaluate() needs
    scores = trainer.evaluate(values)

    assert np.isfinite(report["bests"]["valid_loss"]["value"]) and np.isfinite(scores["loss"])
    assert 0 <= scores["auc"] <= 1
    assert values["logits"].shape == (len(y), C)
    assert np.array_equal(values["index"], np.arange(len(y))) and np.array_equal(values["label"], y)


def test_fbnetgen_takes_any_window_and_graph(toy_data, dims):
    """FBNetGen drops the time points that don't fill a window; both graph kinds run."""
    X, y = toy_data  # 30 time points
    D, C = dims
    inputs = {name: torch.as_tensor(value)
              for name, value in make_inputs(X, ["timeseries", "fnc"]).items()}
    for window_size, graph_generation in ((7, "linear"), (8, "product")):
        model = MODELS["FBNetGen"](D, C, window_size=window_size, graph_generation=graph_generation)
        outputs = model(**inputs)
        assert outputs["logits"].shape == (len(y), C) and outputs["graph"].shape == (len(y), D, D)


def test_models_take_odd_sizes(toy_data, dims):
    """Odd widths in the Transformers' positional encoding."""
    X, y = toy_data
    D, C = dims
    timeseries = torch.as_tensor(make_inputs(X, ["timeseries"])["timeseries"])
    for model in (MODELS["Transformer"](D, C, head_hidden_size=7, num_heads=3),
                  MODELS["meanTransformer"](D, C, head_hidden_size=7, num_heads=3)):
        assert model(timeseries)["logits"].shape == (len(y), C)


def test_meanmlp_takes_hidden_layers(toy_data, dims):
    X, y = toy_data
    D, C = dims
    timeseries = torch.as_tensor(make_inputs(X, ["timeseries"])["timeseries"])
    model = MODELS["meanMLP"](D, C, num_layers=2)
    assert model(timeseries)["logits"].shape == (len(y), C)


def test_brainnetcnn_drops_out_only_in_training(toy_data, dims):
    X, _ = toy_data
    fnc = torch.as_tensor(make_inputs(X, ["fnc"])["fnc"])
    model = MODELS["BrainNetCNN"](*dims).eval()
    assert torch.equal(model(fnc)["logits"], model(fnc)["logits"])


def test_lr(toy_data, dims):
    X, y = toy_data
    D, C = dims
    fnc = make_inputs(X, ["fnc"])["fnc"]
    model = MODELS["LR"](D, C).fit(fnc, y)
    logits = model.predict(fnc)["logits"]
    probs = model.model.predict_proba(fnc[:, model.tril[0], model.tril[1]])
    assert logits.shape == (len(y), C) and np.allclose(softmax(logits, axis=1), probs)
    assert model.criterion(torch.as_tensor(logits), torch.as_tensor(y)) > 0


def test_cite_deduplicates():
    assert cite("meanMLP", "LSTM", "meanLSTM").count("@article{meanMLP,") == 1


def test_model_sets_and_selection():
    assert MODEL_SETS["fnc"] == ["LR", "BNT", "BrainNetCNN", "FBNetGen"]
    assert sorted(MODEL_SETS["ts"] + MODEL_SETS["fnc"]) == sorted(MODELS)
    assert list(select_models("lite")) == MODEL_SETS["lite"]
    assert list(select_models(all)) == MODEL_SETS["all"]  # all, without quotes

    # a class goes in the list too, and replaces a bundled one of the same name
    class meanMLP(MODELS["meanMLP"]):
        pass

    for models in (["LR", "meanMLP", meanMLP], [meanMLP, "LR", "meanMLP"]):
        with pytest.warns(UserWarning, match="replaces the bundled one"):
            selected = select_models(models)
        assert set(selected) == {"LR", "meanMLP"} and selected["meanMLP"] is meanMLP
    with pytest.warns(UserWarning, match="replaces the bundled one"):
        assert list(select_models(["lite", meanMLP])) == MODEL_SETS["lite"]  # in place
    with pytest.raises(KeyError, match="no models named"):
        select_models(["meanMLP", "nope"])
    with pytest.raises(TypeError, match="needs to be a class with forward"):
        select_models(["lite", object])

    # with the inputs the data has: a set keeps the models they feed; a named model needs them
    assert list(select_models("fnc", available=["fnc"])) == ["LR", "BNT", "BrainNetCNN"]
    with pytest.raises(ValueError, match="take inputs the data lacks"):
        select_models(["LR", "LSTM"], available=["fnc"])
    with pytest.raises(ValueError, match="can run on the inputs"):
        select_models("ts", available=["fnc"])
