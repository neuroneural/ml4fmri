"""
Models of the ml4fmri package. Each module holds its paper's BibTeX as BIB;
cite() merges them. input_names() lists the batch fields a model takes.
MODEL_SETS names sets of them, which select_models() picks, with custom models.
"""

import builtins
import re
import sys
import warnings

from .meanMLP import meanMLP
from .LSTM import LSTM
from .meanLSTM import meanLSTM
from .Transformer import Transformer
from .meanTransformer import meanTransformer
from .BolT import BolT
from .DICE import DICE
from .Glacier import Glacier
from .MILC import MILC
from .BrainNetCNN import BrainNetCNN
from .FBNetGen import FBNetGen
from .BNT import BNT
from .LR import LR
from ..utils import arg_names

MODELS = {
    model.__name__: model
    for model in (
        meanMLP, LSTM, meanLSTM, Transformer, meanTransformer, BolT, DICE, Glacier, MILC,
        BrainNetCNN, FBNetGen, BNT, LR,
    )
}


def input_names(model_cls):
    """List the batch fields a model class takes: its forward's arguments (LR: predict's)."""
    method = getattr(model_cls, "forward", None) or model_cls.predict
    return arg_names(method)[1:]  # without self


# named sets of the bundled models, the fast ones first; ts and fnc by the inputs they take
MODEL_SETS = {
    "all": ["LR", "meanMLP", "MILC", "Transformer", "meanTransformer", "BNT", "BrainNetCNN",
            "LSTM", "meanLSTM", "FBNetGen", "DICE", "Glacier", "BolT"],
    "lite": ["LR", "meanMLP", "MILC", "BNT"],
}
MODEL_SETS["ts"] = [n for n in MODEL_SETS["all"] if input_names(MODELS[n]) == ["timeseries"]]
MODEL_SETS["fnc"] = [n for n in MODEL_SETS["all"] if "fnc" in input_names(MODELS[n])]


def select_models(models, available=None):
    """
    Return {name: model class} for models given as:
        - a set's name in MODEL_SETS (all, lite, ts, fnc), or a model name;
        - your model class, following the model contract (see meanMLP), named by its class;
        - a list of these, e.g. ["lite", MyNet]; a class named like a bundled model replaces
          it, wherever it is in the list.
    With `available`, the input names the data provides (e.g. ["fnc"]), a set keeps the models
    these inputs can feed, and a model named on its own that they can't feed raises an error.
    """
    def fed(model_cls):  # the data has every input it takes
        return available is None or set(input_names(model_cls)) <= set(available)

    if models is builtins.all:  # all, without quotes
        models = "all"
    selected = {}
    for item in models if isinstance(models, (list, tuple)) else [models]:
        if isinstance(item, str):
            names = MODEL_SETS.get(item, [item])
            unknown = [name for name in names if name not in MODELS]
            if unknown:
                raise KeyError(f"no models named {unknown}; available: {list(MODELS)}")
            if item in MODEL_SETS:  # a set keeps the models the inputs can feed
                names = [name for name in names if fed(MODELS[name])]
            for name in names:
                selected.setdefault(name, MODELS[name])  # a class of that name stays

        # your classes: the contract's forward and criterion
        elif isinstance(item, type) and hasattr(item, "forward") and hasattr(item, "criterion"):
            if item.__name__ in MODELS:
                warnings.warn(f"custom model {item.__name__} replaces the bundled one")
            selected[item.__name__] = item
        else:
            raise TypeError(f"custom model {item!r} needs to be a class with forward() and "
                            "criterion(); see ml4fmri.models.meanMLP for the contract")

    # models named on their own need inputs the data has
    missing = {name: input_names(cls) for name, cls in selected.items() if not fed(cls)}
    if missing:
        raise ValueError(f"models {list(missing)} take inputs the data lacks: {missing}; "
                         f"given: {sorted(available)}")
    if not selected:
        raise ValueError(f"none of the models {models!r} can run on the inputs "
                         f"{sorted(available)}")
    return selected


def cite(*models):
    """Return the BibTeX of the given models (names or classes; all bundled ones by default), deduplicated."""
    entries = {}
    for model in models or MODELS:
        model = MODELS[model] if isinstance(model, str) else model
        bib = getattr(sys.modules[model.__module__], "BIB", "").strip()
        if not bib:  # a custom model without one
            continue
        for entry in re.split(r"\n\s*(?=@)", bib):
            key = entry.split("{", 1)[1].split(",", 1)[0].strip()
            entries.setdefault(key, entry.strip())
    return "\n\n".join(entries.values()) + "\n"


__all__ = [*MODELS, "MODELS", "MODEL_SETS", "cite", "input_names", "select_models"]
