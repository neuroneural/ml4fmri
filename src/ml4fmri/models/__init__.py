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


def select_models(models, custom_models=None):
    """
    Return {name: model class}: the custom models first, then the bundled ones selected.
        - models: a set's name in MODEL_SETS (all, lite, ts, fnc), a model name, or a list
          of names;
        - custom_models: a model class or a list of them, following the model contract (see
          meanMLP); one named like a selected bundled model replaces it.
    """
    if models is builtins.all:  # all, without quotes
        models = "all"
    names = MODEL_SETS.get(models, [models]) if isinstance(models, str) else list(models)
    unknown = [name for name in names if name not in MODELS]
    if unknown:
        raise KeyError(f"no models named {unknown}; available: {list(MODELS)}")

    # custom models: classes with the contract's forward and criterion
    custom = custom_models if isinstance(custom_models, list) else [custom_models]
    selected = {}
    for model_cls in filter(None, custom):
        if not (isinstance(model_cls, type) and hasattr(model_cls, "forward")
                and hasattr(model_cls, "criterion")):
            raise TypeError(f"custom model {model_cls!r} needs to be a class with forward() "
                            "and criterion(); see ml4fmri.models.meanMLP for the contract")
        if model_cls.__name__ in names:
            warnings.warn(f"custom model {model_cls.__name__} replaces the bundled one")
        selected[model_cls.__name__] = model_cls
    selected.update({name: MODELS[name] for name in names if name not in selected})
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
