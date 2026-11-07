"""
Models of the ml4fmri package. Each module holds its paper's BibTeX as BIB;
cite() merges them. input_names() lists the batch fields a model takes.
"""

import re
import sys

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
    """List the batch fields a model class takes: its forward's arguments (LR: predict_proba's)."""
    method = getattr(model_cls, "forward", None) or model_cls.predict_proba
    return arg_names(method)[1:]  # without self


def cite(*models):
    """Return the BibTeX of the given models (names or classes; all bundled ones by default), deduplicated."""
    entries = {}
    for model in models or MODELS:
        model = MODELS[model] if isinstance(model, str) else model
        bib = sys.modules[model.__module__].BIB
        for entry in re.split(r"\n\s*(?=@)", bib.strip()):
            key = entry.split("{", 1)[1].split(",", 1)[0].strip()
            entries.setdefault(key, entry.strip())
    return "\n\n".join(entries.values()) + "\n"


__all__ = [*MODELS, "MODELS", "cite"]
