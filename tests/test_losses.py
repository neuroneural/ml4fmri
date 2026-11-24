"""losses: the registered losses, alone and named in an Experiment's config."""
import torch
import torch.nn.functional as F

from ml4fmri.data import ArrayDataset
from ml4fmri.experiment import Experiment
from ml4fmri.losses import LOSSES, balanced_cross_entropy, cross_entropy
from ml4fmri.splits import make_splits

LOGITS = torch.randn(10, 3, generator=torch.Generator().manual_seed(0))
LABEL = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 2, 2])  # class 0 six times as common


def test_cross_entropy_options():
    assert torch.isclose(cross_entropy(LOGITS, LABEL), F.cross_entropy(LOGITS, LABEL))
    weighted = F.cross_entropy(LOGITS, LABEL, weight=torch.tensor([1.0, 3.0, 3.0]))
    assert torch.isclose(cross_entropy(LOGITS, LABEL, weight=[1.0, 3.0, 3.0]), weighted)


def test_balanced_cross_entropy_weighs_classes_equally():
    losses = F.cross_entropy(LOGITS, LABEL, reduction="none")
    per_class = torch.stack([losses[LABEL == c].mean() for c in range(3)])
    assert torch.isclose(balanced_cross_entropy(LOGITS, LABEL), per_class.mean())

    # on a batch with equal class counts, it is plain cross-entropy
    even = torch.tensor([0, 1, 2] * 3)
    assert torch.isclose(balanced_cross_entropy(LOGITS[:9], even),
                         F.cross_entropy(LOGITS[:9], even))


def test_losses_are_named_in_the_config(toy_data):
    X, y = toy_data
    config = {
        "model": {"name": "meanMLP", "params": {"input_size": X.shape[2], "output_size": 2}},
        "loss": {"name": "cross_entropy", "params": {"weight": [1.0, 2.0]}},
        "experiment": {"epochs": 1},
    }
    dataset = ArrayDataset(make_splits(y, n_folds=3), timeseries=X, label=y)
    exp = Experiment(config, dataset)
    assert exp.loss_fn is LOSSES["cross_entropy"]
    assert exp.config.loss.params.label_smoothing == 0.0  # its defaults are recorded
    assert "test_loss" in exp.fit(0)["tests"][0]
