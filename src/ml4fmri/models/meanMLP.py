"""
meanMLP: an MLP applied at every time point, with the logits averaged over time.

It is also the template for model modules, which hold:
    - BIB: the paper's BibTeX
    - OPTIMIZER: Adam settings, used under AdamW (the default) or Adam; SCHEDULER: warmup and
      min_factor of the cosine schedule (the default), for a model that needs its own
    - __init__(input_size, output_size, **hyperparameters), defaults tuned on UK Biobank where
      tuning helped (ml4fmri 2.0), else the paper's
    - forward(timeseries and/or fnc) -> {"logits": ..., plus what the loss needs}: argument
      names are batch fields (see ml4fmri.data), and the returned keys join the batch
    - criterion(...) -> the loss to backpropagate, one tensor, with arguments named like
      outputs and batch fields (logits, label)
    - loss_terms(...) -> {"loss_<term>": tensor}, only for a loss with several terms:
      criterion returns their sum
    - self.metrics (optional): {name: Metric} an Experiment scores the model with, e.g.
      {"loss_terms": Metric(per_batch_fn=self.loss_terms)}
    - DDP: DistributedDataParallel options, only for models with parameters outside the loss
"""

import torch
from torch import nn
from torch.nn.functional import cross_entropy

BIB = """
@article{meanMLP,
    title = {A simple but tough-to-beat baseline for fMRI time-series classification},
    journal = {NeuroImage},
    volume = {303},
    pages = {120909},
    year = {2024},
    issn = {1053-8119},
    doi = {10.1016/j.neuroimage.2024.120909},
    url = {https://www.sciencedirect.com/science/article/pii/S1053811924004063},
    author = {Pavel Popov and Usman Mahmood and Zening Fu and Carl Yang and Vince Calhoun and Sergey Plis},
}
"""


class meanMLP(nn.Module):
    """
    Time-series model: [batch, time, features] -> logits [batch, classes].
    https://doi.org/10.1016/j.neuroimage.2024.120909
    """

    # tuned on UK Biobank sex classification for ml4fmri 2.0; 1.x defaults: hidden_size 160,
    # dropout 0.49, lr 0.005
    OPTIMIZER = {"lr": 0.002089, "weight_decay": 0.0008554}
    SCHEDULER = {"warmup": 0.05, "min_factor": 0.008013}

    def __init__(
            self,
            input_size: int,
            output_size: int,
            hidden_size: int = 210,
            dropout: float = 0.25,
            num_layers: int = 0,
    ):
        """
        Build the MLP: a hidden layer of hidden_size, then num_layers more of the same layer,
        each added to its input (none by default, as in the paper), then the output layer.
        The paper code's extra layers added their input before the ReLU and dropout.
        """
        super().__init__()
        layers = [
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(p=dropout),
        ]
        for _ in range(num_layers):  # more of the same layer, each added to its input
            layers.append(Residual(
                nn.Linear(hidden_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
                nn.Dropout(p=dropout),
            ))
        self.mlp = nn.Sequential(*layers, nn.Linear(hidden_size, output_size))

    def forward(self, timeseries: torch.Tensor):
        return {"logits": self.mlp(timeseries).mean(1)}

    def criterion(self, logits, label):
        """Compute cross-entropy on the logits."""
        return cross_entropy(logits, label)


class Residual(nn.Module):
    """Layers whose output is added to their input (a skip connection)."""

    def __init__(self, *layers):
        super().__init__()
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.layers(x)
