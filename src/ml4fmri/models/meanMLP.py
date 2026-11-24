"""
meanMLP: an MLP applied at every time point, with the logits averaged over time.

It is also the template for model modules, which hold:
    - BIB: the paper's BibTeX
    - OPTIMIZER: the paper's Adam settings, used under AdamW (the default) or Adam
    - __init__(input_size, output_size, **hyperparameters), defaults from the paper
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

    OPTIMIZER = {"lr": 0.005}

    def __init__(
            self,
            input_size: int,
            output_size: int,
            hidden_size: int = 160,
            dropout: float = 0.49,
    ):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, timeseries: torch.Tensor):
        return {"logits": self.mlp(timeseries).mean(1)}

    def criterion(self, logits, label):
        """Compute cross-entropy on the logits."""
        return cross_entropy(logits, label)
