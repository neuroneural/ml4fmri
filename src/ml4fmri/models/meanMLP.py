"""
meanMLP: an MLP applied at every time point, with the logits averaged over time.

It is also the template for model modules, which hold:
    - BIB: the paper's BibTeX
    - INPUTS: names of the inputs forward() takes, in order: "timeseries", "fnc" (see ml4fmri.data)
    - OUTPUTS: names of what forward() returns, only when it's more than ("logits",)
    - OPTIMIZER: the paper's Adam settings
    - __init__(input_size, output_size, **hyperparameters), defaults from the paper
    - forward(*inputs) -> logits, or a tuple named by OUTPUTS when the loss needs more
    - criterion(...) -> loss, with arguments named like outputs and batch fields (logits,
      label), only where cross-entropy isn't the loss
    - DDP: DistributedDataParallel options, only for models with parameters outside the loss
"""

import torch
from torch import nn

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

    INPUTS = ("timeseries",)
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

    def forward(self, x: torch.Tensor):
        return self.mlp(x).mean(1)
