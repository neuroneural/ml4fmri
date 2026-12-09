# pylint: disable=invalid-name, missing-function-docstring
"""
meanLSTM model module.

LSTM-based classifier with encoder output averaging, applicable to any time series.
BIB lists the papers that used it.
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

@InProceedings{early_LSTM_for_fMRI,
    author="Dvornek, Nicha C.
    and Ventola, Pamela
    and Pelphrey, Kevin A.
    and Duncan, James S.",
    editor="Wang, Qian
    and Shi, Yinghuan
    and Suk, Heung-Il
    and Suzuki, Kenji",
    title="Identifying Autism from Resting-State fMRI Using Long Short-Term Memory Networks",
    booktitle="Machine Learning in Medical Imaging",
    year="2017",
    publisher="Springer International Publishing",
    address="Cham",
    pages="362--370",
    isbn="978-3-319-67389-9",
    doi={10.1007/978-3-319-67389-9_42}
}
"""

class meanLSTM(nn.Module):
    """
    TIME SERIES MODEL

    LSTM model with temporal averaging for fMRI data from https://doi.org/10.1016/j.neuroimage.2024.120909.
    Similar in approach to the earlier LSTM model for fMRI from https://doi.org/10.1007/978-3-319-67389-9_42.
    Expected input shape: [batch_size, time_length, input_feature_size].
    Output: [batch_size, n_classes]
    """

    # tuned on UK Biobank sex classification for ml4fmri 2.0; 1.x defaults: hidden_size 210,
    # dropout 0.5, lr 4e-5
    OPTIMIZER = {"lr": 0.0003803, "weight_decay": 0.2638}
    SCHEDULER = {"warmup": 0.05, "min_factor": 0.2351}

    def __init__(
            self,
            input_size: int,
            output_size: int,
            hidden_size: int = 255,
            num_layers: int = 1,
            bidirectional: bool = True,
            dropout: float = 0.25,
    ):
        """
        Initialize meanLSTM model.
        Args:
            input_size (int): Size of the vector at each time step in the input time series. \
                Common to all models, for FNC models it is the number of nodes (width or length) in the FNC matrix.
            output_size (int): Number of classes for classification. \
                Common to all models.
            hidden_size (int, hyperparameter): LSTM hidden size. Defaults to 255.
            num_layers (int, hyperparameter): Number of LSTM layers. Defaults to 1.
            bidirectional (bool, hyperparameter): Whether to use a bidirectional LSTM. Defaults to True.
            dropout (float, hyperparameter): Dropout rate for classifier. Defaults to 0.25.
        """
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )
        self.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(
                2 * hidden_size if bidirectional else hidden_size,
                output_size,
            ),
        )

    def forward(self, timeseries):
        lstm_output, _ = self.lstm(timeseries)

        lstm_output = torch.mean(lstm_output, dim=1)

        logits = self.fc(lstm_output)

        return {"logits": logits}

    def criterion(self, logits, label):
        """Compute cross-entropy on the logits."""
        return cross_entropy(logits, label)
