# pylint: disable=invalid-name, missing-function-docstring
"""
MILC model module.

CNN+LSTM model for fMRI data, can work with any time series.
"""

import torch
from torch import nn
from torch.nn.functional import cross_entropy, softmax
from types import SimpleNamespace

from ..metrics import Metric


BIB = """


@inproceedings{wholeMILC,
    author = {Mahmood, Usman and Rahman, Md Mahfuzur and Fedorov, Alex and Lewis, Noah and Fu, Zening and Calhoun, Vince D. and Plis, Sergey M.},
    title = {Whole MILC: Generalizing Learned Dynamics Across Tasks, Datasets, and Populations},
    year = {2020},
    isbn = {978-3-030-59727-6},
    publisher = {Springer-Verlag},
    address = {Berlin, Heidelberg},
    url = {https://doi.org/10.1007/978-3-030-59728-3_40},
    doi = {10.1007/978-3-030-59728-3_40},
    booktitle = {Medical Image Computing and Computer Assisted Intervention – MICCAI 2020: 23rd International Conference, Lima, Peru, October 4–8, 2020, Proceedings, Part VII},
    pages = {407–417},
    numpages = {11},
    keywords = {Resting state fMRI., Deep learning, Self-supervised, Transfer learning},
    location = {Lima, Peru}
}
"""


class MILC(nn.Module):
    """
    TIME SERIES MODEL
    MILC model for fMRI data from https://doi.org/10.48550/arXiv.2007.16041.
    Orig implementation: https://github.com/UsmanMahmood27/MILC.
    Expected input shape: [batch_size, time_length, input_feature_size]; windows are cut in forward.
    Output: [batch_size, n_classes]
    """

    # tuned on UK Biobank sex classification for ml4fmri 2.0; 1.x defaults: lstm_hidden_size 100,
    # reg_param 1e-5, lr 2e-4
    OPTIMIZER = {"lr": 0.0006765, "eps": 1e-5, "weight_decay": 0.01741}
    SCHEDULER = {"warmup": 0.25, "min_factor": 0.04805}

    def __init__(
        self,
        input_size: int,
        output_size: int,
        window_size: int = 20,
        window_shift: int = 10,
        lstm_input_size: int = 256,
        lstm_hidden_size: int = 119,
        lstm_layers: int = 1,
        reg_param: float = 0.0005607,
    ):
        """
        Initialize MILC; lstm_hidden_size is its LSTM's size in each of its two directions,
        so the LSTM outputs twice that (100 gives the original 200).
        """
        super().__init__()

        self.reg_param = reg_param  # L1 weight on the LSTM and attention, see criterion
        self.window_size, self.window_shift = window_size, window_shift

        model_cfg = {
            "data_params": {
                "input_size": input_size,
                "output_size": output_size,
                "window_size": window_size,
                "window_shift": window_shift,
            },
            "lstm": {
                "input_feature_size": lstm_input_size,
                "hidden_size": lstm_hidden_size,
                "n_layers": lstm_layers,
            },
        }
        def dict_to_namespace(d):
            """Convert nested dict to nested SimpleNamespace"""
            if isinstance(d, dict):
                return SimpleNamespace(**{k: dict_to_namespace(v) for k, v in d.items()})
            return d

        model_cfg = dict_to_namespace(model_cfg)


        self.encoder = NatureOneCNN(model_cfg)
        self.lstm = LSTM(model_cfg)
        lstm_output_size = 2 * lstm_hidden_size  # its two directions, concatenated
        self.attn = nn.Sequential(
            nn.Linear(2 * lstm_output_size, 128),  # a window's output beside the last one's
            nn.ReLU(),
            nn.Linear(128, 1),
        )

        self.decoder = nn.Sequential(
            nn.Linear(lstm_output_size, lstm_output_size),
            nn.ReLU(),
            nn.Linear(lstm_output_size, model_cfg.data_params.output_size),
        )

        self.init_weight()

        # the loss terms, which an Experiment scores with its metrics
        self.metrics = {"loss_terms": Metric(per_batch_fn=self.loss_terms)}

    def init_weight(self):
        for name, param in self.decoder.named_parameters():
            if "weight" in name:
                nn.init.xavier_normal_(param, gain=0.65)
        for name, param in self.attn.named_parameters():
            if "weight" in name:
                nn.init.xavier_normal_(param, gain=0.65)

    def get_attention(self, x):
        B, N, H = x.shape

        # last window embedding per sample: (B, 1, H) so it can broadcast across N
        x_last = x[:, -1:, :]                       # (B, 1, H)

        # Concatenate [x_i, x_last] for every i in a vectorized way: (B, N, 2H)
        pairs = torch.cat([x, x_last.expand(-1, N, -1)], dim=-1)

        # MLP over last dim (nn.Linear handles (..., in_features))
        weights = self.attn(pairs).squeeze(-1)      # (B, N)

        # Normalize across windows
        weights = softmax(weights, dim=1)           # (B, N)

        # Weighted sum across windows -> (B, H)
        # (B,N,H) * (B,N,1) -> sum over N
        attended = (x * weights.unsqueeze(-1)).sum(dim=1)
        return attended

    def forward(self, timeseries):
        # [batch_size, time, features] -> overlapping windows [batch_size, n_windows, features, window]
        x = timeseries.unfold(1, self.window_size, self.window_shift)
        bs, nw, fs, ws = x.shape

        encoder_output = self.encoder(x.reshape(-1, fs, ws))
        encoder_output = encoder_output.view(bs, nw, -1)

        lstm_output = self.lstm(encoder_output)

        attention_output = self.get_attention(lstm_output)

        logits = self.decoder(attention_output)

        return {"logits": logits}

    def loss_terms(self, logits, label):
        """Compute cross-entropy and L1 on the LSTM and attention weights (biases excluded)."""
        reg = sum(
            p.abs().sum()
            for module in (self.lstm, self.attn)
            for name, p in module.named_parameters()
            if "bias" not in name
        )
        return {"loss_ce": cross_entropy(logits, label), "loss_l1": self.reg_param * reg}

    def criterion(self, logits, label):
        """Sum the loss terms into the loss to backpropagate."""
        return sum(self.loss_terms(logits, label).values())


class LSTM(nn.Module):
    """Bidirectional LSTM for classifying subjects."""

    def __init__(self, model_cfg):
        super().__init__()
        input_size = model_cfg.lstm.input_feature_size
        self.hidden_size = model_cfg.lstm.hidden_size
        n_layers = model_cfg.lstm.n_layers

        self.lstm = nn.LSTM(
            input_size,
            self.hidden_size,
            num_layers=n_layers,
            bidirectional=True,
            batch_first=True,
        )

        self.init_weight()

    def init_weight(self):
        for name, param in self.lstm.named_parameters():
            if "weight" in name:
                nn.init.xavier_normal_(param, gain=0.65)  # 0.65 is default gain

    def forward(self, x):
        lstm_output, _ = self.lstm(x)
        return lstm_output


class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.shape[0], -1)


class NatureOneCNN(nn.Module):
    def __init__(self, model_cfg):
        super().__init__()

        # original feature size is treated as a number of channels of a 1D image
        feature_size = model_cfg.data_params.input_size
        # 1D image has size of the window time length
        window_size = model_cfg.data_params.window_size
        # encoder output is passed to LSTM
        output_size = model_cfg.lstm.input_feature_size

        # calculate CNN layers output
        cnn_output_size = window_size - 3
        cnn_output_size = cnn_output_size - 3
        cnn_output_size = cnn_output_size - 2
        final_conv_size = 200 * cnn_output_size

        self.cnn = nn.Sequential(
            self.init_module(nn.Conv1d(feature_size, 64, 4, stride=1)),
            nn.ReLU(),
            self.init_module(nn.Conv1d(64, 128, 4, stride=1)),
            nn.ReLU(),
            self.init_module(nn.Conv1d(128, 200, 3, stride=1)),
            nn.ReLU(),
            Flatten(),
            self.init_module(nn.Linear(final_conv_size, output_size)),
        )

    def init_module(self, module):
        # weight_init
        nn.init.orthogonal_(module.weight.data, gain=nn.init.calculate_gain("relu"))
        # bias_init
        nn.init.constant_(module.bias.data, 0)

        return module

    def forward(self, inputs):
        return self.cnn(inputs)
