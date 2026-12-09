# pylint: disable=invalid-name, missing-function-docstring, no-member
"""
Transformer model module.

Transformer-encoder based classifier, applicable to any time series.
BIB lists the papers that used it.
"""
import math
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

@article{attention_is_all_you_need,
    title={Attention Is All You Need},
    author={Ashish Vaswani and Noam Shazeer and Niki Parmar and Jakob Uszkoreit and Llion Jones and Aidan N. Gomez and Lukasz Kaiser and Illia Polosukhin},
    year={2023},
    journal={arXiv:1706.03762},
    url={https://arxiv.org/abs/1706.03762},
    doi={10.48550/arXiv.1706.03762}
}
"""


class Transformer(nn.Module):
    """
    TIME SERIES MODEL
    Transformer model for fMRI data from https://doi.org/10.1016/j.neuroimage.2024.120909.
    Expected input shape: [batch_size, time_length, input_feature_size].
    Output: [batch_size, n_classes]
    """

    OPTIMIZER = {"lr": 0.002}

    def __init__(self,
                 input_size: int,
                 output_size: int,
                 head_hidden_size: int = 20,
                 num_heads: int = 4,
                 num_layers: int = 2,
                 dropout: float = 0.3,
                 feedforward_size: int = 2048,
                 readout: str = "first",
    ):
        """
        Initialize Transformer model.
        Args:
            input_size (int): Size of the vector at each time step in the input time series.
            output_size (int): Number of classes for classification.
            head_hidden_size (int, hyperparameter): Size of each attention head. Defaults to 20.
            num_heads (int, hyperparameter): Number of attention heads. Defaults to 4.
            num_layers (int, hyperparameter): Number of transformer encoder layers. Defaults to 2.
            dropout (float, hyperparameter): Dropout rate for classifier. Defaults to 0.3.
            feedforward_size (int, hyperparameter): Width of each encoder layer's feed-forward
                block. Defaults to 2048, PyTorch's default.
            readout (str, hyperparameter): What the classifier reads: "first", the output at the
                first time point (the meanMLP paper's), or "cls", the output at a learned token
                placed before it. Defaults to "first".
        """

        super().__init__()

        hidden_size = head_hidden_size * num_heads
        if readout not in ("first", "cls"):
            raise ValueError(f"readout must be 'first' or 'cls', got {readout!r}")

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size, nhead=num_heads, dim_feedforward=feedforward_size,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.input_embed = nn.Linear(input_size, hidden_size)
        self.pos_encoder = PositionalEncoding(hidden_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_size)) if readout == "cls" else None

        self.clf = nn.Sequential(
            nn.Dropout(p=dropout), nn.Linear(hidden_size, output_size)
        )

    def forward(self, timeseries):
        input_embed = self.input_embed(timeseries)
        if self.cls_token is not None:  # the token takes the first position
            token = self.cls_token.expand(len(input_embed), -1, -1)
            input_embed = torch.cat([token, input_embed], dim=1)
        input_embed = self.pos_encoder(input_embed)

        tf_output = self.transformer(input_embed)
        tf_output = tf_output[:, 0, :]  # the token's output, or the first time point's

        logits = self.clf(tf_output)

        return {"logits": logits}

    def criterion(self, logits, label):
        """Compute cross-entropy on the logits."""
        return cross_entropy(logits, label)


class PositionalEncoding(nn.Module):
    """Positional encoding module"""

    def __init__(self, input_feature_size, max_seq_length=2048):
        super().__init__()

        # Create a matrix of shape (max_seq_length, input_feature_size)
        pe = torch.zeros(max_seq_length, input_feature_size)

        # Calculate the positional encoding
        position = torch.arange(0, max_seq_length, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, input_feature_size, 2, dtype=torch.float32)
            * -(math.log(10000.0) / input_feature_size)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: input_feature_size // 2])  # odd: one fewer
        # add a batch dimension: (1, max_seq_length, d_model); a transposed layout
        # here breaks DDP's buffer sync
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # expects data of size [batch_size, time_length, input_feature_size]
        return x + self.pe[:, : x.size(1), :]
