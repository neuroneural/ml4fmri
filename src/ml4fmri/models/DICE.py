# pylint: disable=invalid-name, missing-function-docstring
"""
DICE model module.

LSTM-based connectivity estimator and classifier, works with time series.
"""

import torch
from torch import nn
from torch.nn.functional import cross_entropy

from ..metrics import Metric


BIB = """


@article{dice,
    title = {Through the looking glass: Deep interpretable dynamic directed connectivity in resting {fMRI}},
    journal = {NeuroImage},
    volume = {264},
    pages = {119737},
    year = {2022},
    issn = {1053-8119},
    doi = {10.1016/j.neuroimage.2022.119737},
    url = {https://www.sciencedirect.com/science/article/pii/S1053811922008588},
    author = {Usman Mahmood and Zening Fu and Satrajit Ghosh and Vince Calhoun and Sergey Plis},
}
"""


class DICE(nn.Module):
    """
    TIME SERIES MODEL
    DICE model for fMRI data from https://doi.org/10.1016/j.neuroimage.2022.119737.
    Orig implementation: https://github.com/UsmanMahmood27/DICE.
    Expected input shape: [batch_size, time_length, input_feature_size].
    Output: [batch_size, n_classes]
    """

    # tuned on UK Biobank sex classification for ml4fmri 2.0; 1.x defaults: a bidirectional
    # LSTM of 50, clf_hidden_size 64, att_head_size 48, att_dropout 0, reg_param 1e-6, lr 2e-4
    OPTIMIZER = {"lr": 4.123e-05, "weight_decay": 0.01503}
    SCHEDULER = {"warmup": 0.25, "min_factor": 0.1444}
    # DDP option: some parameters get no gradient (only the attention's weights are used,
    # not its outputs), so DDP must not wait for them
    DDP = {"find_unused_parameters": True}

    def __init__(
        self,
        input_size: int,
        output_size: int,
        lstm_hidden_size: int = 48,
        lstm_num_layers: int = 1,
        lstm_bidirectional: bool = False,
        clf_hidden_size: int = 121,
        clf_num_layers: int = 0,
        att_heads: int = 1,
        att_head_size: int = 37,
        att_dropout: float = 0.7,
        reg_param: float = 1.867e-06,
    ):
        super().__init__()

        self.reg_param = reg_param  # L1 weight on the temporal attention, see criterion

        bidirectional = lstm_bidirectional
        self.lstm_output_size = lstm_hidden_size * 2 if bidirectional else lstm_hidden_size

        MHAtt_n_heads = att_heads
        MHAtt_hidden_size = att_heads * att_head_size
        MHAtt_dropout = att_dropout

        # LSTM - first block
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            bidirectional=bidirectional,
            batch_first=True,
        )

        # Classifier - last block
        clf = [
            nn.Linear(input_size**2, clf_hidden_size),
            nn.ReLU(),
        ]
        for _ in range(clf_num_layers):
            clf.append(nn.Linear(clf_hidden_size, clf_hidden_size))
            clf.append(nn.ReLU())
        clf.append(
            nn.Linear(clf_hidden_size, output_size),
        )
        self.clf = nn.Sequential(*clf)

        # Multihead attention - second block
        self.key_layer = nn.Sequential(
            nn.Linear(
                self.lstm_output_size,
                MHAtt_hidden_size,
            ),
        )
        self.value_layer = nn.Sequential(
            nn.Linear(
                self.lstm_output_size,
                MHAtt_hidden_size,
            ),
        )
        self.query_layer = nn.Sequential(
            nn.Linear(
                self.lstm_output_size,
                MHAtt_hidden_size,
            ),
        )
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=MHAtt_hidden_size,
            num_heads=MHAtt_n_heads,
            dropout=MHAtt_dropout,
            batch_first=True,
        )

        # Global Temporal Attention - third block
        self.upscale = 0.05
        self.upscale2 = 0.5

        self.HW = torch.nn.Hardswish()
        self.gta_embed = nn.Sequential(
            nn.Linear(
                input_size**2,
                round(self.upscale * input_size**2),
            ),
        )
        self.gta_norm = nn.Sequential(
            nn.BatchNorm1d(round(self.upscale * input_size**2)),
            nn.ReLU(),
        )
        self.gta_attend = nn.Sequential(
            nn.Linear(
                round(self.upscale * input_size**2),
                round(self.upscale2 * input_size**2),
            ),
            nn.ReLU(),
            nn.Linear(round(self.upscale2 * input_size**2), 1),
        )

        self.init_weight()

        # the loss terms, which an Experiment scores with its metrics
        self.metrics = {"loss_terms": Metric(per_batch_fn=self.loss_terms)}

    def init_weight(self):
        for module in (
            self.lstm,
            self.clf,
            self.query_layer,
            self.key_layer,
            self.value_layer,
            self.multihead_attn,
        ):
            for name, param in module.named_parameters():
                if "weight" in name:
                    nn.init.kaiming_normal_(param, mode="fan_in")

        for module in (
            self.gta_embed,
            self.gta_attend,
        ):
            for name, param in module.named_parameters():
                if "weight" in name and param.dim() > 1:
                    nn.init.kaiming_normal_(param, mode="fan_in")

    def gta_attention(self, x, node_axis=1):
        # x.shape: [batch_size; time_length; input_feature_size * input_feature_size]
        x_readout = x.mean(node_axis, keepdim=True)
        x_readout = x * x_readout

        a = x_readout.shape[0]
        b = x_readout.shape[1]
        x_readout = x_readout.reshape(-1, x_readout.shape[2])
        x_embed = self.gta_norm(self.gta_embed(x_readout))
        x_graphattention = (self.gta_attend(x_embed).squeeze()).reshape(a, b)
        x_graphattention = self.HW(x_graphattention.reshape(a, b))
        return (x * (x_graphattention.unsqueeze(-1))).mean(node_axis)

    def multi_head_attention(self, x):
        # x.shape: [time_length * batch_size; input_feature_size; lstm_hidden_size]
        key = self.key_layer(x)
        value = self.value_layer(x)
        query = self.query_layer(x)

        attn_output, attn_output_weights = self.multihead_attn(key, value, query)

        return attn_output, attn_output_weights

    def forward(self, timeseries):
        B, T, C = timeseries.shape  # [batch_size, time_length, input_feature_size]

        # 1. pass input to LSTM; treat each channel as an independent single-feature time series
        x = timeseries.permute(0, 2, 1)  # x.shape: [batch_size; input_feature_size; time_length]
        x = x.reshape(B * C, T, 1)  # x.shape: [batch_size * n_channels; time_length; 1]
        ##########################
        lstm_output, _ = self.lstm(x)
        # lstm_output.shape: [batch_size * input_feature_size; time_length; lstm_hidden_size]
        ##########################
        lstm_output = lstm_output.reshape(B, C, T, self.lstm_output_size)
        # lstm_output.shape: [batch_size; input_feature_size; time_length; lstm_hidden_size]

        # 2. pass lstm_output at each time point to multihead attention to reveal spatial connctions
        lstm_output = lstm_output.permute(2, 0, 1, 3)
        # lstm_output.shape: [time_length; batch_size; input_feature_size; lstm_hidden_size]
        lstm_output = lstm_output.reshape(T * B, C, self.lstm_output_size)
        # lstm_output.shape: [time_length * batch_size; input_feature_size; lstm_hidden_size]
        ##########################
        _, attn_weights = self.multi_head_attention(lstm_output)
        # attn_weights.shape: [time_length * batch_size; input_feature_size; input_feature_size]
        ##########################
        attn_weights = attn_weights.reshape(T, B, C, C)
        # attn_weights.shape: [time_length; batch_size; input_feature_size; input_feature_size]
        attn_weights = attn_weights.permute(1, 0, 2, 3)
        # attn_weights.shape: [batch_size; time_length; input_feature_size; input_feature_size]

        # 3. pass attention weights to a global temporal attention to obrain global graph
        attn_weights = attn_weights.reshape(B, T, -1)
        # attn_weights.shape: [batch_size; time_length; input_feature_size * input_feature_size]
        ##########################
        FC = self.gta_attention(attn_weights)
        # FC.shape: [batch_size; input_feature_size * input_feature_size]
        ##########################

        # 4. Pass learned graph to the classifier to get predictions
        logits = self.clf(FC)
        # logits.shape: [batch_size; n_classes]

        return {"logits": logits}

    def loss_terms(self, logits, label):
        """Compute cross-entropy and L1 on the global temporal attention weights (no biases)."""
        reg = sum(
            p.abs().sum()
            for module in (self.gta_embed, self.gta_attend)
            for name, p in module.named_parameters()
            if "bias" not in name
        )
        return {"loss_ce": cross_entropy(logits, label), "loss_l1": self.reg_param * reg}

    def criterion(self, logits, label):
        """Sum the loss terms into the loss to backpropagate."""
        return sum(self.loss_terms(logits, label).values())
