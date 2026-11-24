# pylint: disable=invalid-name, missing-function-docstring
"""
Glacier model module.

Transformer-based connectivity estimator and classifier, works with any time series.
"""

import torch
from torch import nn
from torch.nn.functional import cross_entropy
from types import SimpleNamespace

from ..metrics import Metric


BIB = """


@INPROCEEDINGS{glacier,
    author={Mahmood, Usman and Fu, Zening and Calhoun, Vince and Plis, Sergey},
    booktitle={ICASSP 2023 - 2023 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
    title={Glacier: Glass-Box Transformer for Interpretable Dynamic Neuroimaging},
    year={2023},
    pages={1-5},
    doi={10.1109/ICASSP49357.2023.10097126}
}
"""


class Glacier(nn.Module):
    """
    TIME SERIES MODEL

    Glacier model from https://doi.org/10.1109/icassp49357.2023.10097126.
    Original: https://github.com/UsmanMahmood27/Glacier.
    Expected input shape: [batch_size, time_length, input_feature_size].
    Output: logits [batch_size, n_classes].
    """

    OPTIMIZER = {"lr": 2e-4}
    # DDP option: some parameters get no gradient (only the attention's weights are used,
    # not its outputs), so DDP must not wait for them
    DDP = {"find_unused_parameters": True}

    def __init__(
        self,
        input_size: int,
        output_size: int,
        embedding_size: int = 48,
        n_heads: int = 2,
        n_heads_temporal: int = 2,
        transformer_ff: int = 100,
        transformer_dropout: float = 0.1,
        gta_upscale: float = 0.05,
        gta_upscale2: float = 0.5,
        reg_param: float = 1e-7,
    ):
        super().__init__()

        # ---- Minimal config (kept as a dict, pruned of unused keys) ----
        model_cfg = {
            "input_size": input_size,
            "output_size": output_size,

            "embedding_size": embedding_size,      # per-time scalar -> embedding dim
            "n_heads": n_heads,              # spatial MHA heads (across ROIs)
            "n_heads_temporal": n_heads_temporal,     # temporal Transformer heads
            "transformer_ff": transformer_ff,     # feed-forward size in Transformer layer
            "transformer_dropout": transformer_dropout,
            "gta_upscale": gta_upscale,       # GTA bottleneck ratios
            "gta_upscale2": gta_upscale2,
        }
        model_cfg = SimpleNamespace(**model_cfg)

        self.reg_param = reg_param  # L1 weight on the GTA blocks, see criterion

        # Aliases
        C = model_cfg.input_size
        E = model_cfg.embedding_size
        H_spatial = model_cfg.n_heads
        H_temporal = model_cfg.n_heads_temporal

        # ---- Final classifier on FC matrices ----
        self.encoder = NatureCNN(model_cfg)  # flattens CxC -> MLP -> output_size

        # ---- Embedding / temporal encoder ----
        # Map each scalar x[t, roi] -> R^E
        self.embedder = nn.Sequential(
            nn.Linear(1, E),
            nn.Sigmoid(),
        )

        # Temporal transformer (over sequence length W), batch_first to avoid permutes
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=E,
            nhead=H_temporal,
            dim_feedforward=model_cfg.transformer_ff,
            dropout=model_cfg.transformer_dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=1)

        # Project temporal embeddings to concatenated per-head space for spatial MHA
        self.up_sample = nn.Linear(E, E * H_spatial)

        # Per-ROI positional embedding for spatial attention (broadcast over batches & timesteps)
        self.position_embeddings_rois = nn.Parameter(torch.zeros(1, C, E * H_spatial))
        self.position_embeddings_rois_dropout = nn.Dropout(0.1)

        # Spatial multi-head attention across ROIs (per time step)
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=E * H_spatial,
            num_heads=H_spatial,
            batch_first=True,  # (N, S, E)
        )

        # ---- Global Temporal Attention (GTA) over time on flattened CxC ----
        self.upscale = model_cfg.gta_upscale
        self.upscale2 = model_cfg.gta_upscale2
        FC_dim = C * C

        self.HW = nn.Hardswish()
        self.gta_embed = nn.Linear(FC_dim, round(self.upscale * FC_dim))
        self.gta_norm = nn.Sequential(
            nn.BatchNorm1d(round(self.upscale * FC_dim)),
            nn.ReLU(),
        )
        self.gta_attend = nn.Sequential(
            nn.Linear(round(self.upscale * FC_dim), round(self.upscale2 * FC_dim)),
            nn.ReLU(),
            nn.Linear(round(self.upscale2 * FC_dim), 1),
        )
        self.gta_dropout = nn.Dropout(0.35)

        # the loss terms, which an Experiment scores with its metrics
        self.metrics = {"loss_terms": Metric(per_batch_fn=self.loss_terms)}

    # ---- GTA pooling over time ----
    def gta_attention(self, x):
        """
        x: [B, W, C*C]  (flattened FC per time)
        Returns: FC_pooled [B, C*C]
        """
        # readout gate emphasizing time steps correlated with mean over time
        x_readout = x.mean(1, keepdim=True)   # [B, 1, C*C]
        x_readout = x * x_readout             # [B, W, C*C]

        B, W, F = x_readout.shape
        x_embed = self.gta_embed(x_readout.reshape(B * W, F))
        x_embed = self.gta_norm(x_embed)
        gate = self.gta_attend(x_embed).view(B, W)   # [B, W]
        gate = self.HW(gate)
        gate = self.gta_dropout(gate)

        # weighted mean over time
        return (x * gate.unsqueeze(-1)).mean(1)

    # ---- Spatial multi-head attention over ROIs at a single time ----
    def multi_head_attention(self, x):
        """
        x: [N, C, E*H] with batch_first=True (N = W*B)
        returns:
            attn_output: [N, C, E*H]
            attn_weights: [N, C, C] (averaged over heads)
        """
        attn_output, attn_weights = self.multihead_attn(x, x, x, need_weights=True, average_attn_weights=True)
        return attn_output, attn_weights

    def forward(self, timeseries):
        """
        timeseries: [B, W, C]
        """
        B, W, C = timeseries.shape

        # 1) Scalar -> embedding per ROI
        # [B, W, C] -> [B*C, W, 1] -> embed -> [B*C, W, E]
        x = timeseries.permute(0, 2, 1).contiguous().view(B * C, W, 1)
        x = self.embedder(x)  # [B*C, W, E]

        # 2) Temporal transformer per ROI across time (batch_first)
        x = self.transformer_encoder(x)  # [B*C, W, E]

        # 3) Prepare for spatial attention (per time step)
        # reshape back to [B, C, W, E] then to [B, W, C, E]
        x = x.view(B, C, W, -1).permute(0, 2, 1, 3).contiguous()  # [B, W, C, E]
        x = self.up_sample(x)  # [B, W, C, E*H_spatial]

        # Add per-ROI positional embeddings, then merge (B,W) as batch
        pos = self.position_embeddings_rois  # [1, C, E*H]
        x = self.position_embeddings_rois_dropout(x + pos)  # broadcast over B,W
        x = x.view(B * W, C, -1)  # [B*W, C, E*H]

        # 4) Spatial attention per time step -> attention weights (FC per time)
        _, attn_weights = self.multi_head_attention(x)  # attn_weights: [B*W, C, C]
        attn_weights = attn_weights.view(B, W, C, C)    # [B, W, C, C]

        # 5) GTA temporal pooling over flattened FCs
        attn_flat = attn_weights.view(B, W, C * C)      # [B, W, C*C]
        FC = self.gta_attention(attn_flat)              # [B, C*C]

        # 6) Classifier over FC
        FC_square = FC.view(B, C, C)                    # [B, C, C]
        logits = self.encoder(FC_square.unsqueeze(1))   # [B, output_size]

        return {"logits": logits}

    def loss_terms(self, logits, label):
        """Compute cross-entropy and L1 on the GTA weights (biases excluded)."""
        reg = sum(
            p.abs().sum()
            for module in (self.gta_embed, self.gta_attend)
            for name, p in module.named_parameters()
            if p.requires_grad and "bias" not in name
        )
        return {"loss_ce": cross_entropy(logits, label), "loss_l1": self.reg_param * reg}

    def criterion(self, logits, label):
        """Sum the loss terms into the loss to backpropagate."""
        return sum(self.loss_terms(logits, label).values())


class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)


class NatureCNN(nn.Module):
    def __init__(self, model_cfg):
        super().__init__()
        C = model_cfg.input_size
        out = model_cfg.output_size
        self.final_conv_size = C * C
        self.main = nn.Sequential(
            Flatten(),
            nn.Linear(self.final_conv_size, 64),
            nn.ReLU(),
            nn.Linear(64, out),
        )

    def forward(self, inputs, fmaps: bool = False):
        return self.main(inputs)
