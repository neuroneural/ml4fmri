# pylint: disable=invalid-name, missing-function-docstring, missing-class-docstring, unused-argument, too-few-public-methods, no-member, too-many-arguments, line-too-long, too-many-instance-attributes
"""
BrainNetCNN model module.

Works with FNC data.
"""

from torch.nn import functional as F
from torch import nn
from torch.nn.functional import cross_entropy
import torch


BIB = """


@article{brainnetcnn,
    title = {BrainNetCNN: Convolutional neural networks for brain networks; towards predicting neurodevelopment},
    journal = {NeuroImage},
    volume = {146},
    pages = {1038-1049},
    year = {2017},
    issn = {1053-8119},
    doi = {10.1016/j.neuroimage.2016.09.046},
    url = {https://www.sciencedirect.com/science/article/pii/S1053811916305237},
    author = {Jeremy Kawahara and Colin J. Brown and Steven P. Miller and Brian G. Booth and Vann Chau and Ruth E. Grunau and Jill G. Zwicker and Ghassan Hamarneh},
}
"""


class BrainNetCNN(nn.Module):
    """
    FNC MODEL

    BrainNetCNN model from https://doi.org/10.1016/j.neuroimage.2016.09.046.
    Orig implementation: https://github.com/Wayfear/BrainNetworkTransformer.
    Expected input shape: [batch_size, input_feature_size, input_feature_size].
    Output: [batch_size, n_classes]
    """

    # tuned on UK Biobank sex classification for ml4fmri 2.0; 1.x defaults: lr and weight
    # decay 1e-4
    OPTIMIZER = {"lr": 0.0004743, "weight_decay": 0.09549}
    SCHEDULER = {"warmup": 0.0, "min_factor": 0.004159}
    def __init__(self,
                 input_size: int,
                 output_size: int
        ):
        super().__init__()

        self.in_planes = 1
        self.d = input_size

        self.e2econv1 = E2EBlock(1, 32, self.d, bias=True)
        self.e2econv2 = E2EBlock(32, 64, self.d, bias=True)
        self.E2N = torch.nn.Conv2d(64, 1, (1, self.d))
        self.N2G = torch.nn.Conv2d(1, 256, (self.d, 1))
        self.dense1 = torch.nn.Linear(256, 128)
        self.dense2 = torch.nn.Linear(128, 30)
        self.dense3 = torch.nn.Linear(30, output_size)

    def forward(self, fnc: torch.Tensor):
        node_feature = fnc.unsqueeze(dim=1)
        out = F.leaky_relu(self.e2econv1(node_feature), negative_slope=0.33)
        out = F.leaky_relu(self.e2econv2(out), negative_slope=0.33)
        out = F.leaky_relu(self.E2N(out), negative_slope=0.33)
        out = F.dropout(F.leaky_relu(self.N2G(out), negative_slope=0.33), p=0.5,
                        training=self.training)  # F.dropout drops by default, in eval too
        out = out.view(out.size(0), -1)
        out = F.dropout(F.leaky_relu(self.dense1(out), negative_slope=0.33), p=0.5,
                        training=self.training)
        out = F.dropout(F.leaky_relu(self.dense2(out), negative_slope=0.33), p=0.5,
                        training=self.training)
        logits = F.leaky_relu(self.dense3(out), negative_slope=0.33)

        return {"logits": logits}

    def criterion(self, logits, label):
        """Compute cross-entropy on the logits."""
        return cross_entropy(logits, label)


class E2EBlock(torch.nn.Module):
    """E2Eblock."""

    def __init__(self, in_planes, planes, roi_num, bias=True):
        super().__init__()
        self.d = roi_num
        self.cnn1 = torch.nn.Conv2d(in_planes, planes, (1, self.d), bias=bias)
        self.cnn2 = torch.nn.Conv2d(in_planes, planes, (self.d, 1), bias=bias)

    def forward(self, x):
        a = self.cnn1(x)
        b = self.cnn2(x)
        return torch.cat([a] * self.d, 3) + torch.cat([b] * self.d, 2)
