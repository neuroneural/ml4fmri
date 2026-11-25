# pylint: disable=invalid-name, missing-function-docstring, missing-class-docstring, unused-argument, too-few-public-methods, no-member, too-many-arguments, line-too-long, too-many-instance-attributes, too-many-locals
"""
FBNetGen model module.

Works simultaneously with time series and FNC data.
"""

from types import SimpleNamespace
import numpy as np

from torch.nn.functional import softmax, cross_entropy
from torch import nn
from torch.nn import Conv1d, MaxPool1d, Linear, GRU
import torch

from ..metrics import Metric


BIB = """


@inproceedings{fbnetgen,
    title={{FBNETGEN}: Task-aware {GNN}-based f{MRI} Analysis via Functional Brain Network Generation},
    author={Xuan Kan and Hejie Cui and Joshua Lukemire and Ying Guo and Carl Yang},
    booktitle={Medical Imaging with Deep Learning},
    year={2022},
    url={https://openreview.net/forum?id=oWFphg2IKon}
}
"""


class FBNetGen(nn.Module):
    """
    TIME SERIES + FNC model
    FBNetGen model for fMRI data from https://doi.org/10.48550/arXiv.2205.12465
    Original code: https://github.com/Wayfear/BrainNetworkTransformer

    Expected input shape: [batch_size, time_length, input_feature_size] for time series, [batch_size, input_feature_size, input_feature_size] for FNC.
    Output: logits [batch_size, n_classes], learned graphs [batch_size, nodes, nodes]
    """

    OPTIMIZER = {"lr": 1e-4, "weight_decay": 1e-4}
    def __init__(
        self,
        input_size,
        output_size,
        extractor_type="gru",
        embedding_size=16,
        window_size=4,
        num_gru_layers=4,
        graph_generation="product",
        group_loss=True,
        sparsity_loss=True,
        sparsity_loss_weight=0.1,
        time_length=None,
    ):
        """
        Initialize FBNetGen model.
        Args:
            input_size (int): Size of the vector at each time step in the input time series. \
                Common to all models, for FNC models it is the number of nodes (width or length) in the FNC matrix.
            output_size (int): Number of classes for classification. \
                Common to all models.
            The rest are FBNetGen hyperparameters; time_length is needed only by the "cnn" extractor.
            The "gru" extractor reads the time series in windows of window_size time points,
            dropping the last ones that don't fill a window.
            sparsity_loss_weight weighs the mean absolute graph entry; the original code weighs
            their sum (1e-4 x sum, about 18 x mean for 64 subjects and 53 regions).
        """

        super().__init__()

        self.loss_terms = FBNetGenLoss(group_loss, sparsity_loss, sparsity_loss_weight)

        # the loss terms, which an Experiment scores with its metrics
        self.metrics = {"loss_terms": Metric(per_batch_fn=self.loss_terms)}

        model_cfg = SimpleNamespace(
            extractor_type=extractor_type,
            embedding_size=embedding_size,
            window_size=window_size,
            graph_generation=graph_generation,
            num_gru_layers=num_gru_layers,
            timeseries_sz=time_length,
            node_sz=input_size,
            node_feature_sz=input_size,
            output_size=output_size,
        )

        assert model_cfg.extractor_type in ["cnn", "gru"]
        assert model_cfg.graph_generation in ["linear", "product"]

        self.graph_generation = model_cfg.graph_generation
        if model_cfg.extractor_type == "cnn":
            self.extract = ConvKRegion(
                out_size=model_cfg.embedding_size,
                kernel_size=model_cfg.window_size,
                time_series=model_cfg.timeseries_sz,
            )
        elif model_cfg.extractor_type == "gru":
            self.extract = GruKRegion(
                out_size=model_cfg.embedding_size,
                kernel_size=model_cfg.window_size,
                layers=model_cfg.num_gru_layers,
            )
        if self.graph_generation == "linear":
            self.emb2graph = Embed2GraphByLinear(
                model_cfg.embedding_size, roi_num=model_cfg.node_sz
            )
        elif self.graph_generation == "product":
            self.emb2graph = Embed2GraphByProduct(
                model_cfg.embedding_size, roi_num=model_cfg.node_sz
            )

        self.predictor = GNNPredictor(
            model_cfg.node_feature_sz,
            roi_num=model_cfg.node_sz,
            n_classes=model_cfg.output_size,
        )

    def forward(self, timeseries, fnc):
        """
        Args:
            timeseries: fMRI time series, shape (B, T, D)
            fnc: FNC matrices derived from time series, shape (B, D, D)
        """
        time_series = timeseries.transpose(1, 2)

        x = self.extract(time_series)
        x = softmax(x, dim=-1)
        m = self.emb2graph(x)

        logits = self.predictor(m, fnc)
        return {"logits": logits, "graph": m}

    def criterion(self, logits, graph, label):
        """Sum the loss terms into the loss to backpropagate."""
        return sum(self.loss_terms(logits, graph, label).values())


class FBNetGenLoss:
    def __init__(self, group_loss=True, sparsity_loss=True, sparsity_loss_weight=0.1):
        self.group_loss = group_loss
        self.sparsity_loss = sparsity_loss
        self.sparsity_loss_weight = sparsity_loss_weight

    def __call__(self, logits, graph, label):
        """Compute the loss terms: weighted cross-entropy, group and sparsity losses."""
        terms = {"loss_ce": 2 * cross_entropy(logits, label)}
        if self.group_loss:
            group = 2 * self.intra_loss(label, graph) + self.inner_loss(label, graph)
            terms["loss_group"] = logits.new_tensor(0.0) + group  # a tensor even when both are 0
        if self.sparsity_loss:
            terms["loss_sparsity"] = self.sparsity_loss_weight * graph.abs().mean()
        return terms

    def inner_loss(self, label, matrices):
        loss = 0

        if torch.sum(label == 0) > 1:
            loss += torch.mean(torch.var(matrices[label == 0], dim=0))

        if torch.sum(label == 1) > 1:
            loss += torch.mean(torch.var(matrices[label == 1], dim=0))

        return loss

    def intra_loss(self, label, matrices):
        a, b = None, None

        if torch.sum(label == 0) > 0:
            a = torch.mean(matrices[label == 0], dim=0)

        if torch.sum(label == 1) > 0:
            b = torch.mean(matrices[label == 1], dim=0)

        if a is not None and b is not None:
            return 1 - torch.mean(torch.pow(a - b, 2))

        return 0


class GruKRegion(nn.Module):
    def __init__(self, kernel_size=8, layers=4, out_size=8, dropout=0.5):
        super().__init__()
        self.gru = GRU(
            kernel_size, kernel_size, layers, bidirectional=True, batch_first=True
        )

        self.kernel_size = kernel_size

        self.linear = nn.Sequential(
            nn.Dropout(dropout),
            Linear(kernel_size * 2, kernel_size),
            nn.LeakyReLU(negative_slope=0.2),
            Linear(kernel_size, out_size),
        )

    def forward(self, raw):
        b, k, time_points = raw.shape

        # cut each series into windows, dropping the last time points that don't fill one
        windowed = time_points - time_points % self.kernel_size
        x = raw[:, :, :windowed].reshape(b * k, -1, self.kernel_size)

        x, _ = self.gru(x)

        x = x[:, -1, :]

        x = x.view((b, k, -1))

        x = self.linear(x)

        return x


class ConvKRegion(nn.Module):
    def __init__(self, k=1, out_size=8, kernel_size=8, pool_size=16, time_series=512):
        super().__init__()
        self.conv1 = Conv1d(
            in_channels=k, out_channels=32, kernel_size=kernel_size, stride=2
        )

        output_dim_1 = (time_series - kernel_size) // 2 + 1

        self.conv2 = Conv1d(in_channels=32, out_channels=32, kernel_size=8)
        output_dim_2 = output_dim_1 - 8 + 1
        self.conv3 = Conv1d(in_channels=32, out_channels=16, kernel_size=8)
        output_dim_3 = output_dim_2 - 8 + 1
        self.max_pool1 = MaxPool1d(pool_size)
        output_dim_4 = output_dim_3 // pool_size * 16
        self.in0 = nn.InstanceNorm1d(time_series)
        self.in1 = nn.BatchNorm1d(32)
        self.in2 = nn.BatchNorm1d(32)
        self.in3 = nn.BatchNorm1d(16)

        self.linear = nn.Sequential(
            Linear(output_dim_4, 32),
            nn.LeakyReLU(negative_slope=0.2),
            Linear(32, out_size),
        )

    def forward(self, x):
        b, k, d = x.shape

        x = torch.transpose(x, 1, 2)

        x = self.in0(x)

        x = torch.transpose(x, 1, 2)
        x = x.contiguous()

        x = x.view((b * k, 1, d))

        x = self.conv1(x)

        x = self.in1(x)
        x = self.conv2(x)

        x = self.in2(x)
        x = self.conv3(x)

        x = self.in3(x)
        x = self.max_pool1(x)

        x = x.view((b, k, -1))

        x = self.linear(x)

        return x


class Embed2GraphByProduct(nn.Module):
    def __init__(self, input_dim, roi_num=264):
        super().__init__()

    def forward(self, x):
        return x @ x.transpose(1, 2)


class GNNPredictor(nn.Module):
    def __init__(self, node_input_dim, roi_num=360, n_classes=2):
        super().__init__()
        inner_dim = roi_num
        self.roi_num = roi_num
        self.gcn = nn.Sequential(
            nn.Linear(node_input_dim, inner_dim),
            nn.LeakyReLU(negative_slope=0.2),
            Linear(inner_dim, inner_dim),
        )
        self.bn1 = torch.nn.BatchNorm1d(inner_dim)

        self.gcn1 = nn.Sequential(
            nn.Linear(inner_dim, inner_dim),
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.bn2 = torch.nn.BatchNorm1d(inner_dim)
        self.gcn2 = nn.Sequential(
            nn.Linear(inner_dim, 64),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(64, 8),
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.bn3 = torch.nn.BatchNorm1d(inner_dim)

        self.fcn = nn.Sequential(
            nn.Linear(8 * roi_num, 256),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(256, 32),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(32, n_classes),
        )

    def forward(self, m, node_feature):
        bz = m.shape[0]

        x = torch.einsum("ijk,ijp->ijp", m, node_feature)

        x = self.gcn(x)

        x = x.reshape((bz * self.roi_num, -1))
        x = self.bn1(x)
        x = x.reshape((bz, self.roi_num, -1))

        x = torch.einsum("ijk,ijp->ijp", m, x)

        x = self.gcn1(x)

        x = x.reshape((bz * self.roi_num, -1))
        x = self.bn2(x)
        x = x.reshape((bz, self.roi_num, -1))

        x = torch.einsum("ijk,ijp->ijp", m, x)

        x = self.gcn2(x)

        x = self.bn3(x)

        x = x.view(bz, -1)

        return self.fcn(x)


class Embed2GraphByLinear(nn.Module):
    def __init__(self, input_dim, roi_num=360):
        super().__init__()

        self.fc_out = nn.Linear(input_dim * 2, input_dim)
        self.fc_cat = nn.Linear(input_dim, 1)

        def encode_onehot(labels):
            classes = set(labels)
            classes_dict = {
                c: np.identity(len(classes))[i, :] for i, c in enumerate(classes)
            }
            labels_onehot = np.array(
                list(map(classes_dict.get, labels)), dtype=np.int32
            )
            return labels_onehot

        off_diag = np.ones([roi_num, roi_num])
        rel_rec = np.array(encode_onehot(np.where(off_diag)[0]), dtype=np.float32)
        rel_send = np.array(encode_onehot(np.where(off_diag)[1]), dtype=np.float32)
        self.register_buffer("rel_rec", torch.FloatTensor(rel_rec), persistent=False)
        self.register_buffer("rel_send", torch.FloatTensor(rel_send), persistent=False)

    def forward(self, x):
        batch_sz, region_num, _ = x.shape
        receivers = torch.matmul(self.rel_rec, x)

        senders = torch.matmul(self.rel_send, x)
        x = torch.cat([senders, receivers], dim=2)
        x = torch.relu(self.fc_out(x))
        x = self.fc_cat(x)

        x = torch.relu(x)

        return x.reshape(batch_sz, region_num, region_num)  # a graph, as the product one
