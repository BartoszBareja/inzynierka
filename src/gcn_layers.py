## Pieces of FastPoseGait (Fastgait/, https://github.com/KingJeHyeok/Fastgait, fork of BNU-IVC/FastPoseGait)
## used in our Keras networks:
##   normalize_skeleton  - their RescaleCenter (GPGait, Fu et al. 2023): height of the skeleton -> 225, neck -> (0, 0)
##   GraphConv           - Keras layer around their SpatialGraphConv (ST-GCN, Yan et al. 2018), graph from their Graph
##   STGraphConv         - one ST-GCN block: their SpatialGraphConv + their Temporal_Basic_Block, with residual
## Needs KERAS_BACKEND=torch (their layers are torch modules) and tensorboard (imported by their utils).

import os
import sys

import keras
import numpy as np
import torch
from keras import ops

# appended, not inserted: their top-level packages are called data, utils, modeling
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Fastgait", "fastposegait"))
from data.transform import RescaleCenter  # noqa: E402
from modeling.graph.graph import Graph  # noqa: E402
from modeling.components.units.unit_sgcn import SpatialGraphConv  # noqa: E402
from modeling.components.units.unit_tcn import Temporal_Basic_Block  # noqa: E402

# our 12 joints (coco_class.points_names) are the COCO keypoints 5..16, the 5 head keypoints (0..4) are missing
COCO_BODY = slice(5, 17)


def to_coco17(xy):
    # (frames, 12, C) -> (frames, 17, C): the missing head keypoints are filled with the neck (middle of the
    # shoulders), not with zeros or nan: RescaleCenter takes min/max over all joints, a 0 would become the top
    # of the head and a nan would make the whole frame nan; at the neck they change neither the height nor the centre
    xy = np.asarray(xy, dtype=float)
    neck = (xy[:, 0] + xy[:, 1]) / 2  # left_shoulder, right_shoulder
    head = np.repeat(neck[:, None], 5, axis=1)
    return np.concatenate([head, xy], axis=1)


def normalize_skeleton(xy, center="neck", scale=225):
    # (frames, 12, C) -> (frames, 12, C) with their RescaleCenter: every frame scaled so the skeleton is `scale` high
    # (top joint - bottom joint in y), then the neck (or the hips, center="hip") moved to (0, 0)
    coco = to_coco17(xy)
    coco = RescaleCenter(center=center, scale=scale)(coco)  # works in place on the copy from to_coco17
    return coco[:, COCO_BODY]


class _SpatialGraphConvWithGraph(torch.nn.Module):
    # their SpatialGraphConv takes the adjacency in forward(x, A), here A is kept as a buffer (moves with the device)
    def __init__(self, in_channels, units, A):
        super().__init__()
        self.conv = SpatialGraphConv(in_channels, units, max_graph_distance=A.shape[0] - 1)
        self.register_buffer("A", torch.tensor(A, dtype=torch.float32))

    def forward(self, x):
        return self.conv(x, self.A)


class GraphConv(keras.layers.Layer):
    # (batch, joints, channels) -> (batch, joints, units); one separate weight for the joint itself,
    # its neighbours, the neighbours of the neighbours, ... up to max_hop bones away
    # joint_format "coco-no-head" = our 12 joints in the order of coco_class.points_names
    def __init__(self, units, joint_format="coco-no-head", max_hop=2, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.A = Graph(joint_format=joint_format, max_hop=max_hop).A  # (max_hop + 1, joints, joints)

    def build(self, input_shape):
        module = _SpatialGraphConvWithGraph(input_shape[-1], self.units, self.A)
        self.torch_layer = keras.layers.TorchModuleWrapper(module)

    def call(self, x):
        x = ops.expand_dims(ops.transpose(x, (0, 2, 1)), 2)  # their layout: (batch, channels, time=1, joints)
        x = self.torch_layer(x)
        return ops.transpose(ops.squeeze(x, 2), (0, 2, 1))

    def compute_output_shape(self, input_shape):
        return (*input_shape[:-1], self.units)


class _STBlock(torch.nn.Module):
    # one ST-GCN block (Yan et al. 2018) on their layout (batch, channels, time, joints): graph convolution over the
    # joints of every frame -> BN -> ReLU, then a convolution over time per joint (Temporal_Basic_Block: conv -> BN,
    # + its own residual + the residual of the whole block -> ReLU)
    def __init__(self, in_channels, units, A, temporal_window):
        super().__init__()
        self.gcn = SpatialGraphConv(in_channels, units, max_graph_distance=A.shape[0] - 1)
        self.bn = torch.nn.BatchNorm2d(units)
        self.tcn = Temporal_Basic_Block(units, temporal_window, residual=True)
        self.res = (torch.nn.Identity() if in_channels == units else
                    torch.nn.Sequential(torch.nn.Conv2d(in_channels, units, 1), torch.nn.BatchNorm2d(units)))
        self.register_buffer("A", torch.tensor(A, dtype=torch.float32))

    def forward(self, x):
        res = self.res(x)
        x = torch.relu(self.bn(self.gcn(x, self.A)))
        return self.tcn(x, res)


class STGraphConv(keras.layers.Layer):
    # (batch, time, joints, channels) -> (batch, time, joints, units); temporal_window: frames seen by the
    # convolution over time (odd, the time length stays the same)
    def __init__(self, units, temporal_window=9, joint_format="coco-no-head", max_hop=2, **kwargs):
        super().__init__(**kwargs)
        self.units, self.temporal_window = units, temporal_window
        self.A = Graph(joint_format=joint_format, max_hop=max_hop).A

    def build(self, input_shape):
        module = _STBlock(input_shape[-1], self.units, self.A, self.temporal_window)
        self.torch_layer = keras.layers.TorchModuleWrapper(module)

    def call(self, x, training=None):
        # training passed on: the wrapper switches the torch BatchNorm layers between train and eval only with it
        x = ops.transpose(x, (0, 3, 1, 2))  # their layout: (batch, channels, time, joints)
        x = self.torch_layer(x, training=training)
        return ops.transpose(x, (0, 2, 3, 1))

    def compute_output_shape(self, input_shape):
        return (*input_shape[:-1], self.units)
