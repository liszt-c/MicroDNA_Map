"""ResNet-ConvSA 1D sequence classifier for microDNA identification.

Architecture (400 bp input):
  Input:  (B, 4, 400)
  Conv1:  (B, LAYER_SIZE, 400)
  Stage1 (stride=1) + ConvSA: (B, LAYER_SIZE, 400)
  Stage2 (stride=2) + ConvSA: (B, LAYER_SIZE*2, 200)
  Stage3 (stride=2) + ConvSA: (B, LAYER_SIZE*4, 100)
  AvgPool1d(5):               (B, LAYER_SIZE*4, 20)
  Flatten -> 3-layer MLP:     (B, num_classes)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import SEQUENCE_LENGTH

LAYER_SIZE = 8
NUM_CLASS = 2
POOLING_KERNEL = 5
SCALING = 4


class SelfAttention(nn.Module):
    def __init__(self, in_channels):
        super(SelfAttention, self).__init__()
        # Guard against zero inner channels when layer_size is very small during ablation
        inner_channels = max(1, in_channels // SCALING)
        self.query_conv = nn.Conv1d(in_channels, inner_channels, kernel_size=1)
        self.key_conv = nn.Conv1d(in_channels, inner_channels, kernel_size=1)
        self.value_conv = nn.Conv1d(in_channels, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        batch_size, channels, length = x.size()
        proj_query = self.query_conv(x).view(batch_size, -1, length).permute(0, 2, 1)
        proj_key = self.key_conv(x).view(batch_size, -1, length)
        energy = torch.bmm(proj_query, proj_key)
        attention = F.softmax(energy, dim=-1)
        proj_value = self.value_conv(x).view(batch_size, -1, length)

        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(batch_size, channels, length)
        out = self.gamma * out + x
        return out


class BasicBlock(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv1d(in_planes, planes, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(planes)
        self.conv2 = nn.Conv1d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNetSelfAttention(nn.Module):
    def __init__(self, block=BasicBlock, num_blocks=(2, 2, 2),
                 num_classes=NUM_CLASS, layer_size=LAYER_SIZE):
        """Initialize ResNet-ConvSA with configurable base channel width."""
        super(ResNetSelfAttention, self).__init__()
        self.layer_size = layer_size
        self.in_planes = layer_size

        self.shared_layers = nn.Sequential(
            nn.Conv1d(4, layer_size, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm1d(layer_size),
            self._make_layer(block, layer_size, num_blocks[0], stride=1),
            SelfAttention(layer_size),
            self._make_layer(block, layer_size * 2, num_blocks[1], stride=2),
            SelfAttention(layer_size * 2),
            self._make_layer(block, layer_size * 4, num_blocks[2], stride=2),
            SelfAttention(layer_size * 4),
            nn.AvgPool1d(kernel_size=POOLING_KERNEL)
        )

        # Two stride=2 downsampling stages + AvgPool1d(5): 400 / 2 / 2 / 5 = 20
        pool_out_len = SEQUENCE_LENGTH // 4 // POOLING_KERNEL       # = 20
        linear_input_size = layer_size * 4 * pool_out_len

        # Guard against degenerate zero-width hidden layers at very small layer_size
        hidden1 = max(1, linear_input_size // 20)
        hidden2 = max(1, linear_input_size // 160)

        self.heads = nn.Sequential(
            nn.Linear(linear_input_size, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, num_classes)
        )

        self.multihead_attn = None

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.shared_layers(x)
        out = out.view(out.size(0), -1)
        out = self.heads(out)
        return out