import math

import torch
import torch.nn as nn

from overdrive.layers import Conv2d
from overdrive.layers import DepthwiseSeparableConv2d
from overdrive.layers import ShapeSpec
from overdrive.modeling.backbone.ghostnet_v1 import GhostBottleneck
from overdrive.modeling.neck.base import Neck
from overdrive.modeling.neck.fpn import FPNTopBlock
from overdrive.modeling.neck.fpn import _assert_strides_are_log2_contiguous

__all__ = ["GhostPAN"]


class GhostBlocks(nn.Module):
    def __init__(self, channels, mid_channels, kernel_size, num_blocks, use_res, norm, activation):
        super().__init__()

        blocks = [
            GhostBottleneck(
                channels * 2 if index == 0 else channels,
                channels,
                mid_channels,
                kernel_size=kernel_size,
                norm=norm,
                activation=activation,
            )
            for index in range(num_blocks)
        ]
        self.blocks = nn.Sequential(*blocks)

        if use_res:
            self.projection = Conv2d(2 * channels, channels, kernel_size=1, activation=activation)
        else:
            self.projection = None

    def forward(self, features):
        output = self.blocks(features)
        if self.projection is None:
            return output
        else:
            return output + self.projection(features)


class GhostPAN(Neck):
    """
    Ghost bottleneck path aggregation.
    """

    def __init__(
        self,
        input_shape: dict[str, ShapeSpec],
        in_features: list[str],
        out_channels: int,
        use_depthwise: bool = False,
        kernel_size: int = 5,
        expand: float = 1,
        num_blocks: int = 1,
        use_res: bool = False,
        top_block: FPNTopBlock | None = None,
        norm: str | dict | None = "BN",
        activation: str | dict | None = "LeakyReLU",
        freeze_all: bool = False,
    ):
        super().__init__()

        strides = [input_shape[name].stride for name in in_features]
        _assert_strides_are_log2_contiguous(strides)

        self.in_features = tuple(in_features)
        self.freeze_all = freeze_all
        self._size_divisibility = strides[-1]

        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear")
        self.reduce_layers = nn.ModuleList(Conv2d(input_shape[name].channels, out_channels, kernel_size=1, norm=norm, activation=activation) for name in in_features)

        mid_channels = int(out_channels * expand)
        self.top_down = nn.ModuleList(GhostBlocks(out_channels, mid_channels, kernel_size, num_blocks, use_res, norm, activation) for _ in in_features[1:])
        self.bottom_up = nn.ModuleList(GhostBlocks(out_channels, mid_channels, kernel_size, num_blocks, use_res, norm, activation) for _ in in_features[1:])

        conv = DepthwiseSeparableConv2d if use_depthwise else Conv2d
        self.downsamples = nn.ModuleList(conv(out_channels, out_channels, kernel_size=kernel_size, stride=2, norm=norm, activation=activation) for _ in in_features[1:])

        self.top_block = top_block
        if top_block is not None:
            for _ in range(top_block.num_levels):
                strides.append(strides[-1] * 2)

        self._out_feature_strides = {f"p{int(math.log2(stride))}": stride for stride in strides}
        self._out_features = list(self._out_feature_strides)
        self._out_feature_channels = dict.fromkeys(self._out_features, out_channels)

        if freeze_all:
            self.freeze()

    def forward(self, bottom_up_features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        reduced = [layer(bottom_up_features[name]) for name, layer in zip(self.in_features, self.reduce_layers, strict=True)]

        inner = [reduced[-1]]
        for layer, lateral in zip(self.top_down, reversed(reduced[:-1]), strict=True):
            inner.append(layer(torch.cat((self.upsample(inner[-1]), lateral), dim=1)))
        inner.reverse()

        outputs = [inner[0]]
        for downsample, layer, lateral in zip(self.downsamples, self.bottom_up, inner[1:], strict=True):
            outputs.append(layer(torch.cat((downsample(outputs[-1]), lateral), dim=1)))

        if self.top_block is not None:
            name = self.top_block.in_feature
            if name in bottom_up_features:
                source = bottom_up_features[name]
            elif name in self._out_features[: len(outputs)]:
                source = outputs[self._out_features.index(name)]
            else:
                raise ValueError(f"GhostPAN top_block input feature {name!r} was not found.")

            extra = self.top_block(source)
            if len(extra) != self.top_block.num_levels:
                raise ValueError(f"GhostPAN top_block expected {self.top_block.num_levels} levels, got {len(extra)}.")
            outputs.extend(extra)

        return dict(zip(self._out_features, outputs, strict=True))

    @property
    def padding_constraints(self) -> dict[str, int]:
        return {"size_divisibility": self._size_divisibility, "pad_size": 0}

    def train(self, mode: bool = True):
        return super().train(False if self.freeze_all else mode)
