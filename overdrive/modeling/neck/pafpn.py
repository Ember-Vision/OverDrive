import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from overdrive.layers import Conv2d
from overdrive.layers import ShapeSpec
from overdrive.layers import weight_init
from .base import Neck
from .fpn import FPNTopBlock
from .fpn import _assert_strides_are_log2_contiguous

__all__ = ["PAFPN"]


class PAFPN(Neck):
    """
    Path Aggregation FPN with top-down and bottom-up feature fusion.
    """

    def __init__(
        self,
        input_shape: dict[str, ShapeSpec],
        in_features: list[str],
        out_channels: int,
        norm: str | dict = "",
        activation: str | dict = "",
        top_block: FPNTopBlock | None = None,
    ):
        super().__init__()

        if len(in_features) == 0:
            raise ValueError("PAFPN requires at least one input feature")

        self.in_features = tuple(in_features)
        strides = [input_shape[name].stride for name in in_features]
        if strides[0] <= 0 or strides[0] & (strides[0] - 1):
            raise ValueError(f"Expected a power-of-two stride, got {strides[0]}")

        _assert_strides_are_log2_contiguous(strides)

        lateral_convs = []
        fpn_convs = []
        downsample_convs = []
        pafpn_convs = []

        for feature in in_features:
            lateral_conv = Conv2d(input_shape[feature].channels, out_channels, 1, norm=norm, activation=activation)
            fpn_conv = Conv2d(out_channels, out_channels, 3, norm=norm, activation=activation)
            weight_init.xavier_uniform_fill(lateral_conv)
            weight_init.xavier_uniform_fill(fpn_conv)
            lateral_convs.append(lateral_conv)
            fpn_convs.append(fpn_conv)

        for _ in in_features[1:]:
            downsample_conv = Conv2d(out_channels, out_channels, 3, stride=2, norm=norm, activation=activation)
            pafpn_conv = Conv2d(out_channels, out_channels, 3, norm=norm, activation=activation)
            weight_init.xavier_uniform_fill(downsample_conv)
            weight_init.xavier_uniform_fill(pafpn_conv)
            downsample_convs.append(downsample_conv)
            pafpn_convs.append(pafpn_conv)

        self.lateral_convs = nn.ModuleList(lateral_convs)
        self.fpn_convs = nn.ModuleList(fpn_convs)
        self.downsample_convs = nn.ModuleList(downsample_convs)
        self.pafpn_convs = nn.ModuleList(pafpn_convs)
        self.top_block = top_block

        self._out_feature_strides = {f"p{int(math.log2(s))}": s for s in strides}
        if self.top_block is not None:
            stage = int(math.log2(strides[-1]))
            for s in range(stage, stage + self.top_block.num_levels):
                self._out_feature_strides[f"p{s + 1}"] = 2 ** (s + 1)

        self._out_features = list(self._out_feature_strides.keys())
        self._out_feature_channels = {k: out_channels for k in self._out_features}
        self._size_divisibility = strides[-1]

    def forward(self, bottom_up_features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        laterals = [conv(bottom_up_features[f]) for f, conv in zip(self.in_features, self.lateral_convs, strict=True)]
        for i in range(len(laterals) - 1, 0, -1):
            upsampled = F.interpolate(laterals[i], size=laterals[i - 1].shape[-2:], mode="nearest")
            laterals[i - 1] = laterals[i - 1] + upsampled

        inter_outs = [conv(x) for conv, x in zip(self.fpn_convs, laterals, strict=True)]
        for i, downsample in enumerate(self.downsample_convs):
            inter_outs[i + 1] = inter_outs[i + 1] + downsample(inter_outs[i])

        results = [inter_outs[0]]
        results.extend(conv(x) for conv, x in zip(self.pafpn_convs, inter_outs[1:], strict=True))
        if self.top_block is not None:
            name = self.top_block.in_feature
            source = bottom_up_features[name] if name in bottom_up_features else results[self._out_features.index(name)]
            results.extend(self.top_block(source))
        return dict(zip(self._out_features, results, strict=True))

    @property
    def padding_constraints(self):
        return {"size_divisibility": self._size_divisibility, "pad_size": 0}
