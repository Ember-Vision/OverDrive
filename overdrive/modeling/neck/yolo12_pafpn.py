import math

import torch
import torch.nn as nn

from overdrive.layers import Conv2d
from overdrive.layers import ShapeSpec
from overdrive.modeling.backbone.base import validate_factory_kwargs
from overdrive.modeling.backbone.yolo12_cspdarknet import CSPLayer
from overdrive.modeling.backbone.yolo12_cspdarknet import FeatureAggregation
from .base import Neck
from .fpn import FPNTopBlock
from .fpn import _assert_strides_are_log2_contiguous

__all__ = ["YOLO12PAFPN"]


class YOLO12PAFPN(Neck):
    """
    Path aggregation neck used by the Ultralytics YOLO12 detection models.

    Args:
        input_shape: Shapes of the backbone features.
        in_features: Input feature names ordered by increasing stride. Strides
            must be positive powers of two and double at each level.
        num_csp_blocks: Number of blocks in each fusion layer.
    """

    def __init__(
        self,
        input_shape: dict[str, ShapeSpec],
        in_features: list[str],
        num_csp_blocks: int,
        norm: str | dict | nn.Module | None = {"name": "BN", "eps": 0.001, "momentum": 0.03},
        activation: str | dict | nn.Module | None = "SiLU",
        top_block: FPNTopBlock | None = None,
    ):
        super().__init__()

        if not in_features:
            raise ValueError("YOLO12PAFPN requires at least one input feature.")

        self.in_features = tuple(in_features)
        shapes = [input_shape[name] for name in self.in_features]
        strides = [shape.stride for shape in shapes]

        _assert_strides_are_log2_contiguous(strides)

        in_channels = [shape.channels for shape in shapes]
        out_channels = in_channels.copy()
        last_index = len(in_channels) - 1
        if last_index > 0:
            out_channels[0] //= 2
        out_features = [f"p{int(math.log2(stride))}" for stride in strides]

        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        for index in range(last_index, 0, -1):
            fine_input_channels = in_channels[index - 1]
            coarse_channels = out_channels[index]
            layer = FeatureAggregation(
                coarse_channels + fine_input_channels,
                out_channels[index - 1],
                num_csp_blocks,
                norm=norm,
                activation=activation,
            )
            self.add_module(f"top_down_{out_features[index - 1]}", layer)

        for index in range(last_index):
            fine_channels = out_channels[index]
            coarse_channels = out_channels[index + 1]
            downsample = Conv2d(fine_channels, fine_channels, kernel_size=3, stride=2, norm=norm, activation=activation)
            if index + 1 == last_index:
                layer = CSPLayer(
                    fine_channels + coarse_channels,
                    coarse_channels,
                    num_csp_blocks,
                    use_nested_blocks=True,
                    norm=norm,
                    activation=activation,
                )
            else:
                layer = FeatureAggregation(
                    fine_channels + coarse_channels,
                    coarse_channels,
                    num_csp_blocks,
                    norm=norm,
                    activation=activation,
                )
            self.add_module(f"downsample_{out_features[index]}", downsample)
            self.add_module(f"bottom_up_{out_features[index + 1]}", layer)

        self.top_block = top_block

        self._out_feature_strides = dict(zip(out_features, strides, strict=True))
        self._out_feature_channels = dict(zip(out_features, out_channels, strict=True))
        if self.top_block is not None:
            for level in range(1, self.top_block.num_levels + 1):
                stride = strides[-1] * 2**level
                name = f"p{int(math.log2(stride))}"
                self._out_feature_strides[name] = stride
                self._out_feature_channels[name] = out_channels[-1]

        self._out_features = list(self._out_feature_strides)

        # Padding both dimensions to a multiple of 32 lets stage4 divide its tokens into four areas.
        backbone_divisibility = 32 if any(shape.stride is not None and shape.stride >= 16 for shape in input_shape.values()) else 0
        self._size_divisibility = max(strides[-1], backbone_divisibility)

    @staticmethod
    def build(name: str, **kwargs):
        predefined = {
            "YOLO12PAFPN-Nano": yolo12_pafpn_nano,
            "YOLO12PAFPN-Small": yolo12_pafpn_small,
            "YOLO12PAFPN-Medium": yolo12_pafpn_medium,
            "YOLO12PAFPN-Large": yolo12_pafpn_large,
            "YOLO12PAFPN-XLarge": yolo12_pafpn_xlarge,
        }

        if name not in predefined:
            raise ValueError(f"`{name}` is not predefined for YOLO12PAFPN. Available names: {', '.join(predefined)}.")

        return predefined[name](**kwargs)

    def forward(self, bottom_up_features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        features = [bottom_up_features[name] for name in self.in_features]

        inner_outs = [features[-1]]
        for index in range(len(features) - 1, 0, -1):
            layer = getattr(self, f"top_down_{self._out_features[index - 1]}")
            upsampled = self.upsample(inner_outs[-1])
            inner_outs.append(layer(torch.cat((upsampled, features[index - 1]), dim=1)))
        inner_outs.reverse()

        outputs = [inner_outs[0]]
        for index in range(len(inner_outs) - 1):
            downsample = getattr(self, f"downsample_{self._out_features[index]}")
            layer = getattr(self, f"bottom_up_{self._out_features[index + 1]}")
            downsampled = downsample(outputs[-1])
            outputs.append(layer(torch.cat((downsampled, inner_outs[index + 1]), dim=1)))

        if self.top_block is not None:
            name = self.top_block.in_feature
            source = bottom_up_features[name] if name in bottom_up_features else outputs[self._out_features.index(name)]
            outputs.extend(self.top_block(source))

        return dict(zip(self._out_features, outputs, strict=True))

    @property
    def padding_constraints(self) -> dict[str, int]:
        return {
            "size_divisibility": self._size_divisibility,
            "pad_size": 0,
        }


@validate_factory_kwargs("num_csp_blocks")
def yolo12_pafpn_nano(input_shape: dict[str, ShapeSpec], in_features: list[str], **kwargs):
    return YOLO12PAFPN(input_shape=input_shape, in_features=in_features, num_csp_blocks=1, **kwargs)


@validate_factory_kwargs("num_csp_blocks")
def yolo12_pafpn_small(input_shape: dict[str, ShapeSpec], in_features: list[str], **kwargs):
    return YOLO12PAFPN(input_shape=input_shape, in_features=in_features, num_csp_blocks=1, **kwargs)


@validate_factory_kwargs("num_csp_blocks")
def yolo12_pafpn_medium(input_shape: dict[str, ShapeSpec], in_features: list[str], **kwargs):
    return YOLO12PAFPN(input_shape=input_shape, in_features=in_features, num_csp_blocks=1, **kwargs)


@validate_factory_kwargs("num_csp_blocks")
def yolo12_pafpn_large(input_shape: dict[str, ShapeSpec], in_features: list[str], **kwargs):
    return YOLO12PAFPN(input_shape=input_shape, in_features=in_features, num_csp_blocks=2, **kwargs)


@validate_factory_kwargs("num_csp_blocks")
def yolo12_pafpn_xlarge(input_shape: dict[str, ShapeSpec], in_features: list[str], **kwargs):
    return YOLO12PAFPN(input_shape=input_shape, in_features=in_features, num_csp_blocks=2, **kwargs)
