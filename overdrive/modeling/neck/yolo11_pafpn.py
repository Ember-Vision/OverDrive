import math

import torch
import torch.nn as nn

from overdrive.layers import Conv2d
from overdrive.layers import ShapeSpec
from overdrive.modeling.backbone.base import validate_factory_kwargs
from overdrive.modeling.backbone.yolo11_cspdarknet import CSPLayer
from .base import Neck
from .fpn import FPNTopBlock
from .fpn import _assert_strides_are_log2_contiguous

__all__ = ["YOLO11PAFPN"]


class YOLO11PAFPN(Neck):
    """
    Path aggregation neck used by the Ultralytics YOLO11 detection models.

    Args:
        input_shape: Shapes of the backbone features.
        in_features: Input feature names ordered by increasing stride. Strides
            must be positive powers of two and double at each level.
        num_csp_blocks: Number of bottlenecks in each fusion layer.
        use_nested_blocks: Use nested CSP bottlenecks at every fusion layer.
            By default they are used only in the coarsest bottom-up layer.
    """

    def __init__(
        self,
        input_shape: dict[str, ShapeSpec],
        in_features: list[str],
        num_csp_blocks: int,
        norm: str | dict | nn.Module | None = {"name": "BN", "eps": 0.001, "momentum": 0.03},
        activation: str | dict | nn.Module | None = "SiLU",
        *,
        use_nested_blocks: bool = False,
        top_block: FPNTopBlock | None = None,
    ):
        super().__init__()

        if not in_features:
            raise ValueError("YOLO11PAFPN requires at least one input feature.")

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
            layer = CSPLayer(
                coarse_channels + fine_input_channels,
                out_channels[index - 1],
                num_csp_blocks,
                norm=norm,
                activation=activation,
                use_nested_blocks=use_nested_blocks,
            )
            self.add_module(f"top_down_{out_features[index - 1]}", layer)

        for index in range(last_index):
            fine_channels = out_channels[index]
            coarse_channels = out_channels[index + 1]
            downsample = Conv2d(fine_channels, fine_channels, kernel_size=3, stride=2, norm=norm, activation=activation)
            layer = CSPLayer(
                fine_channels + coarse_channels,
                coarse_channels,
                num_csp_blocks,
                norm=norm,
                activation=activation,
                use_nested_blocks=use_nested_blocks or index + 1 == last_index,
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
        self._size_divisibility = strides[-1]

    @staticmethod
    def build(name: str, **kwargs):
        predefined = {
            "YOLO11PAFPN-Nano": yolo11_pafpn_nano,
            "YOLO11PAFPN-Small": yolo11_pafpn_small,
            "YOLO11PAFPN-Medium": yolo11_pafpn_medium,
            "YOLO11PAFPN-Large": yolo11_pafpn_large,
            "YOLO11PAFPN-XLarge": yolo11_pafpn_xlarge,
        }

        if name not in predefined:
            raise ValueError(f"`{name}` is not predefined for YOLO11PAFPN. Available names: {', '.join(predefined)}.")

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


@validate_factory_kwargs("num_csp_blocks", "use_nested_blocks")
def yolo11_pafpn_nano(input_shape: dict[str, ShapeSpec], in_features: list[str], **kwargs):
    return YOLO11PAFPN(input_shape=input_shape, in_features=in_features, num_csp_blocks=1, use_nested_blocks=False, **kwargs)


@validate_factory_kwargs("num_csp_blocks", "use_nested_blocks")
def yolo11_pafpn_small(input_shape: dict[str, ShapeSpec], in_features: list[str], **kwargs):
    return YOLO11PAFPN(input_shape=input_shape, in_features=in_features, num_csp_blocks=1, use_nested_blocks=False, **kwargs)


@validate_factory_kwargs("num_csp_blocks", "use_nested_blocks")
def yolo11_pafpn_medium(input_shape: dict[str, ShapeSpec], in_features: list[str], **kwargs):
    return YOLO11PAFPN(input_shape=input_shape, in_features=in_features, num_csp_blocks=1, use_nested_blocks=True, **kwargs)


@validate_factory_kwargs("num_csp_blocks", "use_nested_blocks")
def yolo11_pafpn_large(input_shape: dict[str, ShapeSpec], in_features: list[str], **kwargs):
    return YOLO11PAFPN(input_shape=input_shape, in_features=in_features, num_csp_blocks=2, use_nested_blocks=True, **kwargs)


@validate_factory_kwargs("num_csp_blocks", "use_nested_blocks")
def yolo11_pafpn_xlarge(input_shape: dict[str, ShapeSpec], in_features: list[str], **kwargs):
    return YOLO11PAFPN(input_shape=input_shape, in_features=in_features, num_csp_blocks=2, use_nested_blocks=True, **kwargs)
