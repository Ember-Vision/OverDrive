import math

import torch
import torch.nn as nn

from overdrive.layers import Conv2d
from overdrive.layers import DepthwiseSeparableConv2d
from overdrive.layers import ShapeSpec
from overdrive.layers import weight_init
from overdrive.modeling.backbone.base import validate_factory_kwargs
from overdrive.modeling.backbone.cspnext import CSPLayer
from .base import Neck
from .fpn import FPNTopBlock

__all__ = ["CSPNeXtPAFPN"]


class CSPNeXtPAFPN(Neck):
    """
    Path aggregation network with CSPNeXt blocks.

    Args:
        input_shape: Shapes of the backbone features.
        in_features: Input feature names in increasing, log2-contiguous stride
            order.
        out_channels: Output channels shared by all pyramid levels.
        num_csp_blocks: Number of blocks in each CSP layer.
        use_depthwise: Use depthwise separable convolutions for projections,
            downsampling and output layers. CSP blocks retain a regular first
            convolution.
        freeze_all: Freeze parameters and keep batch normalization in eval mode.
    """

    def __init__(
        self,
        input_shape: dict[str, ShapeSpec],
        in_features: list[str],
        out_channels: int,
        num_csp_blocks: int,
        norm: str | dict | nn.Module | None = "BN",
        activation: str | dict | nn.Module | None = "SiLU",
        use_depthwise: bool = False,
        expand_ratio: float = 0.5,
        freeze_all: bool = False,
        top_block: FPNTopBlock | None = None,
    ):
        super().__init__()

        in_channels = [input_shape[name].channels for name in in_features]
        strides = [input_shape[name].stride for name in in_features]

        self.in_features = tuple(in_features)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_csp_blocks = num_csp_blocks
        self.freeze_all = freeze_all

        conv = DepthwiseSeparableConv2d if use_depthwise else Conv2d
        last_index = len(in_channels) - 1
        self.reduce_layer = conv(in_channels[last_index], in_channels[last_index - 1], kernel_size=1, norm=norm, activation=activation)
        weight_init.kaiming_uniform_fill(self.reduce_layer, a=math.sqrt(5))

        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.top_down_layers = nn.ModuleList()
        for index in range(len(in_channels) - 1, 0, -1):
            layer = CSPLayer(
                2 * in_channels[index - 1],
                in_channels[index - 1],
                num_blocks=num_csp_blocks,
                expand_ratio=expand_ratio,
                add_identity=False,
                use_depthwise=False,
                channel_attention=False,
                norm=norm,
                activation=activation,
            )
            if index > 1:
                projection = conv(in_channels[index - 1], in_channels[index - 2], kernel_size=1, norm=norm, activation=activation)
                weight_init.kaiming_uniform_fill(projection, a=math.sqrt(5))
                layer = nn.Sequential(layer, projection)
            self.top_down_layers.append(layer)

        self.downsample_layers = nn.ModuleList()
        self.bottom_up_layers = nn.ModuleList()
        for index in range(len(in_channels) - 1):
            downsample = conv(in_channels[index], in_channels[index], kernel_size=3, stride=2, norm=norm, activation=activation)
            weight_init.kaiming_uniform_fill(downsample, a=math.sqrt(5))
            self.downsample_layers.append(downsample)
            self.bottom_up_layers.append(
                CSPLayer(
                    2 * in_channels[index],
                    in_channels[index + 1],
                    num_blocks=num_csp_blocks,
                    expand_ratio=expand_ratio,
                    add_identity=False,
                    use_depthwise=False,
                    channel_attention=False,
                    norm=norm,
                    activation=activation,
                )
            )

        self.out_layers = nn.ModuleList()
        for channels in in_channels:
            output = conv(channels, out_channels, kernel_size=3, norm=norm, activation=activation)
            weight_init.kaiming_uniform_fill(output, a=math.sqrt(5))
            self.out_layers.append(output)

        self.top_block = top_block

        self._out_feature_strides = {f"p{int(math.log2(stride))}": stride for stride in strides}
        if self.top_block is not None:
            for level in range(1, self.top_block.num_levels + 1):
                stride = strides[-1] * 2**level
                self._out_feature_strides[f"p{int(math.log2(stride))}"] = stride

        self._out_features = list(self._out_feature_strides)
        self._out_feature_channels = {name: out_channels for name in self._out_features}
        self._size_divisibility = strides[-1]

        if freeze_all:
            self.freeze()

    @staticmethod
    def build(name: str, **kwargs):
        predefined = {
            "CSPNeXtPAFPN-Tiny": cspnext_pafpn_tiny,
            "CSPNeXtPAFPN-Small": cspnext_pafpn_small,
            "CSPNeXtPAFPN-Medium": cspnext_pafpn_medium,
            "CSPNeXtPAFPN-Large": cspnext_pafpn_large,
            "CSPNeXtPAFPN-XLarge": cspnext_pafpn_xlarge,
        }

        if name not in predefined:
            raise ValueError(f"`{name}` is not predefined for CSPNeXtPAFPN. Available names: {', '.join(predefined)}.")

        return predefined[name](**kwargs)

    def forward(self, bottom_up_features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        features = [bottom_up_features[name] for name in self.in_features]
        features[-1] = self.reduce_layer(features[-1])

        inner_outs = [features[-1]]
        for index, layer in enumerate(self.top_down_layers):
            upsampled = self.upsample(inner_outs[0])
            inner_out = layer(torch.cat((upsampled, features[-index - 2]), dim=1))
            inner_outs.insert(0, inner_out)

        outs = [inner_outs[0]]
        for index in range(len(self.in_channels) - 1):
            downsampled = self.downsample_layers[index](outs[-1])
            out = self.bottom_up_layers[index](torch.cat((downsampled, inner_outs[index + 1]), dim=1))
            outs.append(out)

        outputs = [layer(feature) for layer, feature in zip(self.out_layers, outs, strict=True)]
        if self.top_block is not None:
            name = self.top_block.in_feature
            source = bottom_up_features[name] if name in bottom_up_features else outputs[self._out_features.index(name)]
            outputs.extend(self.top_block(source))

        return {feature: output for feature, output in zip(self._out_features, outputs, strict=True)}

    @property
    def padding_constraints(self) -> dict[str, int]:
        return {
            "size_divisibility": self._size_divisibility,
            "pad_size": 0,
        }

    def train(self, mode: bool = True):
        return super().train(False if self.freeze_all else mode)


@validate_factory_kwargs("out_channels", "num_csp_blocks")
def cspnext_pafpn_tiny(input_shape: dict[str, ShapeSpec], in_features: list[str], **kwargs):
    return CSPNeXtPAFPN(input_shape=input_shape, in_features=in_features, out_channels=96, num_csp_blocks=1, **kwargs)


@validate_factory_kwargs("out_channels", "num_csp_blocks")
def cspnext_pafpn_small(input_shape: dict[str, ShapeSpec], in_features: list[str], **kwargs):
    return CSPNeXtPAFPN(input_shape=input_shape, in_features=in_features, out_channels=128, num_csp_blocks=1, **kwargs)


@validate_factory_kwargs("out_channels", "num_csp_blocks")
def cspnext_pafpn_medium(input_shape: dict[str, ShapeSpec], in_features: list[str], **kwargs):
    return CSPNeXtPAFPN(input_shape=input_shape, in_features=in_features, out_channels=192, num_csp_blocks=2, **kwargs)


@validate_factory_kwargs("out_channels", "num_csp_blocks")
def cspnext_pafpn_large(input_shape: dict[str, ShapeSpec], in_features: list[str], **kwargs):
    return CSPNeXtPAFPN(input_shape=input_shape, in_features=in_features, out_channels=256, num_csp_blocks=3, **kwargs)


@validate_factory_kwargs("out_channels", "num_csp_blocks")
def cspnext_pafpn_xlarge(input_shape: dict[str, ShapeSpec], in_features: list[str], **kwargs):
    return CSPNeXtPAFPN(input_shape=input_shape, in_features=in_features, out_channels=320, num_csp_blocks=4, **kwargs)
