import math

import torch
import torch.nn as nn

from overdrive.layers import CNNBlock
from overdrive.layers import Conv2d
from overdrive.layers import DepthwiseSeparableConv2d
from overdrive.layers import ShapeSpec
from overdrive.layers import weight_init
from .base import Backbone
from .base import validate_factory_kwargs

__all__ = ["CSPNeXt"]


class Stem(CNNBlock):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm: str | dict | nn.Module | None = "BN",
        activation: str | dict | nn.Module | None = "SiLU",
    ):
        super().__init__(in_channels, out_channels, 2)

        mid_channels = out_channels // 2
        self.conv1 = Conv2d(in_channels, mid_channels, kernel_size=3, stride=2, norm=norm, activation=activation)
        self.conv2 = Conv2d(mid_channels, mid_channels, kernel_size=3, norm=norm, activation=activation)
        self.conv3 = Conv2d(mid_channels, out_channels, kernel_size=3, norm=norm, activation=activation)

        for layer in [self.conv1, self.conv2, self.conv3]:
            weight_init.kaiming_uniform_fill(layer, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        return self.conv3(x)


class CSPNeXtBlock(CNNBlock):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        expansion: float = 0.5,
        add_identity: bool = True,
        use_depthwise: bool = False,
        kernel_size: int = 5,
        norm: str | dict | nn.Module | None = "BN",
        activation: str | dict | nn.Module | None = "SiLU",
    ):
        super().__init__(in_channels, out_channels, 1)

        hidden_channels = int(out_channels * expansion)
        conv = DepthwiseSeparableConv2d if use_depthwise else Conv2d
        self.conv1 = conv(in_channels, hidden_channels, kernel_size=3, norm=norm, activation=activation)
        self.conv2 = DepthwiseSeparableConv2d(hidden_channels, out_channels, kernel_size=kernel_size, norm=norm, activation=activation)
        self.add_identity = add_identity and in_channels == out_channels

        for layer in [self.conv1, self.conv2]:
            weight_init.kaiming_uniform_fill(layer, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.conv2(out)
        if self.add_identity:
            out = out + x
        return out


class ChannelAttention(nn.Module):
    def __init__(self, channels: int):
        super().__init__()

        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.act = nn.Hardsigmoid(inplace=True)

        weight_init.kaiming_uniform_fill(self.fc, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = self.global_avgpool(x)
        out = self.fc(out)
        out = self.act(out)
        return x * out


class CSPLayer(CNNBlock):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int = 1,
        expand_ratio: float = 0.5,
        add_identity: bool = True,
        use_depthwise: bool = False,
        channel_attention: bool = True,
        norm: str | dict | nn.Module | None = "BN",
        activation: str | dict | nn.Module | None = "SiLU",
    ):
        super().__init__(in_channels, out_channels, 1)

        mid_channels = int(out_channels * expand_ratio)
        self.main_conv = Conv2d(in_channels, mid_channels, kernel_size=1, norm=norm, activation=activation)
        self.short_conv = Conv2d(in_channels, mid_channels, kernel_size=1, norm=norm, activation=activation)
        self.final_conv = Conv2d(2 * mid_channels, out_channels, kernel_size=1, norm=norm, activation=activation)
        self.blocks = nn.Sequential(
            *[
                CSPNeXtBlock(
                    mid_channels,
                    mid_channels,
                    expansion=1.0,
                    add_identity=add_identity,
                    use_depthwise=use_depthwise,
                    norm=norm,
                    activation=activation,
                )
                for _ in range(num_blocks)
            ]
        )
        self.attention = ChannelAttention(2 * mid_channels) if channel_attention else None

        for layer in [self.main_conv, self.short_conv, self.final_conv]:
            weight_init.kaiming_uniform_fill(layer, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_short = self.short_conv(x)
        x_main = self.blocks(self.main_conv(x))
        x = torch.cat((x_main, x_short), dim=1)
        if self.attention is not None:
            x = self.attention(x)
        return self.final_conv(x)


class SPPFBottleneck(CNNBlock):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm: str | dict | nn.Module | None = "BN",
        activation: str | dict | nn.Module | None = "SiLU",
    ):
        super().__init__(in_channels, out_channels, 1)

        mid_channels = in_channels // 2
        self.conv1 = Conv2d(in_channels, mid_channels, kernel_size=1, norm=norm, activation=activation)
        self.pool = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)
        self.conv2 = Conv2d(4 * mid_channels, out_channels, kernel_size=1, norm=norm, activation=activation)

        for layer in [self.conv1, self.conv2]:
            weight_init.kaiming_uniform_fill(layer, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        y1 = self.pool(x)
        y2 = self.pool(y1)
        x = torch.cat((x, y1, y2, self.pool(y2)), dim=1)
        return self.conv2(x)


class CSPNeXtStage(CNNBlock):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        add_identity: bool = True,
        use_spp: bool = False,
        use_depthwise: bool = False,
        expand_ratio: float = 0.5,
        channel_attention: bool = True,
        norm: str | dict | nn.Module | None = "BN",
        activation: str | dict | nn.Module | None = "SiLU",
    ):
        super().__init__(in_channels, out_channels, 2)

        conv = DepthwiseSeparableConv2d if use_depthwise else Conv2d
        self.downsample = conv(in_channels, out_channels, kernel_size=3, stride=2, norm=norm, activation=activation)
        self.spp = SPPFBottleneck(out_channels, out_channels, norm=norm, activation=activation) if use_spp else None
        self.csp = CSPLayer(
            out_channels,
            out_channels,
            num_blocks=num_blocks,
            expand_ratio=expand_ratio,
            add_identity=add_identity,
            use_depthwise=use_depthwise,
            channel_attention=channel_attention,
            norm=norm,
            activation=activation,
        )

        weight_init.kaiming_uniform_fill(self.downsample, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.downsample(x)
        if self.spp is not None:
            x = self.spp(x)
        return self.csp(x)


class CSPNeXt(Backbone):
    """
    support CSPNeXt (https://arxiv.org/abs/2212.07784).

    Args:
        stem_channels: Output channels of the stem. Its first two convolutions
            use half this number of channels.
        stage_configs: Per-stage (out_channels, num_blocks, add_identity, use_spp).
            Stages are named stage2, stage3, etc., with strides 4, 8, etc.
        out_features: Names of the stem or stage features to return.
        freeze_at: Freeze the stem at 1, stage2 at 2, and so on.
    """

    def __init__(
        self,
        stem_channels: int,
        stage_configs: tuple[tuple[int, int, bool, bool], ...],
        input_shape: ShapeSpec | None = None,
        norm: str | dict | nn.Module | None = "BN",
        activation: str | dict | nn.Module | None = "SiLU",
        use_depthwise: bool = False,
        expand_ratio: float = 0.5,
        channel_attention: bool = True,
        *,
        out_features: list[str],
        freeze_at: int = 0,
    ):
        super().__init__()

        if not out_features:
            raise ValueError("`out_features` must contain at least one feature.")

        num_stages = max([{"stem": 0, "stage2": 1, "stage3": 2, "stage4": 3, "stage5": 4}.get(name, 0) for name in out_features])

        self._out_features = list(out_features)

        if input_shape is None:
            input_shape = ShapeSpec(channels=3)

        stage_configs = stage_configs[:num_stages]

        self.freeze_at = freeze_at
        self.stem = Stem(input_shape.channels, stem_channels, norm=norm, activation=activation)
        current_stride = self.stem.stride
        self._out_feature_channels["stem"] = self.stem.out_channels
        self._out_feature_strides["stem"] = current_stride

        in_channels = self.stem.out_channels
        self.stages: list[str] = []
        for index, stage_config in enumerate(stage_configs, start=2):
            out_channels, num_blocks, add_identity, use_spp = stage_config
            stage_name = f"stage{index}"
            stage = CSPNeXtStage(
                in_channels=in_channels,
                out_channels=out_channels,
                num_blocks=num_blocks,
                add_identity=add_identity,
                use_spp=use_spp,
                use_depthwise=use_depthwise,
                expand_ratio=expand_ratio,
                channel_attention=channel_attention,
                norm=norm,
                activation=activation,
            )
            self.add_module(stage_name, stage)
            self.stages.append(stage_name)
            self._out_feature_channels[stage_name] = out_channels
            current_stride *= stage.stride
            self._out_feature_strides[stage_name] = current_stride
            in_channels = out_channels

        children = [x[0] for x in self.named_children()]
        for out_feature in self._out_features:
            if out_feature not in children:
                raise ValueError(f"Unknown output feature {out_feature!r}. Available children: {', '.join(children)}")

        self.freeze(freeze_at)

    @staticmethod
    def build(name: str, **kwargs):
        predefined = {
            "CSPNeXt-Tiny": cspnext_tiny,
            "CSPNeXt-Small": cspnext_small,
            "CSPNeXt-Medium": cspnext_medium,
            "CSPNeXt-Large": cspnext_large,
            "CSPNeXt-XLarge": cspnext_xlarge,
        }

        if name not in predefined:
            raise ValueError(f"`{name}` is not predefined for CSPNeXt. Available names: {', '.join(predefined)}.")

        return predefined[name](**kwargs)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        outputs = {}

        x = self.stem(x)
        if "stem" in self._out_features:
            outputs["stem"] = x

        for stage_name in self.stages:
            x = getattr(self, stage_name)(x)
            if stage_name in self._out_features:
                outputs[stage_name] = x

        return outputs

    def freeze(self, freeze_at: int = 0):
        if freeze_at >= 1:
            self.stem.freeze()

        for index, stage_name in enumerate(self.stages, start=2):
            if freeze_at >= index:
                getattr(self, stage_name).freeze()


@validate_factory_kwargs("stem_channels", "stage_configs")
def cspnext_tiny(**kwargs):
    return CSPNeXt(
        stem_channels=24,
        stage_configs=(
            (48, 1, True, False),
            (96, 1, True, False),
            (192, 1, True, False),
            (384, 1, False, True),
        ),
        **kwargs,
    )


@validate_factory_kwargs("stem_channels", "stage_configs")
def cspnext_small(**kwargs):
    return CSPNeXt(
        stem_channels=32,
        stage_configs=(
            (64, 1, True, False),
            (128, 2, True, False),
            (256, 2, True, False),
            (512, 1, False, True),
        ),
        **kwargs,
    )


@validate_factory_kwargs("stem_channels", "stage_configs")
def cspnext_medium(**kwargs):
    return CSPNeXt(
        stem_channels=48,
        stage_configs=(
            (96, 2, True, False),
            (192, 4, True, False),
            (384, 4, True, False),
            (768, 2, False, True),
        ),
        **kwargs,
    )


@validate_factory_kwargs("stem_channels", "stage_configs")
def cspnext_large(**kwargs):
    return CSPNeXt(
        stem_channels=64,
        stage_configs=(
            (128, 3, True, False),
            (256, 6, True, False),
            (512, 6, True, False),
            (1024, 3, False, True),
        ),
        **kwargs,
    )


@validate_factory_kwargs("stem_channels", "stage_configs")
def cspnext_xlarge(**kwargs):
    return CSPNeXt(
        stem_channels=80,
        stage_configs=(
            (160, 4, True, False),
            (320, 8, True, False),
            (640, 8, True, False),
            (1280, 4, False, True),
        ),
        **kwargs,
    )
