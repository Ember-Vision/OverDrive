from typing import Any

import torch
import torch.nn as nn

from overdrive.layers import CNNBlock
from overdrive.layers import Conv2d
from overdrive.layers import DropPath
from overdrive.layers import ShapeSpec
from .base import Backbone
from .base import validate_factory_kwargs
from .vovnet import Stem
from .vovnet import conv3x3
from .vovnet import init_weights

__all__ = ["VoVNetV2"]


class EffectiveSE(nn.Module):
    def __init__(self, channels: int):
        super().__init__()

        self.fc = Conv2d(channels, channels, kernel_size=1, bias=True, activation="HardSigmoid")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x.mean((2, 3), keepdim=True))


class OSABlock(nn.Module):
    """
    One-shot aggregation with optional effective SE and a residual connection.
    """

    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        out_channels: int,
        num_layers: int,
        depthwise: bool = False,
        attention: bool = False,
        residual: bool = False,
        drop_path: float = 0.0,
        norm: str | dict | None = "BN",
        activation: str | dict | None = "ReLU",
    ):
        super().__init__()

        self.attention = attention
        self.residual = residual
        self.reduction = None
        if depthwise and in_channels != mid_channels:
            self.reduction = Conv2d(in_channels, mid_channels, kernel_size=1, bias=False, norm=norm, activation=activation)

        layer_in_channels = mid_channels if depthwise else in_channels
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(conv3x3(layer_in_channels, mid_channels, norm, activation, depthwise=depthwise))
            layer_in_channels = mid_channels

        self.aggregation = Conv2d(in_channels + num_layers * mid_channels, out_channels, kernel_size=1, bias=False, norm=norm, activation=activation)
        if self.attention:
            self.ese = EffectiveSE(out_channels)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = [x]
        if self.reduction is not None:
            x = self.reduction(x)
        for layer in self.layers:
            x = layer(x)
            outputs.append(x)

        x = self.aggregation(torch.cat(outputs, dim=1))
        if self.attention:
            x = self.ese(x)
        x = self.drop_path(x)
        if self.residual:
            x = x + outputs[0]
        return x


class OSAStage(CNNBlock):
    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        out_channels: int,
        num_layers: int,
        drop_path_rates: list[float],
        downsample: bool = True,
        depthwise: bool = False,
        norm: str | dict | None = "BN",
        activation: str | dict | None = "ReLU",
    ):
        super().__init__(in_channels, out_channels, 2 if downsample else 1)

        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True) if downsample else None
        blocks = []
        for index, rate in enumerate(drop_path_rates):
            block = OSABlock(
                in_channels if index == 0 else out_channels,
                mid_channels,
                out_channels,
                num_layers,
                depthwise=depthwise,
                attention=index == len(drop_path_rates) - 1,
                residual=index > 0,
                drop_path=rate,
                norm=norm,
                activation=activation,
            )
            blocks.append(block)
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pool is not None:
            x = self.pool(x)
        return self.blocks(x)


class VoVNetV2(Backbone):
    """
    support VoVNetV2 (https://arxiv.org/abs/1911.06667).
    """

    def __init__(
        self,
        stem_channels: tuple[int, int, int],
        mid_channels: tuple[int, ...],
        out_channels: tuple[int, ...],
        num_blocks: tuple[int, ...],
        num_layers: int,
        input_shape: ShapeSpec | None = None,
        norm: str | dict | None = "BN",
        activation: str | dict | None = "ReLU",
        drop_path_rate: float = 0.0,
        depthwise: bool = False,
        *,
        out_features: list[str],
        freeze_at: int = 0,
    ):
        super().__init__()

        if not out_features:
            raise ValueError("`out_features` must contain at least one feature.")

        num_stages = max([{"stem": 0, "stage2": 1, "stage3": 2, "stage4": 3, "stage5": 4}.get(f, 0) for f in out_features])

        self._out_features = list(out_features)

        if input_shape is None:
            input_shape = ShapeSpec(channels=3)

        drop_path_rates = torch.linspace(0.0, drop_path_rate, sum(num_blocks), device="cpu").split(num_blocks)
        self.freeze_at = freeze_at
        self.stem = Stem(input_shape.channels, stem_channels, norm=norm, activation=activation, depthwise=depthwise)
        current_stride = self.stem.stride
        self._out_feature_channels["stem"] = self.stem.out_channels
        self._out_feature_strides["stem"] = current_stride

        in_channels = self.stem.out_channels
        self.stages: list[str] = []
        for index, rates in enumerate(drop_path_rates[:num_stages]):
            name = f"stage{index + 2}"
            stage = OSAStage(
                in_channels=in_channels,
                mid_channels=mid_channels[index],
                out_channels=out_channels[index],
                num_layers=num_layers,
                drop_path_rates=rates.tolist(),
                downsample=index > 0,
                depthwise=depthwise,
                norm=norm,
                activation=activation,
            )
            self.add_module(name, stage)
            self.stages.append(name)
            current_stride *= stage.stride
            self._out_feature_channels[name] = stage.out_channels
            self._out_feature_strides[name] = current_stride
            in_channels = stage.out_channels

        children = [name for name, _ in self.named_children()]
        for out_feature in self._out_features:
            if out_feature not in children:
                raise ValueError(f"Unknown output feature {out_feature!r}. Available children: {', '.join(children)}")

        self.apply(init_weights)
        self.freeze(freeze_at)

    @staticmethod
    def build(name: str, **kwargs: Any) -> "VoVNetV2":
        predefined = {
            "VoVNet-V2-19": vovnet_v2_19,
            "VoVNet-V2-19-Slim": vovnet_v2_19_slim,
            "VoVNet-V2-19-DW": vovnet_v2_19_dw,
            "VoVNet-V2-19-Slim-DW": vovnet_v2_19_slim_dw,
            "VoVNet-V2-39": vovnet_v2_39,
            "VoVNet-V2-57": vovnet_v2_57,
            "VoVNet-V2-99": vovnet_v2_99,
        }

        if name not in predefined:
            raise ValueError(f"`{name}` is not predefined for VoVNetV2. Available names: {', '.join(predefined)}.")

        return predefined[name](**kwargs)

    def freeze(self, freeze_at: int = 0):
        if freeze_at >= 1:
            self.stem.freeze()

        for index, name in enumerate(self.stages, start=2):
            if freeze_at >= index:
                getattr(self, name).freeze()

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        outputs = {}
        x = self.stem(x)
        if "stem" in self._out_features:
            outputs["stem"] = x

        for name in self.stages:
            x = getattr(self, name)(x)
            if name in self._out_features:
                outputs[name] = x

        return outputs


@validate_factory_kwargs("stem_channels", "mid_channels", "out_channels", "num_blocks", "num_layers", "depthwise")
def vovnet_v2_19(**kwargs: Any) -> VoVNetV2:
    return VoVNetV2(
        stem_channels=(64, 64, 128),
        mid_channels=(128, 160, 192, 224),
        out_channels=(256, 512, 768, 1024),
        num_blocks=(1, 1, 1, 1),
        num_layers=3,
        depthwise=False,
        **kwargs,
    )


@validate_factory_kwargs("stem_channels", "mid_channels", "out_channels", "num_blocks", "num_layers", "depthwise")
def vovnet_v2_19_slim(**kwargs: Any) -> VoVNetV2:
    return VoVNetV2(
        stem_channels=(64, 64, 128),
        mid_channels=(64, 80, 96, 112),
        out_channels=(112, 256, 384, 512),
        num_blocks=(1, 1, 1, 1),
        num_layers=3,
        depthwise=False,
        **kwargs,
    )


@validate_factory_kwargs("stem_channels", "mid_channels", "out_channels", "num_blocks", "num_layers", "depthwise")
def vovnet_v2_19_dw(**kwargs: Any) -> VoVNetV2:
    return VoVNetV2(
        stem_channels=(64, 64, 64),
        mid_channels=(128, 160, 192, 224),
        out_channels=(256, 512, 768, 1024),
        num_blocks=(1, 1, 1, 1),
        num_layers=3,
        depthwise=True,
        **kwargs,
    )


@validate_factory_kwargs("stem_channels", "mid_channels", "out_channels", "num_blocks", "num_layers", "depthwise")
def vovnet_v2_19_slim_dw(**kwargs: Any) -> VoVNetV2:
    return VoVNetV2(
        stem_channels=(64, 64, 64),
        mid_channels=(64, 80, 96, 112),
        out_channels=(112, 256, 384, 512),
        num_blocks=(1, 1, 1, 1),
        num_layers=3,
        depthwise=True,
        **kwargs,
    )


@validate_factory_kwargs("stem_channels", "mid_channels", "out_channels", "num_blocks", "num_layers", "depthwise")
def vovnet_v2_39(**kwargs: Any) -> VoVNetV2:
    return VoVNetV2(
        stem_channels=(64, 64, 128),
        mid_channels=(128, 160, 192, 224),
        out_channels=(256, 512, 768, 1024),
        num_blocks=(1, 1, 2, 2),
        num_layers=5,
        depthwise=False,
        **kwargs,
    )


@validate_factory_kwargs("stem_channels", "mid_channels", "out_channels", "num_blocks", "num_layers", "depthwise")
def vovnet_v2_57(**kwargs: Any) -> VoVNetV2:
    return VoVNetV2(
        stem_channels=(64, 64, 128),
        mid_channels=(128, 160, 192, 224),
        out_channels=(256, 512, 768, 1024),
        num_blocks=(1, 1, 4, 3),
        num_layers=5,
        depthwise=False,
        **kwargs,
    )


@validate_factory_kwargs("stem_channels", "mid_channels", "out_channels", "num_blocks", "num_layers", "depthwise")
def vovnet_v2_99(**kwargs: Any) -> VoVNetV2:
    return VoVNetV2(
        stem_channels=(64, 64, 128),
        mid_channels=(128, 160, 192, 224),
        out_channels=(256, 512, 768, 1024),
        num_blocks=(1, 3, 9, 3),
        num_layers=5,
        depthwise=False,
        **kwargs,
    )
