import math
from typing import Any

import torch
import torch.nn as nn

from overdrive.layers import CNNBlock
from overdrive.layers import Conv2d
from overdrive.layers import ShapeSpec
from overdrive.layers import get_activation
from overdrive.layers import get_norm
from overdrive.layers import make_divisible
from .base import Backbone
from .base import validate_factory_kwargs
from .mobilenet_v2 import InvertedResidual

__all__ = ["MixNet"]


# Each row contains (out_channels, dw_kernels, stride, expand_ratio, expand_groups, project_groups, se_ratio, activation).
MIXNET_S_ARCH = [
    [(16, (3,), 1, 1, 1, 1, 0.0, "ReLU")],
    [(24, (3,), 2, 6, 2, 2, 0.0, "ReLU"), (24, (3,), 1, 3, 2, 2, 0.0, "ReLU")],
    [(40, (3, 5, 7), 2, 6, 1, 1, 0.5, "SiLU"), (40, (3, 5), 1, 6, 2, 2, 0.5, "SiLU")],
    [(80, (3, 5, 7), 2, 6, 1, 2, 0.25, "SiLU"), (80, (3, 5), 1, 6, 1, 2, 0.25, "SiLU"), (120, (3, 5, 7), 1, 6, 2, 2, 0.5, "SiLU"), (120, (3, 5, 7, 9), 1, 3, 2, 2, 0.5, "SiLU")],
    [(200, (3, 5, 7, 9, 11), 2, 6, 1, 1, 0.5, "SiLU"), (200, (3, 5, 7, 9), 1, 6, 1, 2, 0.5, "SiLU")],
]

MIXNET_M_ARCH = [
    [(24, (3,), 1, 1, 1, 1, 0.0, "ReLU")],
    [(32, (3, 5, 7), 2, 6, 2, 2, 0.0, "ReLU"), (32, (3,), 1, 3, 2, 2, 0.0, "ReLU")],
    [(40, (3, 5, 7, 9), 2, 6, 1, 1, 0.5, "SiLU"), (40, (3, 5), 1, 6, 2, 2, 0.5, "SiLU")],
    [(80, (3, 5, 7), 2, 6, 1, 1, 0.25, "SiLU"), (80, (3, 5, 7, 9), 1, 6, 2, 2, 0.25, "SiLU"), (120, (3,), 1, 6, 1, 1, 0.5, "SiLU"), (120, (3, 5, 7, 9), 1, 3, 2, 2, 0.5, "SiLU")],
    [(200, (3, 5, 7, 9), 2, 6, 1, 1, 0.5, "SiLU"), (200, (3, 5, 7, 9), 1, 6, 1, 2, 0.5, "SiLU")],
]

MIXNET_L_ARCH = [
    [(32, (3,), 1, 1, 1, 1, 0.0, "ReLU")],
    [(40, (3, 5, 7), 2, 6, 2, 2, 0.0, "ReLU"), (40, (3,), 1, 3, 2, 2, 0.0, "ReLU")],
    [(56, (3, 5, 7, 9), 2, 6, 1, 1, 0.5, "SiLU"), (56, (3, 5), 1, 6, 2, 2, 0.5, "SiLU")],
    [(104, (3, 5, 7), 2, 6, 1, 1, 0.25, "SiLU"), (104, (3, 5, 7, 9), 1, 6, 2, 2, 0.25, "SiLU"), (160, (3,), 1, 6, 1, 1, 0.5, "SiLU"), (160, (3, 5, 7, 9), 1, 3, 2, 2, 0.5, "SiLU")],
    [(264, (3, 5, 7, 9), 2, 6, 1, 1, 0.5, "SiLU"), (264, (3, 5, 7, 9), 1, 6, 1, 2, 0.5, "SiLU")],
]

MIXNET_XL_ARCH = [
    [(40, (3,), 1, 1, 1, 1, 0.0, "ReLU")],
    [(48, (3, 5, 7), 2, 6, 2, 2, 0.0, "ReLU"), (48, (3,), 1, 3, 2, 2, 0.0, "ReLU")],
    [(64, (3, 5, 7, 9), 2, 6, 1, 1, 0.5, "SiLU"), (64, (3, 5), 1, 6, 2, 2, 0.5, "SiLU")],
    [(128, (3, 5, 7), 2, 6, 1, 1, 0.25, "SiLU"), (128, (3, 5, 7, 9), 1, 6, 2, 2, 0.25, "SiLU"), (192, (3,), 1, 6, 1, 1, 0.5, "SiLU"), (192, (3, 5, 7, 9), 1, 3, 2, 2, 0.5, "SiLU")],
    [(320, (3, 5, 7, 9), 2, 6, 1, 1, 0.5, "SiLU"), (320, (3, 5, 7, 9), 1, 6, 1, 2, 0.5, "SiLU")],
]

MIXNET_XXL_ARCH = [
    [(56, (3,), 1, 1, 1, 1, 0.0, "ReLU")],
    [(80, (3, 5, 7), 2, 6, 2, 2, 0.0, "ReLU"), (80, (3,), 1, 3, 2, 2, 0.0, "ReLU")],
    [(96, (3, 5, 7, 9), 2, 6, 1, 1, 0.5, "SiLU"), (96, (3, 5), 1, 6, 2, 2, 0.5, "SiLU")],
    [(192, (3, 5, 7), 2, 6, 1, 1, 0.25, "SiLU"), (192, (3, 5, 7, 9), 1, 6, 2, 2, 0.25, "SiLU"), (288, (3,), 1, 6, 1, 1, 0.5, "SiLU"), (288, (3, 5, 7, 9), 1, 3, 2, 2, 0.5, "SiLU")],
    [(480, (3, 5, 7, 9), 2, 6, 1, 1, 0.5, "SiLU"), (480, (3, 5, 7, 9), 1, 6, 1, 2, 0.5, "SiLU")],
]


class Stem(CNNBlock):
    def __init__(self, in_channels: int, out_channels: int, norm: str | dict | None = "BN"):
        super().__init__(in_channels, out_channels, 2)
        self.conv = Conv2d(in_channels, out_channels, kernel_size=3, stride=2, norm=norm, activation="ReLU")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


def _split_channels(channels: int, num_groups: int) -> tuple[int, ...]:
    per_group, remainder = divmod(channels, num_groups)
    return (per_group + remainder,) + (per_group,) * (num_groups - 1)


class MixedConv2d(nn.Module):
    """
    Apply one kernel per channel split, then normalize and activate the concatenated output.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernels: tuple[int, ...],
        stride: int = 1,
        depthwise: bool = False,
        norm: str | dict | None = "BN",
        activation: str | dict | None = None,
    ):
        super().__init__()

        self.in_splits = _split_channels(in_channels, len(kernels))
        out_splits = _split_channels(out_channels, len(kernels))
        self.convs = nn.ModuleList(
            nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=kernel // 2, groups=in_ch if depthwise else 1, bias=False)
            for in_ch, out_ch, kernel in zip(self.in_splits, out_splits, kernels, strict=True)
        )
        self.norm = get_norm(norm, out_channels)
        self.activation = get_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if len(self.convs) == 1:
            x = self.convs[0](x)
        else:
            splits = x.split(self.in_splits, dim=1)
            x = torch.cat([conv(split) for conv, split in zip(self.convs, splits, strict=True)], dim=1)

        if self.norm is not None:
            x = self.norm(x)
        if self.activation is not None:
            x = self.activation(x)
        return x


class SqueezeExcite(nn.Module):
    def __init__(self, channels: int, reduced_channels: int, activation: str | dict):
        super().__init__()

        self.conv_reduce = nn.Conv2d(channels, reduced_channels, 1)
        self.activation = get_activation(activation)
        self.conv_expand = nn.Conv2d(reduced_channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.mean((2, 3), keepdim=True)
        scale = self.conv_expand(self.activation(self.conv_reduce(scale)))
        return x * scale.sigmoid()


class MixNetBlock(CNNBlock):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dw_kernels: tuple[int, ...],
        stride: int,
        expand_ratio: int,
        expand_groups: int,
        project_groups: int,
        se_ratio: float,
        norm: str | dict | None,
        activation: str | dict,
    ):
        super().__init__(in_channels, out_channels, stride)

        mid_channels = make_divisible(in_channels * expand_ratio, 8)
        self.expand = MixedConv2d(in_channels, mid_channels, (1,) * expand_groups, norm=norm, activation=activation)
        self.depthwise = MixedConv2d(mid_channels, mid_channels, dw_kernels, stride=stride, depthwise=True, norm=norm, activation=activation)
        self.se = SqueezeExcite(mid_channels, round(in_channels * se_ratio), activation) if se_ratio else None
        self.project = MixedConv2d(mid_channels, out_channels, (1,) * project_groups, norm=norm)
        self.use_residual = stride == 1 and in_channels == out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.depthwise(self.expand(x))
        if self.se is not None:
            out = self.se(out)
        out = self.project(out)
        return out + x if self.use_residual else out


class MixNet(Backbone):
    """
    support MixNet (https://arxiv.org/abs/1907.09595).
    """

    def __init__(
        self,
        arch: list[list],
        repeats: tuple[tuple[int, ...], ...],
        width_multi: float = 1.0,
        input_shape: ShapeSpec | None = None,
        norm: str | dict | None = "BN",
        *,
        out_features: list[str],
        freeze_at: int = 0,
    ):
        super().__init__()

        if not out_features:
            raise ValueError("`out_features` must contain at least one feature.")

        num_stages = max([{"stem": 0, "stage1": 1, "stage2": 2, "stage3": 3, "stage4": 4, "stage5": 5, "conv5": 5}.get(name, 0) for name in out_features])

        self._out_features = list(out_features)

        if input_shape is None:
            input_shape = ShapeSpec(channels=3)

        self.freeze_at = freeze_at

        stem_channels = make_divisible(arch[0][0][0] * width_multi, 8)
        self.stem = Stem(input_shape.channels, stem_channels, norm)
        current_stride = self.stem.stride
        self._out_feature_channels["stem"] = stem_channels
        self._out_feature_strides["stem"] = current_stride

        self.stages = []
        in_channels = stem_channels
        for index, (stage_cfg, stage_repeats) in enumerate(zip(arch[:num_stages], repeats[:num_stages], strict=True), start=1):
            blocks = []
            for block_cfg, count in zip(stage_cfg, stage_repeats, strict=True):
                channels, dw_kernels, first_stride, expand_ratio, expand_groups, project_groups, se_ratio, activation = block_cfg
                out_channels = make_divisible(channels * width_multi, 8)
                for repeat in range(count):
                    stride = first_stride if repeat == 0 else 1
                    if index == 1:
                        block = InvertedResidual(in_channels, out_channels, stride=stride, expand_ratio=1, norm=norm, activation=activation)
                    else:
                        block = MixNetBlock(in_channels, out_channels, dw_kernels, stride, expand_ratio, expand_groups, project_groups, se_ratio, norm, activation)
                    blocks.append(block)
                    in_channels = out_channels
                    current_stride *= stride

            name = f"stage{index}"
            self.add_module(name, nn.Sequential(*blocks))
            self.stages.append(name)
            self._out_feature_channels[name] = in_channels
            self._out_feature_strides[name] = current_stride

        if "conv5" in self._out_features:
            self.conv5 = Conv2d(in_channels, 1536, kernel_size=1, norm=norm, activation="ReLU")
            self.stages.append("conv5")
            self._out_feature_channels["conv5"] = 1536
            self._out_feature_strides["conv5"] = self._out_feature_strides["stage5"]

        for name in self._out_features:
            if name not in self._out_feature_channels:
                raise ValueError(f"Unknown output feature {name!r}. Available features: stem, stage1, stage2, stage3, stage4, stage5, conv5.")

        self.apply(self._init_weights)
        self.freeze(freeze_at)

    @staticmethod
    def build(name: str, **kwargs: Any) -> "MixNet":
        predefined = {
            "MixNet-Small": mixnet_small,
            "MixNet-Medium": mixnet_medium,
            "MixNet-Large": mixnet_large,
            "MixNet-XLarge": mixnet_xlarge,
            "MixNet-XXLarge": mixnet_xxlarge,
        }
        if name not in predefined:
            raise ValueError(f"`{name}` is not predefined for MixNet. Available names: {', '.join(predefined)}.")
        return predefined[name](**kwargs)

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, nn.Conv2d):
            fan_out = math.prod(module.kernel_size) * module.out_channels // module.groups
            nn.init.normal_(module.weight, std=math.sqrt(2.0 / fan_out))
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.BatchNorm2d, nn.SyncBatchNorm)) and module.affine:
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def freeze(self, freeze_at: int = 0):
        if freeze_at >= 1:
            self.stem.freeze()

        for index, name in enumerate(self.stages, start=2):
            if freeze_at >= index:
                stage = getattr(self, name)
                if name == "conv5":
                    stage.freeze()
                else:
                    stage.eval()
                    for block in stage:
                        block.freeze()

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


@validate_factory_kwargs("arch", "repeats")
def mixnet_small(**kwargs: Any) -> MixNet:
    return MixNet(arch=MIXNET_S_ARCH, repeats=((1,), (1, 1), (1, 3), (1, 2, 1, 2), (1, 2)), **kwargs)


@validate_factory_kwargs("arch", "repeats")
def mixnet_medium(**kwargs: Any) -> MixNet:
    return MixNet(arch=MIXNET_M_ARCH, repeats=((1,), (1, 1), (1, 3), (1, 3, 1, 3), (1, 3)), **kwargs)


@validate_factory_kwargs("arch", "repeats")
def mixnet_large(**kwargs: Any) -> MixNet:
    return MixNet(arch=MIXNET_L_ARCH, repeats=((1,), (1, 1), (1, 3), (1, 3, 1, 3), (1, 3)), **kwargs)


@validate_factory_kwargs("arch", "repeats")
def mixnet_xlarge(**kwargs: Any) -> MixNet:
    return MixNet(arch=MIXNET_XL_ARCH, repeats=((1,), (1, 1), (1, 4), (1, 4, 1, 4), (1, 4)), **kwargs)


@validate_factory_kwargs("arch", "repeats")
def mixnet_xxlarge(**kwargs: Any) -> MixNet:
    return MixNet(arch=MIXNET_XXL_ARCH, repeats=((1,), (1, 2), (1, 4), (1, 4, 1, 4), (1, 4)), **kwargs)
