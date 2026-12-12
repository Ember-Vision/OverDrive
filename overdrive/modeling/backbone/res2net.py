from collections.abc import Sequence

import torch
import torch.nn as nn
from torch.utils import checkpoint

from overdrive.layers import CNNBlock
from overdrive.layers import Conv2d
from overdrive.layers import ShapeSpec
from overdrive.layers import get_activation
from overdrive.layers import weight_init
from .base import Backbone
from .base import validate_factory_kwargs
from .resnet import BasicStem

__all__ = ["Res2Net"]


class Bottle2neck(CNNBlock):
    """
    Multi-scale residual bottleneck
    """

    expansion = 4

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
        dilation: int = 1,
        base_width: int = 26,
        scale: int = 4,
        norm: str | dict = "BN",
        activation: str | dict = "ReLU",
        use_checkpoint: bool = False,
    ):
        super().__init__(in_channels, out_channels, stride)

        self.width = (out_channels // self.expansion) * base_width // 64
        self.scale = scale
        self.is_first = stride > 1 or downsample is not None
        if self.width < 1 or scale < 1:
            raise ValueError("Res2Net requires a positive branch width and scale.")

        self.conv1 = Conv2d(in_channels, self.width * scale, kernel_size=1, norm=norm, activation=activation)
        self.convs = nn.ModuleList()
        for _ in range(max(1, scale - 1)):
            self.convs.append(Conv2d(self.width, self.width, kernel_size=3, stride=stride, dilation=dilation, norm=norm, activation=activation))

        self.pool = nn.AvgPool2d(kernel_size=3, stride=stride, padding=1) if self.is_first else None
        self.conv3 = Conv2d(self.width * scale, out_channels, kernel_size=1, norm=norm)
        self.downsample = downsample
        self.activation = get_activation(activation)
        self.use_checkpoint = use_checkpoint

        for layer in [self.conv1, *self.convs, self.conv3]:
            weight_init.c2_msra_fill(layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        def _inner_forward(x):
            splits = torch.split(self.conv1(x), self.width, dim=1)
            branches = []
            for index, conv in enumerate(self.convs):
                branch = splits[index]
                if index > 0 and not self.is_first:
                    branch = branches[-1] + branch
                branches.append(conv(branch))

            if self.scale > 1:
                last = splits[-1]
                if self.pool is not None:
                    last = self.pool(last)
                branches.append(last)

            out = self.conv3(torch.cat(branches, dim=1))
            shortcut = self.downsample(x) if self.downsample is not None else x
            out += shortcut
            if self.activation is not None:
                out = self.activation(out)

            return out

        if self.use_checkpoint:
            return checkpoint.checkpoint(_inner_forward, x, use_reentrant=False)
        return _inner_forward(x)


class Res2Net(Backbone):
    """
    support Res2Net (https://arxiv.org/abs/1904.01169).
    """

    def __init__(
        self,
        stem_class: type[BasicStem],
        block_class: type[Bottle2neck],
        num_blocks: list[int],
        out_channels_per_stage: list[int],
        input_shape: ShapeSpec | None = None,
        stem_out_channels: int = 64,
        strides: Sequence[int] = (1, 2, 2, 2),
        dilations: Sequence[int] = (1, 1, 1, 1),
        base_width: int = 26,
        scale: int = 4,
        use_checkpoint: bool = False,
        norm: str | dict = "BN",
        activation: str | dict = "ReLU",
        *,
        out_features: list[str],
        freeze_at: int = 0,
    ):
        super().__init__()

        if not out_features:
            raise ValueError("`out_features` must contain at least one feature.")

        num_stages = max([{"stem": 0, "res2": 1, "res3": 2, "res4": 3, "res5": 4}.get(f, 0) for f in out_features])

        self._out_features = list(out_features)

        if input_shape is None:
            input_shape = ShapeSpec(channels=3)

        self.freeze_at = freeze_at

        num_blocks = num_blocks[:num_stages]
        out_channels_per_stage = out_channels_per_stage[:num_stages]
        strides = strides[:num_stages]
        dilations = dilations[:num_stages]

        self.stem = stem_class(input_shape.channels, stem_out_channels, norm=norm, activation=activation)
        cur_stride = self.stem.stride
        self._out_feature_strides["stem"] = cur_stride
        self._out_feature_channels["stem"] = self.stem.out_channels

        in_channels = self.stem.out_channels
        prev_dilation = 1
        self.stages = []
        for idx, (num_block, out_channels, stride, dilation) in enumerate(zip(num_blocks, out_channels_per_stage, strides, dilations, strict=True), start=2):
            name = f"res{idx}"
            stage = Res2Net.make_stage(
                block_class,
                num_block,
                in_channels,
                out_channels,
                stride,
                dilation=dilation,
                first_dilation=prev_dilation,
                base_width=base_width,
                scale=scale,
                norm=norm,
                activation=activation,
                use_checkpoint=use_checkpoint,
            )
            self.add_module(name, stage)
            self.stages.append(name)
            self._out_feature_channels[name] = out_channels
            cur_stride *= stride
            self._out_feature_strides[name] = cur_stride
            in_channels = out_channels
            prev_dilation = dilation

        children = [name for name, _ in self.named_children()]
        for out_feature in self._out_features:
            if out_feature not in children:
                raise ValueError(f"Unknown output feature {out_feature!r}. Available children: {', '.join(children)}")

        self.freeze(freeze_at)

    @staticmethod
    def build(name: str, **kwargs) -> "Res2Net":
        predefined = {
            "Res2Net-50-26w-4s": res2net50_26w_4s,
            "Res2Net-50-26w-6s": res2net50_26w_6s,
            "Res2Net-50-26w-8s": res2net50_26w_8s,
            "Res2Net-50-48w-2s": res2net50_48w_2s,
            "Res2Net-50-14w-8s": res2net50_14w_8s,
            "Res2Net-101-26w-4s": res2net101_26w_4s,
        }

        if name not in predefined:
            raise ValueError(f"`{name}` is not predefined for Res2Net. Available names: {', '.join(predefined)}.")

        return predefined[name](**kwargs)

    @staticmethod
    def make_stage(
        block_class: type[Bottle2neck],
        num_blocks: int,
        in_channels: int,
        out_channels: int,
        stride: int,
        dilation: int = 1,
        first_dilation: int | None = None,
        base_width: int = 26,
        scale: int = 4,
        norm: str | dict = "BN",
        activation: str | dict = "ReLU",
        use_checkpoint: bool = False,
    ) -> nn.Sequential:
        downsample = None
        if stride != 1 or in_channels != out_channels:
            downsample = Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, norm=norm)
            weight_init.c2_msra_fill(downsample)

        block_kwargs = dict(base_width=base_width, scale=scale, norm=norm, activation=activation, use_checkpoint=use_checkpoint)
        layers = [
            block_class(
                in_channels,
                out_channels,
                stride=stride,
                downsample=downsample,
                dilation=first_dilation if first_dilation is not None else dilation,
                **block_kwargs,
            )
        ]
        for _ in range(1, num_blocks):
            layers.append(block_class(out_channels, out_channels, dilation=dilation, **block_kwargs))
        return nn.Sequential(*layers)

    def freeze(self, freeze_at: int = 0):
        if freeze_at >= 1:
            self.stem.freeze()

        for idx, stage_name in enumerate(self.stages, start=2):
            if freeze_at >= idx:
                stage = getattr(self, stage_name)
                for block in stage.children():
                    block.freeze()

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


_RES2NET_FACTORY_KEYS = ("stem_class", "block_class", "num_blocks", "out_channels_per_stage", "base_width", "scale")


@validate_factory_kwargs(*_RES2NET_FACTORY_KEYS)
def res2net50_26w_4s(**kwargs) -> Res2Net:
    return Res2Net(
        stem_class=BasicStem,
        block_class=Bottle2neck,
        num_blocks=[3, 4, 6, 3],
        out_channels_per_stage=[256, 512, 1024, 2048],
        base_width=26,
        scale=4,
        **kwargs,
    )


@validate_factory_kwargs(*_RES2NET_FACTORY_KEYS)
def res2net50_26w_6s(**kwargs) -> Res2Net:
    return Res2Net(
        stem_class=BasicStem,
        block_class=Bottle2neck,
        num_blocks=[3, 4, 6, 3],
        out_channels_per_stage=[256, 512, 1024, 2048],
        base_width=26,
        scale=6,
        **kwargs,
    )


@validate_factory_kwargs(*_RES2NET_FACTORY_KEYS)
def res2net50_26w_8s(**kwargs) -> Res2Net:
    return Res2Net(
        stem_class=BasicStem,
        block_class=Bottle2neck,
        num_blocks=[3, 4, 6, 3],
        out_channels_per_stage=[256, 512, 1024, 2048],
        base_width=26,
        scale=8,
        **kwargs,
    )


@validate_factory_kwargs(*_RES2NET_FACTORY_KEYS)
def res2net50_48w_2s(**kwargs) -> Res2Net:
    return Res2Net(
        stem_class=BasicStem,
        block_class=Bottle2neck,
        num_blocks=[3, 4, 6, 3],
        out_channels_per_stage=[256, 512, 1024, 2048],
        base_width=48,
        scale=2,
        **kwargs,
    )


@validate_factory_kwargs(*_RES2NET_FACTORY_KEYS)
def res2net50_14w_8s(**kwargs) -> Res2Net:
    return Res2Net(
        stem_class=BasicStem,
        block_class=Bottle2neck,
        num_blocks=[3, 4, 6, 3],
        out_channels_per_stage=[256, 512, 1024, 2048],
        base_width=14,
        scale=8,
        **kwargs,
    )


@validate_factory_kwargs(*_RES2NET_FACTORY_KEYS)
def res2net101_26w_4s(**kwargs) -> Res2Net:
    return Res2Net(
        stem_class=BasicStem,
        block_class=Bottle2neck,
        num_blocks=[3, 4, 23, 3],
        out_channels_per_stage=[256, 512, 1024, 2048],
        base_width=26,
        scale=4,
        **kwargs,
    )
