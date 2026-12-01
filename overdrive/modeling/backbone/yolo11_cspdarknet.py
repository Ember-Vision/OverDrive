import torch
import torch.nn as nn

from overdrive.layers import CNNBlock
from overdrive.layers import Conv2d
from overdrive.layers import ShapeSpec
from .base import Backbone
from .base import validate_factory_kwargs
from .cspnext import SPPFBottleneck

__all__ = ["YOLO11CSPDarkNet"]


class Stem(CNNBlock):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm: str | dict | nn.Module | None,
        activation: str | dict | nn.Module | None,
    ):
        super().__init__(in_channels, out_channels, 2)

        self.conv = Conv2d(in_channels, out_channels, kernel_size=3, stride=2, norm=norm, activation=activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Bottleneck(CNNBlock):
    def __init__(
        self,
        channels: int,
        add_identity: bool = True,
        expand_ratio: float = 0.5,
        norm: str | dict | nn.Module | None = {"name": "BN", "eps": 0.001, "momentum": 0.03},
        activation: str | dict | nn.Module | None = "SiLU",
    ):
        super().__init__(channels, channels, 1)

        mid_channels = int(channels * expand_ratio)
        self.conv1 = Conv2d(channels, mid_channels, kernel_size=3, norm=norm, activation=activation)
        self.conv2 = Conv2d(mid_channels, channels, kernel_size=3, norm=norm, activation=activation)
        self.add_identity = add_identity

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(self.conv1(x))
        if self.add_identity:
            out = out + x
        return out


class CSPBottleneck(CNNBlock):
    """
    Fuse a bottleneck branch with a parallel projection.
    """

    def __init__(
        self,
        channels: int,
        norm: str | dict | nn.Module | None,
        activation: str | dict | nn.Module | None,
    ):
        super().__init__(channels, channels, 1)

        mid_channels = channels // 2
        self.main_conv = Conv2d(channels, mid_channels, kernel_size=1, norm=norm, activation=activation)
        self.short_conv = Conv2d(channels, mid_channels, kernel_size=1, norm=norm, activation=activation)
        self.fuse_conv = Conv2d(2 * mid_channels, channels, kernel_size=1, norm=norm, activation=activation)
        self.blocks = nn.Sequential(
            Bottleneck(mid_channels, expand_ratio=1.0, norm=norm, activation=activation),
            Bottleneck(mid_channels, expand_ratio=1.0, norm=norm, activation=activation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        main = self.blocks(self.main_conv(x))
        shortcut = self.short_conv(x)
        return self.fuse_conv(torch.cat((main, shortcut), dim=1))


class CSPLayer(CNNBlock):
    """
    Fuse two projected branches and the intermediate bottleneck outputs.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        norm: str | dict | nn.Module | None,
        activation: str | dict | nn.Module | None,
        *,
        use_nested_blocks: bool,
        expand_ratio: float = 0.5,
    ):
        super().__init__(in_channels, out_channels, 1)

        mid_channels = int(out_channels * expand_ratio)
        self.split_conv = Conv2d(in_channels, 2 * mid_channels, kernel_size=1, norm=norm, activation=activation)
        self.fuse_conv = Conv2d((2 + num_blocks) * mid_channels, out_channels, kernel_size=1, norm=norm, activation=activation)
        block = CSPBottleneck if use_nested_blocks else Bottleneck
        self.blocks = nn.ModuleList(block(mid_channels, norm=norm, activation=activation) for _ in range(num_blocks))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut, main = self.split_conv(x).chunk(2, dim=1)
        features = [shortcut, main]
        for block in self.blocks:
            main = block(main)
            features.append(main)
        return self.fuse_conv(torch.cat(features, dim=1))


class SpatialSelfAttention(nn.Module):
    def __init__(self, channels: int, norm: str | dict | nn.Module | None):
        super().__init__()

        self.num_heads = max(channels // 64, 1)
        self.head_dim = channels // self.num_heads
        self.key_dim = self.head_dim // 2
        if channels % self.num_heads or self.key_dim == 0:
            raise ValueError(f"Cannot split {channels} channels into {self.num_heads} attention heads with nonzero key dimensions.")
        self.scale = self.key_dim**-0.5

        projected_channels = channels + 2 * self.key_dim * self.num_heads
        self.query_key_value = Conv2d(channels, projected_channels, kernel_size=1, norm=norm, activation=None)
        self.projection = Conv2d(channels, channels, kernel_size=1, norm=norm, activation=None)
        self.position_embedding = Conv2d(channels, channels, kernel_size=3, groups=channels, norm=norm, activation=None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        projected = self.query_key_value(x).reshape(batch, self.num_heads, 2 * self.key_dim + self.head_dim, height * width)
        query, key, value = projected.split((self.key_dim, self.key_dim, self.head_dim), dim=2)

        attention = ((query * self.scale).transpose(-2, -1) @ key).softmax(dim=-1)
        attended = (value @ attention.transpose(-2, -1)).reshape(batch, channels, height, width)
        position = self.position_embedding(value.reshape(batch, channels, height, width))
        return self.projection(attended + position)


class SpatialAttentionBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        norm: str | dict | nn.Module | None,
        activation: str | dict | nn.Module | None,
    ):
        super().__init__()

        self.attention = SpatialSelfAttention(channels, norm=norm)
        self.ffn = nn.Sequential(
            Conv2d(channels, 2 * channels, kernel_size=1, norm=norm, activation=activation),
            Conv2d(2 * channels, channels, kernel_size=1, norm=norm, activation=None),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(x)
        return x + self.ffn(x)


class PartialSpatialAttention(CNNBlock):
    """
    Apply spatial attention to half of the projected channels.
    """

    def __init__(
        self,
        channels: int,
        num_blocks: int,
        norm: str | dict | nn.Module | None,
        activation: str | dict | nn.Module | None,
    ):
        super().__init__(channels, channels, 1)

        mid_channels = channels // 2
        self.split_conv = Conv2d(channels, 2 * mid_channels, kernel_size=1, norm=norm, activation=activation)
        self.fuse_conv = Conv2d(2 * mid_channels, channels, kernel_size=1, norm=norm, activation=activation)
        self.blocks = nn.Sequential(*(SpatialAttentionBlock(mid_channels, norm=norm, activation=activation) for _ in range(num_blocks)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut, main = self.split_conv(x).chunk(2, dim=1)
        return self.fuse_conv(torch.cat((shortcut, self.blocks(main)), dim=1))


class CSPDarkNetStage(CNNBlock):
    def __init__(
        self,
        in_channels: int,
        downsample_channels: int,
        out_channels: int,
        num_blocks: int,
        expand_ratio: float,
        use_nested_blocks: bool,
        use_spp: bool,
        norm: str | dict | nn.Module | None,
        activation: str | dict | nn.Module | None,
    ):
        super().__init__(in_channels, out_channels, 2)

        self.downsample = Conv2d(in_channels, downsample_channels, kernel_size=3, stride=2, norm=norm, activation=activation)
        self.csp = CSPLayer(
            downsample_channels,
            out_channels,
            num_blocks,
            norm=norm,
            activation=activation,
            use_nested_blocks=use_nested_blocks,
            expand_ratio=expand_ratio,
        )
        self.spp = None
        if use_spp:
            self.spp = SPPFBottleneck(out_channels, out_channels, norm=norm, activation=activation)
            self.attention = PartialSpatialAttention(out_channels, num_blocks, norm=norm, activation=activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.csp(self.downsample(x))
        if self.spp is not None:
            x = self.attention(self.spp(x))
        return x


class YOLO11CSPDarkNet(Backbone):
    """
    CSPDarkNet backbone used by the Ultralytics YOLO11 detection models.

    Args:
        stem_channels: Number of output channels in the stem.
        stage_configs: Tuples of (downsample_channels, out_channels, num_blocks,
            expand_ratio, use_nested_blocks) for stages 2 through 5.
        out_features: Names of the stem or stage features to return.
        freeze_at: Freeze the stem at 1, stage2 at 2, and so on.
    """

    def __init__(
        self,
        stem_channels: int,
        stage_configs: tuple[tuple[int, int, int, float, bool], ...],
        input_shape: ShapeSpec | None = None,
        norm: str | dict | nn.Module | None = {"name": "BN", "eps": 0.001, "momentum": 0.03},
        activation: str | dict | nn.Module | None = "SiLU",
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
            downsample_channels, out_channels, num_blocks, expand_ratio, use_nested_blocks = stage_config
            stage_name = f"stage{index}"
            stage = CSPDarkNetStage(
                in_channels=in_channels,
                downsample_channels=downsample_channels,
                out_channels=out_channels,
                num_blocks=num_blocks,
                expand_ratio=expand_ratio,
                use_nested_blocks=use_nested_blocks,
                use_spp=index == 5,
                norm=norm,
                activation=activation,
            )
            self.add_module(stage_name, stage)
            self.stages.append(stage_name)
            self._out_feature_channels[stage_name] = out_channels
            current_stride *= stage.stride
            self._out_feature_strides[stage_name] = current_stride
            in_channels = out_channels

        children = [name for name, _ in self.named_children()]
        for out_feature in self._out_features:
            if out_feature not in children:
                raise ValueError(f"Unknown output feature {out_feature!r}. Available children: {', '.join(children)}")

        self.freeze(freeze_at)

    @staticmethod
    def build(name: str, **kwargs):
        predefined = {
            "YOLO11CSPDarkNet-Nano": yolo11_cspdarknet_nano,
            "YOLO11CSPDarkNet-Small": yolo11_cspdarknet_small,
            "YOLO11CSPDarkNet-Medium": yolo11_cspdarknet_medium,
            "YOLO11CSPDarkNet-Large": yolo11_cspdarknet_large,
            "YOLO11CSPDarkNet-XLarge": yolo11_cspdarknet_xlarge,
        }

        if name not in predefined:
            raise ValueError(f"`{name}` is not predefined for YOLO11CSPDarkNet. Available names: {', '.join(predefined)}.")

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
def yolo11_cspdarknet_nano(**kwargs):
    return YOLO11CSPDarkNet(
        stem_channels=16,
        stage_configs=(
            (32, 64, 1, 0.25, False),
            (64, 128, 1, 0.25, False),
            (128, 128, 1, 0.5, True),
            (256, 256, 1, 0.5, True),
        ),
        **kwargs,
    )


@validate_factory_kwargs("stem_channels", "stage_configs")
def yolo11_cspdarknet_small(**kwargs):
    return YOLO11CSPDarkNet(
        stem_channels=32,
        stage_configs=(
            (64, 128, 1, 0.25, False),
            (128, 256, 1, 0.25, False),
            (256, 256, 1, 0.5, True),
            (512, 512, 1, 0.5, True),
        ),
        **kwargs,
    )


@validate_factory_kwargs("stem_channels", "stage_configs")
def yolo11_cspdarknet_medium(**kwargs):
    return YOLO11CSPDarkNet(
        stem_channels=64,
        stage_configs=(
            (128, 256, 1, 0.25, True),
            (256, 512, 1, 0.25, True),
            (512, 512, 1, 0.5, True),
            (512, 512, 1, 0.5, True),
        ),
        **kwargs,
    )


@validate_factory_kwargs("stem_channels", "stage_configs")
def yolo11_cspdarknet_large(**kwargs):
    return YOLO11CSPDarkNet(
        stem_channels=64,
        stage_configs=(
            (128, 256, 2, 0.25, True),
            (256, 512, 2, 0.25, True),
            (512, 512, 2, 0.5, True),
            (512, 512, 2, 0.5, True),
        ),
        **kwargs,
    )


@validate_factory_kwargs("stem_channels", "stage_configs")
def yolo11_cspdarknet_xlarge(**kwargs):
    return YOLO11CSPDarkNet(
        stem_channels=96,
        stage_configs=(
            (192, 384, 2, 0.25, True),
            (384, 768, 2, 0.25, True),
            (768, 768, 2, 0.5, True),
            (768, 768, 2, 0.5, True),
        ),
        **kwargs,
    )
