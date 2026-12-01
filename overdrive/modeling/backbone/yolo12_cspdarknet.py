import torch
import torch.nn as nn

from overdrive.layers import CNNBlock
from overdrive.layers import Conv2d
from overdrive.layers import ShapeSpec
from overdrive.layers import weight_init
from .base import Backbone
from .base import validate_factory_kwargs

__all__ = ["YOLO12CSPDarkNet"]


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
        use_nested_blocks: bool = False,
        expand_ratio: float = 0.5,
        norm: str | dict | nn.Module | None = {"name": "BN", "eps": 0.001, "momentum": 0.03},
        activation: str | dict | nn.Module | None = "SiLU",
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


class AreaAttention(nn.Module):
    """
    Apply self-attention independently within contiguous groups of spatial tokens.
    """

    def __init__(self, channels: int, num_areas: int, norm: str | dict | nn.Module | None):
        super().__init__()

        if channels <= 0 or channels % 32:
            raise ValueError(f"AreaAttention requires channels to be a positive multiple of 32, got {channels}.")
        if num_areas < 1:
            raise ValueError(f"AreaAttention requires at least one area, got {num_areas}.")

        self.num_areas = num_areas
        self.head_dim = 32
        self.num_heads = channels // self.head_dim
        self.scale = self.head_dim**-0.5
        self.query_key_value = Conv2d(channels, 3 * channels, kernel_size=1, norm=norm, activation=None)
        self.projection = Conv2d(channels, channels, kernel_size=1, norm=norm, activation=None)
        self.position_embedding = Conv2d(channels, channels, kernel_size=7, groups=channels, norm=norm, activation=None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        num_tokens = height * width
        if num_tokens % self.num_areas:
            raise ValueError(f"Cannot split a {height} by {width} feature map into {self.num_areas} equal attention areas.")

        projected = self.query_key_value(x).flatten(2).transpose(1, 2)
        projected = projected.reshape(batch * self.num_areas, num_tokens // self.num_areas, self.num_heads, 3 * self.head_dim)
        query, key, value = projected.permute(0, 2, 3, 1).chunk(3, dim=2)
        attention = ((query * self.scale).transpose(-2, -1) @ key).softmax(dim=-1)
        attended = value @ attention.transpose(-2, -1)

        attended = attended.permute(0, 3, 1, 2).reshape(batch, height, width, channels).permute(0, 3, 1, 2).contiguous()
        value = value.permute(0, 3, 1, 2).reshape(batch, height, width, channels).permute(0, 3, 1, 2).contiguous()
        return self.projection(attended + self.position_embedding(value))


class AreaAttentionBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        num_areas: int,
        mlp_ratio: float,
        norm: str | dict | nn.Module | None,
        activation: str | dict | nn.Module | None,
    ):
        super().__init__()

        self.attention = AreaAttention(channels, num_areas, norm=norm)
        hidden_dim = int(channels * mlp_ratio)
        self.mlp = nn.Sequential(
            Conv2d(channels, hidden_dim, kernel_size=1, norm=norm, activation=activation),
            Conv2d(hidden_dim, channels, kernel_size=1, norm=norm, activation=None),
        )
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                weight_init.trunc_normal_fill(layer, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(x)
        return x + self.mlp(x)


class FeatureAggregation(CNNBlock):
    """
    Fuse a projected feature and the outputs of successive attention or CSP blocks.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        num_areas: int | None = None,
        use_attention_residual: bool = False,
        mlp_ratio: float = 2.0,
        norm: str | dict | nn.Module | None = {"name": "BN", "eps": 0.001, "momentum": 0.03},
        activation: str | dict | nn.Module | None = "SiLU",
    ):
        super().__init__(in_channels, out_channels, 1)

        mid_channels = out_channels // 2
        self.input_conv = Conv2d(in_channels, mid_channels, kernel_size=1, norm=norm, activation=activation)
        self.fuse_conv = Conv2d((1 + num_blocks) * mid_channels, out_channels, kernel_size=1, norm=norm, activation=activation)
        self.gamma = None
        if num_areas is not None and use_attention_residual:
            if in_channels != out_channels:
                raise ValueError("The scaled attention residual requires equal input and output channels.")
            self.gamma = nn.Parameter(torch.full((out_channels,), 0.01))

        if num_areas is None:
            self.blocks = nn.ModuleList(CSPBottleneck(mid_channels, norm=norm, activation=activation) for _ in range(num_blocks))
        else:
            self.blocks = nn.ModuleList(
                nn.Sequential(
                    AreaAttentionBlock(mid_channels, num_areas, mlp_ratio, norm=norm, activation=activation),
                    AreaAttentionBlock(mid_channels, num_areas, mlp_ratio, norm=norm, activation=activation),
                )
                for _ in range(num_blocks)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        current = self.input_conv(x)
        features = [current]
        for block in self.blocks:
            current = block(current)
            features.append(current)
        out = self.fuse_conv(torch.cat(features, dim=1))
        if self.gamma is not None:
            out = x + self.gamma.view(1, -1, 1, 1) * out
        return out


class CSPDarkNetStage(CNNBlock):
    def __init__(
        self,
        in_channels: int,
        downsample_channels: int,
        out_channels: int,
        num_blocks: int,
        use_nested_blocks: bool,
        num_areas: int | None,
        use_attention_residual: bool,
        mlp_ratio: float,
        norm: str | dict | nn.Module | None,
        activation: str | dict | nn.Module | None,
    ):
        super().__init__(in_channels, out_channels, 2)

        self.downsample = Conv2d(in_channels, downsample_channels, kernel_size=3, stride=2, norm=norm, activation=activation)
        if num_areas is None:
            self.fusion = CSPLayer(
                downsample_channels,
                out_channels,
                num_blocks,
                use_nested_blocks=use_nested_blocks,
                expand_ratio=0.25,
                norm=norm,
                activation=activation,
            )
        else:
            self.fusion = FeatureAggregation(
                downsample_channels,
                out_channels,
                num_blocks,
                num_areas=num_areas,
                use_attention_residual=use_attention_residual,
                mlp_ratio=mlp_ratio,
                norm=norm,
                activation=activation,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fusion(self.downsample(x))


class YOLO12CSPDarkNet(Backbone):
    """
    CSPDarkNet backbone used by the Ultralytics YOLO12 detection models.

    Args:
        stem_channels: Number of output channels in the stem.
        stage_configs: Tuples of (downsample_channels, out_channels, num_blocks)
            for stages 2 through 5.
        use_nested_blocks: Use nested CSP bottlenecks in stages 2 and 3.
        use_attention_residual: Use a learnable residual scale in stages 4 and 5.
        mlp_ratio: Hidden width multiplier for the feed-forward layers.
        out_features: Names of the stem or stage features to return.
        freeze_at: Freeze the stem at 1, stage2 at 2, and so on.
    """

    def __init__(
        self,
        stem_channels: int,
        stage_configs: tuple[tuple[int, int, int], ...],
        input_shape: ShapeSpec | None = None,
        use_nested_blocks: bool = False,
        use_attention_residual: bool = False,
        mlp_ratio: float = 2.0,
        *,
        out_features: list[str],
        freeze_at: int = 0,
        norm: str | dict | nn.Module | None = {"name": "BN", "eps": 0.001, "momentum": 0.03},
        activation: str | dict | nn.Module | None = "SiLU",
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
            downsample_channels, out_channels, num_blocks = stage_config
            stage_name = f"stage{index}"
            stage = CSPDarkNetStage(
                in_channels=in_channels,
                downsample_channels=downsample_channels,
                out_channels=out_channels,
                num_blocks=num_blocks,
                use_nested_blocks=use_nested_blocks,
                num_areas={4: 4, 5: 1}.get(index),
                use_attention_residual=use_attention_residual,
                mlp_ratio=mlp_ratio,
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
            "YOLO12CSPDarkNet-Nano": yolo12_cspdarknet_nano,
            "YOLO12CSPDarkNet-Small": yolo12_cspdarknet_small,
            "YOLO12CSPDarkNet-Medium": yolo12_cspdarknet_medium,
            "YOLO12CSPDarkNet-Large": yolo12_cspdarknet_large,
            "YOLO12CSPDarkNet-XLarge": yolo12_cspdarknet_xlarge,
        }

        if name not in predefined:
            raise ValueError(f"`{name}` is not predefined for YOLO12CSPDarkNet. Available names: {', '.join(predefined)}.")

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

    @property
    def padding_constraints(self) -> dict[str, int]:
        return {"size_divisibility": 32 if "stage4" in self.stages else 0, "pad_size": 0}

    def freeze(self, freeze_at: int = 0):
        if freeze_at >= 1:
            self.stem.freeze()

        for index, stage_name in enumerate(self.stages, start=2):
            if freeze_at >= index:
                getattr(self, stage_name).freeze()


@validate_factory_kwargs("stem_channels", "stage_configs", "use_nested_blocks", "use_attention_residual", "mlp_ratio")
def yolo12_cspdarknet_nano(**kwargs):
    return YOLO12CSPDarkNet(
        stem_channels=16,
        stage_configs=((32, 64, 1), (64, 128, 1), (128, 128, 2), (256, 256, 2)),
        use_nested_blocks=False,
        use_attention_residual=False,
        mlp_ratio=2.0,
        **kwargs,
    )


@validate_factory_kwargs("stem_channels", "stage_configs", "use_nested_blocks", "use_attention_residual", "mlp_ratio")
def yolo12_cspdarknet_small(**kwargs):
    return YOLO12CSPDarkNet(
        stem_channels=32,
        stage_configs=((64, 128, 1), (128, 256, 1), (256, 256, 2), (512, 512, 2)),
        use_nested_blocks=False,
        use_attention_residual=False,
        mlp_ratio=2.0,
        **kwargs,
    )


@validate_factory_kwargs("stem_channels", "stage_configs", "use_nested_blocks", "use_attention_residual", "mlp_ratio")
def yolo12_cspdarknet_medium(**kwargs):
    return YOLO12CSPDarkNet(
        stem_channels=64,
        stage_configs=((128, 256, 1), (256, 512, 1), (512, 512, 2), (512, 512, 2)),
        use_nested_blocks=True,
        use_attention_residual=False,
        mlp_ratio=2.0,
        **kwargs,
    )


@validate_factory_kwargs("stem_channels", "stage_configs", "use_nested_blocks", "use_attention_residual", "mlp_ratio")
def yolo12_cspdarknet_large(**kwargs):
    return YOLO12CSPDarkNet(
        stem_channels=64,
        stage_configs=((128, 256, 2), (256, 512, 2), (512, 512, 4), (512, 512, 4)),
        use_nested_blocks=True,
        use_attention_residual=True,
        mlp_ratio=1.2,
        **kwargs,
    )


@validate_factory_kwargs("stem_channels", "stage_configs", "use_nested_blocks", "use_attention_residual", "mlp_ratio")
def yolo12_cspdarknet_xlarge(**kwargs):
    return YOLO12CSPDarkNet(
        stem_channels=96,
        stage_configs=((192, 384, 2), (384, 768, 2), (768, 768, 4), (768, 768, 4)),
        use_nested_blocks=True,
        use_attention_residual=True,
        mlp_ratio=1.2,
        **kwargs,
    )
