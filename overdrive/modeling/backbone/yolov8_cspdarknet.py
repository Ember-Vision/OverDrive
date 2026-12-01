import torch
import torch.nn as nn

from overdrive.layers import CNNBlock
from overdrive.layers import Conv2d
from overdrive.layers import ShapeSpec
from .base import Backbone
from .base import validate_factory_kwargs
from .cspnext import SPPFBottleneck

__all__ = ["YOLOv8CSPDarkNet"]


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
        add_identity: bool,
        norm: str | dict | nn.Module | None,
        activation: str | dict | nn.Module | None,
    ):
        super().__init__(channels, channels, 1)

        self.conv1 = Conv2d(channels, channels, kernel_size=3, norm=norm, activation=activation)
        self.conv2 = Conv2d(channels, channels, kernel_size=3, norm=norm, activation=activation)
        self.add_identity = add_identity

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(self.conv1(x))
        if self.add_identity:
            out = out + x
        return out


class CSPLayer(CNNBlock):
    """
    Fuse the two projected branches and the intermediate bottleneck outputs.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        add_identity: bool,
        norm: str | dict | nn.Module | None,
        activation: str | dict | nn.Module | None,
    ):
        super().__init__(in_channels, out_channels, 1)

        mid_channels = out_channels // 2
        self.split_conv = Conv2d(in_channels, 2 * mid_channels, kernel_size=1, norm=norm, activation=activation)
        self.fuse_conv = Conv2d((2 + num_blocks) * mid_channels, out_channels, kernel_size=1, norm=norm, activation=activation)
        self.blocks = nn.ModuleList(Bottleneck(mid_channels, add_identity=add_identity, norm=norm, activation=activation) for _ in range(num_blocks))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut, main = self.split_conv(x).chunk(2, dim=1)
        features = [shortcut, main]
        for block in self.blocks:
            main = block(main)
            features.append(main)
        return self.fuse_conv(torch.cat(features, dim=1))


class CSPDarkNetStage(CNNBlock):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        use_spp: bool,
        norm: str | dict | nn.Module | None,
        activation: str | dict | nn.Module | None,
    ):
        super().__init__(in_channels, out_channels, 2)

        self.downsample = Conv2d(in_channels, out_channels, kernel_size=3, stride=2, norm=norm, activation=activation)
        self.csp = CSPLayer(out_channels, out_channels, num_blocks, add_identity=True, norm=norm, activation=activation)
        self.spp = SPPFBottleneck(out_channels, out_channels, norm=norm, activation=activation) if use_spp else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.csp(self.downsample(x))
        if self.spp is not None:
            x = self.spp(x)
        return x


class YOLOv8CSPDarkNet(Backbone):
    """
    CSPDarkNet backbone used by the Ultralytics YOLOv8 detection models.

    Args:
        stem_channels: Number of output channels in the stem.
        stage_configs: Pairs of (out_channels, num_blocks) for stages 2 through 5.
        out_features: Names of the stem or stage features to return.
        freeze_at: Freeze the stem at 1, stage2 at 2, and so on.
    """

    def __init__(
        self,
        stem_channels: int,
        stage_configs: tuple[tuple[int, int], ...],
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
            out_channels, num_blocks = stage_config
            stage_name = f"stage{index}"
            stage = CSPDarkNetStage(
                in_channels=in_channels,
                out_channels=out_channels,
                num_blocks=num_blocks,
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
            "YOLOv8CSPDarkNet-Nano": yolov8_cspdarknet_nano,
            "YOLOv8CSPDarkNet-Small": yolov8_cspdarknet_small,
            "YOLOv8CSPDarkNet-Medium": yolov8_cspdarknet_medium,
            "YOLOv8CSPDarkNet-Large": yolov8_cspdarknet_large,
            "YOLOv8CSPDarkNet-XLarge": yolov8_cspdarknet_xlarge,
        }

        if name not in predefined:
            raise ValueError(f"`{name}` is not predefined for YOLOv8CSPDarkNet. Available names: {', '.join(predefined)}.")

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
def yolov8_cspdarknet_nano(**kwargs):
    return YOLOv8CSPDarkNet(stem_channels=16, stage_configs=((32, 1), (64, 2), (128, 2), (256, 1)), **kwargs)


@validate_factory_kwargs("stem_channels", "stage_configs")
def yolov8_cspdarknet_small(**kwargs):
    return YOLOv8CSPDarkNet(stem_channels=32, stage_configs=((64, 1), (128, 2), (256, 2), (512, 1)), **kwargs)


@validate_factory_kwargs("stem_channels", "stage_configs")
def yolov8_cspdarknet_medium(**kwargs):
    return YOLOv8CSPDarkNet(stem_channels=48, stage_configs=((96, 2), (192, 4), (384, 4), (576, 2)), **kwargs)


@validate_factory_kwargs("stem_channels", "stage_configs")
def yolov8_cspdarknet_large(**kwargs):
    return YOLOv8CSPDarkNet(stem_channels=64, stage_configs=((128, 3), (256, 6), (512, 6), (512, 3)), **kwargs)


@validate_factory_kwargs("stem_channels", "stage_configs")
def yolov8_cspdarknet_xlarge(**kwargs):
    return YOLOv8CSPDarkNet(stem_channels=80, stage_configs=((160, 3), (320, 6), (640, 6), (640, 3)), **kwargs)
