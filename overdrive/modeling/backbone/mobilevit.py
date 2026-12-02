import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from overdrive.layers import CNNBlock
from overdrive.layers import Conv2d
from overdrive.layers import MLP
from overdrive.layers import ShapeSpec
from overdrive.layers import get_norm
from .base import Backbone
from .base import validate_factory_kwargs
from .mobilenet_v2 import InvertedResidual

__all__ = ["MobileViT"]


class Attention(nn.Module):
    """
    Apply multi-head self-attention across patch tokens.
    """

    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()

        if dim % num_heads:
            raise ValueError("Attention width must be divisible by the number of heads.")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(batch, tokens, dim))


class TransformerBlock(nn.Module):
    """
    Apply pre-normalized attention and an MLP with residual connections.
    """

    def __init__(self, dim: int, norm: str | dict | None = "LN", activation: str | dict | nn.Module | None = "SiLU"):
        super().__init__()

        self.norm1 = get_norm(norm, dim)
        self.attn = Attention(dim)
        self.norm2 = get_norm(norm, dim)
        self.mlp = MLP(dim, hidden_features=2 * dim, activation=activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x) if self.norm1 is not None else x)
        return x + self.mlp(self.norm2(x) if self.norm2 is not None else x)


class MobileViTBlock(CNNBlock):
    """
    Fuse local convolutional features with attention across corresponding positions in 2×2 patches.
    """

    def __init__(
        self,
        channels: int,
        transformer_dim: int,
        transformer_depth: int,
        transformer_norm: str | dict | None = "LN",
        norm: str | dict | None = "BN",
        activation: str | dict | nn.Module | None = "SiLU",
    ):
        super().__init__(channels, channels, 1)

        self.conv_kxk = Conv2d(channels, channels, kernel_size=3, norm=norm, activation=activation)
        self.conv_1x1 = nn.Conv2d(channels, transformer_dim, kernel_size=1, bias=False)
        self.transformer = nn.Sequential(*(TransformerBlock(transformer_dim, transformer_norm, activation) for _ in range(transformer_depth)))
        self.norm = get_norm(transformer_norm, transformer_dim)
        self.conv_proj = Conv2d(transformer_dim, channels, kernel_size=1, norm=norm, activation=activation)
        self.conv_fusion = Conv2d(2 * channels, channels, kernel_size=3, norm=norm, activation=activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.conv_1x1(self.conv_kxk(x))

        batch, channels, height, width = x.shape
        patch_size = 2
        patch_rows = (height + patch_size - 1) // patch_size
        patch_cols = (width + patch_size - 1) // patch_size
        grid_size = (patch_rows * patch_size, patch_cols * patch_size)
        resize = grid_size != (height, width)
        if resize:
            x = F.interpolate(x, size=grid_size, mode="bilinear", align_corners=False)

        # Each position within a patch forms one sequence across the patch grid.
        x = x.reshape(batch, channels, patch_rows, patch_size, patch_cols, patch_size)
        x = x.permute(0, 3, 5, 2, 4, 1).reshape(batch * patch_size**2, patch_rows * patch_cols, channels)
        x = self.transformer(x)
        if self.norm is not None:
            x = self.norm(x)

        x = x.reshape(batch, patch_size, patch_size, patch_rows, patch_cols, channels)
        x = x.permute(0, 5, 3, 1, 4, 2).reshape(batch, channels, *grid_size)
        if resize:
            x = F.interpolate(x, size=(height, width), mode="bilinear", align_corners=False)

        x = self.conv_proj(x)
        return self.conv_fusion(torch.cat((shortcut, x), dim=1))


class MobileViT(Backbone):
    """
    support MobileViT (https://arxiv.org/abs/2110.02178).
    """

    def __init__(
        self,
        stage_channels: tuple[int, int, int, int, int],
        transformer_dims: tuple[int, int, int],
        conv5_channels: int,
        expand_ratio: int,
        out_features: list[str],
        stem_channels: int = 16,
        input_shape: ShapeSpec | None = None,
        freeze_at: int = 0,
        transformer_norm: str | dict | None = "LN",
        norm: str | dict | None = "BN",
        activation: str | dict | nn.Module | None = "SiLU",
    ):
        super().__init__()

        if not out_features:
            raise ValueError("`out_features` must contain at least one feature.")

        num_stages = max([{"stem": 0, "stage1": 1, "stage2": 2, "stage3": 3, "stage4": 4, "stage5": 5, "conv5": 5}.get(name, 0) for name in out_features])

        self._out_features = list(out_features)

        if input_shape is None:
            input_shape = ShapeSpec(channels=3)

        self.freeze_at = freeze_at

        current_stride = 2
        self.stem = Conv2d(input_shape.channels, stem_channels, kernel_size=3, stride=current_stride, norm=norm, activation=activation)
        self._out_feature_channels["stem"] = stem_channels
        self._out_feature_strides["stem"] = current_stride

        self.stages = []
        in_channels = stem_channels
        for index, out_channels in enumerate(stage_channels[:num_stages], start=1):
            stride = 1 if index == 1 else 2
            num_blocks = 3 if index == 2 else 1
            blocks = []
            for block_index in range(num_blocks):
                blocks.append(InvertedResidual(in_channels, out_channels, stride if block_index == 0 else 1, expand_ratio, norm, activation))
                in_channels = out_channels
            if index >= 3:
                blocks.append(MobileViTBlock(out_channels, transformer_dims[index - 3], (2, 4, 3)[index - 3], transformer_norm, norm, activation))

            name = f"stage{index}"
            self.add_module(name, nn.Sequential(*blocks))
            self.stages.append(name)
            current_stride *= stride
            self._out_feature_channels[name] = out_channels
            self._out_feature_strides[name] = current_stride

        if "conv5" in self._out_features:
            self.conv5 = Conv2d(in_channels, conv5_channels, kernel_size=1, norm=norm, activation=activation)
            self.stages.append("conv5")
            self._out_feature_channels["conv5"] = conv5_channels
            self._out_feature_strides["conv5"] = self._out_feature_strides["stage5"]

        children = [x[0] for x in self.named_children()]
        for out_feature in self._out_features:
            if out_feature not in children:
                raise ValueError(f"Unknown output feature {out_feature!r}. Available children: {', '.join(children)}")

        self.apply(self._init_weights)
        self.freeze(freeze_at)

    @staticmethod
    def build(name: str, **kwargs: Any) -> "MobileViT":
        predefined = {
            "MobileViT-XXSmall": mobilevit_xxsmall,
            "MobileViT-XSmall": mobilevit_xsmall,
            "MobileViT-Small": mobilevit_small,
        }
        if name not in predefined:
            raise ValueError(f"`{name}` is not predefined for MobileViT. Available names: {', '.join(predefined)}.")
        return predefined[name](**kwargs)

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, nn.Conv2d):
            fan_out = math.prod(module.kernel_size) * module.out_channels // module.groups
            nn.init.normal_(module.weight, std=math.sqrt(2.0 / fan_out))
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.01)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.BatchNorm2d, nn.SyncBatchNorm)) and module.affine:
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, InvertedResidual) and module.use_residual:
            projection_norm = module.conv[-1].norm
            if isinstance(projection_norm, (nn.BatchNorm2d, nn.SyncBatchNorm)) and projection_norm.affine:
                nn.init.zeros_(projection_norm.weight)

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


@validate_factory_kwargs("stage_channels", "transformer_dims", "conv5_channels", "expand_ratio")
def mobilevit_xxsmall(**kwargs: Any) -> MobileViT:
    return MobileViT(stage_channels=(16, 24, 48, 64, 80), transformer_dims=(64, 80, 96), conv5_channels=320, expand_ratio=2, **kwargs)


@validate_factory_kwargs("stage_channels", "transformer_dims", "conv5_channels", "expand_ratio")
def mobilevit_xsmall(**kwargs: Any) -> MobileViT:
    return MobileViT(stage_channels=(32, 48, 64, 80, 96), transformer_dims=(96, 120, 144), conv5_channels=384, expand_ratio=4, **kwargs)


@validate_factory_kwargs("stage_channels", "transformer_dims", "conv5_channels", "expand_ratio")
def mobilevit_small(**kwargs: Any) -> MobileViT:
    return MobileViT(stage_channels=(32, 64, 96, 128, 160), transformer_dims=(144, 192, 240), conv5_channels=640, expand_ratio=4, **kwargs)
