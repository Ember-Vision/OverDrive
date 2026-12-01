import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from overdrive.layers import DropPath
from overdrive.layers import ShapeSpec
from overdrive.layers import get_activation
from overdrive.layers import get_norm
from .base import Backbone
from .base import validate_factory_kwargs

__all__ = ["PVTv2"]


class OverlapPatchEmbed(nn.Module):
    """
    Project overlapping image patches into a channel-last feature map.
    """

    def __init__(self, in_channels: int, dim: int, kernel_size: int, stride: int, norm: str | dict | nn.Module | None = "LN"):
        super().__init__()

        self.proj = nn.Conv2d(in_channels, dim, kernel_size, stride=stride, padding=kernel_size // 2)
        self.norm = get_norm(norm, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x).permute(0, 2, 3, 1)
        return self.norm(x) if self.norm is not None else x


class SpatialReductionAttention(nn.Module):
    """
    Compute multi-head attention with optional spatial reduction of keys and values.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        sr_ratio: int,
        linear: bool,
        qkv_bias: bool,
        attn_drop: float,
        proj_drop: float,
        norm: str | dict | nn.Module | None = "LN",
        activation: str | dict | nn.Module | None = "GELU",
    ):
        super().__init__()

        if dim % num_heads:
            raise ValueError("Attention width must be divisible by the number of heads.")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, 2 * dim, bias=qkv_bias)
        self.pool = nn.AdaptiveAvgPool2d(7) if linear else None
        self.act = get_activation(activation) if linear else None
        self.sr = None
        if linear or sr_ratio > 1:
            stride = 1 if linear else sr_ratio
            self.sr = nn.Conv2d(dim, dim, stride, stride=stride)
            self.norm = get_norm(norm, dim)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        batch, tokens, channels = x.shape
        q = self.q(x).reshape(batch, tokens, self.num_heads, self.head_dim).transpose(1, 2)
        if self.sr is not None:
            x = x.transpose(1, 2).reshape(batch, channels, height, width)
            if self.pool is not None:
                x = self.pool(x)
            x = self.sr(x).flatten(2).transpose(1, 2)
            if self.norm is not None:
                x = self.norm(x)
            if self.act is not None:
                x = self.act(x)

        kv = self.kv(x).reshape(batch, -1, 2, self.num_heads, self.head_dim)
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
        x = x.transpose(1, 2).reshape(batch, tokens, channels)
        return self.proj_drop(self.proj(x))


class DepthwiseMLP(nn.Module):
    """
    Mix neighboring tokens with a depthwise convolution between two linear projections.
    """

    def __init__(self, dim: int, hidden_dim: int, linear: bool, drop: float, activation: str | dict | nn.Module | None = "GELU"):
        super().__init__()

        self.fc1 = nn.Linear(dim, hidden_dim)
        self.linear = linear
        self.act = get_activation(activation)
        self.dwconv = nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, groups=hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        x = self.fc1(x).transpose(1, 2).reshape(x.shape[0], -1, height, width)
        if self.linear:
            x = F.relu(x)
        x = self.dwconv(x).flatten(2).transpose(1, 2)
        if self.act is not None:
            x = self.act(x)
        return self.drop(self.fc2(self.drop(x)))


class PVTv2Block(nn.Module):
    """
    Apply pre-normalized attention and a depthwise MLP with residual connections.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        sr_ratio: int,
        mlp_ratio: float,
        linear: bool,
        qkv_bias: bool,
        attn_drop: float,
        proj_drop: float,
        drop_path: float,
        norm: str | dict | nn.Module | None = "LN",
        activation: str | dict | nn.Module | None = "GELU",
    ):
        super().__init__()

        self.norm1 = get_norm({"name": "LN", "eps": 1e-6}, dim)
        self.attn = SpatialReductionAttention(dim, num_heads, sr_ratio, linear, qkv_bias, attn_drop, proj_drop, norm, activation)
        self.norm2 = get_norm({"name": "LN", "eps": 1e-6}, dim)
        self.mlp = DepthwiseMLP(dim, int(dim * mlp_ratio), linear, proj_drop, activation)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), height, width))
        return x + self.drop_path(self.mlp(self.norm2(x), height, width))


class PVTv2Stage(nn.Module):
    """
    Apply optional patch embedding and transformer blocks, then return an NCHW feature map.
    """

    def __init__(
        self,
        downsample: OverlapPatchEmbed | None,
        dim: int,
        num_heads: int,
        sr_ratio: int,
        mlp_ratio: float,
        linear: bool,
        qkv_bias: bool,
        attn_drop: float,
        proj_drop: float,
        drop_paths: Sequence[float],
        norm: str | dict | nn.Module | None = "LN",
        activation: str | dict | nn.Module | None = "GELU",
    ):
        super().__init__()

        self.downsample = downsample
        self.blocks = nn.ModuleList(PVTv2Block(dim, num_heads, sr_ratio, mlp_ratio, linear, qkv_bias, attn_drop, proj_drop, rate, norm, activation) for rate in drop_paths)
        self.norm = get_norm({"name": "LN", "eps": 1e-6}, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.downsample is not None:
            x = self.downsample(x)
        batch, height, width, channels = x.shape
        x = x.reshape(batch, -1, channels)
        for block in self.blocks:
            x = block(x, height, width)
        return self.norm(x).reshape(batch, height, width, channels).permute(0, 3, 1, 2).contiguous()


class PVTv2(Backbone):
    """
    Pyramid Vision Transformer v2 with overlapping patch embeddings and four feature scales.

    The stem outputs the stride-4 patch embedding before stage2.
    norm configures channel-last normalization in patch embeddings and spatial reduction.
    Blocks and stage outputs use LayerNorm with eps=1e-6. activation controls the MLP activation and
    the activation after pooled spatial reduction in the linear variant.
    """

    def __init__(
        self,
        *,
        depths: Sequence[int],
        embed_dims: Sequence[int],
        num_heads: Sequence[int],
        out_features: list[str],
        input_shape: ShapeSpec | None = None,
        sr_ratios: Sequence[int] = (8, 4, 2, 1),
        mlp_ratios: Sequence[float] = (8, 8, 4, 4),
        linear: bool = False,
        qkv_bias: bool = True,
        proj_drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        freeze_at: int = 0,
        norm: str | dict | nn.Module | None = "LN",
        activation: str | dict | nn.Module | None = "GELU",
    ):
        super().__init__()

        if not out_features:
            raise ValueError("`out_features` must contain at least one feature.")

        num_stages = max({"stem": 0, "stage2": 1, "stage3": 2, "stage4": 3, "stage5": 4}.get(f, 0) for f in out_features)

        self._out_features = list(out_features)

        if input_shape is None:
            input_shape = ShapeSpec(channels=3)

        self.freeze_at = freeze_at

        stem_stride = 4
        self.stem = OverlapPatchEmbed(input_shape.channels, embed_dims[0], 7, stem_stride, norm)
        self._out_feature_channels["stem"] = embed_dims[0]
        self._out_feature_strides["stem"] = stem_stride

        drop_paths = torch.linspace(0, drop_path_rate, sum(depths)).split(depths)
        self.stages = []
        for i in range(num_stages):
            name = f"stage{i + 2}"
            downsample = OverlapPatchEmbed(embed_dims[i - 1], embed_dims[i], 3, 2, norm) if i else None
            stage = PVTv2Stage(
                downsample,
                embed_dims[i],
                num_heads[i],
                sr_ratios[i],
                mlp_ratios[i],
                linear,
                qkv_bias,
                attn_drop_rate,
                proj_drop_rate,
                drop_paths[i].tolist(),
                norm,
                activation,
            )
            self.add_module(name, stage)
            self.stages.append(name)
            self._out_feature_channels[name] = embed_dims[i]
            self._out_feature_strides[name] = stem_stride << i

        children = [x[0] for x in self.named_children()]
        for out_feature in self._out_features:
            if out_feature not in children:
                raise ValueError(f"Unknown output feature {out_feature!r}. Available children: {', '.join(children)}")

        self.freeze(freeze_at)
        self.apply(self._init_weights)

    @staticmethod
    def build(name: str, **kwargs: Any) -> "PVTv2":
        predefined = {
            "PVTv2-B0": pvt_v2_b0,
            "PVTv2-B1": pvt_v2_b1,
            "PVTv2-B2": pvt_v2_b2,
            "PVTv2-B3": pvt_v2_b3,
            "PVTv2-B4": pvt_v2_b4,
            "PVTv2-B5": pvt_v2_b5,
            "PVTv2-B2-Linear": pvt_v2_b2_linear,
        }
        if name not in predefined:
            raise ValueError(f"`{name}` is not predefined for PVTv2. Available names: {', '.join(predefined)}.")
        return predefined[name](**kwargs)

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
        elif isinstance(module, nn.Conv2d):
            fan_out = math.prod(module.kernel_size) * module.out_channels // module.groups
            nn.init.normal_(module.weight, std=math.sqrt(2.0 / fan_out))
        else:
            return
        if module.bias is not None:
            nn.init.zeros_(module.bias)

    def freeze(self, freeze_at: int = 0):
        if freeze_at >= 1:
            self.stem.eval().requires_grad_(False)
        for index, name in enumerate(self.stages, start=2):
            if freeze_at >= index:
                getattr(self, name).eval().requires_grad_(False)

    @property
    def padding_constraints(self) -> dict[str, int]:
        return {"size_divisibility": max(self._out_feature_strides.values()), "pad_size": 0}

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        outputs = {}

        x = self.stem(x)
        if "stem" in self._out_features:
            outputs["stem"] = x.permute(0, 3, 1, 2).contiguous()

        for name in self.stages:
            x = getattr(self, name)(x)
            if name in self._out_features:
                outputs[name] = x
        return outputs


@validate_factory_kwargs("depths", "embed_dims", "num_heads")
def pvt_v2_b0(**kwargs: Any) -> PVTv2:
    return PVTv2(depths=(2, 2, 2, 2), embed_dims=(32, 64, 160, 256), num_heads=(1, 2, 5, 8), **kwargs)


@validate_factory_kwargs("depths", "embed_dims", "num_heads")
def pvt_v2_b1(**kwargs: Any) -> PVTv2:
    return PVTv2(depths=(2, 2, 2, 2), embed_dims=(64, 128, 320, 512), num_heads=(1, 2, 5, 8), **kwargs)


@validate_factory_kwargs("depths", "embed_dims", "num_heads")
def pvt_v2_b2(**kwargs: Any) -> PVTv2:
    return PVTv2(depths=(3, 4, 6, 3), embed_dims=(64, 128, 320, 512), num_heads=(1, 2, 5, 8), **kwargs)


@validate_factory_kwargs("depths", "embed_dims", "num_heads")
def pvt_v2_b3(**kwargs: Any) -> PVTv2:
    return PVTv2(depths=(3, 4, 18, 3), embed_dims=(64, 128, 320, 512), num_heads=(1, 2, 5, 8), **kwargs)


@validate_factory_kwargs("depths", "embed_dims", "num_heads")
def pvt_v2_b4(**kwargs: Any) -> PVTv2:
    return PVTv2(depths=(3, 8, 27, 3), embed_dims=(64, 128, 320, 512), num_heads=(1, 2, 5, 8), **kwargs)


@validate_factory_kwargs("depths", "embed_dims", "num_heads", "mlp_ratios")
def pvt_v2_b5(**kwargs: Any) -> PVTv2:
    return PVTv2(depths=(3, 6, 40, 3), embed_dims=(64, 128, 320, 512), num_heads=(1, 2, 5, 8), mlp_ratios=(4, 4, 4, 4), **kwargs)


@validate_factory_kwargs("depths", "embed_dims", "num_heads", "linear")
def pvt_v2_b2_linear(**kwargs: Any) -> PVTv2:
    return PVTv2(depths=(3, 4, 6, 3), embed_dims=(64, 128, 320, 512), num_heads=(1, 2, 5, 8), linear=True, **kwargs)
