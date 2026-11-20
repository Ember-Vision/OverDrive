import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torch import nn

from overdrive.layers import MLP
from overdrive.layers import ShapeSpec
from overdrive.layers import SwiGLUFFN
from overdrive.layers import get_norm
from .base import Backbone
from .base import validate_factory_kwargs

__all__ = ["DINOv3"]


class AxialRoPE(nn.Module):
    """
    DINOv3 eval coordinates, normalized independently along each patch axis.
    """

    def __init__(self, head_dim: int):
        super().__init__()

        exponent = torch.arange(head_dim // 4, dtype=torch.float32) * 4 / head_dim
        self.register_buffer("periods", 100.0**exponent)

    def forward(self, height: int, width: int) -> tuple[Tensor, Tensor]:
        h = torch.arange(0.5, height, device=self.periods.device, dtype=torch.float32) / height
        w = torch.arange(0.5, width, device=self.periods.device, dtype=torch.float32) / width
        coords = 2 * torch.stack(torch.meshgrid(h, w, indexing="ij"), dim=-1).flatten(0, 1) - 1
        angles = (2 * math.pi * coords.unsqueeze(-1) / self.periods).flatten(1).repeat(1, 2)
        return angles.sin(), angles.cos()


def apply_rope(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    prefix, patch = x.split([x.shape[-2] - sin.shape[0], sin.shape[0]], dim=-2)
    patch = patch.to(sin.dtype)
    left, right = patch.chunk(2, dim=-1)
    rotated = patch * cos + torch.cat((-right, left), dim=-1) * sin
    return torch.cat((prefix, rotated.to(x.dtype)), dim=-2)


class MaskedQKV(nn.Linear):
    def __init__(self, dim: int):
        super().__init__(dim, 3 * dim)

        mask = torch.ones_like(self.bias)
        mask[dim : 2 * dim] = 0
        self.register_buffer("bias_mask", mask)

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight, self.bias * self.bias_mask)


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()

        self.num_heads = num_heads
        self.qkv = MaskedQKV(dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor, rope: tuple[Tensor, Tensor]) -> Tensor:
        batch, tokens, dim = x.shape
        q, k, v = self.qkv(x).reshape(batch, tokens, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4).unbind()
        out = F.scaled_dot_product_attention(apply_rope(q, *rope), apply_rope(k, *rope), v)
        return self.proj(out.transpose(1, 2).reshape(batch, tokens, dim))


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        ffn_layer: str,
        ffn_ratio: float,
        norm: str | dict = "LN",
        activation: str | dict | nn.Module | None = None,
    ):
        super().__init__()

        self.norm1 = get_norm(norm, dim)
        self.attn = Attention(dim, num_heads)
        self.gamma1 = nn.Parameter(torch.full((dim,), 1e-5))
        self.norm2 = get_norm(norm, dim)
        hidden_dim = int(dim * ffn_ratio)
        if ffn_layer == "mlp":
            self.mlp = MLP(dim, hidden_dim, activation="GELU" if activation is None else activation)
        elif ffn_layer == "swiglu":
            hidden_dim = int(hidden_dim * 2 / 3)
            self.mlp = SwiGLUFFN(dim, hidden_dim + (-hidden_dim % 8), activation="SiLU" if activation is None else activation)
        else:
            raise ValueError(f"Unknown ffn_layer {ffn_layer!r}. Expected 'mlp' or 'swiglu'.")
        self.gamma2 = nn.Parameter(torch.full((dim,), 1e-5))

    def forward(self, x: Tensor, rope: tuple[Tensor, Tensor]) -> Tensor:
        x = x + self.gamma1 * self.attn(self.norm1(x), rope)
        return x + self.gamma2 * self.mlp(self.norm2(x))


class DINOv3(Backbone):
    """
    support DINOv3 (https://arxiv.org/abs/2508.10104).

    All parameters are frozen. Calling train() on this backbone or its parent keeps
    every block in evaluation mode. Forward runs under torch.no_grad(), and the
    resulting patch features can be used to train a downstream task head.
    """

    def __init__(
        self,
        input_shape: ShapeSpec | None = None,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        *,
        ffn_layer: str = "mlp",
        ffn_ratio: float = 4.0,
        norm: str | dict = "LN",
        activation: str | dict | nn.Module | None = None,
        out_features: list[str],
    ):
        super().__init__()

        if not out_features:
            raise ValueError("`out_features` must contain at least one feature.")
        block_indices = {f"block{i}": i for i in range(1, depth + 1)}
        num_blocks = max(block_indices.get(name, 0) for name in out_features)
        self._out_features = list(out_features)

        if input_shape is None:
            input_shape = ShapeSpec(channels=3)

        self.freeze_at = depth
        self.full_depth = depth
        self.block_names = []
        self.embed_dim = embed_dim
        if num_heads <= 0 or embed_dim % (4 * num_heads):
            raise ValueError("embed_dim must be divisible by four times num_heads.")

        self.patch_embed = nn.Conv2d(input_shape.channels, embed_dim, kernel_size=16, stride=16)
        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.storage_tokens = nn.Parameter(torch.empty(1, 4, embed_dim))
        self.rope_embed = AxialRoPE(embed_dim // num_heads)
        for i in range(1, num_blocks + 1):
            name = f"block{i}"
            self.add_module(name, Block(embed_dim, num_heads, ffn_layer=ffn_layer, ffn_ratio=ffn_ratio, norm=norm, activation=activation))
            self.block_names.append(name)
            if name in out_features:
                self.add_module(f"norm{i}", get_norm(norm, embed_dim))
            self._out_feature_channels[name] = embed_dim
            self._out_feature_strides[name] = 16

        for name in self._out_features:
            if name not in self.block_names:
                raise ValueError(f"Unknown output feature {name!r}. Expected block1 through block{depth}.")
        if len(set(out_features)) != len(out_features):
            raise ValueError("`out_features` contains duplicate block names.")

        self.eval()
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            nn.init.zeros_(module.bias)
        elif module is self.patch_embed:
            bound = 1 / math.sqrt(module.in_channels * 16**2)
            nn.init.uniform_(module.weight, -bound, bound)
            nn.init.uniform_(module.bias, -bound, bound)
        elif module is self:
            nn.init.normal_(self.cls_token, std=0.02)
            nn.init.normal_(self.storage_tokens, std=0.02)

    def freeze(self, freeze_at: int = 0):
        self.requires_grad_(False)

    def train(self, mode: bool = True) -> "DINOv3":
        super().train(False)

        return self

    @property
    def padding_constraints(self) -> dict[str, int]:
        return {"size_divisibility": 16, "pad_size": 0}

    @torch.no_grad()
    def forward(self, x: Tensor) -> dict[str, Tensor]:
        patches = self.patch_embed(x)
        batch, channels, height, width = patches.shape
        tokens = torch.cat((self.cls_token.expand(batch, -1, -1), self.storage_tokens.expand(batch, -1, -1), patches.flatten(2).transpose(1, 2)), dim=1)
        rope = self.rope_embed(height, width)
        outputs = {}
        for i, name in enumerate(self.block_names, start=1):
            tokens = getattr(self, name)(tokens, rope)
            if name in self._out_features:
                patches = getattr(self, f"norm{i}")(tokens[:, 5:])
                outputs[name] = patches.transpose(1, 2).reshape(batch, channels, height, width).contiguous()
        return outputs

    @staticmethod
    def build(name: str, **kwargs: Any) -> "DINOv3":
        predefined = {
            "DINO-V3-Small-Patch-16": dinov3_vits16,
            "DINO-V3-Small-Patch-16-Plus": dinov3_vits16plus,
            "DINO-V3-Base-Patch-16": dinov3_vitb16,
            "DINO-V3-Large-Patch-16": dinov3_vitl16,
            "DINO-V3-Large-Patch-16-Plus": dinov3_vitl16plus,
            "DINO-V3-Huge-Patch-16-Plus": dinov3_vith16plus,
        }
        if name not in predefined:
            raise ValueError(f"Unknown DINOv3 variant {name!r}. Available names: {', '.join(predefined)}.")
        return predefined[name](**kwargs)


@validate_factory_kwargs("embed_dim", "depth", "num_heads", "ffn_layer", "ffn_ratio")
def dinov3_vits16(**kwargs: Any) -> DINOv3:
    return DINOv3(embed_dim=384, depth=12, num_heads=6, ffn_layer="mlp", ffn_ratio=4.0, **kwargs)


@validate_factory_kwargs("embed_dim", "depth", "num_heads", "ffn_layer", "ffn_ratio")
def dinov3_vits16plus(**kwargs: Any) -> DINOv3:
    return DINOv3(embed_dim=384, depth=12, num_heads=6, ffn_layer="swiglu", ffn_ratio=6.0, **kwargs)


@validate_factory_kwargs("embed_dim", "depth", "num_heads", "ffn_layer", "ffn_ratio")
def dinov3_vitb16(**kwargs: Any) -> DINOv3:
    return DINOv3(embed_dim=768, depth=12, num_heads=12, ffn_layer="mlp", ffn_ratio=4.0, **kwargs)


@validate_factory_kwargs("embed_dim", "depth", "num_heads", "ffn_layer", "ffn_ratio")
def dinov3_vitl16(**kwargs: Any) -> DINOv3:
    return DINOv3(embed_dim=1024, depth=24, num_heads=16, ffn_layer="mlp", ffn_ratio=4.0, **kwargs)


@validate_factory_kwargs("embed_dim", "depth", "num_heads", "ffn_layer", "ffn_ratio")
def dinov3_vitl16plus(**kwargs: Any) -> DINOv3:
    return DINOv3(embed_dim=1024, depth=24, num_heads=16, ffn_layer="swiglu", ffn_ratio=6.0, **kwargs)


@validate_factory_kwargs("embed_dim", "depth", "num_heads", "ffn_layer", "ffn_ratio")
def dinov3_vith16plus(**kwargs: Any) -> DINOv3:
    return DINOv3(embed_dim=1280, depth=32, num_heads=20, ffn_layer="swiglu", ffn_ratio=6.0, **kwargs)
