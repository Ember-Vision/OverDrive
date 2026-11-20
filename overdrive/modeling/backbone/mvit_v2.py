import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from overdrive.layers import DropPath
from overdrive.layers import MLP
from overdrive.layers import ShapeSpec
from overdrive.layers import get_norm
from .base import Backbone
from .base import validate_factory_kwargs

__all__ = ["MViTV2"]


def window_partition(x: torch.Tensor, window_size: int) -> tuple[torch.Tensor, tuple[int, int]]:
    """
    Partition into non-overlapping windows with padding if needed.

    Args:
        x (tensor): input tokens with [B, H, W, C].
        window_size (int): window size.

    Returns:
        windows: windows after partition with [B * num_windows, window_size, window_size, C].
        (Hp, Wp): padded height and width before partition
    """
    B, H, W, C = x.shape

    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    Hp, Wp = H + pad_h, W + pad_w

    x = x.view(B, Hp // window_size, window_size, Wp // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows, (Hp, Wp)


def window_unpartition(windows: torch.Tensor, window_size: int, pad_hw: tuple[int, int], hw: tuple[int, int]) -> torch.Tensor:
    """
    Window unpartition into original sequences and removing padding.

    Args:
        windows (tensor): input tokens with [B * num_windows, window_size, window_size, C].
        window_size (int): window size.
        pad_hw (Tuple): padded height and width (Hp, Wp).
        hw (Tuple): original height and width (H, W) before padding.

    Returns:
        x: unpartitioned sequences with [B, H, W, C].
    """
    Hp, Wp = pad_hw
    H, W = hw
    B = windows.shape[0] // (Hp * Wp // window_size // window_size)
    x = windows.view(B, Hp // window_size, Wp // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, -1)

    if Hp > H or Wp > W:
        x = x[:, :H, :W, :].contiguous()
    return x


def get_rel_pos(q_size: int, k_size: int, rel_pos: torch.Tensor) -> torch.Tensor:
    """
    Get relative positional embeddings according to the relative positions of
        query and key sizes.

    Args:
        q_size (int): size of query q.
        k_size (int): size of key k.
        rel_pos (Tensor): relative position embeddings (L, C).

    Returns:
        Extracted positional embeddings according to relative positions.
    """
    max_rel_dist = int(2 * max(q_size, k_size) - 1)
    # Interpolate rel pos if needed.
    if rel_pos.shape[0] != max_rel_dist:
        # Interpolate rel pos.
        rel_pos_resized = F.interpolate(
            rel_pos.reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1),
            size=max_rel_dist,
            mode="linear",
        )
        rel_pos_resized = rel_pos_resized.reshape(-1, max_rel_dist).permute(1, 0)
    else:
        rel_pos_resized = rel_pos

    # Scale the coords with short length if shapes for q and k are different.
    q_coords = torch.arange(q_size, device=rel_pos.device)[:, None] * max(k_size / q_size, 1.0)
    k_coords = torch.arange(k_size, device=rel_pos.device)[None, :] * max(q_size / k_size, 1.0)
    relative_coords = (q_coords - k_coords) + (k_size - 1) * max(q_size / k_size, 1.0)

    return rel_pos_resized[relative_coords.long()]


def add_decomposed_rel_pos(
    attn: torch.Tensor,
    q: torch.Tensor,
    rel_pos_h: torch.Tensor,
    rel_pos_w: torch.Tensor,
    q_size: tuple[int, int],
    k_size: tuple[int, int],
) -> torch.Tensor:
    """
    Args:
        attn (Tensor): attention map.
        q (Tensor): query q in the attention layer with shape (B, q_h * q_w, C).
        rel_pos_h (Tensor): relative position embeddings (Lh, C) for height axis.
        rel_pos_w (Tensor): relative position embeddings (Lw, C) for width axis.
        q_size (Tuple): spatial sequence size of query q with (q_h, q_w).
        k_size (Tuple): spatial sequence size of key k with (k_h, k_w).

    Returns:
        attn (Tensor): attention map with added relative positional embeddings.
    """
    q_h, q_w = q_size
    k_h, k_w = k_size
    Rh = get_rel_pos(q_h, k_h, rel_pos_h)
    Rw = get_rel_pos(q_w, k_w, rel_pos_w)

    B, _, dim = q.shape
    r_q = q.reshape(B, q_h, q_w, dim)
    rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, Rh)
    rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, Rw)

    attn = (attn.view(B, q_h, q_w, k_h, k_w) + rel_h[:, :, :, :, None] + rel_w[:, :, :, None, :]).view(B, q_h * q_w, k_h * k_w)

    return attn


class PatchEmbed(nn.Module):
    """
    Image to Patch Embedding.
    """

    def __init__(
        self,
        kernel_size: int | tuple[int, int] = (16, 16),
        stride: int | tuple[int, int] = (16, 16),
        padding: int | tuple[int, int] = (0, 0),
        in_chans: int = 3,
        embed_dim: int = 768,
    ):
        """
        Args:
            kernel_size (int | tuple): kernel size of the projection layer.
            stride (int | tuple): stride of the projection layer.
            padding (int | tuple): padding size of the projection layer.
            in_chans (int): Number of input image channels.
            embed_dim (int): Patch embedding dimension.
        """
        super().__init__()

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=kernel_size, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        # B C H W -> B H W C
        x = x.permute(0, 2, 3, 1)
        return x


def attention_pool(x: torch.Tensor, pool: nn.Module, norm: nn.Module | None = None) -> torch.Tensor:
    # (B, H, W, C) -> (B, C, H, W)
    x = x.permute(0, 3, 1, 2)
    x = pool(x)
    # (B, C, H1, W1) -> (B, H1, W1, C)
    x = x.permute(0, 2, 3, 1)
    if norm:
        x = norm(x)

    return x


class MultiScaleAttention(nn.Module):
    """
    Multiscale Multi-head Attention block.
    """

    def __init__(
        self,
        dim: int,
        dim_out: int,
        num_heads: int,
        qkv_bias: bool = True,
        norm: str | dict = "LN",
        pool_kernel: tuple[int, int] = (3, 3),
        stride_q: int = 1,
        stride_kv: int = 1,
        residual_pooling: bool = True,
        window_size: int = 0,
        use_rel_pos: bool = False,
        rel_pos_zero_init: bool = True,
        input_size: tuple[int, int] | None = None,
    ):
        """
        Args:
            dim (int): Number of input channels.
            dim_out (int): Number of output channels.
            num_heads (int): Number of attention heads.
            qkv_bias (bool):  If True, add a learnable bias to query, key, value.
            norm (str | dict): Normalization specification for get_norm.
            pool_kernel (tuple): kernel size for qkv pooling layers.
            stride_q (int): stride size for q pooling layer.
            stride_kv (int): stride size for kv pooling layer.
            residual_pooling (bool): If true, enable residual pooling.
            use_rel_pos (bool): If True, add relative postional embeddings to the attention map.
            rel_pos_zero_init (bool): If True, zero initialize relative positional parameters.
            input_size (tuple[int, int] | None): Reference height and width for relative positions.
        """
        super().__init__()

        self.num_heads = num_heads
        head_dim = dim_out // num_heads
        self.scale = head_dim**-0.5

        self.qkv = nn.Linear(dim, dim_out * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim_out, dim_out)

        # qkv pooling
        pool_padding = [k // 2 for k in pool_kernel]
        dim_conv = dim_out // num_heads
        self.pool_q = nn.Conv2d(
            dim_conv,
            dim_conv,
            pool_kernel,
            stride=stride_q,
            padding=pool_padding,
            groups=dim_conv,
            bias=False,
        )
        self.norm_q = get_norm(norm, dim_conv)
        self.pool_k = nn.Conv2d(
            dim_conv,
            dim_conv,
            pool_kernel,
            stride=stride_kv,
            padding=pool_padding,
            groups=dim_conv,
            bias=False,
        )
        self.norm_k = get_norm(norm, dim_conv)
        self.pool_v = nn.Conv2d(
            dim_conv,
            dim_conv,
            pool_kernel,
            stride=stride_kv,
            padding=pool_padding,
            groups=dim_conv,
            bias=False,
        )
        self.norm_v = get_norm(norm, dim_conv)

        self.window_size = window_size
        if window_size:
            self.q_win_size = window_size // stride_q
            self.kv_win_size = window_size // stride_kv
        self.residual_pooling = residual_pooling

        self.use_rel_pos = use_rel_pos
        if self.use_rel_pos:
            # initialize relative positional embeddings
            if input_size is None or len(input_size) != 2 or input_size[0] != input_size[1]:
                raise ValueError(f"Relative position initialization requires a square (height, width) pair, got {input_size!r}.")

            size = input_size[0]
            rel_dim = 2 * max(size // stride_q, size // stride_kv) - 1
            self.rel_pos_h = nn.Parameter(torch.zeros(rel_dim, head_dim))
            self.rel_pos_w = nn.Parameter(torch.zeros(rel_dim, head_dim))

            if not rel_pos_zero_init:
                nn.init.trunc_normal_(self.rel_pos_h, std=0.02)
                nn.init.trunc_normal_(self.rel_pos_w, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, _ = x.shape
        # qkv with shape (3, B, nHead, H, W, C)
        qkv = self.qkv(x).reshape(B, H, W, 3, self.num_heads, -1).permute(3, 0, 4, 1, 2, 5)
        # q, k, v with shape (B * nHead, H, W, C)
        q, k, v = qkv.reshape(3, B * self.num_heads, H, W, -1).unbind(0)

        q = attention_pool(q, self.pool_q, self.norm_q)
        k = attention_pool(k, self.pool_k, self.norm_k)
        v = attention_pool(v, self.pool_v, self.norm_v)

        ori_q = q
        if self.window_size:
            q, q_hw_pad = window_partition(q, self.q_win_size)
            k, _ = window_partition(k, self.kv_win_size)
            v, _ = window_partition(v, self.kv_win_size)
            q_hw = (self.q_win_size, self.q_win_size)
            kv_hw = (self.kv_win_size, self.kv_win_size)
        else:
            q_hw = q.shape[1:3]
            kv_hw = k.shape[1:3]

        q = q.view(q.shape[0], math.prod(q_hw), -1)
        k = k.view(k.shape[0], math.prod(kv_hw), -1)
        v = v.view(v.shape[0], math.prod(kv_hw), -1)

        attn = (q * self.scale) @ k.transpose(-2, -1)

        if self.use_rel_pos:
            attn = add_decomposed_rel_pos(attn, q, self.rel_pos_h, self.rel_pos_w, q_hw, kv_hw)

        attn = attn.softmax(dim=-1)
        x = attn @ v

        x = x.view(x.shape[0], q_hw[0], q_hw[1], -1)

        if self.window_size:
            x = window_unpartition(x, self.q_win_size, q_hw_pad, ori_q.shape[1:3])

        if self.residual_pooling:
            x += ori_q

        H, W = x.shape[1], x.shape[2]
        x = x.view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
        x = self.proj(x)

        return x


class MultiScaleBlock(nn.Module):
    """
    Multiscale Transformer blocks
    """

    def __init__(
        self,
        dim: int,
        dim_out: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_path: float = 0.0,
        norm: str | dict = "LN",
        qkv_pool_kernel: tuple[int, int] = (3, 3),
        stride_q: int = 1,
        stride_kv: int = 1,
        residual_pooling: bool = True,
        window_size: int = 0,
        use_rel_pos: bool = False,
        rel_pos_zero_init: bool = True,
        input_size: tuple[int, int] | None = None,
        activation: str | dict | nn.Module = "GELU",
        use_checkpoint: bool = False,
    ):
        """
        Args:
            dim (int): Number of input channels.
            dim_out (int): Number of output channels.
            num_heads (int): Number of attention heads in the MViT block.
            mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
            qkv_bias (bool): If True, add a learnable bias to query, key, value.
            activation (str | dict | nn.Module): Activation used by the MLP.
            use_checkpoint (bool): Checkpoint the block computation to save activation memory.
            drop_path (float): Stochastic depth rate.
            norm (str | dict): Normalization specification for get_norm.
            qkv_pool_kernel (tuple): kernel size for qkv pooling layers.
            stride_q (int): stride size for q pooling layer.
            stride_kv (int): stride size for kv pooling layer.
            residual_pooling (bool): If true, enable residual pooling.
            window_size (int): Window size for window attention blocks. If it equals 0, then not
                use window attention.
            use_rel_pos (bool): If True, add relative postional embeddings to the attention map.
            rel_pos_zero_init (bool): If True, zero initialize relative positional parameters.
            input_size (tuple[int, int] | None): Reference height and width for relative positions.
        """
        super().__init__()

        self.use_checkpoint = use_checkpoint
        self.norm1 = get_norm(norm, dim)
        self.attn = MultiScaleAttention(
            dim,
            dim_out,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            norm=norm,
            pool_kernel=qkv_pool_kernel,
            stride_q=stride_q,
            stride_kv=stride_kv,
            residual_pooling=residual_pooling,
            window_size=window_size,
            use_rel_pos=use_rel_pos,
            rel_pos_zero_init=rel_pos_zero_init,
            input_size=input_size,
        )

        self.drop_path = DropPath(drop_path)
        self.norm2 = get_norm(norm, dim_out)
        self.mlp = MLP(
            in_features=dim_out,
            hidden_features=int(dim_out * mlp_ratio),
            out_features=dim_out,
            activation=activation,
        )

        if dim != dim_out:
            self.proj = nn.Linear(dim, dim_out)

        if stride_q > 1:
            kernel_skip = stride_q + 1
            padding_skip = int(kernel_skip // 2)
            self.pool_skip = nn.MaxPool2d(kernel_skip, stride_q, padding_skip, ceil_mode=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint:
            return checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm1(x)
        x_block = self.attn(x_norm)

        if hasattr(self, "proj"):
            x = self.proj(x_norm)
        if hasattr(self, "pool_skip"):
            x = attention_pool(x, self.pool_skip)

        x = x + self.drop_path(x_block)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x


class MViTV2(Backbone):
    """
    support MViT v2 (https://arxiv.org/abs/2112.01526).
    """

    def __init__(
        self,
        input_shape: ShapeSpec | None = None,
        embed_dim: int = 96,
        depths: tuple[int, ...] = (1, 2, 5, 2),
        num_heads: int = 1,
        img_size: int = 224,
        patch_kernel: int = 7,
        patch_stride: int = 4,
        patch_padding: int = 3,
        qkv_pool_kernel: tuple[int, int] = (3, 3),
        adaptive_kv_stride: int = 4,
        adaptive_window_size: int = 56,
        residual_pooling: bool = True,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_path_rate: float = 0.2,
        norm: str | dict = {"name": "LN", "eps": 1e-6},
        use_rel_pos: bool = True,
        rel_pos_zero_init: bool = True,
        use_checkpoint: bool = False,
        *,
        activation: str | dict | nn.Module = "GELU",
        out_features: list[str],
        freeze_at: int = 0,
    ):
        super().__init__()

        if not out_features:
            raise ValueError("`out_features` must contain at least one feature.")

        num_stages = max([{"stage2": 1, "stage3": 2, "stage4": 3, "stage5": 4}.get(f, 0) for f in out_features])

        self._out_features = list(out_features)

        if input_shape is None:
            input_shape = ShapeSpec(channels=3)

        self.freeze_at = freeze_at

        depths = depths[:num_stages]

        self.num_stages = len(depths)
        self.embed_dim = embed_dim

        self.patch_embed = PatchEmbed(patch_kernel, patch_stride, patch_padding, input_shape.channels, embed_dim)

        dpr = torch.linspace(0, drop_path_rate, sum(depths), device="cpu").tolist()
        window_size = adaptive_window_size
        input_size = img_size // patch_stride
        dim = embed_dim
        self.stages = []
        for i, depth in enumerate(depths):
            name = f"stage{i + 2}"
            dim_out = embed_dim * 2**i
            stride_kv = max(adaptive_kv_stride // 2**i, 1)
            blocks = []
            for j in range(depth):
                downsample = i > 0 and j == 0
                last_block = j == depth - 1
                blocks.append(
                    MultiScaleBlock(
                        dim=dim,
                        dim_out=dim_out,
                        num_heads=num_heads * 2**i,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias,
                        drop_path=dpr[sum(depths[:i]) + j],
                        norm=norm,
                        activation=activation,
                        qkv_pool_kernel=qkv_pool_kernel,
                        stride_q=2 if downsample else 1,
                        stride_kv=stride_kv * 2 if i in (1, 2) and last_block else stride_kv,
                        residual_pooling=residual_pooling,
                        window_size=0 if i > 0 and last_block else window_size,
                        use_rel_pos=use_rel_pos,
                        rel_pos_zero_init=rel_pos_zero_init,
                        input_size=(input_size, input_size),
                        use_checkpoint=use_checkpoint,
                    )
                )
                dim = dim_out
                # The transition block pools at the previous stage's window size.
                if downsample:
                    window_size //= 2
                    input_size //= 2

            self.add_module(name, nn.Sequential(*blocks))
            self.stages.append(name)
            if name in out_features:
                self.add_module(f"norm{i + 2}", get_norm(norm, dim_out))

            self._out_feature_strides[name] = patch_stride * 2**i
            self._out_feature_channels[name] = dim_out

        children = [name for name, _ in self.named_children() if name in self._out_feature_channels]
        for out_feature in self._out_features:
            if out_feature not in children:
                raise ValueError(f"Unknown output feature {out_feature!r}. Available children: {', '.join(children)}")

        self.freeze(freeze_at)

        self.apply(self._init_weights)

    @staticmethod
    def build(name: str, **kwargs: Any) -> "MViTV2":
        predefined = {
            "MViT-V2-Tiny": mvit_v2_tiny,
            "MViT-V2-Small": mvit_v2_small,
            "MViT-V2-Base": mvit_v2_base,
            "MViT-V2-Large": mvit_v2_large,
            "MViT-V2-Huge": mvit_v2_huge,
        }

        if name not in predefined:
            raise ValueError(f"`{name}` is not predefined for MViT-V2. Available names: {', '.join(predefined)}.")

        return predefined[name](**kwargs)

    def freeze(self, freeze_at: int = 0):
        if freeze_at >= 1:
            self.patch_embed.eval().requires_grad_(False)

        for idx, name in enumerate(self.stages, start=2):
            if freeze_at >= idx:
                getattr(self, name).eval().requires_grad_(False)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight)

    @property
    def padding_constraints(self) -> dict[str, int]:
        return {
            "size_divisibility": max(self._out_feature_strides.values()),
            "pad_size": 0,
        }

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.patch_embed(x)

        outputs = {}
        for idx, name in enumerate(self.stages, start=2):
            stage = getattr(self, name)
            x = stage(x)
            if name in self._out_features:
                out = getattr(self, f"norm{idx}")(x)
                outputs[name] = out.permute(0, 3, 1, 2).contiguous()
        return outputs


@validate_factory_kwargs("embed_dim", "depths", "num_heads")
def mvit_v2_tiny(**kwargs: Any) -> MViTV2:
    kwargs.setdefault("drop_path_rate", 0.2)
    return MViTV2(embed_dim=96, depths=(1, 2, 5, 2), num_heads=1, **kwargs)


@validate_factory_kwargs("embed_dim", "depths", "num_heads")
def mvit_v2_small(**kwargs: Any) -> MViTV2:
    kwargs.setdefault("drop_path_rate", 0.2)
    return MViTV2(embed_dim=96, depths=(1, 2, 11, 2), num_heads=1, **kwargs)


@validate_factory_kwargs("embed_dim", "depths", "num_heads")
def mvit_v2_base(**kwargs: Any) -> MViTV2:
    kwargs.setdefault("drop_path_rate", 0.4)
    return MViTV2(embed_dim=96, depths=(2, 3, 16, 3), num_heads=1, **kwargs)


@validate_factory_kwargs("embed_dim", "depths", "num_heads")
def mvit_v2_large(**kwargs: Any) -> MViTV2:
    kwargs.setdefault("drop_path_rate", 0.5)
    return MViTV2(embed_dim=144, depths=(2, 6, 36, 4), num_heads=2, **kwargs)


@validate_factory_kwargs("embed_dim", "depths", "num_heads")
def mvit_v2_huge(**kwargs: Any) -> MViTV2:
    kwargs.setdefault("drop_path_rate", 0.6)
    return MViTV2(embed_dim=192, depths=(4, 8, 60, 8), num_heads=3, **kwargs)
