from functools import partial

import torch
from overdrive.config import LazyCall as L
from overdrive.solver.optimizer import get_default_optimizer_params


def get_vit_lr_decay_rate(name: str, lr_decay_rate: float = 1.0, num_layers: int = 12) -> float:
    """
    ViTDet layer-wise LR decay for OverDrive's backbone.blockN parameter names.
    """
    layer_id = num_layers + 1
    if name.startswith("backbone."):
        name = name.removeprefix("backbone.")
        if name == "pos_embed" or name.startswith("patch_embed."):
            layer_id = 0
        elif name.startswith("block"):
            layer_id = int(name.split(".")[0].removeprefix("block")) + 1
    return lr_decay_rate ** (num_layers + 1 - layer_id)


AdamW = L(torch.optim.AdamW)(
    params=L(get_default_optimizer_params)(
        base_lr="${..lr}",
        weight_decay_norm=0,
        lr_factor_func=partial(get_vit_lr_decay_rate, lr_decay_rate=0.7, num_layers=12),
        overrides={"pos_embed": {"weight_decay": 0.0}},
    ),
    lr=1e-4,
    betas=(0.9, 0.999),
    weight_decay=0.1,
)
