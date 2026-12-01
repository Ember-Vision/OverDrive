import torch
from overdrive.config import LazyCall as L
from overdrive.solver import get_default_optimizer_params

AdamW = L(torch.optim.AdamW)(
    params=L(get_default_optimizer_params)(
        base_lr="${..lr}",
        weight_decay_norm=0,
        weight_decay_bias=0,
    ),
    lr=0.004,
    betas=(0.9, 0.999),
    weight_decay=0.05,
)
