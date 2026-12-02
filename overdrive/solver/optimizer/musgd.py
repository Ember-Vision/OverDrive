from collections import defaultdict

import torch
from torch.optim import Optimizer

__all__ = ["MuSGD"]


def orthogonalize(matrices: torch.Tensor) -> torch.Tensor:
    """Apply five quintic Newton–Schulz iterations independently to each matrix."""
    x = matrices.bfloat16()
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    transpose = x.size(1) > x.size(2)
    if transpose:
        x = x.mT
    for _ in range(5):
        gram = x @ x.mT
        polynomial = torch.baddbmm(gram, gram, gram, beta=-4.7750, alpha=2.0315)
        x = torch.baddbmm(x, polynomial, x, beta=3.4445)
    return x.mT if transpose else x


def muon_updates(grads, buffers, momentum, nesterov):
    torch._foreach_mul_(buffers, momentum)
    torch._foreach_add_(buffers, grads, alpha=1 - momentum)
    directions = buffers
    if nesterov:
        directions = torch._foreach_mul(buffers, momentum)
        torch._foreach_add_(directions, grads, alpha=1 - momentum)

    buckets = defaultdict(list)
    for index, direction in enumerate(directions):
        if direction.ndim < 2:
            raise ValueError("MuSGD requires at least two dimensions for parameters with use_muon=True")
        channels_last = direction.ndim == 4 and not direction.is_contiguous() and direction.is_contiguous(memory_format=torch.channels_last)
        matrix = direction.permute(0, 2, 3, 1).flatten(1) if channels_last else direction.flatten(1)
        # Ultralytics scales convolution updates using the original kernel dimensions.
        scale = max(1, direction.size(-2) / direction.size(-1)) ** 0.5
        buckets[matrix.size(1), scale, matrix.device, matrix.dtype].append((matrix, index, channels_last))

    updates = list(directions)
    for (columns, scale, device, dtype), items in buckets.items():
        items.sort(key=lambda item: item[0].size(0), reverse=True)
        start = 0
        while start < len(items):
            rows = items[start][0].size(0)
            end = start + 1
            # Limit wasted padding when matrices have very different heights.
            while end < len(items) and rows <= 16 * items[end][0].size(0):
                end += 1
            batch = items[start:end]
            padded = torch.zeros((len(batch), rows, columns), device=device, dtype=dtype)
            views = [padded[i, : matrix.size(0)] for i, (matrix, _, _) in enumerate(batch)]
            torch._foreach_copy_(views, [matrix for matrix, _, _ in batch])
            result = orthogonalize(padded).contiguous().to(dtype).mul_(scale)
            for i, (matrix, index, channels_last) in enumerate(batch):
                update = result[i, : matrix.size(0)]
                shape = grads[index].shape
                if channels_last:
                    n, c, h, w = shape
                    updates[index] = update.view(n, h, w, c).permute(0, 3, 1, 2)
                else:
                    updates[index] = update.view(shape)
            start = end
    return updates


class MuSGD(Optimizer):
    """Ultralytics-style Muon + momentum SGD for groups marked with `use_muon=True`.

    Use `get_musgd_optimizer_params(model)` to select matrix and Conv2d weights
    automatically. Other groups receive a full SGD step.
    """

    def __init__(self, params, lr: float = 1e-3, momentum: float = 0.0, weight_decay: float = 0.0, nesterov: bool = False, use_muon: bool = False, muon: float = 0.5, sgd: float = 0.5):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=nesterov, use_muon=use_muon))
        self.muon = muon
        self.sgd = sgd

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue
            grads = [p.grad for p in params]
            hybrid = group["use_muon"]
            momentum = group["momentum"]
            lr = group["lr"]
            for p in params:
                state = self.state[p]
                if not state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                    if hybrid:
                        state["momentum_buffer_SGD"] = torch.zeros_like(p)

            buffers = [self.state[p]["momentum_buffer"] for p in params]
            if hybrid:
                updates = muon_updates(grads, buffers, momentum, group["nesterov"])
                torch._foreach_add_(params, updates, alpha=-lr * self.muon)
                buffers = [self.state[p]["momentum_buffer_SGD"] for p in params]
                lr *= self.sgd

            # Coupled weight decay uses the parameter value after the Muon step.
            if group["weight_decay"]:
                grads = torch._foreach_add(grads, params, alpha=group["weight_decay"])
            torch._foreach_mul_(buffers, momentum)
            torch._foreach_add_(buffers, grads)
            updates = torch._foreach_add(grads, buffers, alpha=momentum) if group["nesterov"] else buffers
            torch._foreach_add_(params, updates, alpha=-lr)
        return loss
