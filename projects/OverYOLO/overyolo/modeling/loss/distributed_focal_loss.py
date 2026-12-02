import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["DistributionFocalLoss"]


class DistributionFocalLoss(nn.Module):
    """
    Interpolate adjacent distance bins, average the four edge losses per box, and return their weighted sum.
    """

    def __init__(self, loss_weight: float = 1.5):
        super().__init__()

        self.loss_weight = loss_weight

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: Foreground LTRB logits of shape (N, 4, reg_max).
            targets: Target LTRB distances of shape (N, 4), in grid units.
            weight: Sum of the soft class targets for each foreground box, of shape (N,).
        """
        reg_max = inputs.shape[-1]
        targets = targets.clamp(min=0, max=reg_max - 1 - 0.01)
        left_bins = targets.long()
        right_bins = left_bins + 1
        left_weights = right_bins - targets
        right_weights = 1 - left_weights

        log_probs = F.log_softmax(inputs.reshape(-1, reg_max), dim=1)
        left_log_probs = log_probs.gather(1, left_bins.reshape(-1, 1)).reshape_as(targets)
        right_log_probs = log_probs.gather(1, right_bins.reshape(-1, 1)).reshape_as(targets)
        box_losses = -(left_log_probs * left_weights + right_log_probs * right_weights).mean(dim=-1)
        return (box_losses * weight).sum() * self.loss_weight
