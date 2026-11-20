import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["KLDivergence"]


class KLDivergence(nn.Module):
    """
    A measure of how one probability distribution Q is different from a
    second, reference probability distribution P.
    """

    def __init__(
        self,
        tau: float = 1.0,
        reduction: str = "batchmean",
        loss_weight: float = 1.0,
    ):
        """
        Args:
            tau (float): Temperature coefficient. Defaults to 1.0.
            reduction (str): Specifies the reduction to apply to the loss:
                ``'none'`` | ``'batchmean'`` | ``'sum'`` | ``'mean'``.
                ``'none'``: no reduction will be applied,
                ``'batchmean'``: the sum of the output will be divided by
                    the batch size,
                ``'sum'``: the output will be summed,
                ``'mean'``: the output will be divided by the number of
                    elements in the output.
                Defaults to ``'batchmean'``.
            loss_weight (float): Weight of loss. Defaults to 1.0.
        """
        super().__init__()

        self.tau = tau
        self.loss_weight = loss_weight

        if reduction not in {"none", "batchmean", "sum", "mean"}:
            raise ValueError(f"KLDivergence supports reductions 'none', 'batchmean', 'sum', and 'mean', but got {reduction!r}.")
        self.reduction = reduction

    def forward(self, student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        """
        Forward computation.

        Args:
            student (torch.Tensor): The student model prediction with
                shape (N, C, H, W) or shape (N, C).
            teacher (torch.Tensor): The teacher model prediction with
                shape (N, C, H, W) or shape (N, C).

        Return:
            torch.Tensor: The calculated loss value.
        """
        teacher_probabilities = F.softmax(teacher / self.tau, dim=1)
        student_log_probabilities = F.log_softmax(student / self.tau, dim=1)
        loss = (self.tau**2) * F.kl_div(student_log_probabilities, teacher_probabilities, reduction=self.reduction)
        return self.loss_weight * loss
