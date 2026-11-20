import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["ChannelWiseDivergence"]


class ChannelWiseDivergence(nn.Module):
    """
    PyTorch version of `Channel-wise Distillation for Semantic Segmentation.

    Args:
        tau (float): Temperature coefficient. Defaults to 1.0.
        loss_weight (float): Weight of loss. Defaults to 1.0.
    """

    def __init__(self, tau: float = 1.0, loss_weight: float = 1.0):
        super().__init__()

        self.tau = tau
        self.loss_weight = loss_weight

    def forward(self, student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        """
        Args:
            student (torch.Tensor): The student model prediction with
                shape (N, C, H, W).
            teacher (torch.Tensor): The teacher model prediction with
                shape (N, C, H, W).

        Return:
            torch.Tensor: The calculated loss value.
        """
        if student.shape[-2:] != teacher.shape[-2:]:
            raise ValueError(f"Expected student and teacher features to have the same spatial shape, got {student.shape[-2:]} and {teacher.shape[-2:]}")

        N, C, H, W = student.shape

        teacher_logits = teacher.view(-1, W * H) / self.tau
        student_logits = student.view(-1, W * H) / self.tau
        teacher_probabilities = F.softmax(teacher_logits, dim=1)

        loss = torch.sum(teacher_probabilities * F.log_softmax(teacher_logits, dim=1) - teacher_probabilities * F.log_softmax(student_logits, dim=1)) * (self.tau**2)

        loss = self.loss_weight * loss / (C * N)

        return loss
