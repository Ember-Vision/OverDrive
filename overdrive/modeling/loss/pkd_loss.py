import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["PKDLoss"]


class PKDLoss(nn.Module):
    """
    PyTorch version of `PKD: General Distillation Framework for Object
    Detectors via Pearson Correlation Coefficient.

    Args:
        loss_weight (float): Weight of loss. Defaults to 1.0.
    """

    def __init__(self, loss_weight: float = 1.0):
        super().__init__()

        self.loss_weight = loss_weight

    def norm(self, features: torch.Tensor) -> torch.Tensor:
        """
        Normalize the feature maps to have zero mean and unit variances.

        Args:
            features (torch.Tensor): The original feature map with shape
                (N, C, H, W).
        """
        if features.ndim != 4:
            raise ValueError(f"Expected features to have shape (N, C, H, W), got {features.shape}")

        N, C, H, W = features.shape
        features = features.permute(1, 0, 2, 3).reshape(C, -1)
        mean = features.mean(dim=-1, keepdim=True)
        std = features.std(dim=-1, keepdim=True)
        features = (features - mean) / (std + 1e-6)
        return features.reshape(C, N, H, W).permute(1, 0, 2, 3)

    def forward(self, student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        """
        Args:
            student (torch.Tensor): The student model prediction with shape
                (N, C, H, W).
            teacher (torch.Tensor): The teacher model prediction with shape
                (N, C, H, W), matching ``student``.

        Return:
            torch.Tensor: The calculated loss value.
        """
        if student.shape != teacher.shape:
            raise ValueError(f"Expected student and teacher features to have the same shape, got {student.shape} and {teacher.shape}")

        normalized_student = self.norm(student)
        normalized_teacher = self.norm(teacher)

        loss = F.mse_loss(normalized_student, normalized_teacher) / 2
        return self.loss_weight * loss
