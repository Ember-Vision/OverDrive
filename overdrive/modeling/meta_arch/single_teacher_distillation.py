from typing import Any

import torch
import torch.nn as nn

from overdrive.layers import FrozenBatchNorm2d
from overdrive.modeling.distillation import Distiller

__all__ = ["SingleTeacherDistillation"]


class SingleTeacherDistillation(nn.Module):
    """
    Train a student from task losses and edges reading a frozen teacher.

    The models use fixed recorder aliases: student and teacher. Teacher batch
    normalization is frozen; other layers follow the wrapper's training mode.
    Teacher recording can stop early unless deliveries or record dependencies
    require a full forward. Evaluation delegates directly to the student.
    """

    def __init__(self, student: nn.Module, teacher: nn.Module, distiller: Distiller, teacher_early_stop: bool = True):
        super().__init__()

        self.student = student
        self.teacher = FrozenBatchNorm2d.convert_frozen_batch_norm(teacher)
        self.distiller = distiller
        self.teacher_early_stop = teacher_early_stop

        for parameter in self.teacher.parameters():
            parameter.requires_grad = False

        for module in self.teacher.modules():
            if hasattr(module, "inplace"):
                module.inplace = False

        self.distiller.prepare({"student": self.student, "teacher": self.teacher})
        if any(edge.student.model != "student" for edge in self.distiller.edges):
            raise ValueError("Single-teacher edges must train the 'student' model")

    def forward(self, batched_inputs: list[dict[str, Any]]) -> dict[str, Any] | list[dict[str, Any]]:
        if not self.training:
            return self.student(batched_inputs)

        losses = {}
        try:
            self.distiller.deliveries.override_data = False
            with torch.no_grad(), self.distiller.deliveries, self.distiller.record("teacher", early_stop=self.teacher_early_stop):
                self.teacher(batched_inputs)

            self.distiller.validate_records("teacher")

            self.distiller.deliveries.override_data = True
            with self.distiller.deliveries, self.distiller.record("student"):
                task_losses = self.student(batched_inputs)

            self.distiller.validate_records("student")
            losses.update(task_losses)

            distill_losses = self.distiller.compute_losses()
            losses.update(distill_losses)
            return losses
        finally:
            self.distiller.clear_records()
