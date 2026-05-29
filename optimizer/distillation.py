"""Knowledge distillation for training smaller models on AMD GPUs.

Trains a compact student model to replicate the behavior of a larger
teacher model using soft label supervision and feature matching.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Callable
import logging

logger = logging.getLogger(__name__)


class Distiller:
    """Knowledge distillation trainer for AMD GPU inference optimization.

    Args:
        teacher: Large teacher model.
        student: Small student model to train.
        temperature: Softmax temperature for softening distributions.
        alpha: Weight between hard label loss and distillation loss.
        loss_fn: Custom distillation loss function.
    """

    def __init__(
        self,
        teacher: nn.Module,
        student: nn.Module,
        temperature: float = 4.0,
        alpha: float = 0.5,
        loss_fn: Optional[Callable] = None,
    ):
        self.teacher = teacher.eval()
        self.student = student
        self.temperature = temperature
        self.alpha = alpha
        self.loss_fn = loss_fn or self.kl_divergence_loss

    @staticmethod
    def kl_divergence_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float = 4.0) -> torch.Tensor:
        """KL divergence loss between softened distributions."""
        soft_student = F.log_softmax(student_logits / temperature, dim=-1)
        soft_teacher = F.softmax(teacher_logits / temperature, dim=-1)
        return F.kl_div(soft_student, soft_teacher, reduction="batchmean") * (temperature ** 2)

    def distillation_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Combined distillation + hard label loss."""
        soft_loss = self.loss_fn(student_logits, teacher_logits, self.temperature)
        hard_loss = F.cross_entropy(student_logits, labels)
        return self.alpha * soft_loss + (1 - self.alpha) * hard_loss

    def train(
        self,
        train_loader,
        val_loader=None,
        num_epochs: int = 20,
        learning_rate: float = 1e-3,
        device: str = "cuda",
    ) -> dict:
        """Train the student model using knowledge distillation.

        Args:
            train_loader: Training data loader.
            val_loader: Validation data loader.
            num_epochs: Number of training epochs.
            learning_rate: Learning rate.
            device: Device for training.

        Returns:
            Training history dict with losses and metrics.
        """
        self.teacher = self.teacher.to(device)
        self.student = self.student.to(device)

        optimizer = torch.optim.Adam(self.student.parameters(), lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

        history = {"train_loss": [], "val_acc": []}

        for epoch in range(num_epochs):
            self.student.train()
            running_loss = 0.0

            for batch_idx, (inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(device), targets.to(device)

                # Forward pass through teacher (no gradients needed)
                with torch.no_grad():
                    teacher_logits = self.teacher(inputs)

                # Forward pass through student
                student_logits = self.student(inputs)

                # Compute combined loss
                loss = self.distillation_loss(student_logits, teacher_logits, targets)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                running_loss += loss.item()

            scheduler.step()
            avg_loss = running_loss / max(len(train_loader), 1)
            history["train_loss"].append(avg_loss)

            # Validation
            val_acc = 0.0
            if val_loader is not None:
                val_acc = self._evaluate(val_loader, device)
                history["val_acc"].append(val_acc)

            logger.info(
                "Epoch %d/%d - loss: %.4f, val_acc: %.2f%%",
                epoch + 1, num_epochs, avg_loss, val_acc * 100,
            )

        logger.info("Distillation training complete")
        return history

    def _evaluate(self, data_loader, device: str) -> float:
        """Evaluate student model accuracy."""
        self.student.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for inputs, targets in data_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = self.student(inputs)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

        return correct / max(total, 1)

    def get_compression_ratio(self) -> dict:
        """Compute the compression ratio between teacher and student."""
        teacher_params = sum(p.numel() for p in self.teacher.parameters())
        student_params = sum(p.numel() for p in self.student.parameters())

        return {
            "teacher_parameters": teacher_params,
            "student_parameters": student_params,
            "compression_ratio": teacher_params / max(student_params, 1),
            "parameter_reduction_pct": (1 - student_params / max(teacher_params, 1)) * 100,
        }
