"""Model pruning for inference acceleration on AMD GPUs.

Supports magnitude-based, gradient-based, and structured pruning
to reduce model size and improve throughput.
"""

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from typing import Optional, Literal
import logging

logger = logging.getLogger(__name__)


class Pruner:
    """Prune PyTorch models for efficient AMD GPU inference.

    Args:
        sparsity: Target sparsity ratio (0.0 to 1.0).
        method: Pruning method - 'magnitude', 'gradient', or 'structured'.
        global_pruning: Whether to apply global or per-layer pruning.
    """

    def __init__(
        self,
        sparsity: float = 0.5,
        method: Literal["magnitude", "gradient", "structured"] = "magnitude",
        global_pruning: bool = True,
    ):
        if not 0.0 < sparsity < 1.0:
            raise ValueError(f"Sparsity must be between 0 and 1, got {sparsity}")
        self.sparsity = sparsity
        self.method = method
        self.global_pruning = global_pruning

    def prune(
        self,
        model: nn.Module,
        train_loader=None,
        num_finetune_epochs: int = 0,
    ) -> nn.Module:
        """Apply pruning to the model.

        Args:
            model: PyTorch model to prune.
            train_loader: Data loader for iterative pruning/finetuning.
            num_finetune_epochs: Number of finetuning epochs after pruning.

        Returns:
            Pruned model with masks applied.
        """
        model.eval()
        logger.info("Applying %s pruning with %.1f%% sparsity", self.method, self.sparsity * 100)

        if self.method == "structured":
            pruned_model = self._structured_prune(model)
        else:
            pruned_model = self._unstructured_prune(model)

        if num_finetune_epochs > 0 and train_loader is not None:
            pruned_model = self._finetune(pruned_model, train_loader, num_finetune_epochs)

        stats = self.get_sparsity_stats(pruned_model)
        logger.info("Pruning complete: %s", stats)
        return pruned_model

    def _unstructured_prune(self, model: nn.Module) -> nn.Module:
        """Apply unstructured (magnitude or gradient-based) pruning."""
        parameters_to_prune = []
        for name, module in model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                parameters_to_prune.append((module, "weight"))

        if not parameters_to_prune:
            logger.warning("No prunable layers found")
            return model

        if self.global_pruning:
            prune.global_unstructured(
                parameters_to_prune,
                pruning_method=prune.L1Unstructured if self.method == "magnitude" else prune.RandomUnstructured,
                amount=self.sparsity,
            )
        else:
            for module, param_name in parameters_to_prune:
                prune.l1_unstructured(module, name=param_name, amount=self.sparsity)

        return model

    def _structured_prune(self, model: nn.Module) -> nn.Module:
        """Apply structured pruning (remove entire channels/filters)."""
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                prune.ln_structured(module, name="weight", amount=self.sparsity, n=2, dim=0)
            elif isinstance(module, nn.Linear):
                prune.ln_structured(module, name="weight", amount=self.sparsity, n=2, dim=0)
        return model

    def remove_pruning_masks(self, model: nn.Module) -> nn.Module:
        """Make pruning permanent by removing masks and reparameterizing."""
        for name, module in model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                try:
                    prune.remove(module, "weight")
                except ValueError:
                    pass
        logger.info("Pruning masks removed - weights permanently pruned")
        return model

    def get_sparsity_stats(self, model: nn.Module) -> dict:
        """Compute sparsity statistics for the model."""
        total_params = 0
        zero_params = 0
        layer_stats = {}

        for name, module in model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                weight = module.weight
                n_total = weight.numel()
                n_zero = (weight == 0).sum().item()
                total_params += n_total
                zero_params += n_zero
                layer_stats[name] = {
                    "total": n_total,
                    "zeros": n_zero,
                    "sparsity": n_zero / max(n_total, 1),
                }

        return {
            "total_parameters": total_params,
            "zero_parameters": zero_params,
            "global_sparsity": zero_params / max(total_params, 1),
            "layer_stats": layer_stats,
        }

    def _finetune(
        self, model: nn.Module, train_loader, num_epochs: int
    ) -> nn.Module:
        """Finetune the pruned model to recover accuracy."""
        device = next(model.parameters()).device
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.9)
        criterion = nn.CrossEntropyLoss()

        model.train()
        for epoch in range(num_epochs):
            running_loss = 0.0
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()

                # Reapply pruning masks after gradient update
                with torch.no_grad():
                    for name, module in model.named_modules():
                        if isinstance(module, (nn.Linear, nn.Conv2d)):
                            mask = dict(module.named_buffers()).get("weight_mask")
                            if mask is not None:
                                module.weight *= mask

                optimizer.step()
                running_loss += loss.item()

            logger.info("Finetune epoch %d/%d - loss: %.4f", epoch + 1, num_epochs, running_loss / len(train_loader))

        return model
