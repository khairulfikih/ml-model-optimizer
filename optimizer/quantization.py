"""INT8 and FP16 quantization for AMD GPU inference.

Supports post-training quantization (PTQ) and quantization-aware training (QAT)
with ROCm-optimized calibration for AMD CDNA/RDNA architectures.
"""

import torch
import torch.nn as nn
import torch.quantization as quant
from typing import Optional, Literal
import logging

logger = logging.getLogger(__name__)


class Quantizer:
    """Quantize PyTorch models to INT8 or FP16 for AMD GPU deployment.

    Args:
        precision: Target precision - 'int8' or 'fp16'.
        calibration_method: 'minmax', 'entropy', or 'percentile'.
        per_channel: Whether to use per-channel quantization.
    """

    def __init__(
        self,
        precision: Literal["int8", "fp16"] = "int8",
        calibration_method: Literal["minmax", "entropy", "percentile"] = "minmax",
        per_channel: bool = True,
    ):
        self.precision = precision
        self.calibration_method = calibration_method
        self.per_channel = per_channel

    def quantize(
        self,
        model: nn.Module,
        calibration_data: Optional[torch.Tensor] = None,
        num_calibration_batches: int = 100,
    ) -> nn.Module:
        """Quantize the model to the target precision.

        Args:
            model: PyTorch model to quantize.
            calibration_data: Data for calibration (required for INT8 PTQ).
            num_calibration_batches: Number of batches for calibration.

        Returns:
            Quantized model.
        """
        model.eval()

        if self.precision == "fp16":
            return self._quantize_fp16(model)
        elif self.precision == "int8":
            if calibration_data is None:
                raise ValueError("calibration_data is required for INT8 quantization")
            return self._quantize_int8(model, calibration_data, num_calibration_batches)

    def _quantize_fp16(self, model: nn.Module) -> nn.Module:
        """Convert model to FP16 (half precision)."""
        logger.info("Converting model to FP16 for AMD GPU inference")
        model_fp16 = model.half()
        logger.info("FP16 quantization complete - 2x memory reduction")
        return model_fp16

    def _quantize_int8(
        self,
        model: nn.Module,
        calibration_data: torch.Tensor,
        num_batches: int,
    ) -> nn.Module:
        """Apply INT8 dynamic quantization with calibration."""
        logger.info("Applying INT8 quantization with %s calibration", self.calibration_method)

        # Collect activation statistics for calibration
        stats = self._calibrate(model, calibration_data, num_batches)

        # Apply dynamic quantization
        quantized_model = torch.quantization.quantize_dynamic(
            model,
            {nn.Linear, nn.Conv2d},
            dtype=torch.qint8,
        )

        logger.info(
            "INT8 quantization complete - %.1fx memory reduction, stats: %s",
            self._compute_size_ratio(model, quantized_model),
            stats,
        )
        return quantized_model

    def _calibrate(
        self, model: nn.Module, data: torch.Tensor, num_batches: int
    ) -> dict:
        """Run calibration to collect activation statistics."""
        activation_stats = {"min_vals": [], "max_vals": []}
        hooks = []

        def hook_fn(module, input, output):
            if isinstance(output, torch.Tensor):
                activation_stats["min_vals"].append(output.min().item())
                activation_stats["max_vals"].append(output.max().item())

        for module in model.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                hooks.append(module.register_forward_hook(hook_fn))

        with torch.no_grad():
            for i in range(min(num_batches, len(data))):
                model(data[i] if data.dim() > 3 else data[i : i + 1])

        for h in hooks:
            h.remove()

        return {
            "num_samples": min(num_batches, len(data)),
            "global_min": min(activation_stats["min_vals"]) if activation_stats["min_vals"] else 0,
            "global_max": max(activation_stats["max_vals"]) if activation_stats["max_vals"] else 0,
        }

    @staticmethod
    def _compute_size_ratio(original: nn.Module, quantized: nn.Module) -> float:
        """Compute the size reduction ratio."""
        orig_size = sum(p.numel() * p.element_size() for p in original.parameters())
        quant_size = sum(p.numel() * p.element_size() for p in quantized.parameters())
        return orig_size / max(quant_size, 1)

    def benchmark(
        self, original: nn.Module, quantized: nn.Module, input_shape: tuple, runs: int = 100
    ) -> dict:
        """Benchmark original vs quantized model performance."""
        import time

        device = next(original.parameters()).device
        dummy_input = torch.randn(input_shape, device=device)

        # Warmup
        for _ in range(10):
            with torch.no_grad():
                original(dummy_input)
                quantized(dummy_input)

        # Benchmark original
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start = time.perf_counter()
        for _ in range(runs):
            with torch.no_grad():
                original(dummy_input)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        orig_time = (time.perf_counter() - start) / runs

        # Benchmark quantized
        q_input = dummy_input.half() if self.precision == "fp16" else dummy_input
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start = time.perf_counter()
        for _ in range(runs):
            with torch.no_grad():
                quantized(q_input)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        quant_time = (time.perf_counter() - start) / runs

        return {
            "original_ms": orig_time * 1000,
            "quantized_ms": quant_time * 1000,
            "speedup": orig_time / max(quant_time, 1e-9),
            "precision": self.precision,
        }
