#!/usr/bin/env python3
"""Full optimization pipeline example for ResNet on AMD GPUs.

Demonstrates quantization, pruning, distillation, ONNX export,
and benchmarking using the ml-model-optimizer toolkit.

Usage:
    python examples/optimize_resnet.py
"""

import sys
import os
import json
import time
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader

from optimizer.quantization import Quantizer
from optimizer.pruning import Pruner
from optimizer.distillation import Distiller
from optimizer.onnx_export import ONNXExporter
from optimizer.rocm_kernels import FusedConvBnRelu, get_optimal_kernel_config, profile_memory

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

BENCHMARKS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks")
os.makedirs(BENCHMARKS_DIR, exist_ok=True)


def load_model(name: str = "resnet18", pretrained: bool = True) -> nn.Module:
    """Load a pretrained model."""
    logger.info("Loading pretrained %s", name)
    model_fn = getattr(models, name)
    model = model_fn(pretrained=pretrained)
    model.eval()
    return model


def create_dummy_calibration_data(num_samples: int = 64, batch_size: int = 8) -> list:
    """Create dummy calibration data."""
    data = [torch.randn(batch_size, 3, 224, 224) for _ in range(num_samples // batch_size)]
    return data


def benchmark_inference(model: nn.Module, input_shape: tuple = (1, 3, 224, 224), runs: int = 50) -> dict:
    """Benchmark model inference latency."""
    model.eval()
    device = next(model.parameters()).device
    dummy_input = torch.randn(input_shape, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(10):
            model(dummy_input)

    # Benchmark
    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(runs):
            model(dummy_input)

    if device.type == "cuda":
        torch.cuda.synchronize()

    total_time = time.perf_counter() - start

    # Model size
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    model_size_mb = (param_size + buffer_size) / (1024 ** 2)

    return {
        "avg_latency_ms": (total_time / runs) * 1000,
        "throughput_fps": runs / total_time,
        "model_size_mb": model_size_mb,
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "input_shape": list(input_shape),
    }


def step_1_baseline(model: nn.Module) -> dict:
    """Step 1: Benchmark the baseline model."""
    logger.info("=" * 60)
    logger.info("STEP 1: Baseline Benchmark")
    logger.info("=" * 60)

    stats = benchmark_inference(model)
    memory = profile_memory(model)

    logger.info("Baseline: %.2f ms/inference, %.1f FPS, %.2f MB",
                stats["avg_latency_ms"], stats["throughput_fps"], stats["model_size_mb"])
    logger.info("Memory: %s", memory)

    return {"baseline": stats, "memory": memory}


def step_2_quantize(model: nn.Module) -> tuple:
    """Step 2: Quantize the model to FP16."""
    logger.info("=" * 60)
    logger.info("STEP 2: FP16 Quantization")
    logger.info("=" * 60)

    quantizer = Quantizer(precision="fp16")
    quantized = quantizer.quantize(model)
    stats = benchmark_inference(quantized)

    logger.info("FP16 Quantized: %.2f ms/inference, %.1f FPS, %.2f MB",
                stats["avg_latency_ms"], stats["throughput_fps"], stats["model_size_mb"])

    return quantized, stats


def step_3_prune(model: nn.Module) -> tuple:
    """Step 3: Prune the model."""
    logger.info("=" * 60)
    logger.info("STEP 3: Magnitude Pruning (50%% sparsity)")
    logger.info("=" * 60)

    pruner = Pruner(sparsity=0.5, method="magnitude", global_pruning=True)
    pruned = pruner.prune(model)
    stats = benchmark_inference(pruned)
    sparsity_stats = pruner.get_sparsity_stats(pruned)

    logger.info("Pruned: %.2f ms/inference, %.1f FPS, %.2f MB",
                stats["avg_latency_ms"], stats["throughput_fps"], stats["model_size_mb"])
    logger.info("Sparsity: %.1f%% global", sparsity_stats["global_sparsity"] * 100)

    return pruned, {**stats, "sparsity_stats": sparsity_stats}


def step_4_distill() -> tuple:
    """Step 4: Knowledge distillation (teacher -> student)."""
    logger.info("=" * 60)
    logger.info("STEP 4: Knowledge Distillation (ResNet50 -> ResNet18)")
    logger.info("=" * 60)

    teacher = models.resnet50(pretrained=True)
    student = models.resnet18(pretrained=False)

    distiller = Distiller(teacher=teacher, student=student, temperature=4.0, alpha=0.5)
    compression = distiller.get_compression_ratio()

    logger.info("Compression ratio: %.1fx", compression["compression_ratio"])
    logger.info("Parameter reduction: %.1f%%", compression["parameter_reduction_pct"])

    stats = benchmark_inference(student)
    logger.info("Student: %.2f ms/inference, %.1f FPS, %.2f MB",
                stats["avg_latency_ms"], stats["throughput_fps"], stats["model_size_mb"])

    return student, {**stats, "compression": compression}


def step_5_export_onnx(model: nn.Module) -> tuple:
    """Step 5: Export to ONNX for ROCm."""
    logger.info("=" * 60)
    logger.info("STEP 5: ONNX Export for AMD ROCm")
    logger.info("=" * 60)

    onnx_path = os.path.join(BENCHMARKS_DIR, "resnet18_optimized.onnx")
    exporter = ONNXExporter(provider="ROCM", opset_version=17, optimize=True)
    exporter.export(model, onnx_path, input_shape=(1, 3, 224, 224))

    file_size = os.path.getsize(onnx_path) / (1024 ** 2)
    logger.info("ONNX model saved: %s (%.2f MB)", onnx_path, file_size)

    return onnx_path, {"onnx_path": onnx_path, "onnx_size_mb": file_size}


def save_results(results: dict):
    """Save benchmark results to JSON."""
    output_path = os.path.join(BENCHMARKS_DIR, "results.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Results saved to %s", output_path)


def main():
    """Run the full optimization pipeline."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Running optimization pipeline on %s", device)

    # Detect GPU
    config = get_optimal_kernel_config()
    logger.info("GPU kernel config: arch=%s, block_size=%d", config.arch, config.block_size)

    results = {"device": device, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    # Step 1: Baseline
    model = load_model("resnet18").to(device)
    results["step1_baseline"] = step_1_baseline(model)

    # Step 2: Quantization
    quantized_model, quant_stats = step_2_quantize(model)
    results["step2_quantization"] = quant_stats

    # Step 3: Pruning
    pruned_model, prune_stats = step_3_prune(quantized_model)
    results["step3_pruning"] = prune_stats

    # Step 4: Knowledge Distillation
    student_model, distill_stats = step_4_distill()
    results["step4_distillation"] = distill_stats

    # Step 5: ONNX Export
    onnx_path, onnx_stats = step_5_export_onnx(model)
    results["step5_onnx_export"] = onnx_stats

    # Summary
    logger.info("=" * 60)
    logger.info("OPTIMIZATION SUMMARY")
    logger.info("=" * 60)

    baseline = results["step1_baseline"]["baseline"]
    best = min(
        [
            ("FP16 Quantized", results["step2_quantization"]),
            ("Pruned", results["step3_pruning"]),
            ("Distilled Student", results["step4_distillation"]),
        ],
        key=lambda x: x[1]["avg_latency_ms"],
    )

    logger.info("Baseline:       %.2f ms, %.2f MB", baseline["avg_latency_ms"], baseline["model_size_mb"])
    logger.info("Best optimized: %s - %.2f ms, %.2f MB", best[0], best[1]["avg_latency_ms"], best[1]["model_size_mb"])
    logger.info("Speedup:        %.2fx", baseline["avg_latency_ms"] / max(best[1]["avg_latency_ms"], 0.01))
    logger.info("Size reduction: %.2fx", baseline["model_size_mb"] / max(best[1]["model_size_mb"], 0.01))

    save_results(results)
    logger.info("Full results saved to benchmarks/results.json")


if __name__ == "__main__":
    main()
