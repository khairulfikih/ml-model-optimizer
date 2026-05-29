# ML Model Optimizer for AMD GPUs

A comprehensive toolkit for optimizing machine learning models to run efficiently on AMD GPUs using ROCm, ONNX Runtime, and advanced optimization techniques.

## Features

- **Quantization** - INT8 and FP16 quantization with ROCm-aware calibration
- **Pruning** - Structured and unstructured model pruning
- **Knowledge Distillation** - Train smaller student models from larger teachers
- **ONNX Export** - Export models to ONNX format optimized for AMD ROCm
- **Custom ROCm Kernels** - Hand-tuned HIP/ROCm kernels for peak performance
- **Benchmarks** - Before/after performance comparison tools

## Requirements

- AMD GPU with ROCm 5.7+ support
- Python 3.9+
- PyTorch with ROCm backend
- ONNX Runtime with ROCm execution provider

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from optimizer.quantization import Quantizer
from optimizer.pruning import Pruner
from optimizer.onnx_export import ONNXExporter

# Quantize model to INT8
quantizer = Quantizer(precision="int8")
quantized_model = quantizer.quantize(model, calibration_data)

# Prune model
pruner = Pruner(sparsity=0.5)
pruned_model = pruner.prune(quantized_model)

# Export to ONNX for AMD GPUs
exporter = ONNXExporter(provider="ROCM")
exporter.export(pruned_model, "optimized_model.onnx")
```

## Optimization Techniques

### Quantization (INT8/FP16)
Reduces model precision from FP32 to INT8 or FP16, cutting memory usage by 2-4x and improving throughput on AMD CDNA/RDNA architectures.

### Pruning
Removes redundant weights/neurons while preserving accuracy. Supports magnitude-based, gradient-based, and structured pruning strategies.

### Knowledge Distillation
Trains a smaller student model to mimic a larger teacher model, achieving comparable accuracy with fewer parameters.

### ONNX Runtime with ROCm
Exports models to ONNX format and runs inference using AMD's ROCm execution provider for maximum hardware utilization.

### Custom ROCm Kernels
Includes hand-optimized HIP kernels for fused operations common in inference workloads on AMD GPUs.

## Benchmarks

Run the full optimization pipeline and see results:

```bash
python examples/optimize_resnet.py
```

Results are saved to `benchmarks/` with before/after comparisons.

## License

MIT
