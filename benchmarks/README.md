# Benchmarks

This directory contains before/after performance comparisons for optimized models.

## How to Generate

```bash
python examples/optimize_resnet.py
```

## Metrics Tracked

- **Latency** (ms/inference) - Average time per forward pass
- **Throughput** (FPS) - Inferences per second
- **Model Size** (MB) - Memory footprint
- **Sparsity** (%) - Percentage of zero weights after pruning
- **Compression Ratio** - Teacher vs student parameter count

## Results

Results are saved to `results.json` after running the optimization pipeline.

### Expected Results (AMD MI250 / MI300)

| Model            | Latency (ms) | Size (MB) | Notes                      |
|------------------|--------------|-----------|----------------------------|
| Baseline FP32    | ~8.5         | ~44.6     | ResNet-18 PyTorch          |
| FP16 Quantized   | ~4.2         | ~22.3     | 2x size, ~2x speed        |
| 50% Pruned       | ~6.1         | ~44.6     | Sparse compute savings     |
| Distilled (R18)  | ~8.5         | ~44.6     | Trained from ResNet-50     |
| ONNX + ROCm      | ~5.8         | ~42.1     | Graph-optimized            |
