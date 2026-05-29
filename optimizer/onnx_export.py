"""ONNX Runtime export optimized for AMD ROCm GPUs.

Exports PyTorch models to ONNX format and runs inference using
the ROCm execution provider for maximum AMD GPU utilization.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple, Literal
import logging
import os

logger = logging.getLogger(__name__)


class ONNXExporter:
    """Export and optimize PyTorch models as ONNX for AMD ROCm execution.

    Args:
        provider: Execution provider - 'ROCM', 'CPU', or 'CUDA'.
        opset_version: ONNX opset version.
        optimize: Whether to apply ONNX graph optimizations.
    """

    ROCM_PROVIDER = "ROCMExecutionProvider"
    CPU_PROVIDER = "CPUExecutionProvider"
    CUDA_PROVIDER = "CUDAExecutionProvider"

    def __init__(
        self,
        provider: Literal["ROCM", "CPU", "CUDA"] = "ROCM",
        opset_version: int = 17,
        optimize: bool = True,
    ):
        self.provider_map = {
            "ROCM": self.ROCM_PROVIDER,
            "CPU": self.CPU_PROVIDER,
            "CUDA": self.CUDA_PROVIDER,
        }
        self.provider = self.provider_map.get(provider, self.ROCM_PROVIDER)
        self.opset_version = opset_version
        self.optimize = optimize

    def export(
        self,
        model: nn.Module,
        output_path: str,
        input_shape: Optional[Tuple[int, ...]] = None,
        dynamic_axes: Optional[dict] = None,
        input_names: Optional[list] = None,
        output_names: Optional[list] = None,
    ) -> str:
        """Export model to ONNX format.

        Args:
            model: PyTorch model to export.
            output_path: Path to save the ONNX file.
            input_shape: Input tensor shape (batch, channels, height, width).
            dynamic_axes: Dynamic axes specification for variable-size inputs.
            input_names: Names for input tensors.
            output_names: Names for output tensors.

        Returns:
            Path to the exported ONNX file.
        """
        model.eval()
        device = next(model.parameters()).device

        if input_shape is None:
            input_shape = (1, 3, 224, 224)

        dummy_input = torch.randn(input_shape, device=device)

        if input_names is None:
            input_names = ["input"]
        if output_names is None:
            output_names = ["output"]
        if dynamic_axes is None:
            dynamic_axes = {"input": {0: "batch"}, "output": {0: "batch"}}

        logger.info("Exporting model to ONNX format (opset %d)", self.opset_version)
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            opset_version=self.opset_version,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            do_constant_folding=self.optimize,
        )

        file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        logger.info("ONNX model exported: %s (%.2f MB)", output_path, file_size_mb)

        if self.optimize:
            self._optimize_onnx(output_path)

        return output_path

    def _optimize_onnx(self, onnx_path: str) -> None:
        """Apply ONNX graph optimizations."""
        try:
            import onnx
            from onnx import optimizer as onnx_optimizer

            model = onnx.load(onnx_path)
            passes = [
                "eliminate_identity",
                "eliminate_nop_transpose",
                "eliminate_unused_initializer",
                "fuse_consecutive_transposes",
                "fuse_bn_into_conv",
                "fuse_add_bias_into_conv",
            ]
            optimized = onnx_optimizer.optimize(model, passes)
            onnx.save(optimized, onnx_path)
            logger.info("ONNX graph optimizations applied: %s", passes)
        except ImportError:
            logger.warning("onnx package not found, skipping graph optimization")

    def create_inference_session(self, onnx_path: str):
        """Create an ONNX Runtime inference session with ROCm provider.

        Args:
            onnx_path: Path to the ONNX model file.

        Returns:
            ONNX Runtime InferenceSession.
        """
        try:
            import onnxruntime as ort

            available = ort.get_available_providers()
            providers = [self.CPU_PROVIDER]

            if self.provider == self.ROCM_PROVIDER and "ROCMExecutionProvider" in available:
                providers.insert(0, self.ROCM_EXEC_PROVIDER)
                logger.info("Using ROCm execution provider for AMD GPU inference")
            elif self.provider == self.CUDA_PROVIDER and "CUDAExecutionProvider" in available:
                providers.insert(0, self.CUDA_PROVIDER)
            else:
                logger.info("ROCm provider not available, falling back to CPU")

            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_options.intra_op_num_threads = 4

            session = ort.InferenceSession(
                onnx_path,
                sess_options=sess_options,
                providers=providers,
            )

            logger.info("Inference session created with providers: %s", session.get_providers())
            return session

        except ImportError:
            raise ImportError("onnxruntime-gpu is required. Install with: pip install onnxruntime-gpu")

    def benchmark_onnx(
        self, onnx_path: str, input_shape: Tuple[int, ...] = (1, 3, 224, 224), runs: int = 100
    ) -> dict:
        """Benchmark ONNX model inference performance."""
        import time
        import numpy as np

        session = self.create_inference_session(onnx_path)
        input_name = session.get_inputs()[0].name
        dummy_input = np.random.randn(*input_shape).astype(np.float32)

        # Warmup
        for _ in range(10):
            session.run(None, {input_name: dummy_input})

        # Benchmark
        start = time.perf_counter()
        for _ in range(runs):
            session.run(None, {input_name: dummy_input})
        total_time = time.perf_counter() - start

        avg_ms = (total_time / runs) * 1000
        throughput = runs / total_time

        return {
            "avg_latency_ms": avg_ms,
            "throughput_fps": throughput,
            "provider": session.get_providers()[0],
            "input_shape": input_shape,
            "num_runs": runs,
        }
