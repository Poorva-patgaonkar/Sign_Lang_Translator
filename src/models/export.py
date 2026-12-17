"""
ONNX Export and CPU INT8 Quantization Utility.
Exports trained PyTorch models to optimized ONNX format for ultra-low latency CPU inference.
"""
import os
from typing import Tuple, Dict
import numpy as np
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort


def export_to_onnx(
    model: nn.Module,
    output_path: str,
    sequence_length: int = 30,
    feature_dim: int = 126,
    opset_version: int = 17
) -> str:
    """
    Export PyTorch model to ONNX format with dynamic batch dimension.
    """
    model.eval()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    dummy_input = torch.randn(1, sequence_length, feature_dim, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamo=False,
        dynamic_axes={
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"}
        }
    )

    # Verify ONNX model integrity
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    return output_path


def quantize_onnx_model(
    input_onnx_path: str,
    output_quant_path: str
) -> str:
    """
    Apply dynamic INT8 quantization to ONNX model using onnxruntime.quantization.
    """
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        quantize_dynamic(
            input_onnx_path,
            output_quant_path,
            weight_type=QuantType.QInt8
        )
        return output_quant_path
    except Exception as e:
        print(f"Warning: ONNX quantization failed or skipped: {e}")
        return input_onnx_path


def verify_onnx_parity(
    torch_model: nn.Module,
    onnx_path: str,
    sequence_length: int = 30,
    feature_dim: int = 126
) -> float:
    """
    Compare output logits between PyTorch and ONNX Runtime.
    Returns maximum absolute difference.
    """
    torch_model.eval()
    dummy_input = torch.randn(2, sequence_length, feature_dim, dtype=torch.float32)

    with torch.no_grad():
        torch_logits = torch_model(dummy_input).numpy()

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_inputs = {session.get_inputs()[0].name: dummy_input.numpy()}
    onnx_logits = session.run(None, ort_inputs)[0]

    max_diff = float(np.max(np.abs(torch_logits - onnx_logits)))
    return max_diff
