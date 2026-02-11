"""
DeepSeek-V3 Inference Module

This module provides the core inference functionality for DeepSeek-V3 model,
including model architecture, conversion utilities, and generation capabilities.
"""

__version__ = "1.0.0"

from .model import ModelArgs, Transformer
from .kernel import act_quant, weight_dequant, fp8_gemm

__all__ = [
    "ModelArgs",
    "Transformer",
    "act_quant",
    "weight_dequant",
    "fp8_gemm",
    "__version__",
]
