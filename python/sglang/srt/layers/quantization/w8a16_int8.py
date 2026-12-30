# SPDX-License-Identifier: Apache-2.0
"""Online weight-only INT8 (W8A16) for BF16 dense layers, on Intel XPU (Xe2).

Each BF16 ``LinearBase`` weight is quantized once after loading to int8 with one
fp32 scale per output row; the GEMM keeps bf16 activations (see
``hardware_backend/xpu/quantization/int8_w8a16.py``). Enable it for a BF16
checkpoint with ``--quantization w8a16_int8``, or, for a compressed-tensors
checkpoint whose dense layers are BF16, with ``--json-model-override-args
'{"quantization_config": {"linear_int8_config": {"ignored_layers": [...]}}}'``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
from torch.nn import Module

from sglang.srt.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.quantization.utils import is_layer_skipped


class Int8W8A16Config(QuantizationConfig):
    """Online weight-only INT8 for the dense (``LinearBase``) layers on XPU.
    ``ignored_layers`` (prefix patterns, as for FP8) keep BF16."""

    def __init__(
        self,
        ignored_layers: Optional[List[str]] = None,
        packed_modules_mapping: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        super().__init__()
        self.ignored_layers = ignored_layers or []
        self.packed_modules_mapping = packed_modules_mapping or {}

    @classmethod
    def get_name(cls) -> str:
        return "w8a16_int8"

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @staticmethod
    def get_config_filenames() -> List[str]:
        return []

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> Int8W8A16Config:
        return cls(ignored_layers=config.get("ignored_layers"))

    def get_quant_method(
        self, layer: Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase

        if not isinstance(layer, LinearBase):
            return None
        if self.ignored_layers and is_layer_skipped(
            prefix, self.ignored_layers, fused_mapping=self.packed_modules_mapping
        ):
            return UnquantizedLinearMethod()
        from sglang.srt.hardware_backend.xpu.quantization.int8_w8a16 import (
            XpuInt8W8A16LinearMethod,
        )

        return XpuInt8W8A16LinearMethod()

    def get_scaled_act_names(self) -> List[str]:
        return []
