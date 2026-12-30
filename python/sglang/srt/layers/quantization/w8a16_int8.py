# SPDX-License-Identifier: Apache-2.0
"""Online weight-only INT8 (W8A16) for BF16 dense layers, on Intel XPU (Xe2).

Each BF16 ``LinearBase`` weight is quantized once after loading to int8 with one
fp32 scale per output row; the GEMM keeps bf16 activations (see
``hardware_backend/xpu/quantization/int8_w8a16.py``). Enable it for a BF16
checkpoint with ``--quantization w8a16_int8``, or, for a compressed-tensors
checkpoint whose dense layers are BF16, with ``--json-model-override-args
'{"quantization_config": {"linear_int8_config": {"ignored_layers": [...]}}}'``.

Two more weight sets are opt-in: ``"lm_head": true`` quantizes the
``ParallelLMHead`` (a DFLASH draft that borrows the target head then drafts from
the INT8 head too), and ``"hc_mix": true`` the hyper-connection mix projections
of models that build ``GatedResidual`` with their ``quant_config``.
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
    """Online weight-only INT8 for the dense (``LinearBase``) layers on XPU, and
    with ``lm_head`` / ``hc_mix`` for the LM head / hyper-connection mixes.
    ``ignored_layers`` (prefix patterns, as for FP8) keep BF16."""

    def __init__(
        self,
        ignored_layers: Optional[List[str]] = None,
        packed_modules_mapping: Optional[Dict[str, List[str]]] = None,
        lm_head: bool = False,
        hc_mix: bool = False,
    ) -> None:
        super().__init__()
        self.ignored_layers = ignored_layers or []
        self.packed_modules_mapping = packed_modules_mapping or {}
        self.lm_head = bool(lm_head)
        self.hc_mix = bool(hc_mix)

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
        return cls(
            ignored_layers=config.get("ignored_layers"),
            lm_head=config.get("lm_head", False),
            hc_mix=config.get("hc_mix", False),
        )

    def _skipped(self, prefix: str) -> bool:
        return bool(self.ignored_layers) and is_layer_skipped(
            prefix, self.ignored_layers, fused_mapping=self.packed_modules_mapping
        )

    def get_quant_method(
        self, layer: Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.hardware_backend.xpu.quantization import int8_w8a16
        from sglang.srt.layers.hyperconnection import GatedResidual
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

        if isinstance(layer, LinearBase):
            if self._skipped(prefix):
                return UnquantizedLinearMethod()
            return int8_w8a16.XpuInt8W8A16LinearMethod()
        if isinstance(layer, ParallelLMHead):
            # None keeps the embedding default (BF16 head).
            if not self.lm_head or self._skipped(prefix):
                return None
            return int8_w8a16.XpuInt8W8A16LinearMethod()
        if isinstance(layer, GatedResidual):
            if not self.hc_mix or self._skipped(prefix):
                return None
            return int8_w8a16.XpuInt8HcMixMethod()
        return None

    def get_scaled_act_names(self) -> List[str]:
        return []


def get_int8_hc_mix_quant_method(
    quant_config: Optional[QuantizationConfig], layer: Module, prefix: str
) -> Optional[QuantizeMethodBase]:
    """The INT8 mix method for a ``GatedResidual`` when ``quant_config`` is (or
    carries, as a compressed-tensors ``linear_int8_config``) an
    ``Int8W8A16Config`` with ``hc_mix``; else None. Other quant configs are not
    asked about hyper-connections."""
    cfg = quant_config
    if not isinstance(cfg, Int8W8A16Config):
        cfg = getattr(quant_config, "linear_int8_config", None)
    if not isinstance(cfg, Int8W8A16Config):
        return None
    return cfg.get_quant_method(layer, prefix)
