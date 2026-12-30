# SPDX-License-Identifier: Apache-2.0
"""Online weight-only INT8 (W8A16) for BF16 dense layers on Intel XPU (Xe2).

The INT8 counterpart of the online FP8 W8A16 path (``fp8_w8a16.py``): each BF16
weight is quantized once after loading, symmetrically to int8 with one fp32
scale per output row, and ``sgl_kernel.int8_linear`` runs the GEMM with bf16
activations (the int8 values widen to bf16 exactly in registers). Decode reads
half the weight bytes of BF16. Layers the kernel does not take keep their BF16
weights and the unquantized path.

``Int8W8A16Config`` (``--quantization w8a16_int8``, or a compressed-tensors
``linear_int8_config``) selects it for the dense layers.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch.nn import Module, Parameter

from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod


def _int8_linear_supported(n: int, k: int) -> bool:
    try:
        from sgl_kernel import int8_linear_supported
    except ImportError:
        # An sgl-kernel-xpu release without int8_linear.
        return False
    return int8_linear_supported(n, k)


def quantize_int8_per_row(weight: torch.Tensor):
    """Symmetric round-to-nearest int8 with one fp32 scale per row:
    ``weight ~= q * scale[:, None]``, ``q`` in [-127, 127]. An all-zero row
    keeps scale 1 (and q 0)."""
    w = weight.float()
    amax = w.abs().amax(dim=1)
    scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
    q = torch.round(w / scale[:, None]).clamp_(-127, 127).to(torch.int8)
    return q.contiguous(), scale.contiguous()


class XpuInt8W8A16LinearMethod(UnquantizedLinearMethod):
    """BF16 weights loaded as usual, then INT8 W8A16 on Xe2 where the kernel
    takes the shape; any other layer runs as ``UnquantizedLinearMethod``."""

    def process_weights_after_loading(self, layer: Module) -> None:
        weight = layer.weight.data
        layer.xpu_int8_w8a16 = (
            weight.dtype == torch.bfloat16
            and weight.dim() == 2
            and _int8_linear_supported(*weight.shape)
        )
        if not layer.xpu_int8_w8a16:
            super().process_weights_after_loading(layer)
            return
        q, scale = quantize_int8_per_row(weight)
        layer.weight = Parameter(q, requires_grad=False)
        layer.weight_scale = Parameter(scale, requires_grad=False)

    def apply(
        self,
        layer: Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not getattr(layer, "xpu_int8_w8a16", False):
            return super().apply(layer, x, bias)
        from sgl_kernel import int8_linear

        output = int8_linear(
            x.reshape(-1, x.shape[-1]), layer.weight, layer.weight_scale, bias=bias
        )
        return output.view(*x.shape[:-1], output.shape[-1])
