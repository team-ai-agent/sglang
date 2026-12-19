# SPDX-License-Identifier: Apache-2.0
"""fractional_q4 dense linear on Intel Xeon (AMX) via the DA8W4 int4 GEMM."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.layers.amx_utils import CPUQuantAlgo
from sglang.srt.layers.quantization.fractional_q4 import FractionalQ4Weight
from sglang.srt.layers.quantization.utils import replace_parameter

__all__ = ["FractionalQ4IntelAMXLinearKernel"]

# AutoAWQ stores output column AWQ_PACK_ORDER[i] in nibble i of each int32.
_AWQ_PACK_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)


def _pack_awq_int32(codes: torch.Tensor) -> torch.Tensor:
    """``[rows, cols]`` uint4 codes -> AutoAWQ ``[rows, cols // 8]`` int32."""
    rows, cols = codes.shape
    interleaved = codes.view(rows, cols // 8, 8)[..., list(_AWQ_PACK_ORDER)]
    # Byte j of a little-endian int32 holds nibbles 2j (low) and 2j + 1 (high).
    packed_bytes = interleaved[..., 0::2] | (interleaved[..., 1::2] << 4)
    return packed_bytes.contiguous().view(torch.int32).view(rows, cols // 8)


class FractionalQ4IntelAMXLinearKernel:
    """W4A8: per-token int8 activations (the checkpoint's QAT recipe) against
    the integer-zero-point part, plus the fp32 fractional residual."""

    def __init__(self, group_size: int):
        self.group_size = group_size

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = FractionalQ4Weight.from_packed(
            layer.weight_packed.data,
            layer.weight_scale.data,
            layer.weight_offset.data,
        )
        qweight, qzeros, scales = torch.ops.sgl_kernel.convert_weight_packed_scale_zp(
            _pack_awq_int32(weight.codes.t().contiguous()),
            _pack_awq_int32(weight.zero.to(torch.uint8).t().contiguous()),
            # fp32 keeps the fp16 checkpoint scales exact through the repack.
            weight.scale.t().contiguous(),
            CPUQuantAlgo.AWQ,
            False,
        )
        replace_parameter(layer, "weight_packed", qweight)
        replace_parameter(layer, "weight_scale", scales)
        del layer.weight_offset
        layer.register_parameter(
            "weight_zero_point", torch.nn.Parameter(qzeros, requires_grad=False)
        )
        layer.register_parameter(
            "residual_scale_t",
            torch.nn.Parameter(
                weight.residual_scale.t().contiguous(), requires_grad=False
            ),
        )
        layer.use_intel_amx_backend = True

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = torch.ops.sgl_kernel.int4_scaled_mm_cpu(
            x,
            layer.weight_packed,
            layer.weight_zero_point,
            layer.weight_scale,
            None,
        )
        m, k = x.shape
        group_sums = x.reshape(m, k // self.group_size, self.group_size).sum(
            dim=-1, dtype=torch.float32
        )
        out = torch.addmm(out.float(), group_sums, layer.residual_scale_t).to(out.dtype)
        if bias is not None:
            out = out + bias
        return out
