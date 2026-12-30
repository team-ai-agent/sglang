# SPDX-License-Identifier: Apache-2.0
"""Online weight-only INT8 (W8A16) for BF16 dense layers on Intel XPU (Xe2).

The INT8 counterpart of the online FP8 W8A16 path (``fp8_w8a16.py``): each BF16
weight is quantized once after loading, symmetrically to int8 with one fp32
scale per output row, and ``sgl_kernel.int8_linear`` runs the GEMM with bf16
activations (the int8 values widen to bf16 exactly in registers). Decode reads
half the weight bytes of BF16. Layers the kernel does not take keep their BF16
weights and the unquantized path.

``Int8W8A16Config`` (``--quantization w8a16_int8``, or a compressed-tensors
``linear_int8_config``) selects it for the dense layers, and optionally for the
target ``lm_head`` (``XpuInt8W8A16LinearMethod`` as its quant method) and the
hyper-connection mix projections (``XpuInt8HcMixMethod``).
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl
from torch.nn import Module, Parameter

from sglang.srt.layers.quantization.base_config import QuantizeMethodBase
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod


def _int8_linear_supported(n: int, k: int) -> bool:
    try:
        from sgl_kernel import int8_linear_supported
    except ImportError:
        # An sgl-kernel-xpu release without int8_linear.
        return False
    return int8_linear_supported(n, k)


@torch.no_grad()
def quantize_int8_per_row(weight: torch.Tensor, *, chunk_rows: int = 8192):
    """Symmetric round-to-nearest int8 with one fp32 scale per row:
    ``weight ~= q * scale[:, None]``, ``q`` in [-127, 127]. An all-zero row
    keeps scale 1 (and q 0). Rows go through fp32 ``chunk_rows`` at a time, so
    an LM head never needs a full fp32 copy."""
    rows, cols = weight.shape
    q = torch.empty((rows, cols), dtype=torch.int8, device=weight.device)
    scale = torch.empty((rows,), dtype=torch.float32, device=weight.device)
    for start in range(0, rows, chunk_rows):
        w = weight[start : start + chunk_rows].float()
        amax = w.abs().amax(dim=1)
        s = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
        q[start : start + chunk_rows] = torch.round(w / s[:, None]).clamp_(-127, 127)
        scale[start : start + chunk_rows] = s
    return q, scale


def _release_cached_blocks(device: torch.device) -> None:
    """Return the BF16 blocks a quantized weight just freed to the device. Left
    in the caching allocator as separate segments, they would still count as
    free when the KV pool is sized but could not serve larger activations."""
    if device.type == "xpu":
        torch.xpu.empty_cache()


@triton.jit
def _dequantize_rows_kernel(q_ptr, s_ptr, out_ptr, K, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < K
    q = tl.load(q_ptr + row * K + offs, mask=mask, other=0).to(tl.float32)
    w = q * tl.load(s_ptr + row)
    tl.store(out_ptr + row * K + offs, w.to(out_ptr.dtype.element_ty), mask=mask)


def dequantize_int8_per_row(
    q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """``quantize_int8_per_row``'s inverse, rounded to ``dtype``: a contiguous
    [N, K] int8 matrix and its fp32 [N] scales -> [N, K] ``q * scale[:, None]``."""
    rows, cols = q.shape
    out = torch.empty((rows, cols), dtype=dtype, device=q.device)
    if q.numel() == 0:
        return out
    block = min(4096, triton.next_power_of_2(cols))
    _dequantize_rows_kernel[(rows, triton.cdiv(cols, block))](
        q, scale, out, cols, BLOCK=block, num_warps=4
    )
    return out


class XpuInt8W8A16LinearMethod(UnquantizedLinearMethod):
    """BF16 weights loaded as usual, then INT8 W8A16 on Xe2 where the kernel
    takes the shape; any other layer runs as ``UnquantizedLinearMethod``."""

    def process_weights_after_loading(self, layer: Module) -> None:
        weight = layer.weight.data
        if getattr(layer, "xpu_int8_w8a16", False) and weight.dtype == torch.int8:
            return  # Already quantized.
        layer.xpu_int8_w8a16 = (
            weight.dtype == torch.bfloat16
            and weight.dim() == 2
            and _int8_linear_supported(*weight.shape)
        )
        if not layer.xpu_int8_w8a16:
            super().process_weights_after_loading(layer)
            return
        q, scale = quantize_int8_per_row(weight)
        del weight
        layer.weight = Parameter(q, requires_grad=False)
        layer.weight_scale = Parameter(scale, requires_grad=False)
        _release_cached_blocks(q.device)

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


def _quantize_linear_weight_(linear: Module) -> None:
    """Replace a BF16 ``nn.Linear`` weight with its int8 rows in place and add
    their fp32 scales as ``weight_scale``."""
    q, scale = quantize_int8_per_row(linear.weight.data)
    linear.weight = Parameter(q, requires_grad=False)
    linear.weight_scale = Parameter(scale, requires_grad=False)


def int8_hc_mix_weights_supported(
    w_down: torch.Tensor, w_up: torch.Tensor, hc_count: int, hidden_size: int
) -> bool:
    """Mix weights the INT8 hyper-connection kernels take (see ``hc_mix_xpu``)."""
    lowrank = w_down.shape[0]
    k = hc_count * hidden_size
    return (
        w_down.dtype == torch.bfloat16
        and w_up.dtype == torch.bfloat16
        and w_down.is_xpu
        and tuple(w_down.shape) == (lowrank, k)
        and tuple(w_up.shape) == (k, lowrank)
        and lowrank % 256 == 0
        and hidden_size % 64 == 0
        and k % (8 * 128) == 0
    )


class XpuInt8HcMixMethod(QuantizeMethodBase):
    """Online weight-only INT8 for a ``GatedResidual``'s mix projections
    (``input_mix_weight_down`` / ``input_mix_weight_up``), one fp32 scale per
    output row. ``GatedResidual.mix`` then runs ``hc_mix_xpu`` on the INT8
    weights at decode row counts and the BF16 prefill mix on dequantized copies
    past them. The ``block_inject`` projection and the norms stay BF16."""

    def create_weights(self, layer: Module, *weight_args, **extra_weight_attrs):
        # GatedResidual creates its own nn.Linear weights.
        pass

    def apply(self, layer: Module, *args, **kwargs) -> torch.Tensor:
        raise NotImplementedError("GatedResidual.mix applies the INT8 mix weights.")

    def process_weights_after_loading(self, layer: Module) -> None:
        down = getattr(layer, "input_mix_weight_down", None)
        up = getattr(layer, "input_mix_weight_up", None)
        if getattr(layer, "xpu_int8_mix", False) and down.weight.dtype == torch.int8:
            return  # Already quantized.
        layer.xpu_int8_mix = (
            down is not None
            and up is not None
            and int8_hc_mix_weights_supported(
                down.weight, up.weight, layer.hc_count, layer.hidden_size
            )
        )
        if layer.xpu_int8_mix:
            _quantize_linear_weight_(down)
            _quantize_linear_weight_(up)
            _release_cached_blocks(down.weight.device)
