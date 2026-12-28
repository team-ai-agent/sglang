"""Decode-size BF16 linears on XPU (BMG / Xe2): ``x @ w.T (+ bias)`` for at most
16 rows through sgl-kernel-xpu's ``bf16_decode_mm_xe20``.

At decode sizes a BF16 linear is a weight stream: one request's 8-token DFLASH
verify block (or two requests' blocks) reads every weight byte once and does
little else. The generic oneDNN GEMM leaves a good part of a B70's bandwidth
unused on these shapes; the decode kernel (a split-K skinny DPAS GEMM with fp32
accumulation and one bf16 rounding of the result) streams the weights close to
it. More rows keep the generic GEMM, so batched decode and prefill are untouched.

``SGLANG_XPU_BF16_DECODE_GEMM=0`` turns the route off.
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.utils import is_xpu

_enabled: Optional[bool] = None


def _route_enabled() -> bool:
    global _enabled
    if _enabled is None:
        _enabled = False
        if is_xpu() and envs.SGLANG_XPU_BF16_DECODE_GEMM.get():
            try:
                import sgl_kernel
            except ImportError:
                return False
            _enabled = hasattr(sgl_kernel, "bf16_decode_linear_supported") and hasattr(
                torch.ops.sgl_kernel, "bf16_decode_mm_xe20"
            )
    return _enabled


def xpu_bf16_decode_linear_applies(
    x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None
) -> bool:
    """Whether ``xpu_bf16_decode_linear`` takes ``F.linear(x, weight, bias)``."""
    if not _route_enabled():
        return False
    if (
        x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or x.device.type != "xpu"
        or weight.dim() != 2
        or x.dim() == 0
        or x.shape[-1] != weight.shape[1]
        or x.numel() == 0
        or not weight.is_contiguous()
        or weight.data_ptr() % 64 != 0
        or (bias is not None and bias.dtype != torch.bfloat16)
    ):
        return False
    from sgl_kernel import bf16_decode_linear_supported

    n, k = weight.shape
    return bf16_decode_linear_supported(x.numel() // k, n, k)


def xpu_bf16_decode_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``F.linear(x, weight, bias)`` on the decode kernel, for operands that
    ``xpu_bf16_decode_linear_applies`` accepts. ``out`` is an optional
    ``[M, N]`` bf16 buffer."""
    from sgl_kernel import bf16_decode_linear

    n, k = weight.shape
    y = bf16_decode_linear(x.reshape(-1, k), weight, bias, out=out)
    return y.view(*x.shape[:-1], n)
