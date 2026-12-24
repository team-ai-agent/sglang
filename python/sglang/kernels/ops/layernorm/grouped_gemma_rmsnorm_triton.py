"""Triton grouped Gemma RMSNorm for devices without the CUDA JIT kernel (XPU).

``out = x * rsqrt(mean(x^2) + eps) * (1 + weight)`` with the variance taken
over each group of ``group_size`` contiguous elements, in fp32 with a single
rounding back to the input dtype -- the computation of the
``GroupedGemmaRMSNorm`` torch fallback in one kernel instead of six.
"""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_gemma_rmsnorm_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    x_row_stride,
    out_row_stride,
    eps,
    GROUP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * GROUP + tl.arange(0, GROUP)
    x = tl.load(x_ptr + row * x_row_stride + offs).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / GROUP + eps)
    w = tl.load(weight_ptr + offs).to(tl.float32)
    y = x * inv_rms * (1.0 + w)
    tl.store(out_ptr + row * out_row_stride + offs, y.to(out_ptr.dtype.element_ty))


def grouped_gemma_rmsnorm_triton_supported(
    x: torch.Tensor, weight: torch.Tensor, group_size: int
) -> bool:
    hidden_size = x.shape[-1]
    return (
        x.dtype in (torch.bfloat16, torch.float16)
        and x.ndim >= 1
        and x.stride(-1) == 1
        and weight.is_contiguous()
        and weight.numel() == hidden_size
        and 64 <= group_size <= 16384
        and group_size & (group_size - 1) == 0
        and hidden_size % group_size == 0
    )


def grouped_gemma_rmsnorm_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Grouped Gemma RMSNorm over the last dimension (``group_size`` a power
    of two dividing it). Rows may be strided; the last dimension must be
    contiguous."""
    hidden_size = x.shape[-1]
    x2 = x.reshape(-1, hidden_size)
    out2 = (
        torch.empty(x2.shape, dtype=x.dtype, device=x.device)
        if out is None
        else out.view(-1, hidden_size)
    )
    rows = x2.shape[0]
    if rows:
        _grouped_gemma_rmsnorm_kernel[(rows, hidden_size // group_size)](
            x2,
            weight,
            out2,
            x2.stride(0),
            out2.stride(0),
            eps,
            GROUP=group_size,
            num_warps=8 if group_size >= 2048 else 4,
        )
    return out2.view(x.shape)
