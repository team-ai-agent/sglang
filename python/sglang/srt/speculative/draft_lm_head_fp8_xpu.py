"""A draft-private FP8 W8A16 copy of the lm_head for MTP and DFLASH drafts on
Intel XPU.

On BMG (Xe2) a decode-sized lm_head GEMM is bound by reading the BF16 weight;
``sgl_kernel.fp8_linear`` reads half the bytes and dequantizes in registers.
The draft reads the full lm_head once per draft step. The target keeps its own
BF16 head for verification, so only the acceptance length can change.
"""

from __future__ import annotations

import copy
import logging
from typing import TYPE_CHECKING, Optional

import torch
from torch import nn

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.base_config import QuantizeMethodBase
from sglang.srt.speculative.draft_lm_head_nvfp4 import (
    DERIVED_WEIGHT_COPY,
    derived_weights_region,
)

if TYPE_CHECKING:
    from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

logger = logging.getLogger(__name__)

_E4M3_MAX = torch.finfo(torch.float8_e4m3fn).max
_PARAMS = ("weight", "weight_scale")
# Rows up to which fp8_linear beats oneDNN's BF16 GEMM for a 2048-wide head of
# 124K-248K rows on a B70; its next kernel tier is slower than BF16.
XPU_FP8_DRAFT_HEAD_MAX_ROWS = 64


def xpu_fp8_draft_lm_head_applies(head: nn.Module) -> bool:
    """A BF16 ParallelLMHead on an XPU whose shard ``fp8_linear`` takes, unless disabled."""
    from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

    if (
        envs.SGLANG_DISABLE_XPU_DRAFT_LM_HEAD_FP8.get()
        or not isinstance(head, ParallelLMHead)
        or head.weight.dtype != torch.bfloat16
        or head.weight.device.type != "xpu"
    ):
        return False
    try:
        from sgl_kernel import fp8_linear_supported
    except ImportError:
        # An sgl-kernel-xpu release without fp8_linear.
        return False
    return fp8_linear_supported(*head.weight.shape)


@torch.no_grad()
def quantize_fp8_per_row(
    weight: torch.Tensor, *, chunk_rows: int = 8192
) -> tuple[torch.Tensor, torch.Tensor]:
    """[N, K] float weight -> (contiguous e4m3 [N, K], fp32 per-row scales [N])."""
    rows, cols = weight.shape
    qweight = torch.empty(rows, cols, dtype=torch.float8_e4m3fn, device=weight.device)
    scale = torch.empty(rows, dtype=torch.float32, device=weight.device)
    for start in range(0, rows, chunk_rows):
        w = weight[start : start + chunk_rows].float()
        s = w.abs().amax(dim=1) / _E4M3_MAX
        # An all-zero row keeps a unit scale and quantizes to zeros.
        s = torch.where(s > 0, s, torch.ones_like(s))
        qweight[start : start + chunk_rows] = (
            (w / s[:, None]).clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn)
        )
        scale[start : start + chunk_rows] = s
    return qweight, scale


class XpuFp8DraftLmHeadMethod(QuantizeMethodBase):
    """Runs the FP8 draft copy; the inherited load hooks are no-ops, since a
    weight reload's post-processing must not re-quantize it. A head built with
    ``bf16_fallback_rows`` runs larger batches on its shared BF16 source."""

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from sgl_kernel import fp8_linear

        x_2d = x.reshape(-1, x.shape[-1])
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        fallback_rows = getattr(layer, "bf16_fallback_rows", None)
        if fallback_rows is not None and x_2d.shape[0] > fallback_rows:
            output = torch.matmul(x_2d, layer.bf16_fallback_weight.T)
            if bias is not None:
                output = output + bias
            return output.view(*x.shape[:-1], output.shape[-1])
        output = fp8_linear(
            x_2d.contiguous(), layer.weight, layer.weight_scale, bias=bias
        )
        return output.view(*x.shape[:-1], output.shape[-1])


def make_xpu_fp8_draft_lm_head(
    source: nn.Module,
    *,
    memory_saver_adapter: Optional[TorchMemorySaverAdapter] = None,
    bf16_fallback_rows: Optional[int] = None,
) -> nn.Module:
    """A copy of `source` (a BF16 ParallelLMHead) whose GEMM runs FP8 W8A16.

    With ``bf16_fallback_rows`` the copy keeps a reference to the source's BF16
    weight (for a head shared with the target, no extra memory) and runs inputs
    of more rows through it."""
    weight = source.weight.data
    head = copy.copy(source)
    # Fresh registries so the copy never writes into the (possibly shared) source.
    head._parameters = {}
    head._buffers = dict(source._buffers)
    head._modules = {}
    # The target's quant config does not describe this FP8 copy.
    head.quant_config = None
    with derived_weights_region(memory_saver_adapter):
        qweight, scale = quantize_fp8_per_row(weight)
    head.weight = nn.Parameter(qweight, requires_grad=False)
    head.weight_scale = nn.Parameter(scale, requires_grad=False)
    for name in _PARAMS:
        setattr(getattr(head, name), DERIVED_WEIGHT_COPY, True)
    head.params_dtype = weight.dtype
    head.output_size_per_partition, head.input_size_per_partition = weight.shape
    head.quant_method = XpuFp8DraftLmHeadMethod()
    if bf16_fallback_rows is not None:
        head.bf16_fallback_rows = int(bf16_fallback_rows)
        head.bf16_fallback_weight = weight
    logger.info(
        "Draft lm_head quantized to FP8 (W8A16) for the draft: %s rows, "
        "%.2f GB -> %.2f GB.",
        weight.shape[0],
        weight.numel() * weight.element_size() / 1e9,
        (qweight.numel() + scale.numel() * scale.element_size()) / 1e9,
    )
    return head


@torch.no_grad()
def refresh_xpu_fp8_draft_lm_head(head: nn.Module, weight: torch.Tensor) -> None:
    """Re-quantize `weight` into `head`'s buffers in place; captured graphs keep their pointers."""
    if tuple(weight.shape) != tuple(head.weight.shape):
        raise ValueError(
            f"Draft lm_head refresh got shape {tuple(weight.shape)}, expected "
            f"{tuple(head.weight.shape)}."
        )
    qweight, scale = quantize_fp8_per_row(weight)
    head.weight.data.copy_(qweight)
    head.weight_scale.data.copy_(scale)
