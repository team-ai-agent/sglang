"""QSA decode / speculative-verify kernels for XPU.

- ``qsa_mqa_decode_grouped``: indexer scoring for request-grouped rows (Triton).
  In a speculative verify step the ``rows_per_request`` draft rows of a
  request score the same compressed keys, so one program loads each FP8 key
  tile once and scores it for every row of the group: the keys are the DPAS A
  side, the group's [rows x heads] queries the B side. The scores match the
  sgl-kernel-xpu ``qsa_mqa_decode`` op bit for bit (both widen to BF16, add
  ``relu`` of the per-head fp32 dots in head order and scale once), which
  reads the keys once per row instead (B70, 8 rows at 64K: 11.5 vs 108 us).
- ``qsa_sparse_decode_mxfp4``: sparse GQA decode / verify attention over an
  MXFP4 KV pool through the sgl-kernel-xpu DPAS kernel, split over each row's
  selection so that the few rows of a step occupy the whole GPU.
"""

import functools
import math
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp4_compressed_kv import is_ue8m0_scale

# Indexer keys scored per program, and the sub-groups that score them.
_GROUPED_BLOCK_N = 64
_GROUPED_NUM_WARPS = 8
# Sub-groups one sparse decode launch aims for: four per vector engine of a
# B70 at 256 GRF (32 Xe-cores x 8 XVEs); fewer leave the per-block latency
# exposed, more only add partial outputs to merge.
_SPARSE_DECODE_TARGET_SUBGROUPS = 1024


@triton.jit
def _qsa_mqa_decode_grouped_kernel(
    q_ptr,
    k_ptr,
    page_table_ptr,
    lengths_ptr,
    logits_ptr,
    rows,
    columns,
    capacity,
    page_table_stride,
    num_pages,
    inv_scale,
    ROWS_PER_REQUEST: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """logits[r, c] = inv_scale * sum_h relu(q[r, h] . k[c]) for the rows of one
    request and BLOCK_N of its compressed keys. Columns at or past a row's
    length score -inf; tiles past every row of the group are not written."""
    group = tl.program_id(0)
    tile = tl.program_id(1)
    offs_r = group * ROWS_PER_REQUEST + tl.arange(0, ROWS_PER_REQUEST)
    row_mask = offs_r < rows
    lengths = tl.load(lengths_ptr + offs_r, mask=row_mask, other=0)
    limit = tl.minimum(tl.max(lengths, 0), capacity)
    start = tile * BLOCK_N
    if start >= limit:
        return
    cols = start + tl.arange(0, BLOCK_N)
    col_mask = cols < limit
    # The rows of a request share its page table; read the group's first row.
    first_row = (group * ROWS_PER_REQUEST).to(tl.int64)
    page = tl.load(
        page_table_ptr + first_row * page_table_stride + cols // PAGE_SIZE,
        mask=col_mask,
        other=-1,
    )
    valid = col_mask & (page >= 0) & (page < num_pages)
    slot = tl.where(valid, page, 0).to(tl.int64) * PAGE_SIZE + cols % PAGE_SIZE
    offs_d = tl.arange(0, HEAD_DIM)
    keys = tl.load(
        k_ptr + slot[:, None] * HEAD_DIM + offs_d[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    # B operand: column r * HEADS + h is head h of row r.
    offs_rh = group * ROWS_PER_REQUEST * HEADS + tl.arange(0, ROWS_PER_REQUEST * HEADS)
    q_t = tl.load(
        q_ptr + offs_rh[None, :].to(tl.int64) * HEAD_DIM + offs_d[:, None],
        mask=offs_rh[None, :] < rows * HEADS,
        other=0.0,
    ).to(tl.bfloat16)
    scores = tl.dot(keys, q_t)  # [BLOCK_N, ROWS_PER_REQUEST * HEADS] fp32
    # Head h of row r sits at (r, h // 2, h % 2): sum relu over heads in order.
    tl.static_assert(HEADS == 4)
    even, odd = tl.split(tl.reshape(scores, (BLOCK_N, ROWS_PER_REQUEST, 2, 2)))
    head0, head2 = tl.split(even)
    head1, head3 = tl.split(odd)
    total = tl.maximum(head0, 0.0)
    total += tl.maximum(head1, 0.0)
    total += tl.maximum(head2, 0.0)
    total += tl.maximum(head3, 0.0)  # [BLOCK_N, ROWS_PER_REQUEST]
    visible = valid[:, None] & (cols[:, None] < lengths[None, :])
    result = tl.where(visible, total * inv_scale, float("-inf"))
    tl.store(
        logits_ptr + offs_r[None, :].to(tl.int64) * columns + cols[:, None],
        result,
        mask=row_mask[None, :] & (cols[:, None] < columns),
    )


def qsa_mqa_decode_grouped_supported(
    q: torch.Tensor, k_cache: torch.Tensor, rows_per_request: int
) -> bool:
    return (
        rows_per_request > 1
        and rows_per_request & (rows_per_request - 1) == 0
        and q.ndim == 3
        and q.shape[1] == 4
        and q.shape[2] == 128
        and q.shape[0] % rows_per_request == 0
        and q.is_contiguous()
        and k_cache.ndim == 4
        and k_cache.shape[2] == 1
        and k_cache.shape[3] == 128
        and k_cache.is_contiguous()
        and q.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and k_cache.dtype in (torch.bfloat16, torch.float8_e4m3fn)
    )


def qsa_mqa_decode_grouped(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    rows_per_request: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Paged indexer decode scores [rows, max_model_len] for rows grouped by
    request (``rows_per_request`` consecutive rows share a page table).

    Logits past each row's context length may be left unset: only for a top-k
    that reads no column past the length, as ``min_scored_len`` on CUDA."""
    rows = q.shape[0]
    logits = torch.empty((rows, max_model_len), dtype=torch.float32, device=q.device)
    if rows == 0 or max_model_len == 0:
        return logits
    page_size = k_cache.shape[1]
    scale = math.sqrt(q.shape[2]) if not score_scale else score_scale
    grid = (rows // rows_per_request, triton.cdiv(max_model_len, _GROUPED_BLOCK_N))
    _qsa_mqa_decode_grouped_kernel[grid](
        q,
        k_cache,
        page_table,
        context_lens,
        logits,
        rows,
        max_model_len,
        page_table.shape[1] * page_size,
        page_table.stride(0),
        k_cache.shape[0],
        1.0 / scale,
        ROWS_PER_REQUEST=rows_per_request,
        HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        PAGE_SIZE=page_size,
        BLOCK_N=_GROUPED_BLOCK_N,
        num_warps=_GROUPED_NUM_WARPS,
    )
    return logits


@functools.lru_cache(maxsize=None)
def _has_sparse_decode_mxfp4() -> bool:
    try:
        import sgl_kernel  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch.ops.sgl_kernel, "qsa_sparse_decode_mxfp4")


def qsa_sparse_decode_mxfp4_supported(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    k_scales: torch.Tensor,
    indices: torch.Tensor,
    req_to_token: torch.Tensor,
) -> bool:
    return (
        _has_sparse_decode_mxfp4()
        and q.dtype == torch.bfloat16
        and q.ndim == 3
        and q.shape[2] == 256
        and k_buffer.dtype == torch.uint8
        and k_buffer.ndim == 3
        and q.shape[1] == 8 * k_buffer.shape[1]
        and is_ue8m0_scale(k_scales)
        and indices.dtype == torch.int32
        and req_to_token.dtype == torch.int32
    )


def qsa_sparse_decode_mxfp4(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    req_to_token: torch.Tensor,
    row_req_pool_indices: torch.Tensor,
    indices: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Row ``r`` attends the logical positions ``indices[r]`` (``-1`` padding)
    of request ``row_req_pool_indices[r]`` below ``seq_lens[r]``; returns
    [rows, heads, 256] bf16."""
    rows = q.shape[0]
    num_splits = max(
        1, _SPARSE_DECODE_TARGET_SUBGROUPS // max(1, rows * k_buffer.shape[1])
    )
    return torch.ops.sgl_kernel.qsa_sparse_decode_mxfp4(
        q,
        k_buffer,
        v_buffer,
        k_scales.view(torch.uint8),
        v_scales.view(torch.uint8),
        req_to_token,
        row_req_pool_indices,
        indices,
        seq_lens,
        scale,
        num_splits,
    )
