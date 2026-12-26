"""Sliding-window attention of a few query rows per request over a paged KV
cache, split over the window (XPU, Triton).

A DFLASH draft step runs ``block_size`` query rows per request through a
sliding-window attention (causal, or bidirectional for some drafts) as a
draft-worker TARGET_VERIFY. The sgl-kernel-xpu prefill kernel
gives each (request, head) one 256-row Q tile and walks the whole window in
it, so at 64K the five draft layers of a B70 step leave most of the GPU idle
and wait on 64 KV tiles in a row (on a B70 at a 2K window, about 160 us per
layer at one request and 770 us at 16; this kernel takes 33 and 150 us).

Here one program takes a (request, KV head, window slice): its Q tile packs
the request's rows of every query head of the GQA group, each KV page is read
once for all of them, and the slices merge through their log-sum-exp in a
fixed order, so replays are deterministic. Each row keeps its own window
``[pos - window_left, pos + window_right]``, as in the prefill kernel.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

# Query rows of one request (block size) times the GQA group, per program.
SHORT_QUERY_MAX_ROWS = 128
_NUM_WARPS = 8
_SUPPORTED_HEAD_DIMS = (64, 128, 256)
_SUPPORTED_PAGE_SIZES = (16, 32, 64, 128)


def short_query_window_attention_supported(
    *,
    max_seqlen_q: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    v_head_dim: int,
    page_size: int,
    window_left: int,
    kv_dtype: torch.dtype,
    q_dtype: torch.dtype,
) -> bool:
    return (
        window_left >= 0
        and 0 < max_seqlen_q
        and num_q_heads % num_kv_heads == 0
        and max_seqlen_q * (num_q_heads // num_kv_heads) <= SHORT_QUERY_MAX_ROWS
        and head_dim == v_head_dim
        and head_dim in _SUPPORTED_HEAD_DIMS
        and page_size in _SUPPORTED_PAGE_SIZES
        and q_dtype in (torch.bfloat16, torch.float16)
        and kv_dtype == q_dtype
    )


def _num_splits(programs: int) -> int:
    # Measured on a B70 at a 2K window: 128 programs (or 32) hide the
    # per-page latency, while 64 sit on a slow wave; never more than the
    # window has pages to share.
    splits = round(128 / programs)
    if splits > 32:
        splits = 32 // programs
    return max(2, min(32, splits))


@triton.jit
def _short_query_window_split_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    page_table_ptr,
    seqlens_ptr,
    cu_seqlens_q_ptr,
    o_part_ptr,
    lse_part_ptr,
    stride_qt,
    stride_qh,
    stride_kp,
    stride_ks,
    stride_kh,
    stride_vp,
    stride_vs,
    stride_vh,
    stride_pt,
    stride_os,
    stride_ot,
    stride_oh,
    stride_ls,
    stride_lt,
    sm_scale,
    window_left,
    window_right,
    split_len,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    split = tl.program_id(2)
    seqlen = tl.load(seqlens_ptr + b)
    q_start = tl.load(cu_seqlens_q_ptr + b)
    q_len = tl.load(cu_seqlens_q_ptr + b + 1) - q_start

    rows = tl.arange(0, BLOCK_M)
    q_row = rows // GROUP
    head = kvh * GROUP + rows % GROUP
    row_ok = q_row < q_len
    # The query rows are the last q_len positions of the sequence.
    q_pos = seqlen - q_len + q_row
    row_lo = tl.maximum(q_pos - window_left, 0)
    row_hi = tl.minimum(q_pos + window_right + 1, seqlen)

    lo = tl.maximum(seqlen - q_len - window_left, 0)
    start = (lo // PAGE) * PAGE + split * split_len
    end = tl.minimum(start + split_len, seqlen)

    d = tl.arange(0, HEAD_DIM)
    token = q_start + q_row
    q = tl.load(
        q_ptr + token[:, None] * stride_qt + head[:, None] * stride_qh + d[None, :],
        mask=row_ok[:, None],
        other=0.0,
    )
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, PAGE)
    # Scaled here: a pre-multiplied scale argument ran 1.3-1.8x slower on the
    # Intel Triton backend at 4-16 requests.
    qk_scale = sm_scale * 1.4426950408889634
    for blk in range(start, end, PAGE):
        page = tl.load(page_table_ptr + b * stride_pt + blk // PAGE)
        k_pos = blk + offs_n
        k_block = tl.make_block_ptr(
            k_ptr + page * stride_kp + kvh * stride_kh,
            (HEAD_DIM, PAGE),
            (1, stride_ks),
            (0, 0),
            (HEAD_DIM, PAGE),
            (0, 1),
        )
        k = tl.load(k_block)
        s = tl.dot(q, k) * qk_scale
        keep = (
            (k_pos[None, :] >= row_lo[:, None])
            & (k_pos[None, :] < row_hi[:, None])
            & (k_pos[None, :] < end)
        )
        s = tl.where(keep, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v_block = tl.make_block_ptr(
            v_ptr + page * stride_vp + kvh * stride_vh,
            (PAGE, HEAD_DIM),
            (stride_vs, 1),
            (0, 0),
            (PAGE, HEAD_DIM),
            (1, 0),
        )
        v = tl.load(v_block)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    lse = tl.where(l_i == 0.0, float("-inf"), m_i + tl.log2(l_safe))
    tl.store(
        o_part_ptr
        + split * stride_os
        + token[:, None] * stride_ot
        + head[:, None] * stride_oh
        + d[None, :],
        acc / l_safe[:, None],
        mask=row_ok[:, None],
    )
    tl.store(
        lse_part_ptr + split * stride_ls + token * stride_lt + head, lse, mask=row_ok
    )


@triton.jit
def _short_query_window_merge_kernel(
    o_part_ptr,
    lse_part_ptr,
    out_ptr,
    stride_os,
    stride_ot,
    stride_oh,
    stride_ls,
    stride_lt,
    stride_out_t,
    stride_out_h,
    num_splits,
    SPLITS_POW2: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    split = tl.arange(0, SPLITS_POW2)
    split_ok = split < num_splits
    lse = tl.load(
        lse_part_ptr + split * stride_ls + token * stride_lt + head,
        mask=split_ok,
        other=float("-inf"),
    )
    m = tl.max(lse, 0)
    m = tl.where(m == float("-inf"), 0.0, m)
    w = tl.exp2(lse - m)
    w_sum = tl.sum(w, 0)
    w = w / tl.where(w_sum == 0.0, 1.0, w_sum)
    d = tl.arange(0, HEAD_DIM)
    o = tl.load(
        o_part_ptr
        + split[:, None] * stride_os
        + token * stride_ot
        + head * stride_oh
        + d[None, :],
        mask=split_ok[:, None],
        other=0.0,
    )
    out = tl.sum(o * w[:, None], 0)
    tl.store(
        out_ptr + token * stride_out_t + head * stride_out_h + d,
        out.to(out_ptr.dtype.element_ty),
    )


def short_query_window_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    window_left: int,
    window_right: int,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Attention of ``q`` [tokens, q_heads, dim] (each request's rows are the
    last positions of its ``cache_seqlens``) over the paged ``k_cache`` /
    ``v_cache`` [pages, page_size, kv_heads, dim]; a row at position ``p`` sees
    keys in ``[p - window_left, p + window_right]``. The KV of the query rows
    must already be in the cache."""
    num_tokens, num_q_heads, head_dim = q.shape
    page_size, num_kv_heads = k_cache.shape[1], k_cache.shape[2]
    group = num_q_heads // num_kv_heads
    batch = cache_seqlens.shape[0]
    if out is None:
        out = torch.empty_like(q)
    window_right = max(window_right, 0)
    # A request reads its last window_left + q_len positions, from the start
    # of the page holding the first of them.
    span = window_left + max_seqlen_q + page_size
    num_splits = _num_splits(batch * num_kv_heads)
    split_len = triton.cdiv(triton.cdiv(span, num_splits), page_size) * page_size
    o_part = torch.empty(
        num_splits,
        num_tokens,
        num_q_heads,
        head_dim,
        dtype=torch.float32,
        device=q.device,
    )
    lse_part = torch.empty(
        num_splits, num_tokens, num_q_heads, dtype=torch.float32, device=q.device
    )
    block_m = max(16, triton.next_power_of_2(max_seqlen_q * group))
    _short_query_window_split_kernel[(batch, num_kv_heads, num_splits)](
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        o_part,
        lse_part,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        page_table.stride(0),
        o_part.stride(0),
        o_part.stride(1),
        o_part.stride(2),
        lse_part.stride(0),
        lse_part.stride(1),
        softmax_scale,
        window_left,
        window_right,
        split_len,
        GROUP=group,
        HEAD_DIM=head_dim,
        PAGE=page_size,
        BLOCK_M=block_m,
        num_warps=_NUM_WARPS,
    )
    _short_query_window_merge_kernel[(num_tokens, num_q_heads)](
        o_part,
        lse_part,
        out,
        o_part.stride(0),
        o_part.stride(1),
        o_part.stride(2),
        lse_part.stride(0),
        lse_part.stride(1),
        out.stride(0),
        out.stride(1),
        num_splits,
        SPLITS_POW2=triton.next_power_of_2(num_splits),
        HEAD_DIM=head_dim,
    )
    return out
