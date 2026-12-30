import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.fla.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from sglang.kernels.ops.attention.fla.op import (
    exp,
    exp2,
    make_tensor_descriptor,
    safe_exp,
)
from sglang.kernels.ops.attention.fla.utils import (
    autotune_cache_kwargs,
)

CHUNK_SIZE = 64


# This kernel handles K blocks in a for loop to minimize register spills.
# Time is the OUTER loop; K blocks are processed in two inner phases per step:
#   Phase 1: store h to output, accumulate v_correction = sum_k(w_k @ h_k^T)
#   Phase 2: update h = gate * h + k^T @ v_gated, save to scratch (initial_state)
# B70: BV=32 on 16 warps doubles the programs of the sequential chunk loop
# (32 heads, 4K tokens: 1.13 -> 0.79 ms, bit-identical).
@triton.autotune(
    configs=[triton.Config({"BV": 32}, num_warps=16, num_stages=2)],
    key=["H", "K", "V", "BT", "USE_GK", "USE_INITIAL_STATE", "NT_BUCKET"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def chunk_gated_delta_rule_fwd_kernel_h_blockdim64_k_loop(
    k,
    v,
    w,
    v_new,
    g,
    gk,
    h,
    initial_state,
    initial_state_indices,
    stride_init_state,
    cu_seqlens,
    chunk_offsets,
    track_state,
    track_chunk_idx,
    stride_track_state,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    INPLACE_UPDATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    NT_BUCKET: tl.constexpr,  # this arg is kept to align with the triton kernel for CUDA
    USE_EXP2: tl.constexpr,
    TRACK_STATE: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    # calculate offset
    # Widen before the products: casting afterwards only widens a wrapped int32.
    bos, boh = bos.to(tl.int64), boh.to(tl.int64)
    h += (boh * H + i_h) * V * K
    v += (bos * H + i_h) * V
    k += (bos * Hg + i_h // (H // Hg)) * K
    w += (bos * H + i_h) * K
    if SAVE_NEW_VALUE:
        v_new += (bos * H + i_h) * V
    stride_v = H * V
    stride_h = H * V * K
    stride_k = Hg * K
    stride_w = H * K

    w_desc = make_tensor_descriptor(
        base=w,
        shape=(T, K),
        strides=(stride_w, 1),
        block_shape=(BT, 64),
    )
    v_desc = make_tensor_descriptor(
        base=v,
        shape=(T, V),
        strides=(stride_v, 1),
        block_shape=(BT, BV),
    )
    k_desc = make_tensor_descriptor(
        base=k,
        shape=(T, K),
        strides=(stride_k, 1),
        block_shape=(BT, 64),
    )
    if SAVE_NEW_VALUE:
        v_new_desc = make_tensor_descriptor(
            base=v_new,
            shape=(T, V),
            strides=(stride_v, 1),
            block_shape=(BT, BV),
        )

    # Slot pitch comes from the caller (initial_state.stride(0)): the state pool
    # may be an envelope-strided view (page-major / unified memory), where the
    # per-slot pitch spans ALL layers' state, not H*V*K. int64: envelope pitches
    # overflow an int32 index product.
    index = tl.load(initial_state_indices + i_n).to(tl.int64)
    # Padded rows carry the -1 sentinel; without this guard the sentinel
    # reaches pointer arithmetic and addresses before the state pool.
    valid_state = index >= 0
    h0 = initial_state + index * stride_init_state
    ht = initial_state + index * stride_init_state
    if USE_INITIAL_STATE:
        h0 = h0 + i_h * V * K
    if INPLACE_UPDATE:
        ht = ht + i_h * V * K

    if TRACK_STATE:
        i_track = tl.load(track_chunk_idx + i_n).to(tl.int32)
        p_track_base = track_state + i_n.to(tl.int64) * stride_track_state + i_h * V * K
    else:
        i_track = -1
        p_track_base = track_state

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k64 = tl.arange(0, 64)

    # main recurrence — time is the outer loop
    for i_t in range(NT):
        ########################################################################
        # Phase 1: store h to output, compute v_new = u - sum_k(w_k @ h_k^T)
        ########################################################################
        b_v_corr = tl.zeros([BT, BV], dtype=tl.float32)
        for k_blk in range(0, K, 64):
            # Load h: from initial_state (i_t==0) or scratch (i_t>0)
            if i_t == 0:
                if USE_INITIAL_STATE and valid_state:
                    p_hs = h0 + o_v[:, None] * K + (k_blk + o_k64)[None, :]
                    b_h = tl.load(
                        p_hs,
                        mask=m_v[:, None] & ((k_blk + o_k64)[None, :] < K),
                        other=0.0,
                    ).to(tl.float32)
                else:
                    b_h = tl.zeros([BV, 64], dtype=tl.float32)
            elif valid_state:
                p_hs = ht + o_v[:, None] * K + (k_blk + o_k64)[None, :]
                b_h = tl.load(
                    p_hs,
                    mask=m_v[:, None] & ((k_blk + o_k64)[None, :] < K),
                    other=0.0,
                ).to(tl.float32)
            else:
                b_h = tl.zeros([BV, 64], dtype=tl.float32)

            # Store pre-update h to output
            p_ho = (
                h
                + i_t.to(tl.int64) * stride_h
                + o_v[:, None] * K
                + (k_blk + o_k64)[None, :]
            )
            tl.store(
                p_ho,
                b_h.to(p_ho.dtype.element_ty),
                mask=m_v[:, None] & ((k_blk + o_k64)[None, :] < K),
            )

            # Mid-sequence checkpoint for the mamba prefix cache: the same
            # pre-update state, kept in fp32 so the caller rounds only once.
            if TRACK_STATE and i_t == i_track:
                p_track = p_track_base + o_v[:, None] * K + (k_blk + o_k64)[None, :]
                tl.store(
                    p_track,
                    b_h,
                    mask=m_v[:, None] & ((k_blk + o_k64)[None, :] < K),
                )

            # Accumulate correction: w_k @ h_k^T
            b_w = w_desc.load([i_t * BT, k_blk])
            b_v_corr += tl.dot(b_w, tl.trans(b_h).to(b_w.dtype))

        # v_new = u - correction
        b_v = v_desc.load([i_t * BT, i_v * BV]) - b_v_corr

        if SAVE_NEW_VALUE:
            v_new_desc.store([i_t * BT, i_v * BV], b_v.to(v_new.dtype.element_ty))

        # Apply gate to v
        last_idx = min((i_t + 1) * BT, T) - 1
        if USE_G:
            b_g_last = tl.load(g + bos * H + last_idx * H + i_h)
            o_t = (i_t * BT + tl.arange(0, BT)).to(tl.int64)
            p_g = g + bos * H + i_h + o_t * H
            b_g = tl.load(p_g, mask=o_t < T, other=0.0)
            b_v = b_v * tl.expand_dims(safe_exp(b_g_last - b_g), 1)
            b_g_last = exp(b_g_last)

        b_v = b_v.to(k.dtype.element_ty)

        ########################################################################
        # Phase 2: reload h, apply gate, update h += k^T @ v, save to scratch
        ########################################################################
        for k_blk in range(0, K, 64):
            # Reload h (same source as Phase 1)
            if i_t == 0:
                if USE_INITIAL_STATE and valid_state:
                    p_hs = h0 + o_v[:, None] * K + (k_blk + o_k64)[None, :]
                    b_h = tl.load(
                        p_hs,
                        mask=m_v[:, None] & ((k_blk + o_k64)[None, :] < K),
                        other=0.0,
                    ).to(tl.float32)
                else:
                    b_h = tl.zeros([BV, 64], dtype=tl.float32)
            elif valid_state:
                p_hs = ht + o_v[:, None] * K + (k_blk + o_k64)[None, :]
                b_h = tl.load(
                    p_hs,
                    mask=m_v[:, None] & ((k_blk + o_k64)[None, :] < K),
                    other=0.0,
                ).to(tl.float32)
            else:
                b_h = tl.zeros([BV, 64], dtype=tl.float32)

            # Gate decay on h
            if USE_G:
                b_h = b_h * b_g_last

            if USE_GK:
                o_k1 = tl.arange(0, 64) + k_blk
                b_gk_last1 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k1,
                    mask=(o_k1 < K),
                    other=0.0,
                )
                if USE_EXP2:
                    b_h *= tl.expand_dims(exp2(b_gk_last1), 0)
                else:
                    b_h *= tl.expand_dims(exp(b_gk_last1), 0)

            # Delta update: h += k^T @ v
            b_k = tl.trans(k_desc.load([i_t * BT, k_blk]))
            b_h += tl.trans(tl.dot(b_k, b_v))

            # Save updated h to scratch (initial_state) for next time step
            if INPLACE_UPDATE and valid_state:
                p_hs = ht + o_v[:, None] * K + (k_blk + o_k64)[None, :]
                tl.store(
                    p_hs,
                    b_h.to(p_hs.dtype.element_ty),
                    mask=m_v[:, None] & ((k_blk + o_k64)[None, :] < K),
                )


# K <= 128: the state h of a (head, V block) program, [BV, K] fp32, stays in
# registers across the time loop as two [BV, 64] halves, instead of a load /
# store / reload round trip through the state pool on every chunk. Same
# arithmetic in the same order as the kernel above, and the state pool is
# written once at the end, so with an fp32 pool every output is bit-identical.
@triton.jit(do_not_specialize=["T"])
def chunk_gated_delta_rule_fwd_kernel_h_blockdim64_reg(
    k,
    v,
    w,
    v_new,
    g,
    gk,
    h,
    initial_state,
    initial_state_indices,
    stride_init_state,
    cu_seqlens,
    chunk_offsets,
    track_state,
    track_chunk_idx,
    stride_track_state,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_EXP2: tl.constexpr,
    TRACK_STATE: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    bos, boh = bos.to(tl.int64), boh.to(tl.int64)
    h += (boh * H + i_h) * V * K
    v += (bos * H + i_h) * V
    k += (bos * Hg + i_h // (H // Hg)) * K
    w += (bos * H + i_h) * K
    if SAVE_NEW_VALUE:
        v_new += (bos * H + i_h) * V
    stride_v = H * V
    stride_h = H * V * K
    stride_k = Hg * K
    stride_w = H * K

    w_desc = make_tensor_descriptor(
        base=w, shape=(T, K), strides=(stride_w, 1), block_shape=(BT, 64)
    )
    v_desc = make_tensor_descriptor(
        base=v, shape=(T, V), strides=(stride_v, 1), block_shape=(BT, BV)
    )
    k_desc = make_tensor_descriptor(
        base=k, shape=(T, K), strides=(stride_k, 1), block_shape=(BT, 64)
    )
    if SAVE_NEW_VALUE:
        v_new_desc = make_tensor_descriptor(
            base=v_new, shape=(T, V), strides=(stride_v, 1), block_shape=(BT, BV)
        )

    index = tl.load(initial_state_indices + i_n).to(tl.int64)
    valid_state = index >= 0
    ht = initial_state + index * stride_init_state + i_h * V * K

    if TRACK_STATE:
        i_track = tl.load(track_chunk_idx + i_n).to(tl.int32)
        p_track_base = track_state + i_n.to(tl.int64) * stride_track_state + i_h * V * K
    else:
        i_track = -1
        p_track_base = track_state

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    o_k2 = 64 + tl.arange(0, 64)
    m_1 = m_v[:, None] & (o_k1[None, :] < K)
    m_2 = m_v[:, None] & (o_k2[None, :] < K)

    b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
    b_h2 = tl.zeros([BV, 64], dtype=tl.float32)
    if USE_INITIAL_STATE:
        if valid_state:
            b_h1 = tl.load(
                ht + o_v[:, None] * K + o_k1[None, :], mask=m_1, other=0.0
            ).to(tl.float32)
            if K > 64:
                b_h2 = tl.load(
                    ht + o_v[:, None] * K + o_k2[None, :], mask=m_2, other=0.0
                ).to(tl.float32)

    for i_t in range(NT):
        # A padded row (no state slot) restarts from zero on every chunk, as
        # in the kernel above.
        if not valid_state:
            b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
            b_h2 = tl.zeros([BV, 64], dtype=tl.float32)
        p_ho = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K
        tl.store(p_ho + o_k1[None, :], b_h1.to(p_ho.dtype.element_ty), mask=m_1)
        if K > 64:
            tl.store(p_ho + o_k2[None, :], b_h2.to(p_ho.dtype.element_ty), mask=m_2)
        if TRACK_STATE and i_t == i_track:
            p_track = p_track_base + o_v[:, None] * K
            tl.store(p_track + o_k1[None, :], b_h1, mask=m_1)
            if K > 64:
                tl.store(p_track + o_k2[None, :], b_h2, mask=m_2)

        b_v_corr = tl.zeros([BT, BV], dtype=tl.float32)
        b_w = w_desc.load([i_t * BT, 0])
        b_v_corr += tl.dot(b_w, tl.trans(b_h1).to(b_w.dtype))
        if K > 64:
            b_w = w_desc.load([i_t * BT, 64])
            b_v_corr += tl.dot(b_w, tl.trans(b_h2).to(b_w.dtype))

        b_v = v_desc.load([i_t * BT, i_v * BV]) - b_v_corr
        if SAVE_NEW_VALUE:
            v_new_desc.store([i_t * BT, i_v * BV], b_v.to(v_new.dtype.element_ty))

        last_idx = min((i_t + 1) * BT, T) - 1
        if USE_G:
            b_g_last = tl.load(g + bos * H + last_idx * H + i_h)
            o_t = (i_t * BT + tl.arange(0, BT)).to(tl.int64)
            p_g = g + bos * H + i_h + o_t * H
            b_g = tl.load(p_g, mask=o_t < T, other=0.0)
            b_v = b_v * tl.expand_dims(safe_exp(b_g_last - b_g), 1)
            b_g_last = exp(b_g_last)
        b_v = b_v.to(k.dtype.element_ty)

        if USE_G:
            b_h1 = b_h1 * b_g_last
            b_h2 = b_h2 * b_g_last
        if USE_GK:
            p_gk = gk + (bos + last_idx) * H * K + i_h * K
            b_gk1 = tl.load(p_gk + o_k1, mask=o_k1 < K, other=0.0)
            b_gk2 = tl.load(p_gk + o_k2, mask=o_k2 < K, other=0.0)
            if USE_EXP2:
                b_h1 *= tl.expand_dims(exp2(b_gk1), 0)
                b_h2 *= tl.expand_dims(exp2(b_gk2), 0)
            else:
                b_h1 *= tl.expand_dims(exp(b_gk1), 0)
                b_h2 *= tl.expand_dims(exp(b_gk2), 0)
        b_k = tl.trans(k_desc.load([i_t * BT, 0]))
        b_h1 += tl.trans(tl.dot(b_k, b_v))
        if K > 64:
            b_k = tl.trans(k_desc.load([i_t * BT, 64]))
            b_h2 += tl.trans(tl.dot(b_k, b_v))

    if valid_state:
        tl.store(
            ht + o_v[:, None] * K + o_k1[None, :],
            b_h1.to(ht.dtype.element_ty),
            mask=m_1,
        )
        if K > 64:
            tl.store(
                ht + o_v[:, None] * K + o_k2[None, :],
                b_h2.to(ht.dtype.element_ty),
                mask=m_2,
            )


# One [BV, K] fp32 state tile per program. BV=16 on 4 warps gives 2x the
# programs of BV=32 and was fastest on B70 for T=1K..8K, H=16..32.
_REG_BV = int(os.environ.get("SGLANG_XPU_GDN_H_REG_BV", "16"))
_REG_WARPS = int(os.environ.get("SGLANG_XPU_GDN_H_REG_WARPS", "4"))


def _use_reg_kernel(K, initial_state) -> bool:
    # Bit-identical only when the pool keeps fp32 state (the kernel above
    # rounds the state to the pool dtype after every chunk).
    return (
        os.environ.get("SGLANG_XPU_GDN_H_REG", "1") != "0"
        and K <= 128
        and initial_state is not None
        and initial_state.dtype == torch.float32
    )


def _launch_reg_kernel(
    k,
    u,
    w,
    v_new,
    g,
    gk,
    h,
    initial_state,
    initial_state_indices,
    cu_seqlens,
    chunk_offsets,
    track_state,
    track_chunk_idx,
    T,
    H,
    Hg,
    K,
    V,
    BT,
    N,
    use_exp2,
):
    grid = (triton.cdiv(V, _REG_BV), N * H)
    chunk_gated_delta_rule_fwd_kernel_h_blockdim64_reg[grid](
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        gk=gk,
        h=h,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        stride_init_state=initial_state.stride(0),
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        track_state=track_state,
        track_chunk_idx=track_chunk_idx,
        stride_track_state=(track_state.stride(0) if track_state is not None else 0),
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        BV=_REG_BV,
        USE_G=g is not None,
        USE_GK=gk is not None,
        USE_INITIAL_STATE=True,
        SAVE_NEW_VALUE=v_new is not None,
        IS_VARLEN=cu_seqlens is not None,
        USE_EXP2=use_exp2,
        TRACK_STATE=track_state is not None,
        num_warps=_REG_WARPS,
        num_stages=2,
    )


def chunk_gated_delta_rule_fwd_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    gk: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    initial_state_indices: Optional[torch.Tensor] = None,
    save_new_value: bool = True,
    cu_seqlens: Optional[torch.LongTensor] = None,
    chunk_indices: Optional[torch.LongTensor] = None,
    use_exp2: bool = False,
    inplace_update: bool = True,
    track_state: Optional[torch.Tensor] = None,
    track_chunk_idx: Optional[torch.Tensor] = None,
    chunk_offsets: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not inplace_update:
        raise NotImplementedError(
            "GDN multi-item scoring is not supported by the XPU chunk kernel"
        )
    assert not (use_exp2 and g is not None), (
        "use_exp2 covers only the per-channel gk path; scalar g stays natural-exp"
    )
    assert (track_state is None) == (track_chunk_idx is None), (
        "track_state and track_chunk_idx must be passed together"
    )
    if track_state is not None:
        # The caller rounds once to the pool dtype; a narrower buffer would
        # silently double-round the snapshot.
        assert track_state.dtype == torch.float32, (
            f"track_state must be fp32, got {track_state.dtype}"
        )
    B, T, Hg, K, V = *k.shape, u.shape[-1]
    H = u.shape[-2]
    BT = CHUNK_SIZE

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, CHUNK_SIZE)
    # N: the actual number of sequences in the batch with either equal or variable lengths
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        # A caller-built chunk_offsets (CUDA-graph capture) must not go through
        # prepare_chunk_offsets: its tensor_cache would replay capture-time values.
        N, NT = len(cu_seqlens) - 1, len(chunk_indices)
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)
    assert K <= 256, "current kernel does not support head dimension larger than 256."

    h = k.new_empty(B, NT, H, V, K)

    v_new = torch.empty_like(u) if save_new_value else None

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), N * H)

    if _use_reg_kernel(K, initial_state):
        _launch_reg_kernel(
            k,
            u,
            w,
            v_new,
            g,
            gk,
            h,
            initial_state,
            initial_state_indices,
            cu_seqlens,
            chunk_offsets,
            track_state,
            track_chunk_idx,
            T,
            H,
            Hg,
            K,
            V,
            BT,
            N,
            use_exp2,
        )
        return h, v_new

    kernel = chunk_gated_delta_rule_fwd_kernel_h_blockdim64_k_loop

    kernel[grid](
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        gk=gk,
        h=h,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        # Envelope-strided state pools (page-major / unified memory) have a
        # per-slot pitch != H*V*K; contiguous pools pass exactly H*V*K.
        stride_init_state=(initial_state.stride(0) if initial_state is not None else 0),
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        track_state=track_state,
        track_chunk_idx=track_chunk_idx,
        stride_track_state=(track_state.stride(0) if track_state is not None else 0),
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        USE_G=g is not None,
        USE_GK=gk is not None,
        USE_INITIAL_STATE=initial_state is not None,
        INPLACE_UPDATE=True,
        SAVE_NEW_VALUE=v_new is not None,
        IS_VARLEN=cu_seqlens is not None,
        NT_BUCKET=(0 if NT <= 32 else (1 if NT <= 128 else 2)),
        USE_EXP2=use_exp2,
        TRACK_STATE=track_state is not None,
    )
    return h, v_new
