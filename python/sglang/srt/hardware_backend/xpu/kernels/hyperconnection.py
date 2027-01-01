"""Fused hyper-connection kernels for XPU (Triton).

On XPU, ``GatedResidual.mix`` and ``combine`` otherwise run torch.compile
chains around oneDNN GEMMs whose shapes sit far from the weight-read floor at
decode row counts: the N=4 ``block_inject`` projection alone costs almost as
much as reading the 4 MiB ``down`` weight (B70, 8 rows: 13.5 vs 16.5 us).
These kernels follow the same math and round where the torch.compile path
rounds: each projection's output is rounded to the weight dtype, and the
elementwise tail runs in fp32 with one final rounding.

- ``hc_mix_xpu``, for decode row counts:
  ``mean_h(sigmoid(silu(x_n @ W_down^T / hc) @ W_up^T) * x_n)`` as a split-K
  ``down`` projection, a reduce with the ``silu`` epilogue, and an ``up``
  projection whose epilogue applies the gate and the branch mean, so the
  [rows, hc * hidden] gate never reaches memory.
- ``hc_mix_prefill_xpu``, past the decode row counts: the same ``down``
  projection (oneDNN) and ``silu``, then sgl-kernel's ``hc_mix_up_prefill``,
  an XMX ``up`` projection with the gate and branch mean as its epilogue. It
  also returns the combine's inject dots as partial sums from the normed
  streams it reads anyway, so that combine need not read them again.
- ``hc_combine_xpu``, for any row count:
  ``x + 2 * sigmoid(x_n @ W_inject^T / hc) * y`` in one kernel, optionally
  with the next stage's per-branch Gemma RMSNorm of the combined streams (what
  the next ``mix`` reads as its ``prepared_norm``).
"""

import functools
from typing import NamedTuple, Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _hc_down_kernel(
    x_ptr,
    w_ptr,
    part_ptr,
    M,
    x_row_stride,
    K: tl.constexpr,
    N: tl.constexpr,
    K_PER_SPLIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Swapped operands: the weight tile is the DPAS A side and the few rows
    # of x the narrow B side, both read through tensor descriptors (2D block loads).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_s = tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_start = pid_s * K_PER_SPLIT
    w_desc = tl.make_tensor_descriptor(
        w_ptr, shape=[N, K], strides=[K, 1], block_shape=[BLOCK_N, BLOCK_K]
    )
    # Rows past M read as zeros.
    x_desc = tl.make_tensor_descriptor(
        x_ptr, shape=[M, K], strides=[x_row_stride, 1], block_shape=[BLOCK_M, BLOCK_K]
    )
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for k in range(k_start, k_start + K_PER_SPLIT, BLOCK_K):
        w = w_desc.load([pid_n * BLOCK_N, k])
        x = x_desc.load([pid_m * BLOCK_M, k])
        # INT8 weights widen exactly to x's dtype; the row scale is applied
        # after the split-K reduction.
        acc += tl.dot(w.to(x.dtype), tl.trans(x))
    acc = tl.trans(acc)
    tl.store(
        part_ptr + pid_s * M * N + offs_m.to(tl.int64)[:, None] * N + offs_n[None, :],
        acc,
        mask=(offs_m < M)[:, None],
    )


@triton.jit
def _hc_down_finish_kernel(
    part_ptr,
    scale_ptr,
    d_ptr,
    numel,
    N: tl.constexpr,
    HC: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
    SCALED: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    # Fixed summation order: replays are deterministic.
    for s in tl.static_range(SPLITS):
        acc += tl.load(part_ptr + s * numel + offs, mask=mask, other=0.0)
    if SCALED:
        # INT8 weights: one fp32 scale per output column of ``down``.
        acc *= tl.load(scale_ptr + offs % N, mask=mask, other=0.0)
    lin = acc.to(d_ptr.dtype.element_ty).to(tl.float32) / HC
    d = lin * tl.sigmoid(lin)
    tl.store(d_ptr + offs, d.to(d_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _hc_up_mix_kernel(
    d_ptr,
    w_ptr,
    scale_ptr,
    xn_ptr,
    out_ptr,
    M,
    xn_row_stride,
    out_row_stride,
    HS: tl.constexpr,
    R: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SCALED: tl.constexpr,
):
    # Swapped operands, as in _hc_down_kernel.
    pid_m = tl.program_id(0)
    pid_j = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    mask = (offs_m < M)[:, None]
    rows = offs_m.to(tl.int64)[:, None]
    acc = tl.zeros((BLOCK_M, BLOCK_J), dtype=tl.float32)
    w_desc = tl.make_tensor_descriptor(
        w_ptr, shape=[HC * HS, R], strides=[R, 1], block_shape=[BLOCK_J, BLOCK_R]
    )
    d_desc = tl.make_tensor_descriptor(
        d_ptr, shape=[M, R], strides=[R, 1], block_shape=[BLOCK_M, BLOCK_R]
    )
    for h in tl.static_range(HC):
        u = tl.zeros((BLOCK_J, BLOCK_M), dtype=tl.float32)
        for r in tl.static_range(0, R, BLOCK_R):
            w = w_desc.load([h * HS + pid_j * BLOCK_J, r])
            d = d_desc.load([pid_m * BLOCK_M, r])
            u += tl.dot(w.to(d.dtype), tl.trans(d))
        if SCALED:
            # INT8 weights: one fp32 scale per ``up`` row (output column).
            u *= tl.load(scale_ptr + h * HS + offs_j)[:, None]
        gate = tl.sigmoid(tl.trans(u).to(out_ptr.dtype.element_ty).to(tl.float32))
        xn = tl.load(
            xn_ptr + rows * xn_row_stride + (h * HS + offs_j)[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        acc += gate * xn
    tl.store(
        out_ptr + rows * out_row_stride + offs_j[None, :],
        (acc / HC).to(out_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _hc_up_mix_preload_kernel(
    d_ptr,
    w_ptr,
    scale_ptr,
    xn_ptr,
    out_ptr,
    M,
    xn_row_stride,
    out_row_stride,
    HS: tl.constexpr,
    R: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_J: tl.constexpr,
    SCALED: tl.constexpr,
):
    # _hc_up_mix_kernel for HC == 4 with the whole low rank per tile, all of
    # whose loads are issued before the first dot: the same dots, scales,
    # roundings and gate accumulation order (bit-identical), with every weight
    # tile in flight at once instead of one per branch.
    tl.static_assert(HC == 4)
    pid_m = tl.program_id(0)
    pid_j = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    mask = (offs_m < M)[:, None]
    rows = offs_m.to(tl.int64)[:, None]
    j0 = pid_j * BLOCK_J
    w_desc = tl.make_tensor_descriptor(
        w_ptr, shape=[HC * HS, R], strides=[R, 1], block_shape=[BLOCK_J, R]
    )
    d_desc = tl.make_tensor_descriptor(
        d_ptr, shape=[M, R], strides=[R, 1], block_shape=[BLOCK_M, R]
    )
    w0 = w_desc.load([j0, 0])
    w1 = w_desc.load([HS + j0, 0])
    w2 = w_desc.load([2 * HS + j0, 0])
    w3 = w_desc.load([3 * HS + j0, 0])
    d = d_desc.load([pid_m * BLOCK_M, 0])
    xn_p = xn_ptr + rows * xn_row_stride + offs_j[None, :]
    x0 = tl.load(xn_p, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(xn_p + HS, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(xn_p + 2 * HS, mask=mask, other=0.0).to(tl.float32)
    x3 = tl.load(xn_p + 3 * HS, mask=mask, other=0.0).to(tl.float32)
    if SCALED:
        s0 = tl.load(scale_ptr + offs_j)[:, None]
        s1 = tl.load(scale_ptr + HS + offs_j)[:, None]
        s2 = tl.load(scale_ptr + 2 * HS + offs_j)[:, None]
        s3 = tl.load(scale_ptr + 3 * HS + offs_j)[:, None]
    dt = tl.trans(d)
    acc = tl.zeros((BLOCK_M, BLOCK_J), dtype=tl.float32)
    u = tl.zeros((BLOCK_J, BLOCK_M), dtype=tl.float32)
    u += tl.dot(w0.to(d.dtype), dt)
    if SCALED:
        u *= s0
    acc += tl.sigmoid(tl.trans(u).to(out_ptr.dtype.element_ty).to(tl.float32)) * x0
    u = tl.zeros((BLOCK_J, BLOCK_M), dtype=tl.float32)
    u += tl.dot(w1.to(d.dtype), dt)
    if SCALED:
        u *= s1
    acc += tl.sigmoid(tl.trans(u).to(out_ptr.dtype.element_ty).to(tl.float32)) * x1
    u = tl.zeros((BLOCK_J, BLOCK_M), dtype=tl.float32)
    u += tl.dot(w2.to(d.dtype), dt)
    if SCALED:
        u *= s2
    acc += tl.sigmoid(tl.trans(u).to(out_ptr.dtype.element_ty).to(tl.float32)) * x2
    u = tl.zeros((BLOCK_J, BLOCK_M), dtype=tl.float32)
    u += tl.dot(w3.to(d.dtype), dt)
    if SCALED:
        u *= s3
    acc += tl.sigmoid(tl.trans(u).to(out_ptr.dtype.element_ty).to(tl.float32)) * x3
    tl.store(
        out_ptr + rows * out_row_stride + offs_j[None, :],
        (acc / HC).to(out_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _hc_combine_kernel(
    y_ptr,
    x_ptr,
    xn_ptr,
    wi_ptr,
    partials_ptr,
    out_ptr,
    norm_w_ptr,
    normed_ptr,
    y_row_stride,
    x_row_stride,
    xn_row_stride,
    out_row_stride,
    normed_row_stride,
    eps,
    HC: tl.constexpr,
    HS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BRANCHES_PER_PROGRAM: tl.constexpr,
    NORM: tl.constexpr,
    PARTIAL_TILES: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    first_branch = tl.program_id(1) * BRANCHES_PER_PROGRAM
    offs_h = tl.arange(0, HC)
    if PARTIAL_TILES > 0:
        # The prefill mix's [rows, PARTIAL_TILES, HC] fp32 partial inject dots.
        offs_t = tl.arange(0, PARTIAL_TILES)
        part = tl.load(
            partials_ptr
            + row * (PARTIAL_TILES * HC)
            + offs_t[:, None] * HC
            + offs_h[None, :]
        )
        dots = tl.sum(part, axis=0)
    else:
        # Inject logits over the full [HC * HS] row; every program of a row
        # computes all HC of them, in the same order.
        dots = tl.zeros((HC,), dtype=tl.float32)
        for k in tl.static_range(0, HC * HS, BLOCK_K):
            offs_k = k + tl.arange(0, BLOCK_K)
            xn = tl.load(xn_ptr + row * xn_row_stride + offs_k).to(tl.float32)
            w = tl.load(wi_ptr + offs_h[:, None] * (HC * HS) + offs_k[None, :])
            dots += tl.sum(w.to(tl.float32) * xn[None, :], axis=1)
    logits = dots.to(out_ptr.dtype.element_ty).to(tl.float32)
    gates = 2.0 * tl.sigmoid(logits / HC)
    offs = tl.arange(0, HS)
    y = tl.load(y_ptr + row * y_row_stride + offs).to(tl.float32)
    for i in tl.static_range(BRANCHES_PER_PROGRAM):
        h = first_branch + i
        gate = tl.sum(tl.where(offs_h == h, gates, 0.0), axis=0)
        cols = h * HS + offs
        x = tl.load(x_ptr + row * x_row_stride + cols).to(tl.float32)
        combined = (x + gate * y).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * out_row_stride + cols, combined)
        if NORM:
            c = combined.to(tl.float32)
            inv_rms = tl.rsqrt(tl.sum(c * c, axis=0) / HS + eps)
            nw = tl.load(norm_w_ptr + cols).to(tl.float32)
            tl.store(
                normed_ptr + row * normed_row_stride + cols,
                (c * inv_rms * (1.0 + nw)).to(normed_ptr.dtype.element_ty),
            )


# Up to here the mix kernels beat oneDNN's GEMMs plus the torch.compile
# epilogue (B70, 4 x 2048 branches, 256 low rank; per site, mix + combine +
# next norm in an XPU graph: 45.9 -> 25.4 us at 8 rows, 75.0 -> 28.7 at 64,
# 48.9 -> 36.8 at 128). From 256 rows oneDNN's GEMMs win (63.5 vs 68.5 us,
# both with the fused combine); at prefill sizes the torch.compile epilogue is
# already bandwidth bound.
HC_MIX_XPU_MAX_ROWS = 192


class _MixConfig(NamedTuple):
    down_block_m: int
    down_splits: int
    down_block_n: int
    down_block_k: int
    down_warps: int
    up_block_m: int
    up_block_j: int
    up_block_r: int
    up_warps: int
    # _hc_up_mix_preload_kernel (HC == 4, up_block_r == low rank).
    up_preload: bool = False


def _mix_config(rows: int) -> _MixConfig:
    # Tuned on B70 over the whole mix with distinct inputs per site. The down
    # projection splits K so that enough programs stream the 4 MiB weight.
    if rows <= 16:
        return _MixConfig(16, 8, 64, 128, 4, 16, 64, 128, 8)
    if rows <= 64:
        return _MixConfig(32, 8, 128, 64, 16, 16, 32, 256, 4)
    if rows <= 128:
        return _MixConfig(128, 8, 64, 64, 8, 16, 128, 64, 8)
    return _MixConfig(64, 8, 64, 64, 4, 16, 32, 128, 4)


def _mix_config_int8(rows: int, hc_count: int = 0, lowrank: int = 0) -> _MixConfig:
    # INT8 weights, tuned the same way (B70, whole mix per site in an XPU graph:
    # 18.6 vs 20.5 us for BF16 at 8 rows, 19.1 vs 23.1 at 32, even at 64-128,
    # 41.0 vs 39.4 at 192).
    if rows <= 64 and hc_count == 4 and lowrank == 256:
        # The preload up kernel, bit-identical to the loop configs below (their
        # down tiles unchanged). Qwen4 TP2 decode at 8 rows (81 sites, unitrace):
        # up 9.28 -> 7.81 us per site.
        if rows <= 16:
            return _MixConfig(16, 8, 64, 128, 8, 16, 8, 256, 4, True)
        if rows <= 32:
            return _MixConfig(32, 8, 64, 128, 16, 16, 8, 256, 2, True)
        return _MixConfig(32, 8, 64, 128, 16, 16, 64, 256, 8, True)
    if rows <= 16:
        return _MixConfig(16, 8, 64, 128, 8, 16, 32, 64, 8)
    if rows <= 64:
        return _MixConfig(32, 8, 64, 128, 16, 16, 32, 64, 4)
    if rows <= 128:
        return _MixConfig(32, 8, 128, 64, 16, 16, 64, 64, 4)
    return _MixConfig(32, 8, 128, 64, 16, 16, 32, 64, 4)


def _is_bf16_or_fp16(*tensors: torch.Tensor) -> bool:
    dtype = tensors[0].dtype
    return dtype in (torch.bfloat16, torch.float16) and all(
        t.dtype == dtype for t in tensors
    )


def _int8_scales_ok(w: torch.Tensor, scale: Optional[torch.Tensor]) -> bool:
    """INT8 weights need their fp32 per-row scales; float weights take none."""
    if w.dtype != torch.int8:
        return scale is None
    return (
        scale is not None
        and scale.dtype == torch.float32
        and scale.is_contiguous()
        and scale.numel() == w.shape[0]
    )


def hc_mix_xpu_supported(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    w_down_scale: Optional[torch.Tensor] = None,
    w_up_scale: Optional[torch.Tensor] = None,
) -> bool:
    """BF16 / FP16 weights, or INT8 weights with fp32 per-row scales
    (``w_down_scale`` [lowrank], ``w_up_scale`` [hc * hidden]), both or neither."""
    lowrank = w_down.shape[0]
    k = hc_count * hidden_size
    if w_down.dtype == torch.int8 and w_up.dtype == torch.int8:
        weights_ok = _int8_scales_ok(w_down, w_down_scale) and _int8_scales_ok(
            w_up, w_up_scale
        )
        weights_ok = weights_ok and hyper_input_normed.dtype in (
            torch.bfloat16,
            torch.float16,
        )
    else:
        weights_ok = (
            w_down_scale is None
            and w_up_scale is None
            and _is_bf16_or_fp16(hyper_input_normed, w_down, w_up)
        )
    return (
        weights_ok
        and hyper_input_normed.is_xpu
        and hyper_input_normed.dim() == 2
        and hyper_input_normed.shape[0] <= HC_MIX_XPU_MAX_ROWS
        and hyper_input_normed.shape[1] == k
        and hyper_input_normed.stride(-1) == 1
        # Tensor descriptors need 16-byte aligned bases and row pitches.
        and hyper_input_normed.stride(0) % 8 == 0
        and hyper_input_normed.data_ptr() % 16 == 0
        and w_down.is_contiguous()
        and w_up.is_contiguous()
        and tuple(w_down.shape) == (lowrank, k)
        and tuple(w_up.shape) == (k, lowrank)
        # Tile divisibility for every _mix_config bucket.
        and lowrank % 256 == 0
        and hidden_size % 64 == 0
        and k % (8 * 128) == 0
    )


def hc_mix_xpu(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    w_down_scale: Optional[torch.Tensor] = None,
    w_up_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """[rows, hc * hidden] normed streams -> [rows, hidden] mixed block input.

    With INT8 ``w_down`` / ``w_up`` (``quantize_int8_per_row``), their fp32 row
    scales multiply each projection's fp32 dot before it is rounded."""
    rows = hyper_input_normed.shape[0]
    if w_down.dtype == torch.int8:
        cfg = _mix_config_int8(rows, hc_count, w_down.shape[0])
    else:
        cfg = _mix_config(rows)
    return _hc_mix_run(
        hyper_input_normed,
        w_down,
        w_up,
        hc_count,
        hidden_size,
        w_down_scale,
        w_up_scale,
        cfg,
    )


def _hc_mix_run(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    w_down_scale: Optional[torch.Tensor],
    w_up_scale: Optional[torch.Tensor],
    cfg: _MixConfig,
) -> torch.Tensor:
    rows, k = hyper_input_normed.shape
    lowrank = w_down.shape[0]
    out = hyper_input_normed.new_empty((rows, hidden_size))
    if rows == 0:
        return out
    d = hyper_input_normed.new_empty((rows, lowrank))
    part = torch.empty(
        (cfg.down_splits, rows, lowrank),
        dtype=torch.float32,
        device=hyper_input_normed.device,
    )
    _hc_down_kernel[
        (
            triton.cdiv(rows, cfg.down_block_m),
            lowrank // cfg.down_block_n,
            cfg.down_splits,
        )
    ](
        hyper_input_normed,
        w_down,
        part,
        rows,
        hyper_input_normed.stride(0),
        K=k,
        N=lowrank,
        K_PER_SPLIT=k // cfg.down_splits,
        BLOCK_M=cfg.down_block_m,
        BLOCK_N=cfg.down_block_n,
        BLOCK_K=cfg.down_block_k,
        num_warps=cfg.down_warps,
    )
    numel = rows * lowrank
    _hc_down_finish_kernel[(triton.cdiv(numel, 1024),)](
        part,
        w_down_scale if w_down_scale is not None else part,
        d,
        numel,
        N=lowrank,
        HC=hc_count,
        SPLITS=cfg.down_splits,
        BLOCK=1024,
        SCALED=w_down_scale is not None,
        num_warps=4,
    )
    if cfg.up_preload:
        _hc_up_mix_preload_kernel[
            (triton.cdiv(rows, cfg.up_block_m), hidden_size // cfg.up_block_j)
        ](
            d,
            w_up,
            w_up_scale if w_up_scale is not None else d,
            hyper_input_normed,
            out,
            rows,
            hyper_input_normed.stride(0),
            out.stride(0),
            HS=hidden_size,
            R=lowrank,
            HC=hc_count,
            BLOCK_M=cfg.up_block_m,
            BLOCK_J=cfg.up_block_j,
            SCALED=w_up_scale is not None,
            num_warps=cfg.up_warps,
        )
        return out
    _hc_up_mix_kernel[
        (triton.cdiv(rows, cfg.up_block_m), hidden_size // cfg.up_block_j)
    ](
        d,
        w_up,
        w_up_scale if w_up_scale is not None else d,
        hyper_input_normed,
        out,
        rows,
        hyper_input_normed.stride(0),
        out.stride(0),
        HS=hidden_size,
        R=lowrank,
        HC=hc_count,
        BLOCK_M=cfg.up_block_m,
        BLOCK_J=cfg.up_block_j,
        BLOCK_R=cfg.up_block_r,
        SCALED=w_up_scale is not None,
        num_warps=cfg.up_warps,
    )
    return out


@functools.lru_cache(maxsize=None)
def _has_mix_up_prefill() -> bool:
    try:
        import sgl_kernel  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch.ops.sgl_kernel, "hc_mix_up_prefill")


def hc_mix_prefill_xpu_supported(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> bool:
    lowrank = w_down.shape[0]
    k = hc_count * hidden_size
    return (
        hyper_input_normed.is_xpu
        and hyper_input_normed.dim() == 2
        and hyper_input_normed.shape[0] > HC_MIX_XPU_MAX_ROWS
        and hyper_input_normed.shape[1] == k
        and hyper_input_normed.is_contiguous()
        and hyper_input_normed.dtype == torch.bfloat16
        and w_down.dtype == torch.bfloat16
        and w_up.dtype == torch.bfloat16
        and w_down.is_contiguous()
        and w_up.is_contiguous()
        and tuple(w_down.shape) == (lowrank, k)
        and tuple(w_up.shape) == (k, lowrank)
        # The kernel's block-2D loads: 64-byte aligned bases, 32-wide K steps.
        and hyper_input_normed.data_ptr() % 64 == 0
        and w_up.data_ptr() % 64 == 0
        and hc_count == 4
        and lowrank % 32 == 0
        and hidden_size % 64 == 0
        and _has_mix_up_prefill()
    )


def hc_mix_prefill_xpu(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    w_inject: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """[rows, hc * hidden] normed streams -> [rows, hidden] mixed block input,
    and with ``w_inject`` the combine's inject dots as [rows, hidden / 16, hc]
    fp32 partial sums (``hc_combine_xpu``'s ``inject_partials``), else None.

    Rounds where the torch.compile path does: the ``down`` projection output
    and its ``silu`` to bf16, each ``up`` dot to bf16 before the gate. B70, 4096
    / 8192 rows: 487 / 868 us vs 678 / 1237 us for the torch.compile path.
    """
    d = F.silu(F.linear(hyper_input_normed, w_down) / hc_count)
    if w_inject is not None and not (
        w_inject.dtype == torch.bfloat16
        and w_inject.is_contiguous()
        and tuple(w_inject.shape) == (hc_count, hc_count * hidden_size)
        and w_inject.data_ptr() % 64 == 0
    ):
        w_inject = None
    out, partials = torch.ops.sgl_kernel.hc_mix_up_prefill(
        d, w_up, hyper_input_normed, w_inject
    )
    return out, (partials if w_inject is not None else None)


def hc_combine_xpu_supported(
    block_output: torch.Tensor,
    hyper_input: torch.Tensor,
    hyper_input_normed: torch.Tensor,
    w_inject: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    next_norm_weight: Optional[torch.Tensor] = None,
) -> bool:
    k = hc_count * hidden_size
    return (
        block_output.is_xpu
        and block_output.dim() == 2
        and hyper_input.dim() == 2
        and hyper_input_normed.dim() == 2
        and _is_bf16_or_fp16(block_output, hyper_input, hyper_input_normed, w_inject)
        and block_output.stride(-1) == 1
        and hyper_input.stride(-1) == 1
        and hyper_input_normed.stride(-1) == 1
        and w_inject.is_contiguous()
        and tuple(w_inject.shape) == (hc_count, k)
        and block_output.shape[1] == hidden_size
        and hyper_input.shape[1] == k
        and hyper_input_normed.shape[1] == k
        and block_output.shape[0] == hyper_input.shape[0]
        and hyper_input_normed.shape[0] == hyper_input.shape[0]
        and hc_count & (hc_count - 1) == 0
        and 256 <= hidden_size <= 8192
        and hidden_size & (hidden_size - 1) == 0
        and (
            next_norm_weight is None
            or (
                next_norm_weight.is_floating_point()
                and next_norm_weight.is_contiguous()
                and next_norm_weight.numel() == k
            )
        )
    )


def hc_combine_xpu(
    block_output: torch.Tensor,
    hyper_input: torch.Tensor,
    hyper_input_normed: torch.Tensor,
    w_inject: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    next_norm_weight: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    inject_partials: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Combined streams, and with ``next_norm_weight`` their per-branch Gemma
    RMSNorm (else None).

    ``inject_partials`` ([rows, tiles, hc] fp32, from ``hc_mix_prefill_xpu``)
    replaces the inject dots over ``hyper_input_normed``, which then is not read:
    at prefill row counts that read is a quarter of the kernel's traffic."""
    rows = hyper_input.shape[0]
    out = torch.empty_like(hyper_input, memory_format=torch.contiguous_format)
    norm = next_norm_weight is not None
    normed = torch.empty_like(out) if norm else None
    if rows == 0:
        return out, normed
    # Few rows: more programs per row keep the card busy; each recomputes the
    # row's inject logits (B70, 8 rows: 3.3 us vs 16.9 for combine + norm).
    if rows < 64:
        branches_per_program = 1
    elif rows < 128:
        branches_per_program = min(2, hc_count)
    else:
        branches_per_program = hc_count
    partial_tiles = 0
    if inject_partials is not None:
        partial_tiles = inject_partials.shape[1]
        assert inject_partials.is_contiguous() and tuple(inject_partials.shape) == (
            rows,
            partial_tiles,
            hc_count,
        )
    _hc_combine_kernel[(rows, hc_count // branches_per_program)](
        block_output,
        hyper_input,
        hyper_input_normed,
        w_inject,
        inject_partials if inject_partials is not None else out,
        out,
        next_norm_weight if norm else out,
        normed if norm else out,
        block_output.stride(0),
        hyper_input.stride(0),
        hyper_input_normed.stride(0),
        out.stride(0),
        normed.stride(0) if norm else 0,
        eps,
        HC=hc_count,
        HS=hidden_size,
        BLOCK_K=min(4096, hc_count * hidden_size),
        BRANCHES_PER_PROGRAM=branches_per_program,
        NORM=norm,
        PARTIAL_TILES=partial_tiles,
        num_warps=16,
    )
    return out, normed
