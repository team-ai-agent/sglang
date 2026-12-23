"""FP4 E2M1 compressed-KV rows: packed nibbles plus one scale per block.

Two scale recipes share the kernels:

* per-16 E4M3 scales (``fp4_e4m3_block16``), the Qwen4 training recipe;
* per-32 UE8M0 power-of-two scales (``mxfp4``, OCP MXFP4), with the scale
  chosen as ``2 ** ceil(log2(amax / 6))`` so no element saturates.

Codes are ``[..., D // 2]`` uint8 (element ``2i`` in the low nibble), scales are
``[..., D // block]`` uint8 bit patterns.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def fp4_quant_blocks(
    v,
    D: tl.constexpr,
    BLK: tl.constexpr,
    AMAX_FLOOR: tl.constexpr,
    COMPRESSED_KV: tl.constexpr,
):
    vb = tl.reshape(v, (D // BLK, BLK))
    amax = tl.max(tl.abs(vb), axis=1)
    if COMPRESSED_KV:
        scale = tl.minimum(tl.maximum(amax * (1.0 / 6.0), 2.0**-9), 448.0)
        scale = scale.to(tl.float8e4nv).to(tl.float32)
        s = tl.div_rn(vb, scale[:, None])
    else:
        amax = tl.maximum(amax, AMAX_FLOOR) * (1.0 / 6.0)
        # ceil_pow2 on the IEEE bits, exact at powers of two
        bits = amax.to(tl.int32, bitcast=True)
        expo = ((bits >> 23) & 0xFF) - 127
        expo = expo + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        scale = ((expo + 127) << 23).to(tl.float32, bitcast=True)
        s = vb / scale[:, None]
    s = tl.minimum(tl.maximum(s, -6.0), 6.0)
    mag = tl.abs(s)
    step = tl.where(mag < 2.0, 0.5, tl.where(mag < 4.0, 1.0, 2.0))
    # torch.round is round-half-to-even; torch.sign(0) is 0
    sgn = tl.where(s > 0, 1.0, tl.where(s < 0, -1.0, 0.0))
    q = libdevice.rint(mag / step) * step * sgn
    return q, scale


MXFP4_SCALE_BLOCK = 32
# Smallest amax that keeps the UE8M0 scale a normal power of two.
_MXFP4_AMAX_FLOOR = tl.constexpr(6 * 2.0**-126)


@triton.jit
def _store_fp4_row(
    x_ptr,
    codes_ptr,
    scales_ptr,
    src,
    dst,
    D: tl.constexpr,
    SCALE_BLOCK: tl.constexpr,
    UE8M0: tl.constexpr,
):
    v = tl.load(x_ptr + src + tl.arange(0, D))
    if UE8M0:
        q, scale = fp4_quant_blocks(
            v.to(tl.float32), D, SCALE_BLOCK, _MXFP4_AMAX_FLOOR, False
        )
        # A power of two: its biased IEEE exponent is the UE8M0 byte.
        scale_byte = (scale.to(tl.int32, bitcast=True) >> 23) & 0xFF
    else:
        q, scale = fp4_quant_blocks(v.to(tl.float32), D, SCALE_BLOCK, 0.0, True)
        scale_byte = scale.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    a = tl.abs(q)
    mag = tl.where(a < 2.0, a * 2.0, tl.where(a < 4.0, a + 2.0, a * 0.5 + 4.0))
    code = mag.to(tl.int32) | tl.where(q < 0, 8, 0)
    lo, hi = tl.split(tl.reshape(code, (D // 2, 2)))
    tl.store(
        codes_ptr + dst * (D // 2) + tl.arange(0, D // 2), (lo | (hi << 4)).to(tl.uint8)
    )
    tl.store(
        scales_ptr + dst * (D // SCALE_BLOCK) + tl.arange(0, D // SCALE_BLOCK),
        scale_byte.to(tl.uint8),
    )


@triton.jit
def _store_compressed_kv_fp4_kernel(
    k_ptr,
    v_ptr,
    loc_ptr,
    k_codes_ptr,
    k_scales_ptr,
    v_codes_ptr,
    v_scales_ptr,
    k_stride_t,
    k_stride_h,
    v_stride_t,
    v_stride_h,
    H: tl.constexpr,
    D: tl.constexpr,
    HAS_V: tl.constexpr,
    SCALE_BLOCK: tl.constexpr,
    UE8M0: tl.constexpr,
):
    r = tl.program_id(0)
    t = (r // H).to(tl.int64)
    h = r % H
    dst = tl.load(loc_ptr + t).to(tl.int64) * H + h
    _store_fp4_row(
        k_ptr,
        k_codes_ptr,
        k_scales_ptr,
        t * k_stride_t + h * k_stride_h,
        dst,
        D,
        SCALE_BLOCK,
        UE8M0,
    )
    if HAS_V:
        _store_fp4_row(
            v_ptr,
            v_codes_ptr,
            v_scales_ptr,
            t * v_stride_t + h * v_stride_h,
            dst,
            D,
            SCALE_BLOCK,
            UE8M0,
        )


def _scale_recipe(ue8m0: bool) -> int:
    return MXFP4_SCALE_BLOCK if ue8m0 else 16


def _check_store(x, loc, codes, scales, scale_block):
    t, h, d = x.shape
    assert x.stride(2) == 1 and d % scale_block == 0 and d & (d - 1) == 0
    assert loc.numel() == t and codes.dtype == scales.dtype == torch.uint8
    assert codes.is_contiguous() and scales.is_contiguous()
    assert codes.shape[1:] == (h, d // 2) and scales.shape[1:] == (h, d // scale_block)


def store_compressed_kv_fp4(
    x: torch.Tensor,
    loc: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    ue8m0: bool = False,
) -> None:
    scale_block = _scale_recipe(ue8m0)
    _check_store(x, loc, codes, scales, scale_block)
    t, h, d = x.shape
    if t == 0:
        return
    _store_compressed_kv_fp4_kernel[(t * h,)](
        x,
        x,
        loc,
        codes,
        scales,
        codes,
        scales,
        x.stride(0),
        x.stride(1),
        x.stride(0),
        x.stride(1),
        H=h,
        D=d,
        HAS_V=False,
        SCALE_BLOCK=scale_block,
        UE8M0=ue8m0,
        num_warps=4,
    )


def store_compressed_kv_fp4_pair(
    k: torch.Tensor,
    v: torch.Tensor,
    loc: torch.Tensor,
    k_codes: torch.Tensor,
    k_scales: torch.Tensor,
    v_codes: torch.Tensor,
    v_scales: torch.Tensor,
    ue8m0: bool = False,
) -> None:
    scale_block = _scale_recipe(ue8m0)
    _check_store(k, loc, k_codes, k_scales, scale_block)
    _check_store(v, loc, v_codes, v_scales, scale_block)
    assert k.shape == v.shape
    t, h, d = k.shape
    if t == 0:
        return
    _store_compressed_kv_fp4_kernel[(t * h,)](
        k,
        v,
        loc,
        k_codes,
        k_scales,
        v_codes,
        v_scales,
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        H=h,
        D=d,
        HAS_V=True,
        SCALE_BLOCK=scale_block,
        UE8M0=ue8m0,
        num_warps=4,
    )


@triton.jit
def dequant_fp4_nibble(nib, scale_byte, UE8M0: tl.constexpr):
    """E2M1 code ``nib`` (int32, 0..15) times its block scale.

    A UE8M0 scale only shifts the exponent, so the BF16 result is assembled
    from bits: E2M1 ``(e, m)`` times ``2 ** (s - 127)`` has BF16 exponent field
    ``s - 1 + e`` and mantissa ``m`` when ``e > 0`` (``e == 0`` is 0 or 0.5).
    Exact for every scale the store writes (``s >= 1``). The E4M3 recipe
    returns fp32."""
    e = (nib >> 1) & 3
    if UE8M0:
        bits = ((scale_byte.to(tl.int32) - 1 + e) << 7) | tl.where(
            e > 0, (nib & 1) << 6, 0
        )
        bits = tl.where((nib & 7) == 0, 0, bits) | ((nib & 8) << 12)
        value = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)
    else:
        man = (nib & 1).to(tl.float32)
        mag = tl.where(
            e == 0, man * 0.5, (1.0 + man * 0.5) * tl.exp2((e - 1).to(tl.float32))
        )
        scale = scale_byte.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        value = tl.where((nib & 8) != 0, -mag, mag) * scale
    return value


@triton.jit
def dequant_kv_fp4(byte, high, scale_byte, UE8M0: tl.constexpr):
    """Dequantize the nibble of ``byte`` that ``high`` selects."""
    nib = tl.where(high, byte >> 4, byte & 15).to(tl.int32)
    return dequant_fp4_nibble(nib, scale_byte, UE8M0)


@triton.jit
def dequant_compressed_kv_fp4(byte, high, scale_byte):
    return dequant_kv_fp4(byte, high, scale_byte, False)


@triton.jit
def _dequantize_compressed_kv_fp4_kernel(
    codes_ptr,
    scales_ptr,
    out_ptr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    SCALE_BLOCK: tl.constexpr,
    UE8M0: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    byte = tl.load(codes_ptr + row * (D // 2) + cols // 2, mask=mask, other=0)
    scale_byte = tl.load(
        scales_ptr + row * (D // SCALE_BLOCK) + cols // SCALE_BLOCK,
        mask=mask,
        other=0,
    )
    value = dequant_kv_fp4(byte, (cols % 2) == 1, scale_byte, UE8M0)
    tl.store(out_ptr + row * D + cols, value, mask=mask)


_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def is_ue8m0_scale(scales: torch.Tensor) -> bool:
    """MXFP4 scales are typed ``float8_e8m0fnu``; per-16 scales are E4M3 bytes."""
    return scales.dtype == getattr(torch, "float8_e8m0fnu", None)


def dequantize_compressed_kv_fp4(
    codes: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    ue8m0 = is_ue8m0_scale(scales)
    scale_block = _scale_recipe(ue8m0)
    codes = codes.view(torch.uint8)
    dim = codes.shape[-1] * 2
    assert scales.shape[:-1] == codes.shape[:-1]
    assert scales.shape[-1] * scale_block == dim
    if codes.is_cuda or codes.is_xpu:
        out = torch.empty((*codes.shape[:-1], dim), dtype=dtype, device=codes.device)
        rows = out.numel() // dim
        if rows:
            _dequantize_compressed_kv_fp4_kernel[(rows,)](
                codes.reshape(rows, dim // 2).contiguous(),
                scales.view(torch.uint8).reshape(rows, dim // scale_block).contiguous(),
                out,
                D=dim,
                BLOCK=triton.next_power_of_2(dim),
                SCALE_BLOCK=scale_block,
                UE8M0=ue8m0,
            )
        return out
    nibbles = torch.stack([codes & 15, codes >> 4], dim=-1).flatten(-2).long()
    table = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=codes.device)
    values = table[nibbles & 7] * torch.where(nibbles >= 8, -1.0, 1.0)
    if ue8m0:
        scale = torch.exp2(scales.view(torch.uint8).float() - 127.0)
    else:
        scale = scales.view(torch.float8_e4m3fn).float()
    return (values * scale.repeat_interleave(scale_block, dim=-1)).to(dtype)
