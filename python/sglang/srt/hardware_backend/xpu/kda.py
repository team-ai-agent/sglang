"""XPU safe-gate recurrence for one-token decode and short, trimmed prompts."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["tokens"])
def _update(
    Q,
    K,
    V,
    G,
    B,
    A,
    Bias,
    Pool,
    Slots,
    Starts,
    Out,
    sq,
    sk,
    sv,
    capacity,
    lower,
    H: tl.constexpr,
    tokens,
    BV: tl.constexpr,
):
    # One workgroup owns BV value rows of a single head for the entire sequence.
    seq = tl.program_id(2).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    slot = tl.load(Slots + seq).to(tl.int64)
    first = tl.load(Starts + seq).to(tl.int64)
    last = tl.load(Starts + seq + 1).to(tl.int64)
    valid = (
        (slot >= 0)
        & (slot < capacity)
        & (first == seq * tokens)
        & (last == first + tokens)
    )
    j = tl.arange(0, 128)
    i = tl.program_id(0).to(tl.int64) * BV + tl.arange(0, BV)
    ptr = Pool + ((slot * H + h) * 128 + i[:, None]) * 128 + j[None, :]
    state = tl.load(ptr, valid, 0.0)
    a = tl.exp(tl.load(A + h))
    bias = tl.load(Bias + h * 128 + j)
    for t in tl.range(0, tokens):
        row = seq * tokens + t
        q = tl.load(Q + row * sq + h * 128 + j).to(tl.float32)
        k = tl.load(K + row * sk + h * 128 + j).to(tl.float32)
        v = tl.load(V + row * sv + h * 128 + i).to(tl.float32)
        q *= tl.rsqrt(tl.sum(q * q, 0) + 1e-6)
        k *= tl.rsqrt(tl.sum(k * k, 0) + 1e-6)
        g = tl.load(G + (row * H + h) * 128 + j).to(tl.float32)
        beta = tl.sigmoid(tl.load(B + row * H + h).to(tl.float32))
        decay = tl.exp(lower * tl.sigmoid((g + bias) * a))
        state *= decay[None, :]
        residual = (v - tl.sum(state * k[None, :], 1)) * beta
        state += residual[:, None] * k[None, :]
        output = tl.sum(state * q[None, :], 1) * (128.0**-0.5)
        tl.store(
            Out + (row * H + h) * 128 + i, tl.where(valid, output, 0.0).to(tl.bfloat16)
        )
    tl.store(ptr, state, valid)


def try_recurrent(q, k, v, g, beta, state, slots, starts, log_a, bias, lower_bound):
    """Return None for layouts not covered by the FP32 [slot,H,V,K] update."""
    if (
        torch.compiler.is_compiling()
        or q.device.type != "xpu"
        or q.ndim != 4
        or q.shape[0] != 1
        or q.shape[-1] != 128
        or not q.numel()
        or lower_bound is None
        or not -5 <= lower_bound < 0
    ):
        return None
    tokens, heads = q.shape[1:3]
    if not (
        all(
            x is not None and x.device == q.device
            for x in (k, v, g, beta, state, slots, starts, log_a, bias)
        )
        and all(
            x.shape == q.shape
            and x.dtype == torch.bfloat16
            and x.stride()[-2:] == (128, 1)
            for x in (q, k, v)
        )
        and g.numel() == q.numel()
        and beta.numel() == tokens * heads
        and g.dtype in (torch.bfloat16, torch.float32)
        and beta.dtype in (torch.bfloat16, torch.float32)
        and state.shape[1:] == (heads, 128, 128)
        and state.dtype == log_a.dtype == bias.dtype == torch.float32
        and log_a.numel() == heads
        and bias.numel() == heads * 128
        and slots.ndim == 1
        and slots.numel() in (1, tokens)
        and starts.shape == (slots.numel() + 1,)
        and starts.dtype in (torch.int32, torch.int64)
        and slots.dtype in (torch.int32, torch.int64)
        and all(x.is_contiguous() for x in (state, slots, starts, log_a, bias))
    ):
        return None
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    with torch.xpu.device(q.device):
        # Keep both key reductions within one subgroup, with two rows per tile.
        _update[(64, heads, slots.numel())](
            q,
            k,
            v,
            g.contiguous(),
            beta.contiguous(),
            log_a,
            bias,
            state,
            slots,
            starts,
            out,
            q.stride(1),
            k.stride(1),
            v.stride(1),
            state.shape[0],
            float(lower_bound),
            heads,
            tokens // slots.numel(),
            2,
            num_warps=1,
        )
    return out
