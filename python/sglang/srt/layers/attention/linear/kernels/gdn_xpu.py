from functools import lru_cache

import torch
from sgl_kernel import gated_delta_rule, gated_delta_rule_verify
from sgl_kernel.mamba import (
    causal_conv1d_fn_xpu,
    causal_conv1d_update_verify_xpu,
    causal_conv1d_update_xpu,
)

from sglang.kernels.ops.attention.linear.fused_gdn_gating import fused_gdn_gating
from sglang.srt.environ import envs
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel


def causal_conv1d_verify_xpu(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    activation: str | None,
    *,
    conv_state_indices: torch.Tensor,
    intermediate_conv_window: torch.Tensor,
    intermediate_state_indices: torch.Tensor,
    retrieve_next_token: torch.Tensor | None,
    retrieve_next_sibling: torch.Tensor | None,
    retrieve_parent_token: torch.Tensor | None,
) -> torch.Tensor:
    return causal_conv1d_update_verify_xpu(
        x,
        conv_state,
        weight,
        intermediate_conv_window,
        intermediate_state_indices,
        retrieve_next_token,
        retrieve_next_sibling,
        retrieve_parent_token,
        bias=bias,
        activation=activation,
        cache_indices=conv_state_indices,
    )


@lru_cache(maxsize=1)
def _has_conv1d_fwd_out() -> bool:
    return hasattr(torch.ops.sgl_kernel, "causal_conv1d_fwd_out")


@lru_cache(maxsize=1)
def _has_conv1d_fwd_split() -> bool:
    return hasattr(torch.ops.sgl_kernel, "causal_conv1d_fwd_split")


def _covers_all_tokens(x: torch.Tensor, seq_lens_cpu) -> bool:
    return seq_lens_cpu is not None and int(sum(seq_lens_cpu)) == x.shape[-1]


def causal_conv1d_split_xpu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    widths: tuple[int, ...],
    *,
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    activation: str | None,
    seq_lens_cpu,
) -> list[torch.Tensor] | None:
    """Varlen prefill conv1d of ``x`` [dim, tokens] into per-width outputs.

    Channels go, in order, to contiguous [tokens, width] tensors (the GDN
    q / k / v), so the split copy after the conv is gone; values are bitwise
    those of the in-place op. ``x`` may be a strided view of the input
    projection. Returns None when the sgl-kernel op is missing or the
    sequences do not cover every token (those columns would stay unwritten).
    """
    if not (
        _has_conv1d_fwd_split()
        and query_start_loc is not None
        and sum(widths) == x.shape[0]
        and _covers_all_tokens(x, seq_lens_cpu)
    ):
        return None
    outs = [x.new_empty(x.shape[1], width) for width in widths]
    torch.ops.sgl_kernel.causal_conv1d_fwd_split(
        x,
        weight,
        bias,
        conv_states,
        query_start_loc,
        cache_indices,
        has_initial_state,
        activation in ["silu", "swish"],
        -1,
        outs,
    )
    return outs


def causal_conv1d_fn_xpu_dispatch(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    conv_states: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    cache_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    activation: str | None = "silu",
    pad_slot_id: int = -1,
    **kwargs,
) -> torch.Tensor:
    """Prefill conv1d into a fresh tensor instead of in place over ``x``.

    In place, a time-tiled launch (long prefill chunks) computes into scratch
    and copies the whole [dim, tokens] result back into ``x``: 120 us of a 4K
    chunk at TP2 on B70, every GDN layer. Same kernel and values either way.
    Batches whose sequences do not cover every token of ``x`` stay in place:
    the out-of-place op leaves those columns unwritten.
    """
    if not (
        _has_conv1d_fwd_out() and _covers_all_tokens(x, kwargs.get("seq_lens_cpu"))
    ):
        return causal_conv1d_fn_xpu(
            x,
            weight,
            bias,
            conv_states,
            query_start_loc,
            cache_indices,
            has_initial_state,
            activation,
            pad_slot_id,
            **kwargs,
        )
    out = torch.empty_like(x)
    torch.ops.sgl_kernel.causal_conv1d_fwd_out(
        x,
        weight,
        bias,
        conv_states,
        query_start_loc,
        cache_indices,
        has_initial_state,
        activation in ["silu", "swish"],
        pad_slot_id,
        out,
    )
    return out


def causal_conv1d_update_xpu_dispatch(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    **kwargs,
) -> torch.Tensor:
    if "intermediate_conv_window" in kwargs:
        return causal_conv1d_verify_xpu(
            x, conv_state, weight, bias, activation, **kwargs
        )
    return causal_conv1d_update_xpu(x, conv_state, weight, bias, activation, **kwargs)


# The SYCL `gated_delta_rule` prefill walks tokens one at a time (one work-group
# per head), so its cost grows with the chunk and does not use XMX. From about
# 512 tokens the Triton chunk algorithm (DPAS tl.dot) is faster on B70: a 4K
# chunk at 16 V heads takes 9.1 ms per layer recurrent vs 1.9 ms chunked.
# SGLANG_XPU_GDN_CHUNK_PREFILL_MIN_TOKENS=0 keeps every prefill on the SYCL
# recurrence.
_CHUNK_PREFILL_MIN_TOKENS = envs.SGLANG_XPU_GDN_CHUNK_PREFILL_MIN_TOKENS.get()


class XpuGDNKernel(TritonGDNKernel):
    """Standalone SYCL GDN recurrence, with Triton for unsupported prefill modes."""

    # Its XPU verify kernels keep batch-position scratch.
    supports_request_scratch = False

    supports_packed_decode = False
    supports_strided_target_verify_qkv = False
    defers_prefill_gates = True

    @staticmethod
    def _tokens(x: torch.Tensor) -> torch.Tensor:
        return x.reshape(-1, x.shape[-2], x.shape[-1]).contiguous()

    def decode(
        self,
        q,
        k,
        v,
        a,
        b,
        *,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        query_start_loc,
        **kwargs,
    ):
        out = v.new_empty(v.shape)
        gated_delta_rule(
            out.reshape(-1, *out.shape[-2:]),
            self._tokens(q),
            self._tokens(k),
            self._tokens(v),
            b,
            a,
            A_log,
            dt_bias,
            ssm_states,
            query_start_loc,
            cache_indices.clamp(min=0),
            num_prefills=0,
            num_decodes=cache_indices.numel(),
        )
        return out

    def extend(
        self,
        q,
        k,
        v,
        g,
        beta,
        *,
        ssm_states,
        cache_indices,
        query_start_loc,
        **kwargs,
    ):
        a, b = kwargs.get("a"), kwargs.get("b")
        num_tokens = q.numel() // (q.shape[-1] * q.shape[-2])
        if (
            a is None
            or b is None
            or 0 < _CHUNK_PREFILL_MIN_TOKENS <= num_tokens
            or not kwargs.get("inplace_update", True)
            or kwargs.get("track_state") is not None
            or kwargs.get("needs_track_state", False)
        ):
            if g is None:
                g, beta = fused_gdn_gating(kwargs["A_log"], a, b, kwargs["dt_bias"])
            return super().extend(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                **kwargs,
            )
        out = v.new_empty(v.shape)
        gated_delta_rule(
            out.reshape(-1, *out.shape[-2:]),
            self._tokens(q),
            self._tokens(k),
            self._tokens(v),
            # Strided views of the BA projection on the strided prefill path.
            b.contiguous(),
            a.contiguous(),
            kwargs["A_log"],
            kwargs["dt_bias"],
            ssm_states,
            query_start_loc,
            cache_indices,
            num_prefills=cache_indices.numel(),
            num_decodes=0,
            has_initial_state=kwargs["extend_prefix_lens"] > 0,
        )
        return out, None, None

    def target_verify(
        self,
        A_log,
        dt_bias,
        q,
        k,
        v,
        a,
        b,
        *,
        ssm_states,
        cache_indices,
        query_start_loc,
        intermediate_states_buffer,
        intermediate_state_indices,
        cache_steps,
        retrieve_parent_token,
        **kwargs,
    ):
        out = v.new_empty(v.shape)
        # Padded graph replays carry -1 slots; the seed-state load is unguarded.
        num_seqs = query_start_loc.numel() - 1
        seed_indices = cache_indices[:num_seqs].clamp(min=0)
        gated_delta_rule_verify(
            out.reshape(-1, *out.shape[-2:]),
            self._tokens(q),
            self._tokens(k),
            self._tokens(v),
            b,
            a,
            A_log,
            dt_bias,
            ssm_states,
            seed_indices,
            intermediate_states_buffer,
            intermediate_state_indices[:num_seqs],
            cache_steps,
            retrieve_parent_token=retrieve_parent_token,
        )
        return out
