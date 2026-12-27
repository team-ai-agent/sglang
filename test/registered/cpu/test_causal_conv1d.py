import unittest
from typing import Optional

import sgl_kernel  # noqa: F401
import torch
import torch.nn.functional as F

from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
    track_mamba_states_all_layers,
    track_mamba_states_if_needed,
)
from sglang.srt.layers.attention.mamba.causal_conv1d import (
    causal_conv1d_fn,
)
from sglang.srt.layers.attention.mamba.causal_conv1d import (
    causal_conv1d_update as causal_conv1d_update_fn,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import parametrize, precision
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=7, suite="extra-test-cpu-intel")

causal_conv1d_weight_pack = torch.ops.sgl_kernel.causal_conv1d_weight_pack
causal_conv1d_fwd = torch.ops.sgl_kernel.causal_conv1d_fwd_cpu
causal_conv1d_update = torch.ops.sgl_kernel.causal_conv1d_update_cpu


torch.manual_seed(1234)

PAD_SLOT_ID = -1


def causal_conv1d_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    initial_states: Optional[torch.Tensor] = None,
    return_final_states: bool = False,
    final_states_out: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
):
    """
    x: (batch, dim, seqlen)
    weight: (dim, width)
    bias: (dim,)
    initial_states: (batch, dim, width - 1)
    final_states_out: (batch, dim, width - 1)

    out: (batch, dim, seqlen)
    """
    if activation not in [None, "silu", "swish"]:
        raise NotImplementedError("activation must be None, silu, or swish")
    dtype_in = x.dtype
    x = x.to(weight.dtype)
    seqlen = x.shape[-1]
    dim, width = weight.shape
    if initial_states is None:
        out = F.conv1d(x, weight.unsqueeze(1), bias, padding=width - 1, groups=dim)
    else:
        x = torch.cat([initial_states, x], dim=-1)
        out = F.conv1d(x, weight.unsqueeze(1), bias, padding=0, groups=dim)
    out = out[..., :seqlen]
    if return_final_states:
        final_states = F.pad(x, (width - 1 - x.shape[-1], 0)).to(
            dtype_in
        )  # (batch, dim, width - 1)
        if final_states_out is not None:
            final_states_out.copy_(final_states)
        else:
            final_states_out = final_states
    out = (out if activation is None else F.silu(out)).to(dtype=dtype_in)
    return (out, None) if not return_final_states else (out, final_states_out)


def causal_conv1d_update_ref(
    x, conv_state, weight, bias=None, activation=None, cache_seqlens=None
):
    """
    x: (batch, dim) or (batch, dim, seqlen)
    conv_state: (batch, dim, state_len), where state_len >= width - 1
    weight: (dim, width)
    bias: (dim,)
    cache_seqlens: (batch,), dtype int32.
        If not None, the conv_state is treated as a circular buffer.
        The conv_state will be updated by copying x to the
        conv_state starting at the index
        @cache_seqlens % state_len before performing the convolution.

    out: (batch, dim) or (batch, dim, seqlen)
    """
    if activation not in [None, "silu", "swish"]:
        raise NotImplementedError("activation must be None, silu, or swish")

    x = x.unsqueeze(-1)
    batch, dim, seqlen = x.shape
    width = weight.shape[1]
    state_len = conv_state.shape[-1]

    dtype_in = x.dtype
    x_new = torch.cat([conv_state, x], dim=-1)
    conv_state.copy_(x_new[:, :, -state_len:])
    out = F.conv1d(
        x_new.to(weight.dtype), weight.unsqueeze(1), bias, padding=0, groups=dim
    )[:, :, -seqlen:]

    out = out.squeeze(-1)
    return (out if activation is None else F.silu(out)).to(dtype=dtype_in)


class TestCausalConv1d(CustomTestCase):
    activation = "silu"

    @parametrize(
        batch=[1, 1024],
        dim=[96, 512],
        seqlen=[2, 36],
        width=[3, 4],
        has_bias=[True, False],
        has_initial_state=[True, False],
    )
    def test_causal_conv1d(
        self,
        batch,
        dim,
        seqlen,
        width,
        has_bias,
        has_initial_state,
        dtype=torch.bfloat16,
        prepack=True,
    ):
        x = torch.randn(batch, seqlen, dim).to(dtype).transpose_(-1, -2)
        weight = torch.randn(dim, width).to(dtype)
        bias = torch.randn(dim).to(dtype) if has_bias else None

        if has_initial_state:
            initial_states = torch.randn(batch, dim, width - 1, dtype=dtype)
            has_initial_state_tensor = torch.ones(batch, dtype=torch.bool)
        else:
            initial_states = None
            has_initial_state_tensor = None

        packed_weight = causal_conv1d_weight_pack(weight) if prepack else weight

        out_ref, final_states_ref = causal_conv1d_ref(
            x,
            weight,
            bias,
            initial_states,
            return_final_states=has_initial_state,
            activation=self.activation,
        )

        out = causal_conv1d_fwd(
            x,
            packed_weight,
            bias,
            initial_states,
            None,
            None,
            has_initial_state_tensor,
            self.activation in ["silu"],
            PAD_SLOT_ID,
            prepack,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(out_ref, out, atol=atol, rtol=rtol)
        torch.testing.assert_close(
            final_states_ref, initial_states, atol=atol, rtol=rtol
        )

    @parametrize(
        batch=[11],
        dim=[96],
        max_seqlen=[66],
        width=[3, 4],
    )
    def test_causal_conv1d_varlen(
        self,
        batch,
        dim,
        max_seqlen,
        width,
        has_bias=False,
        dtype=torch.bfloat16,
        prepack=False,
    ):
        total_entries = batch + 3

        seqlens = torch.randint(1, max_seqlen, (batch + 1,))
        seqlens[0] = 0
        # 1 or 2 must test
        seqlens[-2] = 2

        query_start_loc = torch.cumsum(seqlens, dim=0).to(torch.int32)

        seqlen = query_start_loc[-1].item()
        x = torch.randn(seqlen, dim, dtype=dtype).transpose_(-1, -2)
        weight = torch.randn(dim, width, dtype=dtype)
        bias = torch.randn(dim, dtype=dtype) if has_bias else None

        final_states = torch.randn(total_entries, dim, width - 1, dtype=dtype)
        final_states_ref = final_states.clone()

        has_initial_states = torch.randint(0, 2, (batch,), dtype=torch.bool).fill_(
            False
        )
        state_indices = torch.randperm(total_entries, dtype=torch.int32)[:batch]

        out_ref = []
        out_ref_b = []

        return_final_states = final_states is not None
        splits = torch.split(x, seqlens[1:].tolist(), dim=1)
        for i, x_s in enumerate(splits):
            out_ref_b.append(
                causal_conv1d_ref(
                    x_s.unsqueeze(0),
                    weight,
                    bias,
                    activation=self.activation,
                    return_final_states=return_final_states,
                    final_states_out=(
                        final_states_ref[state_indices[i]].unsqueeze(0)
                        if return_final_states
                        else None
                    ),
                    initial_states=(
                        final_states_ref[state_indices[i]].unsqueeze(0)
                        if has_initial_states[i]
                        else None
                    ),
                )
            )
        out_ref.append(torch.cat([t[0] for t in out_ref_b], dim=2))
        out_ref_tensor = torch.cat(out_ref, dim=0).squeeze(0)

        out = causal_conv1d_fwd(
            x,
            weight,
            bias,
            final_states,
            query_start_loc,
            state_indices,
            has_initial_states,
            self.activation in ["silu"],
            PAD_SLOT_ID,
            prepack,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(out_ref_tensor, out, atol=atol, rtol=rtol)
        torch.testing.assert_close(final_states_ref, final_states, atol=atol, rtol=rtol)

    @parametrize(
        dim=[96],
        width=[4],
        has_bias=[True, False],
        prepack=[False, True],
    )
    def test_causal_conv1d_varlen_mixed_initial_states(
        self, dim, width, has_bias, prepack, dtype=torch.bfloat16
    ):
        # Mixed cache hits (has_initial_state=True) and misses (False), including
        # seqlen=1 on both sides, to exercise the cached-state branch of
        # causal_conv1d_fwd_varlen_kernel_impl. Checks both output and cache.
        seqlens_list = [1, 5, 1, 2, 17, 3, 1, 40]
        has_initial_list = [True, False, False, True, True, False, True, False]
        batch = len(seqlens_list)
        total_entries = batch + 3

        seqlens = torch.tensor([0] + seqlens_list)
        query_start_loc = torch.cumsum(seqlens, dim=0).to(torch.int32)
        seqlen = query_start_loc[-1].item()

        x = torch.randn(seqlen, dim, dtype=dtype).transpose_(-1, -2)
        weight = torch.randn(dim, width, dtype=dtype)
        bias = torch.randn(dim, dtype=dtype) if has_bias else None
        packed_weight = causal_conv1d_weight_pack(weight) if prepack else weight

        conv_states = torch.randn(total_entries, dim, width - 1, dtype=dtype)
        conv_states_ref = conv_states.clone()
        has_initial_states = torch.tensor(has_initial_list, dtype=torch.bool)
        state_indices = torch.randperm(total_entries, dtype=torch.int32)[:batch]

        out_ref_list = []
        for i, x_s in enumerate(torch.split(x, seqlens_list, dim=1)):
            idx = state_indices[i]
            init = (
                conv_states_ref[idx].unsqueeze(0).clone()
                if has_initial_states[i]
                else None
            )
            out_s, _ = causal_conv1d_ref(
                x_s.unsqueeze(0),
                weight,
                bias,
                initial_states=init,
                return_final_states=True,
                final_states_out=conv_states_ref[idx].unsqueeze(0),
                activation=self.activation,
            )
            out_ref_list.append(out_s[0])
        out_ref = torch.cat(out_ref_list, dim=-1)

        out = causal_conv1d_fwd(
            x,
            packed_weight,
            bias,
            conv_states,
            query_start_loc,
            state_indices,
            has_initial_states,
            self.activation in ["silu"],
            PAD_SLOT_ID,
            prepack,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(out_ref, out, atol=atol, rtol=rtol)
        torch.testing.assert_close(conv_states_ref, conv_states, atol=atol, rtol=rtol)

    @parametrize(
        dim=[96],
        seqlen=[1, 7],
        width=[4],
    )
    def test_causal_conv1d_fwd_pad_slot(
        self, dim, seqlen, width, dtype=torch.bfloat16, prepack=True
    ):
        batch = 5
        total_entries = 6
        x = torch.randn(batch, seqlen, dim, dtype=dtype).transpose_(-1, -2)
        weight = torch.randn(dim, width, dtype=dtype)
        bias = torch.randn(dim, dtype=dtype)
        packed_weight = causal_conv1d_weight_pack(weight) if prepack else weight

        conv_states = torch.randn(total_entries, dim, width - 1, dtype=dtype)
        conv_states_ref = conv_states.clone()
        state_indices = torch.tensor(
            [2, PAD_SLOT_ID, 0, PAD_SLOT_ID, 4], dtype=torch.int32
        )
        has_initial_states = torch.tensor(
            [True, True, False, False, True], dtype=torch.bool
        )

        out_ref = torch.zeros_like(x)
        for i in range(batch):
            idx = int(state_indices[i].item())
            if idx == PAD_SLOT_ID:
                continue
            init = (
                conv_states_ref[idx].unsqueeze(0).clone()
                if has_initial_states[i]
                else None
            )
            out_s, _ = causal_conv1d_ref(
                x[i : i + 1],
                weight,
                bias,
                initial_states=init,
                return_final_states=True,
                final_states_out=conv_states_ref[idx].unsqueeze(0),
                activation=self.activation,
            )
            out_ref[i] = out_s[0]

        out = causal_conv1d_fwd(
            x,
            packed_weight,
            bias,
            conv_states,
            None,
            state_indices,
            has_initial_states,
            self.activation in ["silu"],
            PAD_SLOT_ID,
            prepack,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(out_ref, out, atol=atol, rtol=rtol)
        torch.testing.assert_close(conv_states_ref, conv_states, atol=atol, rtol=rtol)

        # Out-of-range conv_state_indices must raise RuntimeError.
        for bad_idx in (total_entries, -2):
            bad_indices = state_indices.clone()
            bad_indices[0] = bad_idx
            with self.assertRaises(RuntimeError):
                causal_conv1d_fwd(
                    x,
                    packed_weight,
                    bias,
                    conv_states,
                    None,
                    bad_indices,
                    has_initial_states,
                    self.activation in ["silu"],
                    PAD_SLOT_ID,
                    prepack,
                )

    @parametrize(
        dim=[96],
        width=[4],
    )
    def test_causal_conv1d_varlen_pad_slot(
        self, dim, width, dtype=torch.bfloat16, prepack=True
    ):
        seqlens_list = [1, 4, 1, 35, 2]
        has_initial_list = [True, False, True, False, True]
        state_indices_list = [3, PAD_SLOT_ID, 1, PAD_SLOT_ID, 5]
        total_entries = 6

        seqlens = torch.tensor([0] + seqlens_list)
        query_start_loc = torch.cumsum(seqlens, dim=0).to(torch.int32)
        seqlen = query_start_loc[-1].item()

        x = torch.randn(seqlen, dim, dtype=dtype).transpose_(-1, -2)
        weight = torch.randn(dim, width, dtype=dtype)
        bias = torch.randn(dim, dtype=dtype)
        packed_weight = causal_conv1d_weight_pack(weight) if prepack else weight

        conv_states = torch.randn(total_entries, dim, width - 1, dtype=dtype)
        conv_states_ref = conv_states.clone()
        has_initial_states = torch.tensor(has_initial_list, dtype=torch.bool)
        state_indices = torch.tensor(state_indices_list, dtype=torch.int32)

        out_ref_list = []
        for i, x_s in enumerate(torch.split(x, seqlens_list, dim=1)):
            idx = state_indices_list[i]
            if idx == PAD_SLOT_ID:
                out_ref_list.append(torch.zeros_like(x_s))
                continue
            init = (
                conv_states_ref[idx].unsqueeze(0).clone()
                if has_initial_states[i]
                else None
            )
            out_s, _ = causal_conv1d_ref(
                x_s.unsqueeze(0),
                weight,
                bias,
                initial_states=init,
                return_final_states=True,
                final_states_out=conv_states_ref[idx].unsqueeze(0),
                activation=self.activation,
            )
            out_ref_list.append(out_s[0])
        out_ref = torch.cat(out_ref_list, dim=-1)

        out = causal_conv1d_fwd(
            x,
            packed_weight,
            bias,
            conv_states,
            query_start_loc,
            state_indices,
            has_initial_states,
            self.activation in ["silu"],
            PAD_SLOT_ID,
            prepack,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(out_ref, out, atol=atol, rtol=rtol)
        torch.testing.assert_close(conv_states_ref, conv_states, atol=atol, rtol=rtol)

        # Out-of-range conv_state_indices must raise RuntimeError.
        for bad_idx in (total_entries, -2):
            bad_indices = state_indices.clone()
            bad_indices[2] = bad_idx
            with self.assertRaises(RuntimeError):
                causal_conv1d_fwd(
                    x,
                    packed_weight,
                    bias,
                    conv_states,
                    query_start_loc,
                    bad_indices,
                    has_initial_states,
                    self.activation in ["silu"],
                    PAD_SLOT_ID,
                    prepack,
                )

    @parametrize(
        dim=[96],
        width=[4],
    )
    def test_causal_conv1d_update_pad_slot(
        self, dim, width, dtype=torch.bfloat16, prepack=True
    ):
        batch = 5
        total_entries = 6
        x = torch.randn(batch, dim, dtype=dtype)
        weight = torch.randn(dim, width, dtype=dtype)
        bias = torch.randn(dim, dtype=dtype)
        packed_weight = causal_conv1d_weight_pack(weight) if prepack else weight

        conv_state = torch.randn(total_entries, dim, width - 1, dtype=dtype)
        conv_state_ref = conv_state.clone()
        conv_state_indices = torch.tensor(
            [4, PAD_SLOT_ID, 1, PAD_SLOT_ID, 2], dtype=torch.int32
        )

        valid_mask = conv_state_indices != PAD_SLOT_ID
        valid_indices = conv_state_indices[valid_mask]
        valid_states_ref = conv_state_ref[valid_indices].clone()
        out_valid_ref = causal_conv1d_update_ref(
            x[valid_mask], valid_states_ref, weight, bias, activation=self.activation
        )
        conv_state_ref[valid_indices] = valid_states_ref
        out_ref = torch.zeros_like(x)
        out_ref[valid_mask] = out_valid_ref

        out = causal_conv1d_update(
            x,
            conv_state,
            packed_weight,
            bias,
            self.activation in ["silu"],
            None,
            conv_state_indices,
            PAD_SLOT_ID,
            prepack,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(out_ref, out, atol=atol, rtol=rtol)
        torch.testing.assert_close(conv_state_ref, conv_state, atol=atol, rtol=rtol)

        # Out-of-range conv_state_indices must raise RuntimeError.
        for bad_idx in (total_entries, -2):
            bad_indices = conv_state_indices.clone()
            bad_indices[0] = bad_idx
            with self.assertRaises(RuntimeError):
                causal_conv1d_update(
                    x,
                    conv_state,
                    packed_weight,
                    bias,
                    self.activation in ["silu"],
                    None,
                    bad_indices,
                    PAD_SLOT_ID,
                    prepack,
                )

    @parametrize(
        batch=[11],
        dim=[32, 64, 96],
        width=[3, 4],
    )
    def test_causal_conv1d_update(
        self, batch, dim, width, has_bias=False, dtype=torch.bfloat16, prepack=True
    ):
        x = torch.randn(batch, dim).to(dtype)
        conv_state = torch.randn(batch, dim, width - 1, dtype=dtype)
        weight = torch.randn(dim, width).to(dtype)
        bias = torch.randn(dim).to(dtype) if has_bias else None

        packed_weight = causal_conv1d_weight_pack(weight) if prepack else weight

        conv_state_ref = conv_state.clone()
        out_ref = causal_conv1d_update_ref(
            x, conv_state_ref, weight, bias, activation=self.activation
        )

        cache_seqlens = None
        conv_state_indices = None
        out = causal_conv1d_update(
            x,
            conv_state,
            packed_weight,
            bias,
            self.activation in ["silu"],
            cache_seqlens,
            conv_state_indices,
            PAD_SLOT_ID,
            prepack,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(out_ref, out, atol=atol, rtol=rtol)
        torch.testing.assert_close(conv_state_ref, conv_state, atol=atol, rtol=rtol)

    @parametrize(
        batch=[7],
        dim=[96],
        width=[3, 4],
    )
    def test_causal_conv1d_update_with_batch_gather(
        self, batch, dim, width, has_bias=False, dtype=torch.bfloat16, prepack=True
    ):
        total_entries = batch + 3

        x = torch.randn(batch, dim).to(dtype=dtype)

        conv_state_indices = torch.randperm(total_entries)[:batch].to(dtype=torch.int32)
        conv_state = torch.randn(total_entries, dim, width - 1, dtype=dtype)

        weight = torch.randn(dim, width).to(dtype=dtype)
        bias = torch.randn(dim).to(dtype=dtype) if has_bias else None
        conv_state_ref = conv_state[conv_state_indices, :]

        packed_weight = causal_conv1d_weight_pack(weight) if prepack else weight

        out_ref = causal_conv1d_update_ref(
            x, conv_state_ref, weight, bias, activation=self.activation
        )

        cache_seqlens = None
        out = causal_conv1d_update(
            x,
            conv_state,
            packed_weight,
            bias,
            self.activation in ["silu"],
            cache_seqlens,
            conv_state_indices,
            PAD_SLOT_ID,
            prepack,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(out_ref, out, atol=atol, rtol=rtol)
        torch.testing.assert_close(
            conv_state_ref, conv_state[conv_state_indices, :], atol=atol, rtol=rtol
        )

    @parametrize(
        dim=[17, 37, 64, 77, 109],
        width=[3, 4],
        prepack=[True, False],
        silu=[True, False],
        amx_layout=[True, False],
    )
    def test_causal_conv1d_dim_tail_fwd_and_update(
        self, dim, width, prepack, silu, amx_layout
    ):
        dtype = torch.bfloat16
        batch = 4
        seqlen = 35
        x = torch.randn(batch, seqlen, dim, dtype=dtype).transpose(-1, -2)
        weight = torch.randn(dim, width, dtype=dtype)
        bias = torch.randn(dim, dtype=dtype)
        packed_weight = causal_conv1d_weight_pack(weight) if prepack else weight

        if amx_layout:
            state = torch.randn(batch, width - 1, dim, dtype=dtype).transpose(1, 2)
        else:
            state = torch.randn(batch, dim, width - 1, dtype=dtype)
        state_ref = state.clone()
        has_init = torch.tensor([True, False, True, False], dtype=torch.bool)
        activation = "silu" if silu else None

        out_ref_list = []
        for b in range(batch):
            o_b, _ = causal_conv1d_ref(
                x[b : b + 1],
                weight,
                bias,
                initial_states=state_ref[b : b + 1] if has_init[b] else None,
                return_final_states=True,
                final_states_out=state_ref[b : b + 1],
                activation=activation,
            )
            out_ref_list.append(o_b)
        out_ref = torch.cat(out_ref_list, dim=0)

        out = causal_conv1d_fwd(
            x,
            packed_weight,
            bias,
            state,
            None,
            None,
            has_init,
            silu,
            PAD_SLOT_ID,
            prepack,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(out_ref, out, atol=atol, rtol=rtol)
        torch.testing.assert_close(state_ref, state, atol=atol, rtol=rtol)

        # Follow-up single-step decode update on the same state (including dim tails)
        x_step = torch.randn(batch, dim, dtype=dtype)
        out_step_ref = causal_conv1d_update_ref(
            x_step, state_ref, weight, bias, activation=activation
        )
        out_step = causal_conv1d_update(
            x_step,
            state,
            packed_weight,
            bias,
            silu,
            None,
            None,
            PAD_SLOT_ID,
            prepack,
        )
        torch.testing.assert_close(out_step_ref, out_step, atol=atol, rtol=rtol)
        torch.testing.assert_close(state_ref, state, atol=atol, rtol=rtol)

    @parametrize(
        width=[3, 4, 7],
        dim=[37, 77, 128],
        dtype=[torch.bfloat16, torch.float32],
    )
    def test_causal_conv1d_varlen_initial_state_and_pad_slot(self, width, dim, dtype):
        seqlens = [1, 5, 37, 2]
        batch = len(seqlens)
        query_start_loc = torch.tensor(
            [0] + list(torch.cumsum(torch.tensor(seqlens), 0).tolist()),
            dtype=torch.int32,
        )
        total_tokens = int(query_start_loc[-1].item())
        total_slots = 6

        x = torch.randn(total_tokens, dim, dtype=dtype).transpose(0, 1)
        weight = torch.randn(dim, width, dtype=dtype)
        bias = torch.randn(dim, dtype=dtype)
        conv_states = torch.randn(total_slots, dim, width - 1, dtype=dtype)
        conv_states_ref = conv_states.clone()
        cache_indices = torch.tensor([3, PAD_SLOT_ID, 0, 5], dtype=torch.int32)
        has_initial_state = torch.tensor([True, True, False, True], dtype=torch.bool)

        out_ref_chunks = []
        for i, seq_len in enumerate(seqlens):
            s = int(query_start_loc[i].item())
            e = int(query_start_loc[i + 1].item())
            slot = int(cache_indices[i].item())
            if slot == PAD_SLOT_ID:
                out_ref_chunks.append(torch.zeros(dim, seq_len, dtype=dtype))
                continue
            o_i, _ = causal_conv1d_ref(
                x[:, s:e].unsqueeze(0),
                weight,
                bias,
                initial_states=(
                    conv_states_ref[slot : slot + 1] if has_initial_state[i] else None
                ),
                return_final_states=True,
                final_states_out=conv_states_ref[slot : slot + 1],
                activation=None,
            )
            out_ref_chunks.append(o_i.squeeze(0))
        out_ref = torch.cat(out_ref_chunks, dim=1)

        out = causal_conv1d_fn(
            x,
            weight,
            bias,
            query_start_loc=query_start_loc,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            conv_states=conv_states,
            activation=None,
            pad_slot_id=PAD_SLOT_ID,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(out_ref, out, atol=atol, rtol=rtol)
        torch.testing.assert_close(conv_states_ref, conv_states, atol=atol, rtol=rtol)

    @parametrize(
        width=[3, 4],
        dim=[37, 77],
        prepack=[True, False],
    )
    def test_causal_conv1d_update_pad_slot_and_verify(self, width, dim, prepack):
        dtype = torch.bfloat16
        total_slots = 5
        conv_states = torch.randn(total_slots, dim, width - 1, dtype=dtype)
        conv_states_ref = conv_states.clone()
        weight = torch.randn(dim, width, dtype=dtype)
        bias = torch.randn(dim, dtype=dtype)
        packed_weight = causal_conv1d_weight_pack(weight) if prepack else weight

        # 2D decode with pad slot
        x_2d = torch.randn(3, dim, dtype=dtype)
        indices = torch.tensor([2, PAD_SLOT_ID, 4], dtype=torch.int32)
        out_2d = causal_conv1d_update(
            x_2d,
            conv_states,
            packed_weight,
            bias,
            False,
            None,
            indices,
            PAD_SLOT_ID,
            prepack,
        )
        atol = rtol = precision[dtype]
        torch.testing.assert_close(out_2d[1], torch.zeros(dim, dtype=dtype))
        for b, slot in [(0, 2), (2, 4)]:
            o_ref = causal_conv1d_update_ref(
                x_2d[b : b + 1],
                conv_states_ref[slot : slot + 1],
                weight,
                bias,
                activation=None,
            )
            torch.testing.assert_close(o_ref[0], out_2d[b], atol=atol, rtol=rtol)
        torch.testing.assert_close(conv_states_ref, conv_states, atol=atol, rtol=rtol)

        # 3D target-verify with intermediate_conv_window
        draft_len = 4
        x_3d = torch.randn(2, draft_len, dim, dtype=dtype).transpose(1, 2)
        v_indices = torch.tensor([1, 3], dtype=torch.int32)
        inter_win = torch.zeros(2, draft_len, dim, width - 1, dtype=dtype)
        inter_idx = torch.tensor([0, 1], dtype=torch.int32)

        out_3d = causal_conv1d_update(
            x_3d,
            conv_states,
            packed_weight,
            bias,
            False,
            None,
            v_indices,
            PAD_SLOT_ID,
            prepack,
            inter_win,
            inter_idx,
        )
        for b, slot in enumerate(v_indices.tolist()):
            for t in range(draft_len):
                o_t = causal_conv1d_update_ref(
                    x_3d[b : b + 1, :, t],
                    conv_states_ref[slot : slot + 1],
                    weight,
                    bias,
                    activation=None,
                )
                torch.testing.assert_close(
                    o_t[0], out_3d[b, :, t], atol=atol, rtol=rtol
                )
                torch.testing.assert_close(
                    conv_states_ref[slot], inter_win[b, t], atol=atol, rtol=rtol
                )
        torch.testing.assert_close(conv_states_ref, conv_states, atol=atol, rtol=rtol)

    def test_causal_conv1d_mismatched_state_dtype(self):
        # Matches LFM3 extra_buffer where conv_states may be fp32 while x/weight are bf16.
        dim, width = 77, 7
        x = torch.randn(5, dim, dtype=torch.bfloat16).transpose(0, 1)
        weight = torch.randn(dim, width, dtype=torch.bfloat16)
        bias = torch.randn(dim, dtype=torch.bfloat16)
        conv_states = torch.randn(3, dim, width - 1, dtype=torch.float32)
        conv_states_ref = conv_states.clone()
        qsl = torch.tensor([0, 2, 5], dtype=torch.int32)
        indices = torch.tensor([2, 0], dtype=torch.int32)
        has_init = torch.tensor([True, True], dtype=torch.bool)

        out = causal_conv1d_fn(
            x,
            weight,
            bias,
            query_start_loc=qsl,
            cache_indices=indices,
            has_initial_state=has_init,
            conv_states=conv_states,
            activation=None,
        )
        assert conv_states.dtype == torch.float32
        for i, (s, e) in enumerate([(0, 2), (2, 5)]):
            slot = int(indices[i].item())
            o_ref, s_ref = causal_conv1d_ref(
                x[:, s:e].unsqueeze(0),
                weight,
                bias,
                initial_states=conv_states_ref[slot : slot + 1].to(torch.bfloat16),
                return_final_states=True,
                activation=None,
            )
            torch.testing.assert_close(
                o_ref.squeeze(0), out[:, s:e], atol=2e-2, rtol=2e-2
            )
            torch.testing.assert_close(
                s_ref.squeeze(0).to(torch.float32),
                conv_states[slot],
                atol=2e-2,
                rtol=2e-2,
            )

    @parametrize(
        width=[3, 7],
        dim=[77, 128],
        has_bias=[True, False],
    )
    def test_lfm_gated_short_conv_equivalence(self, width, dim, has_bias):
        """Verify Python LFM2/LFM2.5/LFM3 gating (B*x -> causal_conv1d -> C*y) vs eager ref."""
        dtype = torch.bfloat16
        weight = torch.randn(dim, width, dtype=dtype)
        bias = torch.randn(dim, dtype=dtype) if has_bias else None

        # Chunked prefill + multi-step decode across 2 requests + 1 pad slot
        total_slots = 4
        conv_state = torch.zeros(total_slots, width - 1, dim, dtype=dtype).transpose(
            1, 2
        )
        conv_state_ref = conv_state.clone()

        def eager_gated_prefill(proj, state, slots, qsl, has_init):
            B_g, C_g, x_in = proj.chunk(3, dim=-1)
            Bx = B_g * x_in
            out = torch.zeros_like(Bx)
            for b, slot in enumerate(slots.tolist()):
                s, e = int(qsl[b].item()), int(qsl[b + 1].item())
                if slot == PAD_SLOT_ID or s == e:
                    continue
                prefix = state[slot] if has_init[b] else torch.zeros_like(state[slot])
                cat = torch.cat([prefix, Bx[s:e].T], dim=-1)
                y = (
                    F.conv1d(
                        cat.unsqueeze(0),
                        weight.unsqueeze(1),
                        bias,
                        groups=dim,
                    )
                    .squeeze(0)
                    .T
                )
                out[s:e] = C_g[s:e] * y
                state[slot].copy_(cat[:, -(width - 1) :])
            return out

        def cpu_gated_prefill(proj, state, slots, qsl, has_init):
            B_g, C_g, x_in = proj.chunk(3, dim=-1)
            Bx = B_g * x_in
            conv_out = causal_conv1d_fn(
                Bx.transpose(0, 1),
                weight,
                bias,
                query_start_loc=qsl,
                cache_indices=slots,
                has_initial_state=has_init,
                conv_states=state,
                activation=None,
            ).transpose(0, 1)
            return C_g * conv_out

        # Chunk 1 (fresh prefill)
        qsl1 = torch.tensor([0, 4, 7, 12], dtype=torch.int32)
        slots = torch.tensor([2, PAD_SLOT_ID, 0], dtype=torch.int32)
        has_init1 = torch.tensor([False, False, False], dtype=torch.bool)
        proj1 = torch.randn(12, 3 * dim, dtype=dtype)
        y1_ref = eager_gated_prefill(proj1, conv_state_ref, slots, qsl1, has_init1)
        y1 = cpu_gated_prefill(proj1, conv_state, slots, qsl1, has_init1)
        atol = rtol = precision[dtype]
        torch.testing.assert_close(y1_ref, y1, atol=atol, rtol=rtol)
        torch.testing.assert_close(conv_state_ref, conv_state, atol=atol, rtol=rtol)

        # Chunk 2 (chunked prefill continuation with has_initial_state=True)
        qsl2 = torch.tensor([0, 3, 5, 9], dtype=torch.int32)
        has_init2 = torch.tensor([True, True, True], dtype=torch.bool)
        proj2 = torch.randn(9, 3 * dim, dtype=dtype)
        y2_ref = eager_gated_prefill(proj2, conv_state_ref, slots, qsl2, has_init2)
        y2 = cpu_gated_prefill(proj2, conv_state, slots, qsl2, has_init2)
        torch.testing.assert_close(y2_ref, y2, atol=atol, rtol=rtol)
        torch.testing.assert_close(conv_state_ref, conv_state, atol=atol, rtol=rtol)

        # Multi-step decode using causal_conv1d_update_fn + Python gating
        dec_slots = torch.tensor([2, 0], dtype=torch.int32)
        for _ in range(3):
            proj_d = torch.randn(2, 3 * dim, dtype=dtype)
            B_g, C_g, x_in = proj_d.chunk(3, dim=-1)
            Bx = B_g * x_in
            y_d = C_g * causal_conv1d_update_fn(
                Bx,
                conv_state,
                weight,
                bias,
                activation=None,
                conv_state_indices=dec_slots,
            )
            y_d_ref = eager_gated_prefill(
                proj_d,
                conv_state_ref,
                dec_slots,
                torch.tensor([0, 1, 2], dtype=torch.int32),
                torch.tensor([True, True], dtype=torch.bool),
            )
            torch.testing.assert_close(y_d_ref, y_d, atol=atol, rtol=rtol)
            torch.testing.assert_close(conv_state_ref, conv_state, atol=atol, rtol=rtol)

    def test_track_mamba_states_cpu_fallback(self):
        conv_state = torch.randn(8, 32, 3, dtype=torch.float32)
        temporal_state = torch.randn(8, 4, 8, 8, dtype=torch.float32)
        cache_indices = torch.tensor([1, 2, 3], dtype=torch.int64)
        track_indices = torch.tensor([5, 6, 7], dtype=torch.int64)
        track_mask = torch.tensor([True, False, True], dtype=torch.bool)

        orig_slot_6_conv = conv_state[6].clone()
        orig_slot_6_temp = temporal_state[6].clone()

        track_mamba_states_if_needed(
            conv_states=conv_state,
            ssm_states=temporal_state,
            cache_indices=cache_indices,
            mamba_track_mask=track_mask,
            mamba_track_indices=track_indices,
            batch_size=3,
        )
        torch.testing.assert_close(conv_state[5], conv_state[1])
        torch.testing.assert_close(temporal_state[5], temporal_state[1])
        torch.testing.assert_close(conv_state[7], conv_state[3])
        torch.testing.assert_close(temporal_state[7], temporal_state[3])
        torch.testing.assert_close(conv_state[6], orig_slot_6_conv)
        torch.testing.assert_close(temporal_state[6], orig_slot_6_temp)

        # All-layers pool (with empty ssm_states as in LFM2 and check_freed_slots=True)
        conv_pool = torch.randn(3, 8, 32, 2, dtype=torch.bfloat16)
        empty_ssm = torch.empty((3, 8, 0), dtype=torch.bfloat16)
        orig_slot_6_pool = conv_pool[:, 6].clone()
        track_mamba_states_all_layers(
            conv_states_pool=conv_pool,
            ssm_states_pool=empty_ssm,
            cache_indices=torch.tensor([1, -1, 3], dtype=torch.int64),
            mamba_track_mask=torch.tensor([True, True, True], dtype=torch.bool),
            mamba_track_indices=torch.tensor([5, 6, 7], dtype=torch.int64),
            batch_size=3,
            check_freed_slots=True,
        )
        torch.testing.assert_close(conv_pool[:, 5], conv_pool[:, 1])
        torch.testing.assert_close(conv_pool[:, 7], conv_pool[:, 3])
        torch.testing.assert_close(conv_pool[:, 6], orig_slot_6_pool)

    @parametrize(
        width=[3, 4],
        dim=[17, 37, 77],
        prepack=[False, True],
    )
    def test_causal_conv1d_fp32_weight_width_and_tail(self, width, dim, prepack):
        dtype = torch.bfloat16
        atol = rtol = precision[dtype]
        batch, seqlen, total_entries = 3, 9, 6

        x = torch.randn(batch, seqlen, dim, dtype=dtype).transpose(-1, -2)
        weight = torch.randn(dim, width, dtype=torch.float32)
        bias = torch.randn(dim, dtype=torch.float32)
        packed_weight = causal_conv1d_weight_pack(weight) if prepack else weight

        conv_states = torch.randn(total_entries, width - 1, dim, dtype=dtype).transpose(
            -1, -2
        )
        conv_states_ref = conv_states.clone()
        state_indices = torch.tensor([2, PAD_SLOT_ID, 4], dtype=torch.int32)
        has_init = torch.tensor([True, False, False], dtype=torch.bool)

        out_ref = torch.zeros_like(x)
        for b in range(batch):
            slot = int(state_indices[b].item())
            if slot == PAD_SLOT_ID:
                continue
            init = conv_states_ref[slot].unsqueeze(0).clone() if has_init[b] else None
            o_b, _ = causal_conv1d_ref(
                x[b : b + 1],
                weight,
                bias,
                initial_states=init,
                return_final_states=True,
                final_states_out=conv_states_ref[slot].unsqueeze(0),
                activation=self.activation,
            )
            out_ref[b] = o_b[0]

        out = causal_conv1d_fwd(
            x,
            packed_weight,
            bias,
            conv_states,
            None,
            state_indices,
            has_init,
            self.activation in ["silu"],
            PAD_SLOT_ID,
            prepack,
        )
        torch.testing.assert_close(out_ref, out, atol=atol, rtol=rtol)
        torch.testing.assert_close(conv_states_ref, conv_states, atol=atol, rtol=rtol)

        # 2D decode update with FP32 weight + width 3/4 + dim tail
        x_step = torch.randn(batch, dim, dtype=dtype)
        out_step_ref = torch.zeros_like(x_step)
        for b in range(batch):
            slot = int(state_indices[b].item())
            if slot == PAD_SLOT_ID:
                continue
            st = conv_states_ref[slot].unsqueeze(0)
            out_step_ref[b] = causal_conv1d_update_ref(
                x_step[b : b + 1],
                st,
                weight,
                bias,
                activation=self.activation,
            )[0]
            conv_states_ref[slot] = st[0]
        out_step = causal_conv1d_update(
            x_step,
            conv_states,
            packed_weight,
            bias,
            self.activation in ["silu"],
            None,
            state_indices,
            PAD_SLOT_ID,
            prepack,
        )
        torch.testing.assert_close(out_step_ref, out_step, atol=atol, rtol=rtol)
        torch.testing.assert_close(conv_states_ref, conv_states, atol=atol, rtol=rtol)

        # 3D verify update with FP32 weight + width 3/4 + dim tail
        draft_len = 3
        x_3d = torch.randn(batch, draft_len, dim, dtype=dtype).transpose(1, 2)
        out_3d_ref = torch.zeros_like(x_3d)
        for b in range(batch):
            slot = int(state_indices[b].item())
            if slot == PAD_SLOT_ID:
                continue
            st = conv_states_ref[slot].unsqueeze(0)
            for t in range(draft_len):
                out_3d_ref[b, :, t] = causal_conv1d_update_ref(
                    x_3d[b : b + 1, :, t],
                    st,
                    weight,
                    bias,
                    activation=self.activation,
                )[0]
            conv_states_ref[slot] = st[0]
        out_3d = causal_conv1d_update(
            x_3d,
            conv_states,
            packed_weight,
            bias,
            self.activation in ["silu"],
            None,
            state_indices,
            PAD_SLOT_ID,
            prepack,
        )
        torch.testing.assert_close(out_3d_ref, out_3d, atol=atol, rtol=rtol)
        torch.testing.assert_close(conv_states_ref, conv_states, atol=atol, rtol=rtol)


if __name__ == "__main__":
    unittest.main()
