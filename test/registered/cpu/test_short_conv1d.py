import unittest
from typing import Optional

import sgl_kernel  # noqa: F401
import torch
import torch.nn.functional as F

from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
    track_mamba_states_all_layers,
    track_mamba_states_if_needed,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="stage-a-test-cpu-intel")

PAD_SLOT_ID = -1


def short_conv1d_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    conv_states: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> torch.Tensor:
    dim, width = weight.shape
    state_len = width - 1
    out = torch.zeros_like(x)
    w_f = weight.float().unsqueeze(1)
    b_f = bias.float() if bias is not None else None
    starts = query_start_loc.tolist()

    for b, (slot, has_prefix) in enumerate(
        zip(cache_indices.tolist(), has_initial_state.tolist())
    ):
        s, e = starts[b], starts[b + 1]
        if slot == PAD_SLOT_ID or s == e:
            continue
        state = conv_states[slot]
        prefix = state.float() if has_prefix else torch.zeros_like(state, dtype=torch.float32)
        seq = torch.cat((prefix, x[s:e].float().T), dim=-1)
        y = F.conv1d(seq.unsqueeze(0), w_f, b_f, groups=dim).squeeze(0).T
        out[s:e] = y.to(x.dtype)
        conv_states[slot].copy_(seq[:, -state_len:].to(conv_states.dtype))
    return out


class TestShortConv1dCPU(CustomTestCase):
    @torch.no_grad()
    def test_short_conv1d_varlen_and_decode(self):
        short_conv1d_cpu = torch.ops.sgl_kernel.short_conv1d_cpu
        for width in (3, 7):
            for dim in (7, 96):
                for dtype in (torch.float32, torch.bfloat16):
                    for use_bias in (False, True):
                        with self.subTest(
                            width=width, dim=dim, dtype=dtype, use_bias=use_bias
                        ):
                            torch.manual_seed(42)
                            lengths = [1, 2, 5, 0]
                            total = sum(lengths)
                            x = torch.randn(total, dim, dtype=dtype)
                            weight = torch.randn(dim, width, dtype=dtype)
                            bias = torch.randn(dim, dtype=dtype) if use_bias else None
                            states = torch.randn(5, dim, width - 1, dtype=dtype)
                            ref_states = states.clone()
                            slots = torch.tensor([2, PAD_SLOT_ID, 0, 3], dtype=torch.int32)
                            has_init = torch.tensor(
                                [True, False, False, True], dtype=torch.bool
                            )
                            qsl = torch.tensor(
                                [0, 1, 3, 8, 8], dtype=torch.int32
                            )

                            expected = short_conv1d_ref(
                                x, weight, bias, ref_states, slots, has_init, qsl
                            )
                            actual = short_conv1d_cpu(
                                x, weight, bias, states, slots, has_init, qsl
                            )
                            tol = (
                                {"rtol": 1.6e-2, "atol": 2e-3}
                                if dtype == torch.bfloat16
                                else {"rtol": 1e-5, "atol": 1e-6}
                            )
                            torch.testing.assert_close(actual, expected, **tol)
                            torch.testing.assert_close(states, ref_states)

                            # Follow-up single-token decode step continuing state
                            x_dec = torch.randn(3, dim, dtype=dtype)
                            dec_slots = torch.tensor(
                                [0, PAD_SLOT_ID, 2], dtype=torch.int32
                            )
                            dec_init = torch.ones(3, dtype=torch.bool)
                            dec_qsl = torch.arange(4, dtype=torch.int32)
                            expected_dec = short_conv1d_ref(
                                x_dec,
                                weight,
                                bias,
                                ref_states,
                                dec_slots,
                                dec_init,
                                dec_qsl,
                            )
                            actual_dec = short_conv1d_cpu(
                                x_dec,
                                weight,
                                bias,
                                states,
                                dec_slots,
                                dec_init,
                                dec_qsl,
                            )
                            torch.testing.assert_close(actual_dec, expected_dec, **tol)
                            torch.testing.assert_close(states, ref_states)

    @torch.no_grad()
    def test_short_conv1d_mismatched_state_dtype(self):
        torch.manual_seed(7)
        x = torch.randn(6, 64, dtype=torch.bfloat16)
        weight = torch.randn(64, 7, dtype=torch.bfloat16)
        states = torch.randn(3, 64, 6, dtype=torch.float32)
        ref_states = states.clone()
        slots = torch.tensor([1, 0], dtype=torch.int32)
        has_init = torch.tensor([True, False], dtype=torch.bool)
        qsl = torch.tensor([0, 2, 6], dtype=torch.int32)

        expected = short_conv1d_ref(x, weight, None, ref_states, slots, has_init, qsl)
        actual = torch.ops.sgl_kernel.short_conv1d_cpu(
            x, weight, None, states, slots, has_init, qsl
        )
        torch.testing.assert_close(actual, expected, rtol=1.6e-2, atol=2e-3)
        torch.testing.assert_close(states, ref_states, rtol=1.6e-2, atol=2e-3)

    def test_cpu_track_mamba_states_helpers(self):
        conv_pool = torch.randn(2, 4, 8, 6, dtype=torch.bfloat16)
        ssm_pool = torch.empty(2, 4, 0, dtype=torch.bfloat16)
        before_1 = conv_pool[:, 1].clone()
        track_mamba_states_if_needed(
            conv_pool[0],
            ssm_pool[0],
            torch.tensor([0, PAD_SLOT_ID], dtype=torch.int32),
            torch.tensor([True, True], dtype=torch.bool),
            torch.tensor([3, 1], dtype=torch.int32),
            batch_size=2,
            check_freed_slots=True,
        )
        torch.testing.assert_close(conv_pool[0, 3], conv_pool[0, 0])
        torch.testing.assert_close(conv_pool[0, 1], before_1[0])

        track_mamba_states_all_layers(
            conv_pool,
            ssm_pool,
            torch.tensor([2, 0], dtype=torch.int32),
            torch.tensor([True, False], dtype=torch.bool),
            torch.tensor([1, 3], dtype=torch.int32),
            batch_size=2,
        )
        torch.testing.assert_close(conv_pool[:, 1], conv_pool[:, 2])


if __name__ == "__main__":
    unittest.main()
