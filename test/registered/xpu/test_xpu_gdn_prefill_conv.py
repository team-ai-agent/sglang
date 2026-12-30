"""Out-of-place GDN prefill conv1d on XPU.

``causal_conv1d_fn_xpu_dispatch`` (the GDN backend's prefill conv on XPU)
writes into a fresh tensor through sgl-kernel's ``causal_conv1d_fwd_out``
instead of over its input, which saves the copy back after a time-tiled
launch. It must return exactly what the in-place op leaves in ``x``, update
the conv states the same way, and leave ``x`` untouched.
"""

import unittest

import torch

from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=30, suite="extra-test-1-gpu-xpu")

DEV = "xpu"


@unittest.skipUnless(is_xpu(), "requires XPU")
class TestXpuGdnPrefillConv(CustomTestCase):
    def test_matches_in_place(self):
        from sgl_kernel.mamba import causal_conv1d_fn_xpu

        from sglang.srt.layers.attention.linear.kernels import gdn_xpu

        if not gdn_xpu._has_conv1d_fwd_out():
            self.skipTest("sgl-kernel without causal_conv1d_fwd_out")
        torch.manual_seed(0)
        dim = 4096
        for lens, slots in (
            ([4096], [1]),
            ([3000, 1096], [2, 0]),
            ([100, 200, 300, 50], [3, -1, 1, 0]),
        ):
            with self.subTest(lens=lens):
                mixed = torch.randn(sum(lens), dim, device=DEV, dtype=torch.bfloat16)
                weight = torch.randn(dim, 4, device=DEV, dtype=torch.bfloat16) * 0.3
                bias = torch.randn(dim, device=DEV, dtype=torch.bfloat16) * 0.1
                states = torch.randn(4, dim, 3, device=DEV, dtype=torch.bfloat16)
                kwargs = dict(
                    query_start_loc=torch.tensor(
                        [0] + torch.tensor(lens).cumsum(0).tolist(),
                        device=DEV,
                        dtype=torch.int32,
                    ),
                    cache_indices=torch.tensor(slots, device=DEV, dtype=torch.int32),
                    has_initial_state=torch.arange(len(lens), device=DEV) % 2 == 0,
                    activation="silu",
                    seq_lens_cpu=lens,
                )
                x_ref, states_ref = mixed.clone(), states.clone()
                ref = causal_conv1d_fn_xpu(
                    x_ref.transpose(0, 1),
                    weight,
                    bias,
                    conv_states=states_ref,
                    **kwargs,
                ).transpose(0, 1)
                x_out, states_out = mixed.clone(), states.clone()
                out = gdn_xpu.causal_conv1d_fn_xpu_dispatch(
                    x_out.transpose(0, 1),
                    weight,
                    bias,
                    conv_states=states_out,
                    **kwargs,
                ).transpose(0, 1)
                self.assertTrue(out.is_contiguous())
                self.assertTrue(torch.equal(out, ref))
                self.assertTrue(torch.equal(states_out, states_ref))
                self.assertTrue(torch.equal(x_out, mixed))


if __name__ == "__main__":
    unittest.main()
