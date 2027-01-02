"""make_onednn_deterministic: oneDNN's XPU matmul without atomic split-K, so the
Qwen4 hyper-connection down projection is bit-stable run to run."""

import unittest

import torch
import torch.nn.functional as F

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.xpu.onednn import make_onednn_deterministic
from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=30, suite="extra-test-1-gpu-xpu")


@unittest.skipUnless(is_xpu(), "needs an XPU device")
class TestXpuOnednnDeterministic(CustomTestCase):
    def setUp(self):
        self._flag = torch.backends.mkldnn.deterministic

    def tearDown(self):
        torch.backends.mkldnn.deterministic = self._flag

    def test_env_switch(self):
        torch.backends.mkldnn.deterministic = False
        with envs.SGLANG_XPU_ONEDNN_DETERMINISTIC.override(False):
            make_onednn_deterministic()
        self.assertFalse(torch.backends.mkldnn.deterministic)
        with envs.SGLANG_XPU_ONEDNN_DETERMINISTIC.override(True):
            make_onednn_deterministic()
        self.assertTrue(torch.backends.mkldnn.deterministic)

    @torch.no_grad()
    def test_hc_down_projection_is_bit_stable(self):
        # [rows, 4 x 2048] x [8192, 256]: rows where oneDNN's default kernel sums
        # split-K pieces with atomics on B70.
        torch.manual_seed(0)
        w = (torch.randn(256, 8192, device="xpu") * 0.02).bfloat16()
        with envs.SGLANG_XPU_ONEDNN_DETERMINISTIC.override(True):
            make_onednn_deterministic()
        for rows in (300, 1040, 3300):
            with self.subTest(rows=rows):
                x = torch.randn(rows, 8192, device="xpu").bfloat16()
                ref = F.linear(x, w)
                for _ in range(8):
                    self.assertTrue(torch.equal(F.linear(x, w), ref))
                torch.testing.assert_close(
                    ref.float(), x.float() @ w.float().t(), atol=2e-2, rtol=2e-2
                )


if __name__ == "__main__":
    unittest.main()
