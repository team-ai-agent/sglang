"""Triton grouped Gemma RMSNorm on XPU.

Checks the kernel against the fp32 torch reference (the ``GroupedGemmaRMSNorm``
fallback) and that the per-branch hyper-connection norm and the Qwen4 PLE
norm take it on XPU with the same result.
"""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=20, suite="extra-test-1-gpu-xpu")

DEV = "xpu"
EPS = 1e-6


def _reference(x, weight, group_size):
    x_float = x.float()
    grouped = x_float.reshape(*x_float.shape[:-1], -1, group_size)
    variance = grouped.pow(2).mean(dim=-1, keepdim=True)
    normed = (grouped * torch.rsqrt(variance + EPS)).flatten(-2)
    return (normed * (1.0 + weight.float())).to(x.dtype)


def _inputs(rows, hidden, weight_dtype, seed=0):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(rows, hidden, device=DEV, generator=gen) * 3
    weight = torch.randn(hidden, device=DEV, generator=gen) * 0.1
    return x.to(torch.bfloat16), weight.to(weight_dtype)


def _assert_within_one_ulp(test, actual, expected):
    test.assertEqual(actual.shape, expected.shape)
    test.assertEqual(actual.dtype, expected.dtype)
    ulps = (actual.view(torch.int16).int() - expected.view(torch.int16).int()).abs()
    test.assertLessEqual(ulps.max().item(), 1)
    test.assertGreater((actual == expected).float().mean().item(), 0.999)


@unittest.skipUnless(is_xpu(), "XPU only")
class TestGroupedGemmaRMSNormTriton(CustomTestCase):
    def test_matches_reference(self):
        from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm_triton import (
            grouped_gemma_rmsnorm_triton,
        )

        for rows in (1, 7, 64, 4096):
            for hidden, group in ((8192, 2048), (8192, 8192), (1024, 256)):
                for weight_dtype in (torch.float32, torch.bfloat16):
                    with self.subTest(
                        rows=rows, hidden=hidden, group=group, w=weight_dtype
                    ):
                        x, w = _inputs(rows, hidden, weight_dtype)
                        _assert_within_one_ulp(
                            self,
                            grouped_gemma_rmsnorm_triton(x, w, group, EPS),
                            _reference(x, w, group),
                        )

    def test_strided_rows_and_batch_shape(self):
        from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm_triton import (
            grouped_gemma_rmsnorm_triton,
        )

        x, w = _inputs(32, 8192 + 512, torch.float32)
        view = x[:, :8192]
        self.assertFalse(view.is_contiguous())
        out = grouped_gemma_rmsnorm_triton(view, w[:8192].contiguous(), 2048, EPS)
        self.assertTrue(
            torch.equal(
                out,
                grouped_gemma_rmsnorm_triton(
                    view.contiguous(), w[:8192].contiguous(), 2048, EPS
                ),
            )
        )
        x3 = x[:, :8192].reshape(4, 8, 8192)
        out3 = grouped_gemma_rmsnorm_triton(x3, w[:8192].contiguous(), 2048, EPS)
        self.assertEqual(out3.shape, (4, 8, 8192))
        self.assertTrue(torch.equal(out3.reshape(32, 8192), out))
        empty = grouped_gemma_rmsnorm_triton(
            x[:0, :8192], w[:8192].contiguous(), 2048, EPS
        )
        self.assertEqual(empty.shape, (0, 8192))

    def test_supported(self):
        from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm_triton import (
            grouped_gemma_rmsnorm_triton_supported as supported,
        )

        x, w = _inputs(4, 8192, torch.float32)
        self.assertTrue(supported(x, w, 2048))
        self.assertFalse(supported(x, w, 1536))  # not a power of two
        self.assertFalse(supported(x.float(), w, 2048))  # fp32 input
        self.assertFalse(supported(x.t(), w, 2048))  # strided last dim
        self.assertFalse(supported(x, w[:4096], 2048))  # weight size


@unittest.skipUnless(is_xpu(), "XPU only")
class TestNormDispatchOnXpu(CustomTestCase):
    def _check(self, norm, group_size, kernel_path):
        x, _ = _inputs(64, 8192, torch.float32, seed=1)
        with torch.no_grad():
            norm.weight.copy_(torch.randn(8192, device=DEV) * 0.1)
        with patch(
            kernel_path,
            wraps=__import__(
                "sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm_triton",
                fromlist=["grouped_gemma_rmsnorm_triton"],
            ).grouped_gemma_rmsnorm_triton,
        ) as kernel:
            out = norm(x)
        kernel.assert_called_once()
        _assert_within_one_ulp(self, out, _reference(x, norm.weight, group_size))

    def test_hyper_connection_per_branch_norm(self):
        from sglang.srt.layers.hyperconnection import GroupedGemmaRMSNorm

        norm = GroupedGemmaRMSNorm(8192, eps=EPS, group_size=2048).to(DEV)
        self._check(
            norm, 2048, "sglang.srt.layers.hyperconnection.grouped_gemma_rmsnorm_triton"
        )

    def test_qwen4_ple_norm(self):
        from sglang.srt.models.qwen4_exp import Qwen4ExpPLEGroupedNorm

        for group in (2048, None):
            with self.subTest(group=group):
                norm = Qwen4ExpPLEGroupedNorm(8192, eps=EPS, group_size=group).to(DEV)
                self._check(
                    norm,
                    group or 8192,
                    "sglang.srt.models.qwen4_exp.grouped_gemma_rmsnorm_triton",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
