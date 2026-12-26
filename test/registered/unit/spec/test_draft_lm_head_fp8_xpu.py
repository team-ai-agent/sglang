"""The draft-private FP8 W8A16 lm_head on XPU: quantizer, kernel parity, and source isolation."""

import unittest
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn

from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
from sglang.srt.speculative.draft_lm_head_fp8_xpu import (
    make_xpu_fp8_draft_lm_head,
    quantize_fp8_per_row,
    refresh_xpu_fp8_draft_lm_head,
)
from sglang.srt.speculative.draft_lm_head_nvfp4 import (
    DERIVED_WEIGHT_COPY,
    refresh_draft_lm_head_from_target,
)
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=15, suite="extra-test-1-gpu-xpu")


def _fp8_linear_available() -> bool:
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        return False
    try:
        from sgl_kernel import fp8_linear_supported
    except ImportError:
        return False
    return fp8_linear_supported()


# A marker, not pytest.skip(): the suite runs this file as a script.
pytestmark = pytest.mark.skipif(
    not _fp8_linear_available(), reason="XPU with sgl_kernel.fp8_linear required"
)


def _head(rows=4096, cols=2048, seed=0):
    gen = torch.Generator(device="xpu").manual_seed(seed)
    weight = torch.randn(rows, cols, device="xpu", generator=gen) * 0.02
    weight[7] = 0  # an all-zero row must stay zero
    head = nn.Module()
    head.weight = nn.Parameter(weight.to(torch.bfloat16), requires_grad=False)
    return head


def _rel_err(out, ref):
    return ((out.float() - ref).norm() / ref.norm()).item()


@unittest.skipUnless(_fp8_linear_available(), "XPU with sgl_kernel.fp8_linear required")
class TestXpuFp8DraftLmHead(CustomTestCase):
    def test_quantize_round_trip(self):
        weight = _head().weight.data
        qweight, scale = quantize_fp8_per_row(weight, chunk_rows=1000)
        self.assertEqual(qweight.dtype, torch.float8_e4m3fn)
        self.assertTrue(qweight.is_contiguous())
        self.assertEqual(tuple(scale.shape), (weight.shape[0],))
        self.assertEqual(scale[7].item(), 1.0)
        self.assertEqual(qweight[7].float().abs().max().item(), 0.0)
        deq = qweight.float() * scale[:, None]
        self.assertLess(_rel_err(deq, weight.float()), 3e-2)

    def test_apply_matches_dequantized_reference(self):
        source = _head()
        head = make_xpu_fp8_draft_lm_head(source)
        self.assertTrue(should_apply_lm_head_quant_method(head, head.quant_method))
        qweight, scale = quantize_fp8_per_row(source.weight.data)
        deq = qweight.float() * scale[:, None]
        for rows in (1, 7, 16, 64):
            x = torch.randn(rows, 2048, device="xpu").to(torch.bfloat16)
            out = head.quant_method.apply(head, x)
            self.assertEqual(out.dtype, torch.bfloat16)
            self.assertLess(_rel_err(out, x.float() @ deq.T), 1e-2)

    def test_bf16_fallback_past_the_row_limit(self):
        from sgl_kernel import fp8_linear

        source = _head()
        head = make_xpu_fp8_draft_lm_head(source, bf16_fallback_rows=64)
        self.assertEqual(head.bf16_fallback_weight.data_ptr(), source.weight.data_ptr())
        x = torch.randn(65, 2048, device="xpu").to(torch.bfloat16)
        self.assertTrue(
            torch.equal(
                head.quant_method.apply(head, x), torch.matmul(x, source.weight.T)
            )
        )
        x = x[:64].contiguous()
        self.assertTrue(
            torch.equal(
                head.quant_method.apply(head, x),
                fp8_linear(x, head.weight, head.weight_scale),
            )
        )
        # Without the option every batch runs FP8.
        self.assertFalse(
            hasattr(make_xpu_fp8_draft_lm_head(source), "bf16_fallback_rows")
        )

    def test_copy_leaves_the_source_head_untouched(self):
        source = _head()
        before = source.weight.data.clone()
        head = make_xpu_fp8_draft_lm_head(source)
        self.assertIsNot(head.weight, source.weight)
        self.assertEqual(source.weight.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(source.weight.data, before))
        self.assertTrue(getattr(head.weight, DERIVED_WEIGHT_COPY))
        self.assertTrue(getattr(head.weight_scale, DERIVED_WEIGHT_COPY))

    def test_refresh_in_place_from_target(self):
        head = make_xpu_fp8_draft_lm_head(_head(seed=0))
        ptrs = (head.weight.data_ptr(), head.weight_scale.data_ptr())
        updated = _head(seed=1).weight.data
        target = SimpleNamespace(get_embed_and_head=lambda: (None, updated))
        with mock.patch(
            "sglang.srt.speculative.pp_draft_embedding.resolve_draft_embed_and_head",
            side_effect=AssertionError("draft resolver called"),
        ):
            refresh_draft_lm_head_from_target(
                head=head,
                target_model=target,
                hot_token_id=None,
                refresh_head=refresh_xpu_fp8_draft_lm_head,
            )
        self.assertEqual(ptrs, (head.weight.data_ptr(), head.weight_scale.data_ptr()))
        qweight, scale = quantize_fp8_per_row(updated)
        self.assertTrue(
            torch.equal(head.weight.data.view(torch.uint8), qweight.view(torch.uint8))
        )
        self.assertTrue(torch.equal(head.weight_scale.data, scale))
        with self.assertRaises(ValueError):
            refresh_xpu_fp8_draft_lm_head(head, updated[:64])


if __name__ == "__main__":
    unittest.main()
