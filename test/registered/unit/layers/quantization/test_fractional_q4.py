"""fractional_q4 (Muse Glimmer 1.5 INT4) weight math."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.quantization.fractional_q4 import (
    FractionalQ4Config,
    FractionalQ4EmbeddingMethod,
    FractionalQ4LinearMethod,
    FractionalQ4Weight,
    dequantize_fractional_q4,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

GROUP_SIZE = 256


def _quantize_like_checkpoint(weight: torch.Tensor, group_size: int):
    """The checkpoint's export formula from qat_quantization_spec.json."""
    n, k = weight.shape
    grouped = weight.float().view(n, k // group_size, group_size)
    low, high = grouped.amin(-1), grouped.amax(-1)
    span = torch.where(high - low > 0, high - low, high.abs())
    scale = torch.clamp(span / 15.0, min=2**-24).half()
    offset = (low / scale.float()).half()
    codes = torch.round(
        grouped / scale.float()[..., None] - offset.float()[..., None]
    ).clamp(0, 15)
    codes = codes.view(n, k).to(torch.uint8)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return packed.contiguous(), scale, offset, codes


def _spec_dequant(codes, scale, offset, group_size):
    # Literal "dequant" expression from packed_quant_config.json.
    n, k = codes.shape
    return (
        (codes.float().view(n, k // group_size, group_size) + offset.float()[..., None])
        * scale.float()[..., None]
    ).view(n, k)


class TestFractionalQ4Math(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.weight = torch.randn(64, 2 * GROUP_SIZE) * 0.05
        self.packed, self.scale, self.offset, self.codes = _quantize_like_checkpoint(
            self.weight, GROUP_SIZE
        )

    def test_packed_layout_matches_spec(self):
        expected = _spec_dequant(self.codes, self.scale, self.offset, GROUP_SIZE)
        got = dequantize_fractional_q4(
            self.packed, self.scale, self.offset, GROUP_SIZE, torch.float32
        )
        torch.testing.assert_close(got, expected, rtol=0, atol=0)

    def test_integer_zero_point_plus_residual_is_exact(self):
        weight = FractionalQ4Weight.from_packed(self.packed, self.scale, self.offset)
        n, k = weight.codes.shape
        integer_part = (
            weight.codes.float().view(n, -1, GROUP_SIZE)
            - weight.zero.float()[..., None]
        ) * weight.scale[..., None]
        rebuilt = (integer_part + weight.residual_scale[..., None]).view(n, k)
        expected = _spec_dequant(self.codes, self.scale, self.offset, GROUP_SIZE)
        torch.testing.assert_close(rebuilt, expected, rtol=1e-6, atol=1e-7)
        # Keeps the integer GEMM close to the result instead of cancelling.
        self.assertLessEqual(
            (weight.residual_scale.abs() / weight.scale).max().item(), 0.5
        )

    def test_residual_correction_matches_dense_gemm(self):
        weight = FractionalQ4Weight.from_packed(self.packed, self.scale, self.offset)
        n, k = weight.codes.shape
        x = torch.randn(3, k)
        integer_weight = (
            (
                weight.codes.float().view(n, -1, GROUP_SIZE)
                - weight.zero.float()[..., None]
            )
            * weight.scale[..., None]
        ).view(n, k)
        group_sums = x.view(3, -1, GROUP_SIZE).sum(-1)
        out = x @ integer_weight.t() + group_sums @ weight.residual_scale.t()
        expected = (
            x @ _spec_dequant(self.codes, self.scale, self.offset, GROUP_SIZE).t()
        )
        torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)

    def test_unsupported_platform_raises(self):
        # No dequantize-and-matmul fallback: only the platform int4 kernels run fractional_q4.
        with self.assertRaises(NotImplementedError):
            FractionalQ4LinearMethod(FractionalQ4Config(GROUP_SIZE))

    def test_embedding_rows_match_dequantized_table(self):
        method = FractionalQ4EmbeddingMethod(FractionalQ4Config(GROUP_SIZE))
        layer = SimpleNamespace(
            weight_packed=self.packed,
            weight_scale=self.scale,
            weight_offset=self.offset,
            fractional_q4_dtype=torch.bfloat16,
        )
        ids = torch.tensor([[3, 0], [63, 3]])
        table = dequantize_fractional_q4(
            self.packed, self.scale, self.offset, GROUP_SIZE, torch.bfloat16
        )
        torch.testing.assert_close(
            method.embedding(layer, ids), table[ids], rtol=0, atol=0
        )


if __name__ == "__main__":
    unittest.main()
