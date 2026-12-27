import unittest

import sgl_kernel  # noqa: F401
import torch
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import parametrize, unpack_and_dequant_gptq
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="extra-test-cpu-intel")


class TestInt4Prefill(CustomTestCase):
    @parametrize(
        M=[127, 128, 129, 257, 2048, 6144],
        has_bias=[False, True],
    )
    def test_gptq_prefill_tiles(self, M, has_bias):
        torch.manual_seed(127)
        N, K, group_size = 224, 512, 128
        weight = torch.randint(-128, 128, (K // 8, N), dtype=torch.int32)
        zeros = torch.randint(0, 10, (K // group_size, N // 8), dtype=torch.int32)
        scales = (torch.rand(K // group_size, N) / 10 + 0.01).to(torch.bfloat16)
        inputs = torch.randn(M, K, dtype=torch.bfloat16)
        bias = torch.rand(N, dtype=torch.float32) if has_bias else None
        reference_weight = unpack_and_dequant_gptq(weight, zeros, scales.float())
        reference = torch.nn.functional.linear(
            inputs.float(), reference_weight, bias
        ).to(torch.bfloat16)
        packed = torch.ops.sgl_kernel.convert_weight_packed_scale_zp(
            weight, zeros, scales, 1
        )
        actual = torch.ops.sgl_kernel.int4_scaled_mm_cpu(inputs, *packed, bias)
        self.assertEqual(actual.shape, reference.shape)
        self.assertTrue(torch.isfinite(actual).all())
        relative_l2 = (
            actual.float() - reference.float()
        ).norm() / reference.float().norm()
        self.assertLess(relative_l2.item(), 0.02)
        single = torch.ops.sgl_kernel.int4_scaled_mm_cpu(
            inputs[:1].contiguous(), *packed, bias
        )
        torch.testing.assert_close(actual[:1], single, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
