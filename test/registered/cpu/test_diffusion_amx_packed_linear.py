import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers.linear import (
    UnquantizedLinearMethod,
    apply_amx_packed_linear,
)
from sglang.srt.utils import cpu_has_amx_support
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import parametrize, precision

register_cpu_ci(est_time=3, suite="stage-a-test-cpu-intel")


def make_input(shape, dtype, layout):
    if layout == "sliced":
        return torch.randn(*shape[:-1], 2 * shape[-1], dtype=dtype)[..., 1::2]
    if layout == "padded":
        return torch.randn(*shape[:-1], shape[-1] + 32, dtype=dtype)[..., : shape[-1]]
    if layout == "transposed":
        return torch.randn(shape[-1], *shape[:-1], dtype=dtype).movedim(0, -1)
    return torch.randn(shape, dtype=dtype)


class TestDiffusionAMXPackedLinearContract(unittest.TestCase):
    @parametrize(
        shape=[(128,), (7, 128), (2, 7, 128), (2, 3, 7, 128)],
        dtype=[torch.bfloat16, torch.float32],
        layout=["contiguous", "sliced", "padded", "transposed"],
    )
    def test_kernel_receives_contiguous_matrix(self, shape, dtype, layout):
        x = make_input(shape, dtype, layout)
        weight = torch.randn(64, 128, dtype=torch.bfloat16)
        bias = torch.randn(64, dtype=torch.float32)

        def kernel(mat1, mat2, kernel_bias, is_vnni):
            self.assertTrue(mat1.is_contiguous())
            self.assertEqual(mat1.ndim, 2)
            self.assertEqual(mat1.dtype, weight.dtype)
            self.assertIs(mat2, weight)
            self.assertIs(kernel_bias, bias)
            self.assertTrue(is_vnni)
            if x.is_contiguous() and x.dtype == weight.dtype:
                self.assertEqual(mat1.data_ptr(), x.data_ptr())
            return torch.empty(mat1.shape[0], weight.shape[0], dtype=mat1.dtype)

        with patch.object(
            torch.ops.sgl_kernel, "weight_packed_linear", kernel, create=True
        ):
            output = apply_amx_packed_linear(x, weight, bias)
        self.assertEqual(output.shape, (*shape[:-1], weight.shape[0]))
        self.assertEqual(output.dtype, weight.dtype)


@unittest.skipUnless(cpu_has_amx_support(), "Requires Intel AMX CPU kernels")
class TestDiffusionAMXPackedLinear(unittest.TestCase):
    @torch.inference_mode()
    @parametrize(
        shape=[(128,), (7, 128), (2, 7, 128), (2, 3, 7, 128)],
        dtype=[torch.bfloat16, torch.float32],
        has_bias=[False, True],
        layout=["contiguous", "sliced", "padded", "transposed"],
    )
    def test_packed_linear_matches_reference(self, shape, dtype, has_bias, layout):
        torch.manual_seed(7)
        x = make_input(shape, dtype, layout)
        original = x.clone()
        weight = torch.randn(64, 128, dtype=torch.bfloat16)
        bias = torch.randn(64, dtype=torch.float32) if has_bias else None
        layer = SimpleNamespace(weight=weight.clone())
        method = UnquantizedLinearMethod()
        method.process_weights_after_loading(layer)
        self.assertTrue(layer.use_intel_amx_backend)

        expected = F.linear(
            x.to(weight.dtype).float(),
            weight.float(),
            None if bias is None else bias.float(),
        ).to(weight.dtype)
        output = method.apply(layer, x, bias)

        self.assertEqual(output.shape, expected.shape)
        self.assertEqual(output.dtype, weight.dtype)
        torch.testing.assert_close(x, original, rtol=0, atol=0)
        torch.testing.assert_close(
            output,
            expected,
            rtol=precision[weight.dtype],
            atol=precision[weight.dtype],
        )


if __name__ == "__main__":
    unittest.main()
