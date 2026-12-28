import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.hardware_backend.xpu.kernels import bf16_decode_linear as route
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _fake(shape, dtype=torch.bfloat16, device="xpu", contiguous=True, ptr=0):
    """A stand-in for an XPU tensor: only what the route's gate reads."""
    numel = 1
    for s in shape:
        numel *= s
    return SimpleNamespace(
        dtype=dtype,
        device=torch.device("cpu") if device == "cpu" else SimpleNamespace(type=device),
        shape=tuple(shape),
        dim=lambda: len(shape),
        numel=lambda: numel,
        is_contiguous=lambda: contiguous,
        data_ptr=lambda: ptr,
    )


def _supported(m, n, k):
    return 0 < m <= 16 and n >= 32 and n % 16 == 0 and k % 32 == 0


class TestXpuBf16DecodeLinearGate(unittest.TestCase):
    """Decode-size BF16 linears (at most 16 rows) take sgl-kernel-xpu's decode GEMM;
    everything else keeps the generic GEMM."""

    def setUp(self):
        fake_kernel = MagicMock(bf16_decode_linear_supported=_supported)
        self.mods = patch.dict(sys.modules, {"sgl_kernel": fake_kernel})
        self.mods.start()
        self.on = patch.object(route, "_route_enabled", return_value=True)
        self.on.start()

    def tearDown(self):
        self.on.stop()
        self.mods.stop()

    def test_takes_decode_sizes_only(self):
        w = _fake((2048, 2048))
        self.assertTrue(route.xpu_bf16_decode_linear_applies(_fake((8, 2048)), w))
        self.assertTrue(route.xpu_bf16_decode_linear_applies(_fake((2, 8, 2048)), w))
        self.assertFalse(route.xpu_bf16_decode_linear_applies(_fake((17, 2048)), w))
        self.assertFalse(route.xpu_bf16_decode_linear_applies(_fake((64, 2048)), w))

    def test_rejects_other_operands(self):
        x = _fake((8, 2048))
        applies = route.xpu_bf16_decode_linear_applies
        self.assertFalse(applies(x, _fake((2048, 2048), dtype=torch.float16)))
        self.assertFalse(applies(_fake((8, 2048), device="cpu"), _fake((2048, 2048))))
        self.assertFalse(applies(x, _fake((2048, 2048), contiguous=False)))
        self.assertFalse(applies(x, _fake((2048, 2048), ptr=32)))
        self.assertFalse(applies(x, _fake((2048, 1024))))
        self.assertFalse(applies(x, _fake((2040, 2048))))
        self.assertFalse(applies(x, _fake((16, 2048))))
        self.assertFalse(
            applies(x, _fake((2048, 2048)), bias=_fake((2048,), dtype=torch.float32))
        )

    def test_off_switch(self):
        self.on.stop()
        with patch.object(route, "_route_enabled", return_value=False):
            self.assertFalse(
                route.xpu_bf16_decode_linear_applies(
                    _fake((8, 2048)), _fake((2048, 2048))
                )
            )
        self.on.start()


class TestUnquantizedLinearRoute(unittest.TestCase):
    def test_apply_routes_decode_sizes_on_xpu(self):
        from sglang.srt.layers.quantization import unquant

        layer = SimpleNamespace(weight=torch.randn(64, 32, dtype=torch.bfloat16))
        x = torch.randn(4, 32, dtype=torch.bfloat16)
        sentinel = torch.zeros(4, 64, dtype=torch.bfloat16)
        method = unquant.UnquantizedLinearMethod()
        with (
            patch.object(unquant, "_is_xpu", True),
            patch.object(unquant, "xpu_bf16_decode_linear_applies", return_value=True),
            patch.object(
                unquant, "xpu_bf16_decode_linear", return_value=sentinel
            ) as fused,
        ):
            self.assertIs(method.apply(layer, x), sentinel)
            fused.assert_called_once()
        with (
            patch.object(unquant, "_is_xpu", True),
            patch.object(unquant, "xpu_bf16_decode_linear_applies", return_value=False),
        ):
            out = method.apply(layer, x)
        torch.testing.assert_close(out, torch.nn.functional.linear(x, layer.weight))


if __name__ == "__main__":
    unittest.main()
