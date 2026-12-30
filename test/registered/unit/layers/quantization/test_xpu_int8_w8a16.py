"""Online weight-only INT8 (W8A16) for dense linears on XPU: quantization,
the per-layer kernel gate, dispatch, and the linear_int8_config override."""

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.hardware_backend.xpu.quantization import int8_w8a16
from sglang.srt.hardware_backend.xpu.quantization.int8_w8a16 import (
    XpuInt8W8A16LinearMethod,
    quantize_int8_per_row,
)
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.quantization.w8a16_int8 import Int8W8A16Config
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _layer(weight):
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    return layer


class TestQuantizeInt8PerRow(unittest.TestCase):
    def test_round_trip_is_within_half_a_step_per_row(self):
        torch.manual_seed(0)
        w = (torch.randn(64, 256) * torch.rand(64, 1) * 3).to(torch.bfloat16)
        q, scale = quantize_int8_per_row(w)
        self.assertEqual(
            (q.dtype, q.shape, scale.dtype, scale.shape),
            (torch.int8, (64, 256), torch.float32, (64,)),
        )
        self.assertLessEqual(int(q.abs().max()), 127)
        # Each row's largest magnitude maps to +-127.
        self.assertTrue(
            torch.equal(q.abs().amax(dim=1), torch.full((64,), 127, dtype=torch.int8))
        )
        error = (q.float() * scale[:, None] - w.float()).abs()
        self.assertTrue(bool((error <= scale[:, None] / 2 + 1e-6).all()))

    def test_zero_row_keeps_unit_scale(self):
        w = torch.zeros(2, 64, dtype=torch.bfloat16)
        w[1, 3] = -2.0
        q, scale = quantize_int8_per_row(w)
        torch.testing.assert_close(
            scale, torch.tensor([1.0, 2.0 / 127.0]), rtol=0, atol=0
        )
        self.assertEqual(int(q[0].abs().max()), 0)
        self.assertEqual(int(q[1, 3]), -127)


class TestXpuInt8W8A16LinearMethod(unittest.TestCase):
    def test_supported_layer_is_quantized(self):
        w = torch.randn(128, 64, dtype=torch.bfloat16)
        layer = _layer(w.clone())
        with mock.patch.object(int8_w8a16, "_int8_linear_supported", return_value=True):
            XpuInt8W8A16LinearMethod().process_weights_after_loading(layer)
        self.assertTrue(layer.xpu_int8_w8a16)
        q, scale = quantize_int8_per_row(w)
        self.assertTrue(torch.equal(layer.weight, q))
        self.assertTrue(torch.equal(layer.weight_scale, scale))

    def test_unsupported_layer_keeps_bf16(self):
        w = torch.randn(32, 64, dtype=torch.bfloat16)
        layer = _layer(w.clone())
        with mock.patch.object(
            int8_w8a16, "_int8_linear_supported", return_value=False
        ):
            XpuInt8W8A16LinearMethod().process_weights_after_loading(layer)
        self.assertFalse(layer.xpu_int8_w8a16)
        self.assertTrue(torch.equal(layer.weight, w))
        self.assertFalse(hasattr(layer, "weight_scale"))

    def test_apply_runs_int8_linear_on_flattened_rows(self):
        layer = _layer(torch.zeros(128, 64, dtype=torch.int8))
        layer.weight_scale = torch.nn.Parameter(torch.ones(128), requires_grad=False)
        layer.xpu_int8_w8a16 = True
        calls = []

        def fake_int8_linear(x, weight, scale, bias=None):
            calls.append((tuple(x.shape), weight is layer.weight, bias))
            return torch.ones(x.shape[0], weight.shape[0], dtype=torch.bfloat16)

        fake = SimpleNamespace(int8_linear=fake_int8_linear)
        with mock.patch.dict(sys.modules, {"sgl_kernel": fake}):
            out = XpuInt8W8A16LinearMethod().apply(
                layer, torch.zeros(2, 3, 64, dtype=torch.bfloat16)
            )
        self.assertEqual(out.shape, (2, 3, 128))
        self.assertEqual(calls, [((6, 64), True, None)])

    def test_apply_falls_back_to_bf16(self):
        w = torch.randn(16, 8, dtype=torch.bfloat16)
        layer = _layer(w)
        layer.xpu_int8_w8a16 = False
        x = torch.randn(3, 8, dtype=torch.bfloat16)
        with mock.patch.object(
            UnquantizedLinearMethod, "apply", return_value="bf16"
        ) as base:
            self.assertEqual(XpuInt8W8A16LinearMethod().apply(layer, x), "bf16")
        base.assert_called_once()


class TestInt8W8A16Config(unittest.TestCase):
    IGNORED = ["visual", "mlp.gate", "shared_expert_gate", "indexer"]

    def setUp(self):
        # get_quant_method only dispatches on the module type.
        self.layer = ReplicatedLinear.__new__(ReplicatedLinear)

    def _check(self, config):
        for prefix in (
            "model.language_model.layers.0.linear_attn.in_proj_qkvz",
            "model.language_model.layers.3.self_attn.qkv_proj",
            "model.language_model.layers.3.mlp.shared_expert.gate_up_proj",
        ):
            with self.subTest(prefix=prefix):
                self.assertIsInstance(
                    config.get_quant_method(self.layer, prefix),
                    XpuInt8W8A16LinearMethod,
                )
        for prefix in (
            "model.visual.blocks.0.attn.qkv",
            "model.language_model.layers.3.mlp.gate",
            "model.language_model.layers.3.mlp.shared_expert_gate",
            "model.language_model.layers.3.self_attn.indexer.index_qk_proj",
        ):
            with self.subTest(prefix=prefix):
                self.assertIs(
                    type(config.get_quant_method(self.layer, prefix)),
                    UnquantizedLinearMethod,
                )

    def test_ignored_layers_keep_bf16(self):
        config = Int8W8A16Config.from_config({"ignored_layers": self.IGNORED})
        self.assertEqual(config.get_name(), "w8a16_int8")
        self._check(config)
        self.assertIsNone(config.get_quant_method(torch.nn.Module(), "model.norm"))

    def test_compressed_tensors_linear_int8_config(self):
        config = CompressedTensorsConfig.from_config(
            {
                "quant_method": "compressed-tensors",
                "format": "mixed-precision",
                "config_groups": {},
                "ignore": [],
                "linear_int8_config": {"ignored_layers": self.IGNORED},
            }
        )
        self.assertIsInstance(config.linear_int8_config, Int8W8A16Config)
        self._check(config)


if __name__ == "__main__":
    unittest.main()
