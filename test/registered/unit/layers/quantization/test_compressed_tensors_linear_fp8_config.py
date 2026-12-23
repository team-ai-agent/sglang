"""compressed-tensors linear_fp8_config: FP8 for dense linears, except its ignored_layers."""

import unittest

from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _config(linear_fp8_config):
    return CompressedTensorsConfig.from_config(
        {
            "quant_method": "compressed-tensors",
            "format": "mixed-precision",
            "config_groups": {},
            "ignore": [],
            "linear_fp8_config": linear_fp8_config,
        }
    )


class TestCompressedTensorsLinearFp8Config(unittest.TestCase):
    def setUp(self):
        # get_quant_method only dispatches on the module type.
        self.layer = ReplicatedLinear.__new__(ReplicatedLinear)

    def test_online_fp8_skips_ignored_layers(self):
        config = _config(
            {"activation_scheme": "dynamic", "ignored_layers": ["visual", "mlp.gate"]}
        )
        self.assertFalse(config.linear_fp8_config.is_checkpoint_fp8_serialized)
        for prefix in (
            "model.language_model.layers.0.linear_attn.out_proj",
            "model.language_model.layers.3.mlp.shared_expert.gate_up_proj",
        ):
            with self.subTest(prefix=prefix):
                method = config.get_quant_method(self.layer, prefix)
                self.assertIsInstance(method, Fp8LinearMethod)
        for prefix in (
            "model.visual.blocks.0.attn.qkv",
            "model.language_model.layers.3.mlp.gate",
        ):
            with self.subTest(prefix=prefix):
                method = config.get_quant_method(self.layer, prefix)
                self.assertIsInstance(method, UnquantizedLinearMethod)

    def test_without_ignored_layers_every_linear_is_fp8(self):
        config = _config({"quant_method": "fp8", "activation_scheme": "dynamic"})
        self.assertTrue(config.linear_fp8_config.is_checkpoint_fp8_serialized)
        method = config.get_quant_method(self.layer, "model.visual.blocks.0.attn.qkv")
        self.assertIsInstance(method, Fp8LinearMethod)


if __name__ == "__main__":
    unittest.main()
