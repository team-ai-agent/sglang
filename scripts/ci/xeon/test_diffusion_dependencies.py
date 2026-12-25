# SPDX-License-Identifier: Apache-2.0
"""Offline CPU diffusion dependency checks, also run during the Xeon image build."""

import tempfile
import tomllib
import unittest
from pathlib import Path

import torch


class TestDiffusionDependencies(unittest.TestCase):
    def test_cpu_torch(self):
        self.assertIsNone(torch.version.cuda)
        self.assertIsNone(torch.version.hip)

    def test_declared_dependencies(self):
        from packaging.requirements import Requirement

        manifest = Path(__file__).resolve().parents[3] / "python/pyproject_cpu.toml"
        with manifest.open("rb") as f:
            project = tomllib.load(f)["project"]
        requirements = {
            requirement.name: requirement
            for requirement in map(
                Requirement, project["optional-dependencies"]["diffusion"]
            )
        }
        for package, minimum, older in (
            ("accelerate", "1.1.0", "1.0.0"),
            ("bitsandbytes", "0.48.0", "0.47.0"),
        ):
            with self.subTest(package=package):
                self.assertIn(package, requirements)
                self.assertIn(minimum, requirements[package].specifier)
                self.assertNotIn(older, requirements[package].specifier)

    def test_transformers_cpu_device_map(self):
        from transformers import AutoModel, BertConfig, BertModel

        torch.manual_seed(42)
        model = BertModel(
            BertConfig(
                vocab_size=32,
                hidden_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=32,
            )
        ).eval()
        inputs = torch.tensor([[1, 2, 3]])
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            loaded = AutoModel.from_pretrained(
                directory, device_map={"": "cpu"}, local_files_only=True
            ).eval()
            self.assertEqual(next(loaded.parameters()).device.type, "cpu")
            with torch.inference_mode():
                torch.testing.assert_close(
                    loaded(inputs).last_hidden_state,
                    model(inputs).last_hidden_state,
                )

    def test_diffusion_nf4_cpu_linear(self):
        from bitsandbytes.functional import dequantize_4bit, quantize_4bit

        from sglang.multimodal_gen.runtime.layers.quantization.bitsandbytes import (
            BitsAndBytesConfig,
            BitsAndBytesLinearMethod,
            attach_bitsandbytes_4bit_quant_states,
            build_bitsandbytes_4bit_quant_states,
        )

        torch.manual_seed(42)
        weight = torch.randn(64, 128, dtype=torch.bfloat16)
        bias = torch.randn(64, dtype=torch.bfloat16)
        for nested in (False, True):
            packed, state = quantize_4bit(
                weight, quant_type="nf4", compress_statistics=nested
            )
            layer = torch.nn.Module()
            method = BitsAndBytesLinearMethod(
                BitsAndBytesConfig(bnb_4bit_quant_type="nf4")
            )
            method.create_weights(
                layer,
                input_size_per_partition=128,
                output_partition_sizes=[64],
                input_size=128,
                output_size=64,
                params_dtype=torch.bfloat16,
            )
            layer.weight.data.copy_(packed)
            checkpoint_state = {
                f"weight.{key}": value
                for key, value in state.as_dict(packed=True).items()
            }
            restored = build_bitsandbytes_4bit_quant_states(
                ["weight"], checkpoint_state, torch.device("cpu")
            )
            attach_bitsandbytes_4bit_quant_states(
                dict(layer.named_parameters()), restored
            )
            for shape in ((1, 128), (2, 3, 128)):
                with self.subTest(nested=nested, shape=shape):
                    inputs = torch.randn(shape, dtype=torch.bfloat16)
                    actual = method.apply(layer, inputs, bias)
                    expected = torch.nn.functional.linear(
                        inputs, dequantize_4bit(packed, state), bias
                    )
                    self.assertEqual(actual.device.type, "cpu")
                    self.assertEqual(actual.dtype, inputs.dtype)
                    self.assertTrue(torch.isfinite(actual).all())
                    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.125)


if __name__ == "__main__":
    unittest.main(verbosity=2)
