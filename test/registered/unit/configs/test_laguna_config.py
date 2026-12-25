"""Regression: SGLang must not double-apply Laguna's YaRN mscale.

attention_factor is the final mscale, but SGLang multiplies attn_factor onto its
own default, so a naive copy squares it (factor 128: 1.4852 -> 2.2058). These
tests build the actual rotary embedding via ``get_rope`` and assert its served
``mscale`` matches HF's attention_factor, so they track yarn.py's real
composition rule rather than a hand-copy of it.
"""

from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from sglang.srt.configs.laguna import LagunaConfig, _to_sglang_rope_scaling
from sglang.srt.configs.update_config import adjust_config_with_unaligned_cpu_tp
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.runtime_context import publish
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

# (factor, attention_factor). S/XS ship attention_factor == the yarn default for
# their factor; _NON_DEFAULT differs from both 1.0 and the default, so a naive
# attn_factor=1.0 or a straight copy (which squares it) is caught.
_LAGUNA_S = (128.0, 1.4852030263919618)
_LAGUNA_XS = (32.0, 1.3465735902799727)
_NON_DEFAULT = (32.0, 1.1)


class TestLagunaRopeScaling(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        # base.RotaryEmbedding.__init__ reads get_server_args().
        publish(ServerArgs(model_path="dummy"), role="test")

    def _composed_mscale(self, factor, attention_factor):
        """The mscale the served YaRN embedding actually applies."""
        rope_scaling = _to_sglang_rope_scaling(
            {
                "rope_type": "yarn",
                "factor": factor,
                "original_max_position_embeddings": 8192,
                "attention_factor": attention_factor,
            }
        )
        # Pose as the CPU engine: RotaryEmbedding.__init__ otherwise hard-imports
        # vllm on the GPU-less CI runners. No kernel or forward is used here.
        with mock.patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True):
            emb = get_rope(
                128,
                rotary_dim=128,
                max_position=262144,
                base=500000,
                rope_scaling=rope_scaling,
                partial_rotary_factor=0.5,
                dtype=torch.float32,
            )
        return float(emb.mscale)

    def test_s_mscale_matches_hf(self):
        factor, af = _LAGUNA_S
        self.assertAlmostEqual(self._composed_mscale(factor, af), af, places=6)

    def test_xs_mscale_matches_hf(self):
        factor, af = _LAGUNA_XS
        self.assertAlmostEqual(self._composed_mscale(factor, af), af, places=6)

    def test_non_default_attention_factor(self):
        # attention_factor != the yarn default (~1.346): attn_factor=1.0 would land
        # on the default, and copying attention_factor straight in would square it.
        factor, af = _NON_DEFAULT
        self.assertAlmostEqual(self._composed_mscale(factor, af), af, places=6)


class TestLagunaUnalignedCpuTp(CustomTestCase):
    @staticmethod
    def _make_model_config(quantization=None):
        hf_config = LagunaConfig(
            num_hidden_layers=4,
            num_attention_heads=48,
            num_key_value_heads=8,
            head_dim=128,
            layer_types=[
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
            ],
            num_attention_heads_per_layer=[48, 72, 72, 72],
            moe_intermediate_size=1024,
            shared_expert_intermediate_size=1024,
        )
        return SimpleNamespace(
            hf_config=hf_config,
            hf_text_config=hf_config,
            num_attention_heads=hf_config.num_attention_heads,
            num_key_value_heads=hf_config.num_key_value_heads,
            quantization=quantization,
            get_total_num_kv_heads=lambda: hf_config.num_key_value_heads,
        )

    def test_tp6_pads_per_layer_attention_heads(self):
        for quantization, weight_block_size in [(None, None), ("fp8", [128, 128])]:
            with self.subTest(quantization=quantization):
                model_config = self._make_model_config(quantization=quantization)
                with mock.patch(
                    "sglang.srt.configs.update_config.may_get_weight_block_size",
                    return_value=weight_block_size,
                ):
                    adjust_config_with_unaligned_cpu_tp(
                        model_config, load_config=None, tp_size=6
                    )

                hf_config = model_config.hf_config
                self.assertEqual(
                    hf_config.original_num_attention_heads_per_layer,
                    [48, 72, 72, 72],
                )
                self.assertEqual(hf_config.num_key_value_heads, 12)
                self.assertEqual(hf_config.swa_num_key_value_heads, 12)
                self.assertEqual(hf_config.num_attention_heads, 72)
                self.assertEqual(
                    hf_config.num_attention_heads_per_layer,
                    [72, 108, 108, 108],
                )
                self.assertEqual(model_config.num_key_value_heads, 12)
                self.assertEqual(model_config.num_attention_heads, 72)

    def test_tp3_pads_per_layer_attention_heads(self):
        model_config = self._make_model_config()
        with mock.patch(
            "sglang.srt.configs.update_config.may_get_weight_block_size",
            return_value=None,
        ):
            adjust_config_with_unaligned_cpu_tp(
                model_config, load_config=None, tp_size=3
            )

        hf_config = model_config.hf_config
        self.assertEqual(hf_config.num_key_value_heads, 9)
        self.assertEqual(hf_config.num_attention_heads, 54)
        self.assertEqual(hf_config.num_attention_heads_per_layer, [54, 81, 81, 81])

    def test_tp4_aligned_leaves_per_layer_heads_unchanged(self):
        model_config = self._make_model_config()
        with mock.patch(
            "sglang.srt.configs.update_config.may_get_weight_block_size",
            return_value=None,
        ):
            adjust_config_with_unaligned_cpu_tp(
                model_config, load_config=None, tp_size=4
            )

        hf_config = model_config.hf_config
        self.assertEqual(hf_config.num_key_value_heads, 8)
        self.assertEqual(hf_config.num_attention_heads, 48)
        self.assertEqual(hf_config.num_attention_heads_per_layer, [48, 72, 72, 72])
        self.assertEqual(
            hf_config.original_num_attention_heads_per_layer, [48, 72, 72, 72]
        )


if __name__ == "__main__":
    unittest.main()
