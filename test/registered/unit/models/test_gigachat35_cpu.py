"""Unit tests for GigaChat 3.5 CPU MLA weight packing and dispatch behavior."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from torch import nn

import sglang.srt.models.deepseek_v2 as deepseek_v2
import sglang.srt.models.gigachat35 as gigachat35
from sglang.srt.configs.gigachat35 import GigaChat35Config
from sglang.srt.layers.amx_utils import PackWeightMethod
from sglang.srt.models.deepseek_common.attention_forward_methods import (
    forward_mla_fused_rope_cpu,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_config() -> GigaChat35Config:
    return GigaChat35Config(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=32,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        gated_attention=False,
    )


def _init_gigachat_mla(config: GigaChat35Config) -> gigachat35.GigaChat35AttentionMLA:
    return gigachat35.GigaChat35AttentionMLA(
        config=config,
        hidden_size=config.hidden_size,
        num_heads=config.num_attention_heads,
        qk_nope_head_dim=config.qk_nope_head_dim,
        qk_rope_head_dim=config.qk_rope_head_dim,
        v_head_dim=config.v_head_dim,
        q_lora_rank=config.q_lora_rank,
        kv_lora_rank=config.kv_lora_rank,
    )


class TestGigaChat35AttentionMLACPU(CustomTestCase):
    def test_cpu_clears_quant_method_set_by_init_mla_fused_rope_cpu_forward(self):
        config = _make_config()
        observed_super_quant_methods = []

        def fake_super_init(self, *args, **kwargs):
            nn.Module.__init__(self)
            self.has_fused_proj = True
            self.is_packed_weight = False
            self.fused_qkv_a_proj_with_mqa = SimpleNamespace(weight=None)
            self.init_mla_fused_rope_cpu_forward()
            observed_super_quant_methods.append(getattr(self, "quant_method", None))

        with (
            patch.object(
                deepseek_v2.DeepseekV2AttentionMLA, "__init__", fake_super_init
            ),
            patch.object(forward_mla_fused_rope_cpu, "_is_cpu", True),
            patch.object(forward_mla_fused_rope_cpu, "_is_cpu_amx_available", True),
            patch.object(gigachat35, "is_cpu", return_value=True),
        ):
            attn = _init_gigachat_mla(config)

        self.assertEqual(len(observed_super_quant_methods), 1)
        self.assertIsInstance(observed_super_quant_methods[0], PackWeightMethod)
        self.assertEqual(observed_super_quant_methods[0].weight_names, ["w_kc", "w_vc"])
        self.assertIsNone(attn.quant_method)

    def test_non_cpu_preserves_quant_method(self):
        config = _make_config()
        sentinel_quant_method = object()

        def fake_super_init(self, *args, **kwargs):
            nn.Module.__init__(self)
            self.quant_method = sentinel_quant_method

        with (
            patch.object(
                deepseek_v2.DeepseekV2AttentionMLA, "__init__", fake_super_init
            ),
            patch.object(gigachat35, "is_cpu", return_value=False),
        ):
            attn = _init_gigachat_mla(config)

        self.assertIs(attn.quant_method, sentinel_quant_method)

    def test_dispatch_attn_forward_method_routes_mla_fused_rope_cpu_to_mla(self):
        attn = gigachat35.GigaChat35AttentionMLA.__new__(
            gigachat35.GigaChat35AttentionMLA
        )
        AF = deepseek_v2.AttnForwardMethod

        with patch.object(
            deepseek_v2.DeepseekV2AttentionMLA,
            "dispatch_attn_forward_method",
            return_value=AF.MLA_FUSED_ROPE_CPU,
        ):
            self.assertEqual(attn.dispatch_attn_forward_method(None), AF.MLA)

        with patch.object(
            deepseek_v2.DeepseekV2AttentionMLA,
            "dispatch_attn_forward_method",
            return_value=AF.MHA,
        ):
            self.assertEqual(attn.dispatch_attn_forward_method(None), AF.MHA)


if __name__ == "__main__":
    unittest.main()
