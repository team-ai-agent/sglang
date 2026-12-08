import types
import unittest
from unittest.mock import patch

from sglang.srt.configs.update_config import adjust_config_with_unaligned_cpu_tp
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=7, suite="base-a-test-cpu")


class TestAdjustConfigWithUnalignedCpuTp(CustomTestCase):
    def test_preserves_head_dim_on_multimodal_hf_config_when_padding_heads(self):
        hf_text_config = types.SimpleNamespace(
            model_type="glm4v_text",
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=2,
            head_dim=128,
            intermediate_size=13696,
        )
        hf_config = types.SimpleNamespace(
            model_type="glm4v",
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=2,
            text_config=hf_text_config,
        )
        model_config = types.SimpleNamespace(
            hf_config=hf_config,
            hf_text_config=hf_text_config,
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=2,
            head_dim=128,
            quantization=None,
            get_total_num_kv_heads=lambda: 2,
        )

        with patch(
            "sglang.srt.configs.update_config.may_get_weight_block_size",
            return_value=None,
        ):
            adjusted = adjust_config_with_unaligned_cpu_tp(
                model_config, load_config=None, tp_size=4
            )

        self.assertEqual(adjusted.num_key_value_heads, 4)
        self.assertEqual(adjusted.num_attention_heads, 64)
        self.assertEqual(adjusted.hf_config.num_attention_heads, 64)
        self.assertEqual(adjusted.hf_config.head_dim, 128)
        self.assertEqual(adjusted.hf_text_config.head_dim, 128)


if __name__ == "__main__":
    unittest.main()
