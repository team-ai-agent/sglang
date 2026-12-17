import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention.intel_amx_backend import IntelAMXAttnBackend
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="extra-test-cpu-intel")


class TestIntelAMXNgramSWA(CustomTestCase):
    def _runner(self, algorithm, window, separate_swa_pool=False):
        pool = Mock()
        pool.layer_router.routes_to.return_value = separate_swa_pool
        pool.layer_router.layer_ids.return_value = [0]
        pool.get_value_buffer.return_value = torch.empty(1, 2, 64)
        return SimpleNamespace(
            spec_algorithm=SpeculativeAlgorithm.from_string(algorithm),
            sliding_window_size=window,
            device="cpu",
            req_to_token_pool=SimpleNamespace(row_width=16),
            token_to_kv_pool=pool,
            runner_ids=Mock(),
            use_mla_backend=False,
            model_config=SimpleNamespace(num_attention_heads=4),
        )

    def _backend(self, runner):
        with (
            patch(
                "sglang.srt.layers.attention.intel_amx_backend.get_parallel",
                return_value=SimpleNamespace(attn_tp_size=1),
            ),
            patch(
                "sglang.srt.layers.attention.intel_amx_backend.get_spec",
                return_value=SimpleNamespace(speculative_num_draft_tokens=12),
            ),
        ):
            return IntelAMXAttnBackend(runner)

    def test_ngram_swa_is_rejected_at_backend_initialization(self):
        for window in (0, 127, 1023):
            for separate_pool in (False, True):
                with self.subTest(window=window, separate_swa_pool=separate_pool):
                    runner = self._runner("NGRAM", window, separate_pool)
                    with self.assertRaisesRegex(
                        ValueError, "Remove --speculative-algorithm NGRAM"
                    ):
                        self._backend(runner)
                    runner.token_to_kv_pool.get_value_buffer.assert_not_called()

    def test_ngram_without_swa_is_preserved(self):
        for window in (None, -1):
            with self.subTest(window=window):
                self._backend(self._runner("NGRAM", window))

    def test_swa_without_ngram_is_preserved(self):
        for window in (0, 127, 1023):
            with self.subTest(window=window):
                self._backend(self._runner(None, window))


if __name__ == "__main__":
    unittest.main()
