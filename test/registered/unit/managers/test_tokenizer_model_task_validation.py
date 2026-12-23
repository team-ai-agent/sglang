"""Reject generation requests before they reach a non-generation scheduler."""

import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.io_struct import (  # noqa: E402
    EmbeddingReqInput,
    GenerateReqInput,
)
from sglang.srt.managers.tokenizer_manager import TokenizerManager  # noqa: E402
from sglang.srt.runtime_context import get_context  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestTokenizerModelTaskValidation(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        self.manager = TokenizerManager.__new__(TokenizerManager)
        self.manager.is_generation = False
        self.manager.is_single_token_read = False
        self.manager.max_req_input_len = 122
        self.manager.max_req_len = 128
        self.manager.num_reserved_tokens = 0
        self.manager.allow_auto_truncate = False
        self.manager.validate_total_tokens = False
        self.manager.model_config = SimpleNamespace(
            joint_head_config=None, pointer_head=None
        )

    def test_generation_is_rejected_for_all_token_budgets_and_stream_modes(self):
        for max_new_tokens in (None, 0, 1, 32):
            for stream in (False, True):
                with self.subTest(max_new_tokens=max_new_tokens, stream=stream):
                    request = GenerateReqInput(
                        input_ids=[2] + [100] * 18,
                        sampling_params={"max_new_tokens": max_new_tokens},
                        stream=stream,
                    )
                    with self.assertRaisesRegex(
                        ValueError, "does not support text generation.* /encode"
                    ):
                        self.manager._validate_one_request(request, request.input_ids)

    def test_batched_generation_is_rejected(self):
        request = GenerateReqInput(
            input_ids=[[2, 100], [2, 101, 102]],
            sampling_params={"max_new_tokens": 32},
        )
        request.normalize_batch_and_arguments()
        for index in range(request.batch_size):
            item = request[index]
            with self.subTest(index=index):
                with self.assertRaisesRegex(ValueError, "/v1/embeddings"):
                    self.manager._validate_one_request(item, item.input_ids)

    def test_embedding_request_is_accepted(self):
        request = EmbeddingReqInput(
            input_ids=[2, 100, 101], sampling_params={"max_new_tokens": 0}
        )
        self.manager._validate_one_request(request, request.input_ids)

    def test_generation_request_is_accepted_on_generation_model(self):
        self.manager.is_generation = True
        request = GenerateReqInput(
            input_ids=[2, 100, 101], sampling_params={"max_new_tokens": 32}
        )
        self.manager._validate_one_request(request, request.input_ids)

    def test_embedding_request_is_still_rejected_on_generation_model(self):
        self.manager.is_generation = True
        request = EmbeddingReqInput(
            input_ids=[2, 100, 101], sampling_params={"max_new_tokens": 0}
        )
        with self.assertRaisesRegex(ValueError, "does not appear to be an embedding"):
            self.manager._validate_one_request(request, request.input_ids)


if __name__ == "__main__":
    unittest.main()
