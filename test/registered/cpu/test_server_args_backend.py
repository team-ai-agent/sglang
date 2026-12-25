import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups.dllm_hook import handle_dllm_inference
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.platform_hook import handle_cpu_backends
from sglang.srt.arg_groups.validation_hook import validate_ib_devices
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    Phase,
    PhaseConfig,
)
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="extra-test-cpu-intel")
register_cpu_ci(est_time=10, suite="extra-test-cpu-arm64")


class TestServerArgsCPUBackend(CustomTestCase):
    def _make_server_args(self, attention_backend=None):
        server_args = ServerArgs(model_path="dummy")
        server_args.device = "cpu"
        server_args.attention_backend = attention_backend
        server_args.sampling_backend = None
        return server_args

    @patch("sglang.srt.arg_groups.platform_hook.is_host_cpu_arm64", return_value=True)
    def test_arm_cpu_defaults_to_torch_native(self, _mock_is_arm64):
        server_args = self._make_server_args()

        handle_cpu_backends(server_args)

        self.assertEqual(
            resolution_result(server_args, "attention_backend"), "torch_native"
        )
        self.assertEqual(resolution_result(server_args, "sampling_backend"), "pytorch")

    @patch("sglang.srt.arg_groups.platform_hook.is_host_cpu_arm64", return_value=False)
    def test_x86_cpu_defaults_to_intel_amx(self, _mock_is_arm64):
        server_args = self._make_server_args()

        handle_cpu_backends(server_args)

        self.assertEqual(
            resolution_result(server_args, "attention_backend"), "intel_amx"
        )
        self.assertEqual(resolution_result(server_args, "sampling_backend"), "pytorch")


class TestServerArgsCPUDllm(CustomTestCase):
    def test_cpu_dllm_preserves_attention_backend_and_disables_cuda_graphs(self):
        for is_arm, explicit_backend in (
            (False, None),
            (False, "intel_amx"),
            (False, "torch_native"),
            (True, None),
        ):
            for graph_backend in (Backend.FULL, Backend.BREAKABLE, Backend.DISABLED):
                with self.subTest(
                    is_arm=is_arm,
                    attention_backend=explicit_backend,
                    graph_backend=graph_backend,
                ):
                    args = ServerArgs(
                        model_path="dummy",
                        device="cpu",
                        dllm_algorithm="JointThreshold",
                        attention_backend=explicit_backend,
                        prefill_attention_backend=explicit_backend,
                        decode_attention_backend=explicit_backend,
                        page_size=1,
                        cuda_graph_config=CudaGraphConfig(
                            decode=PhaseConfig(backend=graph_backend),
                            prefill=PhaseConfig(backend=graph_backend),
                        ),
                    )
                    with (
                        override_platform(is_cuda=False, is_hip=False, is_npu=False),
                        patch(
                            "sglang.srt.arg_groups.platform_hook.is_host_cpu_arm64",
                            return_value=is_arm,
                        ),
                        patch.object(
                            DllmConfig,
                            "from_server_args",
                            return_value=SimpleNamespace(block_size=32),
                        ),
                    ):
                        handle_cpu_backends(args)
                        handle_dllm_inference(args)
                    cfg = resolved_view(args)
                    self.assertEqual(
                        cfg.attention_backend,
                        explicit_backend or ("torch_native" if is_arm else "intel_amx"),
                    )
                    self.assertEqual(cfg.prefill_attention_backend, explicit_backend)
                    self.assertEqual(cfg.decode_attention_backend, explicit_backend)
                    for phase in Phase.ALL:
                        self.assertEqual(
                            getattr(cfg.cuda_graph_config, phase).backend,
                            Backend.DISABLED,
                        )

    def test_cpu_without_dllm_keeps_graph_configuration(self):
        args = ServerArgs(
            model_path="dummy",
            device="cpu",
            attention_backend="intel_amx",
            cuda_graph_config=CudaGraphConfig(),
        )
        handle_dllm_inference(args)
        self.assertEqual(
            resolved_view(args).cuda_graph_config.decode.backend, Backend.FULL
        )

    def test_cuda_dllm_keeps_flashinfer_and_graphs(self):
        args = ServerArgs(
            model_path="dummy",
            device="cuda",
            dllm_algorithm="JointThreshold",
            attention_backend="triton",
            page_size=1,
            cuda_graph_config=CudaGraphConfig(),
        )
        with (
            override_platform(is_cuda=True, is_hip=False, is_npu=False),
            patch.object(
                DllmConfig,
                "from_server_args",
                return_value=SimpleNamespace(block_size=32),
            ),
        ):
            handle_dllm_inference(args)
        cfg = resolved_view(args)
        self.assertEqual(cfg.attention_backend, "flashinfer")
        self.assertEqual(cfg.cuda_graph_config.decode.backend, Backend.FULL)


class TestServerArgsIBDeviceValidation(CustomTestCase):
    def _validate_ib_devices(self, device_str, available_devices=None):
        available_devices = available_devices or [
            "mlx5_0",
            "mlx5_1",
            "mlx5_2",
            "mlx5_3",
        ]
        real_isdir = os.path.isdir
        real_listdir = os.listdir

        with (
            patch(
                "sglang.srt.arg_groups.validation_hook.os.path.isdir",
                side_effect=lambda path: (
                    True if path == "/sys/class/infiniband" else real_isdir(path)
                ),
            ),
            patch(
                "sglang.srt.arg_groups.validation_hook.os.listdir",
                side_effect=lambda path: (
                    available_devices
                    if path == "/sys/class/infiniband"
                    else real_listdir(path)
                ),
            ),
        ):
            return validate_ib_devices(device_str)

    def test_validate_ib_devices_accepts_comma_separated(self):
        self.assertEqual(
            self._validate_ib_devices("mlx5_0, mlx5_1"),
            "mlx5_0,mlx5_1",
        )

    def test_validate_ib_devices_accepts_json_object(self):
        result = self._validate_ib_devices(
            '{"0": "mlx5_0, mlx5_1", "1": "mlx5_2, mlx5_3"}'
        )
        self.assertEqual(
            json.loads(result),
            {"0": "mlx5_0,mlx5_1", "1": "mlx5_2,mlx5_3"},
        )

    def test_validate_ib_devices_accepts_json_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as file:
            json.dump({"0": "mlx5_0, mlx5_1", "1": "mlx5_2"}, file)
            json_file = file.name

        try:
            result = self._validate_ib_devices(json_file)
        finally:
            os.unlink(json_file)

        self.assertEqual(
            json.loads(result),
            {"0": "mlx5_0,mlx5_1", "1": "mlx5_2"},
        )


if __name__ == "__main__":
    unittest.main()
