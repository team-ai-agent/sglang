import json
import os
import tempfile
import unittest
from unittest.mock import patch

from sglang.srt.arg_groups.dllm_hook import handle_dllm_inference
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


class TestServerArgsDllmBackend(CustomTestCase):
    def _resolve(self, **kwargs):
        args = ServerArgs(
            **(
                dict(
                    model_path="dummy",
                    device="cpu",
                    dllm_algorithm="JointThreshold",
                    disable_overlap_schedule=True,
                    page_size=32,
                    cuda_graph_config=CudaGraphConfig(
                        decode=PhaseConfig(backend=Backend.FULL, bs=[1, 2]),
                        prefill=PhaseConfig(backend=Backend.FULL, bs=[32, 64]),
                    ),
                )
                | kwargs
            )
        )
        config = DllmConfig(
            algorithm=args.dllm_algorithm,
            algorithm_config={},
            block_size=32,
            mask_id=156895,
            max_running_requests=1,
        )
        with patch.object(DllmConfig, "from_server_args", return_value=config):
            handle_cpu_backends(args)
            handle_dllm_inference(args)
        return args

    @patch("sglang.srt.arg_groups.platform_hook.is_host_cpu_arm64", return_value=False)
    def test_cpu_dllm_preserves_default_backend(self, _mock_is_arm64):
        for algorithm in ("LowConfidence", "JointThreshold"):
            with self.subTest(algorithm=algorithm):
                args = self._resolve(dllm_algorithm=algorithm)
                self.assertEqual(
                    resolution_result(args, "attention_backend"), "intel_amx"
                )
                self.assertEqual(resolution_result(args, "sampling_backend"), "pytorch")

    def test_cpu_dllm_preserves_explicit_backends(self):
        for backend in ("intel_amx", "torch_native"):
            with self.subTest(backend=backend):
                args = self._resolve(
                    attention_backend=backend,
                    prefill_attention_backend=backend,
                    decode_attention_backend=backend,
                )
                for field in (
                    "attention_backend",
                    "prefill_attention_backend",
                    "decode_attention_backend",
                ):
                    self.assertEqual(resolution_result(args, field), backend)

    def test_cpu_dllm_disables_both_graph_phases(self):
        args = self._resolve(attention_backend="intel_amx")
        config = resolution_result(args, "cuda_graph_config")
        for phase in Phase.ALL:
            self.assertEqual(getattr(config, phase).backend, Backend.DISABLED)
        self.assertEqual(config.decode.bs, [1, 2])
        self.assertEqual(config.prefill.bs, [32, 64])

    def test_cpu_dllm_respects_cpu_device_on_accelerator_host(self):
        for platform in ("is_cuda", "is_hip", "is_npu"):
            facts = dict(is_cuda=False, is_hip=False, is_npu=False)
            facts[platform] = True
            with self.subTest(platform=platform), override_platform(**facts):
                args = self._resolve(attention_backend="intel_amx")
                self.assertEqual(
                    resolution_result(args, "attention_backend"), "intel_amx"
                )
                self.assertEqual(
                    resolution_result(args, "cuda_graph_config").decode.backend,
                    Backend.DISABLED,
                )

    def test_cuda_dllm_keeps_flashinfer_graph_requirement(self):
        with override_platform(is_cuda=True, is_hip=False, is_npu=False):
            args = self._resolve(device="cuda", attention_backend="fa3")
        self.assertEqual(resolution_result(args, "attention_backend"), "flashinfer")
        self.assertEqual(
            resolution_result(args, "cuda_graph_config").decode.backend, Backend.FULL
        )

    def test_cuda_dllm_without_graphs_preserves_backend(self):
        with override_platform(is_cuda=True, is_hip=False, is_npu=False):
            args = self._resolve(
                device="cuda",
                attention_backend="triton",
                cuda_graph_config=CudaGraphConfig(
                    decode=PhaseConfig(backend=Backend.DISABLED),
                    prefill=PhaseConfig(backend=Backend.DISABLED),
                ),
            )
        self.assertEqual(resolution_result(args, "attention_backend"), "triton")

    def test_hip_dllm_keeps_triton_and_disables_graphs(self):
        with override_platform(is_cuda=False, is_hip=True, is_npu=False):
            args = self._resolve(device="cuda", attention_backend="fa3")
        self.assertEqual(resolution_result(args, "attention_backend"), "triton")
        config = resolution_result(args, "cuda_graph_config")
        for phase in Phase.ALL:
            self.assertEqual(getattr(config, phase).backend, Backend.DISABLED)

    def test_non_dllm_cpu_configuration_is_unchanged(self):
        args = self._resolve(dllm_algorithm=None, attention_backend="intel_amx")
        self.assertEqual(resolution_result(args, "attention_backend"), "intel_amx")
        self.assertEqual(
            resolution_result(args, "cuda_graph_config").decode.backend, Backend.FULL
        )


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
