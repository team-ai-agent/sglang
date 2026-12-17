import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import mock_open, patch

from sglang.srt.utils import device
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

GIB = 1 << 30


def node_meminfo(total=100, free=70, active=5, inactive=3, reclaimable=2):
    counters = {
        "MemTotal": total,
        "MemFree": free,
        "Active(file)": active,
        "Inactive(file)": inactive,
        "SReclaimable": reclaimable,
        "FilePages": 90,
        "Shmem": 80,
    }
    return "".join(
        f"Node 0 {key}: {value * (GIB // 1024)} kB\n" for key, value in counters.items()
    )


class TestCPUMemorySizing(CustomTestCase):
    def setUp(self):
        super().setUp()
        patches = [
            patch.dict(os.environ, {"SGLANG_CPU_OMP_THREADS_BIND": "all"}),
            patch.object(device, "get_cpu_ids_by_node", return_value=list("012345")),
            patch.object(
                device,
                "parse_lscpu_topology",
                return_value=[(i, i, 0, i, i) for i in range(6)],
            ),
            patch.object(
                device.psutil,
                "virtual_memory",
                return_value=SimpleNamespace(total=600 * GIB),
            ),
            patch.object(device, "get_instance_memory_status", return_value=None),
            patch.object(device, "get_free_cpu_memory", return_value=540 * GIB),
            patch("builtins.open", mock_open(read_data=node_meminfo())),
        ]
        for mock in patches:
            mock.start()
            self.addCleanup(mock.stop)
        if hasattr(device, "_cpu_memory_node_shares"):
            device._cpu_memory_node_shares.cache_clear()
            self.addCleanup(device._cpu_memory_node_shares.cache_clear)

    def test_partial_tp_charges_local_weights_in_full(self):
        # Host average is 90 GiB after three ranks load 20 GiB each on six
        # nodes. The bound node has only 80 GiB left, not 90 GiB.
        self.assertEqual(device.get_available_gpu_memory("cpu", 0), 80)
        self.assertEqual(device.get_cpu_memory_capacity(), 100 * 1024)

    def test_file_lrus_not_shmem_are_reclaimable(self):
        self.assertEqual(device.get_available_gpu_memory("cpu", 0), 80)

    def test_uneven_node_load_is_not_hidden_by_host_average(self):
        with patch("builtins.open", mock_open(read_data=node_meminfo(free=10))):
            self.assertEqual(device.get_available_gpu_memory("cpu", 0), 20)

    def test_rank_selects_actual_sparse_numa_node_id(self):
        with (
            patch.object(device, "get_cpu_ids_by_node", return_value=["0", "1"]),
            patch.object(
                device,
                "parse_lscpu_topology",
                return_value=[(0, 0, 0, 2, 0), (1, 1, 0, 7, 1)],
            ),
            patch("builtins.open", mock_open(read_data=node_meminfo())) as opened,
        ):
            self.assertEqual(device.get_available_gpu_memory("cpu", 1), 80)
            opened.assert_called_once_with("/sys/devices/system/node/node7/meminfo")

    def test_cbb_groups_share_numa_memory(self):
        with (
            patch.object(device, "get_cpu_ids_by_node", return_value=["0", "1"]),
            patch.object(
                device,
                "parse_lscpu_topology",
                return_value=[(0, 0, 0, 0, 0), (1, 1, 0, 0, 1)],
            ),
        ):
            self.assertEqual(device.get_available_gpu_memory("cpu", 1), 40)
            self.assertEqual(device.get_cpu_memory_capacity(), 50 * 1024)

    def test_capacity_uses_smallest_binding_group(self):
        def open_node(path):
            total = 50 if "node4/" in path else 100
            return mock_open(read_data=node_meminfo(total=total))()

        with patch("builtins.open", side_effect=open_node):
            self.assertEqual(device.get_cpu_memory_capacity(), 50 * 1024)

    def test_cgroup_limits_still_bound_capacity_and_available_memory(self):
        with (
            patch.object(device, "get_instance_memory_status", return_value=120 * GIB),
            patch.object(device, "get_free_cpu_memory", return_value=60 * GIB),
        ):
            self.assertEqual(device.get_cpu_memory_capacity(), 20 * 1024)
            self.assertEqual(device.get_available_gpu_memory("cpu", 0), 10)

    def test_custom_binding_preserves_explicit_limit_warning(self):
        with patch.dict(os.environ, {"SGLANG_CPU_OMP_THREADS_BIND": "0-1|2-3"}):
            with self.assertLogs(device.logger, level="WARNING"):
                self.assertIsNone(device.get_cpu_memory_capacity())
            self.assertEqual(device.get_available_gpu_memory("cpu", 0), 90)

    def test_unavailable_sysfs_warns_and_preserves_host_fallback(self):
        with patch("builtins.open", side_effect=FileNotFoundError):
            with self.assertLogs(device.logger, level="WARNING"):
                self.assertEqual(device.get_available_gpu_memory("cpu", 0), 90)

    def test_empty_topology_uses_single_host_share(self):
        with patch.object(device, "get_cpu_ids_by_node", return_value=[]):
            self.assertEqual(device.get_available_gpu_memory("cpu", 0), 540)
            self.assertEqual(device.get_cpu_memory_capacity(), 600 * 1024)


class TestCPUMemoryFraction(CustomTestCase):
    def test_default_headroom_and_explicit_overrides(self):
        from sglang.srt.arg_groups.overrides import resolution_result
        from sglang.srt.server_args import ServerArgs

        config = {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "num_hidden_layers": 2,
            "vocab_size": 128,
            "max_position_embeddings": 2048,
        }
        with tempfile.TemporaryDirectory() as path:
            with open(os.path.join(path, "config.json"), "w") as f:
                json.dump(config, f)
            for target, explicit, expected in (
                ("cpu", None, 0.85),
                ("cpu", 0.95, 0.95),
                ("cpu", 0.7, 0.7),
                ("cuda", None, 0.98),
            ):
                with self.subTest(device=target, explicit=explicit):
                    args = ServerArgs(
                        model_path=path,
                        device=target,
                        mem_fraction_static=explicit,
                        chunked_prefill_size=2048,
                        max_prefill_tokens=2048,
                        disable_decode_cuda_graph=True,
                        disable_prefill_cuda_graph=True,
                        random_seed=42,
                    )
                    with patch(
                        "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
                        return_value=500 * 1024,
                    ):
                        args.resolve_once()
                    self.assertEqual(
                        resolution_result(args, "mem_fraction_static"), expected
                    )


if __name__ == "__main__":
    unittest.main()
