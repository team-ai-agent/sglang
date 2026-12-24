"""reserve_xpu_runtime_memory caps torch's XPU allocator so the configured reserve of
the card stays outside torch after startup."""

import unittest
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.xpu import memory
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_GIB = 1 << 30


class TestReserveXpuRuntimeMemory(CustomTestCase):
    def _run(self, *, free_gib, reserved_gib, total_gib=32.0, reserve_gib=1.0):
        with (
            envs.SGLANG_XPU_RUNTIME_RESERVE_GB.override(reserve_gib),
            mock.patch.object(
                torch.xpu,
                "mem_get_info",
                return_value=(int(free_gib * _GIB), int(total_gib * _GIB)),
            ),
            mock.patch.object(
                torch.xpu, "memory_reserved", return_value=int(reserved_gib * _GIB)
            ),
            mock.patch.object(torch.xpu, "set_per_process_memory_fraction") as cap,
        ):
            memory.reserve_xpu_runtime_memory(0)
        return cap

    def test_leaves_the_reserve_outside_torch(self):
        cap = self._run(free_gib=2.5, reserved_gib=27.0)
        cap.assert_called_once()
        fraction, gpu_id = cap.call_args.args
        self.assertEqual(gpu_id, 0)
        # torch may grow from 27 GiB by the 2.5 GiB free less the 1 GiB reserve.
        self.assertAlmostEqual(fraction * 32.0, 28.5, places=6)

    def test_too_little_free_warns_and_leaves_torch_uncapped(self):
        with self.assertLogs(memory.logger, level="WARNING") as logs:
            cap = self._run(free_gib=0.75, reserved_gib=27.0)
        self.assertIn("--mem-fraction-static", logs.output[0])
        cap.assert_not_called()

    def test_zero_reserve_leaves_torch_uncapped(self):
        cap = self._run(free_gib=2.5, reserved_gib=27.0, reserve_gib=0.0)
        cap.assert_not_called()


if __name__ == "__main__":
    unittest.main()
