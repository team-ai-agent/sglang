"""XpuCommunicator: eager all-gathers above the eager limit take oneCCL."""

import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.distributed.device_communicators.xpu_communicator import (
    XpuCommunicator,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _communicator(eager_max_bytes):
    comm = XpuCommunicator.__new__(XpuCommunicator)
    comm.disabled = False
    comm.symm_mem_comm = MagicMock()
    comm.symm_mem_comm.should_all_gather.return_value = True
    comm.eager_all_gather_max_bytes = eager_max_bytes
    return comm


class TestXpuEagerAllGatherRoute(unittest.TestCase):
    def _route(self, rows, capturing, eager_max_bytes=256 * 1024):
        comm = _communicator(eager_max_bytes)
        inp = torch.empty(rows, 2048, dtype=torch.bfloat16)
        out = torch.empty(2 * rows, 2048, dtype=torch.bfloat16)
        xpu = MagicMock()
        xpu.is_current_stream_capturing.return_value = capturing
        with patch.object(torch, "xpu", xpu, create=True):
            taken = comm.try_all_gather_into_tensor(out, inp)
        self.assertEqual(
            comm.symm_mem_comm.all_gather_into_tensor.call_count, int(taken)
        )
        return taken

    def test_small_eager_gather_keeps_the_one_shot_kernel(self):
        self.assertTrue(self._route(rows=64, capturing=False))  # 256 KiB

    def test_large_eager_gather_falls_back_to_oneccl(self):
        self.assertFalse(self._route(rows=2048, capturing=False))  # 8 MiB

    def test_captured_gather_keeps_the_one_shot_kernel_at_any_size(self):
        self.assertTrue(self._route(rows=2048, capturing=True))

    def test_gate_of_the_one_shot_kernel_still_applies(self):
        comm = _communicator(1 << 30)
        comm.symm_mem_comm.should_all_gather.return_value = False
        inp = torch.empty(4, 2048, dtype=torch.bfloat16)
        out = torch.empty(8, 2048, dtype=torch.bfloat16)
        self.assertFalse(comm.try_all_gather_into_tensor(out, inp))
        comm.symm_mem_comm.all_gather_into_tensor.assert_not_called()


if __name__ == "__main__":
    unittest.main()
