"""XpuCommunicator routing: eager all-gathers above the eager limit take oneCCL;
inside an XPU graph capture every collective takes the symmetric-memory kernels
(any size) or raises, since oneCCL calls are not recorded into the graph."""

import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.distributed.device_communicators import xpu_communicator
from sglang.srt.distributed.device_communicators.xpu_communicator import (
    XpuCommunicator,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _communicator(eager_max_bytes=256 * 1024, symm=True):
    comm = XpuCommunicator.__new__(XpuCommunicator)
    comm.disabled = False
    comm.group = MagicMock()
    comm.world_size = 2
    comm.eager_all_gather_max_bytes = eager_max_bytes
    comm.symm_mem_comm = MagicMock() if symm else None
    if symm:
        comm.symm_mem_comm.should_all_gather.return_value = True
        comm.symm_mem_comm.can_all_gather.return_value = True
    return comm


def _capturing(value):
    return patch.object(XpuCommunicator, "_capturing", staticmethod(lambda: value))


class TestXpuAllGatherRoute(unittest.TestCase):
    def _route(self, rows, capturing, eager_max_bytes=256 * 1024):
        comm = _communicator(eager_max_bytes)
        inp = torch.empty(rows, 2048, dtype=torch.bfloat16)
        out = torch.empty(2 * rows, 2048, dtype=torch.bfloat16)
        with _capturing(capturing):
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

    def test_captured_gather_past_the_slot_size_is_chunked_not_oneccl(self):
        comm = _communicator()
        comm.symm_mem_comm.should_all_gather.return_value = False  # > slot
        inp = torch.empty(136, 62080, dtype=torch.bfloat16)  # 16.1 MiB
        out = torch.empty(272, 62080, dtype=torch.bfloat16)
        with _capturing(True):
            self.assertTrue(comm.try_all_gather_into_tensor(out, inp))
        comm.symm_mem_comm.all_gather_into_tensor.assert_called_once_with(out, inp)

    def test_gate_of_the_one_shot_kernel_still_applies(self):
        comm = _communicator(1 << 30)
        comm.symm_mem_comm.should_all_gather.return_value = False
        inp = torch.empty(4, 2048, dtype=torch.bfloat16)
        out = torch.empty(8, 2048, dtype=torch.bfloat16)
        with _capturing(False):
            self.assertFalse(comm.try_all_gather_into_tensor(out, inp))
        comm.symm_mem_comm.all_gather_into_tensor.assert_not_called()

    def test_captured_gather_without_a_capturable_path_raises(self):
        inp = torch.empty(4, 2048, dtype=torch.bfloat16)
        out = torch.empty(8, 2048, dtype=torch.bfloat16)
        for comm in (_communicator(symm=False), _communicator()):
            if comm.symm_mem_comm is not None:
                comm.symm_mem_comm.can_all_gather.return_value = False
            with _capturing(True), self.assertRaisesRegex(RuntimeError, "stale"):
                comm.try_all_gather_into_tensor(out, inp)


class TestXpuAllReduceRoute(unittest.TestCase):
    def _run(self, comm, capturing, nbytes_ok):
        x = torch.empty(512, 2048, dtype=torch.bfloat16)  # 2 MiB
        if comm.symm_mem_comm is not None:
            comm.symm_mem_comm.should_all_reduce.return_value = nbytes_ok
            comm.symm_mem_comm.can_all_reduce.return_value = True
        with (
            _capturing(capturing),
            patch.object(xpu_communicator, "xpu_all_reduce_in_place") as oneccl,
        ):
            comm.all_reduce(x)
        return oneccl.call_count

    def test_small_all_reduce_takes_the_one_shot_kernel(self):
        comm = _communicator()
        self.assertEqual(self._run(comm, capturing=False, nbytes_ok=True), 0)
        comm.symm_mem_comm.all_reduce.assert_called_once()

    def test_large_eager_all_reduce_takes_oneccl(self):
        comm = _communicator()
        self.assertEqual(self._run(comm, capturing=False, nbytes_ok=False), 1)
        comm.symm_mem_comm.all_reduce.assert_not_called()

    def test_large_captured_all_reduce_is_chunked_not_oneccl(self):
        comm = _communicator()
        self.assertEqual(self._run(comm, capturing=True, nbytes_ok=False), 0)
        comm.symm_mem_comm.all_reduce.assert_called_once()

    def test_captured_all_reduce_without_symmetric_memory_raises(self):
        with self.assertRaisesRegex(RuntimeError, "stale"):
            self._run(_communicator(symm=False), capturing=True, nbytes_ok=False)

    def test_captured_arc_all_reduce_keeps_oneccl(self):
        comm = _communicator(symm=False)
        x = torch.empty(8, 2048, dtype=torch.bfloat16)
        with (
            _capturing(True),
            patch.object(
                xpu_communicator, "is_arc_allreduce_enabled", return_value=True
            ),
            patch.object(xpu_communicator, "xpu_all_reduce_in_place") as oneccl,
        ):
            comm.all_reduce(x)
        oneccl.assert_called_once()


if __name__ == "__main__":
    unittest.main()
