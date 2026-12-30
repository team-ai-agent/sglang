# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/distributed/device_communicators/xpu_communicator.py

import logging
from typing import Optional

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.xpu.graph_runner.arc_allreduce_guard import (
    record_arc_allreduce,
)
from sglang.srt.utils import is_xpu

logger = logging.getLogger(__name__)


def xpu_all_reduce_in_place(
    tensor: torch.Tensor, group: ProcessGroup, world_size: Optional[int] = None
) -> None:
    """In-place all-reduce on XPU.

    oneCCL reduces bf16 tensors in bf16 along the ring/tree, which accumulates
    bf16 rounding error and can suffer catastrophic cancellation across TP
    ranks. Upcasting bf16 to fp32 before the collective matches CUDA's
    custom_all_reduce fp32 accumulation; ``record_arc_allreduce`` tracks the
    buffer actually handed to oneCCL so the ARC LL256 graph guard pads the
    right byte size.

    Two ranks skip the upcast: each element is then one bf16 + bf16 addition,
    whose fp32 sum is exact, so oneCCL's rounded bf16 sum is bit-identical to
    the upcast result while moving half the bytes.
    """
    if world_size is None:
        world_size = dist.get_world_size(group)
    if tensor.dtype == torch.bfloat16 and world_size != 2:
        tmp = tensor.float()
        dist.all_reduce(tmp, group=group)
        record_arc_allreduce(group, tmp)
        tensor.copy_(tmp)
        return
    dist.all_reduce(tensor, group=group)
    record_arc_allreduce(group, tensor)


class XpuCommunicator:
    def __init__(self, group: ProcessGroup, device: Optional[torch.device] = None):
        if not is_xpu():
            self.disabled = True
            return
        self.disabled = False
        self.group = group
        self.world_size = dist.get_world_size(self.group)
        self.symm_mem_comm = None
        self.eager_all_gather_max_bytes = (
            envs.SGLANG_XPU_SYMM_MEM_ALLGATHER_EAGER_MAX_SIZE_KB.get() * 1024
        )
        if device is not None and envs.SGLANG_XPU_SYMM_MEM_COMM.get():
            self.symm_mem_comm = self._init_symm_mem_comm(device)

    def _init_symm_mem_comm(self, device: torch.device):
        """oneCCL collectives cannot be recorded into XPU graphs, so small
        all-reduces / all-gathers use symmetric-memory kernels that can. Ranks
        agree on enablement so every rank takes the same path for every call."""
        comm, err = None, None
        try:
            from sglang.srt.distributed.device_communicators.xpu_symm_mem_comm import (
                XpuSymmMemComm,
            )

            ar_kb = envs.SGLANG_XPU_SYMM_MEM_ALLREDUCE_MAX_SIZE_KB.get()
            ag_kb = envs.SGLANG_XPU_SYMM_MEM_ALLGATHER_MAX_SIZE_KB.get()
            comm = XpuSymmMemComm(
                self.group,
                device,
                max_all_reduce_bytes=ar_kb * 1024,
                max_all_gather_bytes=ag_kb * 1024,
            )
        except Exception as e:  # pragma: no cover - depends on driver/IPC support
            err = e
        ok = torch.tensor([int(comm is not None)], dtype=torch.int32, device=device)
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=self.group)
        if ok.item() == 0:
            logger.warning(
                "XPU symmetric-memory collectives disabled (%s); decode graph "
                "capture with TP>1 needs them, falling back to oneCCL.",
                err or "disabled on a peer rank",
            )
            return None
        return comm

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        if self.symm_mem_comm is not None and self.symm_mem_comm.should_all_reduce(x):
            self.symm_mem_comm.all_reduce(x)
            return x
        xpu_all_reduce_in_place(x, self.group, self.world_size)
        return x

    def try_all_gather_into_tensor(
        self, output: torch.Tensor, input_: torch.Tensor
    ) -> bool:
        """Graph-capturable all-gather; False if the caller must fall back."""
        comm = self.symm_mem_comm
        if comm is None or not comm.should_all_gather(output, input_):
            return False
        # Every rank sees the same size and capture state, so all take the
        # same path. Eager, oneCCL's ring is 2.4x faster for 8 MiB inputs.
        if (
            input_.numel() * input_.element_size() > self.eager_all_gather_max_bytes
            and not torch.xpu.is_current_stream_capturing()
        ):
            return False
        comm.all_gather_into_tensor(output, input_)
        return True
