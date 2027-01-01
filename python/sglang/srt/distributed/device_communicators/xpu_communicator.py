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
    ARC_LL256_MAX_BYTES,
    is_arc_allreduce_enabled,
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

    @staticmethod
    def _capturing() -> bool:
        return torch.xpu.is_current_stream_capturing()

    @staticmethod
    def _not_capturable(op: str, t: torch.Tensor, reason: str) -> RuntimeError:
        # oneCCL collectives issued during XPU graph capture are not recorded:
        # the capture succeeds and every replay leaves stale data.
        return RuntimeError(
            f"XPU graph capture: {op} of a {tuple(t.shape)} {t.dtype} tensor "
            f"({t.numel() * t.element_size()} bytes) has no graph-capturable "
            f"path ({reason}); oneCCL would replay stale data. Disable the "
            "decode graph or lower its max batch size."
        )

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        comm = self.symm_mem_comm
        if comm is not None:
            # Inside a graph any size goes through the symmetric-memory
            # kernels; every rank captures the same sizes, so all agree.
            if comm.should_all_reduce(x) or (
                self._capturing() and comm.can_all_reduce(x)
            ):
                comm.all_reduce(x)
                return x
        if self._capturing() and not (
            is_arc_allreduce_enabled() and x.nbytes <= ARC_LL256_MAX_BYTES
        ):
            raise self._not_capturable(
                "all_reduce",
                x,
                (
                    "symmetric-memory collectives are off"
                    if comm is None
                    else "needs a contiguous bf16/fp32 tensor of even numel"
                ),
            )
        xpu_all_reduce_in_place(x, self.group, self.world_size)
        return x

    def try_all_gather_into_tensor(
        self, output: torch.Tensor, input_: torch.Tensor
    ) -> bool:
        """Graph-capturable all-gather; False if the caller must fall back to
        oneCCL (eager only: a capture with no capturable path raises)."""
        comm = self.symm_mem_comm
        if self._capturing():
            # Any size: inputs past one slot are gathered piece by piece.
            if comm is None or not comm.can_all_gather(output, input_):
                raise self._not_capturable(
                    "all_gather_into_tensor",
                    input_,
                    (
                        "symmetric-memory collectives are off"
                        if comm is None
                        else "needs contiguous same-dtype tensors of whole 32-bit words"
                    ),
                )
            comm.all_gather_into_tensor(output, input_)
            return True
        # Eager, oneCCL's ring is 2.4x faster for 8 MiB inputs. Every rank sees
        # the same size, so all take the same path.
        if (
            comm is None
            or not comm.should_all_gather(output, input_)
            or input_.numel() * input_.element_size() > self.eager_all_gather_max_bytes
        ):
            return False
        comm.all_gather_into_tensor(output, input_)
        return True
