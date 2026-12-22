"""Graph-capturable one-shot all-reduce / all-gather for Intel XPU.

oneCCL (2022.1.x) collectives cannot be recorded into SYCL graphs
("ext_oneapi_get_graph() can only be called on recording queues"), so decode
graph capture with TP>1 needs collectives that are plain device kernels.

These kernels use torch symmetric memory (IPC-mapped peer buffers) and the LL
protocol (as in NCCL's low-latency protocol): every 32-bit payload word is
sent with a 32-bit epoch flag as one 64-bit store into the peer's buffer, so
the receiver needs no memory fences -- it spins with uncached loads on its
*local* buffer until each word carries the current epoch. Epochs live on the
device (one counter per program id, identical on all ranks because every rank
issues the same sequence of collectives), which keeps the kernels replay-safe;
slots are double-buffered by epoch parity so a fast rank cannot overwrite data
a slow rank has not consumed yet.
"""

import logging

import torch
import torch.distributed as dist
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _ll_collective_kernel(
    inp_ptr,  # int32 view of the local input
    out_ptr,  # int32 view of the output
    n_words,  # 32-bit words per rank
    buf_ptrs_ptr,  # int64[world]: base address of each rank's symmetric buffer
    epoch_ptr,  # int32[max_blocks]: per-program epoch (local)
    slot_words,
    RANK: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    GATHER: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    pid = tl.program_id(0)
    epoch = tl.load(epoch_ptr + pid) + 1
    parity = epoch & 1
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_words
    w = tl.load(inp_ptr + offs, mask=mask, other=0)
    packed = (epoch.to(tl.int64) << 32) | (w.to(tl.int64) & 0xFFFFFFFF)
    for r in tl.static_range(WORLD):
        if r != RANK:
            peer = tl.load(buf_ptrs_ptr + r).to(tl.pointer_type(tl.int64))
            tl.store(
                peer + (parity * WORLD + RANK) * slot_words + offs, packed, mask=mask
            )

    mine = tl.load(buf_ptrs_ptr + RANK).to(tl.pointer_type(tl.int64))
    acc_lo = tl.zeros([BLOCK], dtype=tl.float32)
    acc_hi = tl.zeros([BLOCK], dtype=tl.float32)
    # Visit ranks in order so every rank reduces in the same order and produces
    # bit-identical results.
    for r in tl.static_range(WORLD):
        if r == RANK:
            wr = w
        else:
            src = mine + (parity * WORLD + r) * slot_words + offs
            # Spin until every word of this block carries the current epoch.
            # Only a scalar is loop-carried; once all flags match the slot is
            # stable until this rank finishes, so the payload is reloaded.
            ready = 0
            while ready == 0:
                v = tl.load(
                    src, mask=mask, other=0, cache_modifier=".cv", volatile=True
                )
                flag_ok = ((v >> 32).to(tl.int32) == epoch).to(tl.int32)
                ready = tl.min(tl.where(mask, flag_ok, 1), axis=0)
            v = tl.load(src, mask=mask, other=0, cache_modifier=".cv", volatile=True)
            wr = (v & 0xFFFFFFFF).to(tl.int32)
        if GATHER:
            tl.store(out_ptr + r * n_words + offs, wr, mask=mask)
        elif IS_BF16:
            acc_lo += (wr << 16).to(tl.float32, bitcast=True)
            acc_hi += (wr & -65536).to(tl.float32, bitcast=True)
        else:
            acc_lo += wr.to(tl.float32, bitcast=True)

    if not GATHER:
        # fp32 accumulation, a single rounding back to the input dtype.
        if IS_BF16:
            lo = acc_lo.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
            hi = acc_hi.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) << 16
            res = lo | hi
        else:
            res = acc_lo.to(tl.int32, bitcast=True)
        tl.store(out_ptr + offs, res, mask=mask)
    tl.store(epoch_ptr + pid, epoch)


def _as_i64(ptrs):
    # USM device addresses can have the top bit set; reinterpret as signed.
    return [p - (1 << 64) if p >= (1 << 63) else p for p in ptrs]


class XpuSymmMemComm:
    """One-shot LL all-reduce / all-gather for small tensors on XPU."""

    # 2 words per lane at 4 warps was fastest on B70 (PCIe P2P): ~6.4 us for an
    # 8x2048 bf16 all-reduce and ~7.9 us for 16x2048 inside an XPU graph.
    BLOCK = 128  # 32-bit words per program
    NUM_WARPS = 4

    def __init__(
        self,
        group: dist.ProcessGroup,
        device: torch.device,
        max_all_reduce_bytes: int = 1 << 20,
        max_all_gather_bytes: int = 16 << 20,
    ):
        import torch.distributed._symmetric_memory as symm_mem

        self.group = group
        self.rank = dist.get_rank(group)
        self.world = dist.get_world_size(group)
        self.max_all_reduce_bytes = max_all_reduce_bytes
        self.max_all_gather_bytes = max_all_gather_bytes
        self.slot_words = max(max_all_reduce_bytes, max_all_gather_bytes) // 4
        self.max_blocks = triton.cdiv(self.slot_words, self.BLOCK)
        # [parity][src rank][slot_words] of 64-bit (flag, payload) words.
        self.buf = symm_mem.empty(
            2 * self.world * self.slot_words, dtype=torch.int64, device=device
        )
        self.buf.zero_()
        self.hdl = symm_mem.rendezvous(self.buf, group.group_name)
        self.buf_ptrs = torch.tensor(
            _as_i64(self.hdl.buffer_ptrs), dtype=torch.int64, device=device
        )
        self.epochs = torch.zeros(self.max_blocks, dtype=torch.int32, device=device)
        torch.xpu.synchronize(device)
        dist.barrier(group=group)

    def should_all_reduce(self, t: torch.Tensor) -> bool:
        return (
            t.is_xpu
            and t.dtype in (torch.bfloat16, torch.float32)
            and t.is_contiguous()
            and t.numel() % 2 == 0
            and 0 < t.numel() * t.element_size() <= self.max_all_reduce_bytes
        )

    def should_all_gather(self, output: torch.Tensor, inp: torch.Tensor) -> bool:
        nbytes = inp.numel() * inp.element_size()
        return (
            inp.is_xpu
            and inp.is_contiguous()
            and output.is_contiguous()
            and output.dtype == inp.dtype
            and output.numel() == inp.numel() * self.world
            and nbytes % 4 == 0
            and 0 < nbytes <= self.max_all_gather_bytes
        )

    def _launch(self, inp, out, gather: bool):
        n_words = inp.numel() * inp.element_size() // 4
        _ll_collective_kernel[(triton.cdiv(n_words, self.BLOCK),)](
            inp.view(-1).view(torch.int32),
            out.view(-1).view(torch.int32),
            n_words,
            self.buf_ptrs,
            self.epochs,
            self.slot_words,
            RANK=self.rank,
            WORLD=self.world,
            BLOCK=self.BLOCK,
            GATHER=gather,
            IS_BF16=inp.dtype == torch.bfloat16,
            num_warps=self.NUM_WARPS,
        )

    def all_reduce(self, inp: torch.Tensor, out: torch.Tensor = None) -> torch.Tensor:
        out = inp if out is None else out
        self._launch(inp, out, gather=False)
        return out

    def all_gather_into_tensor(self, output: torch.Tensor, inp: torch.Tensor):
        """Concat-style gather along dim 0 (rank-major), like
        ``dist.all_gather_into_tensor``."""
        self._launch(inp, output, gather=True)
