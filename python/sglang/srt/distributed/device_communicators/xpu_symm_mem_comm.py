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

A bf16 all-reduce packs three bf16 values and a 16-bit epoch flag into each
64-bit store (75% payload instead of 50%), so it puts a third fewer bytes on the
P2P link; it accumulates in fp32 in rank order exactly like the 32-bit path.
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
    out_stride,  # gather: 32-bit words between two ranks' blocks of the output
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
            tl.store(out_ptr + r * out_stride + offs, wr, mask=mask)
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


@triton.jit
def _ll_bf16x3_all_reduce_kernel(
    inp_ptr,  # int16 view of the local bf16 input
    out_ptr,  # bf16 output (may alias the input)
    n_elems,
    buf_ptrs_ptr,  # int64[world]: base address of each rank's symmetric buffer
    epoch_ptr,  # int32[blocks]: per-program epoch (local)
    slot_words,
    RANK: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    epoch = tl.load(epoch_ptr + pid) + 1
    parity = epoch & 1
    flag = (epoch & 0xFFFF).to(tl.int64)
    words = pid * BLOCK + tl.arange(0, BLOCK)
    e0 = words * 3
    m0 = e0 < n_elems
    m1 = e0 + 1 < n_elems
    m2 = e0 + 2 < n_elems
    x0 = tl.load(inp_ptr + e0, mask=m0, other=0).to(tl.int64) & 0xFFFF
    x1 = tl.load(inp_ptr + e0 + 1, mask=m1, other=0).to(tl.int64) & 0xFFFF
    x2 = tl.load(inp_ptr + e0 + 2, mask=m2, other=0).to(tl.int64) & 0xFFFF
    packed = (flag << 48) | (x2 << 32) | (x1 << 16) | x0
    # Whole blocks, tail included: every word of a program's slot then carries
    # the epoch two collectives back, which a 16-bit flag cannot confuse with
    # the current one.
    for r in tl.static_range(WORLD):
        if r != RANK:
            peer = tl.load(buf_ptrs_ptr + r).to(tl.pointer_type(tl.int64))
            tl.store(peer + (parity * WORLD + RANK) * slot_words + words, packed)

    mine = tl.load(buf_ptrs_ptr + RANK).to(tl.pointer_type(tl.int64))
    acc0 = tl.zeros([BLOCK], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK], dtype=tl.float32)
    # Same rank order on every rank: bit-identical results.
    for r in tl.static_range(WORLD):
        if r == RANK:
            v = packed
        else:
            src = mine + (parity * WORLD + r) * slot_words + words
            ready = 0
            while ready == 0:
                v = tl.load(src, cache_modifier=".cv", volatile=True)
                ready = tl.min((((v >> 48) & 0xFFFF) == flag).to(tl.int32), axis=0)
            v = tl.load(src, cache_modifier=".cv", volatile=True)
        acc0 += ((v & 0xFFFF).to(tl.int32) << 16).to(tl.float32, bitcast=True)
        acc1 += (((v >> 16) & 0xFFFF).to(tl.int32) << 16).to(tl.float32, bitcast=True)
        acc2 += (((v >> 32) & 0xFFFF).to(tl.int32) << 16).to(tl.float32, bitcast=True)

    # fp32 accumulation, a single rounding back to bf16.
    tl.store(out_ptr + e0, acc0.to(tl.bfloat16), mask=m0)
    tl.store(out_ptr + e0 + 1, acc1.to(tl.bfloat16), mask=m1)
    tl.store(out_ptr + e0 + 2, acc2.to(tl.bfloat16), mask=m2)
    tl.store(epoch_ptr + pid, epoch)


def _as_i64(ptrs):
    # USM device addresses can have the top bit set; reinterpret as signed.
    return [p - (1 << 64) if p >= (1 << 63) else p for p in ptrs]


class XpuSymmMemComm:
    """One-shot LL all-reduce / all-gather for small tensors on XPU.

    ``should_all_reduce`` / ``should_all_gather`` take tensors up to the
    one-shot size limits. ``can_all_reduce`` / ``can_all_gather`` drop the size
    limit: larger tensors run as a sequence of one-shot collectives over
    pieces that fit the slots, which is what XPU graph capture needs (oneCCL
    calls are not recorded into the graph and replay stale data).
    """

    # 2 words per lane at 4 warps was fastest on B70 (PCIe P2P): ~6.4 us for an
    # 8x2048 bf16 all-reduce and ~7.9 us for 16x2048 inside an XPU graph.
    BLOCK = 128  # 32-bit words per program
    NUM_WARPS = 4
    # bf16 all-reduces from 32 KB (8x2048) up pack three values per store:
    # 6.2 -> 5.8 us at 8x2048, 10.6 -> 8.8 us at 32x2048, 16.6 -> 12.9 us at
    # 64x2048 on B70. Below that the 32-bit path's lighter loads win by ~0.2 us.
    BF16X3_MIN_BYTES = 32 << 10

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
        # bf16 all-reduce: its own slots and epochs, since its 16-bit flags must
        # not meet the 32-bit path's words.
        self.bf16_slot_words = (
            triton.cdiv(triton.cdiv(max_all_reduce_bytes // 2, 3), self.BLOCK)
            * self.BLOCK
        )
        self.bf16_buf = symm_mem.empty(
            2 * self.world * self.bf16_slot_words, dtype=torch.int64, device=device
        )
        self.bf16_buf.zero_()
        self.bf16_hdl = symm_mem.rendezvous(self.bf16_buf, group.group_name)
        self.bf16_buf_ptrs = torch.tensor(
            _as_i64(self.bf16_hdl.buffer_ptrs), dtype=torch.int64, device=device
        )
        self.bf16_epochs = torch.zeros(
            self.bf16_slot_words // self.BLOCK, dtype=torch.int32, device=device
        )
        torch.xpu.synchronize(device)
        dist.barrier(group=group)

    def can_all_reduce(self, t: torch.Tensor) -> bool:
        return (
            t.is_xpu
            and t.dtype in (torch.bfloat16, torch.float32)
            and t.is_contiguous()
            and t.numel() % 2 == 0
            and t.numel() > 0
        )

    def should_all_reduce(self, t: torch.Tensor) -> bool:
        return (
            self.can_all_reduce(t)
            and t.numel() * t.element_size() <= self.max_all_reduce_bytes
        )

    def can_all_gather(self, output: torch.Tensor, inp: torch.Tensor) -> bool:
        nbytes = inp.numel() * inp.element_size()
        return (
            inp.is_xpu
            and inp.is_contiguous()
            and output.is_contiguous()
            and output.dtype == inp.dtype
            and output.numel() == inp.numel() * self.world
            and nbytes % 4 == 0
            and nbytes > 0
        )

    def should_all_gather(self, output: torch.Tensor, inp: torch.Tensor) -> bool:
        return (
            self.can_all_gather(output, inp)
            and inp.numel() * inp.element_size() <= self.max_all_gather_bytes
        )

    def _launch(self, inp, out, gather: bool, out_stride: int = 0):
        n_words = inp.numel() * inp.element_size() // 4
        _ll_collective_kernel[(triton.cdiv(n_words, self.BLOCK),)](
            inp.view(-1).view(torch.int32),
            out.view(-1).view(torch.int32),
            n_words,
            out_stride or n_words,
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

    def _launch_bf16_all_reduce(self, inp, out):
        n_elems = inp.numel()
        _ll_bf16x3_all_reduce_kernel[(triton.cdiv(n_elems, 3 * self.BLOCK),)](
            inp.view(-1).view(torch.int16),
            out.view(-1),
            n_elems,
            self.bf16_buf_ptrs,
            self.bf16_epochs,
            self.bf16_slot_words,
            RANK=self.rank,
            WORLD=self.world,
            BLOCK=self.BLOCK,
            num_warps=self.NUM_WARPS,
        )

    def _all_reduce_piece(self, inp: torch.Tensor, out: torch.Tensor):
        if inp.dtype == torch.bfloat16 and inp.numel() * 2 >= self.BF16X3_MIN_BYTES:
            self._launch_bf16_all_reduce(inp, out)
        else:
            self._launch(inp, out, gather=False)

    def all_reduce(self, inp: torch.Tensor, out: torch.Tensor = None) -> torch.Tensor:
        """All-reduce (``out`` may alias ``inp``). Tensors past
        ``max_all_reduce_bytes`` are reduced in consecutive pieces."""
        out = inp if out is None else out
        n = inp.numel()
        piece = (self.max_all_reduce_bytes // inp.element_size()) & ~1
        if n <= piece:
            self._all_reduce_piece(inp, out)
            return out
        flat_in, flat_out = inp.view(-1), out.view(-1)
        for start in range(0, n, piece):
            end = min(start + piece, n)
            self._all_reduce_piece(flat_in[start:end], flat_out[start:end])
        return out

    def all_gather_into_tensor(self, output: torch.Tensor, inp: torch.Tensor):
        """Concat-style gather along dim 0 (rank-major), like
        ``dist.all_gather_into_tensor``. Inputs past one slot are gathered in
        consecutive pieces, each written straight into every rank's block of
        ``output``."""
        n_words = inp.numel() * inp.element_size() // 4
        if n_words <= self.slot_words:
            self._launch(inp, output, gather=True)
            return
        in_words = inp.view(-1).view(torch.int32)
        out_words = output.view(-1).view(torch.int32)
        for start in range(0, n_words, self.slot_words):
            end = min(start + self.slot_words, n_words)
            self._launch(
                in_words[start:end], out_words[start:], gather=True, out_stride=n_words
            )
