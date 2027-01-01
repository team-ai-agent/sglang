"""Multi-XPU test for the graph-capturable symmetric-memory collectives.

Run on 2 Intel GPUs:
    torchrun --nproc-per-node 2 test/manual/distributed/test_xpu_symm_mem_comm.py

Checks eager and XPU-graph-replay results bit-for-bit against oneCCL
(fp32-accumulated all-reduce rounded once to the input dtype; all-gather),
for both all-reduce wire formats and past the 16-bit epoch wrap of the
packed bf16 format; tensors past the slot sizes run in pieces (as inside XPU
graph capture), directly and through ``XpuCommunicator``.
"""

import os

import torch
import torch.distributed as dist

from sglang.srt.distributed.device_communicators.xpu_communicator import (
    XpuCommunicator,
)
from sglang.srt.distributed.device_communicators.xpu_symm_mem_comm import (
    XpuSymmMemComm,
)


def _ref_all_reduce(x):
    r = x.float().clone()
    dist.all_reduce(r)
    return r.to(x.dtype)


def _ref_all_gather(x, world):
    o = torch.empty((world * x.shape[0],) + x.shape[1:], dtype=x.dtype, device=x.device)
    dist.all_gather_into_tensor(o, x)
    return o


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.xpu.set_device(rank)
    dev = torch.device(f"xpu:{rank}")
    dist.init_process_group("xccl", rank=rank, world_size=world, device_id=dev)
    comm = XpuSymmMemComm(dist.group.WORLD, dev)
    torch.manual_seed(rank)

    for dtype in (torch.bfloat16, torch.float32):
        for shape in (
            (1, 2048),
            (4, 2048),
            (8, 2048),
            (16, 2048),
            (37, 2048),
            (64, 2048),
            (7, 2050),
            (3, 124160),
            (16, 124160),
        ):
            x = torch.randn(shape, device=dev, dtype=dtype)
            if comm.should_all_reduce(x):
                assert torch.equal(comm.all_reduce(x.clone()), _ref_all_reduce(x))
            out = torch.empty((world * shape[0],) + shape[1:], dtype=dtype, device=dev)
            if comm.should_all_gather(out, x):
                comm.all_gather_into_tensor(out, x)
                assert torch.equal(out, _ref_all_gather(x, world))

    # A decode-like graph: many all-reduces plus a logits all-gather, replayed.
    xs = [torch.randn(8, 2048, device=dev, dtype=torch.bfloat16) for _ in range(30)]
    outs = [torch.empty_like(x) for x in xs]
    logits = torch.randn(8, 124160, device=dev, dtype=torch.bfloat16)
    gathered = torch.empty(8 * world, 124160, device=dev, dtype=torch.bfloat16)

    def step():
        for x, o in zip(xs, outs):
            comm.all_reduce(x, o)
        comm.all_gather_into_tensor(gathered, logits)

    step()
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        step()
    for _ in range(20):
        for x in xs:
            x.normal_()
        logits.normal_()
        graph.replay()
        torch.xpu.synchronize()
        for x, o in zip(xs, outs):
            assert torch.equal(o, _ref_all_reduce(x))
        assert torch.equal(gathered, _ref_all_gather(logits, world))

    # Packed bf16 all-reduce: in place, and across the 16-bit epoch wrap. `short`
    # leaves the tail of `full`'s last full program untouched; after exactly
    # 2**16 - 1 short collectives `full` reuses that program at an epoch whose
    # 16-bit flag equals the one its stale tail words still carry.
    block_elems = 3 * comm.BLOCK
    short = torch.randn(45 * block_elems - 300, device=dev).bfloat16()
    full = torch.randn(45 * block_elems + 100, device=dev).bfloat16()
    for x in (short, full):
        assert x.numel() * 2 >= comm.BF16X3_MIN_BYTES
        y = x.clone()
        assert comm.all_reduce(y) is y and torch.equal(y, _ref_all_reduce(x))
    short_out = torch.empty_like(short)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        for _ in range(1023):
            comm.all_reduce(short, short_out)
    for _ in range(64):  # 64 * 1023 = 2**16 - 64
        graph.replay()
    for _ in range(63):
        comm.all_reduce(short, short_out)
    full.normal_()
    assert torch.equal(comm.all_reduce(full.clone()), _ref_all_reduce(full))
    assert torch.equal(short_out, _ref_all_reduce(short))
    assert int(comm.bf16_epochs.max()) > 1 << 16

    # Pieces: small slots, so these all span several one-shot collectives
    # (odd tails, both all-reduce wire formats, fp32), eager and replayed.
    small = XpuSymmMemComm(
        dist.group.WORLD,
        dev,
        max_all_reduce_bytes=64 << 10,
        max_all_gather_bytes=96 << 10,
    )
    cases = [
        torch.randn(shape, device=dev, dtype=dtype)
        for dtype in (torch.bfloat16, torch.float32)
        for shape in ((37, 2048), (3, 124160), (1, 98306))
    ]
    for x in cases:
        assert not small.should_all_reduce(x) and small.can_all_reduce(x)
        assert torch.equal(small.all_reduce(x.clone()), _ref_all_reduce(x))
        out = torch.empty(
            (world * x.shape[0],) + x.shape[1:], dtype=x.dtype, device=dev
        )
        assert not small.should_all_gather(out, x) and small.can_all_gather(out, x)
        small.all_gather_into_tensor(out, x)
        assert torch.equal(out, _ref_all_gather(x, world))
    ar_outs = [torch.empty_like(x) for x in cases]
    ag_outs = [
        torch.empty((world * x.shape[0],) + x.shape[1:], dtype=x.dtype, device=dev)
        for x in cases
    ]

    def pieces():
        for x, o, g in zip(cases, ar_outs, ag_outs):
            small.all_reduce(x, o)
            small.all_gather_into_tensor(g, x)

    pieces()
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        pieces()
    for _ in range(10):
        for x in cases:
            x.normal_()
        graph.replay()
        torch.xpu.synchronize()
        for x, o, g in zip(cases, ar_outs, ag_outs):
            assert torch.equal(o, _ref_all_reduce(x))
            assert torch.equal(g, _ref_all_gather(x, world))

    # XpuCommunicator with its default limits: a DFLASH verify graph at bs 17
    # gathers 136 x 62080 bf16 logits per rank (past the 16 MiB slot) and a
    # 2 MiB all-reduce (past 1 MiB). Before, both went to oneCCL during capture
    # and every replay returned stale data.
    xc = XpuCommunicator(dist.group.WORLD, dev)
    logits = torch.randn(136, 62080, device=dev, dtype=torch.bfloat16)
    gathered = torch.empty(world * 136, 62080, device=dev, dtype=torch.bfloat16)
    h_in = torch.randn(512, 2048, device=dev, dtype=torch.bfloat16)
    h = torch.empty_like(h_in)

    def verify_step():
        assert xc.try_all_gather_into_tensor(gathered, logits)
        h.copy_(h_in)
        xc.all_reduce(h)

    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        verify_step()
    for _ in range(10):
        logits.normal_()
        h_in.normal_()
        graph.replay()
        torch.xpu.synchronize()
        assert torch.equal(gathered, _ref_all_gather(logits, world))
        assert torch.equal(h, _ref_all_reduce(h_in))
    # Eager, the large gather still takes oneCCL.
    assert not xc.try_all_gather_into_tensor(gathered, logits)

    dist.barrier()
    if rank == 0:
        print("XpuSymmMemComm: eager + graph replay OK (incl. pieces)")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
