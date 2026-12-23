"""Multi-XPU test for the graph-capturable symmetric-memory collectives.

Run on 2 Intel GPUs:
    torchrun --nproc-per-node 2 test/manual/distributed/test_xpu_symm_mem_comm.py

Checks eager and XPU-graph-replay results bit-for-bit against oneCCL
(fp32-accumulated all-reduce rounded once to the input dtype; all-gather),
for both all-reduce wire formats and past the 16-bit epoch wrap of the
packed bf16 format.
"""

import os

import torch
import torch.distributed as dist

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

    dist.barrier()
    if rank == 0:
        print("XpuSymmMemComm: eager + graph replay OK")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
