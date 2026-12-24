"""Keep VRAM free for the xe driver beside torch's caching allocator."""

import logging

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_GIB = 1 << 30


def reserve_xpu_runtime_memory(gpu_id: int) -> None:
    """Cap torch's caching allocator so ``SGLANG_XPU_RUNTIME_RESERVE_GB`` of the card
    is left to allocations outside torch once the server has started.

    Level Zero, oneCCL and the symmetric-memory buffers hold memory outside torch,
    and more of it appears with the first real requests (module loads and scratch
    for kernels the startup graphs never ran: ~0.5 GiB per card for Qwen4 at TP2).
    Uncapped, the caching allocator grows into every remaining page; the xe driver
    then cannot allocate page tables when it rebinds the long-running compute VM
    (dmesg: ``VM worker error: -12``), bans the VM, and the next sync raises
    UR_RESULT_ERROR_DEVICE_LOST or the queue stalls. Called after the KV pools and
    graphs are allocated. Past the cap, torch releases cached blocks first and only
    then raises out-of-memory, which the server reports instead of losing the device.
    """
    reserve = envs.SGLANG_XPU_RUNTIME_RESERVE_GB.get() * _GIB
    if reserve <= 0:
        return
    free, total = torch.xpu.mem_get_info(gpu_id)
    if free <= reserve:
        # A cap here would leave torch no room for activations at all.
        logger.warning(
            "XPU: only %.2f GiB free after startup, less than the %.2f GiB "
            "SGLANG_XPU_RUNTIME_RESERVE_GB; leaving torch's allocator uncapped. "
            "Lower --mem-fraction-static to keep memory free for the driver.",
            free / _GIB,
            reserve / _GIB,
        )
        return
    reserved = torch.xpu.memory_reserved(gpu_id)
    limit = reserved + free - reserve
    torch.xpu.set_per_process_memory_fraction(limit / total, gpu_id)
    logger.info(
        "XPU: torch's allocator may grow to %.2f GiB (%.2f GiB above startup); "
        "%.2f GiB is left outside torch.",
        limit / _GIB,
        (limit - reserved) / _GIB,
        reserve / _GIB,
    )
