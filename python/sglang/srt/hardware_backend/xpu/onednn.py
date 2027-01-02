"""Run-to-run reproducible oneDNN GEMMs on Intel XPU."""

import logging

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


def make_onednn_deterministic() -> None:
    """Have oneDNN pick reduction-order-deterministic GEMM kernels
    (``torch.backends.mkldnn.deterministic``) unless
    ``SGLANG_XPU_ONEDNN_DETERMINISTIC=0``.

    For a few shapes oneDNN's default XPU matmul splits K across work-groups
    and sums the pieces with atomics, so identical inputs give different
    low-order bits from one call to the next. On B70 that is the
    hyper-connection down projection of Qwen4 prefill ([rows, 8192] x
    [8192, 256] at 300-3300 rows, not at 4096) and [300, 8192] x [8192, 2048].
    The ~1 bf16 ulp differences then flip MoE routing a few layers later, and
    batch-1 greedy outputs drift apart from the first token. The deterministic
    kernel is the one oneDNN already takes for every other shape; where it
    replaces the split-K one it is up to 2x slower for that GEMM (47 -> 92 us
    at 1040 rows), and the same at full 4096-row chunks.
    """
    if not envs.SGLANG_XPU_ONEDNN_DETERMINISTIC.get():
        return
    torch.backends.mkldnn.deterministic = True
    logger.info("oneDNN deterministic GEMMs enabled (SGLANG_XPU_ONEDNN_DETERMINISTIC)")
