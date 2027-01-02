"""Run-to-run reproducible oneDNN GEMMs on Intel XPU."""

import logging

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


def make_onednn_deterministic(deterministic_inference: bool) -> None:
    """Have oneDNN pick reduction-order-deterministic GEMM kernels
    (``torch.backends.mkldnn.deterministic``) under
    ``--enable-deterministic-inference`` or ``SGLANG_XPU_ONEDNN_DETERMINISTIC=1``.
    Off by default, like the rest of SGLang's deterministic mode.

    For a few shapes oneDNN's default XPU matmul splits K across work-groups
    and sums the pieces with atomics, so identical inputs give different
    low-order bits from one call to the next. On B70 that is the
    hyper-connection down projection of Qwen4 prefill ([rows, 8192] x
    [8192, 256] at 300-3300 rows, not at 4096) and [300, 8192] x [8192, 2048].
    The ~1 bf16 ulp differences then flip MoE routing a few layers later, and
    batch-1 greedy outputs drift apart from the first token.

    The batch-invariant mode of ``--enable-deterministic-inference`` already
    replaces aten mm / addmm; this also covers the oneDNN ops it leaves alone.
    The env switch alone gives run-to-run reproducible outputs at a fixed
    batch without the batch-invariant kernels (e.g. to compare greedy outputs
    across builds): the deterministic kernel is up to 2x slower for the split-K
    shapes (47 -> 92 us at 1040 rows) and the same at full 4096-row chunks.
    """
    if not (deterministic_inference or envs.SGLANG_XPU_ONEDNN_DETERMINISTIC.get()):
        return
    torch.backends.mkldnn.deterministic = True
    logger.info("oneDNN deterministic GEMMs enabled")
