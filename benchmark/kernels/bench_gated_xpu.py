"""Synthetic XPU operator latency; not model throughput.

Run this script with an XPU build providing sgl_kernel.gated_moe and Xe3
MXFP4 W4A16 support. It overrides each flag only for its corresponding case:

* SGLANG_XPU_WIDE_ROUTER=1: single-group, FP32 biased sigmoid routing with
    513-1024 experts, up to 16 picks and renormalization. Ties prefer low IDs.
* SGLANG_XPU_RECURRENT_KDA=1: BF16 safe-gate decode and single trimmed
    prompts of at most 128 tokens. State is FP32 and active slots must be unique.
* SGLANG_XPU_MXFP4_CACHE_SCALES=1: at load time, retain four extra bytes per
    group of 32 weights. Budget for all resident layers and experts before use.
* SGLANG_XPU_MXFP4_TILE_ROWS=N: split SiTU experts into N-token calls. Zero
    disables tiling. Benchmark the actual workload before enabling either option.

The flags default to off. SiTU W4A16 itself needs bias-free, non-interleaved
[gate; up] weights and the paired kernel package. The demo uses 32 hot experts,
not a full checkpoint, and excludes weight loading and compilation from timing.
"""

import statistics
import time
import uuid

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.activation import SituAndMul
from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput, biased_grouped_topk_gpu
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
from sglang.srt.runtime_context import get_context


def measure(name, op, reset=lambda: None):
    for _ in range(4):
        op()
    samples = []
    for _ in range(21):
        reset()
        torch.xpu.synchronize()
        start = time.perf_counter_ns()
        for _ in range(10):
            op()
        torch.xpu.synchronize()
        samples.append((time.perf_counter_ns() - start) / 10000)
    print(
        f"RESULT {name} median_us={statistics.median(samples):.2f} p95_us={sorted(samples)[19]:.2f}"
    )


def rand(*shape, dtype=torch.bfloat16):
    return torch.randn(shape, device="xpu", dtype=dtype)


def routing(rows):
    x = rand(rows, 6144)
    logits = rand(rows, 896, dtype=torch.float32)
    bias = rand(896, dtype=torch.float32) * 0.05
    act = SituAndMul(4, 25)
    measure(f"situ/{rows}/torch", lambda: act.forward_native(x))
    measure(f"situ/{rows}/xpu", lambda: act(x))

    def route():
        return biased_grouped_topk_gpu(x, logits, bias, 16, True, 1, 1)

    for enabled in (False, True):
        with envs.SGLANG_XPU_WIDE_ROUTER.override(enabled):
            weights, ids = route()
            ordered, perm = ids.sort(1)
            if not enabled:
                ref = ordered, weights.gather(1, perm)
            else:
                torch.testing.assert_close((ordered, weights.gather(1, perm)), ref)
            measure(f"routing/{rows}/wide={enabled}", route)


def experts(rows):
    # Keep full matrix widths, but allocate only a bounded set of hot experts.
    e, d, f = 32, 3584, 3072
    layer = torch.nn.Module()
    layer.moe_runner_config = MoeRunnerConfig(
        activation="situ",
        gemm1_alpha=4.0,
        gemm1_clamp_limit=25.0,
        gate_up_interleaved=False,
        routed_scaling_factor=1.0,
    )
    for prefix, n, k in (("w13", f * 2, d), ("w2", d, f)):
        data = torch.randint(256, (e, n, k // 2), dtype=torch.uint8, device="xpu")
        scale = torch.randint(
            118, 121, (e, n, k // 32), dtype=torch.uint8, device="xpu"
        )
        setattr(layer, prefix + "_weight", data)
        setattr(layer, prefix + "_weight_scale", scale)
    logits = rand(rows, e, dtype=torch.float32)
    weights, ids = logits.topk(16)
    topk = StandardTopKOutput(weights.softmax(1), ids.int(), logits)
    dispatch = StandardDispatchOutput(rand(rows, d), None, topk)
    method = Mxfp4MoEMethod(prefix="bench")
    method.moe_runner_config = layer.moe_runner_config

    def apply():
        return method.apply(layer, dispatch).hidden_states

    for cache in (False, True):
        with envs.SGLANG_XPU_MXFP4_CACHE_SCALES.override(cache):
            method.process_weights_after_loading(layer)
            for tile in (0, 16) if rows > 16 else (0,):
                with envs.SGLANG_XPU_MXFP4_TILE_ROWS.override(tile):
                    if not cache and not tile:
                        ref = apply()
                    else:
                        torch.testing.assert_close(apply(), ref)
                    measure(f"experts/{rows}/cache={cache}/tile={tile}", apply)


def attention(tokens, decode):
    heads = 24
    n = tokens if decode else 1
    q, k, v = rand(1, tokens, 3 * heads, 128).chunk(3, 2)
    gate, beta = rand(*q.shape), rand(1, tokens, heads)
    initial = rand(n, heads, 128, 128, dtype=torch.float32) * 0.01
    state = initial.clone()
    params = dict(
        A_log=rand(1, 1, heads, 1, dtype=torch.float32),
        dt_bias=rand(heads * 128, dtype=torch.float32),
        lower_bound=-5.0,
        ssm_states=state,
        cache_indices=torch.arange(n, device="xpu", dtype=torch.int32),
        query_start_loc=torch.arange(n + 1, device="xpu", dtype=torch.int32)
        * (tokens // n),
    )
    kernel = TritonKDAKernel()

    def update():
        if decode:
            return kernel.decode(q, k, v, gate.reshape(tokens, -1), beta[0], **params)
        # Stock prefill may use v and g as scratch. Charge both paths the copies.
        return kernel.extend(
            q,
            k,
            v.clone(),
            gate.clone(),
            beta,
            beta_is_raw=True,
            extend_seq_lens_cpu=[tokens],
            **params,
        )

    def reset():
        state.copy_(initial)

    for enabled in (False, True):
        with envs.SGLANG_XPU_RECURRENT_KDA.override(enabled):
            reset()
            out = update()
            if not enabled:
                ref = out.clone(), state.clone()
            else:
                for actual, expected in zip((out, state), ref):
                    error = (actual - expected).float().norm() / expected.float().norm()
                    assert error.item() < 0.025, error
            measure(f"kda/{tokens}/decode={decode}/recurrent={enabled}", update, reset)


@torch.inference_mode()
def run():
    print(f"task_id={uuid.uuid4()}")
    torch.manual_seed(737)
    with get_context().override_server_args():
        for rows in (1, 32):
            routing(rows)
            experts(rows)
            attention(rows, True)
        attention(128, False)


if __name__ == "__main__":
    run()
