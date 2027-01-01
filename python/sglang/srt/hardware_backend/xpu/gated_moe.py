"""Xe3 weight-only gated MoE. Scale storage belongs to the layer, not the op."""

import torch

from sglang.srt.environ import envs


def prepare_scales(layer):
    if not envs.SGLANG_XPU_MXFP4_CACHE_SCALES.get():
        for name in ("_w13_scale_fp32", "_w2_scale_fp32"):
            if hasattr(layer, name):
                delattr(layer, name)
        return

    from sgl_kernel.gated_moe import expand_mxfp4_scales

    # Re-register after weight reload; never serialize the derived tensors.
    for name in ("w13", "w2"):
        layer.register_buffer(
            f"_{name}_scale_fp32",
            expand_mxfp4_scales(getattr(layer, f"{name}_weight_scale")),
            persistent=False,
        )


def situ_experts(layer, config, x, weights, ids, gate_up, down):
    from sgl_kernel.gated_moe import expand_mxfp4_scales
    from sgl_kernel.moe import fused_experts

    if not x.shape[0]:
        return torch.empty_like(x)
    if config.apply_router_weight_on_input or config.no_combine or not config.is_gated:
        raise NotImplementedError("XPU SiTU requires gated experts with output routing")
    if (
        config.gate_up_interleaved
        or getattr(layer, "w13_weight_bias", None) is not None
        or getattr(layer, "w2_weight_bias", None) is not None
    ):
        raise NotImplementedError("XPU SiTU requires bias-free [gate; up] weights")
    rows = envs.SGLANG_XPU_MXFP4_TILE_ROWS.get()
    if rows < 0:
        raise ValueError("SGLANG_XPU_MXFP4_TILE_ROWS must be nonnegative")
    if hasattr(layer, "_w13_scale_fp32"):
        scales = layer._w13_scale_fp32, layer._w2_scale_fp32
    else:
        # Expand once per forward, not once per tile.
        scales = (
            expand_mxfp4_scales(layer.w13_weight_scale),
            expand_mxfp4_scales(layer.w2_weight_scale),
        )
    gate_up = gate_up.view(torch.int8)
    down = down.view(torch.int8)

    def run(part):
        return fused_experts(
            x[part],
            gate_up,
            down,
            weights[part],
            ids[part],
            use_mxfp4_w4a16=True,
            mxfp4_scales_decoded=True,
            w1_scale=scales[0],
            w2_scale=scales[1],
            activation="situ",
            gemm1_alpha=config.gemm1_alpha,
            gemm1_limit=config.gemm1_clamp_limit,
            routed_scaling_factor=config.routed_scaling_factor,
            swiglu_limit=config.swiglu_limit,
        )

    if not rows or rows >= x.shape[0]:
        return run(slice(None))
    return torch.cat([run(slice(i, i + rows)) for i in range(0, x.shape[0], rows)])
