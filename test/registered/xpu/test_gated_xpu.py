"""Synthetic operator tests; no model checkpoint or distributed server needed."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.activation import SituAndMul
from sglang.srt.layers.attention.linear.kernels import kda_triton
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput, biased_grouped_topk_gpu
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a16_mxfp4_moe import (
    CompressedTensorsW4A16Mxfp4MoE,
)
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_xpu_ci

register_xpu_ci(est_time=30, suite="extra-test-1-gpu-xpu")


class TestRecurrent(unittest.TestCase):
    def check_update(self, tokens, decode):
        torch.manual_seed(31)
        h = 4
        n = tokens if decode else 1
        packed = torch.randn(1, tokens, 3 * h, 128, dtype=torch.bfloat16, device="xpu")
        q, k, v = packed.chunk(3, dim=2)
        g = torch.randn_like(q)
        b = torch.randn(1, tokens, h, device="xpu", dtype=torch.bfloat16)
        a = torch.randn(1, 1, h, 1)
        bias = torch.randn(h, 128)
        pool = torch.randn(n + 1, h, 128, 128) * 0.01
        args = dict(
            A_log=a.xpu(),
            dt_bias=bias.flatten().xpu(),
            lower_bound=-5.0,
            ssm_states=pool.xpu(),
            cache_indices=torch.arange(1, n + 1, device="xpu", dtype=torch.int32),
            query_start_loc=torch.arange(n + 1, device="xpu", dtype=torch.int32)
            * (tokens // n),
        )
        kernel = kda_triton.TritonKDAKernel()
        with envs.SGLANG_XPU_RECURRENT_KDA.override(True):
            if decode:
                with patch.object(
                    kda_triton,
                    "fused_sigmoid_gating_delta_rule_update",
                    side_effect=AssertionError,
                ):
                    out = kernel.decode(q, k, v, g.reshape(tokens, -1), b[0], **args)
            else:
                with patch.object(kda_triton, "chunk_kda", side_effect=AssertionError):
                    out = kernel.extend(
                        q,
                        k,
                        v,
                        g,
                        b,
                        beta_is_raw=True,
                        extend_seq_lens_cpu=[tokens],
                        **args,
                    )
                for flags in (
                    dict(is_spec_decode=True),
                    dict(track_chunk_idx=object()),
                    dict(num_state_checkpoints=1),
                    dict(extend_seq_lens_cpu=[tokens - 1]),
                ):
                    with patch.object(kda_triton, "chunk_kda") as stock:
                        kernel.extend(
                            q,
                            k,
                            v,
                            g,
                            b,
                            beta_is_raw=True,
                            **{"extend_seq_lens_cpu": [tokens], **flags},
                            **args,
                        )
                        stock.assert_called_once()

        q, k, v, g, b = (x[0].float().cpu() for x in (q, k, v, g, b))
        q, k = (x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt() for x in (q, k))
        decay = (-5 * ((g + bias) * a.view(h, 1).exp()).sigmoid()).exp()
        state = pool[1:]
        expected = []
        for start in range(0, tokens, n):
            part = slice(start, start + n)
            state *= decay[part].unsqueeze(-2)
            key = k[part].unsqueeze(-1)
            delta = (v[part] - (state @ key).squeeze(-1)) * b[part].sigmoid().unsqueeze(
                -1
            )
            state += delta.unsqueeze(-1) @ key.transpose(-1, -2)
            expected.append((state @ q[part].unsqueeze(-1)).squeeze(-1) / 128**0.5)
        torch.testing.assert_close(
            out.cpu().float(), torch.cat(expected)[None], rtol=0.005, atol=2e-6
        )
        torch.testing.assert_close(args["ssm_states"].cpu(), pool, rtol=1e-4, atol=2e-6)

    def test_decode(self):
        self.check_update(7, True)

    def test_prefill(self):
        self.check_update(17, False)


class TestGatedMoE(unittest.TestCase):
    def setUp(self):
        try:
            from sgl_kernel import gated_moe
        except ImportError:
            self.skipTest("requires sgl-kernel-xpu gated_moe")
        self.ops = gated_moe
        self.enterContext(get_context().override_server_args())
        torch.manual_seed(12)

    def test_activation(self):
        act = SituAndMul(4, 25)
        x = torch.randn(17, 1024, dtype=torch.bfloat16, device="xpu")
        with patch.object(self.ops, "situ_and_mul", wraps=self.ops.situ_and_mul) as op:
            torch.testing.assert_close(act(x), act.forward_native(x))
            op.assert_called_once()

    def test_router(self):
        x = torch.randn(8, 512, device="xpu", dtype=torch.bfloat16)
        logits = torch.randn(8, 904, device="xpu")[:, :896]
        bias = torch.randn(896, device="xpu") * 0.1
        with (
            envs.SGLANG_XPU_WIDE_ROUTER.override(True),
            patch.object(
                self.ops, "wide_sigmoid_topk", wraps=self.ops.wide_sigmoid_topk
            ) as op,
        ):
            weights, ids = biased_grouped_topk_gpu(
                x,
                logits,
                bias,
                16,
                True,
                1,
                1,
                routed_scaling_factor=1.5,
                apply_routed_scaling_factor_on_output=True,
            )
            op.assert_called_once()
        scores = logits.cpu().sigmoid()
        chosen = (scores + bias.cpu()).topk(16).indices
        ref = scores.gather(1, chosen)
        torch.testing.assert_close(ids.cpu(), chosen.int())
        torch.testing.assert_close(weights.cpu(), 1.5 * ref / ref.sum(1, keepdim=True))

    def check_experts(self, split):
        from sgl_kernel.utils import is_xe3_arch

        if not is_xe3_arch():
            self.skipTest("Xe3 W4A16")
        d = 512
        layer = torch.nn.Module()
        config = MoeRunnerConfig(
            activation="situ",
            gemm1_alpha=4.0,
            gemm1_clamp_limit=25.0,
            gate_up_interleaved=False,
            routed_scaling_factor=1.0,
        )
        layer.moe_runner_config = config
        suffix = "_packed" if split else ""
        for name, rows, exponent in (("w13", 2 * d, 127), ("w2", d, 118)):
            data = torch.full((8, rows, d // 2), 0x22, dtype=torch.uint8, device="xpu")
            if name == "w13":
                data[:, d:] = 0x44
            setattr(layer, name + "_weight" + suffix, data)
            setattr(
                layer,
                name + "_weight_scale",
                torch.full(
                    (8, rows, d // 32), exponent, dtype=torch.uint8, device="xpu"
                ),
            )
        method = (
            CompressedTensorsW4A16Mxfp4MoE() if split else Mxfp4MoEMethod(prefix="test")
        )
        method.moe_runner_config = config
        apply = method.apply_weights if split else method.apply
        x = torch.full((5, d), 1 / d, device="xpu", dtype=torch.bfloat16)
        ids = torch.tensor(
            [[1, 2], [0, -1], [3, 4], [6, 7], [-1, -1]], device="xpu", dtype=torch.int32
        )
        topk = StandardTopKOutput(
            torch.full_like(ids, 0.5, dtype=torch.float32),
            ids,
            torch.empty(5, 8, device="xpu"),
        )
        dispatch = StandardDispatchOutput(x, None, topk)
        gate = torch.ones(5, d)
        expected = 4 * (gate / 4).tanh() * gate.sigmoid() * 25 * (2 * gate / 25).tanh()
        expected[1] *= 0.5
        expected[-1] = 0
        for cached, tile in ((False, 0), (True, 2), (True, 0), (False, 2)):
            with (
                envs.SGLANG_XPU_MXFP4_CACHE_SCALES.override(cached),
                envs.SGLANG_XPU_MXFP4_TILE_ROWS.override(tile),
            ):
                method.process_weights_after_loading(layer)
                self.assertEqual(hasattr(layer, "_w2_scale_fp32"), cached)
                self.assertNotIn("_w2_scale_fp32", layer.state_dict())
                output = apply(layer, dispatch).hidden_states
                torch.testing.assert_close(
                    output.float().cpu(), expected, rtol=0.01, atol=1e-5
                )
                layer.w2_weight_scale.add_(1)
                expected *= 2

    def test_split_experts(self):
        self.check_experts(True)

    def test_fused_experts(self):
        self.check_experts(False)


if __name__ == "__main__":
    unittest.main()
