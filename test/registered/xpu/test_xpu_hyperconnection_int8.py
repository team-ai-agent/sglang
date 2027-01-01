"""Online INT8 hyper-connection mix weights on XPU.

With an ``Int8W8A16Config`` that sets ``hc_mix``, ``GatedResidual`` takes
``XpuInt8HcMixMethod`` as its quant method: after loading, the mix projections
hold int8 rows plus fp32 row scales, ``mix`` runs ``hc_mix_xpu`` on them at
decode row counts and the BF16 prefill mix on dequantized copies past them.
Each must match an fp32 mix over the dequantized weights as closely as the BF16
kernels match theirs, and stay close to the BF16 site it was quantized from.
"""

import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from sglang.srt.hardware_backend.xpu.kernels import hyperconnection as xpu_hc
from sglang.srt.hardware_backend.xpu.quantization.int8_w8a16 import (
    XpuInt8HcMixMethod,
    dequantize_int8_per_row,
    quantize_int8_per_row,
)
from sglang.srt.layers import hyperconnection
from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig
from sglang.srt.layers.quantization.w8a16_int8 import Int8W8A16Config
from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=60, suite="extra-test-1-gpu-xpu")

DEV = "xpu"
HC, HS, LOWRANK = 4, 2048, 256
DECODE_ROWS = (1, 8, 16, 32, 64, 128, 192)
PREFILL_ROWS = (193, 1000)
PREFIX = "model.layers.0.attn_hyper_connection"


def _rel_err(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.float() - ref).abs().max() / ref.abs().max()).item()


def _config():
    return HyperConnectionConfig(
        hc_count=HC,
        hidden_size=HS,
        params_dtype=torch.bfloat16,
        hc_lowrank=LOWRANK,
        rms_norm_eps=1e-6,
        hc_per_branch_norm=True,
    )


@unittest.skipUnless(is_xpu(), "requires XPU")
class TestXpuHyperConnectionInt8(CustomTestCase):
    @classmethod
    @torch.no_grad()
    def setUpClass(cls):
        torch.manual_seed(0)
        quant_config = Int8W8A16Config(hc_mix=True)
        cls.bf16 = GatedResidual(_config()).to(device=DEV, dtype=torch.bfloat16)
        cls.bf16.input_mix_weight_down.weight.normal_(0, 0.02)
        cls.bf16.input_mix_weight_up.weight.normal_(0, 0.05)
        cls.bf16.block_inject_weight.weight.normal_(0, 0.02)
        cls.bf16.hc_norm.weight.normal_(0, 0.1)
        cls.site = GatedResidual(
            _config(), quant_config=quant_config, prefix=PREFIX
        ).to(device=DEV, dtype=torch.bfloat16)
        cls.site.load_state_dict(cls.bf16.state_dict())
        cls.site.quant_method.process_weights_after_loading(cls.site)

    def _input(self, rows):
        gen = torch.Generator(device=DEV).manual_seed(rows)
        return torch.randn(
            rows, HC * HS, device=DEV, dtype=torch.bfloat16, generator=gen
        )

    def _ref_mix(self, xn):
        down = self.site.input_mix_weight_down
        up = self.site.input_mix_weight_up
        w_down = down.weight.float() * down.weight_scale[:, None]
        w_up = up.weight.float() * up.weight_scale[:, None]
        xn = xn.float()
        d = F.silu(xn @ w_down.t() / HC)
        gate = torch.sigmoid(d @ w_up.t())
        return (gate.unflatten(-1, (HC, HS)) * xn.unflatten(-1, (HC, HS))).mean(-2)

    def test_quant_method_only_for_hc_mix_configs(self):
        self.assertIsInstance(self.site.quant_method, XpuInt8HcMixMethod)
        for quant_config in (None, Int8W8A16Config()):
            site = GatedResidual(_config(), quant_config=quant_config, prefix=PREFIX)
            self.assertIsNone(getattr(site, "quant_method", None))
            self.assertFalse(site.xpu_int8_mix)
        ignored = Int8W8A16Config(hc_mix=True, ignored_layers=["attn_hyper_connection"])
        site = GatedResidual(_config(), quant_config=ignored, prefix=PREFIX)
        self.assertIsNone(getattr(site, "quant_method", None))

    def test_mix_weights_quantized_per_row(self):
        self.assertTrue(self.site.xpu_int8_mix)
        for name in ("input_mix_weight_down", "input_mix_weight_up"):
            with self.subTest(name=name):
                q, scale = quantize_int8_per_row(getattr(self.bf16, name).weight)
                linear = getattr(self.site, name)
                torch.testing.assert_close(linear.weight, q, atol=0, rtol=0)
                torch.testing.assert_close(linear.weight_scale, scale, atol=0, rtol=0)
        # The inject projection and the norm stay BF16.
        self.assertEqual(self.site.block_inject_weight.weight.dtype, torch.bfloat16)
        self.assertEqual(self.site.hc_norm.weight.dtype, torch.bfloat16)

    @torch.no_grad()
    def test_dequantize_matches_torch(self):
        down = self.site.input_mix_weight_down
        ref = (down.weight.float() * down.weight_scale[:, None]).to(torch.bfloat16)
        out = dequantize_int8_per_row(down.weight, down.weight_scale)
        torch.testing.assert_close(out, ref, atol=0, rtol=0)
        empty = torch.empty(0, 64, dtype=torch.int8, device=DEV)
        self.assertEqual(
            dequantize_int8_per_row(empty, torch.empty(0, device=DEV)).shape, (0, 64)
        )

    @torch.no_grad()
    def test_mix_matches_reference(self):
        for rows in DECODE_ROWS + PREFILL_ROWS:
            with self.subTest(rows=rows):
                x = self._input(rows)
                xn = self.site.hc_norm(x)
                with (
                    mock.patch.object(
                        hyperconnection, "hc_mix_xpu", wraps=xpu_hc.hc_mix_xpu
                    ) as fused,
                    mock.patch.object(
                        hyperconnection,
                        "hc_mix_prefill_xpu",
                        wraps=xpu_hc.hc_mix_prefill_xpu,
                    ) as prefill,
                ):
                    out, residuals = self.site.mix(x, prepared_norm=xn)
                decode = rows <= xpu_hc.HC_MIX_XPU_MAX_ROWS
                self.assertEqual(fused.called, decode)
                if decode:
                    self.assertEqual(fused.call_args.args[1].dtype, torch.int8)
                elif xpu_hc._has_mix_up_prefill():
                    self.assertTrue(prefill.called)
                    self.assertEqual(prefill.call_args.args[1].dtype, torch.bfloat16)
                self.assertIs(residuals[1], xn)
                self.assertEqual(
                    (out.dtype, tuple(out.shape)), (torch.bfloat16, (rows, HS))
                )
                self.assertLess(_rel_err(out, self._ref_mix(xn)), 8e-3)
                bf16_out, _ = self.bf16.mix(x, prepared_norm=xn)
                self.assertLess(_rel_err(out, bf16_out.float()), 3e-2)

    @torch.no_grad()
    def test_graph_replay_is_deterministic(self):
        for rows in (8, 128, 256):
            with self.subTest(rows=rows):
                x = self._input(rows)

                def step():
                    return self.site.mix(x)[0]

                stream = torch.xpu.Stream()
                with torch.xpu.stream(stream):
                    eager = step()
                torch.xpu.synchronize()
                graph = torch.xpu.XPUGraph()
                with torch.xpu.graph(graph, stream=stream):
                    captured = step()
                for _ in range(3):
                    graph.replay()
                    torch.xpu.synchronize()
                    torch.testing.assert_close(captured, eager, atol=0, rtol=0)

    @torch.no_grad()
    def test_preload_mix_configs_are_bitwise(self):
        # Up to 64 rows the INT8 mix takes the preload up kernel; every row
        # count must match the loop kernels bit for bit.
        down = self.site.input_mix_weight_down
        up = self.site.input_mix_weight_up
        loop_cfgs = {
            16: xpu_hc._MixConfig(16, 8, 64, 128, 8, 16, 32, 64, 8),
            64: xpu_hc._MixConfig(32, 8, 64, 128, 16, 16, 32, 64, 4),
        }
        for rows in (1, 5, 8, 9, 16, 17, 31, 32, 33, 48, 64):
            with self.subTest(rows=rows):
                cfg = xpu_hc._mix_config_int8(rows, HC, LOWRANK)
                self.assertTrue(cfg.up_preload)
                xn = self._input(rows)
                args = (xn, down.weight, up.weight, HC, HS)
                scales = (down.weight_scale, up.weight_scale)
                loop = loop_cfgs[16 if rows <= 16 else 64]
                self.assertTrue(
                    torch.equal(
                        xpu_hc.hc_mix_xpu(*args, *scales),
                        xpu_hc._hc_mix_run(*args, *scales, loop),
                    )
                )
        # Other shapes keep the loop kernels.
        self.assertFalse(xpu_hc._mix_config_int8(8, 2, LOWRANK).up_preload)
        self.assertFalse(xpu_hc._mix_config_int8(8, HC, 512).up_preload)
        self.assertFalse(xpu_hc._mix_config_int8(128, HC, LOWRANK).up_preload)

    def test_int8_support_needs_both_scales(self):
        down = self.site.input_mix_weight_down
        up = self.site.input_mix_weight_up
        xn = torch.empty(8, HC * HS, device=DEV, dtype=torch.bfloat16)
        args = (xn, down.weight, up.weight, HC, HS)
        self.assertTrue(
            xpu_hc.hc_mix_xpu_supported(
                *args, w_down_scale=down.weight_scale, w_up_scale=up.weight_scale
            )
        )
        self.assertFalse(xpu_hc.hc_mix_xpu_supported(*args))
        self.assertFalse(
            xpu_hc.hc_mix_xpu_supported(*args, w_down_scale=down.weight_scale)
        )
        self.assertFalse(
            xpu_hc.hc_mix_xpu_supported(
                *args,
                w_down_scale=down.weight_scale.half(),
                w_up_scale=up.weight_scale,
            )
        )
        w_bf16 = self.bf16.input_mix_weight_up.weight
        # Mixed INT8 / BF16 weights, and BF16 weights with scales, are rejected.
        self.assertFalse(
            xpu_hc.hc_mix_xpu_supported(
                xn, down.weight, w_bf16, HC, HS, w_down_scale=down.weight_scale
            )
        )
        self.assertFalse(
            xpu_hc.hc_mix_xpu_supported(
                xn,
                self.bf16.input_mix_weight_down.weight,
                w_bf16,
                HC,
                HS,
                w_down_scale=down.weight_scale,
                w_up_scale=up.weight_scale,
            )
        )


if __name__ == "__main__":
    unittest.main()
