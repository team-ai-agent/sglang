"""Fused hyper-connection kernels on XPU.

``GatedResidual`` takes the Triton kernels in
``hardware_backend/xpu/kernels/hyperconnection.py`` on XPU:

- ``mix`` at decode row counts (at most ``HC_MIX_XPU_MAX_ROWS``), and
  ``hc_mix_prefill_xpu`` (sgl-kernel's ``hc_mix_up_prefill``) above that;
- ``combine``, and ``combine_and_normalize``, which also returns the next
  stage's per-branch norm for the next ``mix`` to use as ``prepared_norm``.

Each must match an fp32 reference as closely as the torch.compile path does,
and stay close to that path itself, at decode and prefill row counts.
"""

import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from sglang.srt.hardware_backend.xpu.kernels import hyperconnection as xpu_hc
from sglang.srt.layers import hyperconnection
from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig
from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=60, suite="extra-test-1-gpu-xpu")

DEV = "xpu"
HC, HS, LOWRANK = 4, 2048, 256
DECODE_ROWS = (1, 8, 16, 64, 128, 192)
PREFILL_ROWS = (193, 256, 1000, 4096)


def _rel_err(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.float() - ref).abs().max() / ref.abs().max()).item()


@unittest.skipUnless(is_xpu(), "requires XPU")
class TestXpuHyperConnectionFused(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cfg = HyperConnectionConfig(
            hc_count=HC,
            hidden_size=HS,
            params_dtype=torch.bfloat16,
            hc_lowrank=LOWRANK,
            rms_norm_eps=1e-6,
            hc_per_branch_norm=True,
        )
        cls.sites = []
        for _ in range(2):
            site = GatedResidual(cfg).to(device=DEV, dtype=torch.bfloat16)
            with torch.no_grad():
                site.input_mix_weight_down.weight.normal_(0, 0.02)
                site.input_mix_weight_up.weight.normal_(0, 0.05)
                site.block_inject_weight.weight.normal_(0, 0.02)
                site.hc_norm.weight.normal_(0, 0.1)
            cls.sites.append(site)

    def _inputs(self, rows):
        gen = torch.Generator(device=DEV).manual_seed(rows)
        x = torch.randn(rows, HC * HS, device=DEV, dtype=torch.bfloat16, generator=gen)
        y = torch.randn(rows, HS, device=DEV, dtype=torch.bfloat16, generator=gen)
        return x, y

    def _ref_mix(self, site, xn):
        xn = xn.float()
        d = F.silu(xn @ site.input_mix_weight_down.weight.float().t() / HC)
        gate = torch.sigmoid(d @ site.input_mix_weight_up.weight.float().t())
        return (gate.unflatten(-1, (HC, HS)) * xn.unflatten(-1, (HC, HS))).mean(-2)

    def _ref_combine(self, site, y, x, xn):
        logits = xn.float() @ site.block_inject_weight.weight.float().t()
        gate = 2 * torch.sigmoid(logits / HC)
        out = x.float().unflatten(-1, (HC, HS)) + gate[..., None] * y.float()[:, None]
        return out.flatten(-2)

    def _compiled_mix(self, site, xn):
        return site._mix_compute(
            xn,
            site.input_mix_weight_down.weight,
            site.input_mix_weight_up.weight,
            HC,
            HS,
        )

    def _compiled_combine(self, site, y, x, xn):
        return site._combine_compute(
            y, x, xn, site.block_inject_weight.weight, HC, HS
        ).to(torch.bfloat16)

    @torch.no_grad()
    def test_mix_matches_reference(self):
        site = self.sites[0]
        for rows in DECODE_ROWS + PREFILL_ROWS:
            with self.subTest(rows=rows):
                x, _ = self._inputs(rows)
                xn = site.hc_norm(x)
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
                    out, residuals = site.mix(x, prepared_norm=xn)
                decode = rows <= xpu_hc.HC_MIX_XPU_MAX_ROWS
                self.assertEqual(fused.called, decode)
                if xpu_hc._has_mix_up_prefill():
                    self.assertEqual(prefill.called, not decode)
                self.assertIs(residuals[1], xn)
                self.assertEqual(out.dtype, torch.bfloat16)
                self.assertEqual(tuple(out.shape), (rows, HS))
                ref = self._ref_mix(site, xn)
                compiled = self._compiled_mix(site, xn)
                # As close to fp32 as the torch.compile path, within bf16 noise.
                self.assertLess(_rel_err(out, ref), 8e-3)
                self.assertLess(
                    _rel_err(out, ref), max(2 * _rel_err(compiled, ref), 4e-3)
                )
                self.assertLess(_rel_err(out, compiled.float()), 8e-3)

    @torch.no_grad()
    def test_mix_without_prepared_norm(self):
        site = self.sites[0]
        for rows in (8, 64):
            with self.subTest(rows=rows):
                x, _ = self._inputs(rows)
                out, residuals = site.mix(x)
                xn = site.hc_norm(x)
                torch.testing.assert_close(residuals[1], xn, atol=0, rtol=0)
                self.assertLess(_rel_err(out, self._ref_mix(site, xn)), 8e-3)

    @torch.no_grad()
    def test_combine_matches_reference(self):
        site = self.sites[0]
        for rows in DECODE_ROWS + PREFILL_ROWS:
            with self.subTest(rows=rows):
                x, y = self._inputs(rows)
                xn = site.hc_norm(x)
                with mock.patch.object(
                    hyperconnection, "hc_combine_xpu", wraps=xpu_hc.hc_combine_xpu
                ) as fused:
                    out = site.combine(y, (x, xn, None))
                self.assertTrue(fused.called)
                self.assertEqual(out.dtype, torch.bfloat16)
                self.assertEqual(tuple(out.shape), tuple(x.shape))
                ref = self._ref_combine(site, y, x, xn)
                compiled = self._compiled_combine(site, y, x, xn)
                self.assertLess(_rel_err(out, ref), 8e-3)
                # Same rounding points as the torch.compile path: the inject
                # logits are rounded to bf16 before the gate, so any
                # difference comes from the logits' accumulation order.
                torch.testing.assert_close(out, compiled, atol=6e-2, rtol=1.6e-2)
                same = (out == compiled).float().mean().item()
                self.assertGreater(same, 0.999)

    @torch.no_grad()
    def test_combine_and_normalize_feeds_next_mix(self):
        site, nxt = self.sites
        for rows in DECODE_ROWS + PREFILL_ROWS:
            with self.subTest(rows=rows):
                x, y = self._inputs(rows)
                _, residuals = site.mix(x)
                combined, normed = site.combine_and_normalize(y, residuals, nxt.hc_norm)
                self.assertIsNotNone(normed)
                torch.testing.assert_close(
                    combined, site.combine(y, residuals), atol=0, rtol=0
                )
                # The fused norm and GroupedGemmaRMSNorm differ only in their
                # sum-of-squares order: at most one bf16 rounding step.
                torch.testing.assert_close(
                    normed, nxt.hc_norm(combined), atol=1.6e-2, rtol=8e-3
                )
                mixed, next_residuals = nxt.mix(combined, prepared_norm=normed)
                self.assertIs(next_residuals[1], normed)
                ref = self._ref_mix(nxt, nxt.hc_norm(combined).float())
                self.assertLess(_rel_err(mixed, ref), 8e-3)

    @torch.no_grad()
    def test_combine_and_normalize_without_next_norm(self):
        site = self.sites[0]
        x, y = self._inputs(8)
        _, residuals = site.mix(x)
        combined, normed = site.combine_and_normalize(y, residuals, None)
        self.assertIsNone(normed)
        torch.testing.assert_close(combined, site.combine(y, residuals), atol=0, rtol=0)

    @torch.no_grad()
    def test_empty_batch(self):
        site, nxt = self.sites
        x = torch.empty(0, HC * HS, device=DEV, dtype=torch.bfloat16)
        y = torch.empty(0, HS, device=DEV, dtype=torch.bfloat16)
        mixed, residuals = site.mix(x)
        self.assertEqual(tuple(mixed.shape), (0, HS))
        combined, normed = site.combine_and_normalize(y, residuals, nxt.hc_norm)
        self.assertEqual(tuple(combined.shape), (0, HC * HS))
        self.assertEqual(tuple(normed.shape), (0, HC * HS))

    @torch.no_grad()
    def test_graph_replay_is_deterministic(self):
        site, nxt = self.sites
        # 256 rows: the prefill mix (sgl-kernel op) inside a graph.
        for rows in (8, 128, 256):
            with self.subTest(rows=rows):
                x, y = self._inputs(rows)

                def step():
                    mixed, residuals = site.mix(x)
                    return (
                        mixed,
                        *site.combine_and_normalize(y, residuals, nxt.hc_norm),
                    )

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
                    for a, b in zip(captured, eager):
                        torch.testing.assert_close(a, b, atol=0, rtol=0)

    @torch.no_grad()
    def test_mix_prefill_tracks_compiled_path(self):
        if not xpu_hc._has_mix_up_prefill():
            self.skipTest("sgl_kernel without hc_mix_up_prefill")
        site = self.sites[1]
        w_down = site.input_mix_weight_down.weight
        w_up = site.input_mix_weight_up.weight
        w_inject = site.block_inject_weight.weight
        for rows in (193, 517, 2048, 8192):
            with self.subTest(rows=rows):
                x, _ = self._inputs(rows)
                xn = site.hc_norm(x)
                out, partials = xpu_hc.hc_mix_prefill_xpu(
                    xn, w_down, w_up, HC, HS, w_inject
                )
                compiled = self._compiled_mix(site, xn).to(torch.bfloat16)
                # Same roundings as the compiled path: only the up dots'
                # accumulation order and the exp differ, so almost all
                # outputs are bitwise equal and the rest are within bf16 noise.
                differ = (out != compiled).float().mean().item()
                self.assertLess(differ, 1e-3)
                self.assertLess(_rel_err(out, compiled.float()), 4e-3)
                # The partials sum to the inject dots.
                self.assertEqual(tuple(partials.shape), (rows, HS // 16, HC))
                torch.testing.assert_close(
                    partials.sum(1),
                    xn.float() @ w_inject.float().t(),
                    atol=2e-3,
                    rtol=1e-4,
                )
                # Rows of a tile past the end are neither read nor written. The
                # op alone, on one d: oneDNN's down GEMM picks its kernel by M
                # and is not run-to-run deterministic at every M (517 here).
                d = F.silu(F.linear(xn, w_down) / HC)
                full = torch.ops.sgl_kernel.hc_mix_up_prefill(d, w_up, xn, w_inject)
                head = torch.ops.sgl_kernel.hc_mix_up_prefill(
                    d[:-1], w_up, xn[:-1], w_inject
                )
                for a, b in zip(head, full):
                    torch.testing.assert_close(a, b[:-1], atol=0, rtol=0)

    @torch.no_grad()
    def test_combine_from_prefill_partials(self):
        if not xpu_hc._has_mix_up_prefill():
            self.skipTest("sgl_kernel without hc_mix_up_prefill")
        site, nxt = self.sites
        for rows in PREFILL_ROWS:
            with self.subTest(rows=rows):
                x, y = self._inputs(rows)
                _, residuals = site.mix(x)
                self.assertIsInstance(residuals[2], hyperconnection._XpuInjectPartials)
                xn = residuals[1]
                from_xn = (x, xn, None)
                out = site.combine(y, residuals)
                ref = site.combine(y, from_xn)
                # The inject dots differ only in their fp32 summation order.
                torch.testing.assert_close(out, ref, atol=6e-2, rtol=1.6e-2)
                self.assertGreater((out == ref).float().mean().item(), 0.999)
                self.assertLess(_rel_err(out, self._ref_combine(site, y, x, xn)), 8e-3)
                combined, normed = site.combine_and_normalize(y, residuals, nxt.hc_norm)
                torch.testing.assert_close(combined, out, atol=0, rtol=0)
                ref_c, ref_n = site.combine_and_normalize(y, from_xn, nxt.hc_norm)
                self.assertGreater((normed == ref_n).float().mean().item(), 0.999)
                # Row slices (attention-TP scatter) keep the partials aligned.
                parts = residuals[2].tensor_split(2)
                tail = (x.tensor_split(2)[1], xn.tensor_split(2)[1], parts[1])
                torch.testing.assert_close(
                    site.combine(y.tensor_split(2)[1], tail),
                    out.tensor_split(2)[1],
                    atol=0,
                    rtol=0,
                )

    def test_unsupported_shapes_fall_back(self):
        w_down = torch.empty(LOWRANK, HC * HS, device=DEV, dtype=torch.bfloat16)
        w_up = torch.empty(HC * HS, LOWRANK, device=DEV, dtype=torch.bfloat16)
        xn = torch.empty(8, HC * HS, device=DEV, dtype=torch.bfloat16)
        self.assertTrue(xpu_hc.hc_mix_xpu_supported(xn, w_down, w_up, HC, HS))
        self.assertFalse(xpu_hc.hc_mix_xpu_supported(xn.float(), w_down, w_up, HC, HS))
        self.assertFalse(
            xpu_hc.hc_mix_xpu_supported(xn.cpu(), w_down.cpu(), w_up.cpu(), HC, HS)
        )
        rows = xpu_hc.HC_MIX_XPU_MAX_ROWS + 1
        self.assertFalse(
            xpu_hc.hc_mix_xpu_supported(
                xn.new_empty(rows, HC * HS), w_down, w_up, HC, HS
            )
        )
        self.assertFalse(xpu_hc.hc_mix_prefill_xpu_supported(xn, w_down, w_up, HC, HS))
        xp = xn.new_empty(rows, HC * HS)
        self.assertEqual(
            xpu_hc.hc_mix_prefill_xpu_supported(xp, w_down, w_up, HC, HS),
            xpu_hc._has_mix_up_prefill(),
        )
        self.assertFalse(
            xpu_hc.hc_mix_prefill_xpu_supported(xp.float(), w_down, w_up, HC, HS)
        )
        self.assertFalse(
            xpu_hc.hc_mix_prefill_xpu_supported(
                xn.new_empty(rows, 2 * HC * HS)[:, : HC * HS], w_down, w_up, HC, HS
            )
        )
        y = torch.empty(8, HS, device=DEV, dtype=torch.bfloat16)
        w_inject = torch.empty(HC, HC * HS, device=DEV, dtype=torch.bfloat16)
        self.assertTrue(xpu_hc.hc_combine_xpu_supported(y, xn, xn, w_inject, HC, HS))
        self.assertFalse(
            xpu_hc.hc_combine_xpu_supported(y, xn, xn, w_inject, HC, HS, y)
        )
        self.assertFalse(
            xpu_hc.hc_combine_xpu_supported(y.cpu(), xn, xn, w_inject, HC, HS)
        )


if __name__ == "__main__":
    unittest.main()
