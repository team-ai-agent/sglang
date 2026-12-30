"""Register-resident GDN chunk state kernel on XPU.

``chunk_gated_delta_rule_fwd_h`` in ``hardware_backend/xpu/kernels/fla``
keeps the recurrent state in registers across a sequence's chunks when the
state pool is fp32 (``chunk_gated_delta_rule_fwd_kernel_h_blockdim64_reg``),
instead of a pool round trip per chunk. The pool holds fp32, so the result
must be bitwise identical to the pool kernel (``SGLANG_XPU_GDN_H_REG=0``):
per-chunk h, v_new, the final pool state and tracked snapshots.
"""

import os
import unittest
from unittest import mock

import torch

from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=60, suite="extra-test-1-gpu-xpu")

DEV = "xpu"


def _inputs(T, H, Hg, K, V, gate, seed=0):
    torch.manual_seed(seed)
    k = (torch.randn(1, T, Hg, K, device=DEV) * 0.1).to(torch.bfloat16)
    w = (torch.randn(1, T, H, K, device=DEV) * 0.1).to(torch.bfloat16)
    u = (torch.randn(1, T, H, V, device=DEV) * 0.5).to(torch.bfloat16)
    g = gk = None
    if gate == "g":
        g = -(torch.rand(1, T, H, device=DEV) * 0.05).cumsum(1) * 0.02
    elif gate == "gk":
        gk = -(torch.rand(1, T, H, K, device=DEV) * 0.05).cumsum(1) * 0.02
    return k, w, u, g, gk


@unittest.skipUnless(is_xpu(), "requires XPU")
class TestXpuGdnChunkHReg(CustomTestCase):
    def _run(self, reg, pool, **kw):
        from sglang.srt.hardware_backend.xpu.kernels.fla import chunk_delta_h

        pool = pool.clone()
        track = kw.pop("track_state", None)
        track = track.clone() if track is not None else None
        with mock.patch.dict(os.environ, {"SGLANG_XPU_GDN_H_REG": reg}):
            self.assertEqual(chunk_delta_h._use_reg_kernel(128, pool), reg == "1")
            h, v_new = chunk_delta_h.chunk_gated_delta_rule_fwd_h(
                initial_state=pool, track_state=track, **kw
            )
        return h, v_new, pool, track

    def _check(self, pool, **kw):
        ref = self._run("0", pool, **kw)
        out = self._run("1", pool, **kw)
        for name, a, b in zip(("h", "v_new", "pool", "track"), ref, out):
            if a is None:
                self.assertIsNone(b)
                continue
            self.assertTrue(torch.equal(a, b), name)

    def test_single_sequence(self):
        for T, H, Hg in ((4096, 16, 8), (1000, 32, 16), (64, 16, 8)):
            with self.subTest(T=T, H=H, Hg=Hg):
                k, w, u, g, gk = _inputs(T, H, Hg, 128, 128, "g")
                pool = torch.randn(4, H, 128, 128, device=DEV) * 0.1
                self._check(
                    pool,
                    k=k,
                    w=w,
                    u=u,
                    g=g,
                    initial_state_indices=torch.tensor(
                        [2], device=DEV, dtype=torch.int32
                    ),
                    cu_seqlens=torch.tensor([0, T], device=DEV, dtype=torch.int32),
                )

    def test_varlen_padded_slot_and_tracking(self):
        T, H, Hg = 2600, 16, 8
        k, w, u, g, gk = _inputs(T, H, Hg, 128, 128, "g", seed=1)
        pool = torch.randn(6, H, 128, 128, device=DEV) * 0.1
        self._check(
            pool,
            k=k,
            w=w,
            u=u,
            g=g,
            initial_state_indices=torch.tensor(
                [2, -1, 5], device=DEV, dtype=torch.int32
            ),
            cu_seqlens=torch.tensor(
                [0, 700, 1984, 2600], device=DEV, dtype=torch.int32
            ),
            track_state=torch.zeros(3, H, 128, 128, device=DEV),
            track_chunk_idx=torch.tensor([3, 12, 30], device=DEV, dtype=torch.int32),
        )

    def test_gates(self):
        for gate, exp2 in (("gk", False), ("gk", True), (None, False)):
            with self.subTest(gate=gate, use_exp2=exp2):
                k, w, u, g, gk = _inputs(1500, 16, 16, 128, 128, gate, seed=2)
                pool = torch.randn(3, 16, 128, 128, device=DEV) * 0.1
                self._check(
                    pool,
                    k=k,
                    w=w,
                    u=u,
                    g=g,
                    gk=gk,
                    use_exp2=exp2,
                    initial_state_indices=torch.tensor(
                        [1, 0], device=DEV, dtype=torch.int32
                    ),
                    cu_seqlens=torch.tensor(
                        [0, 900, 1500], device=DEV, dtype=torch.int32
                    ),
                )

    def test_bf16_pool_keeps_pool_kernel(self):
        from sglang.srt.hardware_backend.xpu.kernels.fla import chunk_delta_h

        pool = torch.zeros(2, 16, 128, 128, device=DEV, dtype=torch.bfloat16)
        self.assertFalse(chunk_delta_h._use_reg_kernel(128, pool))
        self.assertFalse(chunk_delta_h._use_reg_kernel(256, pool.float()))
        self.assertFalse(chunk_delta_h._use_reg_kernel(128, None))


if __name__ == "__main__":
    unittest.main()
