"""Sync-free speculative commit on XPU.

The post-verify commit takes the device-masked kernels on XPU instead of the
indexed fallbacks, which sync the host on ``nonzero()``:

- ``_set_mha_kv_buffer_prefix_valid`` (the DFLASH draft-KV commit) runs the
  tiled Triton copy for a same-dtype pool;
- ``_scatter_speculative_state_with_mask`` (the PLE side-state commit) runs
  ``fused_mamba_state_scatter_with_mask``.

Both must write exactly what the indexed path writes, for every accept count
(none, one, partial, the full block) and batch size. The scheduler's FutureMap
copies the published lengths to the host on a private stream, so a resolve
waits for the publish and not for work queued behind it.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.managers import overlap_utils
from sglang.srt.mem_cache import memory_pool
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=30, suite="extra-test-1-gpu-xpu")

DEV = "xpu"
BLOCK = 8
BATCH_SIZES = (1, 4, 8, 16)


def _no_nonzero():
    """Fail on any nonzero(): each one is a blocking device-to-host sync."""
    err = AssertionError("nonzero() on the sync-free commit path")
    return (
        mock.patch("torch.nonzero", side_effect=err),
        mock.patch.object(torch.Tensor, "nonzero", side_effect=err, autospec=True),
    )


def _commit_lens_cases(bs, gen):
    yield "none", torch.zeros(bs, dtype=torch.int32)
    yield "one", torch.ones(bs, dtype=torch.int32)
    yield "full", torch.full((bs,), BLOCK, dtype=torch.int32)
    yield (
        "partial",
        torch.randint(0, BLOCK + 1, (bs,), generator=gen, dtype=torch.int32),
    )


def _fake_pool(num_slots, heads, head_dim, dtype):
    shape = (num_slots, heads, head_dim)
    return SimpleNamespace(
        dtype=dtype,
        store_dtype=dtype,
        row_dim=heads * head_dim,
        v_row_dim=heads * head_dim,
        head_dim=head_dim,
        page_size=1,
        use_hnd=False,
        start_layer=0,
        k_buffer=[torch.randn(shape, device=DEV).to(dtype)],
        v_buffer=[torch.randn(shape, device=DEV).to(dtype)],
    )


@unittest.skipUnless(is_xpu(), "requires XPU")
class TestDraftKvPrefixCommit(CustomTestCase):
    def test_matches_indexed_commit(self):
        heads, head_dim, num_slots = 1, 128, 1024
        gen = torch.Generator().manual_seed(0)
        layer = SimpleNamespace(layer_id=0)
        for bs in BATCH_SIZES:
            for name, commit_lens in _commit_lens_cases(bs, gen):
                with self.subTest(bs=bs, accept=name):
                    pool = _fake_pool(num_slots, heads, head_dim, torch.bfloat16)
                    loc_2d = (
                        torch.randperm(num_slots - 1, generator=gen)[: bs * BLOCK].view(
                            bs, BLOCK
                        )
                        + 1
                    )
                    cache_k = torch.randn(bs * BLOCK, heads, head_dim).bfloat16()
                    cache_v = torch.randn(bs * BLOCK, heads, head_dim).bfloat16()

                    expected_k = pool.k_buffer[0].cpu().clone()
                    expected_v = pool.v_buffer[0].cpu().clone()
                    for b in range(bs):
                        for r in range(int(commit_lens[b])):
                            expected_k[loc_2d[b, r]] = cache_k[b * BLOCK + r]
                            expected_v[loc_2d[b, r]] = cache_v[b * BLOCK + r]

                    patch_fn, patch_method = _no_nonzero()
                    with patch_fn, patch_method:
                        memory_pool._set_mha_kv_buffer_prefix_valid(
                            pool,
                            layer,
                            loc_2d.to(DEV),
                            commit_lens.to(DEV),
                            cache_k.to(DEV),
                            cache_v.to(DEV),
                        )
                    torch.xpu.synchronize()
                    self.assertTrue(torch.equal(pool.k_buffer[0].cpu(), expected_k))
                    self.assertTrue(torch.equal(pool.v_buffer[0].cpu(), expected_v))


@unittest.skipUnless(is_xpu(), "requires XPU")
class TestSpeculativeStateCommit(CustomTestCase):
    def _check(self, bs, steps, src_rows, dtype, state_shape):
        layers, cache_size = 3, 40
        gen = torch.Generator().manual_seed(bs)
        dst = torch.randn(layers, cache_size, *state_shape, generator=gen).to(dtype)
        src = torch.randn(layers, bs, BLOCK, *state_shape, generator=gen).to(dtype)
        dst_indices = torch.randperm(cache_size, generator=gen)[:bs].to(torch.int32)
        if bs > 2:
            # An out-of-range slot is dropped by both paths.
            dst_indices[0] = cache_size + 3

        expected = dst.clone()
        HybridLinearAttnBackend._scatter_speculative_state_with_mask(
            expected, src, dst_indices, steps, src_rows
        )

        actual = dst.to(DEV)
        patch_fn, patch_method = _no_nonzero()
        with patch_fn, patch_method:
            HybridLinearAttnBackend._scatter_speculative_state_with_mask(
                actual,
                src.to(DEV),
                dst_indices.to(DEV),
                steps.to(DEV),
                None if src_rows is None else src_rows.to(DEV),
            )
        torch.xpu.synchronize()
        self.assertTrue(torch.equal(actual.cpu(), expected))

    def test_matches_indexed_scatter(self):
        gen = torch.Generator().manual_seed(1)
        for bs in BATCH_SIZES:
            # The last accepted step per request; -1 keeps the old state.
            cases = {
                "rejected": torch.full((bs,), -1, dtype=torch.int32),
                "one": torch.zeros(bs, dtype=torch.int32),
                "full": torch.full((bs,), BLOCK - 1, dtype=torch.int32),
                "partial": torch.randint(-1, BLOCK, (bs,), generator=gen).int(),
            }
            for name, steps in cases.items():
                for src_rows in (None, torch.randperm(bs, generator=gen).int()):
                    for dtype, state_shape in (
                        (torch.bfloat16, (4, 16)),
                        (torch.float32, (2, 3, 8)),
                    ):
                        with self.subTest(
                            bs=bs,
                            accept=name,
                            src_rows=src_rows is not None,
                            dtype=dtype,
                        ):
                            self._check(bs, steps, src_rows, dtype, state_shape)


@unittest.skipUnless(is_xpu(), "requires XPU")
class TestFutureMapPrivateCopyStream(CustomTestCase):
    def _future_map(self, req_pool_size):
        req_to_token_pool = SimpleNamespace(
            req_to_token=torch.zeros(
                (req_pool_size, BLOCK), dtype=torch.int32, device=DEV
            )
        )
        return overlap_utils.FutureMap(
            torch.device(DEV),
            SpeculativeAlgorithm.DFLASH,
            req_to_token_pool,
        )

    def test_resolve_waits_for_the_publish_only(self):
        fm = self._future_map(req_pool_size=17)
        self.assertIsNotNone(fm.fwd_prepare_d2h_stream)
        self.assertIsNotNone(fm.new_seq_lens_cpu_pinned)

        rows = torch.tensor([3, 5, 9], dtype=torch.int64)
        # Uploaded before any queued work: a pageable host-to-device copy waits
        # for the queue to drain.
        rows_dev = rows.to(DEV)
        a = torch.randn(4096, 4096, device=DEV, dtype=torch.bfloat16)
        torch.xpu.synchronize()

        # The published lengths come out of a kernel behind other work, and
        # more work is queued after the publish.
        lens = torch.tensor([100, 2000, 65000], device=DEV)
        for _ in range(4):
            a = (a @ a).clamp_(-1, 1)
        fm.publish(rows_dev, lens + (a[0, :3] * 0).long())
        for _ in range(40):
            a = (a @ a).clamp_(-1, 1)

        batch = SimpleNamespace(
            spec_info=SimpleNamespace(future_indices=rows_dev),
            req_pool_indices_cpu=rows,
            seq_lens=None,
            seq_lens_cpu=None,
            seq_lens_sum=None,
        )
        with mock.patch.object(fm, "_gathers_bonus_with_seq_lens", return_value=False):
            fm.resolve_seq_lens_cpu(batch)
        tail_pending = not torch.xpu.current_stream().query()
        torch.xpu.synchronize()

        self.assertEqual(batch.seq_lens_cpu.tolist(), [100, 2000, 65000])
        self.assertEqual(batch.seq_lens_sum, 100 + 2000 + 65000)
        self.assertEqual(batch.seq_lens.tolist(), [100, 2000, 65000])
        # The host got the lengths while the work behind the publish still ran.
        self.assertTrue(tail_pending)


if __name__ == "__main__":
    unittest.main()
