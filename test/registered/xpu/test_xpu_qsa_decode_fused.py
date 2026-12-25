"""XPU QSA decode / verify fusions:

- grouped verify indexer scoring (Triton) vs the sgl-kernel-xpu
  ``qsa_mqa_decode`` op: identical scores and top-k blocks;
- the sgl-kernel-xpu MXFP4 sparse decode / verify attention vs an fp32
  reference and the Triton split-K kernel it replaces;
- the fused indexer prep (sgl-kernel-xpu ``qsa_index_q_norm_rope_store`` /
  ``qsa_index_k_compress_store``) vs the eager QSAIndexer chain;
- XPU graph replay of the new paths.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_xpu_ci

register_xpu_ci(est_time=120, suite="extra-test-1-gpu-xpu")

_has_xpu = torch.xpu.is_available()
if _has_xpu:
    import sgl_kernel  # noqa: F401

    from sglang.kernels.ops.quantization.fp4_compressed_kv import (
        store_compressed_kv_fp4,
    )
    from sglang.srt.hardware_backend.xpu.kernels.qsa import (
        qsa_mqa_decode_grouped,
        qsa_sparse_decode_mxfp4,
        qsa_sparse_decode_mxfp4_supported,
    )
    from sglang.srt.layers.attention.qsa import mqa as qsa_mqa
    from sglang.srt.layers.attention.qsa.sparse_attn import (
        sparse_gqa_decode_splitk_triton,
    )

DEVICE = "xpu"
PAGE = 16


def _xpu_graph_replay(fn):
    """Capture fn() in an XPU graph, replay it and return its output."""
    stream = torch.xpu.Stream()
    with torch.xpu.stream(stream):
        fn()
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=stream):
        out = fn()
    graph.replay()
    torch.xpu.synchronize()
    return out


@unittest.skipUnless(_has_xpu, "Intel XPU not available")
class TestGroupedIndexerScoring(unittest.TestCase):
    """Verify rows of a request score the same compressed keys once."""

    def _inputs(self, requests, rows_per_request, compressed_len, width_pages):
        torch.manual_seed(requests * 131 + compressed_len)
        rows = requests * rows_per_request
        pages_per_req = -(-compressed_len // PAGE) + 1
        num_pages = requests * pages_per_req + 8
        cache = (torch.randn(num_pages, PAGE, 1, 128, device=DEVICE) * 2).to(
            torch.float8_e4m3fn
        )
        perm = torch.randperm(num_pages, device=DEVICE).to(torch.int32)
        table = torch.full((rows, width_pages), -1, dtype=torch.int32, device=DEVICE)
        for r in range(requests):
            pages = perm[r * pages_per_req : (r + 1) * pages_per_req]
            table[r * rows_per_request : (r + 1) * rows_per_request, :pages_per_req] = (
                pages
            )
        # Causal verify rows: lengths grow along the draft tokens of a request.
        lengths = torch.tensor(
            [
                max(1, compressed_len - (rows_per_request - 1 - i) // 3)
                for _ in range(requests)
                for i in range(rows_per_request)
            ],
            dtype=torch.int32,
            device=DEVICE,
        )
        q = torch.randn(rows, 4, 128, device=DEVICE).to(torch.bfloat16)
        return q, cache, table, lengths

    def _check(self, requests, compressed_len, rows_per_request=8, graph=False):
        width_pages = max(64, -(-compressed_len // PAGE) + 4)
        q, cache, table, lengths = self._inputs(
            requests, rows_per_request, compressed_len, width_pages
        )
        columns = width_pages * PAGE
        ref = torch.ops.sgl_kernel.qsa_mqa_decode(
            q, cache, table, lengths, columns, None
        )
        if graph:
            out = _xpu_graph_replay(
                lambda: qsa_mqa_decode_grouped(
                    q, cache, table, lengths, columns, rows_per_request
                )
            )
        else:
            out = qsa_mqa_decode_grouped(
                q, cache, table, lengths, columns, rows_per_request
            )
        visible = (
            torch.arange(columns, device=DEVICE)[None, :] < lengths[:, None].long()
        )
        # Bit-identical scores on every visible column.
        self.assertTrue(torch.equal(out[visible], ref[visible]))
        for k in (512, 2048):
            ref_idx = torch.ops.sgl_kernel.fast_topk(ref, lengths, k, None)
            out_idx = torch.ops.sgl_kernel.fast_topk(out, lengths, k, None)

            # The radix top-k returns a set in no fixed order, and breaks ties
            # either way: the selected scores must match.
            def selected(scores, idx):
                picked = scores.gather(1, idx.clamp_min(0).long())
                return picked.masked_fill(idx < 0, float("nan")).sort(1).values

            torch.testing.assert_close(
                selected(ref, ref_idx),
                selected(out, out_idx),
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=f"top-{k} differs",
            )

    def test_verify_cc1_cc8_cc16(self):
        for requests in (1, 8, 16):
            with self.subTest(requests=requests):
                self._check(requests, compressed_len=16384)

    def test_short_and_ragged_lengths(self):
        for compressed_len in (1, 7, 300, 513, 2049):
            with self.subTest(compressed_len=compressed_len):
                self._check(2, compressed_len)

    def test_long_context(self):
        # 1M tokens = 262144 compressed keys.
        self._check(1, compressed_len=262144)

    def test_rows_per_request_4(self):
        self._check(3, compressed_len=5000, rows_per_request=4)

    def test_graph_replay(self):
        self._check(8, compressed_len=4096, graph=True)

    def test_dispatch(self):
        q, cache, table, lengths = self._inputs(2, 8, 1000, 80)
        with mock.patch.object(
            qsa_mqa, "qsa_mqa_decode_grouped", wraps=qsa_mqa_decode_grouped
        ) as grouped:
            qsa_mqa.qsa_mqa_decode(
                q, cache, table, lengths, 1280, min_scored_len=512, rows_per_request=8
            )
            self.assertEqual(grouped.call_count, 1)
            # Plain decode rows, or a caller that needs every logit set.
            qsa_mqa.qsa_mqa_decode(q, cache, table, lengths, 1280, min_scored_len=512)
            qsa_mqa.qsa_mqa_decode(q, cache, table, lengths, 1280, rows_per_request=8)
            self.assertEqual(grouped.call_count, 1)


_E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]


def _dequant_fp4(codes, scales):
    lut = torch.tensor(_E2M1, device=codes.device)
    values = torch.stack([lut[(codes & 15).long()], lut[(codes >> 4).long()]], -1)
    values = values.flatten(-2)
    exponents = scales.view(torch.uint8).float() - 127
    return values * torch.exp2(exponents).repeat_interleave(32, -1)


@unittest.skipUnless(_has_xpu, "Intel XPU not available")
class TestSparseDecodeMxfp4(unittest.TestCase):
    """DPAS split-K sparse decode / verify over an MXFP4 pool."""

    CTX = 8192

    def _pool(self, kv_heads):
        slots = self.CTX + 256
        out = []
        for _ in range(2):
            x = torch.randn(slots, kv_heads, 256, device=DEVICE)
            x = (x * torch.logspace(-2, 1, 256, device=DEVICE)).bfloat16()
            codes = torch.zeros(slots, kv_heads, 128, dtype=torch.uint8, device=DEVICE)
            scales = torch.zeros(slots, kv_heads, 8, dtype=torch.uint8, device=DEVICE)
            store_compressed_kv_fp4(
                x, torch.arange(slots, device=DEVICE), codes, scales, ue8m0=True
            )
            out += [codes, scales.view(torch.float8_e8m0fnu)]
        return out

    def _inputs(self, rows, rows_per_request, kv_heads, topk=2051):
        torch.manual_seed(rows * 7 + kv_heads)
        requests = -(-rows // rows_per_request)
        req_to_token = torch.stack(
            [
                torch.randperm(self.CTX + 256, device=DEVICE)[: self.CTX + 64]
                for _ in range(requests + 1)
            ]
        ).to(torch.int32)
        row_req = (torch.arange(rows, device=DEVICE) // rows_per_request + 1).long()
        seq_lens = torch.full((rows,), self.CTX, dtype=torch.int32, device=DEVICE)
        seq_lens[rows // 2 :] -= 2  # tail positions past the length are skipped
        indices = torch.stack(
            [
                torch.randperm(self.CTX, device=DEVICE)[:topk].to(torch.int32)
                for _ in range(rows)
            ]
        )
        indices[:, -40:] = -1  # padding
        indices[0, 100:160] = -1  # a whole padded block inside the selection
        q = torch.randn(rows, 8 * kv_heads, 256, device=DEVICE).bfloat16()
        return q, req_to_token, row_req, indices.contiguous(), seq_lens

    def _reference(self, q, pool, req_to_token, row_req, indices, seq_lens):
        kc, ks, vc, vs = pool
        kv_heads = kc.shape[1]
        out = torch.empty(q.shape, dtype=torch.float32, device=DEVICE)
        for r in range(q.shape[0]):
            pos = indices[r].long()
            pos = pos[(pos >= 0) & (pos < seq_lens[r])]
            slots = req_to_token[row_req[r]].long()[pos]
            k = _dequant_fp4(kc[slots], ks[slots])
            v = _dequant_fp4(vc[slots], vs[slots])
            qq = q[r].float().view(kv_heads, 8, 256)
            p = torch.softmax(torch.einsum("hgd,nhd->hgn", qq, k) / 16.0, -1)
            out[r] = torch.einsum("hgn,nhd->hgd", p, v).reshape(-1, 256)
        return out

    def _check(self, rows, rows_per_request, kv_heads, graph=False):
        pool = self._pool(kv_heads)
        kc, ks, vc, vs = pool
        q, req_to_token, row_req, indices, seq_lens = self._inputs(
            rows, rows_per_request, kv_heads
        )
        self.assertTrue(
            qsa_sparse_decode_mxfp4_supported(q, kc, ks, indices, req_to_token)
        )

        def run():
            return qsa_sparse_decode_mxfp4(
                q, kc, vc, ks, vs, req_to_token, row_req, indices, seq_lens, 1 / 16
            )

        out = (_xpu_graph_replay(run) if graph else run()).float()
        ref = self._reference(q, pool, req_to_token, row_req, indices, seq_lens)
        triton_out = sparse_gqa_decode_splitk_triton(
            q,
            kc,
            vc,
            req_to_token,
            row_req,
            indices,
            seq_lens,
            1 / 16,
            num_splits=16,
            k_scales=ks,
            v_scales=vs,
            block_n=16,
        ).float()
        err = (out - ref).abs().max().item()
        triton_err = (triton_out - ref).abs().max().item()
        # fp16 operands with fp32 accumulation: at least as close to the fp32
        # reference as the BF16 Triton kernel.
        self.assertLess(err, max(triton_err, 1e-2) * 1.25)
        cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), 0)
        self.assertGreater(cos.item(), 0.99999)

    def test_decode_bs1_bs8_bs16(self):
        for rows in (1, 8, 16):
            for kv_heads in (2, 1):
                with self.subTest(rows=rows, kv_heads=kv_heads):
                    self._check(rows, 1, kv_heads)

    def test_verify_block8_cc1_cc8_cc16(self):
        for requests in (1, 8, 16):
            for kv_heads in (2, 1):
                with self.subTest(requests=requests, kv_heads=kv_heads):
                    self._check(8 * requests, 8, kv_heads)

    def test_graph_replay(self):
        self._check(16, 8, 2, graph=True)

    def test_empty_rows(self):
        pool = self._pool(1)
        kc, ks, vc, vs = pool
        q, req_to_token, row_req, indices, seq_lens = self._inputs(4, 1, 1)
        indices[1:3] = -1
        seq_lens[3] = 0
        out = qsa_sparse_decode_mxfp4(
            q, kc, vc, ks, vs, req_to_token, row_req, indices, seq_lens, 1 / 16
        )
        self.assertTrue(torch.isfinite(out.float()).all())
        self.assertEqual(out[1:].abs().max().item(), 0.0)


@unittest.skipUnless(_has_xpu, "Intel XPU not available")
class TestFusedIndexerPrep(unittest.TestCase):
    """Fused Q norm + RoPE + ring store and key compression vs the eager chain."""

    RING = 64
    SLOTS = 32

    def setUp(self):
        from sglang.test.test_utils import published_topology

        # The eager RoPE reads the published runtime context.
        context = published_topology()
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)

    def _indexer(self):
        from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
        from sglang.srt.layers.rotary_embedding import get_rope

        config = SimpleNamespace(
            hidden_size=256,
            indexer_n_heads=4,
            indexer_kv_heads=1,
            indexer_head_dim=128,
            indexer_budget=2048,
            indexer_compress_ratio=4,
            rms_norm_eps=1e-6,
        )
        # Qwen4 attention RoPE: partial rotary 64 of 256, interleaved MRoPE.
        rotary_emb = get_rope(
            head_size=256,
            rotary_dim=256,
            max_position=65536,
            rope_scaling={
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "rope_type": "default",
            },
            base=10000000,
            partial_rotary_factor=0.25,
            is_neox_style=True,
            dtype=torch.bfloat16,
        )
        torch.manual_seed(0)
        indexer = QSAIndexer(config, layer_id=0, rotary_emb=rotary_emb).to(DEVICE)
        # BF16 weights; the RoPE cache stays fp32 as in the model.
        for module in (indexer.index_qk_proj, indexer.q_layernorm, indexer.k_layernorm):
            module.to(torch.bfloat16)
        with torch.no_grad():
            indexer.index_qk_proj.weight.normal_(0, 0.05)
            indexer.q_layernorm.weight.normal_(0, 0.2)
            indexer.k_layernorm.weight.normal_(0, 0.2)
        rotary_emb.to(DEVICE)
        return indexer

    def _pool(self):
        key_state = torch.zeros(self.RING, 1, 128, dtype=torch.bfloat16, device=DEVICE)
        rope = torch.zeros(self.RING, 3, dtype=torch.int64, device=DEVICE)
        compressed = torch.zeros(
            self.SLOTS, 1, 128, dtype=torch.float8_e4m3fn, device=DEVICE
        )

        def set_rope(loc, positions):
            positions = positions.long()
            if positions.ndim == 1:
                positions = positions.unsqueeze(0).expand(3, -1)
            rope[loc.long()] = positions.transpose(0, 1)

        return SimpleNamespace(
            qsa_compressed_dtype=torch.float8_e4m3fn,
            index_state_dtype=torch.bfloat16,
            qsa_rope_position_buffer=rope,
            get_qsa_key_state_buffer=lambda layer_id: key_state,
            get_qsa_compressed_k_buffer=lambda layer_id: compressed,
            set_qsa_key_state_buffer=lambda layer_id, loc, k: key_state.__setitem__(
                loc.long(), k.to(key_state.dtype)
            ),
            set_qsa_rope_position_buffer=set_rope,
            set_qsa_compressed_k_buffer=lambda layer_id, loc, k: compressed.__setitem__(
                loc.long(), k.to(compressed.dtype)
            ),
        )

    def _positions(self, tokens):
        base = torch.arange(40000, 40000 + tokens, device=DEVICE)
        # Image-like MRoPE positions: the three axes differ.
        return torch.stack([base, base // 7 + 3, base % 113])

    def test_query_prep_matches_eager(self):
        indexer = self._indexer()
        for tokens, cache_dtype in (
            (1, None),
            (8, None),
            (37, None),
            (8, torch.bfloat16),
        ):
            if cache_dtype is not None:
                # As after the XPU attention RoPE has run (it casts the cache).
                indexer.rotary_emb._match_cos_sin_cache_dtype(
                    torch.empty(0, dtype=cache_dtype, device=DEVICE)
                )
                self.assertEqual(indexer.rotary_emb.cos_sin_cache.dtype, cache_dtype)
            with self.subTest(tokens=tokens, cache_dtype=cache_dtype):
                hidden = torch.randn(tokens, 256, device=DEVICE).bfloat16()
                positions = self._positions(tokens)
                loc = torch.randperm(self.RING, device=DEVICE)[:tokens]
                fused_pool, eager_pool = self._pool(), self._pool()
                self.assertTrue(indexer._use_fused_prep(hidden))
                q, token_k, stored = indexer.project_qk(
                    hidden, positions, pool=fused_pool, cache_loc=loc
                )
                self.assertTrue(stored)
                with mock.patch.object(
                    type(indexer), "_use_fused_prep", return_value=False
                ):
                    q_ref, token_k_ref, stored_ref = indexer.project_qk(
                        hidden, positions, pool=eager_pool, cache_loc=loc
                    )
                self.assertFalse(stored_ref)
                eager_pool.set_qsa_key_state_buffer(0, loc, token_k_ref)
                eager_pool.set_qsa_rope_position_buffer(loc, positions)
                self.assertEqual(q.dtype, q_ref.dtype)
                self.assertEqual(q.shape, q_ref.shape)
                # Bit-identical: the op rounds where the eager ops round.
                self.assertTrue(torch.equal(q, q_ref))
                self.assertTrue(
                    torch.equal(
                        fused_pool.get_qsa_key_state_buffer(0),
                        eager_pool.get_qsa_key_state_buffer(0),
                    )
                )
                self.assertTrue(
                    torch.equal(
                        fused_pool.qsa_rope_position_buffer,
                        eager_pool.qsa_rope_position_buffer,
                    )
                )

    def test_key_compression_matches_eager(self):
        for cache_dtype in (None, torch.bfloat16):
            with self.subTest(cache_dtype=cache_dtype):
                self._check_key_compression(cache_dtype)

    def _check_key_compression(self, cache_dtype):
        from sglang.srt.layers.attention.qsa.kernel import average_pool_qsa_keys

        indexer = self._indexer()
        if cache_dtype is not None:
            indexer.rotary_emb._match_cos_sin_cache_dtype(
                torch.empty(0, dtype=cache_dtype, device=DEVICE)
            )
        fused_pool, eager_pool = self._pool(), self._pool()
        keys = torch.randn(self.RING, 1, 128, device=DEVICE).bfloat16()
        positions = self._positions(self.RING)
        for pool in (fused_pool, eager_pool):
            pool.get_qsa_key_state_buffer(0).copy_(keys)
            pool.qsa_rope_position_buffer.copy_(positions.transpose(0, 1))
        groups = 6
        group_locs = torch.randperm(self.RING, device=DEVICE)[: groups * 4].view(
            groups, 4
        )
        write_locs = torch.randperm(self.SLOTS, device=DEVICE)[:groups]
        self.assertTrue(indexer._use_fused_compress(fused_pool))
        indexer._fused_compress_store(fused_pool, group_locs, write_locs)

        pooled = average_pool_qsa_keys(keys[group_locs])
        rope = indexer._rope_from_matrix(
            eager_pool.qsa_rope_position_buffer[group_locs[:, 0]]
        )
        normalized = indexer.normalize_compressed_keys(pooled, rope)
        eager_pool.set_qsa_compressed_k_buffer(0, write_locs, normalized)
        fused = fused_pool.get_qsa_compressed_k_buffer(0).view(torch.uint8)
        eager = eager_pool.get_qsa_compressed_k_buffer(0).view(torch.uint8)
        self.assertTrue(torch.equal(fused, eager))


if __name__ == "__main__":
    unittest.main()
