"""MXFP4 (block-32 UE8M0) QSA KV cache and FP8 QSA indexer keys on XPU.

Covers the MXFP4 store/dequant kernels against the torch reference, the QSA
readers that dequantize the pool while loading (decode gather, split-K decode,
prefill pack and paged chunk prefill) against BF16 attention, and the FP8
indexer's top-k overlap with the BF16 indexer.
"""

import contextlib
import unittest

import torch

from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=60, suite="extra-test-1-gpu-xpu")

DEV = "xpu"
HEADS, DIM = 2, 256
Q_PER_KV = 8


def _kv(tokens: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(tokens, HEADS, DIM, device=DEV, generator=gen)
    # Per-channel spread plus a few outlier channels, as in real K/V.
    x *= torch.logspace(-2, 1, DIM, device=DEV)[
        torch.randperm(DIM, device=DEV, generator=gen)
    ]
    x[0, 0, :32] = 0  # an all-zero block
    x[-1, 1, 32:64] *= 1e-30  # a block below the smallest normal UE8M0 scale
    return x.to(torch.bfloat16)


def _mxfp4_pool(x: torch.Tensor, loc: torch.Tensor, size: int):
    from sglang.kernels.ops.quantization.fp4_compressed_kv import (
        store_compressed_kv_fp4,
    )

    codes = torch.zeros(size, HEADS, DIM // 2, dtype=torch.uint8, device=DEV)
    scales = torch.zeros(size, HEADS, DIM // 32, dtype=torch.uint8, device=DEV)
    store_compressed_kv_fp4(x, loc, codes, scales, ue8m0=True)
    return codes, scales.view(torch.float8_e8m0fnu)


def _dequant(codes, scales):
    from sglang.kernels.ops.quantization.fp4_compressed_kv import (
        dequantize_compressed_kv_fp4,
    )

    return dequantize_compressed_kv_fp4(codes, scales, torch.float32)


@contextlib.contextmanager
def _mxfp4_prefill_kernel(name):
    """Route MXFP4 chunk prefill to one kernel: "sycl" (sgl-kernel-xpu),
    "transposed" or "even_odd" (Triton)."""
    from sglang.srt.layers.attention.qsa import sparse_attn

    saved = sparse_attn._XPU_MXFP4_PREFILL_SYCL, sparse_attn._XPU_MXFP4_PREFILL_T
    sparse_attn._XPU_MXFP4_PREFILL_SYCL = name == "sycl"
    sparse_attn._XPU_MXFP4_PREFILL_T = name == "transposed"
    try:
        yield
    finally:
        sparse_attn._XPU_MXFP4_PREFILL_SYCL, sparse_attn._XPU_MXFP4_PREFILL_T = saved


def _finite(test, *tensors):
    for t in tensors:
        test.assertTrue(torch.isfinite(t.float()).all().item())


@unittest.skipUnless(is_xpu(), "requires XPU")
class TestMXFP4StoreDequant(CustomTestCase):
    def test_matches_torch_reference(self):
        from sglang.kernels.ops.quantization.fp4_fake_quant import (
            block_scale,
            fake_quant_fp4,
        )

        x = _kv(97, seed=0)
        loc = torch.randperm(160, device=DEV)[:97]
        codes, scales = _mxfp4_pool(x, loc, 160)
        out = _dequant(codes[loc], scales[loc])
        ref = fake_quant_fp4(x.float(), block_size=32)
        _finite(self, out)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
        # Scales are the UE8M0 bytes of 2 ** ceil(log2(amax / 6)).
        ref_scale = block_scale(x.float(), 32, 6.0, 6 * 2.0**-126)
        torch.testing.assert_close(
            scales[loc].view(torch.uint8).int(),
            ((ref_scale.view(torch.int32) >> 23) & 0xFF),
            rtol=0,
            atol=0,
        )
        # Torch fallback of the dequant agrees with the kernel.
        cpu = _dequant(codes[loc].cpu(), scales[loc].cpu())
        torch.testing.assert_close(cpu, out.cpu(), rtol=0, atol=0)

    def test_pair_store_and_quant_method(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            get_kv_cache_quant_method,
            resolve_kv_cache_quant,
        )

        self.assertEqual(resolve_kv_cache_quant("mxfp4"), "mxfp4")
        method = get_kv_cache_quant_method("mxfp4")
        # 2 KV heads x 256: 128 code bytes + 8 scale bytes, K and V, 10 layers.
        self.assertEqual(method.compute_cell_size(HEADS, DIM, 10, 1), 10 * 2 * 2 * 136)
        bufs = method.create_buffers(64, HEADS, DIM, 1, DEV)
        k, v = _kv(40, seed=1), _kv(40, seed=2)
        loc = torch.arange(5, 45, device=DEV)
        method.quantize_and_store(
            bufs["k_buffer"][0],
            bufs["v_buffer"][0],
            bufs["k_scale_buffer"][0],
            bufs["v_scale_buffer"][0],
            loc,
            k,
            v,
        )
        e8m0 = method.scale_buffer_view_dtype()
        for buf, scale, x in (
            (bufs["k_buffer"][0], bufs["k_scale_buffer"][0], k),
            (bufs["v_buffer"][0], bufs["v_scale_buffer"][0], v),
        ):
            got = method.dequantize_kv_tensor(buf[loc], scale[loc].view(e8m0), 0)
            ref_codes, ref_scales = _mxfp4_pool(x, torch.arange(40, device=DEV), 40)
            torch.testing.assert_close(
                got, _dequant(ref_codes, ref_scales).bfloat16(), rtol=0, atol=0
            )

    def test_single_rounding_beats_double_rounding(self):
        """The model's per-16 E4M3 round trip before the MXFP4 store only adds
        error, which is why the model skips it for an MXFP4 pool."""
        from sglang.kernels.ops.quantization.fp4_fake_quant import (
            fake_quant_compressed_kv,
            fake_quant_fp4,
        )

        x = _kv(512, seed=3).float()
        single = fake_quant_fp4(x, block_size=32)
        double = fake_quant_fp4(fake_quant_compressed_kv(x), block_size=32)

        def err(y):
            return ((y - x).norm() / x.norm()).item()

        self.assertLess(err(single), err(double))


def _paged_case(seed, lens=(300, 700), topk=128):
    """Two prefill requests over a shuffled slot table, with sparse indices."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    total = sum(lens)
    size = total + 64
    slot_table = torch.zeros(len(lens), max(lens), dtype=torch.int32, device=DEV)
    perm = torch.randperm(size - 1, device=DEV, generator=gen)[:total] + 1
    offset = 0
    for b, n in enumerate(lens):
        slot_table[b, :n] = perm[offset : offset + n].int()
        offset += n
    indices = torch.full((total, topk), -1, dtype=torch.int32, device=DEV)
    row = 0
    for n in lens:
        for t in range(n):
            visible = t + 1
            pick = torch.randperm(visible, device=DEV, generator=gen)[:topk]
            indices[row, : pick.numel()] = pick.int().sort().values
            row += 1
    cu_q = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], device=DEV).int()
    kv_lens = torch.tensor(lens, dtype=torch.int32, device=DEV)
    q = torch.randn(
        total, HEADS * Q_PER_KV, DIM, device=DEV, generator=gen, dtype=torch.float32
    ).bfloat16()
    return q, slot_table, indices, cu_q, kv_lens, size, perm


@unittest.skipUnless(is_xpu(), "requires XPU")
class TestMXFP4QSAReaders(CustomTestCase):
    def setUp(self):
        (
            self.q,
            self.slot_table,
            self.indices,
            self.cu_q,
            self.kv_lens,
            size,
            slots,
        ) = _paged_case(seed=4)
        self.k_raw = torch.zeros(size, HEADS, DIM, dtype=torch.bfloat16, device=DEV)
        self.v_raw = torch.zeros_like(self.k_raw)
        self.k_raw[slots] = _kv(slots.numel(), seed=5)
        self.v_raw[slots] = _kv(slots.numel(), seed=6)
        all_slots = torch.arange(size, device=DEV)
        self.k_codes, self.k_scales = _mxfp4_pool(self.k_raw, all_slots, size)
        self.v_codes, self.v_scales = _mxfp4_pool(self.v_raw, all_slots, size)
        # A BF16 pool holding exactly the MXFP4 values.
        self.k_deq = _dequant(self.k_codes, self.k_scales).bfloat16()
        self.v_deq = _dequant(self.v_codes, self.v_scales).bfloat16()

    def _paged(self, k, v, k_scales=None, v_scales=None):
        from sglang.srt.layers.attention.qsa.sparse_attn import (
            sparse_gqa_paged_prefill_triton,
        )

        return sparse_gqa_paged_prefill_triton(
            self.q,
            k,
            v,
            self.slot_table,
            self.indices,
            self.cu_q,
            self.kv_lens,
            DIM**-0.5,
            max_q=int(self.kv_lens.max()),
            k_scales=k_scales,
            v_scales=v_scales,
        )

    def test_paged_chunk_prefill(self):
        out = self._paged(self.k_codes, self.v_codes, self.k_scales, self.v_scales)
        same_values = self._paged(self.k_deq, self.v_deq)
        unquantized = self._paged(self.k_raw, self.v_raw)
        _finite(self, out)
        # In-kernel dequant reads the same values as a BF16 pool holding them;
        # the FP4 kernel sums q.k over even and odd dims separately, so the two
        # agree to BF16 rounding (channel scales reach 10, so atol is BF16's
        # step at about 0.1).
        from sglang.srt.layers.attention.qsa import sparse_attn

        diff = (out.float() - same_values.float()).norm() / same_values.float().norm()
        if (
            sparse_attn._XPU_MXFP4_PREFILL_SYCL
            and sparse_attn._has_xpu_mxfp4_prefill_op()
        ):
            # The SYCL kernel's fp16 operands put it at half the BF16-pool
            # kernel's 3.2e-3 error vs fp32, so the two differ by about that
            # error (`test_chunk_prefill_kernels_match_reference`).
            self.assertLess(diff.item(), 5e-3)
        elif sparse_attn._XPU_MXFP4_PREFILL_T:
            # The transposed MXFP4 kernel rescales its softmax every 32 tokens,
            # the BF16-pool kernel every 16: they agree to BF16 rounding of the
            # probabilities, and match an fp32 reference equally well.
            self.assertLess(diff.item(), 1e-3)
        else:
            torch.testing.assert_close(out, same_values, rtol=1.6e-2, atol=1e-3)
        # Against unquantized BF16 attention, MXFP4 (power-of-two scales over 32
        # values) stays within 2x the error of the model's own per-16 E4M3 FP4
        # recipe (``fp4_e4m3_block16``).
        from sglang.kernels.ops.quantization.fp4_fake_quant import (
            fake_quant_compressed_kv,
        )

        block16 = self._paged(
            fake_quant_compressed_kv(self.k_raw), fake_quant_compressed_kv(self.v_raw)
        )

        def rel(y):
            ref = unquantized.float()
            return ((y.float() - ref).norm() / ref.norm()).item()

        self.assertLess(rel(out), 2.0 * rel(block16))

    def test_chunk_prefill_kernels_match_reference(self):
        """Each XPU MXFP4 chunk prefill kernel is as close to an fp32 softmax
        over the dequantized pool as the even/odd Triton kernel, the SYCL one
        closer (fp16 rather than BF16 DPAS operands: 1.7e-3 vs 3.2e-3)."""
        from sglang.srt.layers.attention.qsa import sparse_attn

        names = ["transposed", "even_odd"]
        if sparse_attn._has_xpu_mxfp4_prefill_op():
            names.insert(0, "sycl")
        outs = {}
        for name in names:
            with _mxfp4_prefill_kernel(name):
                outs[name] = self._paged(
                    self.k_codes, self.v_codes, self.k_scales, self.v_scales
                )
            _finite(self, outs[name])
        q, k, v = self.q.float(), self.k_deq.float(), self.v_deq.float()
        groups = q.shape[1] // k.shape[1]
        cu = self.cu_q.tolist()
        rows = [(b, r) for b in range(len(cu) - 1) for r in range(cu[b], cu[b + 1])][
            ::7
        ]
        errors = dict.fromkeys(names, 0.0)
        norm = 0.0
        for b, r in rows:
            picked = self.indices[r][self.indices[r] >= 0].long()
            slots = self.slot_table[b, picked].long()
            for h in range(k.shape[1]):
                heads = slice(h * groups, (h + 1) * groups)
                scores = q[r, heads] @ k[slots, h].T * DIM**-0.5
                ref = torch.softmax(scores, -1) @ v[slots, h]
                for name in names:
                    errors[name] += (
                        (outs[name][r, heads].float() - ref).square().sum().item()
                    )
                norm += ref.square().sum().item()
        bound = {"sycl": 0.75, "transposed": 1.02}
        for name in names[:-1]:
            with self.subTest(kernel=name):
                self.assertLess(
                    (errors[name] / norm) ** 0.5,
                    bound[name] * (errors["even_odd"] / norm) ** 0.5,
                )

    def test_compact_kv_gather(self):
        from sglang.srt.layers.attention.qsa.sparse_attn import (
            qwen_sparse_kv_extraction_compact_triton,
        )

        batch, topk = self.indices.shape[0], self.indices.shape[1]
        # One decode row per prefill row: its own visible prefix.
        req = torch.repeat_interleave(
            torch.arange(2, device=DEV, dtype=torch.int32), self.kv_lens.long()
        )
        seq = torch.cat(
            [torch.arange(1, n + 1, device=DEV) for n in self.kv_lens.tolist()]
        )
        seq = seq.int()
        valid = (self.indices >= 0).sum(1).int()
        cu_k = torch.nn.functional.pad(valid.cumsum(0), (1, 0)).int()
        outs = []
        for k, v, ks, vs in (
            (self.k_codes, self.v_codes, self.k_scales, self.v_scales),
            (self.k_deq, self.v_deq, None, None),
        ):
            out_k = torch.zeros(
                batch * topk, HEADS, DIM, dtype=torch.bfloat16, device=DEV
            )
            out_v = torch.zeros_like(out_k)
            qwen_sparse_kv_extraction_compact_triton(
                k,
                v,
                self.slot_table,
                req,
                self.indices,
                seq,
                cu_k,
                out_k,
                out_v,
                batch,
                topk,
                k_scales=ks,
                v_scales=vs,
            )
            outs.append((out_k, out_v))
        _finite(self, *outs[0])
        torch.testing.assert_close(outs[0][0], outs[1][0], rtol=0, atol=0)
        torch.testing.assert_close(outs[0][1], outs[1][1], rtol=0, atol=0)

    def test_split_decode(self):
        """Split-K decode/verify over the FP4 pool (both scale recipes) matches
        the same split-K over a BF16 pool holding the dequantized values."""
        from sglang.kernels.ops.quantization.fp4_compressed_kv import (
            store_compressed_kv_fp4,
        )
        from sglang.srt.layers.attention.qsa.sparse_attn import (
            sparse_gqa_decode_splitk_triton,
        )

        # One decode row per prefill row: its request and its visible prefix.
        req = torch.repeat_interleave(
            torch.arange(2, device=DEV, dtype=torch.int32), self.kv_lens.long()
        )
        seq = torch.cat(
            [torch.arange(1, n + 1, device=DEV) for n in self.kv_lens.tolist()]
        ).int()
        size = self.k_raw.shape[0]
        all_slots = torch.arange(size, device=DEV)
        for ue8m0, scale_block in ((True, 32), (False, 16)):
            pools = []
            for x in (self.k_raw, self.v_raw):
                codes = torch.zeros(
                    size, HEADS, DIM // 2, dtype=torch.uint8, device=DEV
                )
                scales = torch.zeros(
                    size, HEADS, DIM // scale_block, dtype=torch.uint8, device=DEV
                )
                store_compressed_kv_fp4(x, all_slots, codes, scales, ue8m0=ue8m0)
                if ue8m0:
                    scales = scales.view(torch.float8_e8m0fnu)
                pools.append((codes, scales, _dequant(codes, scales).bfloat16()))
            (k_codes, k_scales, k_deq), (v_codes, v_scales, v_deq) = pools
            for num_splits in (1, 4, 64):
                with self.subTest(ue8m0=ue8m0, num_splits=num_splits):
                    out = sparse_gqa_decode_splitk_triton(
                        self.q,
                        k_codes,
                        v_codes,
                        self.slot_table,
                        req,
                        self.indices,
                        seq,
                        DIM**-0.5,
                        num_splits,
                        k_scales=k_scales,
                        v_scales=v_scales,
                        block_n=16,
                    )
                    same_values = sparse_gqa_decode_splitk_triton(
                        self.q,
                        k_deq,
                        v_deq,
                        self.slot_table,
                        req,
                        self.indices,
                        seq,
                        DIM**-0.5,
                        num_splits,
                        block_n=16,
                    )
                    _finite(self, out)
                    # Same values, different P.V accumulation order: the gap is
                    # bf16 rounding of P times |V| (up to ~10 here), not the scale.
                    torch.testing.assert_close(
                        out,
                        same_values,
                        rtol=1.6e-2,
                        atol=1e-3 * v_deq.abs().max().item(),
                    )

    def test_pack_prefill(self):
        from sglang.srt.layers.attention.qsa.sparse_attn import pack_qsa_prefill_kv

        cu_k = torch.nn.functional.pad(self.kv_lens.cumsum(0), (1, 0)).int()
        req = torch.arange(2, device=DEV, dtype=torch.int32)
        kwargs = dict(
            req_to_token=self.slot_table,
            req_indices=req,
            cu_k=cu_k,
            total_k=int(self.kv_lens.sum()),
            max_k=int(self.kv_lens.max()),
            output_dtype=torch.bfloat16,
        )
        got = pack_qsa_prefill_kv(
            k=self.k_codes,
            v=self.v_codes,
            k_scales=self.k_scales,
            v_scales=self.v_scales,
            **kwargs,
        )
        ref = pack_qsa_prefill_kv(k=self.k_deq, v=self.v_deq, **kwargs)
        _finite(self, *got)
        torch.testing.assert_close(got[0], ref[0], rtol=0, atol=0)
        torch.testing.assert_close(got[1], ref[1], rtol=0, atol=0)


@unittest.skipUnless(is_xpu(), "requires XPU")
class TestFP8IndexerTopk(CustomTestCase):
    def test_fp8_scoring_is_exact(self):
        """FP8 scoring equals BF16 scoring of the same FP8 values, bit for bit."""
        import sgl_kernel  # noqa: F401

        gen = torch.Generator(device=DEV).manual_seed(8)
        rows, cols, heads, dim, page = 37, 1000, 4, 128, 16
        q = torch.randn(rows, heads, dim, device=DEV, generator=gen)
        k = torch.randn(cols, 1, dim, device=DEV, generator=gen)
        # Exercise E4M3 subnormals and the largest finite value too.
        k[0, 0, :8] = torch.tensor([2.0**-9, -(2.0**-8), 3 * 2.0**-9, 448.0] * 2)
        q8, k8 = q.to(torch.float8_e4m3fn), k.to(torch.float8_e4m3fn)
        kb = k8.to(torch.bfloat16)
        starts = torch.randint(0, cols // 2, (rows,), device=DEV, generator=gen).int()
        ends = (
            starts + torch.randint(1, cols // 2, (rows,), device=DEV, generator=gen)
        ).int()
        ops = torch.ops.sgl_kernel
        for query in (q8, q.to(torch.bfloat16)):
            # FP8 queries, and BF16 queries over the FP8 index cache.
            torch.testing.assert_close(
                ops.qsa_mqa_prefill(query, k8, starts, ends, 0.1),
                ops.qsa_mqa_prefill(query.to(torch.bfloat16), kb, starts, ends, 0.1),
                rtol=0,
                atol=0,
            )
        pages = cols // page
        cache8 = k8[: pages * page].view(pages, page, 1, dim)
        table = (
            torch.randperm(pages, device=DEV, generator=gen).int()[None].repeat(rows, 1)
        )
        lens = torch.randint(1, pages * page, (rows,), device=DEV, generator=gen).int()
        for query in (q8, q.to(torch.bfloat16)):
            torch.testing.assert_close(
                ops.qsa_mqa_decode(query, cache8, table, lens, pages * page, 0.1),
                ops.qsa_mqa_decode(
                    query.to(torch.bfloat16),
                    cache8.to(torch.bfloat16),
                    table,
                    lens,
                    pages * page,
                    0.1,
                ),
                rtol=0,
                atol=0,
            )

    def test_fp8_topk_overlap(self):
        """An FP8 index cache keeps the BF16 indexer's top-k blocks, scored with
        BF16 queries (the XPU path) and with FP8 queries."""
        import sgl_kernel  # noqa: F401

        gen = torch.Generator(device=DEV).manual_seed(7)
        rows, cols, heads, dim, topk = 64, 8192, 4, 128, 512
        # Normed keys and queries (unit RMS), with a planted relevant set so the
        # top-k is not decided by ties.
        k = torch.randn(cols, 1, dim, device=DEV, generator=gen)
        q = torch.randn(rows, heads, dim, device=DEV, generator=gen)
        hot = torch.randint(0, cols, (rows, topk // 2), device=DEV, generator=gen)
        q += 0.25 * k[hot].mean(1, keepdim=False).expand(-1, heads, -1) * dim**0.5 / 4
        starts = torch.zeros(rows, dtype=torch.int32, device=DEV)
        ends = torch.full((rows,), cols, dtype=torch.int32, device=DEV)
        scale = dim**-0.5
        ops = torch.ops.sgl_kernel
        qb, kb = q.to(torch.bfloat16), k.to(torch.bfloat16)
        k8 = kb.to(torch.float8_e4m3fn)
        ref = ops.qsa_mqa_prefill(qb, kb, starts, ends, scale)
        variants = {
            "bf16 q / fp8 k": ops.qsa_mqa_prefill(qb, k8, starts, ends, scale),
            "fp8 q / fp8 k": ops.qsa_mqa_prefill(
                qb.to(torch.float8_e4m3fn), k8, starts, ends, scale
            ),
        }
        ref_top = ref.topk(topk, dim=-1).indices
        for name, logits in variants.items():
            _finite(self, logits)
            top = logits.topk(topk, dim=-1).indices
            overlap = torch.stack(
                [torch.isin(top[r], ref_top[r]).float().mean() for r in range(rows)]
            ).mean()
            print(f"top-{topk} overlap vs BF16 indexer, {name}: {overlap.item():.4f}")
            self.assertGreater(overlap.item(), 0.9, name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
