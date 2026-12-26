"""Split-window attention for a few query rows per request on XPU.

``short_query_window_attention`` serves the DFLASH draft block (causal or
bidirectional sliding window, paged ring KV) in the intel_xpu backend. It must match an fp32
reference as closely as the sgl-kernel-xpu prefill kernel it replaces, keep
each row's own window, and replay deterministically from an XPU graph.
"""

import unittest

import torch

from sglang.srt.hardware_backend.xpu.kernels.short_query_window_attention import (
    short_query_window_attention,
    short_query_window_attention_supported,
)
from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=60, suite="extra-test-1-gpu-xpu")

DEV = "xpu"
HEAD_DIM = 128
PAGE = 64
# Draft block rows, sliding window as model.get_attention_sliding_window_size().
BLOCK = 8
WINDOW = 2047


def _ring_case(bs, num_q_heads, num_kv_heads, seq_lens, q_lens, pages_per_req=34):
    """A paged ring as DFlashDraftKVRing lays it out: page 0 is the sink, each
    request's pages repeat over its ring block."""
    g = torch.Generator(device="cpu").manual_seed(bs * 131 + num_q_heads)
    num_pages = 1 + bs * pages_per_req
    k = torch.randn(num_pages, PAGE, num_kv_heads, HEAD_DIM, generator=g)
    v = torch.randn(num_pages, PAGE, num_kv_heads, HEAD_DIM, generator=g)
    cols = (max(seq_lens) + PAGE - 1) // PAGE + 2
    page_table = (torch.arange(cols) % pages_per_req)[None, :] + (
        torch.arange(bs) * pages_per_req + 1
    )[:, None]
    q = torch.randn(sum(q_lens), num_q_heads, HEAD_DIM, generator=g)
    cu = torch.tensor([0] + list(q_lens)).cumsum(0)
    return dict(
        q=q.to(DEV, torch.bfloat16),
        k_cache=k.to(DEV, torch.bfloat16),
        v_cache=v.to(DEV, torch.bfloat16),
        page_table=page_table.to(DEV, torch.int32),
        cache_seqlens=torch.tensor(seq_lens, dtype=torch.int32, device=DEV),
        cu_seqlens_q=cu.to(DEV, torch.int32),
        max_seqlen_q=max(q_lens),
    )


def _reference(case, scale, window_left, window_right):
    q, k_cache, v_cache = case["q"], case["k_cache"], case["v_cache"]
    num_q_heads, num_kv_heads = q.shape[1], k_cache.shape[2]
    group = num_q_heads // num_kv_heads
    k_rows = k_cache.view(-1, num_kv_heads, HEAD_DIM).float()
    v_rows = v_cache.view(-1, num_kv_heads, HEAD_DIM).float()
    out = torch.empty(q.shape, dtype=torch.float32, device=DEV)
    cu = case["cu_seqlens_q"].tolist()
    for b, seq_len in enumerate(case["cache_seqlens"].tolist()):
        pos = torch.arange(seq_len, device=DEV)
        slots = case["page_table"][b, pos // PAGE].long() * PAGE + pos % PAGE
        keys = k_rows[slots].repeat_interleave(group, dim=1)
        values = v_rows[slots].repeat_interleave(group, dim=1)
        q_len = cu[b + 1] - cu[b]
        for i in range(q_len):
            p = seq_len - q_len + i
            lo, hi = max(0, p - window_left), min(seq_len, p + window_right + 1)
            scores = (
                torch.einsum("hd,nhd->hn", q[cu[b] + i].float(), keys[lo:hi]) * scale
            )
            out[cu[b] + i] = torch.einsum(
                "hn,nhd->hd", scores.softmax(-1), values[lo:hi]
            )
    return out


def _flash_prefill(case, scale, window_left, window_right):
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    o = flash_attn_with_kvcache(
        q=case["q"],
        k_cache=case["k_cache"],
        v_cache=case["v_cache"],
        page_table=case["page_table"],
        cache_seqlens=case["cache_seqlens"],
        cu_seqlens_q=case["cu_seqlens_q"],
        cu_seqlens_k_new=None,
        max_seqlen_q=case["max_seqlen_q"],
        max_seqlen_k=case["page_table"].shape[1] * PAGE,
        softmax_scale=scale,
        causal=False,
        window_size=(window_left, window_right),
    )
    return o[0] if isinstance(o, tuple) else o


def _run(case, scale, window_left, window_right, out=None):
    return short_query_window_attention(
        case["q"],
        case["k_cache"],
        case["v_cache"],
        case["page_table"],
        case["cache_seqlens"],
        case["cu_seqlens_q"],
        case["max_seqlen_q"],
        scale,
        window_left,
        window_right,
        out=out,
    )


@unittest.skipUnless(is_xpu(), "requires XPU")
class TestXpuShortQueryWindowAttention(CustomTestCase):
    scale = HEAD_DIM**-0.5

    def _check(self, case, window_left=WINDOW, window_right=WINDOW):
        ref = _reference(case, self.scale, window_left, window_right)
        out = _run(case, self.scale, window_left, window_right)
        torch.xpu.synchronize()
        err = (out.float() - ref).abs().max().item()
        flash_err = (
            (_flash_prefill(case, self.scale, window_left, window_right).float() - ref)
            .abs()
            .max()
            .item()
        )
        # One bf16 rounding of the output, as the prefill kernel.
        self.assertLess(err, 2 * flash_err + 1e-3)
        self.assertLess(err / ref.abs().max().item(), 4e-3)

    def test_draft_block_tp1_and_tp2_heads(self):
        for num_q_heads, num_kv_heads in ((16, 2), (8, 1)):
            for bs in (1, 3, 8, 16):
                seq_lens = [65536 + 3] + [60000 + 977 * i for i in range(1, bs)]
                with self.subTest(heads=num_q_heads, bs=bs):
                    self._check(
                        _ring_case(
                            bs, num_q_heads, num_kv_heads, seq_lens, [BLOCK] * bs
                        )
                    )

    def test_short_sequences_and_ragged_rows(self):
        # Shorter than the window, inside one page, and varying rows per request.
        seq_lens = [BLOCK, 70, 2000, 2056, 4100]
        q_lens = [BLOCK, 5, BLOCK, 3, BLOCK]
        self._check(_ring_case(5, 16, 2, seq_lens, q_lens))

    def test_narrow_and_one_sided_windows(self):
        case = _ring_case(2, 16, 2, [5000, 333], [BLOCK, BLOCK])
        self._check(case, window_left=100, window_right=100)
        self._check(case, window_left=WINDOW, window_right=0)

    def test_graph_replay_deterministic(self):
        case = _ring_case(4, 16, 2, [9000, 3000, 70000, 64], [BLOCK] * 4)
        out = torch.empty_like(case["q"])
        _run(case, self.scale, WINDOW, WINDOW, out=out)
        torch.xpu.synchronize()
        graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(graph):
            _run(case, self.scale, WINDOW, WINDOW, out=out)
        first = None
        for _ in range(3):
            graph.replay()
            torch.xpu.synchronize()
            if first is None:
                first = out.clone()
            else:
                self.assertTrue(torch.equal(out, first))
        self.assertTrue(torch.equal(first, _run(case, self.scale, WINDOW, WINDOW)))

    def test_supported_gate(self):
        base = dict(
            max_seqlen_q=BLOCK,
            num_q_heads=16,
            num_kv_heads=2,
            head_dim=HEAD_DIM,
            v_head_dim=HEAD_DIM,
            page_size=PAGE,
            window_left=WINDOW,
            kv_dtype=torch.bfloat16,
            q_dtype=torch.bfloat16,
        )
        self.assertTrue(short_query_window_attention_supported(**base))
        for change in (
            dict(window_left=-1),
            dict(max_seqlen_q=17),
            dict(page_size=1),
            dict(head_dim=96, v_head_dim=96),
            dict(kv_dtype=torch.float8_e4m3fn),
        ):
            with self.subTest(**{k: str(v) for k, v in change.items()}):
                self.assertFalse(
                    short_query_window_attention_supported(**{**base, **change})
                )


if __name__ == "__main__":
    unittest.main()
