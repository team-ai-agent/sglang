#include <type_traits>

#include "common.h"
#include "gemm.h"
#include "vec.h"

namespace {

template <typename scalar_t>
inline void copy_stub(scalar_t* __restrict__ y, const scalar_t* __restrict__ x, int64_t size) {
  using Vec = at::vec::Vectorized<scalar_t>;
  constexpr int64_t kVecSize = Vec::size();
  const bool is_padding = (x == nullptr);
  int64_t d = 0;
  for (; d <= size - kVecSize; d += kVecSize) {
    Vec data_vec = is_padding ? Vec(0.f) : Vec::loadu(x + d);
    data_vec.store(y + d);
  }
  if (d < size) {
    if (is_padding) {
      std::memset(y + d, 0, (size - d) * sizeof(scalar_t));
    } else {
      std::memcpy(y + d, x + d, (size - d) * sizeof(scalar_t));
    }
  }
}

template <typename scalar_t>
inline void update_conv_state(
    scalar_t* __restrict__ conv_states,
    const scalar_t* __restrict__ input,
    int64_t width,
    int64_t dim,
    int64_t seqlen,
    bool has_initial_states) {
  const int64_t width1 = width - 1;
  if (seqlen == 0) {
    if (!has_initial_states) {
      std::memset(conv_states, 0, width1 * dim * sizeof(scalar_t));
    }
    return;
  }
  int64_t w = 0;
  for (; w < width1 - seqlen; ++w) {
    scalar_t* y = conv_states + w * dim;
    const scalar_t* x = has_initial_states ? conv_states + (w + seqlen) * dim : nullptr;
    copy_stub(y, x, dim);
  }
  for (; w < width1; ++w) {
    scalar_t* y = conv_states + w * dim;
    const scalar_t* x = input + (w + seqlen - width1) * dim;
    copy_stub(y, x, dim);
  }
}

// A : [M, BLOCK_N]
// B : [BLOCK_N, 4], prepacked as [2, BLOCK_N, 2] (BF16) or [4, BLOCK_N] (FP32)
//     (width 3 is left zero-padded to 4)
// C : [M, BLOCK_N]
// bias : [BLOCK_N]
//
// lda : leading dimension of `input` and `out`
//
template <typename scalar_t, typename weight_t, int K, int BLOCK_N, bool has_bias, bool has_silu>
struct tinygemm_kernel {
  static inline void apply(
      const scalar_t* __restrict__ A,
      const weight_t* __restrict__ B,
      scalar_t* __restrict__ C,
      const weight_t* __restrict__ bias,
      const scalar_t* __restrict__ conv_states,
      bool has_initial_state,
      int64_t M,
      int64_t lda,
      bool is_first_token) {
    TORCH_CHECK(false, "tinygemm_kernel: scalar path not implemented!");
  }
};

#if defined(CPU_CAPABILITY_AVX512)
template <int K, int BLOCK_N, bool has_bias, bool has_silu>
struct tinygemm_kernel<at::BFloat16, at::BFloat16, K, BLOCK_N, has_bias, has_silu> {
  static inline void apply(
      const at::BFloat16* __restrict__ A,
      const at::BFloat16* __restrict__ B,
      at::BFloat16* __restrict__ C,
      const at::BFloat16* __restrict__ bias,
      const at::BFloat16* __restrict__ conv_states,
      bool has_initial_state,
      int64_t M,
      int64_t lda,
      bool is_first_token) {
    static_assert(K == 3 || K == 4, "tinygemm_kernel supports only K == 3 or K == 4");
    constexpr int ROWS = 4;
    constexpr int COLS = BLOCK_N / block_size_n();

    // leading dimension size for b for next block [2, 32, 2]
    constexpr int ldb = block_size_n() * ROWS;

    __m512bh va[ROWS * COLS];
    __m512bh vb[ROWS * COLS];
    __m512 vc[COLS * 2];

    // k: {-(K-1), ..., -1} -> {0, ..., K-2}
    auto set_conv_states = [&](int k, int col) -> __m512i {
      return has_initial_state ? _mm512_loadu_si512(conv_states + (k + K - 1) * lda + col * 32)
                               : _mm512_setzero_si512();
    };

#define MM512_LOAD_A(idx)                                                 \
  ((idx) < 0 && is_first_token) ? (__m512bh)(set_conv_states((idx), col)) \
                                : (__m512bh)(_mm512_loadu_si512(A + (idx) * lda + col * 32))

#define MM512_PACK_A(ap, bp, a, b)                       \
  do {                                                   \
    __m512i r0 = (__m512i)(a);                           \
    __m512i r1 = (__m512i)(b);                           \
    __m512i d0 = _mm512_unpacklo_epi16(r0, r1);          \
    __m512i d1 = _mm512_unpackhi_epi16(r0, r1);          \
    r0 = _mm512_shuffle_i32x4(d0, d1, 0x88);             \
    r1 = _mm512_shuffle_i32x4(d0, d1, 0xdd);             \
    (ap) = (__m512bh)_mm512_shuffle_i32x4(r0, r1, 0x88); \
    (bp) = (__m512bh)_mm512_shuffle_i32x4(r0, r1, 0xdd); \
  } while (0)

    // step 0 : preload a at time step [-3][-2][-1] (for K=3, [-3] is zero)
    auto preloada = [&](auto i) {
      constexpr int col = i;
      int64_t m = 0;
      if constexpr (K == 4) {
        va[1 * COLS + col] = MM512_LOAD_A(m - 3);
      } else {
        va[1 * COLS + col] = (__m512bh)_mm512_setzero_si512();
      }
      va[2 * COLS + col] = MM512_LOAD_A(m - 2);
      va[3 * COLS + col] = MM512_LOAD_A(m - 1);
    };
    Unroll<COLS>{}(preloada);

    auto loada = [&](auto i, int64_t m) {
      constexpr int col = i;
      // update previous time step
      if constexpr (K == 4) {
        va[0 * COLS + col] = va[1 * COLS + col];
      } else {
        va[0 * COLS + col] = (__m512bh)_mm512_setzero_si512();
      }
      va[1 * COLS + col] = va[2 * COLS + col];
      va[2 * COLS + col] = va[3 * COLS + col];
      // load current time step
      va[3 * COLS + col] = MM512_LOAD_A(m);
    };

    // step 1 : load weight for just once
    auto loadb = [&](auto i) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;
      vb[row * COLS + col] = (__m512bh)(_mm512_loadu_si512(B + col * ldb + row * 32));
    };
    Unroll<ROWS * COLS>{}(loadb);

    auto compute = [&](auto i) {
      constexpr int col = i;

      // init accumulators
      if constexpr (has_bias) {
        __m512i b16 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(bias + col * 32));
        vc[col * 2 + 0] = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(b16, 0));
        vc[col * 2 + 1] = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(b16, 1));
      } else {
        vc[col * 2 + 0] = _mm512_set1_ps(0.f);
        vc[col * 2 + 1] = _mm512_set1_ps(0.f);
      }

      // convert to vnni2 format
      __m512bh va0, va1, va2, va3;
      MM512_PACK_A(va0, va1, va[0 * COLS + col], va[1 * COLS + col]);
      MM512_PACK_A(va2, va3, va[2 * COLS + col], va[3 * COLS + col]);

      // accumulate
      vc[col * 2 + 0] = _mm512_dpbf16_ps(vc[col * 2 + 0], va0, vb[0 * COLS + col]);
      vc[col * 2 + 0] = _mm512_dpbf16_ps(vc[col * 2 + 0], va2, vb[2 * COLS + col]);
      vc[col * 2 + 1] = _mm512_dpbf16_ps(vc[col * 2 + 1], va1, vb[1 * COLS + col]);
      vc[col * 2 + 1] = _mm512_dpbf16_ps(vc[col * 2 + 1], va3, vb[3 * COLS + col]);
    };

    using fVec = at::vec::Vectorized<float>;
    using bVec = at::vec::Vectorized<at::BFloat16>;
    auto storec = [&](auto i, int64_t m) {
      constexpr int col = i;
      fVec x0 = fVec(vc[col * 2 + 0]);
      fVec x1 = fVec(vc[col * 2 + 1]);
      if constexpr (has_silu) {
        x0 = fast_silu(x0);
        x1 = fast_silu(x1);
      }
      bVec out_vec = convert_from_float_ext<at::BFloat16>(x0, x1);
      out_vec.store(C + m * lda + col * 32);
    };

    for (int64_t m = 0; m < M; ++m) {
      Unroll<COLS>{}(loada, m);
      Unroll<COLS>{}(compute);
      Unroll<COLS>{}(storec, m);
    }

#undef MM512_LOAD_A
#undef MM512_PACK_A
  }
};

// BF16 activation with FP32 weight packed as [BLOCK_N/32, 4, 32] (K == 3 left zero-padded to 4)
template <int K, int BLOCK_N, bool has_bias, bool has_silu>
struct tinygemm_kernel<at::BFloat16, float, K, BLOCK_N, has_bias, has_silu> {
  static inline void apply(
      const at::BFloat16* __restrict__ A,
      const float* __restrict__ B,
      at::BFloat16* __restrict__ C,
      const float* __restrict__ bias,
      const at::BFloat16* __restrict__ conv_states,
      bool has_initial_state,
      int64_t M,
      int64_t lda,
      bool is_first_token) {
    static_assert(K == 3 || K == 4, "tinygemm_kernel supports only K == 3 or K == 4");
    constexpr int ROWS = 4;
    constexpr int kStartRow = ROWS - K;
    constexpr int COLS = BLOCK_N / block_size_n();
    constexpr int ldb = block_size_n() * ROWS;

    __m512i va[ROWS * COLS];
    __m512 vb0[ROWS * COLS];
    __m512 vb1[ROWS * COLS];
    __m512 vc[COLS * 2];

    auto load_a = [&](int64_t idx, int col) -> __m512i {
      if (idx < 0 && is_first_token) {
        return has_initial_state ? _mm512_loadu_si512(conv_states + (idx + K - 1) * lda + col * 32)
                                 : _mm512_setzero_si512();
      }
      return _mm512_loadu_si512(A + idx * lda + col * 32);
    };

    Unroll<COLS>{}([&](auto col) {
      if constexpr (K == 4) {
        va[1 * COLS + col] = load_a(-3, col);
      }
      va[2 * COLS + col] = load_a(-2, col);
      va[3 * COLS + col] = load_a(-1, col);
    });

    Unroll<K * COLS>{}([&](auto i) {
      constexpr int row = kStartRow + i / COLS;
      constexpr int col = i % COLS;
      vb0[row * COLS + col] = _mm512_loadu_ps(B + col * ldb + row * 32);
      vb1[row * COLS + col] = _mm512_loadu_ps(B + col * ldb + row * 32 + 16);
    });

    using fVec = at::vec::Vectorized<float>;
    using bVec = at::vec::Vectorized<at::BFloat16>;

    for (int64_t m = 0; m < M; ++m) {
      Unroll<COLS>{}([&](auto col) {
        if constexpr (K == 4) {
          va[0 * COLS + col] = va[1 * COLS + col];
        }
        va[1 * COLS + col] = va[2 * COLS + col];
        va[2 * COLS + col] = va[3 * COLS + col];
        va[3 * COLS + col] = load_a(m, col);
      });

      Unroll<COLS>{}([&](auto col) {
        if constexpr (has_bias) {
          vc[col * 2 + 0] = _mm512_loadu_ps(bias + col * 32);
          vc[col * 2 + 1] = _mm512_loadu_ps(bias + col * 32 + 16);
        } else {
          vc[col * 2 + 0] = _mm512_setzero_ps();
          vc[col * 2 + 1] = _mm512_setzero_ps();
        }
        Unroll<K>{}([&](auto r) {
          constexpr int row = kStartRow + r;
          __m512i a16 = va[row * COLS + col];
          vc[col * 2 + 0] = _mm512_fmadd_ps(
              CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(a16, 0)), vb0[row * COLS + col], vc[col * 2 + 0]);
          vc[col * 2 + 1] = _mm512_fmadd_ps(
              CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(a16, 1)), vb1[row * COLS + col], vc[col * 2 + 1]);
        });
      });

      Unroll<COLS>{}([&](auto col) {
        fVec x0(vc[col * 2 + 0]);
        fVec x1(vc[col * 2 + 1]);
        if constexpr (has_silu) {
          x0 = fast_silu(x0);
          x1 = fast_silu(x1);
        }
        bVec out_vec = convert_from_float_ext<at::BFloat16>(x0, x1);
        out_vec.store(C + m * lda + col * 32);
      });
    }
  }
};
#endif

// Handles dimension-tail channels (1 <= tail_size < 32) where packed weights are
// stored row-major as [tail_size, 4] (with K == 3 left zero-padded by 1).
template <typename scalar_t, typename weight_t, int K, bool has_bias, bool has_silu>
struct tinygemm_tail_kernel {
  static inline void apply(
      const scalar_t* __restrict__ A,
      const weight_t* __restrict__ B,
      scalar_t* __restrict__ C,
      const weight_t* __restrict__ bias,
      const scalar_t* __restrict__ conv_states,
      bool has_initial_state,
      int64_t M,
      int64_t tail_size,
      int64_t lda,
      bool is_first_token) {
    constexpr int k_pad = (K == 3) ? 1 : 0;
    for (int64_t m = 0; m < M; ++m) {
      for (int64_t n = 0; n < tail_size; ++n) {
        float acc = has_bias ? static_cast<float>(bias[n]) : 0.f;
        for (int64_t k = 0; k < K; ++k) {
          const int64_t src_m = m - (K - 1) + k;
          float a_val = 0.f;
          if (src_m < 0 && is_first_token) {
            if (has_initial_state) {
              a_val = static_cast<float>(conv_states[(src_m + K - 1) * lda + n]);
            }
          } else {
            a_val = static_cast<float>(A[src_m * lda + n]);
          }
          acc += a_val * static_cast<float>(B[n * 4 + k + k_pad]);
        }
        if constexpr (has_silu) {
          acc = acc / (1.f + std::exp(-acc));
        }
        C[m * lda + n] = static_cast<scalar_t>(acc);
      }
    }
  }
};

template <typename scalar_t, typename weight_t, int K, bool has_bias, bool has_silu>
inline void dispatch_tinygemm_block(
    const scalar_t* __restrict__ A,
    const weight_t* __restrict__ B,
    scalar_t* __restrict__ C,
    const weight_t* __restrict__ bias,
    const scalar_t* __restrict__ conv_states,
    bool has_initial_state,
    int64_t M,
    int64_t nb_size,
    int64_t lda,
    bool is_first_token) {
  constexpr int64_t kBlock32 = block_size_n();
  if (nb_size == 2 * kBlock32) {
    tinygemm_kernel<scalar_t, weight_t, K, 2 * kBlock32, has_bias, has_silu>::apply(
        A, B, C, bias, conv_states, has_initial_state, M, lda, is_first_token);
  } else if (nb_size == kBlock32) {
    tinygemm_kernel<scalar_t, weight_t, K, kBlock32, has_bias, has_silu>::apply(
        A, B, C, bias, conv_states, has_initial_state, M, lda, is_first_token);
  } else if (nb_size > kBlock32) {
    tinygemm_kernel<scalar_t, weight_t, K, kBlock32, has_bias, has_silu>::apply(
        A, B, C, bias, conv_states, has_initial_state, M, lda, is_first_token);
    tinygemm_tail_kernel<scalar_t, weight_t, K, has_bias, has_silu>::apply(
        A + kBlock32,
        B + kBlock32 * 4,
        C + kBlock32,
        has_bias ? bias + kBlock32 : nullptr,
        conv_states ? conv_states + kBlock32 : nullptr,
        has_initial_state,
        M,
        nb_size - kBlock32,
        lda,
        is_first_token);
  } else {
    tinygemm_tail_kernel<scalar_t, weight_t, K, has_bias, has_silu>::apply(
        A, B, C, bias, conv_states, has_initial_state, M, nb_size, lda, is_first_token);
  }
}

template <typename scalar_t, typename weight_t>
void causal_conv1d_fwd_kernel_impl(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ input,
    const weight_t* __restrict__ weight,
    const weight_t* __restrict__ bias,
    scalar_t* __restrict__ conv_states,
    int64_t cs_s0,
    const int32_t* __restrict__ conv_indices,
    const bool* __restrict__ has_initial_state,
    bool silu_activation,
    int64_t batch,
    int64_t dim,
    int64_t seqlen,
    int64_t width,
    int64_t num_seq_blocks,
    int64_t pad_slot_id) {
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n() * 2;
  const int64_t NB = div_up(dim, BLOCK_N);

  const int64_t num_blocks_per_seq = div_up(seqlen, BLOCK_M);
  const bool has_conv_states = conv_states != nullptr;
  const bool has_conv_indices = conv_indices != nullptr;

  // parallel on [batch, seq, NB]
  AT_DISPATCH_BOOL2(bias != nullptr, has_bias, silu_activation, has_silu, [&] {
    at::parallel_for(0, num_seq_blocks * NB, 0, [&](int64_t begin, int64_t end) {
      int64_t mb{0}, nb{0};
      data_index_init(begin, mb, num_seq_blocks, nb, NB);

      for (int64_t i = begin; i < end; ++i) {
        int64_t bs = mb / num_blocks_per_seq;

        int64_t mb_start = (mb % num_blocks_per_seq) * BLOCK_M;
        int64_t mb_size = std::min(seqlen - mb_start, BLOCK_M);
        int64_t nb_start = nb * BLOCK_N;
        int64_t nb_size = std::min(dim - nb_start, BLOCK_N);

        int32_t conv_state_index = has_conv_indices ? conv_indices[bs] : static_cast<int32_t>(bs);
        if (has_conv_indices && conv_state_index == pad_slot_id) {
          for (int64_t m = 0; m < mb_size; ++m) {
            copy_stub<scalar_t>(out + bs * seqlen * dim + (mb_start + m) * dim + nb_start, nullptr, nb_size);
          }
          data_index_step(mb, num_seq_blocks, nb, NB);
          continue;
        }

        const bool has_initial_states_value = has_conv_states && has_initial_state != nullptr && has_initial_state[bs];
        const scalar_t* cs_ptr = has_initial_states_value ? conv_states + conv_state_index * cs_s0 + nb_start : nullptr;

        if (width == 3) {
          dispatch_tinygemm_block<scalar_t, weight_t, 3, has_bias, has_silu>(
              input + bs * seqlen * dim + mb_start * dim + nb_start,
              weight + nb_start * 4,
              out + bs * seqlen * dim + mb_start * dim + nb_start,
              has_bias ? bias + nb_start : nullptr,
              cs_ptr,
              has_initial_states_value,
              mb_size,
              nb_size,
              dim,
              mb_start == 0);
        } else if (width == 4) {
          dispatch_tinygemm_block<scalar_t, weight_t, 4, has_bias, has_silu>(
              input + bs * seqlen * dim + mb_start * dim + nb_start,
              weight + nb_start * 4,
              out + bs * seqlen * dim + mb_start * dim + nb_start,
              has_bias ? bias + nb_start : nullptr,
              cs_ptr,
              has_initial_states_value,
              mb_size,
              nb_size,
              dim,
              mb_start == 0);
        } else {
          TORCH_CHECK(false, "Unexpected kernel width in tinygemm fwd: ", width);
        }

        data_index_step(mb, num_seq_blocks, nb, NB);
      }
    });
  });

  if (has_conv_states) {
    at::parallel_for(0, batch, 0, [&](int64_t begin, int64_t end) {
      for (int64_t bs = begin; bs < end; ++bs) {
        int32_t conv_state_index = has_conv_indices ? conv_indices[bs] : static_cast<int32_t>(bs);
        if (has_conv_indices && conv_state_index == pad_slot_id) {
          continue;
        }
        const bool has_init = has_initial_state != nullptr && has_initial_state[bs];
        update_conv_state(
            conv_states + conv_state_index * cs_s0, input + bs * seqlen * dim, width, dim, seqlen, has_init);
      }
    });
  }
}

template <typename scalar_t, typename weight_t>
void causal_conv1d_fwd_varlen_kernel_impl(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ input,
    const weight_t* __restrict__ weight,
    const weight_t* __restrict__ bias,
    scalar_t* __restrict__ conv_states,
    int64_t cs_s0,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ conv_indices,
    const bool* __restrict__ has_initial_state,
    const int32_t* __restrict__ block_indices,
    bool silu_activation,
    int64_t batch,
    int64_t dim,
    int64_t width,
    int64_t num_seq_blocks,
    int64_t pad_slot_id) {
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n() * 2;
  const int64_t NB = div_up(dim, BLOCK_N);

  const bool has_conv_states = conv_states != nullptr;
  const bool has_conv_indices = conv_indices != nullptr;

  // parallel on [batch, seq, NB]
  AT_DISPATCH_BOOL2(bias != nullptr, has_bias, silu_activation, has_silu, [&] {
    at::parallel_for(0, num_seq_blocks * NB, 0, [&](int64_t begin, int64_t end) {
      int64_t mb{0}, nb{0};
      data_index_init(begin, mb, num_seq_blocks, nb, NB);

      for (int64_t i = begin; i < end; ++i) {
        int32_t bs = block_indices[mb * 2 + 0];
        int32_t batch_offset = query_start_loc[bs];
        int32_t seqlen = query_start_loc[bs + 1] - query_start_loc[bs];

        int64_t mb_start = block_indices[mb * 2 + 1] * BLOCK_M;
        int64_t mb_size = std::min(seqlen - mb_start, BLOCK_M);
        int64_t nb_start = nb * BLOCK_N;
        int64_t nb_size = std::min(dim - nb_start, BLOCK_N);

        int32_t conv_state_index = has_conv_indices ? conv_indices[bs] : bs;
        if (has_conv_indices && conv_state_index == pad_slot_id) {
          for (int64_t m = 0; m < mb_size; ++m) {
            copy_stub<scalar_t>(out + batch_offset * dim + (mb_start + m) * dim + nb_start, nullptr, nb_size);
          }
          data_index_step(mb, num_seq_blocks, nb, NB);
          continue;
        }

        const bool has_initial_states_value = has_conv_states && has_initial_state != nullptr && has_initial_state[bs];
        const scalar_t* cs_ptr = has_initial_states_value ? conv_states + conv_state_index * cs_s0 + nb_start : nullptr;

        if (width == 3) {
          dispatch_tinygemm_block<scalar_t, weight_t, 3, has_bias, has_silu>(
              input + batch_offset * dim + mb_start * dim + nb_start,
              weight + nb_start * 4,
              out + batch_offset * dim + mb_start * dim + nb_start,
              has_bias ? bias + nb_start : nullptr,
              cs_ptr,
              has_initial_states_value,
              mb_size,
              nb_size,
              dim,
              mb_start == 0);
        } else if (width == 4) {
          dispatch_tinygemm_block<scalar_t, weight_t, 4, has_bias, has_silu>(
              input + batch_offset * dim + mb_start * dim + nb_start,
              weight + nb_start * 4,
              out + batch_offset * dim + mb_start * dim + nb_start,
              has_bias ? bias + nb_start : nullptr,
              cs_ptr,
              has_initial_states_value,
              mb_size,
              nb_size,
              dim,
              mb_start == 0);
        } else {
          TORCH_CHECK(false, "Unexpected kernel width in tinygemm varlen fwd: ", width);
        }

        data_index_step(mb, num_seq_blocks, nb, NB);
      }
    });
  });

  if (has_conv_states) {
    at::parallel_for(0, batch, 0, [&](int64_t begin, int64_t end) {
      for (int64_t bs = begin; bs < end; ++bs) {
        int32_t conv_state_index = has_conv_indices ? conv_indices[bs] : static_cast<int32_t>(bs);
        if (has_conv_indices && conv_state_index == pad_slot_id) {
          continue;
        }
        int32_t seqlen = query_start_loc[bs + 1] - query_start_loc[bs];
        int32_t batch_offset = query_start_loc[bs];
        const bool has_init = has_initial_state != nullptr && has_initial_state[bs];
        update_conv_state(
            conv_states + conv_state_index * cs_s0, input + batch_offset * dim, width, dim, seqlen, has_init);
      }
    });
  }
}

template <typename scalar_t, typename weight_t>
void causal_conv1d_update_kernel_impl(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ input,
    scalar_t* __restrict__ conv_states,
    int64_t cs_s0,
    const weight_t* __restrict__ weight,
    const weight_t* __restrict__ bias,
    const int32_t* __restrict__ conv_indices,
    bool silu_activation,
    int64_t batch,
    int64_t dim,
    int64_t width,
    int64_t pad_slot_id) {
  constexpr int64_t BLOCK_N = block_size_n() * 2;
  const int64_t NB = div_up(dim, BLOCK_N);
  const bool has_conv_indices = conv_indices != nullptr;

  // parallel on [batch, NB]
  AT_DISPATCH_BOOL2(bias != nullptr, has_bias, silu_activation, has_silu, [&] {
    at::parallel_for(0, batch * NB, 0, [&](int64_t begin, int64_t end) {
      int64_t bs{0}, nb{0};
      data_index_init(begin, bs, batch, nb, NB);

      for (int64_t i = begin; i < end; ++i) {
        int64_t nb_start = nb * BLOCK_N;
        int64_t nb_size = std::min(dim - nb_start, BLOCK_N);
        int32_t conv_state_index = has_conv_indices ? conv_indices[bs] : static_cast<int32_t>(bs);

        if (has_conv_indices && conv_state_index == pad_slot_id) {
          copy_stub<scalar_t>(out + bs * dim + nb_start, nullptr, nb_size);
          data_index_step(bs, batch, nb, NB);
          continue;
        }

        const scalar_t* cs_ptr = conv_states + conv_state_index * cs_s0 + nb_start;
        if (width == 3) {
          dispatch_tinygemm_block<scalar_t, weight_t, 3, has_bias, has_silu>(
              input + bs * dim + nb_start,
              weight + nb_start * 4,
              out + bs * dim + nb_start,
              has_bias ? bias + nb_start : nullptr,
              cs_ptr,
              true,
              1,
              nb_size,
              dim,
              true);
        } else if (width == 4) {
          dispatch_tinygemm_block<scalar_t, weight_t, 4, has_bias, has_silu>(
              input + bs * dim + nb_start,
              weight + nb_start * 4,
              out + bs * dim + nb_start,
              has_bias ? bias + nb_start : nullptr,
              cs_ptr,
              true,
              1,
              nb_size,
              dim,
              true);
        } else {
          TORCH_CHECK(false, "Unexpected kernel width in tinygemm update: ", width);
        }

        data_index_step(bs, batch, nb, NB);
      }
    });
  });

  // update conv_states
  at::parallel_for(0, batch, 0, [&](int64_t begin, int64_t end) {
    for (int64_t bs = begin; bs < end; ++bs) {
      int32_t conv_state_index = has_conv_indices ? conv_indices[bs] : static_cast<int32_t>(bs);
      if (has_conv_indices && conv_state_index == pad_slot_id) {
        continue;
      }
      scalar_t* cs_ptr = conv_states + conv_state_index * cs_s0;
      for (int64_t w = 1; w < width - 1; ++w) {
        std::memcpy(cs_ptr + (w - 1) * dim, cs_ptr + w * dim, dim * sizeof(scalar_t));
      }
      std::memcpy(cs_ptr + (width - 2) * dim, input + bs * dim, dim * sizeof(scalar_t));
    }
  });
}

// Generic SIMD fallback supporting any width >= 2 (e.g. width 7 for LFM3),
// arbitrary dim (with tail handling), and float32 / float16 / bfloat16.
template <typename scalar_t>
void causal_conv1d_generic_fwd_kernel_impl(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ input,
    const float* __restrict__ w_t,
    const float* __restrict__ bias_f,
    scalar_t* __restrict__ conv_states,
    int64_t cs_s0,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ conv_indices,
    const bool* __restrict__ has_initial_state,
    bool silu_activation,
    int64_t batch,
    int64_t dim,
    int64_t fixed_seqlen,
    int64_t width,
    int64_t pad_slot_id,
    bool default_has_initial_state = false) {
  using fVec = at::vec::Vectorized<float>;
  constexpr int64_t kFloatVec = fVec::size();
  constexpr int64_t kDualVec = 2 * kFloatVec;
  constexpr int64_t kBlockD = 64;
  const int64_t state_len = width - 1;
  const int64_t num_d_blocks = div_up(dim, kBlockD);
  const bool has_conv_states = conv_states != nullptr;
  const bool has_conv_indices = conv_indices != nullptr;

  AT_DISPATCH_BOOL(silu_activation, has_silu, [&] {
    at::parallel_for(0, batch * num_d_blocks, 0, [&](int64_t begin, int64_t end) {
      int64_t bs{0}, nb{0};
      data_index_init(begin, bs, batch, nb, num_d_blocks);
      for (int64_t work = begin; work < end; ++work) {
        const int64_t start = query_start_loc != nullptr ? query_start_loc[bs] : bs * fixed_seqlen;
        const int64_t seqlen =
            query_start_loc != nullptr ? (query_start_loc[bs + 1] - query_start_loc[bs]) : fixed_seqlen;
        const int32_t slot = has_conv_indices ? conv_indices[bs] : static_cast<int32_t>(bs);
        const int64_t d0 = nb * kBlockD;
        const int64_t d1 = std::min(dim, d0 + kBlockD);

        if (seqlen > 0) {
          if (has_conv_indices && slot == pad_slot_id) {
            for (int64_t t = 0; t < seqlen; ++t) {
              std::memset(out + (start + t) * dim + d0, 0, (d1 - d0) * sizeof(scalar_t));
            }
          } else {
            const bool use_prefix =
                has_conv_states ? (has_initial_state != nullptr ? has_initial_state[bs] : default_has_initial_state)
                                : false;
            const scalar_t* __restrict__ cs_ptr = has_conv_states ? conv_states + slot * cs_s0 : nullptr;

            for (int64_t t = 0; t < seqlen; ++t) {
              scalar_t* __restrict__ out_row = out + (start + t) * dim;
              int64_t d = d0;
              for (; d <= d1 - kDualVec; d += kDualVec) {
                fVec acc0 = bias_f ? fVec::loadu(bias_f + d) : fVec(0.f);
                fVec acc1 = bias_f ? fVec::loadu(bias_f + d + kFloatVec) : fVec(0.f);
                for (int64_t tap = 0; tap < width; ++tap) {
                  const int64_t src_t = t - state_len + tap;
                  if (src_t < 0 && !use_prefix) {
                    continue;
                  }
                  const scalar_t* src_ptr =
                      (src_t < 0) ? (cs_ptr + (src_t + state_len) * dim + d) : (input + (start + src_t) * dim + d);
                  auto [v0, v1] = load_float_vec2(src_ptr);
                  const float* __restrict__ w_ptr = w_t + tap * dim + d;
                  acc0 = at::vec::fmadd(v0, fVec::loadu(w_ptr), acc0);
                  acc1 = at::vec::fmadd(v1, fVec::loadu(w_ptr + kFloatVec), acc1);
                }
                if constexpr (has_silu) {
                  acc0 = fast_silu(acc0);
                  acc1 = fast_silu(acc1);
                }
                store_float_vec2(out_row + d, acc0, acc1);
              }
              for (; d < d1; ++d) {
                float acc = bias_f ? bias_f[d] : 0.f;
                for (int64_t tap = 0; tap < width; ++tap) {
                  const int64_t src_t = t - state_len + tap;
                  if (src_t < 0 && !use_prefix) {
                    continue;
                  }
                  float val = (src_t < 0) ? static_cast<float>(cs_ptr[(src_t + state_len) * dim + d])
                                          : static_cast<float>(input[(start + src_t) * dim + d]);
                  acc += val * w_t[tap * dim + d];
                }
                if constexpr (has_silu) {
                  acc = acc / (1.f + std::exp(-acc));
                }
                out_row[d] = static_cast<scalar_t>(acc);
              }
            }
          }
        }
        data_index_step(bs, batch, nb, num_d_blocks);
      }
    });
  });

  if (has_conv_states) {
    at::parallel_for(0, batch, 0, [&](int64_t begin, int64_t end) {
      for (int64_t bs = begin; bs < end; ++bs) {
        const int32_t slot = has_conv_indices ? conv_indices[bs] : static_cast<int32_t>(bs);
        if (has_conv_indices && slot == pad_slot_id) {
          continue;
        }
        const int64_t start = query_start_loc != nullptr ? query_start_loc[bs] : bs * fixed_seqlen;
        const int64_t seqlen =
            query_start_loc != nullptr ? (query_start_loc[bs + 1] - query_start_loc[bs]) : fixed_seqlen;
        const bool has_init = has_initial_state != nullptr ? has_initial_state[bs] : default_has_initial_state;
        update_conv_state(conv_states + slot * cs_s0, input + start * dim, width, dim, seqlen, has_init);
      }
    });
  }
}

at::Tensor unpack_weight_to_fp32_t(const at::Tensor& weight, int64_t dim, int64_t width, bool is_vnni) {
  if (!is_vnni) {
    return weight.transpose(0, 1).to(at::kFloat).contiguous();
  }
  TORCH_CHECK(width == 3 || width == 4, "unpack_weight_to_fp32_t: is_vnni only supported for width 3 or 4");
  constexpr int64_t BLOCK_N = block_size_n();
  const int64_t full_nb = dim / BLOCK_N;
  const int64_t dim_aligned = full_nb * BLOCK_N;
  const int64_t k_offset = (width == 3) ? 1 : 0;

  at::Tensor w_t = at::empty({width, dim}, weight.options().dtype(at::kFloat));
  float* dst = w_t.data_ptr<float>();
  if (weight.scalar_type() == at::kFloat) {
    const float* src = weight.data_ptr<float>();
    for (int64_t nb = 0; nb < full_nb; ++nb) {
      for (int64_t k = 0; k < width; ++k) {
        const int64_t kp = k + k_offset;
        std::memcpy(dst + k * dim + nb * BLOCK_N, src + nb * 4 * BLOCK_N + kp * BLOCK_N, BLOCK_N * sizeof(float));
      }
    }
    for (int64_t d = dim_aligned; d < dim; ++d) {
      for (int64_t k = 0; k < width; ++k) {
        dst[k * dim + d] = src[d * 4 + k + k_offset];
      }
    }
    return w_t;
  }

  AT_DISPATCH_REDUCED_FLOATING_TYPES(weight.scalar_type(), "unpack_weight_to_fp32_t", [&] {
    const scalar_t* src = weight.data_ptr<scalar_t>();
    for (int64_t nb = 0; nb < full_nb; ++nb) {
      for (int64_t n = 0; n < BLOCK_N; ++n) {
        const int64_t d = nb * BLOCK_N + n;
        for (int64_t k = 0; k < width; ++k) {
          const int64_t kp = k + k_offset;
          const int64_t k2 = kp >> 1;
          const int64_t krem = kp & 1;
          dst[k * dim + d] = static_cast<float>(src[nb * 2 * BLOCK_N * 2 + k2 * BLOCK_N * 2 + n * 2 + krem]);
        }
      }
    }
    for (int64_t d = dim_aligned; d < dim; ++d) {
      for (int64_t k = 0; k < width; ++k) {
        dst[k * dim + d] = static_cast<float>(src[d * 4 + k + k_offset]);
      }
    }
  });
  return w_t;
}

inline void
validate_conv_state_indices(const int32_t* conv_indices, int64_t batch, int64_t num_cache_lines, int64_t pad_slot_id) {
  if (conv_indices == nullptr) {
    TORCH_CHECK(
        batch <= num_cache_lines,
        "conv state index out of range: batch=",
        batch,
        " > num_cache_lines=",
        num_cache_lines);
    return;
  }
  for (int64_t bs = 0; bs < batch; ++bs) {
    int32_t idx = conv_indices[bs];
    if (idx == pad_slot_id) {
      continue;
    }
    TORCH_CHECK(
        idx >= 0 && idx < num_cache_lines,
        "conv state index out of range: ",
        idx,
        " not in [0, ",
        num_cache_lines,
        ")");
  }
}

// Adapter for conv_states that preserves zero-copy in-place execution when
// conv_states already has AMX layout (stride(-2) == 1, stride(-1) == dim) and
// matching dtype, while safely gathering/scattering only active batch slots
// otherwise (e.g. contiguous tensors, non-owning views, or fp32 states).
struct ConvStateAdapter {
  bool in_place = true;
  at::Tensor orig;
  at::Tensor work;
  at::Tensor local_indices;
  const int32_t* orig_indices_ptr = nullptr;
  int64_t batch = 0;
  int64_t pad_slot_id = -1;

  void init(
      const at::Tensor& cs,
      at::ScalarType target_dtype,
      int64_t batch_,
      int64_t dim,
      int64_t width,
      const int32_t* indices_ptr,
      const bool* has_init_ptr,
      bool always_load_init,
      int64_t pad_slot_id_) {
    orig = cs;
    batch = batch_;
    orig_indices_ptr = indices_ptr;
    pad_slot_id = pad_slot_id_;

    in_place = (cs.scalar_type() == target_dtype) && (cs.stride(-2) == 1) && (width == 2 || cs.stride(-1) == dim);
    if (in_place) {
      work = cs;
      return;
    }

    const int64_t state_len = width - 1;
    work = at::empty_strided({batch, dim, state_len}, {state_len * dim, 1, dim}, cs.options().dtype(target_dtype));
    if (indices_ptr != nullptr) {
      local_indices = at::empty({batch}, cs.options().dtype(at::kInt));
    }
    int32_t* loc_ptr = indices_ptr != nullptr ? local_indices.data_ptr<int32_t>() : nullptr;

    for (int64_t b = 0; b < batch; ++b) {
      const int32_t slot = indices_ptr != nullptr ? indices_ptr[b] : static_cast<int32_t>(b);
      if (indices_ptr != nullptr && slot == pad_slot_id) {
        loc_ptr[b] = static_cast<int32_t>(pad_slot_id);
        continue;
      }
      if (loc_ptr != nullptr) {
        loc_ptr[b] = static_cast<int32_t>(b);
      }
      const bool need_init = always_load_init || (has_init_ptr != nullptr && has_init_ptr[b]);
      if (need_init) {
        work[b].copy_(cs[slot]);
      }
    }
  }

  void commit() {
    if (in_place) {
      return;
    }
    for (int64_t b = 0; b < batch; ++b) {
      const int32_t slot = orig_indices_ptr != nullptr ? orig_indices_ptr[b] : static_cast<int32_t>(b);
      if (orig_indices_ptr != nullptr && slot == pad_slot_id) {
        continue;
      }
      orig[slot].copy_(work[b]);
    }
  }

  const int32_t* active_indices_ptr() const {
    if (orig_indices_ptr == nullptr) {
      return nullptr;
    }
    return in_place ? orig_indices_ptr : local_indices.data_ptr<int32_t>();
  }

  int64_t stride0() const {
    return work.stride(0);
  }
};

}  // anonymous namespace

// Pack weight from [dim, width] (width == 3 or 4) to [dim, 4]:
// - Full 32-channel blocks [0 .. full_nb-1] packed as:
//   - [full_nb, 2, 32, 2] (VNNI2) for BF16/FP16
//   - [full_nb, 4, 32] for FP32
//   (width 3 is left zero-padded to width 4).
// - Tail channels [full_nb * 32 .. dim - 1] stored row-major as [tail, 4].
at::Tensor causal_conv1d_weight_pack(const at::Tensor& weight) {
  CHECK_INPUT(weight);

  int64_t dim = weight.size(0);
  int64_t width = weight.size(1);
  constexpr int64_t BLOCK_N = block_size_n();
  TORCH_CHECK(width == 3 || width == 4, "causal_conv1d_weight_pack: support only width of 3 or 4, got ", width);

  at::Tensor padded_weight = (width == 3) ? at::constant_pad_nd(weight, {1, 0}).contiguous() : weight;
  constexpr int64_t K4 = 4;
  constexpr int64_t K2 = 2;
  const int64_t full_nb = dim / BLOCK_N;
  const int64_t dim_aligned = full_nb * BLOCK_N;
  const int64_t tail = dim - dim_aligned;

  auto packed_weight = at::empty({dim, K4}, padded_weight.options());
  if (padded_weight.scalar_type() == at::kFloat) {
    if (full_nb > 0) {
      const float* w_data = padded_weight.data_ptr<float>();
      float* packed_data = packed_weight.data_ptr<float>();
      at::parallel_for(0, full_nb * K4 * BLOCK_N, 0, [&](int64_t begin, int64_t end) {
        int64_t nb{0}, k{0}, n{0};
        data_index_init(begin, nb, full_nb, k, K4, n, BLOCK_N);
        for (int64_t i = begin; i < end; ++i) {
          packed_data[i] = w_data[(nb * BLOCK_N + n) * K4 + k];
          data_index_step(nb, full_nb, k, K4, n, BLOCK_N);
        }
      });
    }
    if (tail > 0) {
      const float* w_tail = padded_weight.data_ptr<float>() + dim_aligned * K4;
      float* packed_tail = packed_weight.data_ptr<float>() + dim_aligned * K4;
      std::memcpy(packed_tail, w_tail, tail * K4 * sizeof(float));
    }
    return packed_weight;
  }

  AT_DISPATCH_REDUCED_FLOATING_TYPES(padded_weight.scalar_type(), "causal_conv1d_weight_pack", [&] {
    if (full_nb > 0) {
      // cast to float32 as vnni size is 2
      const float* w_data = reinterpret_cast<const float*>(padded_weight.data_ptr<scalar_t>());
      float* packed_data = reinterpret_cast<float*>(packed_weight.data_ptr<scalar_t>());

      at::parallel_for(0, full_nb * K2 * BLOCK_N, 0, [&](int64_t begin, int64_t end) {
        int64_t nb{0}, k2{0}, n{0};
        data_index_init(begin, nb, full_nb, k2, K2, n, BLOCK_N);

        for (int64_t i = begin; i < end; ++i) {
          packed_data[i] = w_data[nb * BLOCK_N * K2 + n * K2 + k2];
          data_index_step(nb, full_nb, k2, K2, n, BLOCK_N);
        }
      });
    }
    if (tail > 0) {
      const scalar_t* w_tail = padded_weight.data_ptr<scalar_t>() + dim_aligned * K4;
      scalar_t* packed_tail = packed_weight.data_ptr<scalar_t>() + dim_aligned * K4;
      std::memcpy(packed_tail, w_tail, tail * K4 * sizeof(scalar_t));
    }
  });
  return packed_weight;
}

#define CHECK_OPTIONAL_SHAPE_DTYPE(OPT, SIZE, DTYPE) \
  if (OPT.has_value()) {                             \
    const auto& tensor = OPT.value();                \
    CHECK_CONTIGUOUS(tensor);                        \
    CHECK_EQ(tensor.size(0), SIZE);                  \
    CHECK_EQ(tensor.scalar_type(), DTYPE);           \
  }

#define CHECK_OPTIONAL_MIN_SHAPE_DTYPE(OPT, MIN_SIZE, DTYPE) \
  if (OPT.has_value()) {                                     \
    const auto& tensor = OPT.value();                        \
    CHECK_CONTIGUOUS(tensor);                                \
    CHECK_GE(tensor.size(0), MIN_SIZE);                      \
    CHECK_EQ(tensor.scalar_type(), DTYPE);                   \
  }

template <int BLOCK_M>
int64_t get_block_count(const std::optional<at::Tensor>& offsets, int64_t batch, int64_t seqlen) {
  if (offsets.has_value()) {
    const int32_t* offsets_data = offsets.value().data_ptr<int32_t>();
    int64_t num_seq_blocks = 0;
    for (int64_t row = 0; row < batch; ++row) {
      num_seq_blocks += div_up(static_cast<int64_t>(offsets_data[row + 1] - offsets_data[row]), int64_t(BLOCK_M));
    }
    return num_seq_blocks;
  }
  return batch * div_up(seqlen, int64_t(BLOCK_M));
}

template <int BLOCK_M>
at::Tensor get_block_indices(const std::optional<at::Tensor>& offsets, int64_t num_seq_blocks) {
  if (!offsets.has_value()) {
    return at::Tensor();
  }

  const at::Tensor& offsets_ = offsets.value();
  at::Tensor indices = at::empty({num_seq_blocks, 2}, offsets_.options());

  int64_t batch = offsets_.size(0) - 1;

  const int32_t* offsets_data = offsets_.data_ptr<int32_t>();
  int32_t* indices_data = indices.data_ptr<int32_t>();

  int64_t idx = 0;
  for (int32_t row = 0; row < batch; ++row) {
    int32_t blocks = div_up(offsets_data[row + 1] - offsets_data[row], BLOCK_M);

    for (int32_t col = 0; col < blocks; ++col) {
      indices_data[idx * 2 + 0] = row;
      indices_data[idx * 2 + 1] = col;
      idx++;
    }
  }
  return indices;
}

// API aligned with GPUs
//
//   x: (batch, dim, seqlen) or (dim, cu_seq_len) for varlen
//   weight: (dim, width)
//   bias: (dim,)
//   query_start_loc: (batch + 1) int32
//   cache_indices: (batch)  int32
//   has_initial_state: (batch) bool
//   conv_states: (..., dim, width - 1) itype
//   activation: either None or "silu" or "swish"
//   pad_slot_id: int
//
at::Tensor causal_conv1d_fwd_cpu(
    const at::Tensor& x,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& conv_states,
    const std::optional<at::Tensor>& query_start_loc,
    const std::optional<at::Tensor>& conv_state_indices,
    const std::optional<at::Tensor>& has_initial_state,
    bool silu_activation,
    int64_t pad_slot_id,
    bool is_vnni) {
  CHECK_CPU(x);
  CHECK_CONTIGUOUS(weight);

  const bool is_var_seqlen = query_start_loc.has_value();
  const int64_t input_ndim = is_var_seqlen ? 2 : 3;
  TORCH_CHECK(x.dim() == input_ndim, "causal_conv1d_fwd_cpu: expect x to be ", input_ndim, "D tensor.");
  TORCH_CHECK(
      x.transpose(-1, -2).is_contiguous(),
      "causal_conv1d_fwd_cpu: expect x to be contiguous in [..., seqlen, dim] layout.");

  const int64_t batch = is_var_seqlen ? query_start_loc.value().size(0) - 1 : x.size(0);
  const int64_t dim = x.size(-2);
  const int64_t seqlen = x.size(-1);
  // Pre-packed width-3 weights are padded to 4 columns; infer logical width from conv_states if present.
  const int64_t width = (is_vnni && conv_states.has_value()) ? (conv_states.value().size(2) + 1) : weight.size(-1);
  TORCH_CHECK(width >= 2, "causal_conv1d_fwd_cpu: expect width >= 2, got ", width);
  CHECK_EQ(weight.size(0), dim);
  if (is_vnni) {
    CHECK_EQ(weight.size(-1), 4);
  }

  const auto scalar_type = x.scalar_type();
  TORCH_CHECK(
      scalar_type == at::kBFloat16 || scalar_type == at::kHalf || scalar_type == at::kFloat,
      "causal_conv1d_fwd_cpu: supports bfloat16, float16, and float32");
  const auto weight_type = weight.scalar_type();
  TORCH_CHECK(
      weight_type == scalar_type || weight_type == at::kFloat,
      "causal_conv1d_fwd_cpu: expect weight dtype to match x or be float32");
  CHECK_OPTIONAL_SHAPE_DTYPE(bias, dim, weight_type);
  CHECK_OPTIONAL_SHAPE_DTYPE(query_start_loc, batch + 1, at::kInt);
  CHECK_OPTIONAL_MIN_SHAPE_DTYPE(conv_state_indices, batch, at::kInt);
  CHECK_OPTIONAL_MIN_SHAPE_DTYPE(has_initial_state, batch, at::kBool);

  if (conv_states.has_value()) {
    const auto& cs = conv_states.value();
    CHECK_CPU(cs);
    CHECK_EQ(cs.dim(), 3);
    CHECK_EQ(cs.size(1), dim);
    CHECK_EQ(cs.size(2), width - 1);
    validate_conv_state_indices(conditional_data_ptr<int32_t>(conv_state_indices), batch, cs.size(0), pad_slot_id);
  }

  at::Tensor out = at::empty_like(x);
  if (batch == 0 || dim == 0 || (!is_var_seqlen && seqlen == 0)) {
    return out;
  }

  ConvStateAdapter cs_adapter;
  const int32_t* active_cs_indices = conditional_data_ptr<int32_t>(conv_state_indices);
  int64_t cs_s0 = 0;
  if (conv_states.has_value()) {
    cs_adapter.init(
        conv_states.value(),
        scalar_type,
        batch,
        dim,
        width,
        active_cs_indices,
        conditional_data_ptr<bool>(has_initial_state),
        /*always_load_init=*/false,
        pad_slot_id);
    active_cs_indices = cs_adapter.active_indices_ptr();
    cs_s0 = cs_adapter.stride0();
  }

  bool use_vnni_fast_path = false;
#if defined(CPU_CAPABILITY_AVX512)
  use_vnni_fast_path = (scalar_type == at::kBFloat16) && (width == 3 || width == 4);
#endif

  if (use_vnni_fast_path) {
    auto packed_w = is_vnni ? weight : causal_conv1d_weight_pack(weight);
    constexpr int64_t BLOCK_M = block_size_m();
    int64_t num_seq_blocks = get_block_count<BLOCK_M>(query_start_loc, batch, seqlen);

    auto launch_fast = [&](auto weight_tag) {
      using weight_t = decltype(weight_tag);
      if (is_var_seqlen) {
        at::Tensor block_indices = get_block_indices<BLOCK_M>(query_start_loc, num_seq_blocks);
        causal_conv1d_fwd_varlen_kernel_impl<at::BFloat16, weight_t>(
            out.data_ptr<at::BFloat16>(),
            x.data_ptr<at::BFloat16>(),
            packed_w.data_ptr<weight_t>(),
            conditional_data_ptr<weight_t>(bias),
            conv_states.has_value() ? cs_adapter.work.data_ptr<at::BFloat16>() : nullptr,
            cs_s0,
            conditional_data_ptr<int32_t>(query_start_loc),
            active_cs_indices,
            conditional_data_ptr<bool>(has_initial_state),
            block_indices.data_ptr<int32_t>(),
            silu_activation,
            batch,
            dim,
            width,
            num_seq_blocks,
            pad_slot_id);
      } else {
        causal_conv1d_fwd_kernel_impl<at::BFloat16, weight_t>(
            out.data_ptr<at::BFloat16>(),
            x.data_ptr<at::BFloat16>(),
            packed_w.data_ptr<weight_t>(),
            conditional_data_ptr<weight_t>(bias),
            conv_states.has_value() ? cs_adapter.work.data_ptr<at::BFloat16>() : nullptr,
            cs_s0,
            active_cs_indices,
            conditional_data_ptr<bool>(has_initial_state),
            silu_activation,
            batch,
            dim,
            seqlen,
            width,
            num_seq_blocks,
            pad_slot_id);
      }
    };

    if (weight_type == at::kFloat) {
      launch_fast(float{});
    } else {
      launch_fast(at::BFloat16{});
    }
  } else {
    at::Tensor w_t = unpack_weight_to_fp32_t(weight, dim, width, is_vnni);
    at::Tensor bias_f;
    const float* bias_ptr = nullptr;
    if (bias.has_value()) {
      bias_f = bias.value().to(at::kFloat).contiguous();
      bias_ptr = bias_f.data_ptr<float>();
    }
    AT_DISPATCH_REDUCED_FLOATING_TYPES_AND(at::kFloat, scalar_type, "causal_conv1d_generic_fwd_kernel_impl", [&] {
      causal_conv1d_generic_fwd_kernel_impl<scalar_t>(
          out.data_ptr<scalar_t>(),
          x.data_ptr<scalar_t>(),
          w_t.data_ptr<float>(),
          bias_ptr,
          conv_states.has_value() ? cs_adapter.work.data_ptr<scalar_t>() : nullptr,
          cs_s0,
          conditional_data_ptr<int32_t>(query_start_loc),
          active_cs_indices,
          conditional_data_ptr<bool>(has_initial_state),
          silu_activation,
          batch,
          dim,
          seqlen,
          width,
          pad_slot_id);
    });
  }

  if (conv_states.has_value()) {
    cs_adapter.commit();
  }
  return out;
}

// API aligned with GPUs
//
//   x: (batch, dim) or (batch, dim, seqlen)
//   conv_state: (..., dim, state_len), where state_len >= width - 1
//   weight: (dim, width)
//   bias: (dim,)
//   cache_seqlens: (batch,), dtype int32.
//   conv_state_indices: (batch,), dtype int32
//   pad_slot_id: int
template <typename scalar_t, typename weight_t>
void causal_conv1d_update_verify_kernel_impl(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ input,
    scalar_t* __restrict__ conv_states,
    const weight_t* __restrict__ weight,
    const weight_t* __restrict__ bias,
    const int32_t* __restrict__ conv_indices,
    scalar_t* __restrict__ intermediate_conv_window,
    const int32_t* __restrict__ intermediate_indices,
    const int32_t* __restrict__ retrieve_next_token,
    const int32_t* __restrict__ retrieve_next_sibling,
    bool silu_activation,
    bool is_vnni,
    int64_t batch,
    int64_t dim,
    int64_t seqlen,
    int64_t width,
    int64_t num_cache_lines,
    int64_t num_inter_slots,
    int64_t pad_slot_id,
    int64_t x_s0,
    int64_t x_s1,
    int64_t x_s2,
    int64_t o_s0,
    int64_t o_s1,
    int64_t o_s2,
    int64_t cs_s0,
    int64_t cs_s1,
    int64_t cs_s2,
    int64_t iw_s0,
    int64_t iw_s1,
    int64_t iw_s2,
    int64_t iw_s3,
    int64_t rnt_s0,
    int64_t rns_s0) {
  const int64_t state_len = width - 1;
  const bool has_tree = retrieve_next_token != nullptr;
  const bool save_intermediate = intermediate_conv_window != nullptr;
  constexpr int64_t BLOCK_N = block_size_n();
  const int64_t NB = div_up(dim, BLOCK_N);

  // Precompute parent indices per sequence for tree verify.
  std::vector<int32_t> parents_buf;
  if (has_tree) {
    parents_buf.assign(batch * seqlen, 0);
    for (int64_t bs = 0; bs < batch; ++bs) {
      int32_t* p = parents_buf.data() + bs * seqlen;
      const int32_t* next_tok = retrieve_next_token + bs * rnt_s0;
      const int32_t* sib_tok = retrieve_next_sibling + bs * rns_s0;
      for (int64_t t = 0; t < seqlen; ++t) {
        int32_t nt = next_tok[t];
        if (nt >= 0 && nt < seqlen) {
          p[nt] = static_cast<int32_t>(t);
        }
        int32_t st = sib_tok[t];
        if (st >= 0 && st < seqlen) {
          p[st] = p[t];
        }
      }
    }
  }

  at::parallel_for(0, batch * NB, 0, [&](int64_t begin, int64_t end) {
    int64_t bs{0}, nb{0};
    data_index_init(begin, bs, batch, nb, NB);

    std::vector<float> hist(state_len);
    std::vector<float> x_seq(seqlen);
    std::vector<float> w_local(width);

    for (int64_t idx = begin; idx < end; ++idx) {
      int32_t cs_idx = conv_indices != nullptr ? conv_indices[bs] : static_cast<int32_t>(bs);
      const int64_t d_start = nb * BLOCK_N;
      const int64_t d_end = std::min(dim, d_start + BLOCK_N);
      if (conv_indices != nullptr && cs_idx == pad_slot_id) {
        for (int64_t d = d_start; d < d_end; ++d) {
          for (int64_t t = 0; t < seqlen; ++t) {
            out[bs * o_s0 + d * o_s1 + t * o_s2] = static_cast<scalar_t>(0.0f);
          }
        }
      } else {
        TORCH_CHECK(cs_idx >= 0 && cs_idx < num_cache_lines, "conv_state_indices out of bounds");
        int32_t inter_idx = 0;
        if (save_intermediate) {
          inter_idx = intermediate_indices[bs];
          TORCH_CHECK(inter_idx >= 0 && inter_idx < num_inter_slots, "intermediate_state_indices out of bounds");
        }
        const int32_t* parent_ptr = has_tree ? (parents_buf.data() + bs * seqlen) : nullptr;
        const bool is_full_block = (d_end - d_start) == BLOCK_N;
        const int64_t k_offset = (width == 3) ? 1 : 0;

        for (int64_t d = d_start; d < d_end; ++d) {
          if (is_vnni) {
            if (is_full_block) {
              const int64_t n_local = d - d_start;
              for (int64_t k = 0; k < width; ++k) {
                int64_t kp = k + k_offset;
                if constexpr (std::is_same_v<weight_t, float>) {
                  w_local[k] = weight[nb * 4 * BLOCK_N + kp * BLOCK_N + n_local];
                } else {
                  int64_t k2 = kp >> 1;
                  int64_t krem = kp & 1;
                  w_local[k] = static_cast<float>(weight[nb * 2 * BLOCK_N * 2 + k2 * BLOCK_N * 2 + n_local * 2 + krem]);
                }
              }
            } else {
              for (int64_t k = 0; k < width; ++k) {
                w_local[k] = static_cast<float>(weight[d * 4 + k + k_offset]);
              }
            }
          } else {
            for (int64_t k = 0; k < width; ++k) {
              w_local[k] = static_cast<float>(weight[d * width + k]);
            }
          }

          for (int64_t w = 0; w < state_len; ++w) {
            hist[w] = static_cast<float>(conv_states[cs_idx * cs_s0 + d * cs_s1 + w * cs_s2]);
          }
          for (int64_t t = 0; t < seqlen; ++t) {
            x_seq[t] = static_cast<float>(input[bs * x_s0 + d * x_s1 + t * x_s2]);
          }

          // Shift conv_states left by seqlen and append the newest tokens.
          for (int64_t w = 0; w < state_len; ++w) {
            int64_t src_pos = w + seqlen;
            float val = (src_pos < state_len) ? hist[src_pos] : x_seq[src_pos - state_len];
            conv_states[cs_idx * cs_s0 + d * cs_s1 + w * cs_s2] = static_cast<scalar_t>(val);
          }

          const float bias_val = bias != nullptr ? static_cast<float>(bias[d]) : 0.0f;
          for (int64_t t = 0; t < seqlen; ++t) {
            float acc = bias_val;
            int64_t cur = t;
            for (int64_t j = 0; j < width; ++j) {
              float tap = 0.0f;
              if (cur >= 0) {
                tap = x_seq[cur];
              } else if (state_len + cur >= 0) {
                tap = hist[state_len + cur];
              }
              if (save_intermediate && (width - 2 - j) >= 0) {
                intermediate_conv_window[inter_idx * iw_s0 + t * iw_s1 + d * iw_s2 + (width - 2 - j) * iw_s3] =
                    static_cast<scalar_t>(tap);
              }
              acc += tap * w_local[width - 1 - j];
              if (cur > 0) {
                cur = has_tree ? parent_ptr[cur] : (cur - 1);
              } else {
                cur = cur - 1;
              }
            }
            if (silu_activation) {
              acc = acc / (1.0f + std::exp(-acc));
            }
            out[bs * o_s0 + d * o_s1 + t * o_s2] = static_cast<scalar_t>(acc);
          }
        }
      }
      data_index_step(bs, batch, nb, NB);
    }
  });
}

// API aligned with GPUs
//
//   x: (batch, dim) or (batch, dim, seqlen)
//   conv_state: (..., dim, state_len), where state_len >= width - 1
//   weight: (dim, width)
//   bias: (dim,)
//   cache_seqlens: (batch,), dtype int32.
//   conv_state_indices: (batch,), dtype int32
//   pad_slot_id: int
//   out: (batch, dim) or (batch, dim, seqlen)
//
at::Tensor causal_conv1d_update_cpu(
    const at::Tensor& x,
    const at::Tensor& conv_states,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    bool silu_activation,
    const std::optional<at::Tensor>& cache_seqlens,
    const std::optional<at::Tensor>& conv_state_indices,
    int64_t pad_slot_id,
    bool is_vnni,
    const std::optional<at::Tensor>& intermediate_conv_window,
    const std::optional<at::Tensor>& intermediate_state_indices,
    const std::optional<at::Tensor>& retrieve_next_token,
    const std::optional<at::Tensor>& retrieve_next_sibling,
    const std::optional<at::Tensor>& retrieve_parent_token) {
  CHECK_CPU(x);
  CHECK_CONTIGUOUS(weight);
  TORCH_CHECK(x.dim() == 2 || x.dim() == 3, "causal_conv1d_update_cpu: expect x to be 2D or 3D tensor.");
  TORCH_CHECK(!cache_seqlens.has_value(), "causal_conv1d_update_cpu: don't support cache_seqlens.");

  int64_t batch = x.size(0);
  int64_t dim = x.size(1);
  int64_t seqlen = x.dim() == 3 ? x.size(2) : 1;

  CHECK_CPU(conv_states);
  CHECK_EQ(conv_states.dim(), 3);
  CHECK_EQ(conv_states.size(1), dim);

  // Pre-packed width-3 weights are padded to 4 columns; infer logical width from conv_states when is_vnni.
  int64_t width = is_vnni ? (conv_states.size(2) + 1) : weight.size(-1);
  TORCH_CHECK(width >= 2, "causal_conv1d_update_cpu: expect width >= 2, got ", width);
  CHECK_EQ(weight.size(0), dim);
  if (is_vnni) {
    CHECK_EQ(weight.size(-1), 4);
  }
  CHECK_EQ(conv_states.size(2), width - 1);

  const auto scalar_type = x.scalar_type();
  TORCH_CHECK(
      scalar_type == at::kBFloat16 || scalar_type == at::kHalf || scalar_type == at::kFloat,
      "causal_conv1d_update_cpu: supports bfloat16, float16, and float32");
  const auto weight_type = weight.scalar_type();
  TORCH_CHECK(
      weight_type == scalar_type || weight_type == at::kFloat,
      "causal_conv1d_update_cpu: expect weight dtype to match x or be float32");
  CHECK_OPTIONAL_SHAPE_DTYPE(bias, dim, weight_type);
  if (conv_state_indices.has_value()) {
    const auto& cs_idx = *conv_state_indices;
    CHECK_CPU(cs_idx);
    CHECK_CONTIGUOUS(cs_idx);
    CHECK_EQ(cs_idx.dim(), 1);
    CHECK_GE(cs_idx.size(0), batch);
    CHECK_EQ(cs_idx.scalar_type(), at::kInt);
  }
  validate_conv_state_indices(
      conditional_data_ptr<int32_t>(conv_state_indices), batch, conv_states.size(0), pad_slot_id);

  const bool is_verify_or_3d = x.dim() == 3 || intermediate_conv_window.has_value() || retrieve_next_token.has_value();

  if (!is_verify_or_3d) {
    CHECK_CONTIGUOUS(x);
    at::Tensor out = at::empty_like(x);
    if (batch == 0 || dim == 0) {
      return out;
    }

    ConvStateAdapter cs_adapter;
    cs_adapter.init(
        conv_states,
        scalar_type,
        batch,
        dim,
        width,
        conditional_data_ptr<int32_t>(conv_state_indices),
        nullptr,
        /*always_load_init=*/true,
        pad_slot_id);

    bool use_vnni_fast_path = false;
#if defined(CPU_CAPABILITY_AVX512)
    use_vnni_fast_path = (scalar_type == at::kBFloat16) && (width == 3 || width == 4);
#endif

    if (use_vnni_fast_path) {
      auto packed_w = is_vnni ? weight : causal_conv1d_weight_pack(weight);
      if (weight_type == at::kFloat) {
        causal_conv1d_update_kernel_impl<at::BFloat16, float>(
            out.data_ptr<at::BFloat16>(),
            x.data_ptr<at::BFloat16>(),
            cs_adapter.work.data_ptr<at::BFloat16>(),
            cs_adapter.stride0(),
            packed_w.data_ptr<float>(),
            conditional_data_ptr<float>(bias),
            cs_adapter.active_indices_ptr(),
            silu_activation,
            batch,
            dim,
            width,
            pad_slot_id);
      } else {
        causal_conv1d_update_kernel_impl<at::BFloat16, at::BFloat16>(
            out.data_ptr<at::BFloat16>(),
            x.data_ptr<at::BFloat16>(),
            cs_adapter.work.data_ptr<at::BFloat16>(),
            cs_adapter.stride0(),
            packed_w.data_ptr<at::BFloat16>(),
            conditional_data_ptr<at::BFloat16>(bias),
            cs_adapter.active_indices_ptr(),
            silu_activation,
            batch,
            dim,
            width,
            pad_slot_id);
      }
    } else {
      at::Tensor w_t = unpack_weight_to_fp32_t(weight, dim, width, is_vnni);
      at::Tensor bias_f;
      const float* bias_ptr = nullptr;
      if (bias.has_value()) {
        bias_f = bias.value().to(at::kFloat).contiguous();
        bias_ptr = bias_f.data_ptr<float>();
      }
      AT_DISPATCH_REDUCED_FLOATING_TYPES_AND(at::kFloat, scalar_type, "causal_conv1d_generic_update_kernel_impl", [&] {
        causal_conv1d_generic_fwd_kernel_impl<scalar_t>(
            out.data_ptr<scalar_t>(),
            x.data_ptr<scalar_t>(),
            w_t.data_ptr<float>(),
            bias_ptr,
            cs_adapter.work.data_ptr<scalar_t>(),
            cs_adapter.stride0(),
            nullptr,
            cs_adapter.active_indices_ptr(),
            nullptr,
            silu_activation,
            batch,
            dim,
            /*fixed_seqlen=*/1,
            width,
            pad_slot_id,
            /*default_has_initial_state=*/true);
      });
    }

    cs_adapter.commit();
    return out;
  }

  if (intermediate_conv_window.has_value()) {
    TORCH_CHECK(
        intermediate_state_indices.has_value(),
        "causal_conv1d_update_cpu: intermediate_conv_window requires intermediate_state_indices");
    const auto& iw = *intermediate_conv_window;
    const auto& iw_idx = *intermediate_state_indices;
    CHECK_CPU(iw);
    CHECK_EQ(iw.dim(), 4);
    CHECK_EQ(iw.scalar_type(), scalar_type);
    CHECK_GE(iw.size(1), seqlen);
    CHECK_EQ(iw.size(2), dim);
    CHECK_EQ(iw.size(3), width - 1);
    CHECK_CPU(iw_idx);
    CHECK_CONTIGUOUS(iw_idx);
    CHECK_EQ(iw_idx.dim(), 1);
    CHECK_GE(iw_idx.size(0), batch);
    CHECK_EQ(iw_idx.scalar_type(), at::kInt);
  }
  if (retrieve_next_token.has_value()) {
    TORCH_CHECK(
        retrieve_next_sibling.has_value(),
        "causal_conv1d_update_cpu: retrieve_next_token requires retrieve_next_sibling");
    const auto& rnt = *retrieve_next_token;
    const auto& rns = *retrieve_next_sibling;
    CHECK_CPU(rnt);
    CHECK_CPU(rns);
    CHECK_EQ(rnt.dim(), 2);
    CHECK_EQ(rns.dim(), 2);
    CHECK_GE(rnt.size(0), batch);
    CHECK_GE(rnt.size(1), seqlen);
    CHECK_GE(rns.size(0), batch);
    CHECK_GE(rns.size(1), seqlen);
    CHECK_EQ(rnt.scalar_type(), at::kInt);
    CHECK_EQ(rns.scalar_type(), at::kInt);
    TORCH_CHECK(rnt.stride(1) == 1 && rns.stride(1) == 1, "retrieve_next_token/sibling must be contiguous in dim 1");
  }

  at::Tensor out = x.dim() == 3 ? at::empty({batch, seqlen, dim}, x.options()).transpose(1, 2) : at::empty_like(x);
  if (batch == 0 || dim == 0 || seqlen == 0) {
    return out;
  }

  const bool same_cs_dtype = conv_states.scalar_type() == scalar_type;
  at::Tensor cs_work = same_cs_dtype ? conv_states : conv_states.to(scalar_type);

  const int64_t x_s0 = x.stride(0);
  const int64_t x_s1 = x.stride(1);
  const int64_t x_s2 = x.dim() == 3 ? x.stride(2) : 0;
  const int64_t o_s0 = out.stride(0);
  const int64_t o_s1 = out.stride(1);
  const int64_t o_s2 = out.dim() == 3 ? out.stride(2) : 0;
  const int64_t iw_s0 = intermediate_conv_window.has_value() ? intermediate_conv_window->stride(0) : 0;
  const int64_t iw_s1 = intermediate_conv_window.has_value() ? intermediate_conv_window->stride(1) : 0;
  const int64_t iw_s2 = intermediate_conv_window.has_value() ? intermediate_conv_window->stride(2) : 0;
  const int64_t iw_s3 = intermediate_conv_window.has_value() ? intermediate_conv_window->stride(3) : 0;
  const int64_t num_inter_slots = intermediate_conv_window.has_value() ? intermediate_conv_window->size(0) : 0;
  const int64_t rnt_s0 = retrieve_next_token.has_value() ? retrieve_next_token->stride(0) : 0;
  const int64_t rns_s0 = retrieve_next_sibling.has_value() ? retrieve_next_sibling->stride(0) : 0;

  auto launch_verify = [&](auto scalar_tag, auto weight_tag) {
    using scalar_t = decltype(scalar_tag);
    using weight_t = decltype(weight_tag);
    causal_conv1d_update_verify_kernel_impl<scalar_t, weight_t>(
        out.data_ptr<scalar_t>(),
        x.data_ptr<scalar_t>(),
        cs_work.data_ptr<scalar_t>(),
        weight.data_ptr<weight_t>(),
        conditional_data_ptr<weight_t>(bias),
        conditional_data_ptr<int32_t>(conv_state_indices),
        intermediate_conv_window.has_value() ? intermediate_conv_window->data_ptr<scalar_t>() : nullptr,
        conditional_data_ptr<int32_t>(intermediate_state_indices),
        conditional_data_ptr<int32_t>(retrieve_next_token),
        conditional_data_ptr<int32_t>(retrieve_next_sibling),
        silu_activation,
        is_vnni,
        batch,
        dim,
        seqlen,
        width,
        cs_work.size(0),
        num_inter_slots,
        pad_slot_id,
        x_s0,
        x_s1,
        x_s2,
        o_s0,
        o_s1,
        o_s2,
        cs_work.stride(0),
        cs_work.stride(1),
        cs_work.stride(2),
        iw_s0,
        iw_s1,
        iw_s2,
        iw_s3,
        rnt_s0,
        rns_s0);
  };

  if (scalar_type == at::kFloat) {
    launch_verify(float{}, float{});
  } else {
    CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT(scalar_type, weight_type, [&] { launch_verify(scalar_t{}, param_t{}); });
  }
  if (!same_cs_dtype) {
    conv_states.copy_(cs_work);
  }
  return out;
}
