ARG SGLANG_CPU_BASE_IMAGE=docker.io/lmsysorg/sglang-cpu:v1.0.1-xeon@sha256:a1f0aa4a4641afe3ffaf8dbc110e25f200fe024d471bf534d37af63ac325ad35
FROM ${SGLANG_CPU_BASE_IMAGE}
SHELL ["/bin/bash", "-c"]

WORKDIR /sgl-workspace/sglang
RUN test "$(git rev-parse HEAD)" = "48602b700b00aab999a28a1925c8012bec4c604a" || \
    { echo "INT4 prefill hotfix requires the verified v1.0.1 source revision" >&2; exit 1; }

RUN printf '%s\n' \
      '--- a/python/sglang/kernels/aot/csrc/cpu/gemm_int4.cpp' \
      '+++ b/python/sglang/kernels/aot/csrc/cpu/gemm_int4.cpp' \
      '@@ -7,3 +7,4 @@' \
      ' ' \
      '-constexpr int64_t BLOCK_M = block_size_m();' \
      '+// Amortize brgemm setup over larger prefill panels without changing decode dispatch.' \
      '+constexpr int64_t BLOCK_M = 128;' \
      ' constexpr int64_t BLOCK_N = block_size_n();' | git apply

RUN uv pip install --python /opt/.venv/bin/python \
      scikit-build-core==1.2.1 wheel==0.48.0 cmake==4.5.2 && \
    cd python/sglang/kernels/aot && \
    cp pyproject_cpu.toml pyproject.toml && \
    uv pip install --python /opt/.venv/bin/python --no-build-isolation --no-deps .
