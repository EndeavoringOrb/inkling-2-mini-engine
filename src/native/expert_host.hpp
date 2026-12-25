// Experts and the output head on an x86 CPU with AVX2, for the GPU backend: what is not in VRAM is computed where it lies instead of being
// copied over PCIe. The weights are used exactly (float arithmetic, no requantization); outputs are rounded to BF16 where the GPU does it.
// One expert needs about 0.1 ms of memory traffic at 45 GB/s and less than that of arithmetic, so wider integer instructions
// (AVX-VNNI) would not make it faster.
#pragma once
#if defined(__AVX2__) && defined(__FMA__)
#define INKLING_HOST_EXPERTS 1
#include "moe.hpp"
#include "../gpu/backend.hpp"
#include <immintrin.h>
#include <atomic>

namespace inkling::host {

inline float sum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}
inline float e4m3_positive(uint8_t x) { return fp8_e4m3_table()[x]; }

// Dot products of one row with T inputs. NVFP4: 16 columns per scale, low nibble first; values are twice the weight, hence the 0.5.
template <int T> inline void row_nvfp4(const uint8_t* w, const uint8_t* s, float global, const float* const* x, int cols, float* out) {
    const __m128i table = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12), low = _mm_set1_epi8(15);
    __m256 acc[T];
    for (auto& a : acc) a = _mm256_setzero_ps();
    for (int b = 0; b < cols / 16; ++b) {
        const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + b * 8));
        const __m128i codes = _mm_unpacklo_epi8(_mm_and_si128(raw, low), _mm_and_si128(_mm_srli_epi16(raw, 4), low));
        const __m128i v = _mm_shuffle_epi8(table, codes);
        const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v)), w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v, 8)));
        const __m256 scale = _mm256_set1_ps(e4m3_positive(s[b]));
        for (int t = 0; t < T; ++t) {
            const float* in = x[t] + b * 16;
            const __m256 part = _mm256_fmadd_ps(w1, _mm256_loadu_ps(in + 8), _mm256_mul_ps(w0, _mm256_loadu_ps(in)));
            acc[t] = _mm256_fmadd_ps(part, scale, acc[t]);
        }
    }
    for (int t = 0; t < T; ++t) out[t] = sum8(acc[t]) * 0.5f * global;
}
inline __m256 e4m3x8(const uint8_t* p) {
    const __m256i v = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
    const __m256i mag = _mm256_slli_epi32(_mm256_and_si256(v, _mm256_set1_epi32(0x7f)), 20);
    const __m256 normal = _mm256_castsi256_ps(_mm256_add_epi32(mag, _mm256_set1_epi32(120 << 23)));
    const __m256 tiny = _mm256_sub_ps(_mm256_castsi256_ps(_mm256_add_epi32(mag, _mm256_set1_epi32(121 << 23))), _mm256_set1_ps(0.015625f));
    const __m256i is_tiny = _mm256_cmpeq_epi32(_mm256_and_si256(v, _mm256_set1_epi32(0x78)), _mm256_setzero_si256());
    const __m256 sign = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(v, _mm256_set1_epi32(0x80)), 24));
    return _mm256_or_ps(_mm256_blendv_ps(normal, tiny, _mm256_castsi256_ps(is_tiny)), sign);
}
template <int T> inline void row_mxfp8(const uint8_t* w, const uint8_t* s, float, const float* const* x, int cols, float* out) {
    __m256 acc[T];
    for (auto& a : acc) a = _mm256_setzero_ps();
    for (int b = 0; b < cols / 32; ++b) {
        const __m256 scale = _mm256_set1_ps(fp8_e8m0(s[b]));
        const __m256 w0 = e4m3x8(w + b * 32), w1 = e4m3x8(w + b * 32 + 8), w2 = e4m3x8(w + b * 32 + 16), w3 = e4m3x8(w + b * 32 + 24);
        for (int t = 0; t < T; ++t) {
            const float* in = x[t] + b * 32;
            __m256 part = _mm256_mul_ps(w0, _mm256_loadu_ps(in));
            part = _mm256_fmadd_ps(w1, _mm256_loadu_ps(in + 8), part);
            part = _mm256_fmadd_ps(w2, _mm256_loadu_ps(in + 16), part);
            part = _mm256_fmadd_ps(w3, _mm256_loadu_ps(in + 24), part);
            acc[t] = _mm256_fmadd_ps(part, scale, acc[t]);
        }
    }
    for (int t = 0; t < T; ++t) out[t] = sum8(acc[t]);
}
template <int T> inline void row_bf16(const uint16_t* w, const float* const* x, int cols, float* out) {
    __m256 a[T], b[T];
    for (int t = 0; t < T; ++t) a[t] = b[t] = _mm256_setzero_ps();
    for (int i = 0; i < cols; i += 16) {
        const __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i))), 16));
        const __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 8))), 16));
        for (int t = 0; t < T; ++t) {
            a[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x[t] + i), a[t]);
            b[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x[t] + i + 8), b[t]);
        }
    }
    for (int t = 0; t < T; ++t) out[t] = sum8(_mm256_add_ps(a[t], b[t]));
}

constexpr int MAX_T = 4; // inputs per call of a row function
template <class F> inline void with_count(int n, F&& f) {
    switch (n) {
        case 1: f(std::integral_constant<int, 1>{}); break;
        case 2: f(std::integral_constant<int, 2>{}); break;
        case 3: f(std::integral_constant<int, 3>{}); break;
        default: f(std::integral_constant<int, 4>{}); break;
    }
}

// Threads take blocks from a shared counter, so slow cores (E-cores, or cores busy with something else) hold nobody up.
template <class F> inline void share(ThreadPool& pool, int blocks, F&& f) {
    std::atomic<int> next{0};
    pool.parallel_for(0, std::min(pool.size(), blocks), [&](int begin, int end) {
        for (int i = begin; i < end; ++i)
            for (int b; (b = next.fetch_add(1, std::memory_order_relaxed)) < blocks;) f(b);
    });
}

// Every job is one expert with the inputs of one or more tokens (rounded to BF16 here). Jobs may have any size.
inline void run_experts(const gpu::HostJob* jobs, int count, ThreadPool& pool) {
    constexpr int H = 2304, EH = 1152, UP_ROWS = 96, DOWN_ROWS = 192; // rows per block: about 110 KB of weights
    struct Part { const gpu::HostJob* job; int first, n; size_t at; }; // up to MAX_T tokens of a job
    static thread_local std::vector<Part> parts;
    static thread_local std::vector<float> in, hidden;
    parts.clear();
    size_t tokens = 0;
    for (int j = 0; j < count; ++j)
        for (int first = 0; first < jobs[j].tokens; first += MAX_T) {
            const int n = std::min(MAX_T, jobs[j].tokens - first);
            parts.push_back({&jobs[j], first, n, tokens});
            tokens += size_t(n);
        }
    if (parts.empty()) return;
    in.resize(tokens * H); hidden.resize(tokens * EH);
    float *const xs = in.data(), *const hs = hidden.data();
    const Part* const all = parts.data();
    const int np = int(parts.size());
    for (const Part& p : parts)
        for (int t = 0; t < p.n; ++t) for (int i = 0; i < H; ++i) xs[(p.at + size_t(t)) * H + size_t(i)] = round_bf16(p.job->x[p.first + t][i]);

    share(pool, np * (EH / UP_ROWS), [=](int block) {
        const Part& p = all[block / (EH / UP_ROWS)];
        const gpu::HostJob& j = *p.job;
        const int from = block % (EH / UP_ROWS) * UP_ROWS;
        const float* x[MAX_T];
        for (int t = 0; t < p.n; ++t) x[t] = xs + (p.at + size_t(t)) * H;
        const size_t wb = j.nvfp4 ? H / 2 : H, sb = j.nvfp4 ? H / 16 : H / 32;
        with_count(p.n, [&](auto T) {
            for (int r = from; r < from + UP_ROWS; ++r) {
                float gate[T], up[T];
                const uint8_t *w = j.w13 + size_t(2 * r) * wb, *s = j.w13_scales + size_t(2 * r) * sb;
                if (j.nvfp4) { row_nvfp4<T>(w, s, j.w13_global, x, H, gate); row_nvfp4<T>(w + wb, s + sb, j.w13_global, x, H, up); }
                else { row_mxfp8<T>(w, s, 1.f, x, H, gate); row_mxfp8<T>(w + wb, s + sb, 1.f, x, H, up); }
                for (int t = 0; t < T; ++t) hs[(p.at + size_t(t)) * EH + size_t(r)] = round_bf16(softcapped_swiglu(round_bf16(gate[t]), round_bf16(up[t])));
            }
        });
    });
    share(pool, np * (H / DOWN_ROWS), [=](int block) {
        const Part& p = all[block / (H / DOWN_ROWS)];
        const gpu::HostJob& j = *p.job;
        const int from = block % (H / DOWN_ROWS) * DOWN_ROWS;
        const float* x[MAX_T];
        for (int t = 0; t < p.n; ++t) x[t] = hs + (p.at + size_t(t)) * EH;
        const size_t wb = j.nvfp4 ? EH / 2 : EH, sb = j.nvfp4 ? EH / 16 : EH / 32;
        with_count(p.n, [&](auto T) {
            for (int r = from; r < from + DOWN_ROWS; ++r) {
                float y[T];
                if (j.nvfp4) row_nvfp4<T>(j.w2 + size_t(r) * wb, j.w2_scales + size_t(r) * sb, j.w2_global, x, EH, y);
                else row_mxfp8<T>(j.w2 + size_t(r) * wb, j.w2_scales + size_t(r) * sb, 1.f, x, EH, y);
                for (int t = 0; t < T; ++t) j.out[p.first + t][r] = round_bf16(y[t]);
            }
        });
    });
}

// logits[t] = softcap(W x[t]) for up to 8 tokens
inline void run_head(const uint16_t* W, const float* x, int tokens, float* logits, int vocab, ThreadPool& pool) {
    constexpr int H = 2304, ROWS = 256;
    static thread_local std::vector<float> rounded;
    rounded.resize(size_t(tokens) * H);
    for (size_t i = 0; i < rounded.size(); ++i) rounded[i] = round_bf16(x[i]);
    const float* const in = rounded.data();
    share(pool, (vocab + ROWS - 1) / ROWS, [=](int block) {
        for (int first = 0; first < tokens; first += MAX_T) {
            const int n = std::min(MAX_T, tokens - first);
            const float* xs[MAX_T];
            for (int t = 0; t < n; ++t) xs[t] = in + size_t(first + t) * H;
            with_count(n, [&](auto T) {
                for (int r = block * ROWS; r < std::min(vocab, (block + 1) * ROWS); ++r) {
                    float y[T];
                    row_bf16<T>(W + size_t(r) * H, xs, H, y);
                    for (int t = 0; t < T; ++t) logits[size_t(first + t) * size_t(vocab) + size_t(r)] = 30.f * std::tanh(y[t] / 30.f);
                }
            });
        }
    });
}

} // namespace inkling::host
#endif
