// Experts and the output head on an x86 CPU with AVX2, for the GPU backend: what is not in VRAM is computed where it lies instead of being
// copied over PCIe. Outputs are rounded to BF16 where the GPU does it.
#pragma once
#if defined(__AVX2__) && defined(__FMA__)
#define INKLING_HOST_EXPERTS 1
#include "moe.hpp"
#include "../gpu/backend.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
#include <immintrin.h>

namespace inkling::host {

inline float sum8(__m256 v) noexcept {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}
inline float e4m3_positive(uint8_t x) noexcept { return fp8_e4m3_table()[x]; }

// Decode 8 E4M3 bytes as value / 256 via FP16 (exact exponent remap; NaN code 0x7F -> 0).
#if defined(__F16C__)
inline __m256 e4m3_x8_div256(__m128i b) noexcept {
    const __m128i w = _mm_cvtepi8_epi16(b);
    const __m128i nan_ = _mm_cmpeq_epi16(_mm_and_si128(w, _mm_set1_epi16(0x7F)), _mm_set1_epi16(0x7F));
    const __m128i h = _mm_andnot_si128(nan_, _mm_and_si128(_mm_slli_epi16(w, 7), _mm_set1_epi16(short(0xBFFF))));
    return _mm256_cvtph_ps(h);
}
#else
inline __m256 e4m3_x8_div256(__m128i b) noexcept {
    const __m256i v = _mm256_cvtepu8_epi32(b);
    const __m256i mag = _mm256_slli_epi32(_mm256_and_si256(v, _mm256_set1_epi32(0x7f)), 20);
    const __m256 normal = _mm256_castsi256_ps(_mm256_add_epi32(mag, _mm256_set1_epi32(120 << 23)));
    const __m256 tiny = _mm256_sub_ps(_mm256_castsi256_ps(_mm256_add_epi32(mag, _mm256_set1_epi32(121 << 23))), _mm256_set1_ps(0.015625f));
    const __m256i is_tiny = _mm256_cmpeq_epi32(_mm256_and_si256(v, _mm256_set1_epi32(0x78)), _mm256_setzero_si256());
    const __m256i is_nan = _mm256_cmpeq_epi32(_mm256_and_si256(v, _mm256_set1_epi32(0x7f)), _mm256_set1_epi32(0x7f));
    const __m256 sign = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(v, _mm256_set1_epi32(0x80)), 24));
    __m256 val = _mm256_or_ps(_mm256_blendv_ps(normal, tiny, _mm256_castsi256_ps(is_tiny)), sign);
    val = _mm256_andnot_ps(_mm256_castsi256_ps(is_nan), val);
    return _mm256_mul_ps(val, _mm256_set1_ps(1.0f / 256.0f));
}
#endif

// NVFP4 activations quantized to int16 with one scale per 8 values (error <= 2^-16 of local max).
// Phases [4k + ph] are grouped in blocks of 16 so pshufb + pmaddwd needs no sign extension.
// Weight values sit in the high byte of each 16-bit lane (2 * E2M1 * 256, max magnitude 3072);
// 8 products of 3072 * 32767 fit well inside signed 32-bit.
struct alignas(32) Sf4Input {
    int16_t q[2304];
    float s[2304 / 8];
};

inline void prepare_nvfp4(const float* x, int cols, Sf4Input& o) noexcept {
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    for (int g = 0; g < cols / 64; ++g) {
        alignas(32) int32_t t[64];
        for (int k = 0; k < 8; ++k) {
            const __m256 v = _mm256_loadu_ps(x + g * 64 + k * 8);
            const __m256 a = _mm256_and_ps(v, absm);
            __m128 m = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
            m = _mm_max_ps(m, _mm_movehl_ps(m, m));
            m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
            const float mx = _mm_cvtss_f32(m);
            const bool ok = mx > 1e-30f;
            o.s[g * 8 + k] = ok ? mx * (1.0f / (32767.0f * 512.0f)) : 0.0f;
            _mm256_store_si256(reinterpret_cast<__m256i*>(t + k * 8),
                               _mm256_cvtps_epi32(_mm256_mul_ps(v, _mm256_set1_ps(ok ? 32767.0f / mx : 0.0f))));
        }
        int16_t* q = o.q + g * 64;
        for (int k = 0; k < 16; ++k)
            for (int ph = 0; ph < 4; ++ph) q[ph * 16 + k] = int16_t(t[4 * k + ph]);
    }
}

template <int T>
inline void row_nvfp4(const uint8_t* w, const uint8_t* sc, float global, const Sf4Input* const* xs, int cols, float* out) noexcept {
    const __m256i lut = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
                                         0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m256i mask = _mm256_set1_epi16(0x0F00);
    const __m256i idx0 = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
    const __m256i idx1 = _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7);
    __m256 acc[T][2];
    for (int t = 0; t < T; ++t) acc[t][0] = acc[t][1] = _mm256_setzero_ps();
    for (int g = 0; g < cols / 64; g += 2) {
        const __m256 s8 = e4m3_x8_div256(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc + g * 4)));
        for (int h = 0; h < 2; ++h) {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + (g + h) * 32));
            const __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_slli_epi16(raw, 8), mask));
            const __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_slli_epi16(raw, 4), mask));
            const __m256i w2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(raw, mask));
            const __m256i w3 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask));
            const __m256 ws = _mm256_permutevar8x32_ps(s8, h ? idx1 : idx0);
            for (int t = 0; t < T; ++t) {
                const __m256i* q = reinterpret_cast<const __m256i*>(xs[t]->q + (g + h) * 64);
                const __m256i a = _mm256_add_epi32(_mm256_madd_epi16(w0, q[0]), _mm256_madd_epi16(w1, q[1]));
                const __m256i b = _mm256_add_epi32(_mm256_madd_epi16(w2, q[2]), _mm256_madd_epi16(w3, q[3]));
                const __m256 f = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(a, b)), _mm256_load_ps(xs[t]->s + (g + h) * 8));
                acc[t][h] = _mm256_fmadd_ps(f, ws, acc[t][h]);
            }
        }
    }
    for (int t = 0; t < T; ++t) out[t] = sum8(_mm256_add_ps(acc[t][0], acc[t][1])) * 256.0f * global;
}

template <int T>
inline void row_mxfp8(const uint8_t* w, const uint8_t* sc, float, const float* const* x, int cols, float* out) noexcept {
    __m256 vsum[T];
    for (int t = 0; t < T; ++t) vsum[t] = _mm256_setzero_ps();
    const __m256 k256 = _mm256_set1_ps(256.0f);
    for (int b = 0; b < cols / 32; ++b) {
        __m256 acc[T];
        for (int t = 0; t < T; ++t) acc[t] = _mm256_setzero_ps();
        for (int k = 0; k < 32; k += 8) {
            const __m256 wf = _mm256_mul_ps(e4m3_x8_div256(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + b * 32 + k))), k256);
            for (int t = 0; t < T; ++t) acc[t] = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x[t] + b * 32 + k), acc[t]);
        }
        const __m256 vs = _mm256_set1_ps(fp8_e8m0(sc[b]));
        for (int t = 0; t < T; ++t) vsum[t] = _mm256_fmadd_ps(acc[t], vs, vsum[t]);
    }
    for (int t = 0; t < T; ++t) out[t] = sum8(vsum[t]);
}

template <int T>
inline void row_bf16(const uint16_t* w, const float* const* x, int cols, float* out) noexcept {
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

inline __m256 round_bf16_ps(__m256 x) noexcept {
    const __m256i b = _mm256_castps_si256(x);
    const __m256i nan_ = _mm256_cmpgt_epi32(_mm256_and_si256(b, _mm256_set1_epi32(0x7fffffff)), _mm256_set1_epi32(0x7f800000));
    const __m256i add = _mm256_add_epi32(_mm256_set1_epi32(0x7fff), _mm256_and_si256(_mm256_srli_epi32(b, 16), _mm256_set1_epi32(1)));
    const __m256i r = _mm256_and_si256(_mm256_add_epi32(b, add), _mm256_set1_epi32(int(0xffff0000u)));
    const __m256i rn = _mm256_and_si256(_mm256_or_si256(b, _mm256_set1_epi32(0x00400000)), _mm256_set1_epi32(int(0xffff0000u)));
    return _mm256_castsi256_ps(_mm256_blendv_epi8(r, rn, nan_));
}

inline __m256 exp_ps(__m256 x) noexcept {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0f)), _mm256_set1_ps(88.0f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(5.0000001201e-1f));
    const __m256 r2 = _mm256_mul_ps(r, r);
    y = _mm256_add_ps(_mm256_fmadd_ps(y, r2, r), _mm256_set1_ps(1.0f));
    return _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23)));
}

inline __m256 tanh_ps(__m256 x) noexcept {
    const __m256 signm = _mm256_set1_ps(-0.0f);
    const __m256 a = _mm256_andnot_ps(signm, x), one = _mm256_set1_ps(1.0f);
    const __m256 z = _mm256_mul_ps(x, x);
    __m256 p = _mm256_set1_ps(-5.70498872745e-3f);
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(2.06390887954e-2f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-5.37397155531e-2f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(1.33314422036e-1f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-3.33332819422e-1f));
    const __m256 small_ = _mm256_fmadd_ps(_mm256_mul_ps(p, z), x, x);
    const __m256 e = exp_ps(_mm256_add_ps(a, a));
    const __m256 big = _mm256_or_ps(_mm256_sub_ps(one, _mm256_div_ps(_mm256_set1_ps(2.0f), _mm256_add_ps(e, one))), _mm256_and_ps(signm, x));
    return _mm256_blendv_ps(big, small_, _mm256_cmp_ps(a, _mm256_set1_ps(0.625f), _CMP_LT_OQ));
}

inline __m256 softcapped_swiglu_ps(__m256 g, __m256 u) noexcept {
    const __m256 one = _mm256_set1_ps(1.0f), vb = _mm256_set1_ps(4.0f), vl = _mm256_set1_ps(25.0f);
    const __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, exp_ps(_mm256_xor_ps(g, _mm256_set1_ps(-0.0f)))));
    const __m256 a = _mm256_mul_ps(_mm256_mul_ps(vb, tanh_ps(_mm256_mul_ps(g, _mm256_set1_ps(0.25f)))), sig);
    return round_bf16_ps(_mm256_mul_ps(a, _mm256_mul_ps(vl, tanh_ps(_mm256_mul_ps(u, _mm256_set1_ps(0.04f))))));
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

// Threads take blocks from a shared counter, so slow cores hold nobody up.
template <class F> inline void share(ThreadPool& pool, int blocks, F&& f) {
    std::atomic<int> next{0};
    pool.parallel_for(0, std::min(pool.size(), blocks), [&](int begin, int end) {
        for (int i = begin; i < end; ++i)
            for (int b; (b = next.fetch_add(1, std::memory_order_relaxed)) < blocks;) f(b);
    });
}

// One expert for up to MAX_T tokens on the calling thread. x: rounded to BF16, q: the same from prepare_nvfp4 (NVFP4 only).
template <class Job> inline void run_expert_tokens(const Job& j, const float* const* x, const Sf4Input* const* q, int n, float* const* out) noexcept {
    constexpr int H = 2304, EH = 1152;
    alignas(32) float act[MAX_T][EH];
    alignas(32) Sf4Input aq[MAX_T];
    const size_t wb_up = j.nvfp4 ? H / 2 : H, sb_up = j.nvfp4 ? H / 16 : H / 32;
    const size_t wb_dn = j.nvfp4 ? EH / 2 : EH, sb_dn = j.nvfp4 ? EH / 16 : EH / 32;
    with_count(n, [&](auto T) {
        for (int r = 0; r < EH; r += 8) {
            alignas(32) float g[T][8], u[T][8];
            for (int k = 0; k < 8; ++k) {
                const uint8_t* w = j.w13 + size_t(2 * (r + k)) * wb_up;
                const uint8_t* s = j.w13_scales + size_t(2 * (r + k)) * sb_up;
                float go[T], uo[T];
                if (j.nvfp4) {
                    row_nvfp4<T>(w, s, j.w13_global, q, H, go);
                    row_nvfp4<T>(w + wb_up, s + sb_up, j.w13_global, q, H, uo);
                } else {
                    row_mxfp8<T>(w, s, 1.f, x, H, go);
                    row_mxfp8<T>(w + wb_up, s + sb_up, 1.f, x, H, uo);
                }
                for (int t = 0; t < T; ++t) { g[t][k] = go[t]; u[t][k] = uo[t]; }
            }
            for (int t = 0; t < T; ++t)
                _mm256_store_ps(act[t] + r, softcapped_swiglu_ps(round_bf16_ps(_mm256_load_ps(g[t])), round_bf16_ps(_mm256_load_ps(u[t]))));
        }
        const float* ap[T];
        const Sf4Input* aqp[T];
        for (int t = 0; t < T; ++t) {
            ap[t] = act[t];
            if (j.nvfp4) { prepare_nvfp4(act[t], EH, aq[t]); aqp[t] = &aq[t]; }
        }
        for (int r = 0; r < H; ++r) {
            float y[T];
            if (j.nvfp4) row_nvfp4<T>(j.w2 + size_t(r) * wb_dn, j.w2_scales + size_t(r) * sb_dn, j.w2_global, aqp, EH, y);
            else row_mxfp8<T>(j.w2 + size_t(r) * wb_dn, j.w2_scales + size_t(r) * sb_dn, 1.f, ap, EH, y);
            for (int t = 0; t < T; ++t) out[t][r] = round_bf16(y[t]);
        }
    });
}

// Every job is one expert with the inputs of one or more tokens (rounded to BF16 here). Jobs may have any size.
inline void run_experts(const gpu::HostJob* jobs, int count, ThreadPool& pool) {
    constexpr int H = 2304, EH = 1152, UP_ROWS = 96, DOWN_ROWS = 192;
    struct Part { const gpu::HostJob* job; int first, n; size_t at; };
    static thread_local std::vector<Part> parts;
    static thread_local std::vector<float> in, hidden;
    static thread_local std::vector<Sf4Input> qin, qhidden;
    parts.clear();
    size_t tokens = 0;
    for (int j = 0; j < count; ++j)
        for (int first = 0; first < jobs[j].tokens; first += MAX_T) {
            const int n = std::min(MAX_T, jobs[j].tokens - first);
            parts.push_back({&jobs[j], first, n, tokens});
            tokens += size_t(n);
        }
    if (parts.empty()) return;
    const bool any_nv = std::any_of(jobs, jobs + count, [](const gpu::HostJob& j) { return j.nvfp4; });
    in.resize(tokens * H);
    if (any_nv) qin.resize(tokens);
    float* const xs = in.data();
    Sf4Input* const qs = qin.data();
    const Part* const all = parts.data();
    const int np = int(parts.size());
    for (const Part& p : parts)
        for (int t = 0; t < p.n; ++t) {
            float* dst = xs + (p.at + size_t(t)) * H;
            for (int i = 0; i < H; ++i) dst[i] = round_bf16(p.job->x[p.first + t][i]);
            if (p.job->nvfp4) prepare_nvfp4(dst, H, qs[p.at + size_t(t)]);
        }

    // One barrier when each thread gets at least one full expert: keeps hidden[EH] hot in L1.
    if (np >= pool.size()) {
        share(pool, np, [=](int idx) {
            const Part& p = all[idx];
            const gpu::HostJob& j = *p.job;
            const float* x[MAX_T];
            const Sf4Input* q[MAX_T];
            for (int t = 0; t < p.n; ++t) {
                x[t] = xs + (p.at + size_t(t)) * H;
                q[t] = qs + (p.at + size_t(t));
            }
            run_expert_tokens(j, x, q, p.n, j.out + p.first);
        });
        return;
    }

    hidden.resize(tokens * EH);
    if (any_nv) qhidden.resize(tokens);
    float* const hs = hidden.data();
    Sf4Input* const qhs = qhidden.data();
    share(pool, np * (EH / UP_ROWS), [=](int block) {
        const Part& p = all[block / (EH / UP_ROWS)];
        const gpu::HostJob& j = *p.job;
        const int from = block % (EH / UP_ROWS) * UP_ROWS;
        const float* x[MAX_T];
        const Sf4Input* q[MAX_T];
        for (int t = 0; t < p.n; ++t) { x[t] = xs + (p.at + size_t(t)) * H; q[t] = qs + (p.at + size_t(t)); }
        const size_t wb = j.nvfp4 ? H / 2 : H, sb = j.nvfp4 ? H / 16 : H / 32;
        with_count(p.n, [&](auto T) {
            for (int r = from; r < from + UP_ROWS; r += 8) {
                alignas(32) float g[T][8], u[T][8];
                for (int k = 0; k < 8; ++k) {
                    const uint8_t* w = j.w13 + size_t(2 * (r + k)) * wb;
                    const uint8_t* s = j.w13_scales + size_t(2 * (r + k)) * sb;
                    float go[T], uo[T];
                    if (j.nvfp4) { row_nvfp4<T>(w, s, j.w13_global, q, H, go); row_nvfp4<T>(w + wb, s + sb, j.w13_global, q, H, uo); }
                    else { row_mxfp8<T>(w, s, 1.f, x, H, go); row_mxfp8<T>(w + wb, s + sb, 1.f, x, H, uo); }
                    for (int t = 0; t < T; ++t) { g[t][k] = go[t]; u[t][k] = uo[t]; }
                }
                for (int t = 0; t < T; ++t)
                    _mm256_storeu_ps(hs + (p.at + size_t(t)) * EH + r, softcapped_swiglu_ps(round_bf16_ps(_mm256_load_ps(g[t])), round_bf16_ps(_mm256_load_ps(u[t]))));
            }
        });
    });
    if (any_nv)
        for (const Part& p : parts)
            if (p.job->nvfp4)
                for (int t = 0; t < p.n; ++t) prepare_nvfp4(hs + (p.at + size_t(t)) * EH, EH, qhs[p.at + size_t(t)]);
    share(pool, np * (H / DOWN_ROWS), [=](int block) {
        const Part& p = all[block / (H / DOWN_ROWS)];
        const gpu::HostJob& j = *p.job;
        const int from = block % (H / DOWN_ROWS) * DOWN_ROWS;
        const float* x[MAX_T];
        const Sf4Input* q[MAX_T];
        for (int t = 0; t < p.n; ++t) { x[t] = hs + (p.at + size_t(t)) * EH; q[t] = qhs + (p.at + size_t(t)); }
        const size_t wb = j.nvfp4 ? EH / 2 : EH, sb = j.nvfp4 ? EH / 16 : EH / 32;
        with_count(p.n, [&](auto T) {
            for (int r = from; r < from + DOWN_ROWS; ++r) {
                float y[T];
                if (j.nvfp4) row_nvfp4<T>(j.w2 + size_t(r) * wb, j.w2_scales + size_t(r) * sb, j.w2_global, q, EH, y);
                else row_mxfp8<T>(j.w2 + size_t(r) * wb, j.w2_scales + size_t(r) * sb, 1.f, x, EH, y);
                for (int t = 0; t < T; ++t) j.out[p.first + t][r] = round_bf16(y[t]);
            }
        });
    });
}

// -------- experts with many tokens: float products in blocks of 6 rows, DEPTH columns and 16 tokens

constexpr int DEPTH = 288, PANEL = 16;

// Decodes DEPTH weights of one row. `from`: first column.
inline void decode_nvfp4(const uint8_t* w, const uint8_t* sc, int from, float* out) noexcept {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12), low = _mm_set1_epi8(15);
    w += from / 2; sc += from / 16;
    for (int g = 0; g < DEPTH / 16; ++g) {
        const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + g * 8));
        const __m128i v = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_unpacklo_epi8(raw, _mm_srli_epi16(raw, 4)), low));
        const __m256 s = _mm256_set1_ps(fp8_e4m3(sc[g]) * 0.5f);
        _mm256_storeu_ps(out + g * 16, _mm256_mul_ps(s, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v))));
        _mm256_storeu_ps(out + g * 16 + 8, _mm256_mul_ps(s, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v, 8)))));
    }
}
inline void decode_mxfp8(const uint8_t* w, const uint8_t* sc, int from, float* out) noexcept {
    w += from; sc += from / 32;
    for (int g = 0; g < DEPTH / 32; ++g) {
        const __m256 s = _mm256_set1_ps(fp8_e8m0(sc[g]) * 256.0f);
        for (int k = 0; k < 32; k += 8)
            _mm256_storeu_ps(out + g * 32 + k, _mm256_mul_ps(s, e4m3_x8_div256(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + g * 32 + k)))));
    }
}

// sum[6][16] += w[6][DEPTH] * x[DEPTH][16]
inline void product_6x16(const float* w, const float* x, float* sum) noexcept {
    __m256 a[6][2];
    for (int r = 0; r < 6; ++r) { a[r][0] = _mm256_load_ps(sum + r * 16); a[r][1] = _mm256_load_ps(sum + r * 16 + 8); }
    for (int k = 0; k < DEPTH; ++k) {
        const __m256 x0 = _mm256_load_ps(x + k * 16), x1 = _mm256_load_ps(x + k * 16 + 8);
#pragma GCC unroll 6
        for (int r = 0; r < 6; ++r) {
            const __m256 v = _mm256_broadcast_ss(w + r * DEPTH + k);
            a[r][0] = _mm256_fmadd_ps(v, x0, a[r][0]);
            a[r][1] = _mm256_fmadd_ps(v, x1, a[r][1]);
        }
    }
    for (int r = 0; r < 6; ++r) { _mm256_store_ps(sum + r * 16, a[r][0]); _mm256_store_ps(sum + r * 16 + 8, a[r][1]); }
}
// The same for up to 8 tokens
inline void product_6x8(const float* w, const float* x, float* sum) noexcept {
    __m256 a[6];
    for (int r = 0; r < 6; ++r) a[r] = _mm256_load_ps(sum + r * 16);
    for (int k = 0; k < DEPTH; ++k) {
        const __m256 x0 = _mm256_load_ps(x + k * 16);
#pragma GCC unroll 6
        for (int r = 0; r < 6; ++r) a[r] = _mm256_fmadd_ps(_mm256_broadcast_ss(w + r * DEPTH + k), x0, a[r]);
    }
    for (int r = 0; r < 6; ++r) _mm256_store_ps(sum + r * 16, a[r]);
}

inline void transpose8(const float* const* in, float* out, int stride) noexcept { // out[i * stride + t] = in[t][i] for 8 x 8
    __m256 r[8], t[8];
    for (int i = 0; i < 8; ++i) r[i] = _mm256_loadu_ps(in[i]);
    for (int i = 0; i < 4; ++i) { t[2 * i] = _mm256_unpacklo_ps(r[2 * i], r[2 * i + 1]); t[2 * i + 1] = _mm256_unpackhi_ps(r[2 * i], r[2 * i + 1]); }
    for (int i = 0; i < 2; ++i) {
        r[4 * i] = _mm256_shuffle_ps(t[4 * i], t[4 * i + 2], 0x44); r[4 * i + 1] = _mm256_shuffle_ps(t[4 * i], t[4 * i + 2], 0xEE);
        r[4 * i + 2] = _mm256_shuffle_ps(t[4 * i + 1], t[4 * i + 3], 0x44); r[4 * i + 3] = _mm256_shuffle_ps(t[4 * i + 1], t[4 * i + 3], 0xEE);
    }
    for (int i = 0; i < 4; ++i) {
        _mm256_storeu_ps(out + i * stride, _mm256_permute2f128_ps(r[i], r[i + 4], 0x20));
        _mm256_storeu_ps(out + (i + 4) * stride, _mm256_permute2f128_ps(r[i], r[i + 4], 0x31));
    }
}

// y[panel][rows][16] = W[rows, cols] * x[panel][cols][16] for `tokens` tokens. rows: a multiple of 6, cols: a multiple of DEPTH.
inline void multiply(bool nv, const uint8_t* w, const uint8_t* sc, int rows, int cols, const float* x, int tokens, float* y) noexcept {
    const size_t wb = size_t(nv ? cols / 2 : cols), sb = size_t(nv ? cols / 16 : cols / 32);
    const int panels = (tokens + PANEL - 1) / PANEL;
    std::fill(y, y + size_t(panels) * size_t(rows) * PANEL, 0.f);
    alignas(32) float block[6 * DEPTH];
    for (int c = 0; c < cols; c += DEPTH)
        for (int r = 0; r < rows; r += 6) {
            for (int i = 0; i < 6; ++i) {
                const uint8_t *wr = w + size_t(r + i) * wb, *sr = sc + size_t(r + i) * sb;
                _mm_prefetch(reinterpret_cast<const char*>(wr + 6 * wb + (nv ? c / 2 : c)), _MM_HINT_T0);
                if (nv) decode_nvfp4(wr, sr, c, block + i * DEPTH); else decode_mxfp8(wr, sr, c, block + i * DEPTH);
            }
            for (int p = 0; p < panels; ++p) {
                const float* xp = x + (size_t(p) * size_t(cols) + size_t(c)) * PANEL;
                float* yp = y + (size_t(p) * size_t(rows) + size_t(r)) * PANEL;
                if (tokens - p * PANEL > 8) product_6x16(block, xp, yp); else product_6x8(block, xp, yp);
            }
        }
}

struct alignas(32) Line { float f[8]; };

// One expert for all tokens of a job on the calling thread. x: [H] each, rounded to BF16 here. out16: BF16, [tokens, H].
inline void run_expert_batch(const gpu::HostBatch& j) {
    constexpr int H = 2304, EH = 1152;
    if (j.tokens <= (j.nvfp4 ? 12 : 8)) { // row by row is faster
        alignas(32) float x[MAX_T][H], y[MAX_T][H];
        alignas(32) Sf4Input q[MAX_T];
        const float* xs[MAX_T]; const Sf4Input* qs[MAX_T]; float* ys[MAX_T];
        for (int t = 0; t < MAX_T; ++t) { xs[t] = x[t]; qs[t] = &q[t]; ys[t] = y[t]; }
        for (int first = 0; first < j.tokens; first += MAX_T) {
            const int n = std::min(MAX_T, j.tokens - first);
            for (int t = 0; t < n; ++t) {
                const float* from = j.x + size_t(j.entries[first + t] / 8) * H;
                for (int i = 0; i < H; i += 8) _mm256_store_ps(x[t] + i, round_bf16_ps(_mm256_loadu_ps(from + i)));
                if (j.nvfp4) prepare_nvfp4(x[t], H, q[t]);
            }
            run_expert_tokens(j, xs, qs, n, ys);
            for (int t = 0; t < n; ++t)
                for (int i = 0; i < H; ++i) j.out[size_t(first + t) * H + size_t(i)] = uint16_t(std::bit_cast<uint32_t>(y[t][i]) >> 16);
        }
        return;
    }
    static thread_local std::vector<Line> buffer;
    const size_t panels = size_t(j.tokens + PANEL - 1) / PANEL;
    if (buffer.size() < panels * (H + H + EH) * PANEL / 8) buffer.resize(panels * (H + H + EH) * PANEL / 8);
    float *x = buffer.data()->f, *y = x + panels * H * PANEL, *act = y + panels * H * PANEL;
    alignas(32) static const float zeros[H] = {};
    for (size_t p = 0; p < panels; ++p)
        for (int half = 0; half < 2; ++half) {
            const float* in[8];
            for (int t = 0; t < 8; ++t) {
                const int at = int(p) * PANEL + half * 8 + t;
                in[t] = at < j.tokens ? j.x + size_t(j.entries[at] / 8) * H : zeros;
            }
            float* to = x + p * H * PANEL + half * 8;
            for (int i = 0; i < H; i += 8) {
                const float* row[8];
                for (int t = 0; t < 8; ++t) row[t] = in[t] + i;
                transpose8(row, to + i * PANEL, PANEL);
                for (int k = 0; k < 8; ++k) _mm256_store_ps(to + (i + k) * PANEL, round_bf16_ps(_mm256_load_ps(to + (i + k) * PANEL)));
            }
        }
    multiply(j.nvfp4, j.w13, j.w13_scales, H, H, x, j.tokens, y);
    const __m256 up = _mm256_set1_ps(j.w13_global), down = _mm256_set1_ps(j.w2_global);
    for (size_t p = 0; p < panels; ++p)
        for (size_t r = 0; r < EH; ++r)
            for (size_t k = 0; k < PANEL; k += 8) {
                const float* v = y + (p * H + 2 * r) * PANEL + k;
                _mm256_store_ps(act + (p * EH + r) * PANEL + k, softcapped_swiglu_ps(round_bf16_ps(_mm256_mul_ps(_mm256_load_ps(v), up)),
                                                                                    round_bf16_ps(_mm256_mul_ps(_mm256_load_ps(v + PANEL), up))));
            }
    multiply(j.nvfp4, j.w2, j.w2_scales, H, EH, act, j.tokens, y);
    for (int t = 0; t < j.tokens; t += 8) {
        const float* yp = y + size_t(t / PANEL) * H * PANEL + t % PANEL;
        const int n = std::min(8, j.tokens - t);
        for (int i = 0; i < H; i += 8) {
            alignas(32) float rows[64];
            const float* col[8];
            for (int k = 0; k < 8; ++k) col[k] = yp + (i + k) * PANEL;
            transpose8(col, rows, 8);
            for (int k = 0; k < n; ++k) {
                const __m256i v = _mm256_srli_epi32(_mm256_castps_si256(round_bf16_ps(_mm256_mul_ps(_mm256_load_ps(rows + k * 8), down))), 16);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(j.out + size_t(t + k) * H + i), _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)));
            }
        }
    }
}

// Jobs are taken in order, so the longest should come first.
inline void run_batches(const gpu::HostBatch* jobs, int count, ThreadPool& pool) {
    share(pool, count, [=](int i) { run_expert_batch(jobs[i]); });
}

// logits[t] = softcap(W x[t]) for up to 8 tokens
inline void run_head(const uint16_t* W, const float* x, int tokens, float* logits, int vocab, ThreadPool& pool) {
    constexpr int H = 2304, ROWS = 64;
    static thread_local std::vector<float> rounded;
    rounded.resize(size_t(tokens) * H);
    for (size_t i = 0; i < rounded.size(); ++i) rounded[i] = round_bf16(x[i]);
    const float* const in = rounded.data();
    share(pool, (vocab + ROWS - 1) / ROWS, [=](int block) {
        const int r0 = block * ROWS, r1 = std::min(vocab, r0 + ROWS);
        for (int first = 0; first < tokens; first += MAX_T) {
            const int n = std::min(MAX_T, tokens - first);
            const float* xs[MAX_T];
            for (int t = 0; t < n; ++t) xs[t] = in + size_t(first + t) * H;
            with_count(n, [&](auto T) {
                for (int r = r0; r < r1; ++r) {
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
