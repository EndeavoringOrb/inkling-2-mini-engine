// Experts and the output head on an x86 CPU with AVX2, for the GPU backend: what is not in VRAM is computed where it lies instead of being
// copied over PCIe. Outputs are rounded to BF16 where the GPU does it.
#pragma once
#if defined(__AVX2__) && defined(__FMA__)
#define INKLING_HOST_EXPERTS 1
#include "moe.hpp"
#include "../gpu/backend.hpp"
#include <algorithm>
#include <atomic>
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
            alignas(32) float act[MAX_T][EH];
            alignas(32) Sf4Input aq[MAX_T];
            const size_t wb_up = j.nvfp4 ? H / 2 : H, sb_up = j.nvfp4 ? H / 16 : H / 32;
            const size_t wb_dn = j.nvfp4 ? EH / 2 : EH, sb_dn = j.nvfp4 ? EH / 16 : EH / 32;
            with_count(p.n, [&](auto T) {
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
                    for (int t = 0; t < T; ++t) j.out[p.first + t][r] = round_bf16(y[t]);
                }
            });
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
