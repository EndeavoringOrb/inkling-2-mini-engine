#pragma once
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <algorithm>
#include <vector>
#include <array>
#include <arm_neon.h>

namespace inkling {
inline float bf16(uint16_t x) { return std::bit_cast<float>(uint32_t(x) << 16); }
inline float decode_e4m3(uint8_t x) {
    const int e = (x >> 3) & 15, m = x & 7;
    float v = e == 0 ? std::ldexp(float(m), -9)
        : e == 15 && m == 7 ? std::numeric_limits<float>::quiet_NaN()
        : std::ldexp(1.0f + float(m) / 8.0f, e - 7);
    return x & 128 ? -v : v;
}
inline const std::array<float, 256>& fp8_e4m3_table() {
    static const std::array<float, 256> values = [] {
        std::array<float, 256> result{};
        for (size_t i = 0; i < result.size(); ++i) result[i] = decode_e4m3(uint8_t(i));
        return result;
    }();
    return values;
}
inline float fp8_e4m3(uint8_t x) {
    return fp8_e4m3_table()[x];
}
inline float fp8_e8m0(uint8_t x) {
    if (x == 255) return std::numeric_limits<float>::quiet_NaN();
    if (x == 0) return 5.8774717541114375e-39f; // 2^-127
    return std::bit_cast<float>(uint32_t(x) << 23);
}
inline float fp4_e2m1(uint8_t x) {
    constexpr float table[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float v = table[x & 7];
    return x & 8 ? -v : v;
}

// ModelOpt packs consecutive elements into the low and high nibble respectively.
// Scales are per contiguous group of 16. The global scale is amax/denominator.
inline float dot_nvfp4(const uint8_t* packed, const uint8_t* scales,
                       float global_scale, const float* x, size_t count) {
    if (count % 16) throw std::invalid_argument("NVFP4 width must be divisible by 16");
    float32x4_t acc = vdupq_n_f32(0.f);
    alignas(16) static constexpr int8_t table_bytes[16] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
    const uint8x16_t table = vreinterpretq_u8_s8(vld1q_s8(table_bytes));
    const uint8x8_t mask15 = vdup_n_u8(15);
    const auto& e4m3 = fp8_e4m3_table();
    for (size_t b = 0; b < count / 16; ++b) {
        const uint8x8_t bytes = vld1_u8(packed + b * 8);
        const uint8x8x2_t pairs = vzip_u8(vand_u8(bytes, mask15), vshr_n_u8(bytes, 4));
        const int8x16_t values = vreinterpretq_s8_u8(vqtbl1q_u8(table, vcombine_u8(pairs.val[0], pairs.val[1])));
        const int16x8_t a = vmovl_s8(vget_low_s8(values)), c = vmovl_s8(vget_high_s8(values));
        const float* inputs = x + b * 16;
        float32x4_t v0 = vmulq_f32(vld1q_f32(inputs), vcvtq_f32_s32(vmovl_s16(vget_low_s16(a))));
        float32x4_t v1 = vmulq_f32(vld1q_f32(inputs + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(a))));
        v0 = vmlaq_f32(v0, vld1q_f32(inputs + 8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(c))));
        v1 = vmlaq_f32(v1, vld1q_f32(inputs + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(c))));
        acc = vmlaq_f32(acc, vaddq_f32(v0, v1), vdupq_n_f32(e4m3[scales[b]]));
    }
    return vaddvq_f32(acc) * (0.5f * global_scale);
}

inline void dot_nvfp4_pair(const uint8_t* p0, const uint8_t* s0,
                           const uint8_t* p1, const uint8_t* s1,
                           float global_scale, const float* x, size_t count,
                           float& out0, float& out1) {
    float32x4_t acc0 = vdupq_n_f32(0.f), acc1 = vdupq_n_f32(0.f);
    alignas(16) static constexpr int8_t table_bytes[16] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
    const uint8x16_t table = vreinterpretq_u8_s8(vld1q_s8(table_bytes));
    const uint8x8_t mask15 = vdup_n_u8(15);
    const auto& e4m3 = fp8_e4m3_table();
    const size_t blocks = count / 16;
    for (size_t b = 0; b < blocks; ++b) {
        const float* inputs = x + b * 16;
        const float32x4_t x0 = vld1q_f32(inputs);
        const float32x4_t x1 = vld1q_f32(inputs + 4);
        const float32x4_t x2 = vld1q_f32(inputs + 8);
        const float32x4_t x3 = vld1q_f32(inputs + 12);

        auto block_vec = [&](const uint8_t* p) -> float32x4_t {
            const uint8x8_t bytes = vld1_u8(p + b * 8);
            const uint8x8x2_t pairs = vzip_u8(vand_u8(bytes, mask15), vshr_n_u8(bytes, 4));
            const int8x16_t values = vreinterpretq_s8_u8(vqtbl1q_u8(table, vcombine_u8(pairs.val[0], pairs.val[1])));
            const int16x8_t a = vmovl_s8(vget_low_s8(values)), c = vmovl_s8(vget_high_s8(values));
            float32x4_t v0 = vmulq_f32(x0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(a))));
            float32x4_t v1 = vmulq_f32(x1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(a))));
            v0 = vmlaq_f32(v0, x2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(c))));
            v1 = vmlaq_f32(v1, x3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(c))));
            return vaddq_f32(v0, v1);
        };
        acc0 = vmlaq_f32(acc0, block_vec(p0), vdupq_n_f32(e4m3[s0[b]]));
        acc1 = vmlaq_f32(acc1, block_vec(p1), vdupq_n_f32(e4m3[s1[b]]));
    }
    const float g = 0.5f * global_scale;
    out0 = vaddvq_f32(acc0) * g;
    out1 = vaddvq_f32(acc1) * g;
}

inline void dot_nvfp4_4rows(const uint8_t* p, const uint8_t* s, size_t row_b, size_t scale_b,
                            float global_scale, const float* x, size_t count, float* out4) {
    float32x4_t acc0 = vdupq_n_f32(0.f), acc1 = vdupq_n_f32(0.f);
    float32x4_t acc2 = vdupq_n_f32(0.f), acc3 = vdupq_n_f32(0.f);
    alignas(16) static constexpr int8_t table_bytes[16] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
    const uint8x16_t table = vreinterpretq_u8_s8(vld1q_s8(table_bytes));
    const uint8x8_t mask15 = vdup_n_u8(15);
    const auto& e4m3 = fp8_e4m3_table();
    const uint8_t* p0 = p; const uint8_t* p1 = p + row_b; const uint8_t* p2 = p1 + row_b; const uint8_t* p3 = p2 + row_b;
    const uint8_t* s0 = s; const uint8_t* s1 = s + scale_b; const uint8_t* s2 = s1 + scale_b; const uint8_t* s3 = s2 + scale_b;
    const size_t blocks = count / 16;
    for (size_t b = 0; b < blocks; ++b) {
        const float* inputs = x + b * 16;
        const float32x4_t x0 = vld1q_f32(inputs);
        const float32x4_t x1 = vld1q_f32(inputs + 4);
        const float32x4_t x2 = vld1q_f32(inputs + 8);
        const float32x4_t x3 = vld1q_f32(inputs + 12);
        auto bv = [&](const uint8_t* pr) -> float32x4_t {
            const uint8x8_t bytes = vld1_u8(pr + b * 8);
            const uint8x8x2_t pairs = vzip_u8(vand_u8(bytes, mask15), vshr_n_u8(bytes, 4));
            const int8x16_t values = vreinterpretq_s8_u8(vqtbl1q_u8(table, vcombine_u8(pairs.val[0], pairs.val[1])));
            const int16x8_t a = vmovl_s8(vget_low_s8(values)), c = vmovl_s8(vget_high_s8(values));
            float32x4_t v0 = vmulq_f32(x0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(a))));
            float32x4_t v1 = vmulq_f32(x1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(a))));
            v0 = vmlaq_f32(v0, x2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(c))));
            v1 = vmlaq_f32(v1, x3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(c))));
            return vaddq_f32(v0, v1);
        };
        acc0 = vmlaq_f32(acc0, bv(p0), vdupq_n_f32(e4m3[s0[b]]));
        acc1 = vmlaq_f32(acc1, bv(p1), vdupq_n_f32(e4m3[s1[b]]));
        acc2 = vmlaq_f32(acc2, bv(p2), vdupq_n_f32(e4m3[s2[b]]));
        acc3 = vmlaq_f32(acc3, bv(p3), vdupq_n_f32(e4m3[s3[b]]));
    }
    const float g = 0.5f * global_scale;
    out4[0] = vaddvq_f32(acc0) * g;
    out4[1] = vaddvq_f32(acc1) * g;
    out4[2] = vaddvq_f32(acc2) * g;
    out4[3] = vaddvq_f32(acc3) * g;
}

inline void convert_f32_to_bf16(const float* src, bfloat16_t* dst, size_t count) {
    size_t c = 0;
    for (; c + 8 <= count; c += 8) {
        vst1q_bf16(dst + c, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(vld1q_f32(src + c)), vld1q_f32(src + c + 4)));
    }
    for (; c < count; ++c) dst[c] = vcvth_bf16_f32(src[c]);
}

// Fast NVFP4 4-row dot product using BF16 vbfdotq_f32.
// xb must be pre-converted to bfloat16_t[count].
inline void dot_nvfp4_4rows_bfdot(const uint8_t* p, const uint8_t* s, size_t row_b, size_t scale_b,
                                  float global_scale, const bfloat16_t* xb, size_t count, float* out4) {
    float32x4_t acc0 = vdupq_n_f32(0.f), acc1 = vdupq_n_f32(0.f);
    float32x4_t acc2 = vdupq_n_f32(0.f), acc3 = vdupq_n_f32(0.f);
    alignas(16) static constexpr uint8_t bf16_hi_bytes[16] = {
        0x00, 0x3F, 0x40, 0x40, 0x40, 0x40, 0x41, 0x41,
        0x00, 0xBF, 0xC0, 0xC0, 0xC0, 0xC0, 0xC1, 0xC1
    };
    alignas(16) static constexpr uint8_t bf16_lo_bytes[16] = {
        0x00, 0x80, 0x00, 0x40, 0x80, 0xC0, 0x00, 0x40,
        0x00, 0x80, 0x00, 0x40, 0x80, 0xC0, 0x00, 0x40
    };
    const uint8x16_t tbl_hi = vld1q_u8(bf16_hi_bytes);
    const uint8x16_t tbl_lo = vld1q_u8(bf16_lo_bytes);
    const uint8x8_t mask15 = vdup_n_u8(15);
    const auto& e4m3 = fp8_e4m3_table();

    const uint8_t* p0 = p; const uint8_t* p1 = p + row_b; const uint8_t* p2 = p1 + row_b; const uint8_t* p3 = p2 + row_b;
    const uint8_t* s0 = s; const uint8_t* s1 = s + scale_b; const uint8_t* s2 = s1 + scale_b; const uint8_t* s3 = s2 + scale_b;
    const size_t blocks = count / 16;
    for (size_t b = 0; b < blocks; ++b) {
        const bfloat16x8_t x_lo = vld1q_bf16(xb + b * 16);
        const bfloat16x8_t x_hi = vld1q_bf16(xb + b * 16 + 8);
        auto eval_row = [&](const uint8_t* pr, uint8_t sc, float32x4_t& acc) {
            const uint8x8_t bytes = vld1_u8(pr + b * 8);
            const uint8x8x2_t pairs = vzip_u8(vand_u8(bytes, mask15), vshr_n_u8(bytes, 4));
            const uint8x16_t idx = vcombine_u8(pairs.val[0], pairs.val[1]);
            const uint8x16_t hi = vqtbl1q_u8(tbl_hi, idx);
            const uint8x16_t lo = vqtbl1q_u8(tbl_lo, idx);
            const bfloat16x8_t w0 = vreinterpretq_bf16_u8(vzip1q_u8(lo, hi));
            const bfloat16x8_t w1 = vreinterpretq_bf16_u8(vzip2q_u8(lo, hi));
            float32x4_t blk = vbfdotq_f32(vdupq_n_f32(0.f), x_lo, w0);
            blk = vbfdotq_f32(blk, x_hi, w1);
            acc = vmlaq_f32(acc, blk, vdupq_n_f32(e4m3[sc]));
        };
        eval_row(p0, s0[b], acc0);
        eval_row(p1, s1[b], acc1);
        eval_row(p2, s2[b], acc2);
        eval_row(p3, s3[b], acc3);
    }
    const float g = 0.5f * global_scale;
    out4[0] = vaddvq_f32(acc0) * g;
    out4[1] = vaddvq_f32(acc1) * g;
    out4[2] = vaddvq_f32(acc2) * g;
    out4[3] = vaddvq_f32(acc3) * g;
}

// Batched NVFP4 4-row x 4-token dot product using BF16 vbfdotq_f32.
// Decodes each weight block once and multiplies against 4 BF16 token vectors.
inline void dot_nvfp4_4rows_4tok_bfdot(const uint8_t* p, const uint8_t* s, size_t row_b, size_t scale_b,
                                       float global_scale, const bfloat16_t* xb0, const bfloat16_t* xb1,
                                       const bfloat16_t* xb2, const bfloat16_t* xb3,
                                       size_t count, float* out4x4) {
    float32x4_t acc[4][4];
    for (int r = 0; r < 4; ++r)
        for (int t = 0; t < 4; ++t)
            acc[r][t] = vdupq_n_f32(0.f);

    alignas(16) static constexpr uint8_t bf16_hi_bytes[16] = {
        0x00, 0x3F, 0x40, 0x40, 0x40, 0x40, 0x41, 0x41,
        0x00, 0xBF, 0xC0, 0xC0, 0xC0, 0xC0, 0xC1, 0xC1
    };
    alignas(16) static constexpr uint8_t bf16_lo_bytes[16] = {
        0x00, 0x80, 0x00, 0x40, 0x80, 0xC0, 0x00, 0x40,
        0x00, 0x80, 0x00, 0x40, 0x80, 0xC0, 0x00, 0x40
    };
    const uint8x16_t tbl_hi = vld1q_u8(bf16_hi_bytes);
    const uint8x16_t tbl_lo = vld1q_u8(bf16_lo_bytes);
    const uint8x8_t mask15 = vdup_n_u8(15);
    const auto& e4m3 = fp8_e4m3_table();

    const uint8_t* pr[4] = {p, p + row_b, p + 2 * row_b, p + 3 * row_b};
    const uint8_t* sr[4] = {s, s + scale_b, s + 2 * scale_b, s + 3 * scale_b};
    const size_t blocks = count / 16;

    for (size_t b = 0; b < blocks; ++b) {
        const size_t off = b * 16;
        const bfloat16x8_t x0_lo = vld1q_bf16(xb0 + off), x0_hi = vld1q_bf16(xb0 + off + 8);
        const bfloat16x8_t x1_lo = vld1q_bf16(xb1 + off), x1_hi = vld1q_bf16(xb1 + off + 8);
        const bfloat16x8_t x2_lo = vld1q_bf16(xb2 + off), x2_hi = vld1q_bf16(xb2 + off + 8);
        const bfloat16x8_t x3_lo = vld1q_bf16(xb3 + off), x3_hi = vld1q_bf16(xb3 + off + 8);

        for (int r = 0; r < 4; ++r) {
            const uint8x8_t bytes = vld1_u8(pr[r] + b * 8);
            const uint8x8x2_t pairs = vzip_u8(vand_u8(bytes, mask15), vshr_n_u8(bytes, 4));
            const uint8x16_t idx = vcombine_u8(pairs.val[0], pairs.val[1]);
            const uint8x16_t hi = vqtbl1q_u8(tbl_hi, idx);
            const uint8x16_t lo = vqtbl1q_u8(tbl_lo, idx);
            const bfloat16x8_t w0 = vreinterpretq_bf16_u8(vzip1q_u8(lo, hi));
            const bfloat16x8_t w1 = vreinterpretq_bf16_u8(vzip2q_u8(lo, hi));
            const float32x4_t sc = vdupq_n_f32(e4m3[sr[r][b]]);

            float32x4_t b0 = vbfdotq_f32(vbfdotq_f32(vdupq_n_f32(0.f), x0_lo, w0), x0_hi, w1);
            float32x4_t b1 = vbfdotq_f32(vbfdotq_f32(vdupq_n_f32(0.f), x1_lo, w0), x1_hi, w1);
            float32x4_t b2 = vbfdotq_f32(vbfdotq_f32(vdupq_n_f32(0.f), x2_lo, w0), x2_hi, w1);
            float32x4_t b3 = vbfdotq_f32(vbfdotq_f32(vdupq_n_f32(0.f), x3_lo, w0), x3_hi, w1);

            acc[r][0] = vmlaq_f32(acc[r][0], b0, sc);
            acc[r][1] = vmlaq_f32(acc[r][1], b1, sc);
            acc[r][2] = vmlaq_f32(acc[r][2], b2, sc);
            acc[r][3] = vmlaq_f32(acc[r][3], b3, sc);
        }
    }
    const float g = 0.5f * global_scale;
    for (int r = 0; r < 4; ++r)
        for (int t = 0; t < 4; ++t)
            out4x4[t * 4 + r] = vaddvq_f32(acc[r][t]) * g;
}

// MXFP8 uses one unsigned exponent-only E8M0 scale for 32 E4M3 values.
inline float dot_mxfp8(const uint8_t* packed, const uint8_t* scales,
                       const float* x, size_t count) {
    if (count % 32) throw std::invalid_argument("MXFP8 width must be divisible by 32");
    float32x4_t sum = vdupq_n_f32(0.f);
    const auto& e4m3 = fp8_e4m3_table();
    for (size_t b = 0; b < count / 32; ++b) {
        const uint8_t* p = packed + b * 32;
        const float* xp = x + b * 32;
        float32x4_t acc0 = vdupq_n_f32(0.f), acc1 = vdupq_n_f32(0.f);
        for (size_t j = 0; j < 32; j += 8) {
            float32x4_t w0 = {e4m3[p[j]], e4m3[p[j + 1]], e4m3[p[j + 2]], e4m3[p[j + 3]]};
            float32x4_t w1 = {e4m3[p[j + 4]], e4m3[p[j + 5]], e4m3[p[j + 6]], e4m3[p[j + 7]]};
            acc0 = vmlaq_f32(acc0, w0, vld1q_f32(xp + j));
            acc1 = vmlaq_f32(acc1, w1, vld1q_f32(xp + j + 4));
        }
        sum = vmlaq_f32(sum, vaddq_f32(acc0, acc1), vdupq_n_f32(fp8_e8m0(scales[b])));
    }
    return vaddvq_f32(sum);
}

inline void dot_mxfp8_pair(const uint8_t* p0, const uint8_t* s0,
                           const uint8_t* p1, const uint8_t* s1,
                           const float* x, size_t count,
                           float& out0, float& out1) {
    float32x4_t sum0 = vdupq_n_f32(0.f), sum1 = vdupq_n_f32(0.f);
    const auto& e4m3 = fp8_e4m3_table();
    for (size_t b = 0; b < count / 32; ++b) {
        const uint8_t* q0 = p0 + b * 32;
        const uint8_t* q1 = p1 + b * 32;
        const float* xp = x + b * 32;
        float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f);
        float32x4_t b0 = vdupq_n_f32(0.f), b1 = vdupq_n_f32(0.f);
        for (size_t j = 0; j < 32; j += 8) {
            float32x4_t x0 = vld1q_f32(xp + j), x1 = vld1q_f32(xp + j + 4);
            float32x4_t w00 = {e4m3[q0[j]], e4m3[q0[j + 1]], e4m3[q0[j + 2]], e4m3[q0[j + 3]]};
            float32x4_t w01 = {e4m3[q0[j + 4]], e4m3[q0[j + 5]], e4m3[q0[j + 6]], e4m3[q0[j + 7]]};
            float32x4_t w10 = {e4m3[q1[j]], e4m3[q1[j + 1]], e4m3[q1[j + 2]], e4m3[q1[j + 3]]};
            float32x4_t w11 = {e4m3[q1[j + 4]], e4m3[q1[j + 5]], e4m3[q1[j + 6]], e4m3[q1[j + 7]]};
            a0 = vmlaq_f32(a0, w00, x0); a1 = vmlaq_f32(a1, w01, x1);
            b0 = vmlaq_f32(b0, w10, x0); b1 = vmlaq_f32(b1, w11, x1);
        }
        sum0 = vmlaq_f32(sum0, vaddq_f32(a0, a1), vdupq_n_f32(fp8_e8m0(s0[b])));
        sum1 = vmlaq_f32(sum1, vaddq_f32(b0, b1), vdupq_n_f32(fp8_e8m0(s1[b])));
    }
    out0 = vaddvq_f32(sum0);
    out1 = vaddvq_f32(sum1);
}

inline void e4m3x16_to_bf16(uint8x16_t bytes, bfloat16x8_t& w0, bfloat16x8_t& w1) {
    alignas(16) static constexpr uint8_t sub_hi_bytes[16] = {
        0x00, 0x3B, 0x3B, 0x3B, 0x3C, 0x3C, 0x3C, 0x3C,
        0, 0, 0, 0, 0, 0, 0, 0
    };
    alignas(16) static constexpr uint8_t sub_lo_bytes[16] = {
        0x00, 0x00, 0x80, 0xC0, 0x00, 0x20, 0x40, 0x60,
        0, 0, 0, 0, 0, 0, 0, 0
    };
    const uint8x16_t tbl_sub_hi = vld1q_u8(sub_hi_bytes);
    const uint8x16_t tbl_sub_lo = vld1q_u8(sub_lo_bytes);
    const uint8x16_t sign = vandq_u8(bytes, vdupq_n_u8(0x80));
    const uint8x16_t mag = vandq_u8(bytes, vdupq_n_u8(0x7F));
    const uint8x16_t is_sub = vcltq_u8(mag, vdupq_n_u8(8));
    const uint8x16_t sub_hi = vqtbl1q_u8(tbl_sub_hi, mag);
    const uint8x16_t sub_lo = vqtbl1q_u8(tbl_sub_lo, mag);
    const uint8x16_t norm_lo = vshlq_n_u8(mag, 4);
    const uint8x16_t norm_hi = vaddq_u8(vshrq_n_u8(mag, 4), vdupq_n_u8(0x3C));
    const uint8x16_t hi = vorrq_u8(sign, vbslq_u8(is_sub, sub_hi, norm_hi));
    const uint8x16_t lo = vbslq_u8(is_sub, sub_lo, norm_lo);
    w0 = vreinterpretq_bf16_u8(vzip1q_u8(lo, hi));
    w1 = vreinterpretq_bf16_u8(vzip2q_u8(lo, hi));
}

inline void dot_mxfp8_4rows_bfdot(const uint8_t* p, const uint8_t* s, size_t row_b, size_t scale_b,
                                  const bfloat16_t* xb, size_t count, float* out4) {
    float32x4_t acc0 = vdupq_n_f32(0.f), acc1 = vdupq_n_f32(0.f);
    float32x4_t acc2 = vdupq_n_f32(0.f), acc3 = vdupq_n_f32(0.f);
    const uint8_t* p0 = p; const uint8_t* p1 = p + row_b; const uint8_t* p2 = p1 + row_b; const uint8_t* p3 = p2 + row_b;
    const uint8_t* s0 = s; const uint8_t* s1 = s + scale_b; const uint8_t* s2 = s1 + scale_b; const uint8_t* s3 = s2 + scale_b;
    const size_t blocks = count / 32;
    for (size_t b = 0; b < blocks; ++b) {
        const size_t off = b * 32;
        const bfloat16x8_t x0 = vld1q_bf16(xb + off),      x1 = vld1q_bf16(xb + off + 8);
        const bfloat16x8_t x2 = vld1q_bf16(xb + off + 16), x3 = vld1q_bf16(xb + off + 24);
        auto eval_row = [&](const uint8_t* pr, uint8_t sc, float32x4_t& acc) {
            bfloat16x8_t w0, w1, w2, w3;
            e4m3x16_to_bf16(vld1q_u8(pr + off), w0, w1);
            e4m3x16_to_bf16(vld1q_u8(pr + off + 16), w2, w3);
            float32x4_t blk = vbfdotq_f32(vbfdotq_f32(vdupq_n_f32(0.f), x0, w0), x1, w1);
            blk = vbfdotq_f32(vbfdotq_f32(blk, x2, w2), x3, w3);
            acc = vmlaq_f32(acc, blk, vdupq_n_f32(fp8_e8m0(sc)));
        };
        eval_row(p0, s0[b], acc0);
        eval_row(p1, s1[b], acc1);
        eval_row(p2, s2[b], acc2);
        eval_row(p3, s3[b], acc3);
    }
    out4[0] = vaddvq_f32(acc0);
    out4[1] = vaddvq_f32(acc1);
    out4[2] = vaddvq_f32(acc2);
    out4[3] = vaddvq_f32(acc3);
}

inline void dot_mxfp8_4rows_4tok_bfdot(const uint8_t* p, const uint8_t* s, size_t row_b, size_t scale_b,
                                       const bfloat16_t* xb0, const bfloat16_t* xb1,
                                       const bfloat16_t* xb2, const bfloat16_t* xb3,
                                       size_t count, float* out4x4) {
    float32x4_t acc[4][4];
    for (int r = 0; r < 4; ++r)
        for (int t = 0; t < 4; ++t)
            acc[r][t] = vdupq_n_f32(0.f);

    const uint8_t* pr[4] = {p, p + row_b, p + 2 * row_b, p + 3 * row_b};
    const uint8_t* sr[4] = {s, s + scale_b, s + 2 * scale_b, s + 3 * scale_b};
    const size_t blocks = count / 32;

    for (size_t b = 0; b < blocks; ++b) {
        const size_t off = b * 32;
        const bfloat16x8_t x0_0 = vld1q_bf16(xb0 + off),      x0_1 = vld1q_bf16(xb0 + off + 8);
        const bfloat16x8_t x0_2 = vld1q_bf16(xb0 + off + 16), x0_3 = vld1q_bf16(xb0 + off + 24);
        const bfloat16x8_t x1_0 = vld1q_bf16(xb1 + off),      x1_1 = vld1q_bf16(xb1 + off + 8);
        const bfloat16x8_t x1_2 = vld1q_bf16(xb1 + off + 16), x1_3 = vld1q_bf16(xb1 + off + 24);
        const bfloat16x8_t x2_0 = vld1q_bf16(xb2 + off),      x2_1 = vld1q_bf16(xb2 + off + 8);
        const bfloat16x8_t x2_2 = vld1q_bf16(xb2 + off + 16), x2_3 = vld1q_bf16(xb2 + off + 24);
        const bfloat16x8_t x3_0 = vld1q_bf16(xb3 + off),      x3_1 = vld1q_bf16(xb3 + off + 8);
        const bfloat16x8_t x3_2 = vld1q_bf16(xb3 + off + 16), x3_3 = vld1q_bf16(xb3 + off + 24);

        for (int r = 0; r < 4; ++r) {
            bfloat16x8_t w0, w1, w2, w3;
            e4m3x16_to_bf16(vld1q_u8(pr[r] + off), w0, w1);
            e4m3x16_to_bf16(vld1q_u8(pr[r] + off + 16), w2, w3);
            const float32x4_t sc = vdupq_n_f32(fp8_e8m0(sr[r][b]));

            float32x4_t b0 = vbfdotq_f32(vbfdotq_f32(vdupq_n_f32(0.f), x0_0, w0), x0_1, w1);
            b0 = vbfdotq_f32(vbfdotq_f32(b0, x0_2, w2), x0_3, w3);
            float32x4_t b1 = vbfdotq_f32(vbfdotq_f32(vdupq_n_f32(0.f), x1_0, w0), x1_1, w1);
            b1 = vbfdotq_f32(vbfdotq_f32(b1, x1_2, w2), x1_3, w3);
            float32x4_t b2 = vbfdotq_f32(vbfdotq_f32(vdupq_n_f32(0.f), x2_0, w0), x2_1, w1);
            b2 = vbfdotq_f32(vbfdotq_f32(b2, x2_2, w2), x2_3, w3);
            float32x4_t b3 = vbfdotq_f32(vbfdotq_f32(vdupq_n_f32(0.f), x3_0, w0), x3_1, w1);
            b3 = vbfdotq_f32(vbfdotq_f32(b3, x3_2, w2), x3_3, w3);

            acc[r][0] = vmlaq_f32(acc[r][0], b0, sc);
            acc[r][1] = vmlaq_f32(acc[r][1], b1, sc);
            acc[r][2] = vmlaq_f32(acc[r][2], b2, sc);
            acc[r][3] = vmlaq_f32(acc[r][3], b3, sc);
        }
    }
    for (int r = 0; r < 4; ++r)
        for (int t = 0; t < 4; ++t)
            out4x4[t * 4 + r] = vaddvq_f32(acc[r][t]);
}

struct Route { size_t expert; float weight; };
// The correction bias affects selection only, not the normalized route weights.
inline std::vector<Route> route_experts(const float* logits, const float* bias,
                                        size_t experts, size_t top_k, float route_scale) {
    if (!top_k || top_k > experts) throw std::invalid_argument("Invalid expert count");
    struct Candidate { size_t expert; float score; float ranking; };
    std::vector<Candidate> candidates; candidates.reserve(experts);
    for (size_t i = 0; i < experts; ++i) {
        const float score = 1.f / (1.f + std::exp(-logits[i]));
        candidates.push_back({i, score, score + bias[i]});
    }
    std::partial_sort(candidates.begin(), candidates.begin() + top_k, candidates.end(),
                      [](const Candidate& a, const Candidate& b) {
                          return a.ranking == b.ranking ? a.expert < b.expert : a.ranking > b.ranking;
                      });
    float sum = 1e-20f;
    for (size_t i = 0; i < top_k; ++i) sum += candidates[i].score;
    std::vector<Route> result; result.reserve(top_k);
    for (size_t i = 0; i < top_k; ++i)
        result.push_back({candidates[i].expert, route_scale * candidates[i].score / sum});
    return result;
}
inline float softcapped_swiglu(float gate, float up) {
    const float t = std::tanh(gate / 4.f);
    // sigmoid(gate) = 1/2 + tanh(gate/4) / (1 + tanh(gate/4)^2).
    // Avoid cancellation in the negative tail, where the sigmoid is tiny.
    const float sigmoid = gate < -4.f ? 1.f / (1.f + std::exp(-gate))
                                      : 0.5f + t / (1.f + t * t);
    return (4.f * t) * sigmoid * (25.f * std::tanh(up / 25.f));
}
} // namespace inkling
