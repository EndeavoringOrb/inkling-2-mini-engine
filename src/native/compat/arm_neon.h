// The NEON intrinsics used by src/native, written with SSE4.1/FMA so the CPU engine also builds on x86-64.
// It is the reference the GPU backend is checked against; it is not tuned for speed.
// Found instead of the compiler's own header only when this folder is on the include path (tools/build_linux.sh).
#pragma once
#include <immintrin.h>
#include <cstdint>
#include <cstring>

typedef __m128 float32x4_t;
typedef __m128i int8x16_t, uint8x16_t, int16x8_t, uint16x8_t, int32x4_t, uint32x4_t, bfloat16x8_t;
struct neon64 { uint64_t v; };
typedef neon64 int8x8_t, uint8x8_t, int16x4_t, uint16x4_t;
struct uint8x8x2_t { uint8x8_t val[2]; };
struct bfloat16_t { uint16_t v; };

#define NEON_FN static inline __attribute__((always_inline, unused))
NEON_FN __m128i neon_q(neon64 a) { return _mm_cvtsi64_si128((long long)a.v); }
NEON_FN neon64 neon_d(__m128i a) { return {(uint64_t)_mm_cvtsi128_si64(a)}; }

NEON_FN float32x4_t vdupq_n_f32(float x) { return _mm_set1_ps(x); }
NEON_FN float32x4_t vld1q_f32(const float* p) { return _mm_loadu_ps(p); }
NEON_FN void vst1q_f32(float* p, float32x4_t v) { _mm_storeu_ps(p, v); }
NEON_FN float32x4_t vaddq_f32(float32x4_t a, float32x4_t b) { return _mm_add_ps(a, b); }
NEON_FN float32x4_t vsubq_f32(float32x4_t a, float32x4_t b) { return _mm_sub_ps(a, b); }
NEON_FN float32x4_t vmulq_f32(float32x4_t a, float32x4_t b) { return _mm_mul_ps(a, b); }
NEON_FN float32x4_t vmlaq_f32(float32x4_t a, float32x4_t b, float32x4_t c) { return _mm_fmadd_ps(b, c, a); }
NEON_FN float vaddvq_f32(float32x4_t v) {
    __m128 s = _mm_add_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}
NEON_FN float32x4_t vcvtq_f32_s32(int32x4_t a) { return _mm_cvtepi32_ps(a); }
NEON_FN float32x4_t vreinterpretq_f32_u32(uint32x4_t a) { return _mm_castsi128_ps(a); }

NEON_FN uint8x16_t vld1q_u8(const uint8_t* p) { return _mm_loadu_si128((const __m128i*)p); }
NEON_FN int8x16_t vld1q_s8(const int8_t* p) { return _mm_loadu_si128((const __m128i*)p); }
NEON_FN uint16x8_t vld1q_u16(const uint16_t* p) { return _mm_loadu_si128((const __m128i*)p); }
NEON_FN bfloat16x8_t vld1q_bf16(const bfloat16_t* p) { return _mm_loadu_si128((const __m128i*)p); }
NEON_FN void vst1q_bf16(bfloat16_t* p, bfloat16x8_t v) { _mm_storeu_si128((__m128i*)p, v); }
NEON_FN uint8x8_t vld1_u8(const uint8_t* p) { neon64 r; std::memcpy(&r, p, 8); return r; }
NEON_FN uint16x4_t vld1_u16(const uint16_t* p) { neon64 r; std::memcpy(&r, p, 8); return r; }
NEON_FN uint8x8_t vdup_n_u8(uint8_t x) { return {x * 0x0101010101010101ULL}; }
NEON_FN uint8x16_t vdupq_n_u8(uint8_t x) { return _mm_set1_epi8((char)x); }
NEON_FN uint8x8_t vand_u8(uint8x8_t a, uint8x8_t b) { return {a.v & b.v}; }
NEON_FN uint8x16_t vandq_u8(uint8x16_t a, uint8x16_t b) { return _mm_and_si128(a, b); }
NEON_FN uint8x16_t vorrq_u8(uint8x16_t a, uint8x16_t b) { return _mm_or_si128(a, b); }
NEON_FN uint8x16_t vaddq_u8(uint8x16_t a, uint8x16_t b) { return _mm_add_epi8(a, b); }
NEON_FN uint8x16_t vbslq_u8(uint8x16_t m, uint8x16_t a, uint8x16_t b) { return _mm_or_si128(_mm_and_si128(m, a), _mm_andnot_si128(m, b)); }
NEON_FN uint8x16_t vcltq_u8(uint8x16_t a, uint8x16_t b) { return _mm_andnot_si128(_mm_cmpeq_epi8(_mm_max_epu8(a, b), a), _mm_set1_epi8(-1)); }
NEON_FN uint8x8_t vshr_n_u8(uint8x8_t a, int n) { return {(a.v >> n) & ((0xffu >> n) * 0x0101010101010101ULL)}; }
NEON_FN uint8x16_t vshrq_n_u8(uint8x16_t a, int n) { return _mm_and_si128(_mm_srli_epi16(a, n), _mm_set1_epi8((char)(0xff >> n))); }
NEON_FN uint8x16_t vshlq_n_u8(uint8x16_t a, int n) { return _mm_and_si128(_mm_slli_epi16(a, n), _mm_set1_epi8((char)(0xff << n))); }
NEON_FN uint8x16_t vcombine_u8(uint8x8_t a, uint8x8_t b) { return _mm_unpacklo_epi64(neon_q(a), neon_q(b)); }
NEON_FN uint8x8x2_t vzip_u8(uint8x8_t a, uint8x8_t b) {
    __m128i z = _mm_unpacklo_epi8(neon_q(a), neon_q(b));
    return {{neon_d(z), neon_d(_mm_unpackhi_epi64(z, z))}};
}
NEON_FN uint8x16_t vzip1q_u8(uint8x16_t a, uint8x16_t b) { return _mm_unpacklo_epi8(a, b); }
NEON_FN uint8x16_t vzip2q_u8(uint8x16_t a, uint8x16_t b) { return _mm_unpackhi_epi8(a, b); }
NEON_FN uint8x16_t vqtbl1q_u8(uint8x16_t t, uint8x16_t i) { return _mm_shuffle_epi8(t, _mm_or_si128(i, _mm_cmpgt_epi8(i, _mm_set1_epi8(15)))); }
NEON_FN int8x8_t vget_low_s8(int8x16_t a) { return neon_d(a); }
NEON_FN int8x8_t vget_high_s8(int8x16_t a) { return neon_d(_mm_unpackhi_epi64(a, a)); }
NEON_FN int16x4_t vget_low_s16(int16x8_t a) { return neon_d(a); }
NEON_FN int16x4_t vget_high_s16(int16x8_t a) { return neon_d(_mm_unpackhi_epi64(a, a)); }
NEON_FN uint16x4_t vget_low_u16(uint16x8_t a) { return neon_d(a); }
NEON_FN uint16x4_t vget_high_u16(uint16x8_t a) { return neon_d(_mm_unpackhi_epi64(a, a)); }
NEON_FN int16x8_t vmovl_s8(int8x8_t a) { return _mm_cvtepi8_epi16(neon_q(a)); }
NEON_FN int32x4_t vmovl_s16(int16x4_t a) { return _mm_cvtepi16_epi32(neon_q(a)); }
NEON_FN uint32x4_t vshll_n_u16(uint16x4_t a, int n) { return _mm_sll_epi32(_mm_cvtepu16_epi32(neon_q(a)), _mm_cvtsi32_si128(n)); }
NEON_FN int8x16_t vreinterpretq_s8_u8(uint8x16_t a) { return a; }
NEON_FN uint8x16_t vreinterpretq_u8_s8(int8x16_t a) { return a; }
NEON_FN bfloat16x8_t vreinterpretq_bf16_u8(uint8x16_t a) { return a; }

// BF16: round to nearest even, and the pairwise dot product.
NEON_FN __m128i neon_round_bf16(float32x4_t x) {
    __m128i b = _mm_castps_si128(x);
    __m128i r = _mm_add_epi32(_mm_add_epi32(b, _mm_set1_epi32(0x7fff)), _mm_and_si128(_mm_srli_epi32(b, 16), _mm_set1_epi32(1)));
    return _mm_srli_epi32(_mm_blendv_epi8(r, _mm_or_si128(b, _mm_set1_epi32(0x00400000)), _mm_castps_si128(_mm_cmpunord_ps(x, x))), 16);
}
NEON_FN bfloat16x8_t vcvtq_low_bf16_f32(float32x4_t a) { return _mm_packus_epi32(neon_round_bf16(a), _mm_setzero_si128()); }
NEON_FN bfloat16x8_t vcvtq_high_bf16_f32(bfloat16x8_t low, float32x4_t a) { return _mm_unpacklo_epi64(low, _mm_packus_epi32(neon_round_bf16(a), _mm_setzero_si128())); }
NEON_FN bfloat16_t vcvth_bf16_f32(float x) { return {(uint16_t)_mm_cvtsi128_si32(neon_round_bf16(_mm_set_ss(x)))}; }
NEON_FN float32x4_t vbfdotq_f32(float32x4_t acc, bfloat16x8_t a, bfloat16x8_t b) {
    const __m128i hi = _mm_set1_epi32((int)0xffff0000);
    __m128 even = _mm_mul_ps(_mm_castsi128_ps(_mm_slli_epi32(a, 16)), _mm_castsi128_ps(_mm_slli_epi32(b, 16)));
    return _mm_add_ps(acc, _mm_fmadd_ps(_mm_castsi128_ps(_mm_and_si128(a, hi)), _mm_castsi128_ps(_mm_and_si128(b, hi)), even));
}
