// CUDA backend for Inkling 2 Mini. Written for CUDA 11.8 and Maxwell (sm_52): no BF16 or integer dot instructions, 8 GB of VRAM.
//
// Experts are handled in "units" of one fixed size: an NVFP4 expert is one unit, an MXFP8 expert (layers 20-23) is two, each with half
// of its rows. A unit is either in the VRAM cache (kept by use count) or copied to a small ring just before it is needed:
// mapped file -> page-locked buffer (CPU threads) -> card (copy stream), while the main stream computes the experts that are cached.
//
// The history of full-attention layers grows in pages of 1024 tokens, which take cache slots from the experts. When too few are left, the
// oldest pages of each layer move to host memory and are streamed through a small buffer every time the layer runs.
//
// Cards with tensor cores that know BF16 (Ampere and later) do all larger products on them. The dense weights are BF16 already, and an NVFP4
// or MXFP8 weight times its block scale has at most 6 significant bits, so unpacking to BF16 (8 bits) loses nothing.
//
// With host experts enabled the CPU computes missing experts that only few tokens need, while the card computes the cached ones.
//
// Without that, results do not depend on what is cached: every expert output is stored per token and summed in ascending expert order, as the CPU
// engine does, with the CPU engine's BF16 roundings.
#include "backend.hpp"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifdef __linux__
#include <cuda.h>
#include <dlfcn.h>
#include "gemm_sm52.h"
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace inkling::gpu {
namespace {

constexpr int H = 2304, QD = 3072, KVD = 1024, NH = 24, NKV = 8, HD = 128, DREL = 16, REL = 1024, WINDOW = 1024;
constexpr int VOCAB = 200058, BLK = 4, REL_STEP = 256; // BLK: block states per token (layers 0, 6, 12, 18)
constexpr int EH = 1152;               // expert hidden size
constexpr size_t UNIT = 4478976;       // bytes of one NVFP4 expert
constexpr float EPS = 1e-6f;
constexpr int PAGE = 1024, SEGMENT = 8; // tokens per page of full-attention history, pages per attention launch
constexpr size_t PAGE_BYTES = size_t(2) * PAGE * KVD * 2;
static_assert(PAGE_BYTES <= UNIT, "a page must fit into a cache slot");

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + what + ": " + cudaGetErrorString(e));
}
void cb(cublasStatus_t s) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("cuBLAS: ") + cublasGetStatusString(s));
}
#define CK(x) ck((x), #x)

// ------------------------------------------------------------------------------------------------ device helpers

__device__ __forceinline__ float bf(unsigned short x) { return __uint_as_float((unsigned)x << 16); }
__device__ __forceinline__ float round_bf(float x) {
    const unsigned b = __float_as_uint(x);
    return __uint_as_float((b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u);
}
__device__ __forceinline__ float4 round_bf(float4 v) { return make_float4(round_bf(v.x), round_bf(v.y), round_bf(v.z), round_bf(v.w)); }

__device__ __forceinline__ float shfl_xor(float v, int o) { // every use has all 32 lanes running
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return __shfl_xor(v, o);
#else
    return __shfl_xor_sync(0xffffffffu, v, o);
#endif
}
template <int N> __device__ __forceinline__ float lane_sum(float v) { // over groups of N neighbouring lanes
    for (int o = N / 2; o > 0; o >>= 1) v += shfl_xor(v, o);
    return v;
}
// Sum over a block of 256 threads, given to every thread. tmp: 8 floats of shared memory.
__device__ __forceinline__ float block_sum(float v, float* tmp) {
    v = lane_sum<32>(v);
    if ((threadIdx.x & 31) == 0) tmp[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0;
    for (int i = 0; i < 8; ++i) s += tmp[i];
    __syncthreads();
    return s;
}

// ------------------------------------------------------------------------------------------------ dense

// out[t, rows] = W[rows, cols] * x[t, cols]. x is rounded to BF16 first, as on the CPU. cols % 64 == 0. Shared memory: cols floats.
__global__ void k_gemv(const unsigned short* W, int rows, int cols, const float* x, float* out) {
    extern __shared__ float4 xs[];
    const int t = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float4* xt = (const float4*)(x + (size_t)t * cols);
    for (int i = threadIdx.x; i < cols / 4; i += 256) xs[i] = round_bf(xt[i]);
    __syncthreads();
    const int row = blockIdx.x * 16 + warp * 2 + (lane >> 4);
    if (row >= rows) return; // both halves of a warp stay or leave: rows is even
    const uint2* w = (const uint2*)(W + (size_t)row * cols);
    float acc = 0;
    for (int c = lane & 15; c < cols / 4; c += 16) {
        const uint2 v = w[c];
        const float4 a = xs[c];
        acc = fmaf(__uint_as_float(v.x << 16), a.x, acc);
        acc = fmaf(__uint_as_float(v.x & 0xffff0000u), a.y, acc);
        acc = fmaf(__uint_as_float(v.y << 16), a.z, acc);
        acc = fmaf(__uint_as_float(v.y & 0xffff0000u), a.w, acc);
    }
    acc = lane_sum<16>(acc);
    if ((lane & 15) == 0) out[(size_t)t * rows + row] = acc;
}

// Several products for one token in one launch. Blocks of 16 rows are numbered through all items. Shared memory: the widest input.
struct GemvItem { const unsigned short* W; const float* x; float* out; int rows, cols, first; };
struct GemvSet { GemvItem item[8]; int n, blocks; };
__global__ void k_gemv_set(GemvSet set) {
    extern __shared__ float4 xs[];
    int at = 0;
    while (at + 1 < set.n && (int)blockIdx.x >= set.item[at + 1].first) ++at;
    const GemvItem m = set.item[at];
    const float4* x = (const float4*)m.x;
    for (int i = threadIdx.x; i < m.cols / 4; i += 256) xs[i] = round_bf(x[i]);
    __syncthreads();
    const int lane = threadIdx.x & 31, row = (blockIdx.x - m.first) * 16 + (threadIdx.x >> 5) * 2 + (lane >> 4);
    if (row >= m.rows) return;
    const uint2* w = (const uint2*)(m.W + (size_t)row * m.cols);
    float a0 = 0, a1 = 0;
    for (int c = lane & 15; c < m.cols / 4; c += 16) {
        const uint2 v = w[c];
        const float4 a = xs[c];
        a0 = fmaf(__uint_as_float(v.x << 16), a.x, a0);
        a1 = fmaf(__uint_as_float(v.x & 0xffff0000u), a.y, a1);
        a0 = fmaf(__uint_as_float(v.y << 16), a.z, a0);
        a1 = fmaf(__uint_as_float(v.y & 0xffff0000u), a.w, a1);
    }
    const float acc = lane_sum<16>(a0 + a1);
    if ((lane & 15) == 0) m.out[row] = acc;
}

__global__ void k_expand(const uint2* w, float4* out, int n4) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n4; i += gridDim.x * 256) {
        const uint2 v = w[i];
        out[i] = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
    }
}
__device__ __forceinline__ unsigned short pack_bf(float x) { return (unsigned short)(__float_as_uint(x) >> 16); } // x must be rounded already
__device__ __forceinline__ ushort4 pack_bf(float4 v) { return make_ushort4(pack_bf(v.x), pack_bf(v.y), pack_bf(v.z), pack_bf(v.w)); }
__global__ void k_pack(const float4* x, ushort4* out, int n4) { // rounds to BF16
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n4; i += gridDim.x * 256) out[i] = pack_bf(round_bf(x[i]));
}
__global__ void k_to_half(const float* x, __half* out, int n) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) out[i] = __float2half_rn(x[i]);
}
__global__ void k_from_half(const __half* x, float* out, int n) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) out[i] = __half2float(x[i]);
}
__global__ void k_round(const float4* x, float4* out, int n4) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n4; i += gridDim.x * 256) out[i] = round_bf(x[i]);
}

// out[k, r] = in[r, k] as floats: BF16 weights, or floats rounded to BF16. Rows from `rows` up to the multiple of 128 `stride` become 0.
template <bool WEIGHTS> __global__ void k_transpose(const void* __restrict__ in, float* __restrict__ out, int rows, int cols, int stride) {
    __shared__ __align__(8) unsigned short tile[64][128];
    const int r0 = blockIdx.y * 128, k0 = blockIdx.x * 64;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = threadIdx.x + 256 * j, r = i >> 4, q = i & 15;
        ushort4 v = make_ushort4(0, 0, 0, 0);
        if (r0 + r < rows) {
            const size_t at = ((size_t)(r0 + r) * cols + k0) / 4 + q;
            if (WEIGHTS) {
                const uint2 w = __ldg((const uint2*)in + at);
                v = make_ushort4(w.x & 0xffff, w.x >> 16, w.y & 0xffff, w.y >> 16);
            } else v = pack_bf(round_bf(__ldg((const float4*)in + at)));
        }
        tile[q * 4][r] = v.x; tile[q * 4 + 1][r] = v.y; tile[q * 4 + 2][r] = v.z; tile[q * 4 + 3][r] = v.w;
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = threadIdx.x + 256 * j, k = i >> 5, r = (i & 31) * 4;
        const uint2 v = *(const uint2*)&tile[k][r];
        ((float4*)(out + (size_t)(k0 + k) * stride + r0))[i & 31] =
            make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
    }
}

// ------------------------------------------------------------------------------------------------ norms, residuals, gates

// One block per token. weight may be null.
__global__ void k_rms(const float* __restrict__ in, int in_stride, const unsigned short* __restrict__ weight, float* __restrict__ out, int out_stride) {
    __shared__ float tmp[8];
    const float4* x = (const float4*)(in + (size_t)blockIdx.x * in_stride);
    float4* o = (float4*)(out + (size_t)blockIdx.x * out_stride);
    float s = 0;
    for (int i = threadIdx.x; i < H / 4; i += 256) { const float4 v = x[i]; s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; }
    const float scale = 1.f / sqrtf(block_sum(s, tmp) / H + EPS);
    for (int i = threadIdx.x; i < H / 4; i += 256) {
        float4 v = x[i];
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        if (weight) {
            const ushort4 w = __ldg((const ushort4*)weight + i);
            v.x *= bf(w.x); v.y *= bf(w.y); v.z *= bf(w.z); v.w *= bf(w.w);
        }
        o[i] = v;
    }
}

struct RmsSet { struct { const float* in; const unsigned short* weight; float* out; } item[6]; };
__global__ void k_rms_set(RmsSet set) { // one token, one block per item
    __shared__ float tmp[8];
    const auto m = set.item[blockIdx.x];
    const float4* in = (const float4*)m.in;
    float4* out = (float4*)m.out;
    float s = 0;
    for (int i = threadIdx.x; i < H / 4; i += 256) { const float4 v = in[i]; s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; }
    const float scale = 1.f / sqrtf(block_sum(s, tmp) / H + EPS);
    for (int i = threadIdx.x; i < H / 4; i += 256) {
        float4 v = in[i];
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        if (m.weight) {
            const ushort4 w = ((const ushort4*)m.weight)[i];
            v.x *= bf(w.x); v.y *= bf(w.y); v.z *= bf(w.z); v.w *= bf(w.w);
        }
        out[i] = v;
    }
}
// Message gate and the norm after it: rms(w, (1 - tanh(forget)) * h + tanh(gain) * m)
struct GateSet { struct { const float *h, *m, *forget, *gain; const unsigned short* weight; float* out; } item[3]; };
__global__ void k_gate_set(GateSet set) { // one token, one block per item
    __shared__ float tmp[8];
    const auto g = set.item[blockIdx.x];
    const float4 *hf = (const float4*)g.h, *mf = (const float4*)g.m, *ff = (const float4*)g.forget, *gf = (const float4*)g.gain;
    float4* out = (float4*)g.out;
    float4 v[3];
    float s = 0;
    int n = 0;
    for (int i = threadIdx.x; i < H / 4; i += 256, ++n) {
        const float4 h = hf[i], m = mf[i], f = ff[i], gn = gf[i];
        const float4 r = make_float4((1.f - tanhf(f.x)) * h.x + tanhf(gn.x) * m.x,
                                     (1.f - tanhf(f.y)) * h.y + tanhf(gn.y) * m.y,
                                     (1.f - tanhf(f.z)) * h.z + tanhf(gn.z) * m.z,
                                     (1.f - tanhf(f.w)) * h.w + tanhf(gn.w) * m.w);
        v[n] = r;
        s += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
    }
    const float scale = 1.f / sqrtf(block_sum(s, tmp) / H + EPS);
    n = 0;
    for (int i = threadIdx.x; i < H / 4; i += 256, ++n) {
        const ushort4 w = ((const ushort4*)g.weight)[i];
        out[i] = make_float4(v[n].x * scale * bf(w.x), v[n].y * scale * bf(w.y), v[n].z * scale * bf(w.z), v[n].w * scale * bf(w.w));
    }
}

// Softmax mix of the normalized block states and the partial state, for nq queries. out: [t, nq, H] with out_stride floats per token.
template<int nq>
__global__ void k_attn_res(const float* __restrict__ blocks, int blk_stride, int nb, const float* __restrict__ partial, const float* __restrict__ queries, float* __restrict__ out, int out_stride) {
    // Keep the same per-thread and warp reduction order as block_sum. Collect
    // all warp sums before synchronizing, then share the normalized scores.
    __shared__ float sums[BLK + 1][nq + 1][8], scale[BLK + 1], dot[nq][BLK + 1];
    const int t = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int b = 0; b <= nb; ++b) {
        const float4* v = (const float4*)(b < nb ? blocks + ((size_t)t * blk_stride + b) * H : partial + (size_t)t * H);
        float d[nq + 1] = {};
        for (int i = threadIdx.x; i < H / 4; i += 256) {
            const float4 a = __ldg(v + i);
            d[nq] += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
            for (int q = 0; q < nq; ++q) {
                const float4 qv = __ldg((const float4*)(queries + q * H) + i);
                d[q] += a.x * qv.x + a.y * qv.y + a.z * qv.z + a.w * qv.w;
            }
        }
        for (int q = 0; q <= nq; ++q) {
            float a = lane_sum<32>(d[q]);
            if (!lane) sums[b][q][warp] = a;
        }
    }
    __syncthreads();
    const int b = threadIdx.x;
    if (b <= nb) {
        float d[nq + 1] = {};
        for (int q = 0; q <= nq; ++q)
            for (int w = 0; w < 8; ++w) d[q] += sums[b][q][w];
        const float inv = 1.f / sqrtf(d[nq] / H + EPS);
        scale[b] = inv;
        for (int q = 0; q < nq; ++q) dot[q][b] = d[q] * inv * (1.f / 48.f);
    }
    __syncthreads();
    if (b < nq) {
        const int q = b;
        float top = -1e30f, sum = 0;
        for (int j = 0; j <= nb; ++j) top = fmaxf(top, dot[q][j]);
        for (int j = 0; j <= nb; ++j) { dot[q][j] = expf(dot[q][j] - top); sum += dot[q][j]; }
        for (int j = 0; j <= nb; ++j) dot[q][j] = dot[q][j] / sum * scale[j];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < H / 4; i += 256) {
        float4 acc[nq];
        for (int q = 0; q < nq; ++q) acc[q] = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int b = 0; b <= nb; ++b) {
            const float4 a = __ldg((const float4*)(b < nb ? blocks + ((size_t)t * blk_stride + b) * H : partial + (size_t)t * H) + i);
            for (int q = 0; q < nq; ++q) {
                const float w = dot[q][b];
                acc[q].x += a.x * w; acc[q].y += a.y * w; acc[q].z += a.z * w; acc[q].w += a.w * w;
            }
        }
        for (int q = 0; q < nq; ++q) ((float4*)(out + (size_t)t * out_stride + q * H))[i] = acc[q];
    }
}

// out = (1 - tanh(forget)) * h + tanh(gain) * m
__global__ void k_gate(const float* __restrict__ h, int hs, const float* __restrict__ m, int ms,
                       const float* __restrict__ forget, const float* __restrict__ gain, float* __restrict__ out) {
    const size_t t = blockIdx.x;
    const float4* hf = (const float4*)(h + t * hs);
    const float4* mf = (const float4*)(m + t * ms);
    const float4* ff = (const float4*)(forget + t * H);
    const float4* gf = (const float4*)(gain + t * H);
    float4* dst = (float4*)(out + t * H);
    for (int i = threadIdx.x; i < H / 4; i += 256) {
        const float4 hv = __ldg(hf + i), mv = __ldg(mf + i), fv = __ldg(ff + i), gv = __ldg(gf + i);
        dst[i] = make_float4((1.f - tanhf(fv.x)) * hv.x + tanhf(gv.x) * mv.x,
                             (1.f - tanhf(fv.y)) * hv.y + tanhf(gv.y) * mv.y,
                             (1.f - tanhf(fv.z)) * hv.z + tanhf(gv.z) * mv.z,
                             (1.f - tanhf(fv.w)) * hv.w + tanhf(gv.w) * mv.w);
    }
}

// ------------------------------------------------------------------------------------------------ causal convolutions

// Value of channel c at token t of this batch; t < 0 reaches into the history [C, 3] (oldest first).
__device__ __forceinline__ float lagged(const float* x, const float* hist, int C, int c, int t) {
    return t >= 0 ? x[(size_t)t * C + c] : hist[c * 3 + 3 + t];
}
// With a single token the thread that computed a channel also moves its history on; otherwise k_hist does it afterwards.
__device__ __forceinline__ void shift_single(float now, float* hist, int c, bool single) {
    if (!single) return;
    hist[c * 3] = hist[c * 3 + 1]; hist[c * 3 + 1] = hist[c * 3 + 2]; hist[c * 3 + 2] = now;
}
// add may be null. One block row per token.
__global__ void k_conv(const float* x, const unsigned short* W, float* hist, const float* add, float* out, int C) {
    const int t = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    const ushort4 w = ((const ushort4*)W)[c];
    const float now = x[(size_t)t * C + c];
    float y = lagged(x, hist, C, c, t - 3) * bf(w.x) + lagged(x, hist, C, c, t - 2) * bf(w.y) + lagged(x, hist, C, c, t - 1) * bf(w.z) + now * bf(w.w) + now;
    y *= 0.44721359549995794f;
    out[(size_t)t * C + c] = add ? add[(size_t)t * C + c] + y : y;
    shift_single(now, hist, c, gridDim.y == 1);
}
// Full-attention K and V: static taps [4, C] (tap 0 = current token) plus taps per token and head.
__global__ void k_dynconv(const float* x, const unsigned short* W, const float* dyn, float* hist, float* out) {
    const int t = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    const float* d = dyn + ((size_t)t * NKV + c / HD) * 4;
    const float now = x[(size_t)t * KVD + c];
    float y = now;
    for (int lag = 0; lag < 4; ++lag) y += lagged(x, hist, KVD, c, t - lag) * (bf(W[lag * KVD + c]) + d[lag]);
    out[(size_t)t * KVD + c] = y * (1.f / 3.f);
    shift_single(now, hist, c, gridDim.y == 1);
}
__global__ void k_hist(const float* x, float* hist, int C, int B) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    const float a = lagged(x, hist, C, c, B - 3), b = lagged(x, hist, C, c, B - 2), d = lagged(x, hist, C, c, B - 1);
    hist[c * 3] = a; hist[c * 3 + 1] = b; hist[c * 3 + 2] = d;
}

// History of all slots after the first `n` tokens of a draft pass: from the history before it and the saved inputs, see Cuda::rewind().
constexpr int CONV = 2 * KVD + 2 * H; // channels per slot: K, V, attention output, expert output
__global__ void k_rewind(const float* before, const float* raw, float* hist, int n) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const size_t slot = blockIdx.y;
    int first = 0, width = KVD; // of the part that c is in
    if (c >= 2 * KVD + H) { first = 2 * KVD + H; width = H; }
    else if (c >= 2 * KVD) { first = 2 * KVD; width = H; }
    else if (c >= KVD) first = KVD;
    const float *old = before + (slot * CONV + c) * 3, *x = raw + (slot * CONV + first) * MAX_DRAFT + (c - first);
    float* to = hist + (slot * CONV + c) * 3;
    for (int i = 0; i < 3; ++i) { const int t = n - 3 + i; to[i] = t >= 0 ? x[(size_t)t * width] : old[3 + t]; }
}

// ------------------------------------------------------------------------------------------------ attention

__device__ __forceinline__ float log_tau(bool full, int pos) {
    return full ? 1.f + 0.1f * logf(fmaxf(1.f, (float)(pos + 1) / 8192.f)) : 1.f;
}
// One block of 128 threads per token and head: scale, clip to an L2 norm, log scaling. dim = 128 (Q) or 16 (relative states).
__global__ void k_clip(float* q, const float* scale, int dim, float limit, int pos, bool full) {
    __shared__ float tmp[4];
    const int t = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    float v = 0;
    float* p = q + ((size_t)t * NH + h) * dim + d;
    if (d < dim) v = *p * scale[h * dim + d];
    const float s = lane_sum<32>(v * v);
    if ((d & 31) == 0) tmp[d >> 5] = s;
    __syncthreads();
    const float norm = sqrtf(tmp[0] + tmp[1] + tmp[2] + tmp[3]);
    if (d < dim) *p = v * fminf(1.f, limit / (norm + 1e-6f)) * log_tau(full, pos + t);
}
// Consecutive pages of one full-attention layer; page[0] is page number `first`.
struct KvSpan { __half* page[SEGMENT]; int first; };
__device__ __forceinline__ float4 from_half(uint2 v) {
    const __half2 a = *(const __half2*)&v.x, b = *(const __half2*)&v.y;
    return make_float4(__low2float(a), __high2float(a), __low2float(b), __high2float(b));
}
// K: L2 clip. V: RMS norm. Both go into the cache, one block of 128 threads per token and KV head.
// FULL: into the pages of `span`, otherwise into the rings ck and cv.
// HALF: the rings hold half floats.
template <bool FULL, bool HALF> __global__ void k_store_kv(const float* k, const float* v, void* ck, void* cv, int cap, KvSpan span, int pos) {
    __shared__ float tmp[2][4];
    const int t = blockIdx.y, d = threadIdx.x;
    const size_t channel = blockIdx.x * HD + d, src = (size_t)t * KVD + channel;
    const float a = k[src], b = v[src];
    const float sa = lane_sum<32>(a * a), sb = lane_sum<32>(b * b);
    if ((d & 31) == 0) { tmp[0][d >> 5] = sa; tmp[1][d >> 5] = sb; }
    __syncthreads();
    const float na = sqrtf(tmp[0][0] + tmp[0][1] + tmp[0][2] + tmp[0][3]), nb = tmp[1][0] + tmp[1][1] + tmp[1][2] + tmp[1][3];
    const float key = a * fminf(1.f, 22.627416997969522f / (na + 1e-6f)), value = b / sqrtf(nb / HD + EPS);
    if (FULL) {
        __half* to = span.page[(pos + t) / PAGE - span.first] + (size_t)((pos + t) % PAGE) * KVD + channel;
        to[0] = __float2half_rn(key);
        to[PAGE * KVD] = __float2half_rn(value);
    } else {
        const size_t dst = (size_t)((pos + t) % cap) * KVD + channel;
        if (HALF) { ((__half*)ck)[dst] = __float2half_rn(key); ((__half*)cv)[dst] = __float2half_rn(value); }
        else { ((float*)ck)[dst] = key; ((float*)cv)[dst] = value; }
    }
}
// Each half warp processes four queries, two keys per lane and eight output dimensions per lane.
// Reuse the transposed key tile for values once all scores have been computed.
template<bool FULL, bool HALF, bool VALUE>
__device__ float4 tile_kv(const void* ring, int cap, const KvSpan& span, int p, int d) {
    if (FULL) {
        const uint2* page = (const uint2*)span.page[p / PAGE - span.first];
        return from_half(page[((VALUE ? PAGE : 0) + p % PAGE) * (KVD / 4) + d]);
    }
    const int at = (p % cap) * (KVD / 4) + d;
    return HALF ? from_half(((const uint2*)ring)[at]) : ((const float4*)ring)[at];
}

template<bool FULL, bool HALF>
__global__ void __launch_bounds__(128, 2)
k_tile(const float* __restrict__ Q, const float* __restrict__ rel, const float* __restrict__ sinks,
       const float* __restrict__ gate, const void* __restrict__ ck, const void* __restrict__ cv, int cap,
       KvSpan span, int from, int to, float2* __restrict__ acc, float* __restrict__ out, int pos, int B) {
    __shared__ __align__(16) float q[128][32], kv[128][32], prob[32][32];
    const int t = threadIdx.x, x = t & 15, y = t >> 4, h = blockIdx.x, base = blockIdx.y * 32;
    const int first = FULL ? from : max(0, pos + base - WINDOW + 1);
    const int end = min(pos + min(base + 32, B), FULL ? to : pos + B);
    const int dim = (h / 3) * 32 + (t & 31);
    const bool starts = !FULL || !from, ends = !FULL || to >= pos + B;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = (t >> 5) + j * 4, d = (t & 31) * 4;
        const int row = min(base + r, B - 1) * NH + h;
        const float4 a = __ldg((const float4*)(Q + row * HD + d));
        const int col = r ^ ((t & 7) * 4);
        q[d][col] = a.x; q[d+1][col] = a.y; q[d+2][col] = a.z; q[d+3][col] = a.w;
    }
    float m[4], sum[4], o[4][8];
    const float* rel_base[4];
    int tok_pos[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int token = min(base + y*4 + i, B-1);
        const int row = token * NH + h;
        tok_pos[i] = pos + token;
        if (!FULL) rel_base[i] = rel + size_t(row) * REL;
        m[i] = starts ? __ldg(sinks + row) : acc[row].x;
        sum[i] = x ? 0.f : starts ? 1.f : acc[row].y;
        #pragma unroll
        for (int d = 0; d < 8; ++d) o[i][d] = starts ? 0.f : out[row * HD + x*4 + (d&3) + (d>>2)*64];
    }
    int rp = FULL ? 0 : (first % cap);
    const int end_m1 = end - 1;
    const int end_rp = FULL ? 0 : (end_m1 % cap);
    const int r_off = t >> 5, col_sw = (t & 7) * 4;
    for (int p = first; p < end; p += 32) {
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = r_off + j*4, d = (t & 31) * 4;
            float4 a;
            if (FULL) {
                a = tile_kv<true, HALF, false>(ck, cap, span, min(p+r, end_m1), dim);
            } else {
                const int pr = p + r;
                int rr = rp + r;
                if (rr >= cap) rr -= cap;
                if (pr >= end) rr = end_rp;
                const int at = rr * (KVD / 4) + dim;
                a = HALF ? from_half(((const uint2*)ck)[at]) : ((const float4*)ck)[at];
            }
            const int col = r ^ col_sw;
            kv[d][col] = a.x; kv[d+1][col] = a.y; kv[d+2][col] = a.z; kv[d+3][col] = a.w;
        }
        __syncthreads();
        float s[4][2] = {};
        #pragma unroll 8
        for (int d = 0; d < HD; ++d) {
            const int sw = d & 28;
            const float4 a = *(const float4*)&q[d][(y*4) ^ sw];
            const float2 b = *(const float2*)&kv[d][(x*2) ^ sw];
            s[0][0] = fmaf(a.x, b.x, s[0][0]); s[0][1] = fmaf(a.x, b.y, s[0][1]);
            s[1][0] = fmaf(a.y, b.x, s[1][0]); s[1][1] = fmaf(a.y, b.y, s[1][1]);
            s[2][0] = fmaf(a.z, b.x, s[2][0]); s[2][1] = fmaf(a.z, b.y, s[2][1]);
            s[3][0] = fmaf(a.w, b.x, s[3][0]); s[3][1] = fmaf(a.w, b.y, s[3][1]);
        }
        const int key0 = p + x * 2;
        const bool k0_ok = key0 < end, k1_ok = key0 + 1 < end;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (!FULL) {
                const int d0 = tok_pos[i] - key0, d1 = d0 - 1;
                const float b0 = unsigned(d0) < REL ? __ldg(rel_base[i] + d0) : 0.f;
                const float b1 = unsigned(d1) < REL ? __ldg(rel_base[i] + d1) : 0.f;
                s[i][0] = d0 >= 0 && d0 < WINDOW && k0_ok ? s[i][0]*0.08838834764831845f + b0 : -INFINITY;
                s[i][1] = d1 >= 0 && d1 < WINDOW && k1_ok ? s[i][1]*0.08838834764831845f + b1 : -INFINITY;
            } else {
                const int token = min(base + y*4+i, B-1);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int dist = pos + token - (p + x*2+j);
                    float bias = unsigned(dist) < REL ? rel[(token*NH+h)*REL+dist] : 0.f;
                    s[i][j] = dist >= 0 && p+x*2+j < end ?
                        s[i][j]*0.08838834764831845f + bias : -INFINITY;
                }
            }
            float peak = fmaxf(m[i], fmaxf(s[i][0],s[i][1]));
            #pragma unroll
            for (int z = 8; z; z >>= 1) peak = fmaxf(peak,shfl_xor(peak,z));
            float scale = __expf(m[i]-peak);
            m[i] = peak;
            float a = __expf(s[i][0]-peak), b = __expf(s[i][1]-peak);
            sum[i] = sum[i]*scale + (a+b);
            *(float2*)&prob[y*4+i][x*2] = make_float2(a,b);
            #pragma unroll
            for (int d = 0; d < 8; ++d) o[i][d] *= scale;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = r_off + j*4;
            if (FULL) {
                ((float4*)kv)[j*128+t] = tile_kv<true, HALF, true>(cv, cap, span, min(p+r, end_m1), dim);
            } else {
                const int pr = p + r;
                int rr = rp + r;
                if (rr >= cap) rr -= cap;
                if (pr >= end) rr = end_rp;
                const int at = rr * (KVD / 4) + dim;
                ((float4*)kv)[j*128+t] = HALF ? from_half(((const uint2*)cv)[at]) : ((const float4*)cv)[at];
            }
        }
        __syncthreads();
        #pragma unroll 4
        for (int k = 0; k < 32; ++k) {
            const float4 a = ((const float4*)kv)[k*32+x], b = ((const float4*)kv)[k*32+x+16];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float pr = prob[y*4+i][k];
                o[i][0] = fmaf(pr, a.x, o[i][0]); o[i][1] = fmaf(pr, a.y, o[i][1]);
                o[i][2] = fmaf(pr, a.z, o[i][2]); o[i][3] = fmaf(pr, a.w, o[i][3]);
                o[i][4] = fmaf(pr, b.x, o[i][4]); o[i][5] = fmaf(pr, b.y, o[i][5]);
                o[i][6] = fmaf(pr, b.z, o[i][6]); o[i][7] = fmaf(pr, b.w, o[i][7]);
            }
        }
        if (!FULL) { rp += 32; if (rp >= cap) rp -= cap; }
    }
    __syncthreads(); // Finish reading prior outputs even when this segment has no keys.
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float l = sum[i];
        #pragma unroll
        for (int z = 8; z; z >>= 1) l += shfl_xor(l,z);
        int token = base+y*4+i, row = token*NH+h;
        if (token < B) {
            if (!ends && !x) acc[row] = make_float2(m[i],l);
            const float inv = ends ? (1.f / l) : 1.f;
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                int at = row*HD+x*4+(d&3)+(d>>2)*64;
                out[at] = ends ? o[i][d]*inv/(1.f+expf(-__ldg(gate+at))) : o[i][d];
            }
        }
    }
}

// One block per token and head. Each of 8 warps runs an online softmax over every eighth key (a lane holds 4 of the 128
// dimensions), then the partial results are merged. The sink takes part in the softmax with a zero value. The output is gated.
// FULL: one launch covers keys [from, to), the pages of `span`. The softmax so far passes from launch to launch in acc (maximum, sum)
// and out. The launches are the same whether pages are in VRAM or streamed, so that does not change the result.
template <bool FULL, bool HALF>
__global__ void k_attend(const float* Q, const float* rel, const float* sinks, const float* gate, const void* ck, const void* cv, int cap,
                         KvSpan span, int from, int to, float2* acc, float* out, int pos) {
    __shared__ float4 part[8][32];
    __shared__ float top[8], total[8];
    const int t = blockIdx.y, h = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const size_t row = (size_t)t * NH + h;
    const int now = pos + t, first = FULL ? from : max(0, now - WINDOW + 1), end = FULL ? min(to, now + 1) : now + 1;
    const bool starts = !FULL || from == 0, ends = !FULL || to >= pos + (int)gridDim.y;
    const float4 q = ((const float4*)(Q + row * HD))[lane];
    const float* r = rel + row * REL;
    const size_t head = (size_t)(h / 3) * 32 + lane;
    float m = -INFINITY, l = 0.f;
    float4 o = make_float4(0, 0, 0, 0);
    if (warp == 0) {
        if (starts) { m = sinks[row]; l = 1.f; }
        else { m = acc[row].x; l = acc[row].y; o = ((const float4*)(out + row * HD))[lane]; }
    }
    for (int p = first + warp; p < end; p += 8) {
        float4 k, v;
        if (FULL) {
            const uint2* at = (const uint2*)span.page[p / PAGE - span.first] + (size_t)(p % PAGE) * (KVD / 4) + head;
            k = from_half(at[0]);
            v = from_half(at[PAGE * (KVD / 4)]);
        } else {
            const size_t at = (size_t)(p % cap) * (KVD / 4);
            if (HALF) { k = from_half(((const uint2*)ck)[at + head]); v = from_half(((const uint2*)cv)[at + head]); }
            else { k = ((const float4*)ck)[at + head]; v = ((const float4*)cv)[at + head]; }
        }
        float s = lane_sum<32>(q.x * k.x + q.y * k.y + q.z * k.z + q.w * k.w) * 0.08838834764831845f;
        if (now - p < REL) s += r[now - p];
        if (s > m) {
            const float a = expf(m - s);
            l = l * a + 1.f; m = s;
            o.x = o.x * a + v.x; o.y = o.y * a + v.y; o.z = o.z * a + v.z; o.w = o.w * a + v.w;
        } else {
            const float a = expf(s - m);
            l += a;
            o.x += v.x * a; o.y += v.y * a; o.z += v.z * a; o.w += v.w * a;
        }
    }
    part[warp][lane] = o;
    if (lane == 0) { top[warp] = m; total[warp] = l; }
    __syncthreads();
    if (warp) return;
    for (int w = 1; w < 8; ++w) m = fmaxf(m, top[w]);
    o = make_float4(0, 0, 0, 0); l = 0;
    for (int w = 0; w < 8; ++w) {
        const float a = expf(top[w] - m);
        const float4 v = part[w][lane];
        l += total[w] * a;
        o.x += v.x * a; o.y += v.y * a; o.z += v.z * a; o.w += v.w * a;
    }
    if (!ends) {
        ((float4*)(out + row * HD))[lane] = o;
        if (lane == 0) acc[row] = make_float2(m, l);
        return;
    }
    const float4 g = ((const float4*)(gate + row * HD))[lane];
    const float inv = 1.f / l;
    ((float4*)(out + row * HD))[lane] = make_float4(o.x * inv / (1.f + expf(-g.x)), o.y * inv / (1.f + expf(-g.y)),
                                                    o.z * inv / (1.f + expf(-g.z)), o.w * inv / (1.f + expf(-g.w)));
}

// ------------------------------------------------------------------------------------------------ experts

constexpr int BATCH_FROM = 9, BATCH_FROM_BF16 = 4; // tokens per expert from which unpacking for cuBLAS is faster (lab/experiments/gpu_expert.cu)
struct Job {
    const uint8_t *w, *s;
    float global;
    int row0, src, dst;
};
struct MJob {
    const uint8_t *w, *s;
    float global;
    int row0, n;
    int src[MAX_DRAFT], dst[MAX_DRAFT];
};
struct FusedExp {
    const uint8_t *w, *s;
    float global;
    int row0, ent_off, n, tile_start;
};

__device__ __forceinline__ float swiglu(float gate, float up) {
    const float t = tanhf(gate * 0.25f);
    const float sig = gate < -4.f ? 1.f / (1.f + expf(-gate)) : 0.5f + t / (1.f + t * t);
    return 4.f * t * sig * (25.f * tanhf(up / 25.f));
}

// Small floats are decoded by moving their bits to the top of a float's exponent and mantissa, which gives value * 2^-126 (E2M1) or
// 2^-120 (E4M3), subnormals included. The input is scaled by 2^100 to keep products away from the subnormal range, and the rest of
// the factor is applied at the end.
template <int SHIFT> __device__ __forceinline__ float e2m1(unsigned w) { // nibble SHIFT of w
    const unsigned sign = (w << (28 - 4 * SHIFT)) & 0x80000000u;
    const unsigned mag = (SHIFT <= 5 ? w << (SHIFT <= 5 ? 22 - 4 * SHIFT : 0) : w >> (SHIFT > 5 ? 4 * SHIFT - 22 : 0)) & 0x01c00000u;
    return __uint_as_float(sign | mag);
}
template <int BYTE> __device__ __forceinline__ float e4m3(unsigned w) { // byte BYTE of w
    const unsigned sign = (w << (24 - 8 * BYTE)) & 0x80000000u;
    const unsigned mag = (BYTE <= 2 ? w << (BYTE <= 2 ? 20 - 8 * BYTE : 0) : w >> (BYTE > 2 ? 8 * BYTE - 20 : 0)) & 0x07f00000u;
    return __uint_as_float(sign | mag);
}
constexpr float P100 = 1.2676506002282294e30f, P120 = 1.329227995784916e36f, P26 = 67108864.f, P20 = 1048576.f;

// UP: gate/up rows (2304 inputs, pairs of rows -> one hidden value). Otherwise the down projection (1152 inputs).
// One job is one expert (or half) and one token. Each lane keeps the inputs of one 8-byte piece in registers and walks over 16 rows; a
// butterfly then leaves one row sum per lane in the first half warp. Independent multiply-add chains, because Maxwell has no other way to hide their latency.
// Grid: x = groups of 16 rows, y = jobs. Threads: expert_threads<MX, UP>.
template <bool MX, bool UP> constexpr int PIECES = (UP ? H : EH) / (MX ? 8 : 16);
template <bool MX, bool UP> constexpr int expert_threads = (PIECES<MX, UP> + 31) / 32 * 32;
template <bool MX, bool UP, int R = 32> __global__ void k_expert(const Job* jobs, const float* in, float* out) {
    constexpr int COLS = UP ? H : EH, P = PIECES<MX, UP>, V = MX ? 8 : 16, WARPS = (P + 31) / 32;
    __shared__ float sums[WARPS][32];
    const Job j = jobs[blockIdx.y];
    const int c = threadIdx.x, lane = c & 31, warp = c >> 5, r0 = blockIdx.x * R;
    // Inactive lanes read the first piece and contribute zero. Each job can
    // refer to either a cached or a streamed expert.
    const int col = c < P ? c : 0;
    const float factor = c < P ? P100 : 0.f;
    float x[V], acc[R];
    const float4* from = (const float4*)(in + (size_t)j.src * COLS) + col * (V / 4);
#pragma unroll
    for (int q = 0; q < V / 4; ++q) {
        const float4 v = round_bf(from[q]);
        x[q * 4] = v.x * factor; x[q * 4 + 1] = v.y * factor; x[q * 4 + 2] = v.z * factor; x[q * 4 + 3] = v.w * factor;
    }
    constexpr int S = COLS / (MX ? 32 : 16);
    const uint2* w = (const uint2*)j.w + r0 * P + col;
    const uint8_t* scales = j.s + r0 * S + (MX ? col >> 2 : col);
#pragma unroll
    for (int i = 0; i < R; ++i) {
        const uint2 v = __ldg(w + i * P);
        const unsigned e = __ldg(scales + i * S);
        const float scale = MX ? __uint_as_float(e ? e << 23 : 0x00400000u) : e4m3<0>(e) * P120;
        float a, b, d, g;
        if (MX) {
            a = e4m3<0>(v.x) * x[0]; b = e4m3<1>(v.x) * x[1]; d = e4m3<2>(v.x) * x[2]; g = e4m3<3>(v.x) * x[3];
            a = fmaf(e4m3<0>(v.y), x[4], a); b = fmaf(e4m3<1>(v.y), x[5], b); d = fmaf(e4m3<2>(v.y), x[6], d); g = fmaf(e4m3<3>(v.y), x[7], g);
        } else {
            a = e2m1<0>(v.x) * x[0]; b = e2m1<1>(v.x) * x[1]; d = e2m1<2>(v.x) * x[2]; g = e2m1<3>(v.x) * x[3];
            a = fmaf(e2m1<4>(v.x), x[4], a); b = fmaf(e2m1<5>(v.x), x[5], b); d = fmaf(e2m1<6>(v.x), x[6], d); g = fmaf(e2m1<7>(v.x), x[7], g);
            a = fmaf(e2m1<0>(v.y), x[8 % V], a); b = fmaf(e2m1<1>(v.y), x[9 % V], b);
            d = fmaf(e2m1<2>(v.y), x[10 % V], d); g = fmaf(e2m1<3>(v.y), x[11 % V], g);
            a = fmaf(e2m1<4>(v.y), x[12 % V], a); b = fmaf(e2m1<5>(v.y), x[13 % V], b);
            d = fmaf(e2m1<6>(v.y), x[14 % V], d); g = fmaf(e2m1<7>(v.y), x[15 % V], g);
        }
        acc[i] = ((a + b) + (d + g)) * scale;
    }
#pragma unroll
    for (int i = 0; i < R; ++i)
        if (R == 16) acc[i] += shfl_xor(acc[i], 16);
#pragma unroll
    for (int o = R / 2; o > 0; o >>= 1)
#pragma unroll
        for (int i = 0; i < o; ++i) {
            const bool hi = lane & o;
            const float keep = hi ? acc[i + o] : acc[i], send = hi ? acc[i] : acc[i + o];
            acc[i] = keep + shfl_xor(send, o);
        }
    if (lane < R) sums[warp][lane] = acc[0];
    __syncthreads();
    if (warp) return;
    float v = 0;
    for (int i = 0; i < WARPS; ++i) v += sums[i][lane % R];
    v = round_bf(v * (MX ? P20 : P26) * j.global);
    if (UP) {
        const float other = shfl_xor(v, 1);
        if (lane < R && !(lane & 1)) out[(size_t)j.dst * EH + (j.row0 + r0 + lane) / 2] = round_bf(swiglu(v, other));
    } else if (lane < R) {
        out[(size_t)j.dst * H + j.row0 + r0 + lane] = v;
    }
}

// Multi-token expert kernel: reads weight/scale once per block and multiplies against n <= NB tokens.
// Uses compile-time unrolling on R and NB with register-resident accumulators (zero stack spills).
// Each token's row reduction runs via the exact butterfly tree of k_expert.
template <bool MX, bool UP, int R, int NB>
__global__ void k_expert_multi(const MJob* __restrict__ jobs, const float* __restrict__ in, float* __restrict__ out) {
    constexpr int COLS = UP ? H : EH, P = PIECES<MX, UP>, V = MX ? 8 : 16, WARPS = (P + 31) / 32;
    constexpr int S = COLS / (MX ? 32 : 16);
    __shared__ float sums[WARPS][R];
    const MJob j = jobs[blockIdx.y];
    const int c = threadIdx.x, lane = c & 31, warp = c >> 5, r0 = blockIdx.x * R;
    const int col = c < P ? c : 0;
    const float factor = c < P ? P100 : 0.f;
    float acc[R][NB];
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int t = 0; t < NB; ++t) acc[i][t] = 0.f;
    // Cache inputs for NB tokens in registers (only small slice V per lane!) when NB <= 4; otherwise read via L1.
    const uint2* w = (const uint2*)j.w + r0 * P + col;
    const uint8_t* scales = j.s + r0 * S + (MX ? col >> 2 : col);
    float xreg[NB <= 4 ? NB : 1][V];
    if (NB <= 4) {
#pragma unroll
        for (int t = 0; t < NB; ++t) {
            if (t < j.n) {
                const float4* from = (const float4*)(in + (size_t)j.src[t] * COLS) + col * (V / 4);
#pragma unroll
                for (int q = 0; q < V / 4; ++q) {
                    const float4 xv = round_bf(__ldg(from + q));
                    xreg[t][q * 4 + 0] = xv.x * factor;
                    xreg[t][q * 4 + 1] = xv.y * factor;
                    xreg[t][q * 4 + 2] = xv.z * factor;
                    xreg[t][q * 4 + 3] = xv.w * factor;
                }
            } else {
#pragma unroll
                for (int q = 0; q < V; ++q) xreg[t][q] = 0.f;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < R; ++i) {
        const uint2 v = __ldg(w + i * P);
        const unsigned e = __ldg(scales + i * S);
        const float scale = MX ? __uint_as_float(e ? e << 23 : 0x00400000u) : e4m3<0>(e) * P120;
        float wv[V];
        if (MX) {
            wv[0] = e4m3<0>(v.x); wv[1] = e4m3<1>(v.x); wv[2] = e4m3<2>(v.x); wv[3] = e4m3<3>(v.x);
            wv[4] = e4m3<0>(v.y); wv[5] = e4m3<1>(v.y); wv[6] = e4m3<2>(v.y); wv[7] = e4m3<3>(v.y);
        } else {
            wv[0] = e2m1<0>(v.x); wv[1] = e2m1<1>(v.x); wv[2] = e2m1<2>(v.x); wv[3] = e2m1<3>(v.x);
            wv[4] = e2m1<4>(v.x); wv[5] = e2m1<5>(v.x); wv[6] = e2m1<6>(v.x); wv[7] = e2m1<7>(v.x);
            wv[8 % V] = e2m1<0>(v.y); wv[9 % V] = e2m1<1>(v.y); wv[10 % V] = e2m1<2>(v.y); wv[11 % V] = e2m1<3>(v.y);
            wv[12 % V] = e2m1<4>(v.y); wv[13 % V] = e2m1<5>(v.y); wv[14 % V] = e2m1<6>(v.y); wv[15 % V] = e2m1<7>(v.y);
        }
#pragma unroll
        for (int t = 0; t < NB; ++t) {
            float a = 0.f, b = 0.f, d = 0.f, g = 0.f;
            if (NB <= 4) {
#pragma unroll
                for (int q = 0; q < V / 4; ++q) {
                    a = fmaf(wv[q * 4 + 0], xreg[t][q * 4 + 0], a);
                    b = fmaf(wv[q * 4 + 1], xreg[t][q * 4 + 1], b);
                    d = fmaf(wv[q * 4 + 2], xreg[t][q * 4 + 2], d);
                    g = fmaf(wv[q * 4 + 3], xreg[t][q * 4 + 3], g);
                }
            } else if (t < j.n) {
                const float4* from = (const float4*)(in + (size_t)j.src[t] * COLS) + col * (V / 4);
#pragma unroll
                for (int q = 0; q < V / 4; ++q) {
                    const float4 xv = round_bf(__ldg(from + q));
                    a = fmaf(wv[q * 4 + 0], xv.x * factor, a);
                    b = fmaf(wv[q * 4 + 1], xv.y * factor, b);
                    d = fmaf(wv[q * 4 + 2], xv.z * factor, d);
                    g = fmaf(wv[q * 4 + 3], xv.w * factor, g);
                }
            }
            acc[i][t] = ((a + b) + (d + g)) * scale;
        }
    }
#pragma unroll
    for (int t = 0; t < NB; ++t) {
        if (t >= j.n) break;
        float row_acc[R];
#pragma unroll
        for (int i = 0; i < R; ++i) row_acc[i] = acc[i][t];
#pragma unroll
        for (int i = 0; i < R; ++i)
            if (R == 16) row_acc[i] += shfl_xor(row_acc[i], 16);
#pragma unroll
        for (int i = 0; i < R; ++i)
            if (R == 8) { row_acc[i] += shfl_xor(row_acc[i], 16); row_acc[i] += shfl_xor(row_acc[i], 8); }
#pragma unroll
        for (int o = R / 2; o > 0; o >>= 1)
#pragma unroll
            for (int i = 0; i < o; ++i) {
                const bool hi = lane & o;
                const float keep = hi ? row_acc[i + o] : row_acc[i], send = hi ? row_acc[i] : row_acc[i + o];
                row_acc[i] = keep + shfl_xor(send, o);
            }
        if (lane < R) sums[warp][lane] = row_acc[0];
        __syncthreads();
        if (warp == 0) {
            float v = 0.f;
            for (int wk = 0; wk < WARPS; ++wk) v += sums[wk][lane % R];
            v = round_bf(v * (MX ? P20 : P26) * j.global);
            if (UP) {
                const float other = shfl_xor(v, 1);
                if (lane < R && !(lane & 1)) out[(size_t)j.dst[t] * EH + (j.row0 + r0 + lane) / 2] = round_bf(swiglu(v, other));
            } else if (lane < R) {
                out[(size_t)j.dst[t] * H + j.row0 + r0 + lane] = v;
            }
        }
        if (t + 1 < j.n) __syncthreads();
    }
}

// With many tokens per expert: unpack the matrix to floats (times 2^-26 or 2^-20, see above) and leave the product to cuBLAS.
__device__ __forceinline__ uint4 pack_u4(ushort4 a, ushort4 b) {
    return make_uint4((unsigned)a.x | ((unsigned)a.y << 16), (unsigned)a.z | ((unsigned)a.w << 16),
                      (unsigned)b.x | ((unsigned)b.y << 16), (unsigned)b.z | ((unsigned)b.w << 16));
}
template <bool MX> __global__ void k_unpack_bf16(const uint2* w, const uint8_t* s, ushort4* out, int pieces) {
    __shared__ uint4 sm[8][64];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int base = blockIdx.x * 256; base < pieces; base += gridDim.x * 256) {
        const int warp_base = base + warp * 32, i = warp_base + lane;
        if (MX) {
            if (i < pieces) {
                const uint2 v = w[i];
                const unsigned e = s[i >> 2];
                const float f = __uint_as_float(e ? e << 23 : 0x00400000u) * P100;
                const ushort4 a = pack_bf(make_float4(e4m3<0>(v.x) * f, e4m3<1>(v.x) * f, e4m3<2>(v.x) * f, e4m3<3>(v.x) * f));
                const ushort4 b = pack_bf(make_float4(e4m3<0>(v.y) * f, e4m3<1>(v.y) * f, e4m3<2>(v.y) * f, e4m3<3>(v.y) * f));
                ((uint4*)out)[i] = pack_u4(a, b);
            }
        } else if (warp_base + 32 <= pieces) {
            const uint2 v = w[i];
            const float f = e4m3<0>(s[i]) * P120 * P100;
            const ushort4 a0 = pack_bf(make_float4(e2m1<0>(v.x) * f, e2m1<1>(v.x) * f, e2m1<2>(v.x) * f, e2m1<3>(v.x) * f));
            const ushort4 a1 = pack_bf(make_float4(e2m1<4>(v.x) * f, e2m1<5>(v.x) * f, e2m1<6>(v.x) * f, e2m1<7>(v.x) * f));
            const ushort4 b0 = pack_bf(make_float4(e2m1<0>(v.y) * f, e2m1<1>(v.y) * f, e2m1<2>(v.y) * f, e2m1<3>(v.y) * f));
            const ushort4 b1 = pack_bf(make_float4(e2m1<4>(v.y) * f, e2m1<5>(v.y) * f, e2m1<6>(v.y) * f, e2m1<7>(v.y) * f));
            sm[warp][lane * 2] = pack_u4(a0, a1);
            sm[warp][lane * 2 + 1] = pack_u4(b0, b1);
            __syncwarp();
            uint4* dst = (uint4*)out + size_t(warp_base) * 2;
            dst[lane] = sm[warp][lane];
            dst[lane + 32] = sm[warp][lane + 32];
            __syncwarp();
        } else if (i < pieces) {
            const uint2 v = w[i];
            const float f = e4m3<0>(s[i]) * P120 * P100;
            out[i * 4] = pack_bf(make_float4(e2m1<0>(v.x) * f, e2m1<1>(v.x) * f, e2m1<2>(v.x) * f, e2m1<3>(v.x) * f));
            out[i * 4 + 1] = pack_bf(make_float4(e2m1<4>(v.x) * f, e2m1<5>(v.x) * f, e2m1<6>(v.x) * f, e2m1<7>(v.x) * f));
            out[i * 4 + 2] = pack_bf(make_float4(e2m1<0>(v.y) * f, e2m1<1>(v.y) * f, e2m1<2>(v.y) * f, e2m1<3>(v.y) * f));
            out[i * 4 + 3] = pack_bf(make_float4(e2m1<4>(v.y) * f, e2m1<5>(v.y) * f, e2m1<6>(v.y) * f, e2m1<7>(v.y) * f));
        }
    }
}
template <bool MX> __global__ void k_unpack_f32(const uint2* w, const uint8_t* s, float4* out, int pieces) {
    __shared__ float4 sm[8][MX ? 64 : 128];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int base = blockIdx.x * 256; base < pieces; base += gridDim.x * 256) {
        const int warp_base = base + warp * 32, i = warp_base + lane;
        if (warp_base + 32 <= pieces) {
            const uint2 v = w[i];
            if (MX) {
                const unsigned e = s[i >> 2];
                const float f = __uint_as_float(e ? e << 23 : 0x00400000u) * P100;
                sm[warp][lane * 2] = make_float4(e4m3<0>(v.x) * f, e4m3<1>(v.x) * f, e4m3<2>(v.x) * f, e4m3<3>(v.x) * f);
                sm[warp][lane * 2 + 1] = make_float4(e4m3<0>(v.y) * f, e4m3<1>(v.y) * f, e4m3<2>(v.y) * f, e4m3<3>(v.y) * f);
                __syncwarp();
                float4* dst = out + size_t(warp_base) * 2;
                dst[lane] = sm[warp][lane];
                dst[lane + 32] = sm[warp][lane + 32];
                __syncwarp();
            } else {
                const float f = e4m3<0>(s[i]) * P120 * P100;
                sm[warp][lane * 4] = make_float4(e2m1<0>(v.x) * f, e2m1<1>(v.x) * f, e2m1<2>(v.x) * f, e2m1<3>(v.x) * f);
                sm[warp][lane * 4 + 1] = make_float4(e2m1<4>(v.x) * f, e2m1<5>(v.x) * f, e2m1<6>(v.x) * f, e2m1<7>(v.x) * f);
                sm[warp][lane * 4 + 2] = make_float4(e2m1<0>(v.y) * f, e2m1<1>(v.y) * f, e2m1<2>(v.y) * f, e2m1<3>(v.y) * f);
                sm[warp][lane * 4 + 3] = make_float4(e2m1<4>(v.y) * f, e2m1<5>(v.y) * f, e2m1<6>(v.y) * f, e2m1<7>(v.y) * f);
                __syncwarp();
                float4* dst = out + size_t(warp_base) * 4;
                dst[lane] = sm[warp][lane];
                dst[lane + 32] = sm[warp][lane + 32];
                dst[lane + 64] = sm[warp][lane + 64];
                dst[lane + 96] = sm[warp][lane + 96];
                __syncwarp();
            }
        } else if (i < pieces) {
            const uint2 v = w[i];
            if (MX) {
                const unsigned e = s[i >> 2];
                const float f = __uint_as_float(e ? e << 23 : 0x00400000u) * P100;
                out[i * 2] = make_float4(e4m3<0>(v.x) * f, e4m3<1>(v.x) * f, e4m3<2>(v.x) * f, e4m3<3>(v.x) * f);
                out[i * 2 + 1] = make_float4(e4m3<0>(v.y) * f, e4m3<1>(v.y) * f, e4m3<2>(v.y) * f, e4m3<3>(v.y) * f);
            } else {
                const float f = e4m3<0>(s[i]) * P120 * P100;
                out[i * 4] = make_float4(e2m1<0>(v.x) * f, e2m1<1>(v.x) * f, e2m1<2>(v.x) * f, e2m1<3>(v.x) * f);
                out[i * 4 + 1] = make_float4(e2m1<4>(v.x) * f, e2m1<5>(v.x) * f, e2m1<6>(v.x) * f, e2m1<7>(v.x) * f);
                out[i * 4 + 2] = make_float4(e2m1<0>(v.y) * f, e2m1<1>(v.y) * f, e2m1<2>(v.y) * f, e2m1<3>(v.y) * f);
                out[i * 4 + 3] = make_float4(e2m1<4>(v.y) * f, e2m1<5>(v.y) * f, e2m1<6>(v.y) * f, e2m1<7>(v.y) * f);
            }
        }
    }
}
__device__ __forceinline__ void put(float4* out, size_t i, float4 v) { out[i] = v; }
__device__ __forceinline__ void put(ushort4* out, size_t i, float4 v) { out[i] = pack_bf(v); }
// Collects the inputs of one expert's tokens. An entry is token * 8 + rank; the up projection reads by token, the down one by entry.
// The next three serve several experts in one launch of gemm64. Every 64 rows of a group belong to one expert.
struct GroupTiles {
    struct Tile { int from, n; float up, down; } tile[64]; // its rows are entries[from .. from + n); factors of the two sums
};
// out[k, r] = weight[r, k] without its constant factor. NVFP4: as half floats, which is exact: an E2M1 value times an E4M3 scale has at most
// 6 significant bits and is 0 or between 2^-10 and 2^12. Texture reads turn it into floats at no cost. MXFP8: as floats.
template <bool MX> __global__ void k_unpack_t(const uint8_t* __restrict__ w, const uint8_t* __restrict__ s, void* __restrict__ to, int cols, int stride) {
    typedef typename std::conditional<MX, float, __half>::type T;
    typedef typename std::conditional<MX, float4, uint2>::type T4;
    __shared__ __align__(16) T tile[64][128];
    T* out = (T*)to;
    constexpr int V = MX ? 16 : 32, LOADS = 128 * 64 / V / 256; // V: values per load
    const int r0 = blockIdx.y * 128, k0 = blockIdx.x * 64;
    #pragma unroll
    for (int j = 0; j < LOADS; ++j) {
        const int i = threadIdx.x + 256 * j, q = i % (64 / V), r = i / (64 / V), k = q * V;
        const size_t at = (size_t)(r0 + r) * cols + k0 + k;
        const uint4 c = __ldg((const uint4*)(w + (MX ? at : at / 2)));
        const unsigned v[4] = {c.x, c.y, c.z, c.w};
        if (MX) {
            const unsigned e = __ldg(s + at / 32);
            const float f = __uint_as_float(e ? e << 23 : 0x00400000u) * P100;
            #pragma unroll
            for (int a = 0; a < 4; ++a) {
                tile[k + a * 4][r] = e4m3<0>(v[a]) * f; tile[k + a * 4 + 1][r] = e4m3<1>(v[a]) * f;
                tile[k + a * 4 + 2][r] = e4m3<2>(v[a]) * f; tile[k + a * 4 + 3][r] = e4m3<3>(v[a]) * f;
            }
        } else {
            const unsigned e = __ldg((const unsigned short*)(s + at / 16));
            const float f[2] = {e4m3<0>(e & 0xff) * P120 * P100, e4m3<0>(e >> 8) * P120 * P100}; // P26 only after the product: 2^126 times a scale overflows
            #pragma unroll
            for (int a = 0; a < 4; ++a) {
                const float g = f[a >> 1];
                __half* t = (__half*)&tile[k + a * 8][r];
                t[0] = __float2half_rn(e2m1<0>(v[a]) * g * P26); t[128] = __float2half_rn(e2m1<1>(v[a]) * g * P26);
                t[256] = __float2half_rn(e2m1<2>(v[a]) * g * P26); t[384] = __float2half_rn(e2m1<3>(v[a]) * g * P26);
                t[512] = __float2half_rn(e2m1<4>(v[a]) * g * P26); t[640] = __float2half_rn(e2m1<5>(v[a]) * g * P26);
                t[768] = __float2half_rn(e2m1<6>(v[a]) * g * P26); t[896] = __float2half_rn(e2m1<7>(v[a]) * g * P26);
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = threadIdx.x + 256 * j, k = i >> 5;
        ((T4*)(out + (size_t)(k0 + k) * stride + r0))[i & 31] = ((const T4*)tile[k])[i & 31];
    }
}
__global__ void k_gather_t(const float* __restrict__ in, const int* __restrict__ entries, GroupTiles g, bool by_token, int cols, float* __restrict__ out, int stride) {
    __shared__ __align__(8) unsigned short tile[64][64];
    __shared__ int entry[64];
    const int k0 = blockIdx.x * 64, from = g.tile[blockIdx.y].from, n = g.tile[blockIdx.y].n;
    if (threadIdx.x < 64) entry[threadIdx.x] = threadIdx.x < n ? entries[from + threadIdx.x] : -1;
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = threadIdx.x + 256 * j, r = i >> 4, q = i & 15, e = entry[r];
        ushort4 v = make_ushort4(0, 0, 0, 0);
        if (e >= 0) v = pack_bf(round_bf(__ldg((const float4*)(in + (size_t)(by_token ? e / 8 : e) * cols + k0) + q)));
        tile[q * 4][r] = v.x; tile[q * 4 + 1][r] = v.y; tile[q * 4 + 2][r] = v.z; tile[q * 4 + 3][r] = v.w;
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = threadIdx.x + 256 * j, k = i >> 4, r = (i & 15) * 4;
        const uint2 v = *(const uint2*)&tile[k][r];
        ((float4*)(out + (size_t)(k0 + k) * stride + blockIdx.y * 64))[i & 15] =
            make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
    }
}
__global__ void k_scatter_t(const float* __restrict__ y, const int* __restrict__ entries, GroupTiles g, bool up, float* __restrict__ out) {
    const int t = blockIdx.x / 64, i0 = blockIdx.x % 64;
    if (i0 >= g.tile[t].n) return;
    const size_t e = entries[g.tile[t].from + i0];
    const float a = up ? g.tile[t].up : g.tile[t].down;
    const float4* v = (const float4*)(y + (size_t)blockIdx.x * H);
    for (int i = threadIdx.x; i < H / 4; i += 256) {
        const float4 x = v[i], p = round_bf(make_float4(x.x * a, x.y * a, x.z * a, x.w * a));
        if (up) ((float2*)(out + e * EH))[i] = make_float2(round_bf(swiglu(p.x, p.y)), round_bf(swiglu(p.z, p.w)));
        else ((float4*)(out + e * H))[i] = p;
    }
}
// Rows of BF16 in the host's memory to rows entries[row] of out
__global__ void k_from_host(const ushort4* __restrict__ in, const int* __restrict__ entries, float* __restrict__ out) {
    const size_t e = entries[blockIdx.x];
    for (int i = threadIdx.x; i < H / 4; i += 192) {
        const ushort4 v = in[(size_t)blockIdx.x * (H / 4) + i];
        ((float4*)(out + e * H))[i] = make_float4(__uint_as_float((unsigned)v.x << 16), __uint_as_float((unsigned)v.y << 16),
                                                 __uint_as_float((unsigned)v.z << 16), __uint_as_float((unsigned)v.w << 16));
    }
}
template <class T> __global__ void k_gather(const float* in, const int* entries, bool by_token, int cols, T* out) {
    const int e = entries[blockIdx.x];
    const float4* x = (const float4*)(in + (size_t)(by_token ? e / 8 : e) * cols);
    for (int i = threadIdx.x; i < cols / 4; i += 256) put(out, (size_t)blockIdx.x * (cols / 4) + i, round_bf(x[i]));
}
__global__ void k_scatter(const float* y, const int* entries, bool up, int row0, int rows, float* out) {
    const size_t e = entries[blockIdx.x];
    const float* v = y + (size_t)blockIdx.x * rows;
    if (up) {
        const float2* v2 = (const float2*)v;
        for (int i = threadIdx.x; i < rows / 2; i += 256) {
            const float2 p = v2[i];
            out[e * EH + row0 / 2 + i] = round_bf(swiglu(round_bf(p.x), round_bf(p.y)));
        }
    } else {
        const float4* v4 = (const float4*)v;
        float4* dst = (float4*)(out + e * H + row0);
        for (int i = threadIdx.x; i < rows / 4; i += 256) dst[i] = round_bf(v4[i]);
    }
}

// On-device top-8 routing: 1 block of 128 threads per token. Writes ascending expert IDs and normalized weights.
__global__ void k_route(const float* logits, const float* bias, int* chosen, float* weights) {
    __shared__ float s_score[128], w_val[4];
    __shared__ int w_idx[4], bad;
    const int t = blockIdx.x, e = threadIdx.x, lane = e & 31, warp = e >> 5;
    if (e == 0) bad = 0;
    const float sc = 1.f / (1.f + expf(-logits[size_t(t) * 128 + e]));
    if (!(sc >= 0.f)) bad = 1;
    s_score[e] = sc;
    float r = sc + bias[e];
    __syncthreads();
    int top_e[8];
    float top_s[8];
    for (int k = 0; k < 8; ++k) {
        float bv = r;
        int bi = e;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = shfl_xor(bv, o);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
            const int oi = __shfl_xor(bi, o);
#else
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
#endif
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { w_val[warp] = bv; w_idx[warp] = bi; }
        __syncthreads();
        if (e == 0) {
            float mv = w_val[0];
            int mi = w_idx[0];
            for (int w = 1; w < 4; ++w)
                if (w_val[w] > mv || (w_val[w] == mv && w_idx[w] < mi)) { mv = w_val[w]; mi = w_idx[w]; }
            w_idx[0] = mi;
            top_e[k] = mi;
            top_s[k] = s_score[mi];
        }
        __syncthreads();
        if (e == w_idx[0]) r = -INFINITY;
        if (k + 1 < 8) __syncthreads();
    }
    if (e != 0) return;
    if (bad) { chosen[t * 8] = -1; return; }
    float sum = 1e-20f;
    for (int k = 0; k < 8; ++k) sum += top_s[k];
    for (int i = 1; i < 8; ++i) {
        const int ke = top_e[i];
        const float ks = top_s[i];
        int j = i - 1;
        while (j >= 0 && top_e[j] > ke) { top_e[j + 1] = top_e[j]; top_s[j + 1] = top_s[j]; --j; }
        top_e[j + 1] = ke;
        top_s[j + 1] = ks;
    }
    for (int k = 0; k < 8; ++k) {
        chosen[t * 8 + k] = top_e[k];
        weights[t * 8 + k] = 8.f * top_s[k] / sum;
    }
}

// out[t] = sum over the 8 experts in ascending order
__global__ void k_combine(const float* parts, const float* weights, float* out) {
    const size_t t = blockIdx.x;
    __shared__ float w[8];
    if (threadIdx.x < 8) w[threadIdx.x] = weights[t * 8 + threadIdx.x];
    __syncthreads();
    const float4* p = (const float4*)(parts + t * 8 * H);
    float4* dst = (float4*)(out + t * H);
    for (int i = threadIdx.x; i < H / 4; i += 256) {
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int k = 0; k < 8; ++k) {
            const float4 v = __ldg(p + k * (H / 4) + i);
            const float wk = w[k];
            s.x += v.x * wk; s.y += v.y * wk; s.z += v.z * wk; s.w += v.w * wk;
        }
        dst[i] = round_bf(s);
    }
}

// Fused NVFP4 tiled FP32 GEMM for non-BF16-tensor-core GPUs.
// Decodes E2M1 weights directly into double-buffered shared memory with coalesced uint4 loads,
// fuses gather and scatter/SwiGLU epilogue, and batches multiple experts in one grid.
template <int BM, int BN, int TM, int TN, bool UP>
__global__ void __launch_bounds__(256, (TM * TN == 64 ? 2 : 3))
k_nvfp4_fused(const FusedExp* __restrict__ exps, int num_exps,
              const float* __restrict__ in, const int* __restrict__ entries,
              float* __restrict__ out, int K) {
    constexpr int BK = 16, AM = TM / 4, AN = TN / 4;
    __shared__ __align__(16) float As[2][BK][BM];
    __shared__ __align__(16) float Bs[2][BK][BN];
    __shared__ __align__(16) int s_ent[BN];

    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int exp_tile = blockIdx.y, row_tile = blockIdx.x;
    int lo = 0, hi = num_exps - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (exps[mid].tile_start <= exp_tile) lo = mid;
        else hi = mid - 1;
    }
    const FusedExp ex = exps[lo];
    const int n0 = (exp_tile - ex.tile_start) * BN, m0 = row_tile * BM, n_valid = min(BN, ex.n - n0);

    if (tid < BN) {
        if (tid < n_valid) {
            const int e = entries[ex.ent_off + n0 + tid];
            s_ent[tid] = UP ? (e / 8) : e;
        } else s_ent[tid] = -1;
    }
    __syncthreads();

    const int pieces_k = K >> 4;
    const int a_row = tid >> 1, a_sub = tid & 1;
    const uint4* w_base = (const uint4*)(ex.w + size_t(m0 + a_row) * (size_t(pieces_k) * 8)) + a_sub;
    const unsigned short* s_base = (const unsigned short*)(ex.s + size_t(m0 + a_row) * pieces_k) + a_sub;

    constexpr int B_PER_TH = BN / 64;
    const float* b_row_ptr[B_PER_TH];
#pragma unroll
    for (int q = 0; q < B_PER_TH; ++q) {
        const int idx = tid + q * 256;
        const int tok = s_ent[idx >> 2];
        b_row_ptr[q] = tok >= 0 ? (in + size_t(tok) * K + ((idx & 3) << 2)) : nullptr;
    }

    uint4 a_vec;
    unsigned a_sc2;
    float4 b_raw[B_PER_TH];
    auto issue_a = [&](int kb) { a_vec = __ldg(w_base + (kb >> 1)); a_sc2 = __ldg(s_base + (kb >> 1)); };
    auto issue_b = [&](int kb) {
        const int b_k0 = kb << 4;
#pragma unroll
        for (int q = 0; q < B_PER_TH; ++q)
            b_raw[q] = b_row_ptr[q] ? __ldg((const float4*)(b_row_ptr[q] + b_k0)) : make_float4(0.f, 0.f, 0.f, 0.f);
    };
    auto store_a = [&](int buf, int kb) {
        if (((kb >> 1) & 1) == a_sub) {
            const bool hi_p = (kb & 1) != 0;
            const uint2 v = hi_p ? make_uint2(a_vec.z, a_vec.w) : make_uint2(a_vec.x, a_vec.y);
            const unsigned sb = hi_p ? (a_sc2 >> 8) : (a_sc2 & 0xffu);
            const float sc = e4m3<0>(sb) * P120 * P100;
            As[buf][0][a_row] = e2m1<0>(v.x) * sc; As[buf][1][a_row] = e2m1<1>(v.x) * sc;
            As[buf][2][a_row] = e2m1<2>(v.x) * sc; As[buf][3][a_row] = e2m1<3>(v.x) * sc;
            As[buf][4][a_row] = e2m1<4>(v.x) * sc; As[buf][5][a_row] = e2m1<5>(v.x) * sc;
            As[buf][6][a_row] = e2m1<6>(v.x) * sc; As[buf][7][a_row] = e2m1<7>(v.x) * sc;
            As[buf][8][a_row] = e2m1<0>(v.y) * sc; As[buf][9][a_row] = e2m1<1>(v.y) * sc;
            As[buf][10][a_row] = e2m1<2>(v.y) * sc; As[buf][11][a_row] = e2m1<3>(v.y) * sc;
            As[buf][12][a_row] = e2m1<4>(v.y) * sc; As[buf][13][a_row] = e2m1<5>(v.y) * sc;
            As[buf][14][a_row] = e2m1<6>(v.y) * sc; As[buf][15][a_row] = e2m1<7>(v.y) * sc;
        }
    };
    auto store_b = [&](int buf) {
#pragma unroll
        for (int q = 0; q < B_PER_TH; ++q) {
            const int idx = tid + q * 256, n = idx >> 2, k4 = (idx & 3) << 2;
            const float4 v = b_raw[q];
            Bs[buf][k4 + 0][n] = v.x; Bs[buf][k4 + 1][n] = v.y;
            Bs[buf][k4 + 2][n] = v.z; Bs[buf][k4 + 3][n] = v.w;
        }
    };

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.f;

    issue_a(0); issue_b(0); store_a(0, 0); store_b(0);
    __syncthreads();
    const int a_off0 = ty * 4, b_off0 = tx * 4;
    int buf = 0;
    for (int kb = 0; kb < pieces_k; ++kb) {
        if (kb + 1 < pieces_k) {
            if (((kb + 1) & 3) == 0) issue_a(kb + 1);
            issue_b(kb + 1);
        }
        const float* ap = &As[buf][0][a_off0];
        const float* bp = &Bs[buf][0][b_off0];
        float a_reg[2][TM], b_reg[2][TN];
        auto load_ab = [&](int k, int slot) {
#pragma unroll
            for (int p = 0; p < AM; ++p) {
                const float4 av = *(const float4*)(ap + k * BM + p * 64);
                a_reg[slot][p * 4 + 0] = av.x; a_reg[slot][p * 4 + 1] = av.y;
                a_reg[slot][p * 4 + 2] = av.z; a_reg[slot][p * 4 + 3] = av.w;
            }
#pragma unroll
            for (int q = 0; q < AN; ++q) {
                const float4 bv = *(const float4*)(bp + k * BN + q * 64);
                b_reg[slot][q * 4 + 0] = bv.x; b_reg[slot][q * 4 + 1] = bv.y;
                b_reg[slot][q * 4 + 2] = bv.z; b_reg[slot][q * 4 + 3] = bv.w;
            }
        };
        load_ab(0, 0);
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            const int rc = k & 1, rn = rc ^ 1;
            if (k + 1 < BK) load_ab(k + 1, rn);
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = fmaf(a_reg[rc][i], b_reg[rc][j], acc[i][j]);
        }
        if (kb + 1 < pieces_k) {
            const int next = buf ^ 1;
            store_a(next, kb + 1);
            store_b(next);
            __syncthreads();
            buf = next;
        }
    }
    const float alpha = P26 * ex.global;
#pragma unroll
    for (int q = 0; q < AN; ++q) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = b_off0 + q * 64 + j;
            if (n >= n_valid) continue;
            const int entry = entries[ex.ent_off + n0 + n];
            const int jj = q * 4 + j;
#pragma unroll
            for (int p = 0; p < AM; ++p) {
                const int row = ex.row0 + m0 + a_off0 + p * 64;
                if (UP) {
                    float* dst = out + size_t(entry) * EH + row / 2;
                    dst[0] = round_bf(swiglu(round_bf(acc[p * 4 + 0][jj] * alpha), round_bf(acc[p * 4 + 1][jj] * alpha)));
                    dst[1] = round_bf(swiglu(round_bf(acc[p * 4 + 2][jj] * alpha), round_bf(acc[p * 4 + 3][jj] * alpha)));
                } else {
                    float* dst = out + size_t(entry) * H + row;
                    dst[0] = round_bf(acc[p * 4 + 0][jj] * alpha); dst[1] = round_bf(acc[p * 4 + 1][jj] * alpha);
                    dst[2] = round_bf(acc[p * 4 + 2][jj] * alpha); dst[3] = round_bf(acc[p * 4 + 3][jj] * alpha);
                }
            }
        }
    }
}

template <bool UP>
__global__ void __launch_bounds__(128, 4)
k_nvfp4_64x32(const FusedExp* __restrict__ exps, int num_exps,
              const float* __restrict__ in, const int* __restrict__ entries,
              float* __restrict__ out, int K) {
    constexpr int BM = 64, BN = 32, BK = 16;
    __shared__ __align__(16) float As[2][BK][BM];
    __shared__ __align__(16) float Bs[2][BK][BN];
    __shared__ __align__(16) int s_ent[BN];

    const int tid = threadIdx.x, tx = tid & 7, ty = tid >> 3;
    const int exp_tile = blockIdx.y, row_tile = blockIdx.x;
    int lo = 0, hi = num_exps - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (exps[mid].tile_start <= exp_tile) lo = mid;
        else hi = mid - 1;
    }
    const FusedExp ex = exps[lo];
    const int n0 = (exp_tile - ex.tile_start) * BN, m0 = row_tile * BM, n_valid = min(BN, ex.n - n0);
    if (tid < BN) {
        if (tid < n_valid) { const int e = entries[ex.ent_off + n0 + tid]; s_ent[tid] = UP ? (e / 8) : e; }
        else s_ent[tid] = -1;
    }
    __syncthreads();

    const int pieces_k = K >> 4;
    const int a_half = tid >> 6, a_row = tid & 63;
    const unsigned* w_ptr = (const unsigned*)(ex.w + size_t(m0 + a_row) * (size_t(pieces_k) * 8)) + a_half;
    const uint8_t*  s_ptr = ex.s + size_t(m0 + a_row) * pieces_k;
    const int bn = tid >> 2, bk4 = (tid & 3) << 2;
    const int b_tok = s_ent[bn];
    const float* b_ptr = b_tok >= 0 ? (in + size_t(b_tok) * K + bk4) : nullptr;

    unsigned a_word, a_sc;
    float4 b_raw;
    auto issue = [&](int kb) {
        a_word = __ldg(w_ptr + kb * 2);
        a_sc   = __ldg(s_ptr + kb);
        b_raw  = b_ptr ? __ldg((const float4*)(b_ptr + (kb << 4))) : make_float4(0.f, 0.f, 0.f, 0.f);
    };
    auto store = [&](int buf) {
        const float sc = e4m3<0>(a_sc) * P120 * P100;
        const int kb = a_half << 3;
        As[buf][kb + 0][a_row] = e2m1<0>(a_word) * sc; As[buf][kb + 1][a_row] = e2m1<1>(a_word) * sc;
        As[buf][kb + 2][a_row] = e2m1<2>(a_word) * sc; As[buf][kb + 3][a_row] = e2m1<3>(a_word) * sc;
        As[buf][kb + 4][a_row] = e2m1<4>(a_word) * sc; As[buf][kb + 5][a_row] = e2m1<5>(a_word) * sc;
        As[buf][kb + 6][a_row] = e2m1<6>(a_word) * sc; As[buf][kb + 7][a_row] = e2m1<7>(a_word) * sc;
        const float4 v = b_raw;
        Bs[buf][bk4 + 0][bn] = v.x; Bs[buf][bk4 + 1][bn] = v.y;
        Bs[buf][bk4 + 2][bn] = v.z; Bs[buf][bk4 + 3][bn] = v.w;
    };

    float acc[4][4] = {};
    issue(0); store(0); __syncthreads();
    int buf = 0;
    for (int kb = 0; kb < pieces_k; ++kb) {
        if (kb + 1 < pieces_k) issue(kb + 1);
        float a_reg[2][4], b_reg[2][4];
        auto ld = [&](int k, int s) {
            const float4 av = *(const float4*)&As[buf][k][ty * 4];
            const float4 bv = *(const float4*)&Bs[buf][k][tx * 4];
            a_reg[s][0]=av.x; a_reg[s][1]=av.y; a_reg[s][2]=av.z; a_reg[s][3]=av.w;
            b_reg[s][0]=bv.x; b_reg[s][1]=bv.y; b_reg[s][2]=bv.z; b_reg[s][3]=bv.w;
        };
        ld(0, 0);
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            const int c = k & 1, nx = c ^ 1;
            if (k + 1 < BK) ld(k + 1, nx);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(a_reg[c][i], b_reg[c][j], acc[i][j]);
        }
        if (kb + 1 < pieces_k) {
            store(buf ^ 1);
            __syncthreads();
            buf ^= 1;
        }
    }
    const float alpha = P26 * ex.global;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int n = tx * 4 + j;
        if (n >= n_valid) continue;
        const int entry = entries[ex.ent_off + n0 + n];
        const int row = ex.row0 + m0 + ty * 4;
        if (UP) {
            float* dst = out + size_t(entry) * EH + row / 2;
            dst[0] = round_bf(swiglu(round_bf(acc[0][j] * alpha), round_bf(acc[1][j] * alpha)));
            dst[1] = round_bf(swiglu(round_bf(acc[2][j] * alpha), round_bf(acc[3][j] * alpha)));
        } else {
            float* dst = out + size_t(entry) * H + row;
            dst[0] = round_bf(acc[0][j] * alpha); dst[1] = round_bf(acc[1][j] * alpha);
            dst[2] = round_bf(acc[2][j] * alpha); dst[3] = round_bf(acc[3][j] * alpha);
        }
    }
}
// Small-B BF16 dense GEMM tiled along K (16 threads/row, 16 rows/block, coalesced uint2 loads).
// Template parameter NB gives compile-time unrolling and zero stack spills.
template <int NB>
__global__ void k_bf16_gemm_small(const unsigned short* __restrict__ W, int rows, int cols,
                                  const float* __restrict__ x, float* __restrict__ out, int B) {
    constexpr int BK = 512;
    __shared__ float4 xs[NB][BK / 4];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 16 + warp * 2 + (lane >> 4);
    float acc[NB];
#pragma unroll
    for (int t = 0; t < NB; ++t) acc[t] = 0.f;
    for (int k0 = 0; k0 < cols; k0 += BK) {
        const int kn = min(BK, cols - k0) / 4;
        for (int idx = threadIdx.x; idx < B * kn; idx += 256) {
            const int t = idx / kn, c = idx % kn;
            xs[t][c] = round_bf(((const float4*)(x + size_t(t) * cols + k0))[c]);
        }
        __syncthreads();
        if (row < rows) {
            const uint2* w = (const uint2*)(W + size_t(row) * cols + k0);
            for (int c = lane & 15; c < kn; c += 16) {
                const uint2 v = __ldg(w + c);
                const float w0 = __uint_as_float(v.x << 16), w1 = __uint_as_float(v.x & 0xffff0000u);
                const float w2 = __uint_as_float(v.y << 16), w3 = __uint_as_float(v.y & 0xffff0000u);
#pragma unroll
                for (int t = 0; t < NB; ++t) {
                    if (t < B) {
                        const float4 a = xs[t][c];
                        acc[t] = fmaf(w0, a.x, acc[t]);
                        acc[t] = fmaf(w1, a.y, acc[t]);
                        acc[t] = fmaf(w2, a.z, acc[t]);
                        acc[t] = fmaf(w3, a.w, acc[t]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (row >= rows) return;
#pragma unroll
    for (int t = 0; t < NB; ++t) {
        if (t < B) {
            const float s = lane_sum<16>(acc[t]);
            if ((lane & 15) == 0) out[size_t(t) * rows + row] = s;
        }
    }
}

static inline void launch_bf16_small(const unsigned short* W, int rows, int cols, const float* x, float* out, int B, cudaStream_t s) {
    const int blocks = (rows + 15) / 16;
    if (B <= 1) k_bf16_gemm_small<1><<<blocks, 256, 0, s>>>(W, rows, cols, x, out, B);
    else if (B <= 2) k_bf16_gemm_small<2><<<blocks, 256, 0, s>>>(W, rows, cols, x, out, B);
    else if (B <= 4) k_bf16_gemm_small<4><<<blocks, 256, 0, s>>>(W, rows, cols, x, out, B);
    else k_bf16_gemm_small<8><<<blocks, 256, 0, s>>>(W, rows, cols, x, out, B);
}

__global__ void k_mtp_mix_norm(const float* __restrict__ f0, const float* __restrict__ f1,
                               const float* __restrict__ f2, const float* __restrict__ f3,
                               float a0, float a1, float a2, float a3,
                               const unsigned short* __restrict__ weight, float* __restrict__ out) {
    __shared__ float tmp[8];
    const size_t base = size_t(blockIdx.x) * (H / 4);
    float4* o = (float4*)out + base;
    float s = 0.f;
    for (int i = threadIdx.x; i < H / 4; i += 256) {
        const float4 v0 = ((const float4*)f0)[base + i], v1 = ((const float4*)f1)[base + i];
        const float4 v2 = ((const float4*)f2)[base + i], v3 = ((const float4*)f3)[base + i];
        const float4 r = make_float4(a0 * v0.x + a1 * v1.x + a2 * v2.x + a3 * v3.x,
                                     a0 * v0.y + a1 * v1.y + a2 * v2.y + a3 * v3.y,
                                     a0 * v0.z + a1 * v1.z + a2 * v2.z + a3 * v3.z,
                                     a0 * v0.w + a1 * v1.w + a2 * v2.w + a3 * v3.w);
        o[i] = r;
        s += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
    }
    const float scale = 1.f / sqrtf(block_sum(s, tmp) / H + EPS);
    for (int i = threadIdx.x; i < H / 4; i += 256) {
        const float4 r = o[i];
        const ushort4 w = __ldg((const ushort4*)weight + i);
        o[i] = make_float4(r.x * scale * bf(w.x), r.y * scale * bf(w.y), r.z * scale * bf(w.z), r.w * scale * bf(w.w));
    }
}

__global__ void k_mtp_norm_rope(float* __restrict__ q, const float* __restrict__ v_in,
                                const unsigned short* __restrict__ norm_w, const float* __restrict__ inv_freq,
                                __half* __restrict__ kv_k, __half* __restrict__ kv_v,
                                int nheads, int start_pos, int ring_mask, bool store_kv) {
    __shared__ float s_x[HD], tmp[4];
    const int t = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    const int stride = nheads * HD;
    float* p = q + size_t(t) * stride + h * HD;
    const float x = p[d];
    const float sq = lane_sum<32>(x * x);
    if ((d & 31) == 0) tmp[d >> 5] = sq;
    __syncthreads();
    const float scale = 1.f / sqrtf((tmp[0] + tmp[1] + tmp[2] + tmp[3]) / HD + EPS);
    s_x[d] = x * scale * bf(__ldg(norm_w + d));
    __syncthreads();
    const int pos_t = start_pos + t;
    const int half = HD / 2;
    const int dd = d < half ? d : d - half;
    const float ang = float(pos_t) * __ldg(inv_freq + dd);
    const float c = cosf(ang), s = sinf(ang);
    const float y = d < half ? (s_x[d] * c - s_x[d + half] * s) : (s_x[d] * c + s_x[d - half] * s);
    if (store_kv) {
        const size_t slot = size_t(ring_mask ? (pos_t & ring_mask) : pos_t) * KVD + h * HD + d;
        kv_k[slot] = __float2half_rn(y);
        kv_v[slot] = __float2half_rn(v_in[size_t(t) * KVD + h * HD + d]);
    } else {
        p[d] = y;
    }
}

__global__ void k_mtp_bi_attn(const float* __restrict__ Q, const __half* __restrict__ ck, const __half* __restrict__ cv,
                              float* __restrict__ out, int kv_start, int kv_end, int ring_mask) {
    __shared__ float4 part[8][32];
    __shared__ float top[8], total[8];
    const int t = blockIdx.y, h = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const size_t row = size_t(t) * NH + h;
    const float4 q = ((const float4*)(Q + row * HD))[lane];
    const size_t head = size_t(h / 3) * 32 + lane;
    float m = -1e30f, l = 0.f;
    float4 o = make_float4(0, 0, 0, 0);
    for (int p = kv_start + warp; p < kv_end; p += 8) {
        const size_t slot = size_t(ring_mask ? (p & ring_mask) : p) * (KVD / 4) + head;
        const float4 k = from_half(((const uint2*)ck)[slot]);
        const float4 v = from_half(((const uint2*)cv)[slot]);
        const float s = lane_sum<32>(q.x * k.x + q.y * k.y + q.z * k.z + q.w * k.w) * 0.08838834764831845f;
        if (s > m) {
            const float a = l > 0.f ? expf(m - s) : 0.f;
            l = l * a + 1.f; m = s;
            o.x = o.x * a + v.x; o.y = o.y * a + v.y; o.z = o.z * a + v.z; o.w = o.w * a + v.w;
        } else {
            const float a = expf(s - m);
            l += a;
            o.x += v.x * a; o.y += v.y * a; o.z += v.z * a; o.w += v.w * a;
        }
    }
    part[warp][lane] = o;
    if (lane == 0) { top[warp] = m; total[warp] = l; }
    __syncthreads();
    if (warp) return;
    for (int w = 1; w < 8; ++w) m = fmaxf(m, top[w]);
    o = make_float4(0, 0, 0, 0); l = 0.f;
    for (int w = 0; w < 8; ++w) {
        const float a = total[w] > 0.f ? expf(top[w] - m) : 0.f;
        const float4 v = part[w][lane];
        l += total[w] * a;
        o.x += v.x * a; o.y += v.y * a; o.z += v.z * a; o.w += v.w * a;
    }
    const float inv = 1.f / l;
    ((float4*)(out + row * HD))[lane] = make_float4(o.x * inv, o.y * inv, o.z * inv, o.w * inv);
}

__global__ void k_mtp_silu_mul(float* __restrict__ g, const float* __restrict__ u, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        const float gv = g[i];
        g[i] = (gv / (1.f + expf(-gv))) * u[i];
    }
}
__global__ void k_mtp_res_add_norm(float* __restrict__ res, const float* __restrict__ add,
                                   const unsigned short* __restrict__ w, float* __restrict__ out) {
    __shared__ float tmp[8];
    const size_t base = size_t(blockIdx.x) * (H / 4);
    float4* r = (float4*)res + base;
    const float4* a = (const float4*)add + base;
    float4* o = (float4*)out + base;
    float s = 0.f;
    for (int i = threadIdx.x; i < H / 4; i += 256) {
        float4 v = r[i];
        const float4 av = a[i];
        v.x += av.x; v.y += av.y; v.z += av.z; v.w += av.w;
        r[i] = v;
        s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float scale = 1.f / sqrtf(block_sum(s, tmp) / H + EPS);
    for (int i = threadIdx.x; i < H / 4; i += 256) {
        const float4 v = r[i];
        const ushort4 wv = __ldg((const ushort4*)w + i);
        o[i] = make_float4(v.x * scale * bf(wv.x), v.y * scale * bf(wv.y), v.z * scale * bf(wv.z), v.w * scale * bf(wv.w));
    }
}
__global__ void k_mtp_gru(const float* __restrict__ raw, const float* __restrict__ ctx, const float* __restrict__ bias,
                          float* __restrict__ state, float* __restrict__ latent) {
    const int r = threadIdx.x; // 256
    const float g = 1.f / (1.f + expf(-(raw[r] + ctx[r] + bias[r])));
    const float c = tanhf(raw[256 + r] + ctx[256 + r] + bias[256 + r]);
    state[r] = g * state[r] + (1.f - g) * c;
    latent[r] = tanhf(raw[512 + r] + ctx[512 + r] + bias[512 + r]);
}
__global__ void k_mtp_fill_block(const float* __restrict__ anchor, const float* __restrict__ mask_e, float* __restrict__ out, int B) {
    const int t = blockIdx.x, i = threadIdx.x;
    const float* src = t == 0 ? anchor : mask_e;
    for (int c = i; c < H; c += 256) out[size_t(t) * H + c] = src[c];
}
__global__ void k_mtp_concat_ctx(const float* __restrict__ h, const float* __restrict__ f_rnn, float* __restrict__ out) {
    const int s = blockIdx.x, i = threadIdx.x;
    for (int c = i; c < H; c += 256) {
        out[size_t(s) * 2 * H + c] = h[size_t(s) * H + c];
        out[size_t(s) * 2 * H + H + c] = f_rnn[c];
    }
}
__global__ void k_mtp_argmax_blocks(const float* __restrict__ base, const float* __restrict__ fbias,
                                    const uint4* __restrict__ fw, const float* __restrict__ latent,
                                    float* __restrict__ bval, int* __restrict__ bidx) {
    __shared__ float sv[8];
    __shared__ int si[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    // 256 latent values = 32 lanes * 8 BF16s (1 uint4 per lane!)
    const float4 l0 = round_bf(((const float4*)latent)[lane * 2]);
    const float4 l1 = round_bf(((const float4*)latent)[lane * 2 + 1]);
    float best_v = -1e30f;
    int best_i = 0;
    for (int v = blockIdx.x * 8 + warp; v < VOCAB; v += gridDim.x * 8) {
        const uint4 w = __ldg(fw + size_t(v) * 32 + lane);
        float d = __uint_as_float(w.x << 16) * l0.x + __uint_as_float(w.x & 0xffff0000u) * l0.y;
        d = fmaf(__uint_as_float(w.y << 16), l0.z, d);
        d = fmaf(__uint_as_float(w.y & 0xffff0000u), l0.w, d);
        d = fmaf(__uint_as_float(w.z << 16), l1.x, d);
        d = fmaf(__uint_as_float(w.z & 0xffff0000u), l1.y, d);
        d = fmaf(__uint_as_float(w.w << 16), l1.z, d);
        d = fmaf(__uint_as_float(w.w & 0xffff0000u), l1.w, d);
        d = lane_sum<32>(d);
        if (lane == 0) {
            const float tot = base[v] + fbias[v] + d;
            if (tot > best_v) { best_v = tot; best_i = v; }
        }
    }
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = sv[0]; int bi = si[0];
        for (int w = 1; w < 8; ++w) if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        bval[blockIdx.x] = bv;
        bidx[blockIdx.x] = bi;
    }
}
__global__ void k_mtp_argmax_final(const float* __restrict__ bval, const int* __restrict__ bidx, int* __restrict__ out) {
    __shared__ float sv[8];
    __shared__ int si[8];
    const int i = threadIdx.x, lane = i & 31, warp = i >> 5;
    float bv = bval[i]; int bi = bidx[i];
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = shfl_xor(bv, o);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
        const int oi = __shfl_xor(bi, o);
#else
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
#endif
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (i == 0) {
        bv = sv[0]; bi = si[0];
        for (int w = 1; w < 8; ++w) if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        *out = bi;
    }
}

__global__ void k_softcap(float* x, int n) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) x[i] = 30.f * tanhf(x[i] / 30.f);
}

// ------------------------------------------------------------------------------------------------ host side

struct Gate { unsigned short *down, *forget, *gain; };
struct Layer {
    float *attn_res_q = nullptr, *mlp_res_q, *q_scale, *rel_scale, *rel_proj, *router_bias;
    unsigned short *q_norm, *k_norm, *v_norm, *wq, *wk, *wv, *wo, *gate_attn, *sink, *wr, *k_conv, *v_conv, *k_conv_proj, *v_conv_proj,
        *attn_conv, *mlp_norm, *mlp_conv, *router;
    Gate gates[4];
};
struct Slot {
    void *k = nullptr, *v = nullptr; // rings of sliding layers, float or half
    float *k_hist, *v_hist, *attn_hist, *mlp_hist;
    int cap = 1;
    bool full = false;
    // Full layers. Pages [0, spilled) are only in host memory, the others in VRAM. The first `synced` tokens are in host memory too.
    std::vector<int> unit; // per page: its cache slot, or -1
    std::vector<KvPage> host;
    int spilled = 0, synced = 0;
};

// Runs one function at a time beside the calling thread.
class Helper {
    std::mutex m_;
    std::condition_variable changed_;
    std::function<void()> fn_;
    std::exception_ptr error_;
    bool busy_ = false, stop_ = false;
    std::thread thread_;
    void loop() {
        std::unique_lock<std::mutex> lock(m_);
        while (true) {
            changed_.wait(lock, [&] { return busy_ || stop_; });
            if (!busy_) return;
            lock.unlock();
            std::exception_ptr error;
            try { fn_(); } catch (...) { error = std::current_exception(); }
            lock.lock();
            error_ = error;
            busy_ = false;
            changed_.notify_all();
        }
    }
public:
    Helper() : thread_([this] { loop(); }) {}
    ~Helper() {
        { std::lock_guard<std::mutex> lock(m_); stop_ = true; }
        changed_.notify_all();
        thread_.join();
    }
    void start(std::function<void()> fn) { // not while another function runs
        { std::lock_guard<std::mutex> lock(m_); fn_ = std::move(fn); busy_ = true; }
        changed_.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> lock(m_);
        changed_.wait(lock, [&] { return !busy_; });
        if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
    }
};

class Cuda final : public Backend {
    ModelDesc md_;
    Options opt_;
    Host host_;
    bool group_experts_wanted_ = false; // room for unpacked groups of experts in the scratch memory
    bool sm52_ = false, bf16_ = false, half_ = false, host_experts_ = false, host_head_ = false, pinned_experts_ = false;
    int batch_from_ = BATCH_FROM, fused_max_ = 64;
    cudaStream_t main_{}, copy_{};
    cublasHandle_t blas_{};
    std::vector<void*> device_, pinned_;
    Layer layers_[24]{};
    Slot slots_[48]{};
    unsigned short *final_norm_, *unembed_;
    float *final_res_q_, *msg_q_[12];
    float* hist_ = nullptr;
    size_t hist_bytes_ = 0;
    int len_ = 0;
    void *window_k_ = nullptr, *window_v_ = nullptr;

    // scratch, sized for one chunk
    float *x_, *block_res_, *res_, *blocks_, *pre_hidden_, *pre_blocks_, *prev_hidden_, *prev_blocks_, *msgs_, *qkv_, *qin_, *kin_, *vin_, *norm_,
        *cat_, *down_, *forget_, *gain_, *q_, *agate_, *attn_, *kraw_, *k_, *vraw_, *v_, *rel_, *rel_logits_, *sinks_, *oproj_, *dyn_, *moe_,
        *route_, *hidden_, *parts_, *weights_, *logits_, *wide_, *xr_, *acc_;
    Job* jobs_;
    float *h_io_;
    int *d_chosen_ = nullptr, *h_chosen_ = nullptr;
    static constexpr int HOST_B = 16;          // tokens per pass up to which the CPU computes experts
    float *h_qin_ = nullptr, *h_parts_ = nullptr; // their inputs [HOST_B, H] and outputs [HOST_B * 8, H]
    float *before_ = nullptr, *raw_ = nullptr;    // of a draft pass: convolution history before it, and what went into it
    int draft_ = 0;                               // tokens of the last pass, if it was a draft
    Job* h_jobs_;
    MJob *d_mjobs_ = nullptr, *h_mjobs_ = nullptr;
    size_t mjobs_used_ = 0;
    std::vector<MJob> mup_jobs_, mdn_jobs_;
    FusedExp *d_fexp_ = nullptr, *h_fexp_ = nullptr;
    size_t fexp_used_ = 0;
    size_t jobs_cap_ = 0, jobs_used_ = 0;
    std::vector<Job> up_jobs_, down_jobs_;
    std::vector<FusedExp> fexp_up_[3], fexp_dn_[3]; // buckets: BN=32, 64, 128
    std::vector<int> missing_, batched_, on_host_, host_entries_;

    // Experts that the CPU computes beside the card in passes of many tokens
    double share_ = 0;                 // of the time that the card needs; 0: none
    std::unique_ptr<Helper> helper_;
    bool sharing_ = false;             // the helper has the thread pool
    cudaStream_t to_host_{};           // copies to the host
    cudaEvent_t input_there_{};
    float* h_share_x_ = nullptr;       // [chunk, H]
    uint16_t* h_share_out_ = nullptr;  // BF16 [share_rows_, H]
    int *h_share_entries_ = nullptr, share_rows_ = 0, shared_ = 0;
    std::vector<HostBatch> batches_;
    std::chrono::steady_clock::time_point share_end_;

    // expert cache
    static constexpr int FREE = -1, HISTORY = -2; // a cache slot without an expert: empty, or holding a page of attention history
    struct Resident { int unit = FREE; uint64_t visit = 0; };
    uint8_t* cache_ = nullptr;
    std::vector<Resident> cached_;       // per cache slot
    std::vector<int> where_;             // unit -> cache slot or -1
    std::vector<float> use_;             // unit -> decayed use count
    float use_step_ = 1.f;
    uint64_t visit_ = 0;
    static constexpr int RING = 12;
    uint8_t *ring_dev_ = nullptr, *ring_pin_ = nullptr;
    cudaEvent_t pin_free_[RING]{}, dev_free_[RING]{}, arrived_[RING]{};
    unsigned ring_next_ = 0;
    Stats stats_;

    // attention history of full layers
    int resident_ = 0;       // most pages per layer in VRAM
    std::vector<int> stage_; // cache slots through which spilled pages are streamed: two sides of SEGMENT each; empty if none are spilled
    cudaEvent_t stage_ready_[2]{}, stage_free_[2]{};

    // optional GPU MTP drafter (carved from permanent cache slots on >= 6 GiB GPUs)
    struct MtpLayerGpu {
        bool is_local = false;
        unsigned short *dflare_norm = nullptr, *input_norm = nullptr, *post_attn_norm = nullptr;
        unsigned short *q_norm = nullptr, *k_norm = nullptr, *k_norm_ctx = nullptr;
        unsigned short *q_proj = nullptr, *k_proj = nullptr, *v_proj = nullptr;
        unsigned short *k_proj_ctx = nullptr, *v_proj_ctx = nullptr, *o_proj = nullptr;
        unsigned short *gate_proj = nullptr, *up_proj = nullptr, *down_proj = nullptr;
        __half *kv_k = nullptr, *kv_v = nullptr;
    };
    bool mtp_enabled_ = false;
    size_t total_mem_ = 0;
    MtpLayerGpu mtp_layers_[3]{};
    std::array<std::array<float, 4>, 4> mtp_alpha_{};
    float *mtp_mask_embed_ = nullptr, *mtp_rnn_bias_ = nullptr, *mtp_fold_bias_ = nullptr, *mtp_inv_freq_ = nullptr;
    unsigned short *mtp_norm_ = nullptr, *mtp_markov_norm_ = nullptr, *mtp_rnn_state_w_ = nullptr, *mtp_rnn_ctx_w_ = nullptr, *mtp_fold_w_ = nullptr;
    const uint16_t* mtp_markov_w1_host_ = nullptr;
    float *mtp_feat_[4]{}, *mtp_last_feat_[4]{};
    int mtp_feat_cap_ = 0, mtp_full_cap_ = 0;
    // small scratch for drafting (up to MAX_DRAFT=8 tokens)
    float *mtp_block_x_ = nullptr, *mtp_res_ = nullptr, *mtp_nbuf_ = nullptr, *mtp_q_ = nullptr, *mtp_k_ = nullptr, *mtp_v_ = nullptr;
    float *mtp_attn_ = nullptr, *mtp_o_ = nullptr, *mtp_gate_ = nullptr, *mtp_up_ = nullptr, *mtp_mlp_ = nullptr;
    float *mtp_base_logits_ = nullptr, *mtp_f_rnn_ = nullptr, *mtp_ctx_in_ = nullptr, *mtp_ctx_proj_ = nullptr;
    float *mtp_state_ = nullptr, *mtp_state_in_ = nullptr, *mtp_raw_step_ = nullptr, *mtp_latent_ = nullptr;
    float *mtp_anchor_ = nullptr, *mtp_bval_ = nullptr;
    int *mtp_bidx_ = nullptr, *mtp_out_id_ = nullptr, *h_mtp_id_ = nullptr;
    float *h_mtp_w1_ = nullptr, *h_mtp_emb_ = nullptr;
    float *mtp_ctx_buf_ = nullptr, *mtp_ck_buf_ = nullptr, *mtp_cv_buf_ = nullptr;

    // INKLING_GPU_PROFILE=1 waits for the card after every section, so times add up but the whole is slower than normal.
    // INKLING_GPU_PROFILE=2 only times what the CPU does and waits for, without extra waiting.
    using Clock = std::chrono::steady_clock;
    int profile_ = 0;
    std::map<std::string, std::pair<double, long>> times_;
    Clock::time_point mark_;
    void add_time(const char* name, Clock::time_point from) {
        auto& t = times_[name];
        t.first += std::chrono::duration<double>(Clock::now() - from).count();
        ++t.second;
    }
    void section(const char* name) { // charges the time since the previous section to name
        if (profile_ != 1) return;
        CK(cudaStreamSynchronize(main_));
        add_time(name, mark_);
        mark_ = Clock::now();
    }
    struct Timed {
        Cuda& c; const char* name; Clock::time_point from;
        Timed(Cuda& cuda, const char* n) : c(cuda), name(n) { if (c.profile_ == 2) from = Clock::now(); }
        ~Timed() { if (c.profile_ == 2) c.add_time(name, from); }
    };

    void* dev(size_t bytes) {
        void* p = nullptr;
        CK(cudaMalloc(&p, bytes));
        device_.push_back(p);
        return p;
    }
    float* devf(size_t n) { return (float*)dev(n * sizeof(float)); }
    template <class T> T* pin(size_t bytes, unsigned flags = 0) {
        void* p = nullptr;
        CK(cudaHostAlloc(&p, bytes, flags));
        pinned_.push_back(p);
        return (T*)p;
    }

    // One arena for all permanent weights, filled after everything has been registered.
    struct Upload { size_t at; const void* src; size_t bytes; void** dst; };
    std::vector<Upload> uploads_;
    size_t arena_bytes_ = 0;
    template <class T> void weight(T*& dst, const void* src, size_t bytes) {
        if (!src) throw std::runtime_error("GPU backend: missing weight");
        uploads_.push_back({arena_bytes_, src, bytes, (void**)&dst});
        arena_bytes_ += (bytes + 255) & ~size_t(255);
    }
    void wbf(unsigned short*& dst, const void* src, size_t n) { weight(dst, src, n * 2); }
    void wf(float*& dst, const float* src, size_t n) { weight(dst, src, n * 4); }

    void register_weights() {
        for (int L = 0; L < 24; ++L) {
            const LayerDesc& d = md_.layers[L];
            Layer& l = layers_[L];
            if (d.attn_res_q) wf(l.attn_res_q, d.attn_res_q, d.full ? 3 * H : H);
            wf(l.mlp_res_q, d.mlp_res_q, H);
            wf(l.q_scale, d.q_scale, QD); wf(l.rel_scale, d.rel_scale, NH * DREL); wf(l.rel_proj, d.rel_proj, DREL * REL);
            wbf(l.q_norm, d.q_norm, H); wbf(l.k_norm, d.k_norm, H); wbf(l.v_norm, d.v_norm, H);
            wbf(l.wq, d.wq, size_t(QD) * H); wbf(l.wk, d.wk, size_t(KVD) * H); wbf(l.wv, d.wv, size_t(KVD) * H);
            wbf(l.wo, d.wo, size_t(H) * QD); wbf(l.gate_attn, d.gate_attn, size_t(QD) * H);
            wbf(l.sink, d.sink, size_t(NH) * H); wbf(l.wr, d.wr, size_t(NH * DREL) * H);
            wbf(l.k_conv, d.k_conv, 4 * KVD); wbf(l.v_conv, d.v_conv, 4 * KVD);
            if (d.full) { wbf(l.k_conv_proj, d.k_conv_proj, 32 * H); wbf(l.v_conv_proj, d.v_conv_proj, 32 * H); }
            wbf(l.attn_conv, d.attn_conv, 4 * H); wbf(l.mlp_norm, d.mlp_norm, H); wbf(l.mlp_conv, d.mlp_conv, 4 * H);
            wbf(l.router, d.router, size_t(128) * H);
            wf(l.router_bias, d.router_bias.data(), 128);
            if (d.loop)
                for (int g = 0; g < 4; ++g) {
                    wbf(l.gates[g].down, d.gates[g].down, size_t(64) * 2 * H);
                    wbf(l.gates[g].forget, d.gates[g].forget, size_t(H) * 64);
                    wbf(l.gates[g].gain, d.gates[g].gain, size_t(H) * 64);
                }
        }
        wbf(final_norm_, md_.final_norm, H);
        if (!host_head_) wbf(unembed_, md_.unembed, size_t(VOCAB) * H);
        wf(final_res_q_, md_.final_res_q, H);
        for (int i = 0; i < 12; ++i) wf(msg_q_[i], md_.msg_queries[i], 4 * H);
    }

    void upload_weights() {
        uint8_t* base = (uint8_t*)dev(arena_bytes_);
        for (const Upload& u : uploads_) {
            *u.dst = base + u.at;
            for (size_t done = 0; done < u.bytes;) {
                const int r = int(ring_next_++ % RING);
                const size_t n = std::min(UNIT, u.bytes - done);
                CK(cudaEventSynchronize(pin_free_[r]));
                std::memcpy(ring_pin_ + r * UNIT, (const uint8_t*)u.src + done, n);
                CK(cudaMemcpyAsync(base + u.at + done, ring_pin_ + r * UNIT, n, cudaMemcpyHostToDevice, copy_));
                CK(cudaEventRecord(pin_free_[r], copy_));
                done += n;
            }
        }
        CK(cudaStreamSynchronize(copy_));
        uploads_.clear();
    }

    void pin_experts() {
        size_t total = 0;
        auto sizes = [](const LayerDesc& d, size_t bytes[4]) {
            size_t at[4];
            parts(d.nvfp4, at, bytes);
            for (int i = 0; i < 4; ++i) bytes[i] *= d.nvfp4 ? 128 : 256;
        };
        size_t bytes[4];
        for (const LayerDesc& d : md_.layers) { sizes(d, bytes); total += bytes[0] + bytes[1] + bytes[2] + bytes[3]; }
        size_t available = 0;
        if (std::FILE* f = std::fopen("/proc/meminfo", "r")) {
            char line[256];
            while (std::fgets(line, sizeof line, f)) if (std::sscanf(line, "MemAvailable: %zu kB", &available) == 1) break;
            std::fclose(f);
        }
        if (available * 1024 < total + (size_t(3) << 30)) {
            std::fprintf(stderr, "Not enough free RAM to page-lock the experts (%zu MiB needed plus 3072, %zu available); going on without\n", total >> 20, available >> 10);
            return;
        }
        for (LayerDesc& d : md_.layers) {
            sizes(d, bytes);
            const uint8_t** part[4] = {&d.w13, &d.w13_scales, &d.w2, &d.w2_scales};
            for (int i = 0; i < 4; ++i) {
                uint8_t* to = pin<uint8_t>(bytes[i]);
                const uint8_t* src = *part[i];
                const size_t step = size_t(4) << 20, n = (bytes[i] + step - 1) / step, all = bytes[i];
                host_.parallel(int(n), [&](int b, int e) { for (int k = b; k < e; ++k) std::memcpy(to + k * step, src + k * step, std::min(step, all - k * step)); });
                *part[i] = to;
            }
        }
        pinned_experts_ = true;
    }

    // -------- dense

    // cublasSgemm(T, N) with the algorithm that is fastest on sm_52 for this many columns
    cublasStatus_t tn(int m, int n, int k, const float* alpha, const float* A, int lda, const float* X, int ldx, const float* beta, float* Y, int ldy) {
        if (!sm52_ || n < 9 || (n > 20 && n < 56))
            return cublasSgemm(blas_, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, alpha, A, lda, X, ldx, beta, Y, ldy);
        // Algorithms 6 and 11 work in tiles of 128 columns and pay for whole ones: just above a multiple of 128, algorithm 13 wins.
        const bool partial = n < 112 || (n > 128 && n <= 192) || (n > 256 && n <= 296) || (n > 384 && n <= 400);
        const int algo = (n >= 384 && m > 2304) ? 6 : partial ? 13 : 11;
        return cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, alpha, A, CUDA_R_32F, lda, X, CUDA_R_32F, ldx, beta, Y, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, cublasGemmAlgo_t(algo));
    }
    void gemv(const unsigned short* W, int rows, int cols, const float* x, float* out, int B) {
        k_gemv<<<dim3((rows + 15) / 16, B), 256, cols * sizeof(float), main_>>>(W, rows, cols, x, out);
    }
    static int blocks_for(int n4) { return std::min(4096, (n4 + 255) / 256); }
#ifdef __linux__
    // gemm128.sass, loaded through the driver that the CUDA runtime already uses. Without it cuBLAS does the work.
    decltype(&cuLaunchKernel) launch_asm_ = nullptr;
    CUfunction gemm128_ = nullptr, gemm64_ = nullptr;
    cudaTextureObject_t tex_[6] = {}; // wide_, xr_, group_w_[0], group_w_[1] as floats, the same as half floats
    const float* bound_[6] = {};
    size_t bound_floats_[6] = {};
    int* no_shift_ = nullptr;
    void load_asm() {
        void* lib = sm52_ && !std::getenv("INKLING_NO_ASM") ? dlopen("libcuda.so.1", RTLD_NOW) : nullptr;
        if (!lib) return;
        const auto load = (CUresult (*)(CUmodule*, const void*))dlsym(lib, "cuModuleLoadData");
        const auto find = (CUresult (*)(CUfunction*, CUmodule, const char*))dlsym(lib, "cuModuleGetFunction");
        launch_asm_ = (decltype(launch_asm_))dlsym(lib, "cuLaunchKernel");
        no_shift_ = (int*)dev(4096);
        CK(cudaMemset(no_shift_, 0, 4096));
        CUmodule module, module64;
        if (!load || !find || !launch_asm_ || load(&module, GEMM128_SM52) != CUDA_SUCCESS || find(&gemm128_, module, "gemm128") != CUDA_SUCCESS ||
            load(&module64, GEMM64_SM52) != CUDA_SUCCESS || find(&gemm64_, module64, "gemm64") != CUDA_SUCCESS) {
            gemm128_ = nullptr;
            std::fprintf(stderr, "GPU backend: could not load gemm128, using cuBLAS\n");
        }
    }
    bool bind(int i, const float* p, size_t floats, bool half = false) { // half: twice as many half floats in the same place
        if (bound_[i] == p && bound_floats_[i] == floats) return true;
        if (tex_[i]) CK(cudaDestroyTextureObject(tex_[i]));
        tex_[i] = 0; bound_[i] = nullptr;
        cudaResourceDesc r{};
        r.resType = cudaResourceTypeLinear;
        r.res.linear.devPtr = (void*)p;
        r.res.linear.desc = half ? cudaCreateChannelDescHalf4() : cudaCreateChannelDesc<float4>();
        r.res.linear.sizeInBytes = floats * 4;
        cudaTextureDesc t{};
        t.readMode = cudaReadModeElementType;
        CK(cudaCreateTextureObject(&tex_[i], &r, &t, nullptr));
        bound_[i] = p; bound_floats_[i] = floats;
        return true;
    }
    // out[n, m] = alpha * A[k, m + shift[n / T] * T] * xr_[k, n] in tiles of T = 64 or 128; A: the matrix bound to texture a, with rows of lda floats
    void launch_gemm(int T, int a, int lda, const int* shift, int m, int n, int k, float alpha, float* out) {
        const int stride = (n + T - 1) / T * T;
        bind(1, xr_, layout_ * 2 * H);
        void* args[] = {&out, &m, &n, &k, &lda, (void*)&stride, &m, &alpha, &tex_[a], &tex_[1], &shift};
        if (launch_asm_(T == 64 ? gemm64_ : gemm128_, m / T, stride / T, 1, T == 64 ? 64 : 256, 1, 1, 0, (CUstream)main_, args, nullptr) != CUDA_SUCCESS)
            throw std::runtime_error("GPU backend: assembled kernel failed");
    }

    // Experts that many tokens use, several per launch. A single one leaves part of the card idle.
    static constexpr int GROUP = 6, GROUPS = 128;
    float* group_w_[2] = {nullptr, nullptr}; // unpacked weights, [k, GROUP * H]
    GroupTiles group_tiles_;
    int* h_shift_ = nullptr;                 // read by the card from the host's memory, 64 per group of a layer
    bool group_half_ = false; // the weights are half floats, so twice as many experts fit
    int group_width() const { return group_half_ ? 2 * GROUP : GROUP; }
    int groups_used_ = 0, group_experts_ = 0, group_rows_ = 0;
    int group_cap() const { return int(std::min(layout_, size_t(4096))) / 64 * 64; }
    void group_add(int L, int e, const uint8_t* const* at_dev, int halves, int n) {
        const LayerDesc& d = md_.layers[L];
        const int padded = (n + 63) / 64 * 64;
        if (!group_experts_) group_half_ = d.nvfp4;
        if (group_experts_ == group_width() || group_rows_ + padded > group_cap()) group_flush();
        size_t at[4], bytes[4];
        parts(d.nvfp4, at, bytes);
        for (int step = 0; step < 2; ++step)
            for (int h = 0; h < halves; ++h) {
                const int cols = step ? EH : H, rows = unit_rows(d.nvfp4);
                const dim3 grid(cols / 64, rows / 128);
                const size_t column = size_t(group_experts_) * H + h * rows;
                const uint8_t *w = at_dev[h] + at[step * 2], *s = at_dev[h] + at[step * 2 + 1];
                if (d.nvfp4) k_unpack_t<false><<<grid, 256, 0, main_>>>(w, s, (__half*)group_w_[step] + column, cols, group_width() * H);
                else k_unpack_t<true><<<grid, 256, 0, main_>>>(w, s, group_w_[step] + column, cols, group_width() * H);
            }
        const float up = d.nvfp4 ? d.w13_global[e] : P20, down = d.nvfp4 ? d.w2_global[e] : P20;
        for (int i = 0; i < padded / 64; ++i) {
            group_tiles_.tile[group_rows_ / 64 + i] = {group_at_[e] + i * 64, std::min(64, n - i * 64), up, down};
            h_shift_[groups_used_ * 64 + group_rows_ / 64 + i] = group_experts_ * (H / 64);
        }
        ++group_experts_;
        group_rows_ += padded;
    }
    void group_flush() {
        if (!group_experts_) return;
        const int* shift = h_shift_ + groups_used_ * 64;
        const int n = group_rows_;
        for (int step = 0; step < 2; ++step) {
            const int cols = step ? EH : H;
            const int texture = (group_half_ ? 4 : 2) + step;
            bind(texture, group_w_[step], size_t(cols) * GROUP * H, group_half_);
            k_gather_t<<<dim3(cols / 64, n / 64), 256, 0, main_>>>(step ? hidden_ : qin_, entries_, group_tiles_, !step, cols, xr_, n);
            launch_gemm(64, texture, group_width() * H, shift, H, n, cols, 1.f, norm_);
            k_scatter_t<<<n, 256, 0, main_>>>(norm_, entries_, group_tiles_, !step, step ? parts_ : hidden_);
        }
        group_experts_ = group_rows_ = 0;
        if (++groups_used_ == GROUPS) throw std::runtime_error("GPU backend: too many expert groups");
    }
#endif

    // rounded: xr_ already holds this x
    void dense(const unsigned short* W, int rows, int cols, const float* x, float* out, int B, bool rounded = false) {
        if (B == 1) { gemv(W, rows, cols, x, out, B); return; }
        if (!bf16_ && B <= MAX_DRAFT) { launch_bf16_small(W, rows, cols, x, out, B, main_); return; }
        if (B < 4) { gemv(W, rows, cols, x, out, B); return; }
        if (bf16_) {
            if (!rounded) k_pack<<<blocks_for(B * cols / 4), 256, 0, main_>>>((const float4*)x, (ushort4*)xr_, B * cols / 4);
            gemm_bf16(1.f, W, rows, cols, B, out);
            return;
        }
#ifdef __linux__
        if (gemm128_ && B >= 512) { // all users of one x have the same B, so xr_ stays in this layout between them
            const int stride = (B + 127) / 128 * 128, wide = (rows + 127) / 128 * 128;
            if (!rounded) k_transpose<false><<<dim3(cols / 64, stride / 128), 256, 0, main_>>>(x, xr_, B, cols, stride);
            k_transpose<true><<<dim3(cols / 64, wide / 128), 256, 0, main_>>>(W, wide_, rows, cols, wide);
            if (rows == wide) { bind(0, wide_, size_t(QD) * H); launch_gemm(128, 0, rows, no_shift_, rows, B, cols, 1.f, out); return; }
            const float one = 1.f, zero = 0.f;
            cb(cublasSgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_T, rows, B, cols, &one, wide_, wide, xr_, stride, &zero, out, rows));
            return;
        }
#endif
        if (!rounded) k_round<<<blocks_for(B * cols / 4), 256, 0, main_>>>((const float4*)x, (float4*)xr_, B * cols / 4);
        k_expand<<<blocks_for(rows * cols / 4), 256, 0, main_>>>((const uint2*)W, (float4*)wide_, rows * cols / 4);
        const float one = 1.f, zero = 0.f;
        cb(tn(rows, B, cols, &one, wide_, cols, xr_, cols, &zero, out, rows));
    }

    // out[B, rows] = alpha * W[rows, cols] * xr_[B, cols] with BF16 inputs and float sums, on tensor cores
    void gemm_bf16(float alpha, const void* W, int rows, int cols, int B, float* out) {
        const float zero = 0.f;
        cb(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, rows, B, cols, &alpha, W, CUDA_R_16BF, cols, xr_, CUDA_R_16BF, cols, &zero, out, CUDA_R_32F, rows,
                        CUDA_R_32F, CUBLAS_GEMM_DEFAULT));
    }

    void rms(const float* in, int stride, const unsigned short* w, float* out, int B, int out_stride = H) {
        k_rms<<<B, 256, 0, main_>>>(in, stride, w, out, out_stride);
    }
    void attn_res(const float* blocks, int blk_stride, int nb, const float* partial, const float* q, int nq, float* out, int B) {
        if (nq == 1) k_attn_res<1><<<B, 256, 0, main_>>>(blocks, blk_stride, nb, partial, q, out, H);
        else if (nq == 3) k_attn_res<3><<<B, 256, 0, main_>>>(blocks, blk_stride, nb, partial, q, out, 3 * H);
        else k_attn_res<4><<<B, 256, 0, main_>>>(blocks, blk_stride, nb, partial, q, out, 4 * H);
    }
    // Message gate followed by the layer's input norm.
    void gate(const Gate& g, const float* h, int hs, const float* m, const unsigned short* norm, float* out, int B) {
        rms(h, hs, nullptr, cat_, B, 2 * H);
        rms(m, 4 * H, nullptr, cat_ + H, B, 2 * H);
        dense(g.down, 64, 2 * H, cat_, down_, B);
        dense(g.forget, H, 64, down_, forget_, B);
        dense(g.gain, H, 64, down_, gain_, B, true);
        k_gate<<<B, 256, 0, main_>>>(h, hs, m, 4 * H, forget_, gain_, norm_);
        rms(norm_, H, norm, out, B);
    }
    struct Gemvs { // collects products of one token and runs them together
        Cuda& c;
        GemvSet set{};
        int widest = 0;
        explicit Gemvs(Cuda& cuda) : c(cuda) {}
        void add(const unsigned short* W, int rows, int cols, const float* x, float* out) {
            set.item[set.n++] = {W, x, out, rows, cols, set.blocks};
            set.blocks += (rows + 15) / 16;
            widest = std::max(widest, cols);
        }
        void run() { k_gemv_set<<<set.blocks, 256, widest * sizeof(float), c.main_>>>(set); }
    };
    // n message gates of a single token at once, see gate(). Uses cat_, down_, forget_ and gain_, which hold at least 3 tokens.
    struct GateJob { const Gate* g; const float *h, *m; const unsigned short* norm; float* out; };
    void gates_single(const GateJob* jobs, int n) {
        RmsSet norms{};
        GateSet mix{};
        Gemvs down(*this), up(*this);
        for (int i = 0; i < n; ++i) {
            float *cat = cat_ + i * 2 * H, *low = down_ + i * 64, *forget = forget_ + i * H, *gain = gain_ + i * H;
            norms.item[2 * i] = {jobs[i].h, nullptr, cat};
            norms.item[2 * i + 1] = {jobs[i].m, nullptr, cat + H};
            down.add(jobs[i].g->down, 64, 2 * H, cat, low);
            up.add(jobs[i].g->forget, H, 64, low, forget);
            up.add(jobs[i].g->gain, H, 64, low, gain);
            mix.item[i] = {jobs[i].h, jobs[i].m, forget, gain, jobs[i].norm, jobs[i].out};
        }
        k_rms_set<<<2 * n, 256, 0, main_>>>(norms);
        down.run();
        up.run();
        k_gate_set<<<n, 256, 0, main_>>>(mix);
    }
    void conv(const float* x, const unsigned short* W, float* hist, const float* add, float* out, int C, int B) {
        k_conv<<<dim3(C / 256, B), 256, 0, main_>>>(x, W, hist, add, out, C);
        if (B > 1) k_hist<<<C / 256, 256, 0, main_>>>(x, hist, C, B);
    }

    // -------- experts

    struct Piece { uint8_t* dst; const uint8_t* src; size_t bytes; };
    static int unit_of(int L, int e, int half) { return L < 20 ? L * 128 + e : 20 * 128 + ((L - 20) * 128 + e) * 2 + half; }
    static constexpr int UNITS = 20 * 128 + 4 * 128 * 2;
    static int unit_rows(bool nv) { return nv ? H : H / 2; }
    // Offsets of the four parts inside a unit.
    static void parts(bool nv, size_t at[4], size_t bytes[4]) {
        const size_t rows = unit_rows(nv);
        bytes[0] = rows * (nv ? H / 2 : H); bytes[1] = rows * (nv ? H / 16 : H / 32);
        bytes[2] = rows * (nv ? EH / 2 : EH); bytes[3] = rows * (nv ? EH / 16 : EH / 32);
        at[0] = 0;
        for (int i = 1; i < 4; ++i) at[i] = at[i - 1] + bytes[i - 1];
    }
    // Copies a unit through page-locked memory to the card, in steps: the first part is on its way while the CPU copies the next.
    void stage(int L, int e, int half, uint8_t* pinned, uint8_t* device) {
        const LayerDesc& d = md_.layers[L];
        const uint8_t* src[4] = {d.w13, d.w13_scales, d.w2, d.w2_scales};
        size_t at[4], bytes[4];
        parts(d.nvfp4, at, bytes);
        if (pinned_experts_) {
            for (int i = 0; i < 4; ++i) CK(cudaMemcpyAsync(device + at[i], src[i] + bytes[i] * size_t(d.nvfp4 ? e : e * 2 + half), bytes[i], cudaMemcpyHostToDevice, copy_));
            return;
        }
        constexpr size_t STEP = 256 * 1024;
        Piece pieces[32];
        int n = 0;
        for (int i = 0; i < 4; ++i) {
            const uint8_t* s = src[i] + bytes[i] * size_t(d.nvfp4 ? e : e * 2 + half);
            for (size_t o = 0; o < bytes[i]; o += STEP) pieces[n++] = {pinned + at[i] + o, s + o, std::min(STEP, bytes[i] - o)};
        }
        constexpr int GROUP = 6;
        for (int first = 0; first < n; first += GROUP) {
            const int count = std::min(GROUP, n - first);
            const Piece* g = pieces + first;
            {
                Timed t(*this, "copy into staging");
                const auto copy_pieces = [&](int b, int en) { for (int i = b; i < en; ++i) std::memcpy(g[i].dst, g[i].src, g[i].bytes); };
                if (sharing_) copy_pieces(0, count); else host_.parallel(count, copy_pieces);
            }
            const size_t from = size_t(g[0].dst - pinned), to = size_t(g[count - 1].dst - pinned) + g[count - 1].bytes;
            CK(cudaMemcpyAsync(device + from, pinned + from, to - from, cudaMemcpyHostToDevice, copy_));
        }
    }

    // Copies a unit to the card and returns its address; the main stream must wait for `arrived`. ring_dev >= 0: it went to the ring.
    uint8_t* fetch(int L, int e, int half, cudaEvent_t& arrived, int& ring_dev) {
        const int unit = unit_of(L, e, half), r = int(ring_next_++ % RING);
        { Timed t(*this, "wait: staging buffer"); CK(cudaEventSynchronize(pin_free_[r])); }
        int victim = -1;
        float least = use_[unit] * 0.9f; // a newcomer must be used clearly more than what it replaces
        for (int i = 0; i < int(cached_.size()); ++i) {
            if (cached_[i].unit == FREE) { victim = i; break; }
            if (cached_[i].unit == HISTORY) continue;
            if (cached_[i].visit != visit_ && use_[cached_[i].unit] < least) { least = use_[cached_[i].unit]; victim = i; }
        }
        uint8_t* dst;
        if (victim >= 0) {
            // Nothing queued reads the victim: only units of this visit are in use, see moe().
            if (cached_[victim].unit >= 0) where_[cached_[victim].unit] = -1;
            cached_[victim] = {unit, visit_};
            where_[unit] = victim;
            dst = slot_at(victim);
            ring_dev = -1;
        } else {
            dst = ring_dev_ + r * UNIT;
            CK(cudaStreamWaitEvent(copy_, dev_free_[r], 0));
            ring_dev = r;
        }
        stage(L, e, half, ring_pin_ + r * UNIT, dst);
        CK(cudaEventRecord(pin_free_[r], copy_));
        CK(cudaEventRecord(arrived_[r], copy_));
        arrived = arrived_[r];
        ++stats_.expert_misses;
        stats_.streamed_bytes += UNIT;
        return dst;
    }

    std::vector<int> group_[128]; // expert -> entries (token * 8 + rank)
    int group_at_[128];           // where they start in entries_
    int *entries_, *h_entries_;

    void add_mjobs(std::vector<MJob>& up, std::vector<MJob>& down, int L, int e, int half, const uint8_t* at_dev) {
        const LayerDesc& d = md_.layers[L];
        size_t at[4], bytes[4];
        parts(d.nvfp4, at, bytes);
        const int row0 = half * unit_rows(false);
        const auto& g = group_[e];
        for (size_t i = 0; i < g.size(); i += 4) {
            MJob ju{}, jd{};
            ju.w = at_dev + at[0]; ju.s = at_dev + at[1]; ju.global = d.nvfp4 ? d.w13_global[e] : 1.f; ju.row0 = row0;
            jd.w = at_dev + at[2]; jd.s = at_dev + at[3]; jd.global = d.nvfp4 ? d.w2_global[e] : 1.f; jd.row0 = row0;
            const int n = int(std::min<size_t>(4, g.size() - i));
            ju.n = jd.n = n;
            for (int t = 0; t < n; ++t) {
                const int entry = g[i + t];
                ju.src[t] = entry / 8; ju.dst[t] = entry;
                jd.src[t] = entry;     jd.dst[t] = entry;
            }
            up.push_back(ju);
            down.push_back(jd);
        }
    }
    template <bool MX, bool UP> void launch_multi_as(const std::vector<MJob>& jobs) {
        if (jobs.empty()) return;
        const size_t cnt = jobs.size();
        if (mjobs_used_ + cnt > 512) return;
        std::copy(jobs.begin(), jobs.end(), h_mjobs_ + mjobs_used_);
        MJob* at = d_mjobs_ + mjobs_used_;
        CK(cudaMemcpyAsync(at, h_mjobs_ + mjobs_used_, cnt * sizeof(MJob), cudaMemcpyHostToDevice, main_));
        mjobs_used_ += cnt;
        int max_n = 0;
        for (const auto& j : jobs) max_n = std::max(max_n, j.n);
        if (max_n <= 2) k_expert_multi<MX, UP, 8, 2><<<dim3(unit_rows(!MX) / 8, unsigned(cnt)), expert_threads<MX, UP>, 0, main_>>>(at, UP ? qin_ : hidden_, UP ? hidden_ : parts_);
        else k_expert_multi<MX, UP, 8, 4><<<dim3(unit_rows(!MX) / 8, unsigned(cnt)), expert_threads<MX, UP>, 0, main_>>>(at, UP ? qin_ : hidden_, UP ? hidden_ : parts_);
    }
    void launch_multi(const std::vector<MJob>& up, const std::vector<MJob>& down, bool nv) {
        if (nv) { launch_multi_as<false, true>(up); launch_multi_as<false, false>(down); }
        else { launch_multi_as<true, true>(up); launch_multi_as<true, false>(down); }
    }
    void add_jobs(std::vector<Job>& up, std::vector<Job>& down, int L, int e, int half, const uint8_t* at_dev) {
        const LayerDesc& d = md_.layers[L];
        size_t at[4], bytes[4];
        parts(d.nvfp4, at, bytes);
        const int row0 = half * unit_rows(false);
        for (int entry : group_[e]) {
            up.push_back({at_dev + at[0], at_dev + at[1], d.nvfp4 ? d.w13_global[e] : 1.f, row0, entry / 8, entry});
            down.push_back({at_dev + at[2], at_dev + at[3], d.nvfp4 ? d.w2_global[e] : 1.f, row0, entry, entry});
        }
    }
    template <bool MX, bool UP> void launch_as(const std::vector<Job>& jobs) {
        if (jobs.empty()) return;
        if (jobs_used_ + jobs.size() > jobs_cap_) throw std::runtime_error("GPU backend: job buffer too small");
        std::copy(jobs.begin(), jobs.end(), h_jobs_ + jobs_used_);
        Job* at = jobs_ + jobs_used_;
        CK(cudaMemcpyAsync(at, h_jobs_ + jobs_used_, jobs.size() * sizeof(Job), cudaMemcpyHostToDevice, main_));
        jobs_used_ += jobs.size();
        k_expert<MX, UP, 16><<<dim3(unit_rows(!MX) / 16, unsigned(jobs.size())), expert_threads<MX, UP>, 0, main_>>>(at, UP ? qin_ : hidden_, UP ? hidden_ : parts_);
    }
    void launch(const std::vector<Job>& up, const std::vector<Job>& down, bool nv) {
        if (nv) { launch_as<false, true>(up); launch_as<false, false>(down); }
        else { launch_as<true, true>(up); launch_as<true, false>(down); }
    }
    // One expert for many tokens. at_dev: its one or two units. Uses xr_, wide_ and norm_ as scratch.
    void flush_fused_nvfp4(int L, bool clear_only = false) {
        if (clear_only) {
            for (int b = 0; b < 3; ++b) { fexp_up_[b].clear(); fexp_dn_[b].clear(); }
            return;
        }
        static constexpr int BNS[3] = {32, 64, 128};
        auto launch_bucket = [&](std::vector<FusedExp>& vec, int b, bool up) {
            if (vec.empty()) return;
            const int cnt = int(vec.size());
            const int BN = BNS[b];
            int ts = 0;
            for (auto& fx : vec) { fx.tile_start = ts; ts += (fx.n + BN - 1) / BN; }
            if (fexp_used_ + cnt > 512) fexp_used_ = 0;
            FusedExp* dst = d_fexp_ + fexp_used_;
            std::copy(vec.begin(), vec.end(), h_fexp_ + fexp_used_);
            CK(cudaMemcpyAsync(dst, h_fexp_ + fexp_used_, size_t(cnt) * sizeof(FusedExp), cudaMemcpyHostToDevice, main_));
            fexp_used_ += cnt;
            const float* in = up ? qin_ : hidden_;
            float* out = up ? hidden_ : parts_;
            const int K = up ? H : EH;
            if (b == 0) {
                if (up) k_nvfp4_64x32<true><<<dim3(H / 64, ts), 128, 0, main_>>>(dst, cnt, in, entries_, out, K);
                else    k_nvfp4_64x32<false><<<dim3(H / 64, ts), 128, 0, main_>>>(dst, cnt, in, entries_, out, K);
            } else if (b == 1) {
                if (up) k_nvfp4_fused<128, 64, 8, 4, true><<<dim3(H / 128, ts), 256, 0, main_>>>(dst, cnt, in, entries_, out, K);
                else    k_nvfp4_fused<128, 64, 8, 4, false><<<dim3(H / 128, ts), 256, 0, main_>>>(dst, cnt, in, entries_, out, K);
            } else {
                if (up) k_nvfp4_fused<128, 128, 8, 8, true><<<dim3(H / 128, ts), 256, 0, main_>>>(dst, cnt, in, entries_, out, K);
                else    k_nvfp4_fused<128, 128, 8, 8, false><<<dim3(H / 128, ts), 256, 0, main_>>>(dst, cnt, in, entries_, out, K);
            }
            vec.clear();
        };
        for (int b = 0; b < 3; ++b) launch_bucket(fexp_up_[b], b, true);
        for (int b = 0; b < 3; ++b) launch_bucket(fexp_dn_[b], b, false);
        (void)L;
    }

    int nvfp4_bucket(int n) const {
        if (n <= 32) return 0;      // 64x32
        if (n <= 64) return 1;      // 128x64
        if (n >= 161 && n <= 192) return 1; // 128x64 avoids wasting 25% of 128x128 tile
        return 2;                   // 128x128
    }

    void add_fused_nvfp4(int L, int e, const uint8_t* at_dev) {
        const LayerDesc& d = md_.layers[L];
        size_t at[4], bytes[4];
        parts(true, at, bytes);
        const int n = int(group_[e].size());
        const int b = nvfp4_bucket(n);
        fexp_up_[b].push_back({at_dev + at[0], at_dev + at[1], d.w13_global[e], 0, group_at_[e], n, 0});
        fexp_dn_[b].push_back({at_dev + at[2], at_dev + at[3], d.w2_global[e], 0, group_at_[e], n, 0});
    }

    void expert_batch(int L, int e, const uint8_t* const* at_dev, int halves) {
        const LayerDesc& d = md_.layers[L];
        const int n = int(group_[e].size()), rows = unit_rows(d.nvfp4);
        const int* entries = entries_ + group_at_[e];
        size_t at[4], bytes[4];
        parts(d.nvfp4, at, bytes);
        const float zero = 0.f;
        for (int step = 0; step < 2; ++step) {
            const bool up = step == 0;
            const int cols = up ? H : EH, pieces = int(bytes[step * 2] / 8);
            const float alpha = (d.nvfp4 ? P26 * (up ? d.w13_global[e] : d.w2_global[e]) : P20);
            if (bf16_) k_gather<<<n, 256, 0, main_>>>(up ? qin_ : hidden_, entries, up, cols, (ushort4*)xr_);
            else k_gather<<<n, 256, 0, main_>>>(up ? qin_ : hidden_, entries, up, cols, (float4*)xr_);
            for (int h = 0; h < halves; ++h) {
                const uint2* w = (const uint2*)(at_dev[h] + at[step * 2]);
                const uint8_t* s = at_dev[h] + at[step * 2 + 1];
                if (bf16_) {
                    if (d.nvfp4) k_unpack_bf16<false><<<blocks_for(pieces), 256, 0, main_>>>(w, s, (ushort4*)wide_, pieces);
                    else k_unpack_bf16<true><<<blocks_for(pieces), 256, 0, main_>>>(w, s, (ushort4*)wide_, pieces);
                    gemm_bf16(alpha, wide_, rows, cols, n, norm_);
                    k_scatter<<<n, 256, 0, main_>>>(norm_, entries, up, h * rows, rows, up ? hidden_ : parts_);
                    continue;
                }
                if (d.nvfp4) k_unpack_f32<false><<<blocks_for(pieces), 256, 0, main_>>>(w, s, (float4*)wide_, pieces);
                else k_unpack_f32<true><<<blocks_for(pieces), 256, 0, main_>>>(w, s, (float4*)wide_, pieces);
                cb(tn(rows, n, cols, &alpha, wide_, cols, xr_, cols, &zero, norm_, rows));
                k_scatter<<<n, 256, 0, main_>>>(norm_, entries, up, h * rows, rows, up ? hidden_ : parts_);
            }
        }
    }

    // Whether an expert is used so much more than some cached one that copying it now pays off later.
    bool worth_caching(int unit) const {
        for (const Resident& r : cached_)
            if (r.unit == FREE || (r.unit >= 0 && r.visit != visit_ && use_[r.unit] < 0.4f * use_[unit])) return true;
        return false;
    }
    // The card works on what was launched before while the CPU computes these.
    void run_on_host(int L, const std::vector<int>& experts) {
        const LayerDesc& d = md_.layers[L];
        const float* x[HOST_B * 8];
        float* out[HOST_B * 8];
        HostJob jobs[128];
        int n = 0, count = 0;
        host_entries_.clear();
        for (int e : experts) {
            const size_t w13 = size_t(e) * H * (d.nvfp4 ? H / 2 : H), s13 = size_t(e) * H * (d.nvfp4 ? H / 16 : H / 32);
            const size_t w2 = size_t(e) * H * (d.nvfp4 ? EH / 2 : EH), s2 = size_t(e) * H * (d.nvfp4 ? EH / 16 : EH / 32);
            jobs[count++] = {d.nvfp4, d.w13 + w13, d.w13_scales + s13, d.w2 + w2, d.w2_scales + s2, d.nvfp4 ? d.w13_global[e] : 1.f,
                             d.nvfp4 ? d.w2_global[e] : 1.f, int(group_[e].size()), x + n, out + n};
            for (int entry : group_[e]) { x[n] = h_qin_ + size_t(entry / 8) * H; out[n++] = h_parts_ + size_t(entry) * H; host_entries_.push_back(entry); }
        }
        { Timed t(*this, "experts on the CPU"); host_.experts(jobs, count); }
        stats_.expert_host += uint64_t(count);
        std::sort(host_entries_.begin(), host_entries_.end());
        for (size_t i = 0; i < host_entries_.size();) { // neighbouring rows in one copy
            size_t k = i + 1;
            while (k < host_entries_.size() && host_entries_[k] == host_entries_[k - 1] + 1) ++k;
            const size_t at = size_t(host_entries_[i]) * H;
            CK(cudaMemcpyAsync(parts_ + at, h_parts_ + at, (k - i) * H * 4, cudaMemcpyHostToDevice, main_));
            i = k;
        }
    }

    // Milliseconds, measured on a Quadro M4000 and 8 cores of a Xeon E5-1680 v3 (3.2 GHz). Fixed numbers rather than timings at run time,
    // because the choice changes the rounding: the same input must give the same output.
    static constexpr double MS_TILE = 0.50, MS_EXPERT = 0.06, MS_UPLOAD = 0.45, MS_SMALL = 0.10, MS_SMALL_TOKEN = 0.012;
    double card_ms(bool nv, int n, bool cached) const {
        if (!n) return 0;
        const double upload = cached ? 0 : MS_UPLOAD * (nv ? 1 : 2);
        if (n < (nv ? 33 : 24)) return upload + MS_SMALL + MS_SMALL_TOKEN * n;
        return upload + MS_EXPERT + MS_TILE * ((n + 63) / 64);
    }
    double host_ms(bool nv, int n) const {
        const double few = (nv ? 0.17 : 0.34) * ((n + 3) / 4), many = 0.35 + 0.0255 * ((n + 15) / 16 * 16);
        return (n <= (nv ? 12 : 8) ? few : many) * 8 / host_.threads;
    }
    // Gives the CPU whole experts and the tokens beyond a multiple of 64 of others, those first that save the card the most time for the
    // CPU's, until both need equally long. Takes them out of group_.
    void share_experts(int L) {
        const LayerDesc& d = md_.layers[L];
        struct Choice { int e, n; double saved, cost; };
        std::vector<Choice> choices;
        double card = 0, cpu = 0;
        const int halves = d.nvfp4 ? 1 : 2;
        for (int e = 0; e < 128; ++e) {
            const int n = int(group_[e].size());
            if (!n) continue;
            bool cached = true;
            for (int h = 0; h < halves; ++h) cached = cached && where_[unit_of(L, e, h)] >= 0;
            const double all = card_ms(d.nvfp4, n, cached);
            card += all;
            const int rest = n > 64 ? n % 64 : 0;
            Choice best{e, n, all, host_ms(d.nvfp4, n)};
            if (rest) {
                const Choice part{e, rest, all - card_ms(d.nvfp4, n - rest, cached), host_ms(d.nvfp4, rest)};
                if (part.saved * best.cost > best.saved * part.cost) best = part;
            }
            choices.push_back(best);
        }
        std::stable_sort(choices.begin(), choices.end(), [](const Choice& a, const Choice& b) { return a.saved * b.cost > b.saved * a.cost; });
        batches_.clear();
        shared_ = 0;
        for (const Choice& c : choices) {
            if (cpu + c.cost > (card - c.saved) * share_ || shared_ + c.n > share_rows_) continue;
            cpu += c.cost;
            card -= c.saved;
            const size_t e = size_t(c.e), left = group_[e].size() - size_t(c.n);
            const int* entries = h_entries_ + group_at_[e] + left;
            const size_t w13 = e * H * (d.nvfp4 ? H / 2 : H), s13 = e * H * (d.nvfp4 ? H / 16 : H / 32);
            const size_t w2 = e * H * (d.nvfp4 ? EH / 2 : EH), s2 = e * H * (d.nvfp4 ? EH / 16 : EH / 32);
            batches_.push_back({d.nvfp4, d.w13 + w13, d.w13_scales + s13, d.w2 + w2, d.w2_scales + s2, d.nvfp4 ? d.w13_global[e] : 1.f,
                                d.nvfp4 ? d.w2_global[e] : 1.f, c.n, entries, h_share_x_, h_share_out_ + size_t(shared_) * H});
            std::copy(entries, entries + c.n, h_share_entries_ + shared_);
            shared_ += c.n;
            group_[e].resize(left);
        }
        if (batches_.empty()) return;
        std::stable_sort(batches_.begin(), batches_.end(), [](const HostBatch& a, const HostBatch& b) { return a.tokens > b.tokens; });
        stats_.expert_host += batches_.size();
        sharing_ = true;
        helper_->start([this] {
            CK(cudaEventSynchronize(input_there_));
            host_.batches(batches_.data(), int(batches_.size()));
            share_end_ = Clock::now();
        });
    }
    void finish_share() {
        if (!sharing_) return;
        if (profile_ == 2) { // which side was done first
            const auto from = Clock::now();
            CK(cudaStreamSynchronize(main_));
            const auto card = Clock::now();
            helper_->wait();
            auto& t = times_[share_end_ > card ? "share: CPU longer by" : "share: card longer by"];
            t.first += std::abs(std::chrono::duration<double>(share_end_ - card).count());
            ++t.second;
            add_time("share: launched to done", from);
        }
        helper_->wait();
        sharing_ = false;
        k_from_host<<<shared_, 192, 0, main_>>>((const ushort4*)h_share_out_, h_share_entries_, parts_);
    }

    void moe(int L, int B) {
        const LayerDesc& d = md_.layers[L];
        const bool hybrid = host_experts_ && B <= HOST_B, share = share_ > 0 && B > HOST_B;
        if (hybrid) CK(cudaMemcpyAsync(h_qin_, qin_, size_t(B) * H * 4, cudaMemcpyDeviceToHost, main_));
        dense(layers_[L].router, 128, H, qin_, route_, B);
        k_route<<<B, 128, 0, main_>>>(route_, layers_[L].router_bias, d_chosen_, weights_);
        CK(cudaMemcpyAsync(h_chosen_, d_chosen_, size_t(B) * 8 * sizeof(int), cudaMemcpyDeviceToHost, main_));
        // After this wait nothing is running, so job buffers and all cached experts of earlier layers are free to overwrite.
        { Timed t(*this, "wait: router scores"); CK(cudaStreamSynchronize(main_)); }
        section("router");
        if (share) {
            if (std::exchange(sharing_, false)) helper_->wait(); // left over from a pass that failed
            CK(cudaMemcpyAsync(h_share_x_, qin_, size_t(B) * H * 4, cudaMemcpyDeviceToHost, to_host_));
            CK(cudaEventRecord(input_there_, to_host_));
        }
        jobs_used_ = 0;
        ++visit_;
        for (auto& g : group_) g.clear();
        for (int t = 0; t < B; ++t) {
            if (h_chosen_[t * 8] < 0) throw std::runtime_error("GPU backend: routing scores are not finite");
            for (int i = 0; i < 8; ++i) group_[h_chosen_[t * 8 + i]].push_back(t * 8 + i);
        }

        for (int e = 0, n = 0; e < 128; ++e) {
            group_at_[e] = n;
            std::copy(group_[e].begin(), group_[e].end(), h_entries_ + n);
            n += int(group_[e].size());
        }
        CK(cudaMemcpyAsync(entries_, h_entries_, size_t(B) * 8 * 4, cudaMemcpyHostToDevice, main_));

        int wanted[128]; // tokens per expert on both sides
        for (int e = 0; e < 128; ++e) wanted[e] = int(group_[e].size());
        if (share) share_experts(L);

        const int halves = d.nvfp4 ? 1 : 2;
        const bool use_multi = !bf16_ && B > 1 && B <= MAX_DRAFT;
        up_jobs_.clear(); down_jobs_.clear();
        mup_jobs_.clear(); mdn_jobs_.clear();
        mjobs_used_ = 0;
        missing_.clear(); batched_.clear(); on_host_.clear();
        int fetched = 0;
        for (int e = 0; e < 128; ++e) {
            if (!wanted[e]) continue;
            if (group_[e].empty()) { for (int h = 0; h < halves; ++h) use_[unit_of(L, e, h)] += use_step_ * float(wanted[e]); continue; }
            bool all = true;
            int first_miss = -1;
            for (int h = 0; h < halves; ++h) {
                const int u = unit_of(L, e, h), at = where_[u];
                use_[u] += use_step_ * float(wanted[e]);
                if (at >= 0) cached_[at].visit = visit_;
                else { all = false; if (first_miss < 0) first_miss = u; }
            }
            if (!all && hybrid && int(group_[e].size()) <= opt_.host_tokens && !(fetched == 0 && worth_caching(first_miss))) { on_host_.push_back(e); continue; }
            if (!all) { missing_.push_back(e); ++fetched; continue; }
            stats_.expert_hits += halves;
            if (int(group_[e].size()) >= batch_from_) { batched_.push_back(e); continue; }
            for (int h = 0; h < halves; ++h) {
                const uint8_t* p = slot_at(where_[unit_of(L, e, h)]);
                if (use_multi && group_[e].size() > 1) add_mjobs(mup_jobs_, mdn_jobs_, L, e, h, p);
                else add_jobs(up_jobs_, down_jobs_, L, e, h, p);
            }
        }
        launch(up_jobs_, down_jobs_, d.nvfp4);
        if (use_multi) launch_multi(mup_jobs_, mdn_jobs_, d.nvfp4);
        const bool fused_nv = !bf16_ && d.nvfp4;
        bool qin_rounded = false;
        auto ensure_rounded = [&] {
            if (!qin_rounded) {
                // Router wait already finished; qin_ is no longer needed unrounded after moe().
                if (share) CK(cudaStreamWaitEvent(main_, input_there_, 0));
                k_round<<<blocks_for(B * H / 4), 256, 0, main_>>>((const float4*)qin_, (float4*)qin_, B * H / 4);
                qin_rounded = true;
            }
        };
        bool grouping = false;
        auto can_fuse = [&](int n) { return fused_nv && n >= batch_from_ && n <= (grouping ? 32 : fused_max_); };
        flush_fused_nvfp4(L, true);
        fexp_used_ = 0;
#ifdef __linux__
        groups_used_ = 0;
        grouping = gemm128_ && group_w_[0] && B >= 512;
#endif
        const int group_from = d.nvfp4 ? 33 : 24; // fewer tokens leave too much of a tile of 64 empty
        auto can_group = [&](int n) { return grouping && n >= group_from; };
        // Partition cached batched experts: run large ones (cuBLAS) during missing_ fetches to overlap PCIe,
        // and queue small/medium NVFP4 experts to launch together in one multi-expert grid (avoiding wave waste).
        size_t next_batched = 0;
        std::vector<int> batched_big, batched_fuse;
        if (fused_nv) {
            for (int e : batched_) {
                if (can_fuse(int(group_[e].size()))) batched_fuse.push_back(e);
                else batched_big.push_back(e);
            }
            batched_.swap(batched_big);
        }
#ifdef __linux__
        if (grouping) {
            batched_big.clear();
            for (int e : batched_) {
                const int n = int(group_[e].size());
                if (!can_group(n)) { batched_big.push_back(e); continue; }
                const uint8_t* at[2];
                for (int h = 0; h < halves; ++h) at[h] = slot_at(where_[unit_of(L, e, h)]);
                group_add(L, e, at, halves, n);
            }
            group_flush();
            batched_.swap(batched_big);
        }
#endif
        auto run_batched = [&] {
            const int e = batched_[next_batched++];
            const uint8_t* at[2];
            for (int h = 0; h < halves; ++h) at[h] = slot_at(where_[unit_of(L, e, h)]);
            expert_batch(L, e, at, halves);
        };
        if (!missing_.empty() && next_batched < batched_.size()) run_batched();
        section("experts, cached, few tokens");
        int pending_rings[RING];
        bool ring_held[RING] = {};
        int n_pending_rings = 0;
        auto flush_streamed_fuse = [&] {
            if (fexp_up_[0].empty() && fexp_up_[1].empty() && fexp_up_[2].empty()) return;
            ensure_rounded();
            flush_fused_nvfp4(L);
            for (int i = 0; i < n_pending_rings; ++i) {
                CK(cudaEventRecord(dev_free_[pending_rings[i]], main_));
                ring_held[pending_rings[i]] = false;
            }
            n_pending_rings = 0;
        };
        for (int e : missing_) {
            up_jobs_.clear(); down_jobs_.clear();
            int used[2] = {-1, -1};
            const uint8_t* at_dev[2];
            const int gn = int(group_[e].size());
            const bool fuse_this = can_fuse(gn);
            if (fuse_this && n_pending_rings >= RING - 4) flush_streamed_fuse();
            for (int h = 0; h < halves; ++h) {
                const int at = where_[unit_of(L, e, h)];
                const uint8_t* p;
                if (at >= 0) { p = slot_at(at); ++stats_.expert_hits; }
                else {
                    if (ring_held[ring_next_ % RING]) flush_streamed_fuse();
                    cudaEvent_t arrived;
                    p = fetch(L, e, h, arrived, used[h]);
                    if (next_batched < batched_.size()) {
                        if (n_pending_rings > 0 && !fuse_this) flush_streamed_fuse();
                        run_batched();
                    }
                    CK(cudaStreamWaitEvent(main_, arrived, 0));
                }
                at_dev[h] = p;
            }
            if (gn >= batch_from_) {
                if (fuse_this) {
                    add_fused_nvfp4(L, e, at_dev[0]);
                    for (int r : used) if (r >= 0) { pending_rings[n_pending_rings++] = r; ring_held[r] = true; }
                    used[0] = used[1] = -1;
#ifdef __linux__
                } else if (can_group(gn)) {
                    group_add(L, e, at_dev, halves, gn);
#endif
                } else {
                    flush_streamed_fuse();
                    expert_batch(L, e, at_dev, halves);
                }
            } else {
                mup_jobs_.clear(); mdn_jobs_.clear();
                for (int h = 0; h < halves; ++h) {
                    if (use_multi && gn > 1) add_mjobs(mup_jobs_, mdn_jobs_, L, e, h, at_dev[h]);
                    else add_jobs(up_jobs_, down_jobs_, L, e, h, at_dev[h]);
                }
                launch(up_jobs_, down_jobs_, d.nvfp4);
                if (use_multi) launch_multi(mup_jobs_, mdn_jobs_, d.nvfp4);
            }
            for (int r : used) if (r >= 0) CK(cudaEventRecord(dev_free_[r], main_));
        }
        while (next_batched < batched_.size()) run_batched();
        for (int e : batched_fuse) add_fused_nvfp4(L, e, slot_at(where_[unit_of(L, e, 0)]));
        flush_streamed_fuse();
#ifdef __linux__
        group_flush();
#endif
        if (!on_host_.empty()) run_on_host(L, on_host_);
        finish_share();
        section("experts, streamed and batched");
        k_combine<<<B, 256, 0, main_>>>(parts_, weights_, moe_);
    }

    // Pack temporary buffers into the front of one allocation. At a pass
    // boundary the unused tail can hold experts until a larger batch arrives.
    // History stays in permanent slots so resizing never moves a live KV page.
    uint8_t* scratch_ = nullptr;
    size_t scratch_bytes_ = 0, permanent_ = 0, layout_ = 0;

    size_t scratch_layout(size_t B) {
        auto align = [](size_t b) { return (b + 511) & ~size_t(511); }; // textures need 512
        auto place = [&](float** p, size_t n, size_t& off) {
            if (scratch_) *p = (float*)(scratch_ + off);
            off += align(n * sizeof(float));
        };
        size_t bytes = 0;
        // Always live across a layer.
        place(&x_, B * H, bytes);
        place(&block_res_, B * H, bytes);
        place(&res_, B * H, bytes);
        place(&blocks_, B * BLK * H, bytes);
        place(&pre_hidden_, B * H, bytes);
        place(&pre_blocks_, B * H, bytes);
        place(&prev_hidden_, B * H, bytes);
        place(&prev_blocks_, B * H, bytes);
        place(&qin_, B * H, bytes);
        place(&norm_, B * H, bytes);
        place(&acc_, B * NH * 2, bytes);

        // Shared between attention (phase 1) and MoE (phase 2).
        const size_t arena = bytes;
        size_t p1 = arena;
        place(&msgs_, B * 4 * H, p1);
        place(&qkv_, B * 3 * H, p1);
        place(&kin_, B * H, p1);
        oproj_ = scratch_ ? kin_ : nullptr; // oproj_ is written after kin_ is consumed
        place(&vin_, B * H, p1);
        const size_t gate_base = p1;
        place(&q_, B * QD, p1);
        place(&agate_, B * QD, p1);
        place(&attn_, B * QD, p1);
        place(&kraw_, B * KVD, p1);
        size_t gp = gate_base; // cat_/down_/forget_/gain_ (9280) fit in q_/agate_/attn_/kraw_ (10240)
        place(&cat_, B * 2 * H, gp);
        place(&down_, B * 64, gp);
        place(&forget_, B * H, gp);
        place(&gain_, B * H, gp);
        place(&k_, B * KVD, p1);
        place(&vraw_, B * KVD, p1);
        place(&v_, B * KVD, p1);
        place(&rel_, B * NH * DREL, p1);
        place(&sinks_, B * NH, p1);
        place(&dyn_, B * 64, p1);

        size_t p2 = arena;
        place(&moe_, B * H, p2);
        place(&route_, B * 128, p2);
        place(&hidden_, B * 8 * EH, p2);
        place(&parts_, B * 8 * H, p2);
        place(&weights_, B * 8, p2);
        bytes = std::max(p1, p2);

        const size_t rel_rows = std::min(B, size_t(REL_STEP));
        place(&rel_logits_, rel_rows * NH * REL, bytes);
        place(&logits_, host_head_ ? 1 : size_t(MAX_DRAFT) * VOCAB, bytes);
        place(&wide_, bf16_ ? size_t(QD) * H / 2 : size_t(QD) * H, bytes);
        place(&xr_, bf16_ ? B * H : B * 2 * H, bytes);
        const bool grouped = group_experts_wanted_ && B >= 512;
        if (scratch_) group_w_[0] = group_w_[1] = nullptr;
        if (grouped) { place(&group_w_[0], size_t(H) * GROUP * H, bytes); place(&group_w_[1], size_t(EH) * GROUP * H, bytes); }
        layout_ = B;
        return bytes;
    }

    void resize_scratch(int tokens) {
        const size_t B = size_t(std::max(tokens, 4));
        if (layout_ == B) return;
        const size_t bytes = scratch_layout(B);
        const size_t slots = std::min(size_t(UNITS), permanent_ + (scratch_bytes_ - bytes) / UNIT);
        for (size_t i = slots; i < cached_.size(); ++i)
            if (cached_[i].unit >= 0) where_[cached_[i].unit] = -1;
        cached_.resize(slots);
    }

    // -------- attention history of full layers

    uint8_t* slot_at(int i) const { return size_t(i) < permanent_ ? cache_ + size_t(i) * UNIT :
        scratch_ + scratch_bytes_ - (size_t(i) - permanent_ + 1) * UNIT; }
    static KvPage host_page() {
        void* p = nullptr;
        CK(cudaHostAlloc(&p, PAGE_BYTES, cudaHostAllocDefault));
        return KvPage(p, [](void* q) { cudaFreeHost(q); });
    }
    // Gives up the least used expert for history. Queued work of the main stream may still read it: write to it on that stream or wait.
    int take_slot() {
        int best = -1;
        for (int i = 0; i < int(permanent_); ++i) {
            const int unit = cached_[i].unit;
            if (unit == FREE) { best = i; break; }
            if (unit != HISTORY && (best < 0 || use_[unit] < use_[cached_[best].unit])) best = i;
        }
        if (best < 0) throw std::runtime_error("GPU backend: no VRAM left for attention history");
        if (cached_[best].unit >= 0) where_[cached_[best].unit] = -1;
        cached_[best] = {HISTORY, 0};
        return best;
    }
    void reserve_stage() { while (stage_.size() < 2 * SEGMENT) stage_.push_back(take_slot()); }
    // Only between passes, when nothing is running.
    void release(Slot& s) {
        for (int u : s.unit) if (u >= 0) cached_[u].unit = FREE;
        s.unit.clear(); s.host.clear();
        s.spilled = s.synced = 0;
        if (std::any_of(slots_, slots_ + 48, [](const Slot& o) { return o.spilled > 0; })) return;
        for (int u : stage_) cached_[u].unit = FREE;
        stage_.clear();
    }
    // Brings the first `upto` tokens of the host's copy up to date and waits for the main stream.
    void download(Slot& s, int upto) {
        while (s.synced < upto) {
            const int p = s.synced / PAGE, from = s.synced % PAGE, to = std::min(PAGE, upto - p * PAGE);
            if (p == int(s.host.size())) s.host.push_back(host_page());
            else if (s.host[p].use_count() > 1) {
                KvPage own = host_page();
                std::memcpy(own.get(), s.host[p].get(), PAGE_BYTES);
                s.host[p] = std::move(own);
            }
            for (int part = 0; part < 2; ++part) {
                const size_t at = size_t(part * PAGE + from) * KVD * 2;
                CK(cudaMemcpyAsync((uint8_t*)s.host[p].get() + at, slot_at(s.unit[p]) + at, size_t(to - from) * KVD * 2, cudaMemcpyDeviceToHost, main_));
            }
            s.synced = p * PAGE + to;
        }
        CK(cudaStreamSynchronize(main_));
    }
    // Makes sure there are pages in VRAM for tokens up to `end`.
    void make_room(Slot& s, int end) {
        while (int(s.unit.size()) * PAGE < end) {
            if (int(s.unit.size()) - s.spilled < resident_) { s.unit.push_back(take_slot()); continue; }
            reserve_stage();
            download(s, (s.spilled + 1) * PAGE); // its wait also makes the stage safe to write from the copy stream
            const int u = s.unit[s.spilled];
            s.unit[s.spilled++] = -1;
            s.unit.push_back(u);
        }
    }
    template<bool FULL, bool HALF>
    void attend(const void* k, const void* v, int cap, KvSpan span, int from, int to, int pos, int B, int off = 0) {
        auto* acc = (float2*)acc_ + size_t(off) * NH;
        const float* q = q_ + size_t(off) * QD;
        const float* sinks = sinks_ + size_t(off) * NH;
        const float* gate = agate_ + size_t(off) * QD;
        float* out = attn_ + size_t(off) * QD;
        if (B >= 24)
            k_tile<FULL, HALF><<<dim3(NH, (B + 31) / 32), 128, 0, main_>>>(q, rel_logits_, sinks, gate, k, v, cap, span, from, to, acc, out, pos, B);
        else
            k_attend<FULL, HALF><<<dim3(NH, B), 256, 0, main_>>>(q, rel_logits_, sinks, gate, k, v, cap, span, from, to, acc, out, pos);
    }

    void rel_slice(const float* rel_proj, int off, int n) {
        const float one = 1.f, zero = 0.f;
        cb(cublasSgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, REL, n * NH, DREL, &one, rel_proj, REL, rel_ + size_t(off) * NH * DREL, DREL, &zero, rel_logits_, REL));
    }

    template<bool HALF>
    void attend_window(Slot& s, const float* rel_proj, int pos, int B) {
        const bool staged = B > s.cap - WINDOW;
        const int start = staged ? std::min(pos, WINDOW) : pos;
        const int cap = staged ? start + B : s.cap;
        void* k = staged ? window_k_ : s.k;
        void* v = staged ? window_v_ : s.v;
        // Copy a contiguous range in the working window, splitting at a ring wrap.
        auto transfer = [&](bool save, int offset, int count) {
            constexpr size_t stride = KVD * (HALF ? 2 : 4);
            while (count > 0) {
                const int at = (pos - start + offset) % s.cap;
                const int n = std::min(count, s.cap - at);
                auto move = [&](void* ring, void* window) {
                    auto* a = (uint8_t*)ring + at * stride;
                    auto* b = (uint8_t*)window + offset * stride;
                    CK(cudaMemcpyAsync(save ? a : b, save ? b : a, n * stride, cudaMemcpyDeviceToDevice, main_));
                };
                move(s.k, k);
                move(s.v, v);
                offset += n;
                count -= n;
            }
        };
        if (staged) transfer(false, 0, start);
        k_store_kv<false, HALF><<<dim3(NKV, B), 128, 0, main_>>>(k_, v_, k, v, cap, KvSpan{}, start);
        for (int off = 0; off < B; off += REL_STEP) {
            const int n = std::min(B - off, REL_STEP);
            rel_slice(rel_proj, off, n);
            attend<false, HALF>(k, v, cap, KvSpan{}, 0, 0, start + off, n, off);
        }
        if (staged) {
            const int keep = std::min(B, WINDOW);
            transfer(true, start + B - keep, keep);
        }
    }

    // Stores the keys and values of all B tokens; computes the output of the last `rows` ones, whose queries start at row 0.
    void attend_full(Slot& s, const float* rel_proj, int pos, int B, int rows) {
        const int end = pos + B, query = end - rows;
        make_room(s, end);
        KvSpan now{};
        now.first = pos / PAGE;
        for (int p = now.first; p * PAGE < end; ++p) now.page[p - now.first] = (__half*)slot_at(s.unit[p]);
        k_store_kv<true, true><<<dim3(NKV, B), 128, 0, main_>>>(k_, v_, nullptr, nullptr, 1, now, pos);
        for (int first = 0; first * PAGE < end; first += SEGMENT) {
            const int stop = std::min(first + SEGMENT, int(s.unit.size())), side = first / SEGMENT % 2;
            const bool streamed = first < s.spilled;
            KvSpan span{};
            span.first = first;
            if (streamed) CK(cudaStreamWaitEvent(copy_, stage_free_[side], 0));
            for (int p = first; p < stop; ++p) {
                uint8_t* at = slot_at(p < s.spilled ? stage_[side * SEGMENT + p - first] : s.unit[p]);
                span.page[p - first] = (__half*)at;
                if (p >= s.spilled) continue;
                CK(cudaMemcpyAsync(at, s.host[p].get(), PAGE_BYTES, cudaMemcpyHostToDevice, copy_));
                stats_.kv_streamed_bytes += PAGE_BYTES;
            }
            if (streamed) {
                CK(cudaEventRecord(stage_ready_[side], copy_));
                CK(cudaStreamWaitEvent(main_, stage_ready_[side], 0));
            }
            for (int off = 0; off < rows; off += REL_STEP) {
                const int n = std::min(rows - off, REL_STEP);
                if (first * PAGE >= query + off + n) continue;
                rel_slice(rel_proj, off, n);
                attend<true, true>(nullptr, nullptr, 1, span, first * PAGE, std::min(stop * PAGE, end), query + off, n, off);
            }
            if (streamed) CK(cudaEventRecord(stage_free_[side], main_));
        }
    }

    // -------- layers

    // The last layer has full attention, and nothing reads its output except the scores of the last token. Earlier tokens only need
    // their keys and values there. The two output convolutions reach back 3 tokens each, so 7 rows give an exact last row and history.
    static constexpr int TAIL = 8;
    // tail: only the last TAIL rows leave the layer, as rows 0 to TAIL - 1 of x_. For full layers without messages and block boundary.
    void run_layer(int L, int slot, int pos, int B, const float* msgs, int& nb, bool tail = false) {
        const LayerDesc& d = md_.layers[L];
        const Layer& l = layers_[L];
        Slot& s = slots_[slot];
        std::swap(x_, block_res_); // the input of this layer; x_ is written again at its end

        const float *h[3] = {block_res_, block_res_, block_res_};
        int hs = H;
        if (l.attn_res_q) {
            float* mixed = d.full ? qkv_ : res_;
            attn_res(blocks_, BLK, nb, block_res_, l.attn_res_q, d.full ? 3 : 1, mixed, B);
            for (int i = 0; i < 3; ++i) h[i] = mixed + (d.full ? i * H : 0);
            if (d.full) hs = 3 * H;
        }
        const float *qin = qin_, *kin = kin_, *vin = vin_;
        const int rows = tail ? TAIL : B;
        const size_t skip = size_t(B - rows);
        if (msgs && B == 1) {
            const GateJob jobs[3] = {{&l.gates[0], h[0], msgs, l.q_norm, qin_}, {&l.gates[1], h[1], msgs + H, l.k_norm, kin_},
                                     {&l.gates[2], h[2], msgs + 2 * H, l.v_norm, vin_}};
            gates_single(jobs, 3);
        } else if (msgs) {
            gate(l.gates[0], h[0], hs, msgs, l.q_norm, qin_, B);
            gate(l.gates[1], h[1], hs, msgs + H, l.k_norm, kin_, B);
            gate(l.gates[2], h[2], hs, msgs + 2 * H, l.v_norm, vin_, B);
        } else {
            rms(h[0] + skip * hs, hs, l.q_norm, qin_, rows);
            if (d.full) { rms(h[1], hs, l.k_norm, kin_, B); rms(h[2], hs, l.v_norm, vin_, B); }
            else kin = vin = qin_; // same input, same norm
        }

        section("residuals, gates, norms");
        float *kdyn = dyn_, *vdyn = dyn_ + size_t(B) * 32;
        if (B == 1) {
            Gemvs p(*this);
            p.add(l.wq, QD, H, qin, q_); p.add(l.gate_attn, QD, H, qin, agate_); p.add(l.wr, NH * DREL, H, qin, rel_); p.add(l.sink, NH, H, qin, sinks_);
            p.add(l.wk, KVD, H, kin, kraw_); p.add(l.wv, KVD, H, vin, vraw_);
            if (d.full) { p.add(l.k_conv_proj, 32, H, kin, kdyn); p.add(l.v_conv_proj, 32, H, vin, vdyn); }
            p.run();
        } else {
            dense(l.wq, QD, H, qin, q_, rows);
            dense(l.gate_attn, QD, H, qin, agate_, rows, true);
            dense(l.wr, NH * DREL, H, qin, rel_, rows, true);
            dense(l.sink, NH, H, qin, sinks_, rows, true);
            dense(l.wk, KVD, H, kin, kraw_, B, kin == qin);
            if (d.full) dense(l.k_conv_proj, 32, H, kin, kdyn, B, true);
            dense(l.wv, KVD, H, vin, vraw_, B, vin == qin);
            if (d.full) dense(l.v_conv_proj, 32, H, vin, vdyn, B, true);
        }
        const dim3 kv_channels(KVD / 256, B);
        if (d.full) {
            k_dynconv<<<kv_channels, 256, 0, main_>>>(kraw_, l.k_conv, kdyn, s.k_hist, k_);
            k_dynconv<<<kv_channels, 256, 0, main_>>>(vraw_, l.v_conv, vdyn, s.v_hist, v_);
        } else {
            k_conv<<<kv_channels, 256, 0, main_>>>(kraw_, l.k_conv, s.k_hist, nullptr, k_, KVD);
            k_conv<<<kv_channels, 256, 0, main_>>>(vraw_, l.v_conv, s.v_hist, nullptr, v_, KVD);
        }
        if (B > 1) {
            k_hist<<<KVD / 256, 256, 0, main_>>>(kraw_, s.k_hist, KVD, B);
            k_hist<<<KVD / 256, 256, 0, main_>>>(vraw_, s.v_hist, KVD, B);
        }

        if (draft_) { save_raw(slot, 0, kraw_, KVD, B); save_raw(slot, KVD, vraw_, KVD, B); }
        section("projections, K/V conv");
        const dim3 heads(NH, rows);
        k_clip<<<heads, 128, 0, main_>>>(q_, l.q_scale, HD, 22.627416997969522f, pos + int(skip), d.full);
        k_clip<<<heads, 128, 0, main_>>>(rel_, l.rel_scale, DREL, 8.f, pos + int(skip), d.full);
        if (d.full) {
            attend_full(s, l.rel_proj, pos, B, rows);
        } else {
            if (half_) attend_window<true>(s, l.rel_proj, pos, B);
            else attend_window<false>(s, l.rel_proj, pos, B);
        }
        section("attention");
        B = rows;
        const float* in = block_res_ + skip * H;
        const float* blocks = blocks_ + skip * BLK * H;
        dense(l.wo, H, QD, attn_, oproj_, B);
        if (draft_) save_raw(slot, 2 * KVD, oproj_, H, B);
        section("output projection");

        if (d.boundary) {
            conv(oproj_, l.attn_conv, s.attn_hist, nullptr, res_, H, B);
            CK(cudaMemcpy2DAsync(blocks_ + size_t(nb) * H, BLK * H * 4, block_res_, H * 4, H * 4, B, cudaMemcpyDeviceToDevice, main_));
            ++nb;
        } else {
            conv(oproj_, l.attn_conv, s.attn_hist, in, res_, H, B);
        }

        attn_res(blocks, BLK, nb, res_, l.mlp_res_q, 1, qkv_, B);
        if (msgs && B == 1) {
            const GateJob job{&l.gates[3], qkv_, msgs + 3 * H, l.mlp_norm, qin_};
            gates_single(&job, 1);
        } else if (msgs) gate(l.gates[3], qkv_, H, msgs + 3 * H, l.mlp_norm, qin_, B);
        else rms(qkv_, H, l.mlp_norm, qin_, B);
        section("residuals, gates, norms");
        moe(L, B);
        if (draft_) save_raw(slot, 2 * KVD + H, moe_, H, B);
        conv(moe_, l.mlp_conv, s.mlp_hist, res_, x_, H, B);
    }

    void save_raw(int slot, int channel, const float* x, int C, int B) { copy(raw_ + (size_t(slot) * CONV + channel) * MAX_DRAFT, x, size_t(B) * C); }
    void copy(float* dst, const float* src, size_t floats) { CK(cudaMemcpyAsync(dst, src, floats * 4, cudaMemcpyDeviceToDevice, main_)); }

public:
    Cuda(const ModelDesc& md, const Options& opt, Host host) : md_(md), opt_(opt), host_(std::move(host)) {
        if (opt_.chunk < 0 || opt_.chunk > 4096 || opt_.ctx < 256) throw std::runtime_error("GPU backend: invalid --chunk (0..4096) or --ctx (>= 256)");
    }
    void init() {
        if (const char* p = std::getenv("INKLING_GPU_PROFILE")) profile_ = std::atoi(p);
        int n = 0;
        CK(cudaGetDeviceCount(&n));
        if (n < 1) throw std::runtime_error("no CUDA device");
        CK(cudaSetDevice(0));
        cudaDeviceProp prop{};
        CK(cudaGetDeviceProperties(&prop, 0));
        total_mem_ = prop.totalGlobalMem;
        const bool small = prop.totalGlobalMem < (size_t(6) << 30);
        auto chosen = [&](int option) { return option < 0 ? small : option > 0; };
        const char *no_bf16 = std::getenv("INKLING_NO_BF16"), *from = std::getenv("INKLING_BATCH_FROM"); // for measurements
        const char *fmax = std::getenv("INKLING_FUSED_MAX");
        sm52_ = prop.major == 5 && prop.minor == 2;
#ifdef __linux__
        group_experts_wanted_ = sm52_ && prop.totalGlobalMem >= (size_t(6) << 30) && !std::getenv("INKLING_NO_ASM") && !std::getenv("INKLING_NO_GROUPS");
#endif
        bf16_ = prop.major >= 8 && !(no_bf16 && *no_bf16 == '1');
        batch_from_ = from ? std::max(1, std::atoi(from)) : bf16_ ? BATCH_FROM_BF16 : BATCH_FROM;
        fused_max_ = fmax ? std::atoi(fmax) : 64;
        half_ = chosen(opt_.half_window);
        host_experts_ = opt_.host_experts != 0 && host_.experts;
        if (host_experts_ && host_.batches && host_.threads >= 4)
            share_ = (opt_.host_share >= 0 ? opt_.host_share : sm52_ ? 100 : 0) / 100.0; // other cards: not measured yet
        if (opt_.host_head < 0 && host_.head) {
            // Keep unembed (879 MiB) on GPU whenever it leaves room for scratch and at least 128 cached expert units.
            size_t available = 0, total = 0;
            CK(cudaMemGetInfo(&available, &total));
            host_head_ = false;
            const int probe_chunk = opt_.chunk > 0 ? opt_.chunk : 1024;
            const size_t rings = size_t(40) * 2 * (WINDOW + HOST_B) * KVD * (half_ ? 2 : 4);
            const size_t win = size_t(2) * (WINDOW + probe_chunk) * KVD * (half_ ? 2 : 4);
            const size_t trunk_est = size_t(1304) << 20;
            const size_t unembed_bytes = size_t(VOCAB) * H * 2;
            const size_t fixed = trunk_est + unembed_bytes + rings + win + (size_t(opt_.reserve_mb) << 20) + (128u << 20) + size_t(RING) * UNIT;
            host_head_ = available < fixed + scratch_layout(probe_chunk) + size_t(128) * UNIT;
        } else {
            host_head_ = opt_.host_head > 0 && host_.head;
        }
        CK(cudaStreamCreate(&main_));
        CK(cudaStreamCreate(&copy_));
        cb(cublasCreate(&blas_));
        cb(cublasSetStream(blas_, main_));
        cb(cublasSetAtomicsMode(blas_, CUBLAS_ATOMICS_NOT_ALLOWED));
        for (int i = 0; i < RING; ++i) {
            CK(cudaEventCreateWithFlags(&pin_free_[i], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&dev_free_[i], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&arrived_[i], cudaEventDisableTiming));
        }
        for (cudaEvent_t* e : {&stage_ready_[0], &stage_ready_[1], &stage_free_[0], &stage_free_[1]}) CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        ring_pin_ = pin<uint8_t>(RING * UNIT, cudaHostAllocWriteCombined);
        ring_dev_ = (uint8_t*)dev(RING * UNIT);
        if (opt_.pin_experts) pin_experts();
        register_weights();
        upload_weights();

        if (opt_.chunk == 0) {
            // Reserve the sliding rings, transfer buffers and cuBLAS workspace.
            // Leave at least half of the remaining space (or 96 units) for permanent experts and KV pages.
            size_t available = 0, total = 0;
            CK(cudaMemGetInfo(&available, &total));
            const size_t rings = size_t(40) * 2 * (WINDOW + HOST_B) * KVD * (half_ ? 2 : 4);
            const size_t fixed = rings + (size_t(opt_.reserve_mb) << 20) + (128u << 20);
            const size_t budget = available > fixed ? (available - fixed) / 2 : 0;
            int n = 2048;
            while (n > 64 && scratch_layout(n) > budget) n /= 2;
            opt_.chunk = std::min(n, opt_.ctx);
        }

        // Each sliding layer keeps just enough extra space for short passes
        // and draft rollback. Longer passes share a single working window.
        const int extra = std::min(opt_.chunk, HOST_B);
        if (opt_.chunk > extra) {
            const size_t bytes = size_t(WINDOW + opt_.chunk) * KVD * (half_ ? 2 : 4);
            window_k_ = dev(bytes);
            window_v_ = dev(bytes);
        }
        const size_t hist_floats = size_t(3) * (2 * KVD + 2 * H);
        hist_bytes_ = 48 * hist_floats * 4;
        hist_ = (float*)dev(hist_bytes_);
        for (int i = 0; i < 48; ++i) {
            const int L = i < 24 ? i : 6 + (i - 24) % 12;
            Slot& s = slots_[i];
            s.full = L % 6 == 5;
            if (!s.full) {
                s.cap = WINDOW + extra;
                s.k = dev(size_t(s.cap) * KVD * (half_ ? 2 : 4));
                s.v = dev(size_t(s.cap) * KVD * (half_ ? 2 : 4));
            }
            s.k_hist = hist_ + i * hist_floats;
            s.v_hist = s.k_hist + 3 * KVD;
            s.attn_hist = s.v_hist + 3 * KVD;
            s.mlp_hist = s.attn_hist + 3 * H;
        }

        const size_t B = size_t(std::max(opt_.chunk, 4)); // at least 4: gates_single
        scratch_ = (uint8_t*)dev(scratch_layout(B));
#ifdef __linux__
        load_asm(); // needs the context that the allocations above created
#endif
        scratch_bytes_ = scratch_layout(B);
        jobs_cap_ = 4 * B * 8; // up and down, two halves
        entries_ = (int*)dev(B * 8 * 4);
        h_entries_ = pin<int>(B * 8 * 4);
        jobs_ = (Job*)dev(jobs_cap_ * sizeof(Job));
        h_jobs_ = pin<Job>(jobs_cap_ * sizeof(Job));
        d_mjobs_ = (MJob*)dev(512 * sizeof(MJob));
        h_mjobs_ = pin<MJob>(512 * sizeof(MJob));
#ifdef __linux__
        if (group_experts_wanted_) { h_shift_ = pin<int>(size_t(GROUPS) * 64 * sizeof(int)); }
#endif
        d_fexp_ = (FusedExp*)dev(512 * sizeof(FusedExp));
        h_fexp_ = pin<FusedExp>(512 * sizeof(FusedExp));
        h_io_ = pin<float>(std::max(B * H, size_t(MAX_DRAFT) * VOCAB) * 4);
        before_ = (float*)dev(hist_bytes_);
        raw_ = devf(size_t(48) * CONV * MAX_DRAFT);
        if (host_experts_) { h_qin_ = pin<float>(size_t(HOST_B) * H * 4); h_parts_ = pin<float>(size_t(HOST_B) * 8 * H * 4); }
        if (share_ > 0) {
            CK(cudaStreamCreate(&to_host_));
            CK(cudaEventCreateWithFlags(&input_there_, cudaEventDisableTiming));
            share_rows_ = int(B * 4);
            h_share_x_ = pin<float>(B * H * 4);
            h_share_out_ = pin<uint16_t>(size_t(share_rows_) * H * 2);
            h_share_entries_ = pin<int>(size_t(share_rows_) * 4);
            batches_.reserve(128);
            helper_ = std::make_unique<Helper>();
        }
        d_chosen_ = (int*)dev(B * 8 * sizeof(int));
        h_chosen_ = pin<int>(B * 8 * sizeof(int));
        up_jobs_.reserve(256); down_jobs_.reserve(256);
        missing_.reserve(128); batched_.reserve(128); on_host_.reserve(128); host_entries_.reserve(HOST_B * 8);
        reset();

        // Let cuBLAS allocate its workspace before the rest of the memory is taken.
        const float one = 1.f, zero = 0.f;
        if (bf16_) gemm_bf16(1.f, wide_, QD, H, int(B), q_);
        else cb(tn(QD, int(B), H, &one, wide_, H, xr_, H, &zero, q_, QD));
        CK(cudaStreamSynchronize(main_));

        size_t free_bytes = 0, total = 0;
        CK(cudaMemGetInfo(&free_bytes, &total));
        const size_t reserve = size_t(opt_.reserve_mb) << 20;
        size_t count = free_bytes > reserve ? (free_bytes - reserve) / UNIT : 0;
        count = std::min(count, size_t(UNITS));
        void* p = nullptr;
        while (count >= 16 && cudaMalloc(&p, count * UNIT) != cudaSuccess) count -= 16;
        if (p) device_.push_back(p); else count = 0;
        cache_ = (uint8_t*)p;
        permanent_ = count;
        cached_.resize(count);
        where_.assign(UNITS, -1);
        use_.assign(UNITS, 0.f);
        // Every pass reads all of the history but only some experts, so history may take most of the slots. A pass writes to at most three
        // pages, and the page after them must not push out either.
        resident_ = (int(count - count / 8) - 2 * SEGMENT) / 8;
        if (resident_ < (opt_.chunk > PAGE ? 4 : 3)) throw std::runtime_error("GPU backend: too little free VRAM (" + std::to_string(free_bytes >> 20) + " MiB)");
    }
    ~Cuda() override {
        for (const auto& [name, t] : times_) std::fprintf(stderr, "[gpu profile] %-26s %9.1f ms  %ld calls\n", name.c_str(), t.first * 1e3, t.second);
        if (main_) cudaStreamSynchronize(main_);
        if (copy_) cudaStreamSynchronize(copy_);
        helper_.reset();
        if (to_host_) { cudaStreamSynchronize(to_host_); cudaStreamDestroy(to_host_); }
        if (input_there_) cudaEventDestroy(input_there_);
        if (blas_) cublasDestroy(blas_);
        for (void* p : device_) cudaFree(p);
        for (void* p : pinned_) cudaFreeHost(p);
        for (cudaEvent_t e : {stage_ready_[0], stage_ready_[1], stage_free_[0], stage_free_[1]}) if (e) cudaEventDestroy(e);
        for (auto* set : {pin_free_, dev_free_, arrived_}) for (int i = 0; i < RING; ++i) if (set[i]) cudaEventDestroy(set[i]);
        if (main_) cudaStreamDestroy(main_);
        if (copy_) cudaStreamDestroy(copy_);
    }

    int ctx() const override { return opt_.ctx; }
    int chunk() const override { return opt_.chunk; }
    Stats stats() const override {
        Stats s = stats_;
        for (const Resident& r : cached_) s.cache_slots += r.unit != HISTORY;
        s.cache_bytes = size_t(s.cache_slots) * UNIT;
        for (const Slot& slot : slots_) { s.kv_host_pages += slot.spilled; s.kv_pages += int(slot.unit.size()) - slot.spilled; }
        return s;
    }
    void reset() override {
        CK(cudaMemsetAsync(hist_, 0, hist_bytes_, main_));
        CK(cudaStreamSynchronize(main_));
        for (Slot& s : slots_) release(s);
        len_ = draft_ = 0;
    }

    KvPage new_page() override { return host_page(); }
    bool half_window() const override { return half_; }

    void rewind(int len) override {
        const int kept = len - (len_ - draft_);
        if (draft_ < 1 || kept < 1 || kept > draft_) throw std::runtime_error("GPU backend: these tokens cannot be taken back");
        // Attention only looks at positions before the current one, and what comes next overwrites the rest. Only the convolutions remember more.
        if (kept < draft_) k_rewind<<<dim3(CONV / 256, 48), 256, 0, main_>>>(before_, raw_, hist_, kept);
        CK(cudaStreamSynchronize(main_));
        CK(cudaGetLastError());
        len_ = len;
        draft_ = 0;
    }

    void mtp_ensure_full(int needed) {
        if (needed <= mtp_full_cap_) return;
        int nc = std::max(2048, mtp_full_cap_ ? mtp_full_cap_ : 2048);
        while (nc < needed) nc *= 2;
        __half* nk = (__half*)dev(size_t(nc) * KVD * 2);
        __half* nv = (__half*)dev(size_t(nc) * KVD * 2);
        if (mtp_layers_[1].kv_k && mtp_full_cap_ > 0) {
            CK(cudaMemcpyAsync(nk, mtp_layers_[1].kv_k, size_t(mtp_full_cap_) * KVD * 2, cudaMemcpyDeviceToDevice, main_));
            CK(cudaMemcpyAsync(nv, mtp_layers_[1].kv_v, size_t(mtp_full_cap_) * KVD * 2, cudaMemcpyDeviceToDevice, main_));
        }
        mtp_layers_[1].kv_k = nk;
        mtp_layers_[1].kv_v = nv;
        mtp_full_cap_ = nc;
    }

    void mtp_dense(const unsigned short* W, int rows, int cols, const float* x, float* out, int B) {
        if (bf16_ && B >= 4) {
            k_pack<<<blocks_for(B * cols / 4), 256, 0, main_>>>((const float4*)x, (ushort4*)xr_, B * cols / 4);
            gemm_bf16(1.f, W, rows, cols, B, out);
            return;
        }
        launch_bf16_small(W, rows, cols, x, out, B, main_);
    }

    void mtp_store_ctx_kv(int start_pos, int N) {
        if (!mtp_enabled_ || N <= 0) return;
        if (start_pos + N > mtp_full_cap_) mtp_ensure_full(start_pos + N);
        constexpr int SLICE = 128;
        for (int off = 0; off < N; off += SLICE) {
            const int n = std::min(SLICE, N - off);
            const float* f0 = mtp_feat_[0] + size_t(off) * H;
            const float* f1 = mtp_feat_[1] + size_t(off) * H;
            const float* f2 = mtp_feat_[2] + size_t(off) * H;
            const float* f3 = mtp_feat_[3] + size_t(off) * H;
            for (int i = 0; i < 3; ++i) {
                const auto& ml = mtp_layers_[i];
                const auto& a = mtp_alpha_[i];
                k_mtp_mix_norm<<<n, 256, 0, main_>>>(f0, f1, f2, f3, a[0], a[1], a[2], a[3], ml.dflare_norm, mtp_ctx_buf_);
                // For large prefill slices use cublas via dense() (fast!); for small slices use k_bf16_gemm_small!
                if (n >= 4 && !bf16_) {
                    // Use dense() safely: rows=KVD=1024, cols=H=2304 fits in wide_ (3072*2304) and xr_ (B*2*H)!
                    dense(ml.k_proj_ctx, KVD, H, mtp_ctx_buf_, mtp_ck_buf_, n);
                    dense(ml.v_proj_ctx, KVD, H, mtp_ctx_buf_, mtp_cv_buf_, n, true);
                } else {
                    mtp_dense(ml.k_proj_ctx, KVD, H, mtp_ctx_buf_, mtp_ck_buf_, n);
                    mtp_dense(ml.v_proj_ctx, KVD, H, mtp_ctx_buf_, mtp_cv_buf_, n);
                }
                const int ring_mask = ml.is_local ? 2047 : 0;
                k_mtp_norm_rope<<<dim3(NKV, n), HD, 0, main_>>>(mtp_ck_buf_, mtp_cv_buf_, ml.k_norm_ctx, mtp_inv_freq_,
                                                                ml.kv_k, ml.kv_v, NKV, start_pos + off, ring_mask, true);
            }
        }
        for (int c = 0; c < 4; ++c)
            CK(cudaMemcpyAsync(mtp_last_feat_[c], mtp_feat_[c] + size_t(N - 1) * H, size_t(H) * 4, cudaMemcpyDeviceToDevice, main_));
    }

    bool attach_mtp(const MtpDesc& d) override {
        if (mtp_enabled_) return true;
        if (total_mem_ < (size_t(6) << 30) || host_head_) return false;
        // Count exact GPU bytes needed for MTP weights + feat buffers + scratch.
        auto align256 = [](size_t b) { return (b + 255) & ~size_t(255); };
        size_t wbytes = 0;
        for (int i = 0; i < 3; ++i) {
            wbytes += align256(size_t(H) * 2) * 3;
            wbytes += align256(size_t(HD) * 2) * 3;
            wbytes += align256(size_t(QD) * H * 2) * 2;
            wbytes += align256(size_t(KVD) * H * 2) * 4;
            wbytes += align256(size_t(9216) * H * 2) * 3;
        }
        wbytes += align256(size_t(H) * 4) + align256(size_t(H) * 2) * 2;
        wbytes += align256(size_t(768) * 512 * 2) + align256(size_t(768) * 4608 * 2) + align256(size_t(768) * 4);
        wbytes += align256(size_t(VOCAB) * 256 * 2) + align256(size_t(VOCAB) * 4) + align256(size_t(HD / 2) * 4);
        const int feat_cap = std::max(opt_.chunk, MAX_DRAFT);
        const size_t need_slots = (wbytes + UNIT - 1) / UNIT;
        // Leave at least 512 permanent expert slots + KV headroom!
        if (permanent_ < need_slots + 512) return false;
        // Carve contiguous region from the tail of permanent cache_!
        const size_t base_slot = permanent_ - need_slots;
        for (size_t i = base_slot; i < permanent_; ++i) {
            if (cached_[i].unit >= 0) where_[cached_[i].unit] = -1;
            cached_[i] = {HISTORY, 0};
        }
        uint8_t* arena = cache_ + base_slot * UNIT;
        size_t off = 0;
        auto place_up = [&](void** dst, const void* src, size_t bytes) {
            uint8_t* p = arena + off;
            off += align256(bytes);
            for (size_t done = 0; done < bytes;) {
                const int r = int(ring_next_++ % RING);
                const size_t n = std::min(UNIT, bytes - done);
                CK(cudaEventSynchronize(pin_free_[r]));
                std::memcpy(ring_pin_ + r * UNIT, (const uint8_t*)src + done, n);
                CK(cudaMemcpyAsync(p + done, ring_pin_ + r * UNIT, n, cudaMemcpyHostToDevice, copy_));
                CK(cudaEventRecord(pin_free_[r], copy_));
                done += n;
            }
            *dst = p;
        };
        for (int i = 0; i < 3; ++i) {
            const auto& s = d.layers[i];
            auto& ml = mtp_layers_[i];
            ml.is_local = s.is_local;
            place_up((void**)&ml.dflare_norm, s.dflare_norm, H * 2);
            place_up((void**)&ml.input_norm, s.input_norm, H * 2);
            place_up((void**)&ml.post_attn_norm, s.post_attn_norm, H * 2);
            place_up((void**)&ml.q_norm, s.q_norm, HD * 2);
            place_up((void**)&ml.k_norm, s.k_norm, HD * 2);
            place_up((void**)&ml.k_norm_ctx, s.k_norm_ctx, HD * 2);
            place_up((void**)&ml.q_proj, s.q_proj, size_t(QD) * H * 2);
            place_up((void**)&ml.k_proj, s.k_proj, size_t(KVD) * H * 2);
            place_up((void**)&ml.v_proj, s.v_proj, size_t(KVD) * H * 2);
            place_up((void**)&ml.k_proj_ctx, s.k_proj_ctx, size_t(KVD) * H * 2);
            place_up((void**)&ml.v_proj_ctx, s.v_proj_ctx, size_t(KVD) * H * 2);
            place_up((void**)&ml.o_proj, s.o_proj, size_t(H) * QD * 2);
            place_up((void**)&ml.gate_proj, s.gate_proj, size_t(9216) * H * 2);
            place_up((void**)&ml.up_proj, s.up_proj, size_t(9216) * H * 2);
            place_up((void**)&ml.down_proj, s.down_proj, size_t(H) * 9216 * 2);
        }
        place_up((void**)&mtp_mask_embed_, d.mask_embed, H * 4);
        place_up((void**)&mtp_norm_, d.norm, H * 2);
        place_up((void**)&mtp_markov_norm_, d.markov_dflare_norm, H * 2);
        place_up((void**)&mtp_rnn_state_w_, d.rnn_proj_state, size_t(768) * 512 * 2);
        place_up((void**)&mtp_rnn_ctx_w_, d.rnn_proj_ctx, size_t(768) * 4608 * 2);
        place_up((void**)&mtp_rnn_bias_, d.rnn_proj_bias, 768 * 4);
        place_up((void**)&mtp_fold_w_, d.fold_weight, size_t(VOCAB) * 256 * 2);
        place_up((void**)&mtp_fold_bias_, d.fold_bias, size_t(VOCAB) * 4);
        float inv_f[HD / 2];
        for (int k = 0; k < HD / 2; ++k) inv_f[k] = 1.f / std::pow(1000000.f, float(2 * k) / float(HD));
        place_up((void**)&mtp_inv_freq_, inv_f, sizeof(inv_f));
        CK(cudaStreamSynchronize(copy_));

        mtp_alpha_ = d.fuse_alpha;
        mtp_markov_w1_host_ = d.markov_w1;
        mtp_feat_cap_ = feat_cap;
        for (int c = 0; c < 4; ++c) {
            mtp_feat_[c] = devf(size_t(feat_cap) * H);
            mtp_last_feat_[c] = devf(H);
        }
        for (int i : {0, 2}) {
            mtp_layers_[i].kv_k = (__half*)dev(size_t(2048) * KVD * 2);
            mtp_layers_[i].kv_v = (__half*)dev(size_t(2048) * KVD * 2);
        }
        mtp_ensure_full(std::min(opt_.ctx, 4096));
        mtp_ctx_buf_ = devf(size_t(128) * H);
        mtp_ck_buf_ = devf(size_t(128) * KVD);
        mtp_cv_buf_ = devf(size_t(128) * KVD);
        mtp_block_x_ = devf(size_t(MAX_DRAFT) * H);
        mtp_res_ = devf(size_t(MAX_DRAFT) * H);
        mtp_nbuf_ = devf(size_t(MAX_DRAFT) * H);
        mtp_q_ = devf(size_t(MAX_DRAFT) * QD);
        mtp_k_ = devf(size_t(MAX_DRAFT) * KVD);
        mtp_v_ = devf(size_t(MAX_DRAFT) * KVD);
        mtp_attn_ = devf(size_t(MAX_DRAFT) * QD);
        mtp_o_ = devf(size_t(MAX_DRAFT) * H);
        mtp_gate_ = devf(size_t(MAX_DRAFT) * 9216);
        mtp_up_ = devf(size_t(MAX_DRAFT) * 9216);
        mtp_mlp_ = devf(size_t(MAX_DRAFT) * H);
        mtp_base_logits_ = devf(size_t(MAX_DRAFT - 1) * VOCAB);
        mtp_f_rnn_ = devf(H);
        mtp_ctx_in_ = devf(size_t(MAX_DRAFT - 1) * 2 * H);
        mtp_ctx_proj_ = devf(size_t(MAX_DRAFT - 1) * 768);
        mtp_state_ = devf(256);
        mtp_state_in_ = devf(512);
        mtp_raw_step_ = devf(768);
        mtp_latent_ = devf(256);
        mtp_anchor_ = devf(H);
        mtp_bval_ = devf(256);
        mtp_bidx_ = (int*)dev(256 * sizeof(int));
        mtp_out_id_ = (int*)dev(sizeof(int));
        h_mtp_id_ = pin<int>(sizeof(int));
        h_mtp_w1_ = pin<float>(256 * sizeof(float));
        h_mtp_emb_ = pin<float>(H * sizeof(float));
        resident_ = std::max(4, (int(base_slot - base_slot / 8) - 2 * SEGMENT) / 8);
        mtp_enabled_ = true;
        mtp_reset();
        return true;
    }
    bool has_mtp() const override { return mtp_enabled_; }
    void mtp_reset() override {
        if (!mtp_enabled_) return;
        for (int c = 0; c < 4; ++c) CK(cudaMemsetAsync(mtp_last_feat_[c], 0, size_t(H) * 4, main_));
    }
    void mtp_commit(int start_pos, int count) override {
        if (!mtp_enabled_) return;
        mtp_store_ctx_kv(start_pos, count);
    }
    void mtp_draft(const float* anchor_emb, int anchor_tok, int anchor_pos, int k_spec, int* out_ids) override {
        if (!mtp_enabled_ || k_spec < 1 || k_spec > MAX_DRAFT - 1) throw std::runtime_error("GPU backend: invalid mtp_draft");
        const int B = k_spec + 1;
        if (anchor_pos + B > mtp_full_cap_) mtp_ensure_full(anchor_pos + B);
        std::memcpy(h_mtp_emb_, anchor_emb, size_t(H) * 4);
        CK(cudaMemcpyAsync(mtp_anchor_, h_mtp_emb_, size_t(H) * 4, cudaMemcpyHostToDevice, main_));
        k_mtp_fill_block<<<B, 256, 0, main_>>>(mtp_anchor_, mtp_mask_embed_, mtp_block_x_, B);
        for (int i = 0; i < 3; ++i) {
            const auto& ml = mtp_layers_[i];
            if (i == 0) {
                copy(mtp_res_, mtp_block_x_, size_t(B) * H);
                rms(mtp_block_x_, H, ml.input_norm, mtp_nbuf_, B);
            } else {
                k_mtp_res_add_norm<<<B, 256, 0, main_>>>(mtp_res_, mtp_mlp_, ml.input_norm, mtp_nbuf_);
            }
            mtp_dense(ml.q_proj, QD, H, mtp_nbuf_, mtp_q_, B);
            mtp_dense(ml.k_proj, KVD, H, mtp_nbuf_, mtp_k_, B);
            mtp_dense(ml.v_proj, KVD, H, mtp_nbuf_, mtp_v_, B);
            const int ring_mask = ml.is_local ? 2047 : 0;
            k_mtp_norm_rope<<<dim3(NH, B), HD, 0, main_>>>(mtp_q_, nullptr, ml.q_norm, mtp_inv_freq_, nullptr, nullptr, NH, anchor_pos, 0, false);
            k_mtp_norm_rope<<<dim3(NKV, B), HD, 0, main_>>>(mtp_k_, mtp_v_, ml.k_norm, mtp_inv_freq_, ml.kv_k, ml.kv_v, NKV, anchor_pos, ring_mask, true);
            const int kv_start = ml.is_local ? std::max(0, anchor_pos - 1024) : 0;
            k_mtp_bi_attn<<<dim3(NH, B), 256, 0, main_>>>(mtp_q_, ml.kv_k, ml.kv_v, mtp_attn_, kv_start, anchor_pos + B, ring_mask);
            mtp_dense(ml.o_proj, H, QD, mtp_attn_, mtp_o_, B);
            k_mtp_res_add_norm<<<B, 256, 0, main_>>>(mtp_res_, mtp_o_, ml.post_attn_norm, mtp_nbuf_);
            mtp_dense(ml.gate_proj, 9216, H, mtp_nbuf_, mtp_gate_, B);
            mtp_dense(ml.up_proj, 9216, H, mtp_nbuf_, mtp_up_, B);
            k_mtp_silu_mul<<<(B * 9216 + 255) / 256, 256, 0, main_>>>(mtp_gate_, mtp_up_, B * 9216);
            mtp_dense(ml.down_proj, H, 9216, mtp_gate_, mtp_mlp_, B);
        }
        k_mtp_res_add_norm<<<B, 256, 0, main_>>>(mtp_res_, mtp_mlp_, mtp_norm_, mtp_block_x_);
        const float* mask_h = mtp_block_x_ + H;
        mtp_dense(unembed_, VOCAB, H, mask_h, mtp_base_logits_, k_spec);
        const auto& a3 = mtp_alpha_[3];
        k_mtp_mix_norm<<<1, 256, 0, main_>>>(mtp_last_feat_[0], mtp_last_feat_[1], mtp_last_feat_[2], mtp_last_feat_[3],
                                              a3[0], a3[1], a3[2], a3[3], mtp_markov_norm_, mtp_f_rnn_);
        k_mtp_concat_ctx<<<k_spec, 256, 0, main_>>>(mask_h, mtp_f_rnn_, mtp_ctx_in_);
        mtp_dense(mtp_rnn_ctx_w_, 768, 2 * H, mtp_ctx_in_, mtp_ctx_proj_, k_spec);
        CK(cudaMemsetAsync(mtp_state_, 0, 256 * sizeof(float), main_));
        int prev_tok = anchor_tok;
        for (int s = 0; s < k_spec; ++s) {
            const uint16_t* w1_row = mtp_markov_w1_host_ + size_t(prev_tok) * 256;
            for (int r = 0; r < 256; ++r) { const unsigned u = unsigned(w1_row[r]) << 16; std::memcpy(h_mtp_w1_ + r, &u, 4); }
            CK(cudaMemcpyAsync(mtp_state_in_, mtp_state_, 256 * sizeof(float), cudaMemcpyDeviceToDevice, main_));
            CK(cudaMemcpyAsync(mtp_state_in_ + 256, h_mtp_w1_, 256 * sizeof(float), cudaMemcpyHostToDevice, main_));
            k_bf16_gemm_small<1><<<768 / 16, 256, 0, main_>>>(mtp_rnn_state_w_, 768, 512, mtp_state_in_, mtp_raw_step_, 1);
            k_mtp_gru<<<1, 256, 0, main_>>>(mtp_raw_step_, mtp_ctx_proj_ + size_t(s) * 768, mtp_rnn_bias_, mtp_state_, mtp_latent_);
            k_mtp_argmax_blocks<<<256, 256, 0, main_>>>(mtp_base_logits_ + size_t(s) * VOCAB, mtp_fold_bias_,
                                                        (const uint4*)mtp_fold_w_, mtp_latent_, mtp_bval_, mtp_bidx_);
            k_mtp_argmax_final<<<1, 256, 0, main_>>>(mtp_bval_, mtp_bidx_, mtp_out_id_);
            CK(cudaMemcpyAsync(h_mtp_id_, mtp_out_id_, sizeof(int), cudaMemcpyDeviceToHost, main_));
            CK(cudaStreamSynchronize(main_));
            out_ids[s] = *h_mtp_id_;
            prev_tok = out_ids[s];
        }
    }

    void forward(const float* x, int B, int pos, float* logits, bool draft) override {
        if (draft && (B > MAX_DRAFT || !logits)) throw std::runtime_error("GPU backend: invalid draft");
        if (B < 1 || B > opt_.chunk) throw std::runtime_error("GPU backend: invalid chunk");
        if (pos != len_) throw std::runtime_error("GPU backend: tokens must follow each other");
        if (pos + B > opt_.ctx) throw std::runtime_error("Context is full: " + std::to_string(pos + B) + " tokens, the limit is " + std::to_string(opt_.ctx) + " (--ctx)");
        resize_scratch(B);
        use_step_ *= std::pow(1.002f, float(B)); // newer tokens count more; half-life about 350 tokens
        if (use_step_ > 1e15f) { for (float& u : use_) u /= use_step_; use_step_ = 1.f; }
        Timed whole(*this, "forward");
        mark_ = Clock::now();
        draft_ = draft ? B : 0;
        if (draft) copy(before_, hist_, hist_bytes_ / 4);
        std::memcpy(h_io_, x, size_t(B) * H * 4);
        CK(cudaMemcpyAsync(x_, h_io_, size_t(B) * H * 4, cudaMemcpyHostToDevice, main_));
        const bool cap_mtp = mtp_enabled_ && B <= mtp_feat_cap_;
        int nb = 0;
        for (int L = 0; L < 6; ++L) run_layer(L, L, pos, B, nullptr, nb);
        if (cap_mtp) copy(mtp_feat_[0], x_, size_t(B) * H);
        const int pre = nb;
        if (pre != 1) throw std::runtime_error("GPU backend: unexpected pre-loop block count");
        copy(pre_hidden_, x_, size_t(B) * H);
        copy(pre_blocks_, blocks_, size_t(B) * H);
        for (int L = 6; L < 18; ++L) run_layer(L, L, pos, B, nullptr, nb);
        for (int pass = 1; pass < 3; ++pass) {
            const int prev = nb - (pre + 1);
            if (prev != 1) throw std::runtime_error("GPU backend: unexpected loop block count");
            CK(cudaMemcpy2DAsync(prev_blocks_, H * 4, blocks_ + (pre + 1) * H, BLK * H * 4, H * 4, B, cudaMemcpyDeviceToDevice, main_));
            copy(prev_hidden_, x_, size_t(B) * H);
            copy(x_, pre_hidden_, size_t(B) * H);
            copy(blocks_, pre_blocks_, size_t(B) * H);
            nb = pre;
            for (int i = 0; i < 12; ++i) {
                attn_res(prev_blocks_, 1, prev, prev_hidden_, msg_q_[i], 4, msgs_, B);
                run_layer(6 + i, 24 + (pass - 1) * 12 + i, pos, B, msgs_, nb);
                if (cap_mtp && pass == 1 && i == 5) copy(mtp_feat_[1], x_, size_t(B) * H);
                if (cap_mtp && pass == 2 && i == 11) copy(mtp_feat_[2], x_, size_t(B) * H);
            }
        }
        const bool tail = !draft && !cap_mtp && B > 2 * TAIL;
        for (int L = 18; L < 24; ++L) run_layer(L, L, pos, B, nullptr, nb, tail && L == 23);
        if (cap_mtp) {
            attn_res(blocks_, BLK, nb, x_, final_res_q_, 1, norm_, B);
            rms(norm_, H, final_norm_, mtp_feat_[3], B);
            if (!draft) mtp_store_ctx_kv(pos, B);
        }
        if (logits) {
            const int n = draft ? B : 1; // rows wanted
            const size_t first = size_t(B - n);
            if (cap_mtp) {
                copy(qin_, mtp_feat_[3] + first * H, size_t(n) * H);
            } else {
                attn_res(blocks_ + first * BLK * H, BLK, nb, x_ + (tail ? size_t(TAIL - 1) : first) * H, final_res_q_, 1, norm_, n);
                rms(norm_, H, final_norm_, qin_, n);
            }
            if (host_head_) {
                CK(cudaMemcpyAsync(h_io_, qin_, size_t(n) * H * 4, cudaMemcpyDeviceToHost, main_));
            } else {
                if (bf16_) dense(unembed_, VOCAB, H, qin_, logits_, n);
                else if (n > 1) launch_bf16_small(unembed_, VOCAB, H, qin_, logits_, n, main_);
                else gemv(unembed_, VOCAB, H, qin_, logits_, n);
                k_softcap<<<blocks_for(n * VOCAB), 256, 0, main_>>>(logits_, n * VOCAB);
                CK(cudaMemcpyAsync(h_io_, logits_, size_t(n) * VOCAB * 4, cudaMemcpyDeviceToHost, main_));
            }
        }
        CK(cudaStreamSynchronize(main_));
        section("logits");
        CK(cudaGetLastError()); // a kernel launch reports its errors here
        len_ = pos + B;
        if (logits && host_head_) { Timed t(*this, "output head on the CPU"); host_.head(h_io_, draft ? B : 1, logits); }
        else if (logits) std::memcpy(logits, h_io_, size_t(draft ? B : 1) * VOCAB * 4);
    }

    void copy_slot(bool to_host, int slot, int len, float* k, float* v, int ring, std::vector<KvPage>& pages,
                   float* kh, float* vh, float* ah, float* mh) override {
        Slot& s = slots_[slot];
        if (to_host ? len != len_ : len > opt_.ctx) throw std::runtime_error("GPU backend: wrong state length");
        len_ = len;
        draft_ = 0;
        auto move = [&](float* host, float* device, size_t floats) {
            if (to_host) CK(cudaMemcpy(host, device, floats * 4, cudaMemcpyDeviceToHost));
            else CK(cudaMemcpy(device, host, floats * 4, cudaMemcpyHostToDevice));
        };
        if (s.full && to_host) {
            pages.clear(); // the caller's old references would force a copy
            download(s, len);
            pages = s.host;
        } else if (s.full) {
            release(s);
            const size_t n = size_t(len + PAGE - 1) / PAGE;
            if (pages.size() < n) throw std::runtime_error("GPU backend: incomplete state");
            s.host.assign(pages.begin(), pages.begin() + n);
            s.synced = len;
            s.spilled = std::max(0, int(n) - resident_);
            if (s.spilled) reserve_stage();
            s.unit.assign(size_t(s.spilled), -1);
            for (size_t p = size_t(s.spilled); p < n; ++p) {
                s.unit.push_back(take_slot());
                CK(cudaMemcpy(slot_at(s.unit[p]), s.host[p].get(), PAGE_BYTES, cudaMemcpyHostToDevice));
            }
        } else for (int p = std::max(0, len - WINDOW); p < len;) {
            const int hp = p % ring, dp = p % s.cap;
            const int n = std::min({len - p, s.cap - dp, ring - hp});
            const size_t from = size_t(hp) * KVD, at = size_t(dp) * KVD;
            const int count = n * KVD;
            float* const host[2] = {k + from, v + from};
            void* const ring_of[2] = {s.k, s.v};
            for (int i = 0; i < 2; ++i) {
                if (!half_) { move(host[i], (float*)ring_of[i] + at, size_t(count)); continue; }
                __half* on_card = (__half*)ring_of[i] + at; // the host keeps floats: converted on the card, through wide_
                if (to_host) k_from_half<<<blocks_for(count / 4), 256, 0, main_>>>(on_card, wide_, count);
                if (to_host) CK(cudaStreamSynchronize(main_));
                move(host[i], wide_, size_t(count));
                if (!to_host) k_to_half<<<blocks_for(count / 4), 256, 0, main_>>>(wide_, on_card, count);
                if (!to_host) CK(cudaStreamSynchronize(main_));
            }
            p += n;
        }
        move(kh, s.k_hist, 3 * KVD); move(vh, s.v_hist, 3 * KVD);
        move(ah, s.attn_hist, 3 * H); move(mh, s.mlp_hist, 3 * H);
    }
};

} // namespace

std::unique_ptr<Backend> Backend::create(const ModelDesc& model, const Options& options, Host host) {
    std::unique_ptr<Cuda> b(new Cuda(model, options, std::move(host)));
    b->init();
    return b;
}

} // namespace inkling::gpu
