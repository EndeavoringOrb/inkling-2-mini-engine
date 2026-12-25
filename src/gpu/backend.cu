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
// On small cards (Options::host_*) the CPU computes missing experts that only few tokens need, while the card computes the cached ones.
//
// Without that, results do not depend on what is cached: every expert output is stored per token and summed in ascending expert order, as the CPU
// engine does, with the CPU engine's BF16 roundings.
#include "backend.hpp"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <vector>

namespace inkling::gpu {
namespace {

constexpr int H = 2304, QD = 3072, KVD = 1024, NH = 24, NKV = 8, HD = 128, DREL = 16, REL = 1024, WINDOW = 1024;
constexpr int VOCAB = 200058, BLK = 5; // BLK: room for block states per token (at most 4 are used)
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

// ------------------------------------------------------------------------------------------------ norms, residuals, gates

// One block per token. weight may be null.
__global__ void k_rms(const float* in, int in_stride, const unsigned short* weight, float* out, int out_stride) {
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
            const ushort4 w = ((const ushort4*)weight)[i];
            v.x *= bf(w.x); v.y *= bf(w.y); v.z *= bf(w.z); v.w *= bf(w.w);
        }
        o[i] = v;
    }
}

struct RmsSet { struct { const float* in; const unsigned short* weight; float* out; } item[6]; };
__global__ void k_rms_set(RmsSet set) { // one token, one block per item
    __shared__ float tmp[8];
    const auto m = set.item[blockIdx.x];
    float s = 0;
    for (int i = threadIdx.x; i < H; i += 256) s += m.in[i] * m.in[i];
    const float scale = 1.f / sqrtf(block_sum(s, tmp) / H + EPS);
    for (int i = threadIdx.x; i < H; i += 256) m.out[i] = m.weight ? m.in[i] * scale * bf(m.weight[i]) : m.in[i] * scale;
}
// Message gate and the norm after it: rms(w, (1 - tanh(forget)) * h + tanh(gain) * m)
struct GateSet { struct { const float *h, *m, *forget, *gain; const unsigned short* weight; float* out; } item[3]; };
__global__ void k_gate_set(GateSet set) { // one token, one block per item
    __shared__ float tmp[8];
    const auto g = set.item[blockIdx.x];
    float v[H / 256], s = 0;
    for (int k = 0; k < H / 256; ++k) {
        const int i = k * 256 + threadIdx.x;
        v[k] = (1.f - tanhf(g.forget[i])) * g.h[i] + tanhf(g.gain[i]) * g.m[i];
        s += v[k] * v[k];
    }
    const float scale = 1.f / sqrtf(block_sum(s, tmp) / H + EPS);
    for (int k = 0; k < H / 256; ++k) g.out[k * 256 + threadIdx.x] = v[k] * scale * bf(g.weight[k * 256 + threadIdx.x]);
}

// Softmax mix of the normalized block states and the partial state, for nq queries. out: [t, nq, H] with out_stride floats per token.
__global__ void k_attn_res(const float* blocks, int nb, const float* partial, const float* queries, int nq, float* out, int out_stride) {
    __shared__ float tmp[8];
    const int t = blockIdx.x;
    float scale[BLK + 1], dot[4][BLK + 1];
    for (int b = 0; b <= nb; ++b) {
        const float* v = b < nb ? blocks + ((size_t)t * BLK + b) * H : partial + (size_t)t * H;
        float ss = 0, d[4] = {0, 0, 0, 0};
        for (int i = threadIdx.x; i < H; i += 256) {
            const float a = v[i];
            ss += a * a;
            for (int q = 0; q < nq; ++q) d[q] += a * queries[q * H + i];
        }
        scale[b] = 1.f / sqrtf(block_sum(ss, tmp) / H + EPS);
        for (int q = 0; q < nq; ++q) dot[q][b] = block_sum(d[q], tmp) * scale[b] * (1.f / 48.f);
    }
    for (int q = 0; q < nq; ++q) {
        float top = -1e30f, sum = 0;
        for (int b = 0; b <= nb; ++b) top = fmaxf(top, dot[q][b]);
        for (int b = 0; b <= nb; ++b) { dot[q][b] = expf(dot[q][b] - top); sum += dot[q][b]; }
        for (int b = 0; b <= nb; ++b) dot[q][b] = dot[q][b] / sum * scale[b];
    }
    for (int i = threadIdx.x; i < H; i += 256) {
        float acc[4] = {0, 0, 0, 0};
        for (int b = 0; b <= nb; ++b) {
            const float a = b < nb ? blocks[((size_t)t * BLK + b) * H + i] : partial[(size_t)t * H + i];
            for (int q = 0; q < nq; ++q) acc[q] += a * dot[q][b];
        }
        for (int q = 0; q < nq; ++q) out[(size_t)t * out_stride + q * H + i] = acc[q];
    }
}

// out = (1 - tanh(forget)) * h + tanh(gain) * m
__global__ void k_gate(const float* h, int hs, const float* m, int ms, const float* forget, const float* gain, float* out) {
    const size_t t = blockIdx.x;
    for (int i = threadIdx.x; i < H; i += 256)
        out[t * H + i] = (1.f - tanhf(forget[t * H + i])) * h[t * hs + i] + tanhf(gain[t * H + i]) * m[t * ms + i];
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
// One job is one expert (or half) and one token. Each lane keeps the inputs of one 8-byte piece in registers and walks over 32 rows; a
// butterfly then leaves one row sum per lane. Independent multiply-add chains, because Maxwell has no other way to hide their latency.
// Grid: x = groups of 32 rows, y = jobs. Threads: expert_threads<MX, UP>.
template <bool MX, bool UP> constexpr int PIECES = (UP ? H : EH) / (MX ? 8 : 16);
template <bool MX, bool UP> constexpr int expert_threads = (PIECES<MX, UP> + 31) / 32 * 32;
template <bool MX, bool UP> __global__ void k_expert(const Job* jobs, const float* in, float* out) {
    constexpr int COLS = UP ? H : EH, P = PIECES<MX, UP>, V = MX ? 8 : 16, WARPS = (P + 31) / 32;
    __shared__ float sums[WARPS][32];
    const Job j = jobs[blockIdx.y];
    const int c = threadIdx.x, lane = c & 31, warp = c >> 5, r0 = blockIdx.x * 32;
    float x[V], acc[32];
    const float4* from = (const float4*)(in + (size_t)j.src * COLS) + c * (V / 4);
#pragma unroll
    for (int q = 0; q < V / 4; ++q) {
        const float4 v = c < P ? round_bf(from[q]) : make_float4(0, 0, 0, 0);
        x[q * 4] = v.x * P100; x[q * 4 + 1] = v.y * P100; x[q * 4 + 2] = v.z * P100; x[q * 4 + 3] = v.w * P100;
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        uint2 v = make_uint2(0, 0);
        float scale = 0;
        if (c < P) {
            v = ((const uint2*)(j.w + (size_t)(r0 + i) * (P * 8)))[c];
            const unsigned e = j.s[(size_t)(r0 + i) * (COLS / (MX ? 32 : 16)) + (MX ? c >> 2 : c)];
            scale = MX ? __uint_as_float(e ? e << 23 : 0x00400000u) : e4m3<0>(e) * P120;
        }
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
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int i = 0; i < o; ++i) {
            const bool hi = lane & o;
            const float keep = hi ? acc[i + o] : acc[i], send = hi ? acc[i] : acc[i + o];
            acc[i] = keep + shfl_xor(send, o);
        }
    sums[warp][lane] = acc[0];
    __syncthreads();
    if (warp) return;
    float v = 0;
    for (int i = 0; i < WARPS; ++i) v += sums[i][lane];
    v = round_bf(v * (MX ? P20 : P26) * j.global);
    if (UP) {
        const float other = shfl_xor(v, 1);
        if (!(lane & 1)) out[(size_t)j.dst * EH + (j.row0 + r0 + lane) / 2] = round_bf(swiglu(v, other));
    } else {
        out[(size_t)j.dst * H + j.row0 + r0 + lane] = v;
    }
}

// With many tokens per expert: unpack the matrix to floats (times 2^-26 or 2^-20, see above) and leave the product to cuBLAS.
__device__ __forceinline__ void put(float4* out, size_t i, float4 v) { out[i] = v; }
__device__ __forceinline__ void put(ushort4* out, size_t i, float4 v) { out[i] = pack_bf(v); } // exact, see the top of this file
template <bool MX, class T> __global__ void k_unpack(const uint2* w, const uint8_t* s, T* out, int pieces) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < pieces; i += gridDim.x * 256) {
        const uint2 v = w[i];
        if (MX) {
            const unsigned e = s[i >> 2];
            const float f = __uint_as_float(e ? e << 23 : 0x00400000u) * P100;
            put(out, i * 2, make_float4(e4m3<0>(v.x) * f, e4m3<1>(v.x) * f, e4m3<2>(v.x) * f, e4m3<3>(v.x) * f));
            put(out, i * 2 + 1, make_float4(e4m3<0>(v.y) * f, e4m3<1>(v.y) * f, e4m3<2>(v.y) * f, e4m3<3>(v.y) * f));
        } else {
            const float f = e4m3<0>(s[i]) * P120 * P100;
            put(out, i * 4, make_float4(e2m1<0>(v.x) * f, e2m1<1>(v.x) * f, e2m1<2>(v.x) * f, e2m1<3>(v.x) * f));
            put(out, i * 4 + 1, make_float4(e2m1<4>(v.x) * f, e2m1<5>(v.x) * f, e2m1<6>(v.x) * f, e2m1<7>(v.x) * f));
            put(out, i * 4 + 2, make_float4(e2m1<0>(v.y) * f, e2m1<1>(v.y) * f, e2m1<2>(v.y) * f, e2m1<3>(v.y) * f));
            put(out, i * 4 + 3, make_float4(e2m1<4>(v.y) * f, e2m1<5>(v.y) * f, e2m1<6>(v.y) * f, e2m1<7>(v.y) * f));
        }
    }
}
// Collects the inputs of one expert's tokens. An entry is token * 8 + rank; the up projection reads by token, the down one by entry.
template <class T> __global__ void k_gather(const float* in, const int* entries, bool by_token, int cols, T* out) {
    const int e = entries[blockIdx.x];
    const float4* x = (const float4*)(in + (size_t)(by_token ? e / 8 : e) * cols);
    for (int i = threadIdx.x; i < cols / 4; i += 256) put(out, (size_t)blockIdx.x * (cols / 4) + i, round_bf(x[i]));
}
__global__ void k_scatter(const float* y, const int* entries, bool up, int row0, int rows, float* out) {
    const size_t e = entries[blockIdx.x];
    const float* v = y + (size_t)blockIdx.x * rows;
    if (up) for (int i = threadIdx.x; i < rows / 2; i += 256) out[e * EH + row0 / 2 + i] = round_bf(swiglu(round_bf(v[2 * i]), round_bf(v[2 * i + 1])));
    else for (int i = threadIdx.x; i < rows; i += 256) out[e * H + row0 + i] = round_bf(v[i]);
}

// out[t] = sum over the 8 experts in ascending order
__global__ void k_combine(const float* parts, const float* weights, float* out) {
    const size_t t = blockIdx.x;
    for (int i = threadIdx.x; i < H; i += 256) {
        float s = 0;
        for (int k = 0; k < 8; ++k) s += parts[(t * 8 + k) * H + i] * weights[t * 8 + k];
        out[t * H + i] = round_bf(s);
    }
}
__global__ void k_softcap(float* x, int n) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) x[i] = 30.f * tanhf(x[i] / 30.f);
}

// ------------------------------------------------------------------------------------------------ host side

struct Gate { unsigned short *down, *forget, *gain; };
struct Layer {
    float *attn_res_q = nullptr, *mlp_res_q, *q_scale, *rel_scale, *rel_proj;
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

class Cuda final : public Backend {
    ModelDesc md_;
    Options opt_;
    Host host_;
    bool bf16_ = false, half_ = false, host_experts_ = false, host_head_ = false, pinned_experts_ = false;
    int batch_from_ = BATCH_FROM;
    cudaStream_t main_{}, copy_{};
    cublasHandle_t blas_{};
    std::vector<void*> device_, pinned_;
    Layer layers_[24]{};
    Slot slots_[48]{};
    unsigned short *final_norm_, *unembed_;
    float *final_res_q_, *msg_q_[12];
    float* hist_ = nullptr;
    size_t hist_bytes_ = 0;
    int ring_, len_ = 0;

    // scratch, sized for one chunk
    float *x_, *block_res_, *res_, *blocks_, *pre_hidden_, *pre_blocks_, *prev_hidden_, *prev_blocks_, *msgs_, *qkv_, *qin_, *kin_, *vin_, *norm_,
        *cat_, *down_, *forget_, *gain_, *q_, *agate_, *attn_, *kraw_, *k_, *vraw_, *v_, *rel_, *rel_logits_, *sinks_, *oproj_, *dyn_, *moe_,
        *route_, *hidden_, *parts_, *weights_, *logits_, *wide_, *xr_, *acc_;
    Job* jobs_;
    float *h_io_, *h_route_, *h_weights_;
    static constexpr int HOST_B = 16;          // tokens per pass up to which the CPU computes experts
    float *h_qin_ = nullptr, *h_parts_ = nullptr; // their inputs [HOST_B, H] and outputs [HOST_B * 8, H]
    float *before_ = nullptr, *raw_ = nullptr;    // of a draft pass: convolution history before it, and what went into it
    int draft_ = 0;                               // tokens of the last pass, if it was a draft
    Job* h_jobs_;
    size_t jobs_cap_ = 0, jobs_used_ = 0;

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

    void gemv(const unsigned short* W, int rows, int cols, const float* x, float* out, int B) {
        k_gemv<<<dim3((rows + 15) / 16, B), 256, cols * sizeof(float), main_>>>(W, rows, cols, x, out);
    }
    static int blocks_for(int n4) { return std::min(4096, (n4 + 255) / 256); }
    // rounded: xr_ already holds this x
    void dense(const unsigned short* W, int rows, int cols, const float* x, float* out, int B, bool rounded = false) {
        if (B < 4) { gemv(W, rows, cols, x, out, B); return; }
        if (bf16_) {
            if (!rounded) k_pack<<<blocks_for(B * cols / 4), 256, 0, main_>>>((const float4*)x, (ushort4*)xr_, B * cols / 4);
            gemm_bf16(1.f, W, rows, cols, B, out);
            return;
        }
        if (!rounded) k_round<<<blocks_for(B * cols / 4), 256, 0, main_>>>((const float4*)x, (float4*)xr_, B * cols / 4);
        k_expand<<<blocks_for(rows * cols / 4), 256, 0, main_>>>((const uint2*)W, (float4*)wide_, rows * cols / 4);
        const float one = 1.f, zero = 0.f;
        cb(cublasSgemm(blas_, CUBLAS_OP_T, CUBLAS_OP_N, rows, B, cols, &one, wide_, cols, xr_, cols, &zero, out, rows));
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
    void attn_res(const float* blocks, int nb, const float* partial, const float* q, int nq, float* out, int B) {
        k_attn_res<<<B, 256, 0, main_>>>(blocks, nb, partial, q, nq, out, nq * H);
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
                host_.parallel(count, [&](int b, int en) { for (int i = b; i < en; ++i) std::memcpy(g[i].dst, g[i].src, g[i].bytes); });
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
            dst = cache_ + victim * UNIT;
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
        k_expert<MX, UP><<<dim3(unit_rows(!MX) / 32, unsigned(jobs.size())), expert_threads<MX, UP>, 0, main_>>>(at, UP ? qin_ : hidden_, UP ? hidden_ : parts_);
    }
    void launch(const std::vector<Job>& up, const std::vector<Job>& down, bool nv) {
        if (nv) { launch_as<false, true>(up); launch_as<false, false>(down); }
        else { launch_as<true, true>(up); launch_as<true, false>(down); }
    }
    // One expert for many tokens. at_dev: its one or two units. Uses xr_, wide_ and norm_ as scratch.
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
                    if (d.nvfp4) k_unpack<false><<<blocks_for(pieces), 256, 0, main_>>>(w, s, (ushort4*)wide_, pieces);
                    else k_unpack<true><<<blocks_for(pieces), 256, 0, main_>>>(w, s, (ushort4*)wide_, pieces);
                    gemm_bf16(alpha, wide_, rows, cols, n, norm_);
                    k_scatter<<<n, 256, 0, main_>>>(norm_, entries, up, h * rows, rows, up ? hidden_ : parts_);
                    continue;
                }
                if (d.nvfp4) k_unpack<false><<<blocks_for(pieces), 256, 0, main_>>>(w, s, (float4*)wide_, pieces);
                else k_unpack<true><<<blocks_for(pieces), 256, 0, main_>>>(w, s, (float4*)wide_, pieces);
                cb(cublasSgemm(blas_, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, cols, &alpha, wide_, cols, xr_, cols, &zero, norm_, rows));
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
        std::vector<int> entries;
        for (int e : experts) {
            const size_t w13 = size_t(e) * H * (d.nvfp4 ? H / 2 : H), s13 = size_t(e) * H * (d.nvfp4 ? H / 16 : H / 32);
            const size_t w2 = size_t(e) * H * (d.nvfp4 ? EH / 2 : EH), s2 = size_t(e) * H * (d.nvfp4 ? EH / 16 : EH / 32);
            jobs[count++] = {d.nvfp4, d.w13 + w13, d.w13_scales + s13, d.w2 + w2, d.w2_scales + s2, d.nvfp4 ? d.w13_global[e] : 1.f,
                             d.nvfp4 ? d.w2_global[e] : 1.f, int(group_[e].size()), x + n, out + n};
            for (int entry : group_[e]) { x[n] = h_qin_ + size_t(entry / 8) * H; out[n++] = h_parts_ + size_t(entry) * H; entries.push_back(entry); }
        }
        { Timed t(*this, "experts on the CPU"); host_.experts(jobs, count); }
        stats_.expert_host += uint64_t(count);
        std::sort(entries.begin(), entries.end());
        for (size_t i = 0; i < entries.size();) { // neighbouring rows in one copy
            size_t k = i + 1;
            while (k < entries.size() && entries[k] == entries[k - 1] + 1) ++k;
            const size_t at = size_t(entries[i]) * H;
            CK(cudaMemcpyAsync(parts_ + at, h_parts_ + at, (k - i) * H * 4, cudaMemcpyHostToDevice, main_));
            i = k;
        }
    }

    void moe(int L, int B) {
        const LayerDesc& d = md_.layers[L];
        dense(layers_[L].router, 128, H, qin_, route_, B);
        CK(cudaMemcpyAsync(h_route_, route_, size_t(B) * 128 * 4, cudaMemcpyDeviceToHost, main_));
        const bool hybrid = host_experts_ && B <= HOST_B;
        if (hybrid) CK(cudaMemcpyAsync(h_qin_, qin_, size_t(B) * H * 4, cudaMemcpyDeviceToHost, main_));
        // After this wait nothing is running, so job buffers and all cached experts of earlier layers are free to overwrite.
        { Timed t(*this, "wait: router scores"); CK(cudaStreamSynchronize(main_)); }
        section("router");
        jobs_used_ = 0;
        ++visit_;
        for (auto& g : group_) g.clear();
        for (int t = 0; t < B; ++t) {
            struct Cand { int e; float score, rank; } c[128];
            for (int e = 0; e < 128; ++e) {
                const float s = 1.f / (1.f + std::exp(-h_route_[size_t(t) * 128 + e]));
                if (!(s >= 0.f)) throw std::runtime_error("GPU backend: routing scores are not finite");
                c[e] = {e, s, s + d.router_bias[e]};
            }
            std::partial_sort(c, c + 8, c + 128, [](const Cand& a, const Cand& b) { return a.rank == b.rank ? a.e < b.e : a.rank > b.rank; });
            float sum = 1e-20f;
            for (int i = 0; i < 8; ++i) sum += c[i].score;
            std::sort(c, c + 8, [](const Cand& a, const Cand& b) { return a.e < b.e; });
            for (int i = 0; i < 8; ++i) {
                h_weights_[t * 8 + i] = 8.f * c[i].score / sum;
                group_[c[i].e].push_back(t * 8 + i);
            }
        }
        CK(cudaMemcpyAsync(weights_, h_weights_, size_t(B) * 8 * 4, cudaMemcpyHostToDevice, main_));

        for (int e = 0, n = 0; e < 128; ++e) {
            group_at_[e] = n;
            std::copy(group_[e].begin(), group_[e].end(), h_entries_ + n);
            n += int(group_[e].size());
        }
        CK(cudaMemcpyAsync(entries_, h_entries_, size_t(B) * 8 * 4, cudaMemcpyHostToDevice, main_));

        const int halves = d.nvfp4 ? 1 : 2;
        std::vector<Job> up, down;
        std::vector<int> missing, batched, on_host;
        int fetched = 0;
        for (int e = 0; e < 128; ++e) {
            if (group_[e].empty()) continue;
            bool all = true;
            for (int h = 0; h < halves; ++h) {
                const int u = unit_of(L, e, h), at = where_[u];
                use_[u] += use_step_ * float(group_[e].size());
                if (at >= 0) cached_[at].visit = visit_; else all = false;
            }
            if (!all && hybrid && int(group_[e].size()) <= opt_.host_tokens && !(fetched == 0 && worth_caching(unit_of(L, e, 0)))) { on_host.push_back(e); continue; }
            if (!all) { missing.push_back(e); ++fetched; continue; }
            stats_.expert_hits += halves;
            if (int(group_[e].size()) >= batch_from_) { batched.push_back(e); continue; }
            for (int h = 0; h < halves; ++h) add_jobs(up, down, L, e, h, cache_ + where_[unit_of(L, e, h)] * UNIT);
        }
        launch(up, down, d.nvfp4);
        // Alternate cached and streamed experts below, so copies run while cached experts are computed.
        size_t next_batched = 0;
        auto run_batched = [&] {
            const int e = batched[next_batched++];
            const uint8_t* at[2];
            for (int h = 0; h < halves; ++h) at[h] = cache_ + where_[unit_of(L, e, h)] * UNIT;
            expert_batch(L, e, at, halves);
        };
        section("experts, cached, few tokens");
        for (int e : missing) {
            up.clear(); down.clear();
            int used[2] = {-1, -1};
            const uint8_t* at_dev[2];
            for (int h = 0; h < halves; ++h) {
                const int at = where_[unit_of(L, e, h)];
                const uint8_t* p;
                if (at >= 0) { p = cache_ + at * UNIT; ++stats_.expert_hits; }
                else {
                    cudaEvent_t arrived;
                    p = fetch(L, e, h, arrived, used[h]);
                    if (next_batched < batched.size()) run_batched();
                    CK(cudaStreamWaitEvent(main_, arrived, 0));
                }
                at_dev[h] = p;
            }
            if (int(group_[e].size()) >= batch_from_) {
                expert_batch(L, e, at_dev, halves);
            } else {
                for (int h = 0; h < halves; ++h) add_jobs(up, down, L, e, h, at_dev[h]);
                launch(up, down, d.nvfp4);
            }
            for (int r : used) if (r >= 0) CK(cudaEventRecord(dev_free_[r], main_));
        }
        while (next_batched < batched.size()) run_batched();
        if (!on_host.empty()) run_on_host(L, on_host);
        section("experts, streamed and batched");
        k_combine<<<B, 256, 0, main_>>>(parts_, weights_, moe_);
    }

    // -------- attention history of full layers

    uint8_t* slot_at(int i) const { return cache_ + size_t(i) * UNIT; }
    static KvPage host_page() {
        void* p = nullptr;
        CK(cudaHostAlloc(&p, PAGE_BYTES, cudaHostAllocDefault));
        return KvPage(p, [](void* q) { cudaFreeHost(q); });
    }
    // Gives up the least used expert for history. Queued work of the main stream may still read it: write to it on that stream or wait.
    int take_slot() {
        int best = -1;
        for (int i = 0; i < int(cached_.size()); ++i) {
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
    void attend_full(Slot& s, int pos, int B) {
        const dim3 heads(NH, B);
        const int end = pos + B;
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
            k_attend<true, true><<<heads, 256, 0, main_>>>(q_, rel_logits_, sinks_, agate_, nullptr, nullptr, 1, span, first * PAGE,
                                                     std::min(stop * PAGE, end), (float2*)acc_, attn_, pos);
            if (streamed) CK(cudaEventRecord(stage_free_[side], main_));
        }
    }

    // -------- layers

    void run_layer(int L, int slot, int pos, int B, const float* msgs, int& nb) {
        const LayerDesc& d = md_.layers[L];
        const Layer& l = layers_[L];
        Slot& s = slots_[slot];
        std::swap(x_, block_res_); // the input of this layer; x_ is written again at its end

        const float *h[3] = {block_res_, block_res_, block_res_};
        int hs = H;
        if (l.attn_res_q) {
            float* mixed = d.full ? qkv_ : res_;
            attn_res(blocks_, nb, block_res_, l.attn_res_q, d.full ? 3 : 1, mixed, B);
            for (int i = 0; i < 3; ++i) h[i] = mixed + (d.full ? i * H : 0);
            if (d.full) hs = 3 * H;
        }
        const float *qin = qin_, *kin = kin_, *vin = vin_;
        if (msgs && B == 1) {
            const GateJob jobs[3] = {{&l.gates[0], h[0], msgs, l.q_norm, qin_}, {&l.gates[1], h[1], msgs + H, l.k_norm, kin_},
                                     {&l.gates[2], h[2], msgs + 2 * H, l.v_norm, vin_}};
            gates_single(jobs, 3);
        } else if (msgs) {
            gate(l.gates[0], h[0], hs, msgs, l.q_norm, qin_, B);
            gate(l.gates[1], h[1], hs, msgs + H, l.k_norm, kin_, B);
            gate(l.gates[2], h[2], hs, msgs + 2 * H, l.v_norm, vin_, B);
        } else {
            rms(h[0], hs, l.q_norm, qin_, B);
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
            dense(l.wq, QD, H, qin, q_, B);
            dense(l.gate_attn, QD, H, qin, agate_, B, true);
            dense(l.wr, NH * DREL, H, qin, rel_, B, true);
            dense(l.sink, NH, H, qin, sinks_, B, true);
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
        const dim3 heads(NH, B);
        k_clip<<<heads, 128, 0, main_>>>(q_, l.q_scale, HD, 22.627416997969522f, pos, d.full);
        k_clip<<<heads, 128, 0, main_>>>(rel_, l.rel_scale, DREL, 8.f, pos, d.full);
        const float one = 1.f, zero = 0.f;
        cb(cublasSgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, REL, B * NH, DREL, &one, l.rel_proj, REL, rel_, DREL, &zero, rel_logits_, REL));
        if (d.full) {
            attend_full(s, pos, B);
        } else {
            const dim3 kv_heads(NKV, B);
            if (half_) {
                k_store_kv<false, true><<<kv_heads, 128, 0, main_>>>(k_, v_, s.k, s.v, s.cap, KvSpan{}, pos);
                k_attend<false, true><<<heads, 256, 0, main_>>>(q_, rel_logits_, sinks_, agate_, s.k, s.v, s.cap, KvSpan{}, 0, 0, nullptr, attn_, pos);
            } else {
                k_store_kv<false, false><<<kv_heads, 128, 0, main_>>>(k_, v_, s.k, s.v, s.cap, KvSpan{}, pos);
                k_attend<false, false><<<heads, 256, 0, main_>>>(q_, rel_logits_, sinks_, agate_, s.k, s.v, s.cap, KvSpan{}, 0, 0, nullptr, attn_, pos);
            }
        }
        section("attention");
        dense(l.wo, H, QD, attn_, oproj_, B);
        if (draft_) save_raw(slot, 2 * KVD, oproj_, H, B);
        section("output projection");

        if (d.boundary) {
            conv(oproj_, l.attn_conv, s.attn_hist, nullptr, res_, H, B);
            CK(cudaMemcpy2DAsync(blocks_ + size_t(nb) * H, BLK * H * 4, block_res_, H * 4, H * 4, B, cudaMemcpyDeviceToDevice, main_));
            ++nb;
        } else {
            conv(oproj_, l.attn_conv, s.attn_hist, block_res_, res_, H, B);
        }

        attn_res(blocks_, nb, res_, l.mlp_res_q, 1, qkv_, B);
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
        if (opt_.chunk < 1 || opt_.chunk > 1024 || opt_.ctx < 256) throw std::runtime_error("GPU backend: invalid --chunk (1..1024) or --ctx (>= 256)");
    }
    void init() {
        if (const char* p = std::getenv("INKLING_GPU_PROFILE")) profile_ = std::atoi(p);
        int n = 0;
        CK(cudaGetDeviceCount(&n));
        if (n < 1) throw std::runtime_error("no CUDA device");
        CK(cudaSetDevice(0));
        cudaDeviceProp prop{};
        CK(cudaGetDeviceProperties(&prop, 0));
        const bool small = prop.totalGlobalMem < (size_t(6) << 30);
        auto chosen = [&](int option) { return option < 0 ? small : option > 0; };
        const char *no_bf16 = std::getenv("INKLING_NO_BF16"), *from = std::getenv("INKLING_BATCH_FROM"); // for measurements
        bf16_ = prop.major >= 8 && !(no_bf16 && *no_bf16 == '1');
        batch_from_ = from ? std::max(1, std::atoi(from)) : bf16_ ? BATCH_FROM_BF16 : BATCH_FROM;
        half_ = chosen(opt_.half_window);
        host_experts_ = chosen(opt_.host_experts) && host_.experts;
        host_head_ = chosen(opt_.host_head) && host_.head;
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

        // KV state. The ring of a sliding layer holds a chunk more than the window, so a chunk never overwrites what it still reads.
        ring_ = WINDOW + opt_.chunk;
        const size_t hist_floats = size_t(3) * (2 * KVD + 2 * H);
        hist_bytes_ = 48 * hist_floats * 4;
        hist_ = (float*)dev(hist_bytes_);
        for (int i = 0; i < 48; ++i) {
            const int L = i < 24 ? i : 6 + (i - 24) % 12;
            Slot& s = slots_[i];
            s.full = L % 6 == 5;
            if (!s.full) {
                s.cap = ring_;
                s.k = dev(size_t(s.cap) * KVD * (half_ ? 2 : 4));
                s.v = dev(size_t(s.cap) * KVD * (half_ ? 2 : 4));
            }
            s.k_hist = hist_ + i * hist_floats;
            s.v_hist = s.k_hist + 3 * KVD;
            s.attn_hist = s.v_hist + 3 * KVD;
            s.mlp_hist = s.attn_hist + 3 * H;
        }

        const size_t B = size_t(std::max(opt_.chunk, 4)); // at least 4: gates_single
        struct { float** p; size_t n; } bufs[] = {
            {&x_, B * H}, {&block_res_, B * H}, {&res_, B * H}, {&blocks_, B * BLK * H}, {&pre_hidden_, B * H}, {&pre_blocks_, B * BLK * H},
            {&prev_hidden_, B * H}, {&prev_blocks_, B * BLK * H}, {&msgs_, B * 4 * H}, {&qkv_, B * 3 * H}, {&qin_, B * H}, {&kin_, B * H},
            {&vin_, B * H}, {&norm_, B * H}, {&cat_, B * 2 * H}, {&down_, B * 64}, {&forget_, B * H}, {&gain_, B * H}, {&q_, B * QD},
            {&agate_, B * QD}, {&attn_, B * QD}, {&kraw_, B * KVD}, {&k_, B * KVD}, {&vraw_, B * KVD}, {&v_, B * KVD}, {&rel_, B * NH * DREL},
            {&rel_logits_, B * NH * REL}, {&sinks_, B * NH}, {&oproj_, B * H}, {&dyn_, B * 64}, {&moe_, B * H}, {&route_, B * 128},
            {&hidden_, B * 8 * EH}, {&parts_, B * 8 * H}, {&weights_, B * 8}, {&logits_, host_head_ ? 1 : size_t(MAX_DRAFT) * VOCAB}, {&wide_, size_t(QD) * H}, {&xr_, B * 2 * H}, {&acc_, B * NH * 2}};
        for (auto& b : bufs) *b.p = devf(b.n);
        jobs_cap_ = 4 * B * 8; // up and down, two halves
        entries_ = (int*)dev(B * 8 * 4);
        h_entries_ = pin<int>(B * 8 * 4);
        jobs_ = (Job*)dev(jobs_cap_ * sizeof(Job));
        h_jobs_ = pin<Job>(jobs_cap_ * sizeof(Job));
        h_io_ = pin<float>(std::max(B * H, size_t(MAX_DRAFT) * VOCAB) * 4);
        before_ = (float*)dev(hist_bytes_);
        raw_ = devf(size_t(48) * CONV * MAX_DRAFT);
        if (host_experts_) { h_qin_ = pin<float>(size_t(HOST_B) * H * 4); h_parts_ = pin<float>(size_t(HOST_B) * 8 * H * 4); }
        h_route_ = pin<float>(B * 128 * 4);
        h_weights_ = pin<float>(B * 8 * 4);
        reset();

        // Let cuBLAS allocate its workspace before the rest of the memory is taken.
        const float one = 1.f, zero = 0.f;
        if (bf16_) gemm_bf16(1.f, wide_, QD, H, int(B), q_);
        else cb(cublasSgemm(blas_, CUBLAS_OP_T, CUBLAS_OP_N, QD, int(B), H, &one, wide_, H, xr_, H, &zero, q_, QD));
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
        cached_.resize(count);
        where_.assign(UNITS, -1);
        use_.assign(UNITS, 0.f);
        // Every pass reads all of the history but only some experts, so history may take most of the slots. A pass writes to at most two
        // pages, and the page after them must not push out either.
        resident_ = (int(count - count / 8) - 2 * SEGMENT) / 8;
        if (resident_ < 3) throw std::runtime_error("GPU backend: too little free VRAM (" + std::to_string(free_bytes >> 20) + " MiB)");
    }
    ~Cuda() override {
        for (const auto& [name, t] : times_) std::fprintf(stderr, "[gpu profile] %-26s %9.1f ms  %ld calls\n", name.c_str(), t.first * 1e3, t.second);
        if (main_) cudaStreamSynchronize(main_);
        if (copy_) cudaStreamSynchronize(copy_);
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

    void forward(const float* x, int B, int pos, float* logits, bool draft) override {
        if (draft && (B > MAX_DRAFT || !logits)) throw std::runtime_error("GPU backend: invalid draft");
        if (B < 1 || B > opt_.chunk) throw std::runtime_error("GPU backend: invalid chunk");
        if (pos != len_) throw std::runtime_error("GPU backend: tokens must follow each other");
        if (pos + B > opt_.ctx) throw std::runtime_error("Context is full: " + std::to_string(pos + B) + " tokens, the limit is " + std::to_string(opt_.ctx) + " (--ctx)");
        use_step_ *= std::pow(1.002f, float(B)); // newer tokens count more; half-life about 350 tokens
        if (use_step_ > 1e15f) { for (float& u : use_) u /= use_step_; use_step_ = 1.f; }
        Timed whole(*this, "forward");
        mark_ = Clock::now();
        draft_ = draft ? B : 0;
        if (draft) copy(before_, hist_, hist_bytes_ / 4);
        std::memcpy(h_io_, x, size_t(B) * H * 4);
        CK(cudaMemcpyAsync(x_, h_io_, size_t(B) * H * 4, cudaMemcpyHostToDevice, main_));
        int nb = 0;
        for (int L = 0; L < 6; ++L) run_layer(L, L, pos, B, nullptr, nb);
        const int pre = nb;
        copy(pre_hidden_, x_, size_t(B) * H);
        copy(pre_blocks_, blocks_, size_t(B) * BLK * H);
        for (int L = 6; L < 18; ++L) run_layer(L, L, pos, B, nullptr, nb);
        for (int pass = 1; pass < 3; ++pass) {
            const int prev = nb - (pre + 1);
            CK(cudaMemcpy2DAsync(prev_blocks_, BLK * H * 4, blocks_ + (pre + 1) * H, BLK * H * 4, size_t(prev) * H * 4, B, cudaMemcpyDeviceToDevice, main_));
            copy(prev_hidden_, x_, size_t(B) * H);
            copy(x_, pre_hidden_, size_t(B) * H);
            copy(blocks_, pre_blocks_, size_t(B) * BLK * H);
            nb = pre;
            for (int i = 0; i < 12; ++i) {
                attn_res(prev_blocks_, prev, prev_hidden_, msg_q_[i], 4, msgs_, B);
                run_layer(6 + i, 24 + (pass - 1) * 12 + i, pos, B, msgs_, nb);
            }
        }
        for (int L = 18; L < 24; ++L) run_layer(L, L, pos, B, nullptr, nb);
        if (logits) {
            const int n = draft ? B : 1; // rows wanted
            const size_t first = size_t(B - n);
            attn_res(blocks_ + first * BLK * H, nb, x_ + first * H, final_res_q_, 1, norm_, n);
            rms(norm_, H, final_norm_, qin_, n);
            if (host_head_) {
                CK(cudaMemcpyAsync(h_io_, qin_, size_t(n) * H * 4, cudaMemcpyDeviceToHost, main_));
            } else {
                if (bf16_) dense(unembed_, VOCAB, H, qin_, logits_, n);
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
