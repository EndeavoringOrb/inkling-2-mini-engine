#pragma once
#include "numeric.hpp"
#include "thread_pool.hpp"
#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace inkling {
inline float dot_bf16_row(const uint16_t* w, const float* x, int cols) {
    float32x4_t sum0 = vdupq_n_f32(0), sum1 = vdupq_n_f32(0);
    int col = 0;
    for (; col + 8 <= cols; col += 8) {
        uint16x8_t wu = vld1q_u16(w + col);
        float32x4_t wf0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(wu), 16));
        float32x4_t wf1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(wu), 16));
        sum0 = vmlaq_f32(sum0, vld1q_f32(x + col), wf0);
        sum1 = vmlaq_f32(sum1, vld1q_f32(x + col + 4), wf1);
    }
    for (; col + 4 <= cols; col += 4) {
        float32x4_t wf = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(w + col), 16));
        sum0 = vmlaq_f32(sum0, vld1q_f32(x + col), wf);
    }
    float result = vaddvq_f32(vaddq_f32(sum0, sum1));
    for (; col < cols; ++col) { uint16_t v; std::memcpy(&v, w + col, 2); result += bf16(v) * x[col]; }
    return result;
}

inline void dense_bf16_preconverted(const uint8_t* weights, const bfloat16_t* xb, const float* x,
                                    float* out, int begin, int end, int cols) {
    const bfloat16_t* w_bf = reinterpret_cast<const bfloat16_t*>(weights);
    int row = begin;
    for (; row + 4 <= end; row += 4) {
        const bfloat16_t* w0 = w_bf + size_t(row) * cols;
        const bfloat16_t* w1 = w0 + cols;
        const bfloat16_t* w2 = w1 + cols;
        const bfloat16_t* w3 = w2 + cols;
        float32x4_t s0a = vdupq_n_f32(0), s0b = vdupq_n_f32(0);
        float32x4_t s1a = vdupq_n_f32(0), s1b = vdupq_n_f32(0);
        float32x4_t s2a = vdupq_n_f32(0), s2b = vdupq_n_f32(0);
        float32x4_t s3a = vdupq_n_f32(0), s3b = vdupq_n_f32(0);
        int col = 0;
        for (; col + 16 <= cols; col += 16) {
            bfloat16x8_t xa = vld1q_bf16(xb + col);
            bfloat16x8_t xbb = vld1q_bf16(xb + col + 8);
            s0a = vbfdotq_f32(s0a, xa,  vld1q_bf16(w0 + col));
            s0b = vbfdotq_f32(s0b, xbb, vld1q_bf16(w0 + col + 8));
            s1a = vbfdotq_f32(s1a, xa,  vld1q_bf16(w1 + col));
            s1b = vbfdotq_f32(s1b, xbb, vld1q_bf16(w1 + col + 8));
            s2a = vbfdotq_f32(s2a, xa,  vld1q_bf16(w2 + col));
            s2b = vbfdotq_f32(s2b, xbb, vld1q_bf16(w2 + col + 8));
            s3a = vbfdotq_f32(s3a, xa,  vld1q_bf16(w3 + col));
            s3b = vbfdotq_f32(s3b, xbb, vld1q_bf16(w3 + col + 8));
        }
        for (; col + 8 <= cols; col += 8) {
            bfloat16x8_t xa = vld1q_bf16(xb + col);
            s0a = vbfdotq_f32(s0a, xa, vld1q_bf16(w0 + col));
            s1a = vbfdotq_f32(s1a, xa, vld1q_bf16(w1 + col));
            s2a = vbfdotq_f32(s2a, xa, vld1q_bf16(w2 + col));
            s3a = vbfdotq_f32(s3a, xa, vld1q_bf16(w3 + col));
        }
        float r0 = vaddvq_f32(vaddq_f32(s0a, s0b));
        float r1 = vaddvq_f32(vaddq_f32(s1a, s1b));
        float r2 = vaddvq_f32(vaddq_f32(s2a, s2b));
        float r3 = vaddvq_f32(vaddq_f32(s3a, s3b));
        if (col < cols) {
            const uint16_t* u0 = reinterpret_cast<const uint16_t*>(w0);
            const uint16_t* u1 = reinterpret_cast<const uint16_t*>(w1);
            const uint16_t* u2 = reinterpret_cast<const uint16_t*>(w2);
            const uint16_t* u3 = reinterpret_cast<const uint16_t*>(w3);
            for (; col < cols; ++col) {
                float xv = x[col];
                r0 += bf16(u0[col]) * xv;
                r1 += bf16(u1[col]) * xv;
                r2 += bf16(u2[col]) * xv;
                r3 += bf16(u3[col]) * xv;
            }
        }
        out[row] = r0; out[row + 1] = r1; out[row + 2] = r2; out[row + 3] = r3;
    }
    for (; row < end; ++row) {
        const uint16_t* w = reinterpret_cast<const uint16_t*>(weights + size_t(row) * cols * 2);
        out[row] = dot_bf16_row(w, x, cols);
    }
}

// The original checkpoint stores dense matrices in row-major BF16. This path
// widens vectors directly in registers and tiles 4 rows at a time to reuse x.
inline void dense_bf16(const uint8_t* weights, const float* x, float* out,
                       int rows, int cols, ThreadPool& pool) {
    if (rows <= 0 || cols <= 0) throw std::invalid_argument("Invalid dense dimensions");
    bfloat16_t stack_xb[8192];
    std::vector<bfloat16_t> heap_xb;
    bfloat16_t* xb = stack_xb;
    if (cols > 8192) {
        heap_xb.resize(static_cast<size_t>(cols));
        xb = heap_xb.data();
    }
    convert_f32_to_bf16(x, xb, size_t(cols));
    auto run_rows = [&](int begin, int end) {
        dense_bf16_preconverted(weights, xb, x, out, begin, end, cols);
    };
    if (rows < 64) {
        run_rows(0, rows);
    } else {
        pool.parallel_for(0, rows, run_rows);
    }
}

// Rows [begin, end) of one batched projection; xb_ptr holds x converted to BF16.
inline void dense_bf16_batch_rows(const uint8_t* weights, const float* x, const bfloat16_t* xb_ptr, float* out,
                                  int tokens, int rows, int cols, int begin, int end);

struct DenseJob {
    const uint8_t* weights;
    int input;   // index into the inputs given to dense_bf16_batch_fused
    float* out;
    int rows;    // must be a multiple of 4
};

// Several projections of a few inputs in one parallel section. Every input is converted to BF16 once.
inline void dense_bf16_batch_fused(const float* const* inputs, int n_inputs, const DenseJob* jobs, int n_jobs,
                                   int tokens, int cols, ThreadPool& pool) {
    if (tokens <= 0 || cols <= 0 || n_inputs <= 0 || n_jobs <= 0) throw std::invalid_argument("Invalid fused dense dimensions");
    int groups = 0;
    for (int k = 0; k < n_jobs; ++k) {
        if (jobs[k].rows % 4 || jobs[k].input >= n_inputs) throw std::invalid_argument("Invalid fused dense job");
        groups += jobs[k].rows / 4;
    }
    const size_t stride = size_t(tokens) * cols;
    std::vector<bfloat16_t> xb(stride * n_inputs);
    pool.parallel_for(0, tokens * n_inputs, [&](int beg, int end) {
        for (int i = beg; i < end; ++i) {
            convert_f32_to_bf16(inputs[i / tokens] + size_t(i % tokens) * cols, xb.data() + size_t(i) * cols, size_t(cols));
        }
    });
    pool.parallel_for(0, groups, [&](int beg, int end) {
        int first = 0;
        for (int k = 0; k < n_jobs && first < end; ++k) {
            const DenseJob& job = jobs[k];
            const int count = job.rows / 4;
            const int b = std::max(beg, first), e = std::min(end, first + count);
            if (b < e) {
                dense_bf16_batch_rows(job.weights, inputs[job.input], xb.data() + stride * job.input, job.out,
                                      tokens, job.rows, cols, (b - first) * 4, (e - first) * 4);
            }
            first += count;
        }
    });
}

inline void dense_bf16_batch(const uint8_t* weights, const float* x, float* out,
                             int tokens, int rows, int cols, ThreadPool& pool) {
    if (tokens <= 0 || rows <= 0 || cols <= 0) throw std::invalid_argument("Invalid batched dense dimensions");
    if (tokens == 1) { dense_bf16(weights, x, out, rows, cols, pool); return; }

    std::vector<bfloat16_t> xb(size_t(tokens) * cols);
    if (tokens >= 8) {
        pool.parallel_for(0, tokens, [&](int t_beg, int t_end) {
            for (int t = t_beg; t < t_end; ++t) {
                convert_f32_to_bf16(x + size_t(t) * cols, xb.data() + size_t(t) * cols, size_t(cols));
            }
        });
    } else {
        convert_f32_to_bf16(x, xb.data(), size_t(tokens) * cols);
    }

    pool.parallel_for(0, rows, [&](int begin, int end) {
        dense_bf16_batch_rows(weights, x, xb.data(), out, tokens, rows, cols, begin, end);
    });
}

inline void dense_bf16_batch_rows(const uint8_t* weights, const float* x, const bfloat16_t* xb_ptr, float* out,
                                  int tokens, int rows, int cols, int begin, int end) {
    const bfloat16_t* w_bf = reinterpret_cast<const bfloat16_t*>(weights);
    int row = begin;
    for (; row + 4 <= end; row += 4) {
        const bfloat16_t* w0 = w_bf + size_t(row) * cols;
        const bfloat16_t* w1 = w0 + cols;
        const bfloat16_t* w2 = w1 + cols;
        const bfloat16_t* w3 = w2 + cols;
        int t = 0;
        for (; t + 4 <= tokens; t += 4) {
            const bfloat16_t* x0 = xb_ptr + size_t(t) * cols;
            const bfloat16_t* x1 = x0 + cols;
            const bfloat16_t* x2 = x1 + cols;
            const bfloat16_t* x3 = x2 + cols;

            float32x4_t c00 = vdupq_n_f32(0), c01 = vdupq_n_f32(0), c02 = vdupq_n_f32(0), c03 = vdupq_n_f32(0);
            float32x4_t c10 = vdupq_n_f32(0), c11 = vdupq_n_f32(0), c12 = vdupq_n_f32(0), c13 = vdupq_n_f32(0);
            float32x4_t c20 = vdupq_n_f32(0), c21 = vdupq_n_f32(0), c22 = vdupq_n_f32(0), c23 = vdupq_n_f32(0);
            float32x4_t c30 = vdupq_n_f32(0), c31 = vdupq_n_f32(0), c32 = vdupq_n_f32(0), c33 = vdupq_n_f32(0);

            int col = 0;
            for (; col + 8 <= cols; col += 8) {
                bfloat16x8_t wv0 = vld1q_bf16(w0 + col);
                bfloat16x8_t wv1 = vld1q_bf16(w1 + col);
                bfloat16x8_t wv2 = vld1q_bf16(w2 + col);
                bfloat16x8_t wv3 = vld1q_bf16(w3 + col);

                bfloat16x8_t xv0 = vld1q_bf16(x0 + col);
                c00 = vbfdotq_f32(c00, xv0, wv0);
                c10 = vbfdotq_f32(c10, xv0, wv1);
                c20 = vbfdotq_f32(c20, xv0, wv2);
                c30 = vbfdotq_f32(c30, xv0, wv3);

                bfloat16x8_t xv1 = vld1q_bf16(x1 + col);
                c01 = vbfdotq_f32(c01, xv1, wv0);
                c11 = vbfdotq_f32(c11, xv1, wv1);
                c21 = vbfdotq_f32(c21, xv1, wv2);
                c31 = vbfdotq_f32(c31, xv1, wv3);

                bfloat16x8_t xv2 = vld1q_bf16(x2 + col);
                c02 = vbfdotq_f32(c02, xv2, wv0);
                c12 = vbfdotq_f32(c12, xv2, wv1);
                c22 = vbfdotq_f32(c22, xv2, wv2);
                c32 = vbfdotq_f32(c32, xv2, wv3);

                bfloat16x8_t xv3 = vld1q_bf16(x3 + col);
                c03 = vbfdotq_f32(c03, xv3, wv0);
                c13 = vbfdotq_f32(c13, xv3, wv1);
                c23 = vbfdotq_f32(c23, xv3, wv2);
                c33 = vbfdotq_f32(c33, xv3, wv3);
            }

            float r00 = vaddvq_f32(c00), r01 = vaddvq_f32(c01), r02 = vaddvq_f32(c02), r03 = vaddvq_f32(c03);
            float r10 = vaddvq_f32(c10), r11 = vaddvq_f32(c11), r12 = vaddvq_f32(c12), r13 = vaddvq_f32(c13);
            float r20 = vaddvq_f32(c20), r21 = vaddvq_f32(c21), r22 = vaddvq_f32(c22), r23 = vaddvq_f32(c23);
            float r30 = vaddvq_f32(c30), r31 = vaddvq_f32(c31), r32 = vaddvq_f32(c32), r33 = vaddvq_f32(c33);

            if (col < cols) {
                const float* fx0 = x + size_t(t) * cols;
                const float* fx1 = fx0 + cols;
                const float* fx2 = fx1 + cols;
                const float* fx3 = fx2 + cols;
                const uint16_t* u0 = reinterpret_cast<const uint16_t*>(w0);
                const uint16_t* u1 = reinterpret_cast<const uint16_t*>(w1);
                const uint16_t* u2 = reinterpret_cast<const uint16_t*>(w2);
                const uint16_t* u3 = reinterpret_cast<const uint16_t*>(w3);
                for (; col < cols; ++col) {
                    float wv0 = bf16(u0[col]), wv1 = bf16(u1[col]);
                    float wv2 = bf16(u2[col]), wv3 = bf16(u3[col]);
                    r00 += wv0 * fx0[col]; r01 += wv0 * fx1[col]; r02 += wv0 * fx2[col]; r03 += wv0 * fx3[col];
                    r10 += wv1 * fx0[col]; r11 += wv1 * fx1[col]; r12 += wv1 * fx2[col]; r13 += wv1 * fx3[col];
                    r20 += wv2 * fx0[col]; r21 += wv2 * fx1[col]; r22 += wv2 * fx2[col]; r23 += wv2 * fx3[col];
                    r30 += wv3 * fx0[col]; r31 += wv3 * fx1[col]; r32 += wv3 * fx2[col]; r33 += wv3 * fx3[col];
                }
            }
            float* o0 = out + size_t(t) * rows + row;
            float* o1 = o0 + rows;
            float* o2 = o1 + rows;
            float* o3 = o2 + rows;
            o0[0] = r00; o0[1] = r10; o0[2] = r20; o0[3] = r30;
            o1[0] = r01; o1[1] = r11; o1[2] = r21; o1[3] = r31;
            o2[0] = r02; o2[1] = r12; o2[2] = r22; o2[3] = r32;
            o3[0] = r03; o3[1] = r13; o3[2] = r23; o3[3] = r33;
        }
        for (; t < tokens; ++t) {
            const bfloat16_t* xt = xb_ptr + size_t(t) * cols;
            float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0), s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
            int col = 0;
            for (; col + 8 <= cols; col += 8) {
                bfloat16x8_t xv = vld1q_bf16(xt + col);
                s0 = vbfdotq_f32(s0, xv, vld1q_bf16(w0 + col));
                s1 = vbfdotq_f32(s1, xv, vld1q_bf16(w1 + col));
                s2 = vbfdotq_f32(s2, xv, vld1q_bf16(w2 + col));
                s3 = vbfdotq_f32(s3, xv, vld1q_bf16(w3 + col));
            }
            float r0 = vaddvq_f32(s0), r1 = vaddvq_f32(s1), r2 = vaddvq_f32(s2), r3 = vaddvq_f32(s3);
            const float* fx = x + size_t(t) * cols;
            const uint16_t* u0 = reinterpret_cast<const uint16_t*>(w0);
            const uint16_t* u1 = reinterpret_cast<const uint16_t*>(w1);
            const uint16_t* u2 = reinterpret_cast<const uint16_t*>(w2);
            const uint16_t* u3 = reinterpret_cast<const uint16_t*>(w3);
            for (; col < cols; ++col) {
                float fxv = fx[col];
                r0 += bf16(u0[col]) * fxv;
                r1 += bf16(u1[col]) * fxv;
                r2 += bf16(u2[col]) * fxv;
                r3 += bf16(u3[col]) * fxv;
            }
            float* ot = out + size_t(t) * rows + row;
            ot[0] = r0; ot[1] = r1; ot[2] = r2; ot[3] = r3;
        }
    }
    for (; row < end; ++row) {
        const uint16_t* w = reinterpret_cast<const uint16_t*>(weights + size_t(row) * cols * 2);
        for (int t = 0; t < tokens; ++t) {
            out[size_t(t) * rows + row] = dot_bf16_row(w, x + size_t(t) * cols, cols);
        }
    }
}

inline void rms_norm(const float* x, const uint16_t* weight, float* out, size_t n, float epsilon = 1e-6f) {
    if (!n || epsilon <= 0) throw std::invalid_argument("Invalid normalization dimensions");
    float32x4_t acc = vdupq_n_f32(0.f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t xv = vld1q_f32(x + i);
        acc = vmlaq_f32(acc, xv, xv);
    }
    float sum = vaddvq_f32(acc);
    for (; i < n; ++i) sum += x[i] * x[i];
    const float scale = 1.f / std::sqrt(sum / float(n) + epsilon);
    const float32x4_t sv = vdupq_n_f32(scale);
    i = 0;
    if (weight) {
        for (; i + 4 <= n; i += 4) {
            float32x4_t xv = vmulq_f32(vld1q_f32(x + i), sv);
            float32x4_t wv = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(weight + i), 16));
            vst1q_f32(out + i, vmulq_f32(xv, wv));
        }
        for (; i < n; ++i) out[i] = x[i] * scale * bf16(weight[i]);
    } else {
        for (; i + 4 <= n; i += 4) {
            vst1q_f32(out + i, vmulq_f32(vld1q_f32(x + i), sv));
        }
        for (; i < n; ++i) out[i] = x[i] * scale;
    }
}

inline void l2_clip_head(float* v, size_t dim, float threshold) {
    float32x4_t acc = vdupq_n_f32(0.f);
    size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        float32x4_t x = vld1q_f32(v + i);
        acc = vmlaq_f32(acc, x, x);
    }
    float sum = vaddvq_f32(acc);
    for (; i < dim; ++i) sum += v[i] * v[i];
    float norm = std::sqrt(sum);
    float factor = std::min(1.0f, threshold / (norm + 1e-6f));
    if (factor < 1.0f) {
        float32x4_t fv = vdupq_n_f32(factor);
        i = 0;
        for (; i + 4 <= dim; i += 4) vst1q_f32(v + i, vmulq_f32(vld1q_f32(v + i), fv));
        for (; i < dim; ++i) v[i] *= factor;
    }
}

// One decode step of the static width-4 causal convolution. History is kept
// oldest first and updated independently for each logical layer visit.
inline void shortconv4(const float* x, const float* weight, float* history, float* out, size_t channels) {
    constexpr float inv_sqrt5 = 0.44721359549995794f;
    for (size_t c = 0; c < channels; ++c) {
        float* h = history + c * 3;
        const float* w = weight + c * 4;
        out[c] = (h[0]*w[0] + h[1]*w[1] + h[2]*w[2] + x[c]*w[3] + x[c]) * inv_sqrt5;
        h[0] = h[1]; h[1] = h[2]; h[2] = x[c];
    }
}

inline void shortconv4_bf16(const float* x, const uint16_t* weight, float* history, float* out, size_t channels) {
    constexpr float inv_sqrt5 = 0.44721359549995794f;
    for (size_t c = 0; c < channels; ++c) {
        float* h = history + c * 3;
        const uint16_t* w = weight + c * 4;
        float val = h[0]*bf16(w[0]) + h[1]*bf16(w[1]) + h[2]*bf16(w[2]) + x[c]*bf16(w[3]) + x[c];
        out[c] = val * inv_sqrt5;
        h[0] = h[1]; h[1] = h[2]; h[2] = x[c];
    }
}

// Dynamic width-4 causal convolution for full-attention K and V.
// static_w is [4, channels] BF16 where tap 0 is current token (lag 0).
// dyn_w is [num_heads, 4] F32.
// history is [channels, 3] where h[0] is lag 3, h[1] is lag 2, h[2] is lag 1.
inline void dynamic_shortconv4_bf16(const float* x, const uint16_t* static_w, const float* dyn_w,
                                    float* history, float* out, size_t num_heads, size_t head_dim) {
    constexpr float inv_sqrt9 = 1.0f / 3.0f;
    const size_t channels = num_heads * head_dim;
    for (size_t h_idx = 0; h_idx < num_heads; ++h_idx) {
        const float* dw = dyn_w + h_idx * 4;
        for (size_t d = 0; d < head_dim; ++d) {
            const size_t c = h_idx * head_dim + d;
            float* hist = history + c * 3;
            const float w0 = bf16(static_w[0 * channels + c]) + dw[0]; // lag 0 (current)
            const float w1 = bf16(static_w[1 * channels + c]) + dw[1]; // lag 1 (hist[2])
            const float w2 = bf16(static_w[2 * channels + c]) + dw[2]; // lag 2 (hist[1])
            const float w3 = bf16(static_w[3 * channels + c]) + dw[3]; // lag 3 (hist[0])
            out[c] = (x[c] * w0 + hist[2] * w1 + hist[1] * w2 + hist[0] * w3 + x[c]) * inv_sqrt9;
            hist[0] = hist[1]; hist[1] = hist[2]; hist[2] = x[c];
        }
    }
}
} // namespace inkling
