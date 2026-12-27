#pragma once
#include "model.hpp"
#include "numeric.hpp"
#include "dense.hpp"
#include "checkpoint.hpp"
#include "thread_pool.hpp"
#include <arm_neon.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <random>
#include <vector>

namespace inkling {

inline int sample_token(const float* logits, int vocab_size, float temperature, float top_p, std::mt19937& rng);

constexpr int MTP_NUM_LAYERS = 3;
constexpr int MTP_INTERMEDIATE_SIZE = 9216;
constexpr int MTP_SLIDING_WINDOW = 1024;
constexpr int MTP_KV_RING = 2048; // power-of-2 ring >= MTP_SLIDING_WINDOW + MTP_BLOCK_SIZE
constexpr int MTP_BLOCK_SIZE = 8;
constexpr int MTP_NUM_SPEC = MTP_BLOCK_SIZE - 1; // 7
constexpr int MTP_MARKOV_RANK = 256;
constexpr int MTP_NUM_TARGET_LAYERS = 4; // target_layer_ids = [5, 23, 41, 48]
constexpr float MTP_ROPE_THETA = 1000000.0f;

struct MtpLayerWeights {
    bool is_local = false;
    const uint16_t* dflare_norm_w = nullptr;
    const uint16_t* input_layernorm_w = nullptr;
    const uint16_t* post_attention_layernorm_w = nullptr;
    const uint16_t* q_norm_w = nullptr;
    const uint16_t* k_norm_w = nullptr;
    const uint16_t* k_norm_ctx_w = nullptr;

    const uint8_t* q_proj = nullptr;     // BF16 [3072, 2304]
    const uint8_t* k_proj = nullptr;     // BF16 [1024, 2304]
    const uint8_t* v_proj = nullptr;     // BF16 [1024, 2304]
    const uint8_t* k_proj_ctx = nullptr; // BF16 [1024, 2304]
    const uint8_t* v_proj_ctx = nullptr; // BF16 [1024, 2304]
    const uint8_t* o_proj = nullptr;     // BF16 [2304, 3072]

    const uint8_t* gate_proj = nullptr;  // BF16 [9216, 2304]
    const uint8_t* up_proj = nullptr;    // BF16 [9216, 2304]
    const uint8_t* down_proj = nullptr;  // BF16 [2304, 9216]
};

struct MtpSlotCache {
    bool is_local = false;
    int len = 0; // committed context length
    int cap = 0;
    std::vector<float> k; // [cap * KV_DIM]
    std::vector<float> v; // [cap * KV_DIM]

    void init(bool local) {
        is_local = local;
        len = 0;
        cap = local ? MTP_KV_RING : 256;
        k.assign(size_t(cap) * KV_DIM, 0.f);
        v.assign(size_t(cap) * KV_DIM, 0.f);
    }

    void reset() {
        len = 0;
    }

    void ensure_cap(int needed) {
        if (is_local || needed <= cap) return;
        int new_cap = cap;
        while (new_cap < needed) new_cap *= 2;
        k.resize(size_t(new_cap) * KV_DIM);
        v.resize(size_t(new_cap) * KV_DIM);
        cap = new_cap;
    }
};

struct MtpState {
    std::array<MtpSlotCache, MTP_NUM_LAYERS> slots;
    std::vector<float> last_features; // [MTP_NUM_TARGET_LAYERS * HIDDEN_SIZE]

    // Pre-allocated scratch for drafting and verification
    std::vector<float> block_x;       // [MTP_BLOCK_SIZE * HIDDEN_SIZE]
    std::vector<float> residual;      // [MTP_BLOCK_SIZE * HIDDEN_SIZE]
    std::vector<float> norm_buf;      // [MTP_BLOCK_SIZE * HIDDEN_SIZE]
    std::vector<float> q;             // [MTP_BLOCK_SIZE * Q_DIM]
    std::vector<float> k;             // [MTP_BLOCK_SIZE * KV_DIM]
    std::vector<float> v;             // [MTP_BLOCK_SIZE * KV_DIM]
    std::vector<float> attn_out;      // [MTP_BLOCK_SIZE * Q_DIM]
    std::vector<float> o_out;         // [MTP_BLOCK_SIZE * HIDDEN_SIZE]
    std::vector<float> gate_buf;      // [MTP_BLOCK_SIZE * MTP_INTERMEDIATE_SIZE]
    std::vector<float> up_buf;        // [MTP_BLOCK_SIZE * MTP_INTERMEDIATE_SIZE]
    std::vector<float> mlp_out;       // [MTP_BLOCK_SIZE * HIDDEN_SIZE]
    std::vector<float> base_logits;   // [MTP_NUM_SPEC * UNPADDED_VOCAB]
    std::vector<float> f_rnn;         // [HIDDEN_SIZE]
    std::vector<float> ctx_in;        // [MTP_NUM_SPEC * 2 * HIDDEN_SIZE]
    std::vector<float> ctx_proj;      // [MTP_NUM_SPEC * 3 * MTP_MARKOV_RANK]
    std::vector<float> markov_state;  // [MTP_MARKOV_RANK]
    std::vector<float> state_in;      // [2 * MTP_MARKOV_RANK]
    std::vector<float> raw_step;      // [3 * MTP_MARKOV_RANK]
    std::vector<float> latent;        // [MTP_MARKOV_RANK]
    std::vector<float> step_logits;   // [UNPADDED_VOCAB]
    std::vector<float> verify_logits; // [MTP_BLOCK_SIZE * UNPADDED_VOCAB]
    std::vector<float> verify_feats;  // [MTP_BLOCK_SIZE * MTP_NUM_TARGET_LAYERS * HIDDEN_SIZE]
    VerifySnapshot verify_snap;

    MtpState() {
        for (int i = 0; i < MTP_NUM_LAYERS; ++i) {
            slots[i].init(i == 0 || i == 2);
        }
        last_features.resize(MTP_NUM_TARGET_LAYERS * HIDDEN_SIZE, 0.f);
        block_x.resize(MTP_BLOCK_SIZE * HIDDEN_SIZE);
        residual.resize(MTP_BLOCK_SIZE * HIDDEN_SIZE);
        norm_buf.resize(MTP_BLOCK_SIZE * HIDDEN_SIZE);
        q.resize(MTP_BLOCK_SIZE * Q_DIM);
        k.resize(MTP_BLOCK_SIZE * KV_DIM);
        v.resize(MTP_BLOCK_SIZE * KV_DIM);
        attn_out.resize(MTP_BLOCK_SIZE * Q_DIM);
        o_out.resize(MTP_BLOCK_SIZE * HIDDEN_SIZE);
        gate_buf.resize(MTP_BLOCK_SIZE * MTP_INTERMEDIATE_SIZE);
        up_buf.resize(MTP_BLOCK_SIZE * MTP_INTERMEDIATE_SIZE);
        mlp_out.resize(MTP_BLOCK_SIZE * HIDDEN_SIZE);
        base_logits.resize(size_t(MTP_NUM_SPEC) * UNPADDED_VOCAB);
        f_rnn.resize(HIDDEN_SIZE);
        ctx_in.resize(size_t(MTP_NUM_SPEC) * 2 * HIDDEN_SIZE);
        ctx_proj.resize(size_t(MTP_NUM_SPEC) * 3 * MTP_MARKOV_RANK);
        markov_state.resize(MTP_MARKOV_RANK);
        state_in.resize(2 * MTP_MARKOV_RANK);
        raw_step.resize(3 * MTP_MARKOV_RANK);
        latent.resize(MTP_MARKOV_RANK);
        step_logits.resize(UNPADDED_VOCAB);
        verify_logits.resize(size_t(MTP_BLOCK_SIZE) * UNPADDED_VOCAB);
        verify_feats.resize(size_t(MTP_BLOCK_SIZE) * MTP_NUM_TARGET_LAYERS * HIDDEN_SIZE);
    }

    void reset() {
        for (auto& s : slots) s.reset();
        std::fill(last_features.begin(), last_features.end(), 0.f);
    }
};

class MtpModel {
    Checkpoint ckpt_;
    std::array<MtpLayerWeights, MTP_NUM_LAYERS> layers_{};
    std::array<std::array<float, MTP_NUM_TARGET_LAYERS>, MTP_NUM_LAYERS + 1> fuse_alpha_{};
    std::vector<float> mask_embed_;
    const uint16_t* norm_w_ = nullptr;

    // Markov head weights
    const uint16_t* markov_dflare_norm_w_ = nullptr;
    const uint16_t* markov_w1_ = nullptr; // BF16 [201024, 256]
    std::vector<uint16_t> rnn_proj_state_w_; // BF16 [768, 512]
    std::vector<uint16_t> rnn_proj_ctx_w_;   // BF16 [768, 4608]
    std::vector<float> rnn_proj_bias_;       // F32 [768]
    std::vector<uint16_t> fold_weight_bf16_; // BF16 [UNPADDED_VOCAB, 256]
    std::vector<float> fold_bias_;           // F32 [UNPADDED_VOCAB]

    // Target shared pointers
    const uint16_t* embed_w_ = nullptr;
    const uint16_t* embed_norm_w_ = nullptr;
    const uint8_t* unembed_w_ = nullptr;

    // Precomputed RoPE inverse frequencies (NeoX half-split style)
    std::array<float, HEAD_DIM / 2> inv_freq_{};

    static const uint16_t* bf16_ptr(const Checkpoint& c, const std::string& name) {
        const auto& tv = get_tensor(c, name);
        require(tv.dtype == "BF16", "Expected BF16 tensor: " + name);
        return reinterpret_cast<const uint16_t*>(tv.data);
    }

    static const uint8_t* bf16_bytes(const Checkpoint& c, const std::string& name) {
        const auto& tv = get_tensor(c, name);
        require(tv.dtype == "BF16", "Expected BF16 tensor: " + name);
        return tv.data;
    }

    void apply_neox_rope(float* vec, int num_heads, int pos) const {
        float cos_t[HEAD_DIM / 2];
        float sin_t[HEAD_DIM / 2];
        for (int d = 0; d < HEAD_DIM / 2; ++d) {
            const float angle = float(pos) * inv_freq_[d];
            cos_t[d] = std::cos(angle);
            sin_t[d] = std::sin(angle);
        }
        for (int h = 0; h < num_heads; ++h) {
            float* vh = vec + size_t(h) * HEAD_DIM;
            for (int d = 0; d < HEAD_DIM / 2; ++d) {
                const float x0 = vh[d];
                const float x1 = vh[d + HEAD_DIM / 2];
                vh[d] = x0 * cos_t[d] - x1 * sin_t[d];
                vh[d + HEAD_DIM / 2] = x1 * cos_t[d] + x0 * sin_t[d];
            }
        }
    }

    void mix_rmsnorm(const float* features, int row, const uint16_t* norm_w, float* out) const {
        const float* a = fuse_alpha_[row].data();
        const float* f0 = features + 0 * HIDDEN_SIZE;
        const float* f1 = features + 1 * HIDDEN_SIZE;
        const float* f2 = features + 2 * HIDDEN_SIZE;
        const float* f3 = features + 3 * HIDDEN_SIZE;
        const float32x4_t a0 = vdupq_n_f32(a[0]);
        const float32x4_t a1 = vdupq_n_f32(a[1]);
        const float32x4_t a2 = vdupq_n_f32(a[2]);
        const float32x4_t a3 = vdupq_n_f32(a[3]);
        for (int i = 0; i < HIDDEN_SIZE; i += 4) {
            float32x4_t s = vmulq_f32(vld1q_f32(f0 + i), a0);
            s = vmlaq_f32(s, vld1q_f32(f1 + i), a1);
            s = vmlaq_f32(s, vld1q_f32(f2 + i), a2);
            s = vmlaq_f32(s, vld1q_f32(f3 + i), a3);
            vst1q_f32(out + i, s);
        }
        rms_norm(out, norm_w, out, HIDDEN_SIZE, RMS_EPS);
    }

public:
    MtpModel(const std::filesystem::path& mtp_path, const InklingModel& target, ThreadPool& pool)
        : ckpt_(mtp_path, LoadFilter::All),
          embed_w_(target.embed_w()),
          embed_norm_w_(target.embed_norm_w()),
          unembed_w_(target.unembed_w()) {
        for (int d = 0; d < HEAD_DIM / 2; ++d) {
            inv_freq_[d] = 1.0f / std::pow(MTP_ROPE_THETA, float(2 * d) / float(HEAD_DIM));
        }

        const uint16_t* fw = bf16_ptr(ckpt_, "fuse_weight");
        for (int r = 0; r < MTP_NUM_LAYERS + 1; ++r) {
            float max_v = -1e30f;
            for (int c = 0; c < MTP_NUM_TARGET_LAYERS; ++c) {
                float v = bf16(fw[r * MTP_NUM_TARGET_LAYERS + c]);
                fuse_alpha_[r][c] = v;
                if (v > max_v) max_v = v;
            }
            float sum = 0.f;
            for (int c = 0; c < MTP_NUM_TARGET_LAYERS; ++c) {
                fuse_alpha_[r][c] = std::exp(fuse_alpha_[r][c] - max_v);
                sum += fuse_alpha_[r][c];
            }
            for (int c = 0; c < MTP_NUM_TARGET_LAYERS; ++c) fuse_alpha_[r][c] /= sum;
        }

        const uint16_t* me = bf16_ptr(ckpt_, "mask_embed");
        mask_embed_.resize(HIDDEN_SIZE);
        for (int i = 0; i < HIDDEN_SIZE; ++i) mask_embed_[i] = bf16(me[i]);
        norm_w_ = bf16_ptr(ckpt_, "norm.weight");

        for (int i = 0; i < MTP_NUM_LAYERS; ++i) {
            auto& lw = layers_[i];
            lw.is_local = (i == 0 || i == 2);
            const std::string p = "layers." + std::to_string(i) + ".";
            lw.dflare_norm_w = bf16_ptr(ckpt_, p + "dflare_norm.weight");
            lw.input_layernorm_w = bf16_ptr(ckpt_, p + "input_layernorm.weight");
            lw.post_attention_layernorm_w = bf16_ptr(ckpt_, p + "post_attention_layernorm.weight");
            lw.q_norm_w = bf16_ptr(ckpt_, p + "self_attn.q_norm.weight");
            lw.k_norm_w = bf16_ptr(ckpt_, p + "self_attn.k_norm.weight");
            lw.k_norm_ctx_w = bf16_ptr(ckpt_, p + "self_attn.k_norm_ctx.weight");
            lw.q_proj = bf16_bytes(ckpt_, p + "self_attn.q_proj.weight");
            lw.k_proj = bf16_bytes(ckpt_, p + "self_attn.k_proj.weight");
            lw.v_proj = bf16_bytes(ckpt_, p + "self_attn.v_proj.weight");
            lw.k_proj_ctx = bf16_bytes(ckpt_, p + "self_attn.k_proj_ctx.weight");
            lw.v_proj_ctx = bf16_bytes(ckpt_, p + "self_attn.v_proj_ctx.weight");
            lw.o_proj = bf16_bytes(ckpt_, p + "self_attn.o_proj.weight");
            lw.gate_proj = bf16_bytes(ckpt_, p + "mlp.gate_proj.weight");
            lw.up_proj = bf16_bytes(ckpt_, p + "mlp.up_proj.weight");
            lw.down_proj = bf16_bytes(ckpt_, p + "mlp.down_proj.weight");
        }

        // Markov head
        markov_dflare_norm_w_ = bf16_ptr(ckpt_, "markov_head.dflare_norm.weight");
        markov_w1_ = bf16_ptr(ckpt_, "markov_head.markov_w1.weight");

        const int rnn_rows = 3 * MTP_MARKOV_RANK; // 768
        const int state_cols = 2 * MTP_MARKOV_RANK; // 512
        const int ctx_cols = 2 * HIDDEN_SIZE; // 4608
        const int total_cols = state_cols + ctx_cols; // 5120
        const uint16_t* rnn_w = bf16_ptr(ckpt_, "markov_head.rnn_proj.weight");
        rnn_proj_state_w_.resize(size_t(rnn_rows) * state_cols);
        rnn_proj_ctx_w_.resize(size_t(rnn_rows) * ctx_cols);
        for (int r = 0; r < rnn_rows; ++r) {
            const uint16_t* src = rnn_w + size_t(r) * total_cols;
            std::memcpy(rnn_proj_state_w_.data() + size_t(r) * state_cols, src, size_t(state_cols) * sizeof(uint16_t));
            std::memcpy(rnn_proj_ctx_w_.data() + size_t(r) * ctx_cols, src + state_cols, size_t(ctx_cols) * sizeof(uint16_t));
        }
        const uint16_t* rnn_b = bf16_ptr(ckpt_, "markov_head.rnn_proj.bias");
        rnn_proj_bias_.resize(rnn_rows);
        for (int r = 0; r < rnn_rows; ++r) rnn_proj_bias_[r] = bf16(rnn_b[r]);

        // Fold hidden_out ([2304, 256]) into unembed_w_ ([UNPADDED_VOCAB, 2304])
        const uint16_t* ho_w = bf16_ptr(ckpt_, "markov_head.hidden_out.weight");
        const uint16_t* ho_b = bf16_ptr(ckpt_, "markov_head.hidden_out.bias");
        std::vector<bfloat16_t> ho_T(size_t(MTP_MARKOV_RANK) * HIDDEN_SIZE);
        for (int k = 0; k < HIDDEN_SIZE; ++k) {
            for (int r = 0; r < MTP_MARKOV_RANK; ++r) {
                uint16_t v = ho_w[size_t(k) * MTP_MARKOV_RANK + r];
                std::memcpy(&ho_T[size_t(r) * HIDDEN_SIZE + k], &v, 2);
            }
        }
        std::vector<bfloat16_t> ho_b_bf(HIDDEN_SIZE);
        std::memcpy(ho_b_bf.data(), ho_b, HIDDEN_SIZE * sizeof(uint16_t));

        fold_weight_bf16_.resize(size_t(UNPADDED_VOCAB) * MTP_MARKOV_RANK);
        fold_bias_.resize(UNPADDED_VOCAB);
        const bfloat16_t* lm_bf = reinterpret_cast<const bfloat16_t*>(unembed_w_);
        pool.parallel_for(0, UNPADDED_VOCAB, [&](int v_beg, int v_end) {
            alignas(16) float tmp_row[MTP_MARKOV_RANK];
            for (int v = v_beg; v < v_end; ++v) {
                const bfloat16_t* row = lm_bf + size_t(v) * HIDDEN_SIZE;
                // Bias dot product
                float32x4_t bs0 = vdupq_n_f32(0), bs1 = vdupq_n_f32(0);
                for (int k = 0; k < HIDDEN_SIZE; k += 16) {
                    bs0 = vbfdotq_f32(bs0, vld1q_bf16(row + k), vld1q_bf16(ho_b_bf.data() + k));
                    bs1 = vbfdotq_f32(bs1, vld1q_bf16(row + k + 8), vld1q_bf16(ho_b_bf.data() + k + 8));
                }
                fold_bias_[v] = vaddvq_f32(vaddq_f32(bs0, bs1));

                // Weight matrix multiply: 4 rank cols at a time
                for (int r = 0; r < MTP_MARKOV_RANK; r += 4) {
                    const bfloat16_t* h0 = ho_T.data() + size_t(r + 0) * HIDDEN_SIZE;
                    const bfloat16_t* h1 = ho_T.data() + size_t(r + 1) * HIDDEN_SIZE;
                    const bfloat16_t* h2 = ho_T.data() + size_t(r + 2) * HIDDEN_SIZE;
                    const bfloat16_t* h3 = ho_T.data() + size_t(r + 3) * HIDDEN_SIZE;
                    float32x4_t s0a = vdupq_n_f32(0), s0b = vdupq_n_f32(0);
                    float32x4_t s1a = vdupq_n_f32(0), s1b = vdupq_n_f32(0);
                    float32x4_t s2a = vdupq_n_f32(0), s2b = vdupq_n_f32(0);
                    float32x4_t s3a = vdupq_n_f32(0), s3b = vdupq_n_f32(0);
                    for (int k = 0; k < HIDDEN_SIZE; k += 16) {
                        bfloat16x8_t ra = vld1q_bf16(row + k);
                        bfloat16x8_t rb = vld1q_bf16(row + k + 8);
                        s0a = vbfdotq_f32(s0a, ra, vld1q_bf16(h0 + k));
                        s0b = vbfdotq_f32(s0b, rb, vld1q_bf16(h0 + k + 8));
                        s1a = vbfdotq_f32(s1a, ra, vld1q_bf16(h1 + k));
                        s1b = vbfdotq_f32(s1b, rb, vld1q_bf16(h1 + k + 8));
                        s2a = vbfdotq_f32(s2a, ra, vld1q_bf16(h2 + k));
                        s2b = vbfdotq_f32(s2b, rb, vld1q_bf16(h2 + k + 8));
                        s3a = vbfdotq_f32(s3a, ra, vld1q_bf16(h3 + k));
                        s3b = vbfdotq_f32(s3b, rb, vld1q_bf16(h3 + k + 8));
                    }
                    tmp_row[r + 0] = vaddvq_f32(vaddq_f32(s0a, s0b));
                    tmp_row[r + 1] = vaddvq_f32(vaddq_f32(s1a, s1b));
                    tmp_row[r + 2] = vaddvq_f32(vaddq_f32(s2a, s2b));
                    tmp_row[r + 3] = vaddvq_f32(vaddq_f32(s3a, s3b));
                }
                convert_f32_to_bf16(tmp_row, reinterpret_cast<bfloat16_t*>(fold_weight_bf16_.data() + size_t(v) * MTP_MARKOV_RANK), MTP_MARKOV_RANK);
            }
        });
    }

    // Store target features [N, 4, HIDDEN_SIZE] into draft KV cache at [start_pos .. start_pos + N - 1]
    void store_context_kv(const float* target_features, int start_pos, int N,
                          MtpState& ms, ThreadPool& pool) const {
        if (N <= 0) return;
        std::vector<float> ctx(size_t(N) * HIDDEN_SIZE);
        std::vector<float> k_buf(size_t(N) * KV_DIM);
        std::vector<float> v_buf(size_t(N) * KV_DIM);

        for (int i = 0; i < MTP_NUM_LAYERS; ++i) {
            const auto& lw = layers_[i];
            auto& cache = ms.slots[i];
            if (!lw.is_local) cache.ensure_cap(start_pos + N);

            pool.parallel_for(0, N, [&](int t_beg, int t_end) {
                for (int t = t_beg; t < t_end; ++t) {
                    mix_rmsnorm(target_features + size_t(t) * MTP_NUM_TARGET_LAYERS * HIDDEN_SIZE,
                                i, lw.dflare_norm_w, ctx.data() + size_t(t) * HIDDEN_SIZE);
                }
            });

            dense_bf16_batch(lw.k_proj_ctx, ctx.data(), k_buf.data(), N, KV_DIM, HIDDEN_SIZE, pool);
            dense_bf16_batch(lw.v_proj_ctx, ctx.data(), v_buf.data(), N, KV_DIM, HIDDEN_SIZE, pool);

            pool.parallel_for(0, N, [&](int t_beg, int t_end) {
                for (int t = t_beg; t < t_end; ++t) {
                    if (lw.is_local && t < N - MTP_KV_RING) continue; // a later token of this call owns the place in the ring
                    float* kt = k_buf.data() + size_t(t) * KV_DIM;
                    for (int kh = 0; kh < NUM_KV_HEADS; ++kh) {
                        rms_norm(kt + kh * HEAD_DIM, lw.k_norm_ctx_w, kt + kh * HEAD_DIM, HEAD_DIM, RMS_EPS);
                    }
                    const int pos_t = start_pos + t;
                    apply_neox_rope(kt, NUM_KV_HEADS, pos_t);
                    const int write_idx = lw.is_local ? (pos_t & (MTP_KV_RING - 1)) : pos_t;
                    std::memcpy(cache.k.data() + size_t(write_idx) * KV_DIM, kt, KV_DIM * sizeof(float));
                    std::memcpy(cache.v.data() + size_t(write_idx) * KV_DIM, v_buf.data() + size_t(t) * KV_DIM, KV_DIM * sizeof(float));
                }
            });
            cache.len = start_pos + N;
        }
        std::memcpy(ms.last_features.data(),
                    target_features + size_t(N - 1) * MTP_NUM_TARGET_LAYERS * HIDDEN_SIZE,
                    size_t(MTP_NUM_TARGET_LAYERS) * HIDDEN_SIZE * sizeof(float));
    }

    // Draft MTP_NUM_SPEC (7) tokens starting from `anchor_tok` at `anchor_pos`.
    // If temperature > 0, fills `draft_probs[s]` with q_draft(draft_ids[s]) for speculative rejection sampling.
    void draft_block(int anchor_tok, int anchor_pos, MtpState& ms, ThreadPool& pool,
                     int* draft_ids, float* draft_probs, float temperature, float top_p, std::mt19937& rng) const {
        constexpr int B = MTP_BLOCK_SIZE; // 8

        // 1. embed_block: pos 0 = embed_norm(embed(anchor_tok)), pos 1..7 = mask_embed
        {
            const uint16_t* emb_row = embed_w_ + size_t(anchor_tok) * HIDDEN_SIZE;
            for (int i = 0; i < HIDDEN_SIZE; ++i) ms.norm_buf[i] = bf16(emb_row[i]);
            rms_norm(ms.norm_buf.data(), embed_norm_w_, ms.block_x.data(), HIDDEN_SIZE, RMS_EPS);
            for (int t = 1; t < B; ++t) {
                std::memcpy(ms.block_x.data() + size_t(t) * HIDDEN_SIZE, mask_embed_.data(), HIDDEN_SIZE * sizeof(float));
            }
        }

        // 2. 3-layer dense transformer over context K/V + block K/V (bidirectional within block)
        for (int i = 0; i < MTP_NUM_LAYERS; ++i) {
            const auto& lw = layers_[i];
            auto& cache = ms.slots[i];
            if (!lw.is_local) cache.ensure_cap(anchor_pos + B);

            if (i == 0) {
                std::memcpy(ms.residual.data(), ms.block_x.data(), size_t(B) * HIDDEN_SIZE * sizeof(float));
                for (int t = 0; t < B; ++t) {
                    rms_norm(ms.block_x.data() + size_t(t) * HIDDEN_SIZE, lw.input_layernorm_w,
                             ms.norm_buf.data() + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);
                }
            } else {
                for (int t = 0; t < B; ++t) {
                    float* res_t = ms.residual.data() + size_t(t) * HIDDEN_SIZE;
                    const float* x_t = ms.mlp_out.data() + size_t(t) * HIDDEN_SIZE;
                    for (int j = 0; j < HIDDEN_SIZE; ++j) res_t[j] += x_t[j];
                    rms_norm(res_t, lw.input_layernorm_w, ms.norm_buf.data() + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);
                }
            }

            dense_bf16_batch(lw.q_proj, ms.norm_buf.data(), ms.q.data(), B, Q_DIM, HIDDEN_SIZE, pool);
            dense_bf16_batch(lw.k_proj, ms.norm_buf.data(), ms.k.data(), B, KV_DIM, HIDDEN_SIZE, pool);
            dense_bf16_batch(lw.v_proj, ms.norm_buf.data(), ms.v.data(), B, KV_DIM, HIDDEN_SIZE, pool);

            pool.parallel_for(0, B, [&](int t_beg, int t_end) {
                for (int t = t_beg; t < t_end; ++t) {
                    float* qt = ms.q.data() + size_t(t) * Q_DIM;
                    float* kt = ms.k.data() + size_t(t) * KV_DIM;
                    for (int h = 0; h < NUM_HEADS; ++h) {
                        rms_norm(qt + h * HEAD_DIM, lw.q_norm_w, qt + h * HEAD_DIM, HEAD_DIM, RMS_EPS);
                    }
                    for (int kh = 0; kh < NUM_KV_HEADS; ++kh) {
                        rms_norm(kt + kh * HEAD_DIM, lw.k_norm_w, kt + kh * HEAD_DIM, HEAD_DIM, RMS_EPS);
                    }
                    const int pos_t = anchor_pos + t;
                    apply_neox_rope(qt, NUM_HEADS, pos_t);
                    apply_neox_rope(kt, NUM_KV_HEADS, pos_t);
                    const int write_idx = lw.is_local ? (pos_t & (MTP_KV_RING - 1)) : pos_t;
                    std::memcpy(cache.k.data() + size_t(write_idx) * KV_DIM, kt, KV_DIM * sizeof(float));
                    std::memcpy(cache.v.data() + size_t(write_idx) * KV_DIM, ms.v.data() + size_t(t) * KV_DIM, KV_DIM * sizeof(float));
                }
            });

            // Bidirectional block attention over [kv_start .. anchor_pos + B - 1]
            const int kv_start = lw.is_local ? std::max(0, anchor_pos - MTP_SLIDING_WINDOW) : 0;
            const int kv_end = anchor_pos + B;
            const float q_scale = 1.0f / std::sqrt(float(HEAD_DIM));

            pool.parallel_for(0, B * NUM_KV_HEADS, [&](int item_beg, int item_end) {
                for (int item = item_beg; item < item_end; ++item) {
                    const int t = item / NUM_KV_HEADS;
                    const int kh = item % NUM_KV_HEADS;
                    for (int g = 0; g < KV_GROUPS; ++g) {
                        const int h = kh * KV_GROUPS + g;
                        const float* qh = ms.q.data() + size_t(t) * Q_DIM + h * HEAD_DIM;
                        float* out_h = ms.attn_out.data() + size_t(t) * Q_DIM + h * HEAD_DIM;
                        std::fill(out_h, out_h + HEAD_DIM, 0.f);
                        float m = -1e30f;
                        float l = 0.f;
                        for (int kv_t = kv_start; kv_t < kv_end; ++kv_t) {
                            const int slot_t = lw.is_local ? (kv_t & (MTP_KV_RING - 1)) : kv_t;
                            const float* kt = cache.k.data() + size_t(slot_t) * KV_DIM + kh * HEAD_DIM;
                            const float* vt = cache.v.data() + size_t(slot_t) * KV_DIM + kh * HEAD_DIM;
                            float32x4_t acc0 = vdupq_n_f32(0.f), acc1 = vdupq_n_f32(0.f);
                            for (int d = 0; d < HEAD_DIM; d += 8) {
                                acc0 = vmlaq_f32(acc0, vld1q_f32(qh + d), vld1q_f32(kt + d));
                                acc1 = vmlaq_f32(acc1, vld1q_f32(qh + d + 4), vld1q_f32(kt + d + 4));
                            }
                            const float score = vaddvq_f32(vaddq_f32(acc0, acc1)) * q_scale;
                            if (score > m) {
                                const float alpha = l > 0.f ? std::exp(m - score) : 0.f;
                                l = l * alpha + 1.0f;
                                const float32x4_t av = vdupq_n_f32(alpha);
                                for (int d = 0; d < HEAD_DIM; d += 4) {
                                    vst1q_f32(out_h + d, vmlaq_f32(vld1q_f32(vt + d), vld1q_f32(out_h + d), av));
                                }
                                m = score;
                            } else {
                                const float p = std::exp(score - m);
                                l += p;
                                const float32x4_t pv = vdupq_n_f32(p);
                                for (int d = 0; d < HEAD_DIM; d += 4) {
                                    vst1q_f32(out_h + d, vmlaq_f32(vld1q_f32(out_h + d), vld1q_f32(vt + d), pv));
                                }
                            }
                        }
                        const float inv_l = 1.0f / l;
                        const float32x4_t inv_lv = vdupq_n_f32(inv_l);
                        for (int d = 0; d < HEAD_DIM; d += 4) {
                            vst1q_f32(out_h + d, vmulq_f32(vld1q_f32(out_h + d), inv_lv));
                        }
                    }
                }
            });

            dense_bf16_batch(lw.o_proj, ms.attn_out.data(), ms.o_out.data(), B, HIDDEN_SIZE, Q_DIM, pool);
            for (int t = 0; t < B; ++t) {
                float* res_t = ms.residual.data() + size_t(t) * HIDDEN_SIZE;
                const float* o_t = ms.o_out.data() + size_t(t) * HIDDEN_SIZE;
                for (int j = 0; j < HIDDEN_SIZE; ++j) res_t[j] += o_t[j];
                rms_norm(res_t, lw.post_attention_layernorm_w, ms.norm_buf.data() + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);
            }

            dense_bf16_batch(lw.gate_proj, ms.norm_buf.data(), ms.gate_buf.data(), B, MTP_INTERMEDIATE_SIZE, HIDDEN_SIZE, pool);
            dense_bf16_batch(lw.up_proj, ms.norm_buf.data(), ms.up_buf.data(), B, MTP_INTERMEDIATE_SIZE, HIDDEN_SIZE, pool);
            pool.parallel_for(0, B, [&](int t_beg, int t_end) {
                for (int t = t_beg; t < t_end; ++t) {
                    float* g = ms.gate_buf.data() + size_t(t) * MTP_INTERMEDIATE_SIZE;
                    const float* u = ms.up_buf.data() + size_t(t) * MTP_INTERMEDIATE_SIZE;
                    for (int j = 0; j < MTP_INTERMEDIATE_SIZE; ++j) {
                        const float gv = g[j];
                        g[j] = (gv / (1.0f + std::exp(-gv))) * u[j];
                    }
                }
            });
            dense_bf16_batch(lw.down_proj, ms.gate_buf.data(), ms.mlp_out.data(), B, HIDDEN_SIZE, MTP_INTERMEDIATE_SIZE, pool);
        }

        // Final residual + norm -> ms.block_x [8, 2304]
        for (int t = 0; t < B; ++t) {
            float* res_t = ms.residual.data() + size_t(t) * HIDDEN_SIZE;
            const float* m_t = ms.mlp_out.data() + size_t(t) * HIDDEN_SIZE;
            for (int j = 0; j < HIDDEN_SIZE; ++j) res_t[j] += m_t[j];
            rms_norm(res_t, norm_w_, ms.block_x.data() + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);
        }

        // 3. Base logits for the 7 mask positions: hidden[1..7]
        const float* mask_hidden = ms.block_x.data() + HIDDEN_SIZE;
        dense_bf16_batch(unembed_w_, mask_hidden, ms.base_logits.data(), MTP_NUM_SPEC, UNPADDED_VOCAB, HIDDEN_SIZE, pool);

        // 4. Markov head context: f_rnn + rnn_proj_ctx_w * [hidden[1..7], f_rnn] + rnn_proj_bias
        mix_rmsnorm(ms.last_features.data(), MTP_NUM_LAYERS, markov_dflare_norm_w_, ms.f_rnn.data());
        for (int s = 0; s < MTP_NUM_SPEC; ++s) {
            float* dst = ms.ctx_in.data() + size_t(s) * 2 * HIDDEN_SIZE;
            std::memcpy(dst, mask_hidden + size_t(s) * HIDDEN_SIZE, HIDDEN_SIZE * sizeof(float));
            std::memcpy(dst + HIDDEN_SIZE, ms.f_rnn.data(), HIDDEN_SIZE * sizeof(float));
        }
        dense_bf16_batch(reinterpret_cast<const uint8_t*>(rnn_proj_ctx_w_.data()),
                         ms.ctx_in.data(), ms.ctx_proj.data(), MTP_NUM_SPEC,
                         3 * MTP_MARKOV_RANK, 2 * HIDDEN_SIZE, pool);
        for (int s = 0; s < MTP_NUM_SPEC; ++s) {
            float* cp = ms.ctx_proj.data() + size_t(s) * 3 * MTP_MARKOV_RANK;
            for (int r = 0; r < 3 * MTP_MARKOV_RANK; ++r) cp[r] += rnn_proj_bias_[r];
        }

        // 5. Recurrent Markov steps s = 0..6
        std::fill(ms.markov_state.begin(), ms.markov_state.end(), 0.f);
        int prev_tok = anchor_tok;
        const bfloat16_t* fw_bf = reinterpret_cast<const bfloat16_t*>(fold_weight_bf16_.data());
        const bool greedy = (temperature <= 0.0f);

        for (int s = 0; s < MTP_NUM_SPEC; ++s) {
            std::memcpy(ms.state_in.data(), ms.markov_state.data(), MTP_MARKOV_RANK * sizeof(float));
            const uint16_t* w1_row = markov_w1_ + size_t(prev_tok) * MTP_MARKOV_RANK;
            for (int r = 0; r < MTP_MARKOV_RANK; ++r) {
                ms.state_in[MTP_MARKOV_RANK + r] = bf16(w1_row[r]);
            }
            dense_bf16(reinterpret_cast<const uint8_t*>(rnn_proj_state_w_.data()),
                       ms.state_in.data(), ms.raw_step.data(),
                       3 * MTP_MARKOV_RANK, 2 * MTP_MARKOV_RANK, pool);
            const float* cp = ms.ctx_proj.data() + size_t(s) * 3 * MTP_MARKOV_RANK;
            for (int r = 0; r < MTP_MARKOV_RANK; ++r) {
                const float g = 1.0f / (1.0f + std::exp(-(ms.raw_step[r] + cp[r])));
                const float cand = std::tanh(ms.raw_step[MTP_MARKOV_RANK + r] + cp[MTP_MARKOV_RANK + r]);
                const float out_raw = ms.raw_step[2 * MTP_MARKOV_RANK + r] + cp[2 * MTP_MARKOV_RANK + r];
                ms.markov_state[r] = g * ms.markov_state[r] + (1.0f - g) * cand;
                ms.latent[r] = std::tanh(out_raw);
            }

            alignas(16) bfloat16_t latent_bf[MTP_MARKOV_RANK];
            convert_f32_to_bf16(ms.latent.data(), latent_bf, MTP_MARKOV_RANK);
            const float* base = ms.base_logits.data() + size_t(s) * UNPADDED_VOCAB;
            float* logits = ms.step_logits.data();

            pool.parallel_for(0, UNPADDED_VOCAB, [&](int v_beg, int v_end) {
                int v = v_beg;
                for (; v + 4 <= v_end; v += 4) {
                    const bfloat16_t* w0 = fw_bf + size_t(v + 0) * MTP_MARKOV_RANK;
                    const bfloat16_t* w1 = w0 + MTP_MARKOV_RANK;
                    const bfloat16_t* w2 = w1 + MTP_MARKOV_RANK;
                    const bfloat16_t* w3 = w2 + MTP_MARKOV_RANK;
                    float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0), s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
                    for (int r = 0; r < MTP_MARKOV_RANK; r += 8) {
                        bfloat16x8_t lv = vld1q_bf16(latent_bf + r);
                        s0 = vbfdotq_f32(s0, lv, vld1q_bf16(w0 + r));
                        s1 = vbfdotq_f32(s1, lv, vld1q_bf16(w1 + r));
                        s2 = vbfdotq_f32(s2, lv, vld1q_bf16(w2 + r));
                        s3 = vbfdotq_f32(s3, lv, vld1q_bf16(w3 + r));
                    }
                    const float b0 = base[v + 0] + fold_bias_[v + 0] + vaddvq_f32(s0);
                    const float b1 = base[v + 1] + fold_bias_[v + 1] + vaddvq_f32(s1);
                    const float b2 = base[v + 2] + fold_bias_[v + 2] + vaddvq_f32(s2);
                    const float b3 = base[v + 3] + fold_bias_[v + 3] + vaddvq_f32(s3);
                    if (greedy) {
                        logits[v + 0] = b0;
                        logits[v + 1] = b1;
                        logits[v + 2] = b2;
                        logits[v + 3] = b3;
                    } else {
                        logits[v + 0] = FINAL_SOFTCAP * std::tanh(b0 / FINAL_SOFTCAP);
                        logits[v + 1] = FINAL_SOFTCAP * std::tanh(b1 / FINAL_SOFTCAP);
                        logits[v + 2] = FINAL_SOFTCAP * std::tanh(b2 / FINAL_SOFTCAP);
                        logits[v + 3] = FINAL_SOFTCAP * std::tanh(b3 / FINAL_SOFTCAP);
                    }
                }
                for (; v < v_end; ++v) {
                    const bfloat16_t* wv = fw_bf + size_t(v) * MTP_MARKOV_RANK;
                    float32x4_t sv = vdupq_n_f32(0);
                    for (int r = 0; r < MTP_MARKOV_RANK; r += 8) {
                        sv = vbfdotq_f32(sv, vld1q_bf16(latent_bf + r), vld1q_bf16(wv + r));
                    }
                    const float b = base[v] + fold_bias_[v] + vaddvq_f32(sv);
                    logits[v] = greedy ? b : (FINAL_SOFTCAP * std::tanh(b / FINAL_SOFTCAP));
                }
            });

            if (greedy) {
                int best_id = 0;
                float best_val = logits[0];
                for (int v = 1; v < UNPADDED_VOCAB; ++v) {
                    if (logits[v] > best_val) { best_val = logits[v]; best_id = v; }
                }
                draft_ids[s] = best_id;
                if (draft_probs) draft_probs[s] = 1.0f;
            } else {
                // Sample with temperature (and compute probability of chosen token for speculative verification)
                const float inv_t = 1.0f / temperature;
                float max_l = logits[0] * inv_t;
                for (int v = 1; v < UNPADDED_VOCAB; ++v) {
                    max_l = std::max(max_l, logits[v] * inv_t);
                }
                double sum_exp = 0.0;
                for (int v = 0; v < UNPADDED_VOCAB; ++v) {
                    float p = std::exp(logits[v] * inv_t - max_l);
                    logits[v] = p;
                    sum_exp += p;
                }
                const float inv_sum = float(1.0 / sum_exp);
                for (int v = 0; v < UNPADDED_VOCAB; ++v) logits[v] *= inv_sum;
                std::uniform_real_distribution<float> dist(0.0f, 1.0f);
                float u = dist(rng);
                float cdf = 0.0f;
                int chosen = UNPADDED_VOCAB - 1;
                for (int v = 0; v < UNPADDED_VOCAB; ++v) {
                    cdf += logits[v];
                    if (cdf >= u) { chosen = v; break; }
                }
                (void)top_p;
                draft_ids[s] = chosen;
                if (draft_probs) draft_probs[s] = logits[chosen];
            }
            prev_tok = draft_ids[s];
        }
    }

    // Verify drafted tokens and commit accepted ones.
    // Returns number of newly produced tokens (1 <= out_count <= MTP_BLOCK_SIZE), written to `out_tokens`.
    int step_verify(int anchor_tok, const InklingModel& target, InferenceState& st, MtpState& ms,
                    ThreadPool& pool, float temperature, float top_p, std::mt19937& rng,
                    int* out_tokens) const {
        const int start_pos = st.pos;
        int block_ids[MTP_BLOCK_SIZE];
        float draft_probs[MTP_NUM_SPEC];
        block_ids[0] = anchor_tok;
        draft_block(anchor_tok, start_pos, ms, pool, block_ids + 1,
                    temperature > 0.0f ? draft_probs : nullptr, temperature, top_p, rng);

        target.forward_tokens_verify(block_ids, MTP_BLOCK_SIZE, start_pos, st, pool,
                                     ms.verify_logits.data(), ms.verify_feats.data(), ms.verify_snap);

        int accepted = 0;
        int bonus_tok = -1;
        if (temperature <= 0.0f) {
            for (int s = 0; s < MTP_NUM_SPEC; ++s) {
                const float* tlogits = ms.verify_logits.data() + size_t(s) * UNPADDED_VOCAB;
                int best_id = 0;
                float best_val = tlogits[0];
                for (int v = 1; v < UNPADDED_VOCAB; ++v) {
                    if (tlogits[v] > best_val) { best_val = tlogits[v]; best_id = v; }
                }
                if (best_id == block_ids[s + 1]) {
                    out_tokens[accepted++] = best_id;
                } else {
                    bonus_tok = best_id;
                    break;
                }
            }
            if (bonus_tok < 0) {
                const float* tlogits = ms.verify_logits.data() + size_t(MTP_NUM_SPEC) * UNPADDED_VOCAB;
                int best_id = 0;
                float best_val = tlogits[0];
                for (int v = 1; v < UNPADDED_VOCAB; ++v) {
                    if (tlogits[v] > best_val) { best_val = tlogits[v]; best_id = v; }
                }
                bonus_tok = best_id;
            }
        } else {
            const float inv_t = 1.0f / temperature;
            std::uniform_real_distribution<float> dist(0.0f, 1.0f);
            std::vector<float> p_target(UNPADDED_VOCAB);
            for (int s = 0; s < MTP_NUM_SPEC; ++s) {
                const float* tlogits = ms.verify_logits.data() + size_t(s) * UNPADDED_VOCAB;
                float max_l = tlogits[0] * inv_t;
                for (int v = 1; v < UNPADDED_VOCAB; ++v) max_l = std::max(max_l, tlogits[v] * inv_t);
                double sum_exp = 0.0;
                for (int v = 0; v < UNPADDED_VOCAB; ++v) {
                    float p = std::exp(tlogits[v] * inv_t - max_l);
                    p_target[v] = p;
                    sum_exp += p;
                }
                const float inv_sum = float(1.0 / sum_exp);
                for (int v = 0; v < UNPADDED_VOCAB; ++v) p_target[v] *= inv_sum;

                const int d_tok = block_ids[s + 1];
                const float q_d = std::max(1e-12f, draft_probs[s]);
                const float r = dist(rng);
                if (r <= std::min(1.0f, p_target[d_tok] / q_d)) {
                    out_tokens[accepted++] = d_tok;
                } else {
                    // Residual resampling at mismatch
                    p_target[d_tok] = std::max(0.0f, p_target[d_tok] - q_d);
                    double r_sum = 0.0;
                    for (int v = 0; v < UNPADDED_VOCAB; ++v) r_sum += p_target[v];
                    if (r_sum > 0.0) {
                        float u = dist(rng) * float(r_sum);
                        float cdf = 0.0f;
                        bonus_tok = UNPADDED_VOCAB - 1;
                        for (int v = 0; v < UNPADDED_VOCAB; ++v) {
                            cdf += p_target[v];
                            if (cdf >= u) { bonus_tok = v; break; }
                        }
                    } else {
                        bonus_tok = d_tok;
                    }
                    break;
                }
            }
            if (bonus_tok < 0) {
                const float* tlogits = ms.verify_logits.data() + size_t(MTP_NUM_SPEC) * UNPADDED_VOCAB;
                bonus_tok = sample_token(tlogits, UNPADDED_VOCAB, temperature, top_p, rng);
            }
        }

        out_tokens[accepted] = bonus_tok;
        const int committed = accepted + 1;
        if (committed < MTP_BLOCK_SIZE) {
            InklingModel::rollback_verify(st, ms.verify_snap, start_pos, committed);
        }
        store_context_kv(ms.verify_feats.data(), start_pos, committed, ms, pool);
        return committed;
    }

#ifdef INKLING_CUDA
    gpu::MtpDesc gpu_desc() const {
        gpu::MtpDesc d{};
        for (int i = 0; i < MTP_NUM_LAYERS; ++i) {
            const auto& lw = layers_[i];
            auto& out = d.layers[i];
            out.is_local = lw.is_local;
            out.dflare_norm = lw.dflare_norm_w;
            out.input_norm = lw.input_layernorm_w;
            out.post_attn_norm = lw.post_attention_layernorm_w;
            out.q_norm = lw.q_norm_w;
            out.k_norm = lw.k_norm_w;
            out.k_norm_ctx = lw.k_norm_ctx_w;
            out.q_proj = lw.q_proj;
            out.k_proj = lw.k_proj;
            out.v_proj = lw.v_proj;
            out.k_proj_ctx = lw.k_proj_ctx;
            out.v_proj_ctx = lw.v_proj_ctx;
            out.o_proj = lw.o_proj;
            out.gate_proj = lw.gate_proj;
            out.up_proj = lw.up_proj;
            out.down_proj = lw.down_proj;
        }
        d.fuse_alpha = fuse_alpha_;
        d.mask_embed = mask_embed_.data();
        d.norm = norm_w_;
        d.markov_dflare_norm = markov_dflare_norm_w_;
        d.rnn_proj_state = rnn_proj_state_w_.data();
        d.rnn_proj_ctx = rnn_proj_ctx_w_.data();
        d.rnn_proj_bias = rnn_proj_bias_.data();
        d.fold_weight = fold_weight_bf16_.data();
        d.fold_bias = fold_bias_.data();
        d.markov_w1 = markov_w1_;
        return d;
    }
#endif
};

} // namespace inkling
