#pragma once
#include "checkpoint.hpp"
#include "dense.hpp"
#include "moe.hpp"
#include "numeric.hpp"
#include "thread_pool.hpp"
#include "vision.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>
#include "profile.hpp"
#ifdef INKLING_CUDA
#include "../gpu/backend.hpp"
#include "expert_host.hpp"
#endif

namespace inkling {

// Settings of the GPU backend (builds with INKLING_CUDA only); set from the command line before a model is loaded.
struct GpuConfig {
#ifdef INKLING_CUDA
    bool enabled = true;
#else
    bool enabled = false;
#endif
    int ctx = 262144;
    int chunk = 0;         // zero selects the prompt capacity from available VRAM
    int reserve_mb = 200;
    int host_experts = -1, host_head = -1, half_window = -1; // -1: use gpu::Options defaults
    int host_tokens = 3, host_share = -1;
    bool pin_experts = false;
};
inline GpuConfig gpu_config;

constexpr int HIDDEN_SIZE = 2304;
constexpr int NUM_LAYERS = 24;
constexpr int LOOP_START = 6;
constexpr int LOOP_END = 18;
constexpr int NUM_LOOP_LAYERS = LOOP_END - LOOP_START;
constexpr int LOOP_PASSES = 3;
constexpr int TOTAL_CACHE_SLOTS = NUM_LAYERS + (LOOP_PASSES - 1) * NUM_LOOP_LAYERS; // 48
constexpr int NUM_HEADS = 24;
constexpr int NUM_KV_HEADS = 8;
constexpr int HEAD_DIM = 128;
constexpr int KV_GROUPS = NUM_HEADS / NUM_KV_HEADS; // 3
constexpr int Q_DIM = NUM_HEADS * HEAD_DIM;         // 3072
constexpr int KV_DIM = NUM_KV_HEADS * HEAD_DIM;     // 1024
constexpr int D_REL = 16;
constexpr int REL_EXTENT = 1024;
constexpr int SLIDING_WINDOW = 1024;
constexpr int CPU_CHUNK = 64; // most tokens per pass on the CPU
// A pass stores all its keys and values before it reads any, so the ring holds a pass more than the window.
constexpr int SLIDING_RING = SLIDING_WINDOW + CPU_CHUNK;
constexpr int KV_PAGE = 1024; // tokens
constexpr float LOG_N_FLOOR = 8192.0f;
constexpr float LOG_ALPHA = 0.1f;
constexpr float RMS_EPS = 1e-6f;
constexpr float QK_L2_CLIP = 22.627416997969522f;
constexpr float REL_L2_CLIP = 8.0f;
constexpr int GATE_RANK = 64;
constexpr int UNPADDED_VOCAB = 200058;
constexpr float FINAL_SOFTCAP = 30.0f;
constexpr int EOS_TOKEN_ID = 200006;

struct MessageGateWeights {
    const uint8_t* down = nullptr;   // BF16 [64, 4608]
    const uint8_t* forget = nullptr; // BF16 [2304, 64]
    const uint8_t* gain = nullptr;   // BF16 [2304, 64]
};

struct LayerWeights {
    bool is_full = false;
    bool is_block_boundary = false;
    bool is_loop = false;

    const float* attn_res_q = nullptr; // F32 [2304] or [3, 2304] (null for layer 0)
    const float* mlp_res_q = nullptr;  // F32 [2304]

    // Input norms
    const uint16_t* attn_norm = nullptr;    // sliding
    const uint16_t* q_input_norm = nullptr; // full
    const uint16_t* k_input_norm = nullptr; // full
    const uint16_t* v_input_norm = nullptr; // full

    // Attention projections
    const uint8_t* wq = nullptr; // BF16 [3072, 2304]
    const uint8_t* wk = nullptr; // BF16 [1024, 2304]
    const uint8_t* wv = nullptr; // BF16 [1024, 2304]
    const uint8_t* wo = nullptr; // BF16 [2304, 3072]
    const uint8_t* gate_attn = nullptr; // BF16 [3072, 2304]
    const uint8_t* sink_proj = nullptr; // BF16 [24, 2304]
    const uint8_t* wr = nullptr;        // BF16 [384, 2304]

    std::vector<float> q_scale;   // F32 [3072]
    std::vector<float> rel_scale; // F32 [384]
    std::vector<float> rel_proj;  // F32 [16, 1024]

    // K/V shortconv
    const uint16_t* k_sconv_w = nullptr;      // sliding: [1024, 4]
    const uint16_t* v_sconv_w = nullptr;      // sliding: [1024, 4]
    const uint16_t* k_sconv_static = nullptr; // full: [4, 1024]
    const uint8_t* k_sconv_proj = nullptr;    // full: BF16 [32, 2304]
    const uint16_t* v_sconv_static = nullptr; // full: [4, 1024]
    const uint8_t* v_sconv_proj = nullptr;    // full: BF16 [32, 2304]

    // Post-attn / post-mlp
    const uint16_t* attn_sconv_w = nullptr; // BF16 [2304, 4]
    const uint16_t* mlp_norm = nullptr;     // BF16 [2304]
    const uint16_t* mlp_sconv_w = nullptr;  // BF16 [2304, 4]

    MoELayerWeights moe;

    // Loop controllers (only for 6 <= layer < 18)
    MessageGateWeights q_gate, k_gate, v_gate, mlp_gate;
};

using KvPage = std::shared_ptr<void>;

struct SlotCache {
    bool is_full = false;
    int len = 0; // total tokens seen so far
    // Sliding layers: rings of SLIDING_RING tokens, see k_at().
    std::vector<float> k; // [SLIDING_RING * KV_DIM]
    std::vector<float> v; // [SLIDING_RING * KV_DIM]
    // Full layers: pages of KV_PAGE tokens, keys first, then values. Copies of a SlotCache share them, so a page that has another owner
    // is duplicated before it is written. The CPU engine keeps floats; pages from the GPU hold half floats and only the backend reads them.
    std::vector<KvPage> pages;

    // Causal conv histories (lag 3, lag 2, lag 1)
    std::vector<float> k_hist;    // [KV_DIM * 3]
    std::vector<float> v_hist;    // [KV_DIM * 3]
    std::vector<float> attn_hist; // [HIDDEN_SIZE * 3]
    std::vector<float> mlp_hist;  // [HIDDEN_SIZE * 3]

    void init(bool full) {
        is_full = full;
        len = 0;
        pages.clear();
        if (!full) {
            k.assign(size_t(SLIDING_RING) * KV_DIM, 0.f);
            v.assign(size_t(SLIDING_RING) * KV_DIM, 0.f);
        }
        k_hist.assign(KV_DIM * 3, 0.f);
        v_hist.assign(KV_DIM * 3, 0.f);
        attn_hist.assign(HIDDEN_SIZE * 3, 0.f);
        mlp_hist.assign(HIDDEN_SIZE * 3, 0.f);
    }

    void reset() {
        len = 0;
        pages.clear();
        std::fill(k_hist.begin(), k_hist.end(), 0.f);
        std::fill(v_hist.begin(), v_hist.end(), 0.f);
        std::fill(attn_hist.begin(), attn_hist.end(), 0.f);
        std::fill(mlp_hist.begin(), mlp_hist.end(), 0.f);
    }

    // CPU engine: must come before writing tokens [begin, end).
    void prepare_write(int begin, int end) {
        if (!is_full) return;
        constexpr size_t FLOATS = size_t(2) * KV_PAGE * KV_DIM;
        for (size_t p = size_t(begin / KV_PAGE); p <= size_t((end - 1) / KV_PAGE); ++p) {
            require(p <= pages.size(), "Gap in the attention history");
            if (p < pages.size() && pages[p].use_count() == 1) continue;
            KvPage own(new float[FLOATS], [](void* f) { delete[] static_cast<float*>(f); });
            if (p == pages.size()) { pages.push_back(std::move(own)); continue; }
            std::memcpy(own.get(), pages[p].get(), FLOATS * sizeof(float));
            pages[p] = std::move(own);
        }
    }
    float* k_at(int pos) {
        return is_full ? static_cast<float*>(pages[size_t(pos / KV_PAGE)].get()) + size_t(pos % KV_PAGE) * KV_DIM
                       : k.data() + size_t(pos % SLIDING_RING) * KV_DIM;
    }
    float* v_at(int pos) {
        return is_full ? static_cast<float*>(pages[size_t(pos / KV_PAGE)].get()) + size_t(KV_PAGE + pos % KV_PAGE) * KV_DIM
                       : v.data() + size_t(pos % SLIDING_RING) * KV_DIM;
    }
};

struct InferenceState {
    int pos = 0;
    // Which copy of the caches is current when the model runs on the GPU. Both false: they are equal.
    bool host_newer = true, device_newer = false;
    std::array<SlotCache, TOTAL_CACHE_SLOTS> slots;

    // Pre-allocated single-token scratch buffers
    std::vector<float> x;
    std::vector<float> block_residual;
    std::vector<float> residual;
    std::vector<float> q_in, k_in, v_in;
    std::vector<float> norm_buf;
    std::vector<float> q, k_raw, k, v_raw, v;
    std::vector<float> rel_states;
    std::vector<float> rel_logits; // [NUM_HEADS * REL_EXTENT]
    std::vector<float> sinks;      // [NUM_HEADS]
    std::vector<float> attn_out;   // [Q_DIM]
    std::vector<float> attn_gate;  // [Q_DIM]
    std::vector<float> o_proj_out; // [HIDDEN_SIZE]
    std::vector<float> conv_out;   // [HIDDEN_SIZE]
    std::vector<float> moe_hidden; // [8 * 1152]
    std::vector<float> moe_out;    // [HIDDEN_SIZE]
    std::vector<float> dyn_w;      // [NUM_KV_HEADS * 4]
    std::vector<float> msg_cat;    // [2 * HIDDEN_SIZE]
    std::vector<float> msg_down;   // [GATE_RANK]
    std::vector<float> msg_forget; // [HIDDEN_SIZE]
    std::vector<float> msg_gain;   // [HIDDEN_SIZE]

    // Block states (max 6 blocks) and loop states
    std::vector<float> block_states;         // [6 * HIDDEN_SIZE]
    std::vector<float> normed_blocks;        // [7 * HIDDEN_SIZE]
    std::vector<float> pre_loop_hidden;      // [HIDDEN_SIZE]
    std::vector<float> pre_loop_blocks;      // [6 * HIDDEN_SIZE]
    std::vector<float> prev_hidden;          // [HIDDEN_SIZE]
    std::vector<float> prev_blocks;          // [6 * HIDDEN_SIZE]
    std::vector<float> messages;             // [4 * HIDDEN_SIZE]
    std::vector<float> logits;               // [UNPADDED_VOCAB]

    InferenceState() {
        for (int i = 0; i < TOTAL_CACHE_SLOTS; ++i) {
            int layer = i < NUM_LAYERS ? i : LOOP_START + ((i - NUM_LAYERS) % NUM_LOOP_LAYERS);
            slots[i].init((layer % 6) == 5);
        }
        x.resize(HIDDEN_SIZE);
        block_residual.resize(HIDDEN_SIZE);
        residual.resize(HIDDEN_SIZE);
        q_in.resize(HIDDEN_SIZE);
        k_in.resize(HIDDEN_SIZE);
        v_in.resize(HIDDEN_SIZE);
        norm_buf.resize(HIDDEN_SIZE);
        q.resize(Q_DIM);
        k_raw.resize(KV_DIM);
        k.resize(KV_DIM);
        v_raw.resize(KV_DIM);
        v.resize(KV_DIM);
        rel_states.resize(NUM_HEADS * D_REL);
        rel_logits.resize(NUM_HEADS * REL_EXTENT);
        sinks.resize(NUM_HEADS);
        attn_out.resize(Q_DIM);
        attn_gate.resize(Q_DIM);
        o_proj_out.resize(HIDDEN_SIZE);
        conv_out.resize(HIDDEN_SIZE);
        moe_hidden.resize(8 * 1152);
        moe_out.resize(HIDDEN_SIZE);
        dyn_w.resize(NUM_KV_HEADS * 4);
        msg_cat.resize(2 * HIDDEN_SIZE);
        msg_down.resize(GATE_RANK);
        msg_forget.resize(HIDDEN_SIZE);
        msg_gain.resize(HIDDEN_SIZE);
        block_states.resize(6 * HIDDEN_SIZE);
        normed_blocks.resize(7 * HIDDEN_SIZE);
        pre_loop_hidden.resize(HIDDEN_SIZE);
        pre_loop_blocks.resize(6 * HIDDEN_SIZE);
        prev_hidden.resize(HIDDEN_SIZE);
        prev_blocks.resize(6 * HIDDEN_SIZE);
        messages.resize(4 * HIDDEN_SIZE);
        logits.resize(UNPADDED_VOCAB);
    }

    void reset() {
        pos = 0;
        host_newer = true; device_newer = false;
        for (auto& s : slots) s.reset();
    }
};

struct VerifySnapshot {
    static constexpr int MAX_VERIFY_B = 8;
    struct SlotSave {
        std::vector<float> pre_k_hist;
        std::vector<float> pre_v_hist;
        std::vector<float> pre_attn_hist;
        std::vector<float> pre_mlp_hist;
        std::vector<float> raw_k;
        std::vector<float> raw_v;
        std::vector<float> raw_attn;
        std::vector<float> raw_mlp;
    };
    int B = 0;
    std::vector<SlotSave> slots;

    void prepare(const InferenceState& st, int batch_b) {
        B = batch_b;
        if (slots.empty()) {
            slots.resize(TOTAL_CACHE_SLOTS);
            for (auto& s : slots) {
                s.pre_k_hist.resize(KV_DIM * 3);
                s.pre_v_hist.resize(KV_DIM * 3);
                s.pre_attn_hist.resize(HIDDEN_SIZE * 3);
                s.pre_mlp_hist.resize(HIDDEN_SIZE * 3);
                s.raw_k.resize(size_t(MAX_VERIFY_B) * KV_DIM);
                s.raw_v.resize(size_t(MAX_VERIFY_B) * KV_DIM);
                s.raw_attn.resize(size_t(MAX_VERIFY_B) * HIDDEN_SIZE);
                s.raw_mlp.resize(size_t(MAX_VERIFY_B) * HIDDEN_SIZE);
            }
        }
        for (int i = 0; i < TOTAL_CACHE_SLOTS; ++i) {
            const auto& src = st.slots[i];
            auto& dst = slots[i];
            std::memcpy(dst.pre_k_hist.data(), src.k_hist.data(), KV_DIM * 3 * sizeof(float));
            std::memcpy(dst.pre_v_hist.data(), src.v_hist.data(), KV_DIM * 3 * sizeof(float));
            std::memcpy(dst.pre_attn_hist.data(), src.attn_hist.data(), HIDDEN_SIZE * 3 * sizeof(float));
            std::memcpy(dst.pre_mlp_hist.data(), src.mlp_hist.data(), HIDDEN_SIZE * 3 * sizeof(float));
        }
    }
};

class InklingModel {
    Checkpoint ckpt_;
    const uint16_t* embed_w_ = nullptr;
    const uint16_t* embed_norm_w_ = nullptr;
    const uint16_t* final_norm_w_ = nullptr;
    const uint8_t* unembed_w_ = nullptr;
    const float* final_res_q_ = nullptr;
    std::array<std::array<float, 4 * HIDDEN_SIZE>, NUM_LOOP_LAYERS> msg_queries_{};
    std::array<LayerWeights, NUM_LAYERS> layers_{};
    VisionModel vision_;
#ifdef INKLING_CUDA
    std::unique_ptr<gpu::Backend> gpu_;
    mutable const InferenceState* gpu_state_ = nullptr; // the state whose caches are on the card

    void init_gpu(ThreadPool& pool) {
        gpu::ModelDesc md;
        for (int L = 0; L < NUM_LAYERS; ++L) {
            const auto& lw = layers_[L];
            auto& d = md.layers[L];
            d.full = lw.is_full; d.boundary = lw.is_block_boundary; d.loop = lw.is_loop; d.nvfp4 = lw.moe.nvfp4;
            d.attn_res_q = lw.attn_res_q; d.mlp_res_q = lw.mlp_res_q;
            d.q_norm = lw.is_full ? lw.q_input_norm : lw.attn_norm;
            d.k_norm = lw.is_full ? lw.k_input_norm : lw.attn_norm;
            d.v_norm = lw.is_full ? lw.v_input_norm : lw.attn_norm;
            d.wq = lw.wq; d.wk = lw.wk; d.wv = lw.wv; d.wo = lw.wo; d.gate_attn = lw.gate_attn; d.sink = lw.sink_proj; d.wr = lw.wr;
            d.q_scale = lw.q_scale.data(); d.rel_scale = lw.rel_scale.data(); d.rel_proj = lw.rel_proj.data();
            d.k_conv = lw.is_full ? lw.k_sconv_static : lw.k_sconv_w;
            d.v_conv = lw.is_full ? lw.v_sconv_static : lw.v_sconv_w;
            d.k_conv_proj = lw.k_sconv_proj; d.v_conv_proj = lw.v_sconv_proj;
            d.attn_conv = lw.attn_sconv_w; d.mlp_norm = lw.mlp_norm; d.mlp_conv = lw.mlp_sconv_w;
            d.router = lw.moe.router_w; d.router_bias = lw.moe.router_bias;
            d.w13 = lw.moe.w13_data; d.w13_scales = lw.moe.w13_scales; d.w2 = lw.moe.w2_data; d.w2_scales = lw.moe.w2_scales;
            if (d.nvfp4) {
                for (int e = 0; e < 128; ++e) {
                    d.w13_global[e] = lw.moe.w13_amax[e] * lw.moe.w13_inv_den;
                    d.w2_global[e] = lw.moe.w2_amax[e] * lw.moe.w2_inv_den;
                }
            }
            const MessageGateWeights* g[4] = {&lw.q_gate, &lw.k_gate, &lw.v_gate, &lw.mlp_gate};
            for (int i = 0; i < 4; ++i) d.gates[i] = {g[i]->down, g[i]->forget, g[i]->gain};
        }
        md.final_norm = final_norm_w_; md.unembed = unembed_w_; md.final_res_q = final_res_q_;
        for (int i = 0; i < NUM_LOOP_LAYERS; ++i) md.msg_queries[i] = msg_queries_[i].data();
        gpu::Options opt;
        opt.ctx = gpu_config.ctx; opt.chunk = gpu_config.chunk; opt.reserve_mb = gpu_config.reserve_mb;
opt.host_experts = gpu_config.host_experts; opt.host_head = gpu_config.host_head; opt.half_window = gpu_config.half_window;
        opt.host_tokens = gpu_config.host_tokens; opt.host_share = gpu_config.host_share; opt.pin_experts = gpu_config.pin_experts;
        gpu::Host host;
        host.parallel = [&pool](int n, const std::function<void(int, int)>& fn) { pool.parallel_for(0, n, fn); };
#ifdef INKLING_HOST_EXPERTS
        host.experts = [&pool](const gpu::HostJob* jobs, int n) { host::run_experts(jobs, n, pool); };
        host.batches = [&pool](const gpu::HostBatch* jobs, int n) { host::run_batches(jobs, n, pool); };
        host.threads = pool.size();
        const uint16_t* head = reinterpret_cast<const uint16_t*>(unembed_w_);
        host.head = [&pool, head](const float* x, int n, float* logits) { host::run_head(head, x, n, logits, UNPADDED_VOCAB, pool); };
#endif
        gpu_ = gpu::Backend::create(md, opt, std::move(host));
    }

    void to_card(InferenceState& st) const {
        if (!st.host_newer && gpu_state_ == &st) return;
        require(!st.device_newer, "The GPU holds another state");
        if (st.pos == 0) gpu_->reset(); else copy_slots(false, st);
        gpu_state_ = &st;
        st.host_newer = false;
    }

    void copy_slots(bool to_host, InferenceState& st) const {
        for (int i = 0; i < TOTAL_CACHE_SLOTS; ++i) {
            auto& s = st.slots[i];
            if (to_host) s.len = st.pos;
            gpu_->copy_slot(to_host, i, s.len, s.k.data(), s.v.data(), SLIDING_RING, s.pages, s.k_hist.data(), s.v_hist.data(), s.attn_hist.data(), s.mlp_hist.data());
        }
    }

    void forward_gpu(const float* x, int n, int pos, InferenceState& st, bool compute_logits, float* out_features) const {
        require(out_features == nullptr, "MTP is not available on the GPU");
        to_card(st);
        for (int done = 0; done < n;) {
            const int b = std::min(gpu_->chunk(), n - done);
            gpu_->forward(x + size_t(done) * HIDDEN_SIZE, b, pos + done, compute_logits && done + b == n ? st.logits.data() : nullptr);
            done += b;
            st.device_newer = true;
            st.pos = pos + done;
        }
    }
#endif

    static std::vector<float> bf16_to_f32(const TensorView& tv) {
        size_t n = tv.bytes / 2;
        std::vector<float> out(n);
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < n; ++i) out[i] = bf16(src[i]);
        return out;
    }

    static const float* f32_ptr(const Checkpoint& c, const std::string& name) {
        const auto& tv = get_tensor(c, name);
        require(tv.dtype == "F32", "Expected F32 tensor: " + name);
        return reinterpret_cast<const float*>(tv.data);
    }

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

    // BlockAttentionResidual / MessageAttentionResidual:
    // Stacks [blocks (B), partial (1)], applies unweighted RMSNorm, attends with `queries` (num_q x 2304).
    static void attn_res(const float* blocks, int num_blocks, const float* partial,
                         const float* queries, int num_q, float* normed_buf, float* out) {
        const int total = num_blocks + 1;
        for (int b = 0; b < num_blocks; ++b) {
            rms_norm(blocks + b * HIDDEN_SIZE, nullptr, normed_buf + b * HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);
        }
        rms_norm(partial, nullptr, normed_buf + num_blocks * HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);

        const float inv_sqrt_d = 1.0f / 48.0f; // 1 / sqrt(2304)
        for (int qi = 0; qi < num_q; ++qi) {
            const float* qv = queries + qi * HIDDEN_SIZE;
            float scores[8]{};
            float max_s = -1e30f;
            for (int b = 0; b < total; ++b) {
                const float* kv = normed_buf + b * HIDDEN_SIZE;
                float32x4_t acc0 = vdupq_n_f32(0.f), acc1 = vdupq_n_f32(0.f);
                for (int i = 0; i < HIDDEN_SIZE; i += 8) {
                    acc0 = vmlaq_f32(acc0, vld1q_f32(qv + i), vld1q_f32(kv + i));
                    acc1 = vmlaq_f32(acc1, vld1q_f32(qv + i + 4), vld1q_f32(kv + i + 4));
                }
                scores[b] = vaddvq_f32(vaddq_f32(acc0, acc1)) * inv_sqrt_d;
                if (scores[b] > max_s) max_s = scores[b];
            }
            float sum_exp = 0.f;
            for (int b = 0; b < total; ++b) {
                scores[b] = std::exp(scores[b] - max_s);
                sum_exp += scores[b];
            }
            const float inv_sum = 1.0f / sum_exp;
            float* dst = out + qi * HIDDEN_SIZE;
            std::fill(dst, dst + HIDDEN_SIZE, 0.f);
            for (int b = 0; b < total; ++b) {
                const float w = scores[b] * inv_sum;
                const float32x4_t wv = vdupq_n_f32(w);
                const float* vv = normed_buf + b * HIDDEN_SIZE;
                for (int i = 0; i < HIDDEN_SIZE; i += 4) {
                    vst1q_f32(dst + i, vmlaq_f32(vld1q_f32(dst + i), vld1q_f32(vv + i), wv));
                }
            }
        }
    }

    static void apply_message_gate(const MessageGateWeights& gw, const float* h, const float* m,
                                   float* out, InferenceState& st, ThreadPool& pool) {
        rms_norm(h, nullptr, st.msg_cat.data(), HIDDEN_SIZE, RMS_EPS);
        rms_norm(m, nullptr, st.msg_cat.data() + HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);
        dense_bf16(gw.down, st.msg_cat.data(), st.msg_down.data(), GATE_RANK, 2 * HIDDEN_SIZE, pool);
        alignas(16) bfloat16_t down_bf[GATE_RANK];
        convert_f32_to_bf16(st.msg_down.data(), down_bf, GATE_RANK);
        const bfloat16_t* wf_bf = reinterpret_cast<const bfloat16_t*>(gw.forget);
        const bfloat16_t* wg_bf = reinterpret_cast<const bfloat16_t*>(gw.gain);
        pool.parallel_for(0, HIDDEN_SIZE / 4, [&](int g_beg, int g_end) {
            for (int grp = g_beg; grp < g_end; ++grp) {
                const int row = grp * 4;
                auto dot4 = [&](const bfloat16_t* w_base, float* dst4) {
                    const bfloat16_t* w0 = w_base + size_t(row) * GATE_RANK;
                    const bfloat16_t* w1 = w0 + GATE_RANK;
                    const bfloat16_t* w2 = w1 + GATE_RANK;
                    const bfloat16_t* w3 = w2 + GATE_RANK;
                    float32x4_t s0a = vdupq_n_f32(0), s0b = vdupq_n_f32(0);
                    float32x4_t s1a = vdupq_n_f32(0), s1b = vdupq_n_f32(0);
                    float32x4_t s2a = vdupq_n_f32(0), s2b = vdupq_n_f32(0);
                    float32x4_t s3a = vdupq_n_f32(0), s3b = vdupq_n_f32(0);
                    for (int col = 0; col < GATE_RANK; col += 16) {
                        bfloat16x8_t xa = vld1q_bf16(down_bf + col);
                        bfloat16x8_t xbb = vld1q_bf16(down_bf + col + 8);
                        s0a = vbfdotq_f32(s0a, xa,  vld1q_bf16(w0 + col));
                        s0b = vbfdotq_f32(s0b, xbb, vld1q_bf16(w0 + col + 8));
                        s1a = vbfdotq_f32(s1a, xa,  vld1q_bf16(w1 + col));
                        s1b = vbfdotq_f32(s1b, xbb, vld1q_bf16(w1 + col + 8));
                        s2a = vbfdotq_f32(s2a, xa,  vld1q_bf16(w2 + col));
                        s2b = vbfdotq_f32(s2b, xbb, vld1q_bf16(w2 + col + 8));
                        s3a = vbfdotq_f32(s3a, xa,  vld1q_bf16(w3 + col));
                        s3b = vbfdotq_f32(s3b, xbb, vld1q_bf16(w3 + col + 8));
                    }
                    dst4[0] = vaddvq_f32(vaddq_f32(s0a, s0b));
                    dst4[1] = vaddvq_f32(vaddq_f32(s1a, s1b));
                    dst4[2] = vaddvq_f32(vaddq_f32(s2a, s2b));
                    dst4[3] = vaddvq_f32(vaddq_f32(s3a, s3b));
                };
                float f4[4], g4[4];
                dot4(wf_bf, f4);
                dot4(wg_bf, g4);
                for (int r = 0; r < 4; ++r) {
                    const int i = row + r;
                    out[i] = (1.0f - std::tanh(f4[r])) * h[i] + std::tanh(g4[r]) * m[i];
                }
            }
        });
    }

    void run_layer(int layer_idx, int cache_slot, int pos, const float* messages,
                   int& num_blocks, InferenceState& st, ThreadPool& pool) const {
        INKLING_PROFILE_SCOPE;
        INKLING_SECTION(0);
        const auto& lw = layers_[layer_idx];
        SlotCache& cache = st.slots[cache_slot];
        std::copy(st.x.begin(), st.x.end(), st.block_residual.begin());

        // 1. Attention input residual + norm + message gates
        float* h_attn = st.q_in.data();
        if (!lw.is_full) {
            if (lw.attn_res_q) {
                attn_res(st.block_states.data(), num_blocks, st.x.data(), lw.attn_res_q, 1,
                         st.normed_blocks.data(), st.residual.data());
                h_attn = st.residual.data();
            } else {
                std::copy(st.x.begin(), st.x.end(), st.residual.begin());
                h_attn = st.residual.data();
            }
            if (messages) {
                apply_message_gate(lw.q_gate, h_attn, messages + 0 * HIDDEN_SIZE, st.norm_buf.data(), st, pool);
                rms_norm(st.norm_buf.data(), lw.attn_norm, st.q_in.data(), HIDDEN_SIZE, RMS_EPS);
                apply_message_gate(lw.k_gate, h_attn, messages + 1 * HIDDEN_SIZE, st.norm_buf.data(), st, pool);
                rms_norm(st.norm_buf.data(), lw.attn_norm, st.k_in.data(), HIDDEN_SIZE, RMS_EPS);
                apply_message_gate(lw.v_gate, h_attn, messages + 2 * HIDDEN_SIZE, st.norm_buf.data(), st, pool);
                rms_norm(st.norm_buf.data(), lw.attn_norm, st.v_in.data(), HIDDEN_SIZE, RMS_EPS);
            } else {
                rms_norm(h_attn, lw.attn_norm, st.q_in.data(), HIDDEN_SIZE, RMS_EPS);
                std::copy(st.q_in.begin(), st.q_in.end(), st.k_in.begin());
                std::copy(st.q_in.begin(), st.q_in.end(), st.v_in.begin());
            }
        } else {
            // Full attention: 3 queries in attn_res_q
            float qkv_res[3 * HIDDEN_SIZE];
            if (lw.attn_res_q) {
                attn_res(st.block_states.data(), num_blocks, st.x.data(), lw.attn_res_q, 3,
                         st.normed_blocks.data(), qkv_res);
            } else {
                std::copy(st.x.begin(), st.x.end(), qkv_res);
                std::copy(st.x.begin(), st.x.end(), qkv_res + HIDDEN_SIZE);
                std::copy(st.x.begin(), st.x.end(), qkv_res + 2 * HIDDEN_SIZE);
            }
            if (messages) {
                apply_message_gate(lw.q_gate, qkv_res + 0 * HIDDEN_SIZE, messages + 0 * HIDDEN_SIZE, st.norm_buf.data(), st, pool);
                rms_norm(st.norm_buf.data(), lw.q_input_norm, st.q_in.data(), HIDDEN_SIZE, RMS_EPS);
                apply_message_gate(lw.k_gate, qkv_res + 1 * HIDDEN_SIZE, messages + 1 * HIDDEN_SIZE, st.norm_buf.data(), st, pool);
                rms_norm(st.norm_buf.data(), lw.k_input_norm, st.k_in.data(), HIDDEN_SIZE, RMS_EPS);
                apply_message_gate(lw.v_gate, qkv_res + 2 * HIDDEN_SIZE, messages + 2 * HIDDEN_SIZE, st.norm_buf.data(), st, pool);
                rms_norm(st.norm_buf.data(), lw.v_input_norm, st.v_in.data(), HIDDEN_SIZE, RMS_EPS);
            } else {
                rms_norm(qkv_res + 0 * HIDDEN_SIZE, lw.q_input_norm, st.q_in.data(), HIDDEN_SIZE, RMS_EPS);
                rms_norm(qkv_res + 1 * HIDDEN_SIZE, lw.k_input_norm, st.k_in.data(), HIDDEN_SIZE, RMS_EPS);
                rms_norm(qkv_res + 2 * HIDDEN_SIZE, lw.v_input_norm, st.v_in.data(), HIDDEN_SIZE, RMS_EPS);
            }
        }

        INKLING_SECTION(1);
        // 2. Q, K, V, Rel, Sink, Gate projections
        // Fuse Q, Gate, Rel, Sink (all share st.q_in) into one parallel_for!
        {
            alignas(16) bfloat16_t q_in_bf[HIDDEN_SIZE];
            convert_f32_to_bf16(st.q_in.data(), q_in_bf, HIDDEN_SIZE);
            constexpr int G_Q = Q_DIM / 4;                  // 768
            constexpr int G_GATE = Q_DIM / 4;               // 768
            constexpr int G_REL = (NUM_HEADS * D_REL) / 4;  // 96
            constexpr int G_SINK = NUM_HEADS / 4;           // 6
            constexpr int G_TOTAL = G_Q + G_GATE + G_REL + G_SINK;
            pool.parallel_for(0, G_TOTAL, [&](int g_beg, int g_end) {
                auto run_range = [&](int lo, int hi, int offset, const uint8_t* w, float* dst) {
                    int s = std::max(g_beg, lo), e = std::min(g_end, hi);
                    if (s < e) dense_bf16_preconverted(w, q_in_bf, st.q_in.data(), dst, (s - offset) * 4, (e - offset) * 4, HIDDEN_SIZE);
                };
                run_range(0, G_Q, 0, lw.wq, st.q.data());
                run_range(G_Q, G_Q + G_GATE, G_Q, lw.gate_attn, st.attn_gate.data());
                run_range(G_Q + G_GATE, G_Q + G_GATE + G_REL, G_Q + G_GATE, lw.wr, st.rel_states.data());
                run_range(G_Q + G_GATE + G_REL, G_TOTAL, G_Q + G_GATE + G_REL, lw.sink_proj, st.sinks.data());
            });
        }
        INKLING_CALL("k_projection", dense_bf16(lw.wk, st.k_in.data(), st.k_raw.data(), KV_DIM, HIDDEN_SIZE, pool));
        INKLING_CALL("v_projection", dense_bf16(lw.wv, st.v_in.data(), st.v_raw.data(), KV_DIM, HIDDEN_SIZE, pool));

        const float log_tau = lw.is_full
            ? (1.0f + LOG_ALPHA * std::log(std::max(1.0f, float(pos + 1) / LOG_N_FLOOR)))
            : 1.0f;

        INKLING_SECTION(2);
        // Q norm: scale * L2 clip * log_scale
        for (int i = 0; i < Q_DIM; ++i) st.q[i] *= lw.q_scale[i];
        for (int h = 0; h < NUM_HEADS; ++h) {
            l2_clip_head(st.q.data() + h * HEAD_DIM, HEAD_DIM, QK_L2_CLIP);
            if (lw.is_full && log_tau != 1.0f) {
                float* qh = st.q.data() + h * HEAD_DIM;
                for (int d = 0; d < HEAD_DIM; ++d) qh[d] *= log_tau;
            }
        }

        // Rel norm & proj -> rel_logits [NUM_HEADS, REL_EXTENT]
        for (int i = 0; i < NUM_HEADS * D_REL; ++i) st.rel_states[i] *= lw.rel_scale[i];
        for (int h = 0; h < NUM_HEADS; ++h) {
            float* rh = st.rel_states.data() + h * D_REL;
            l2_clip_head(rh, D_REL, REL_L2_CLIP);
            if (lw.is_full && log_tau != 1.0f) {
                for (int d = 0; d < D_REL; ++d) rh[d] *= log_tau;
            }
        }
        // rel_logits[h, j] = sum_d rel_states[h, d] * rel_proj[d, j]
        pool.parallel_for(0, NUM_HEADS, [&](int h_beg, int h_end) {
            for (int h = h_beg; h < h_end; ++h) {
                const float* rh = st.rel_states.data() + h * D_REL;
                float* dst = st.rel_logits.data() + h * REL_EXTENT;
                std::fill(dst, dst + REL_EXTENT, 0.f);
                for (int d = 0; d < D_REL; ++d) {
                    const float32x4_t rv = vdupq_n_f32(rh[d]);
                    const float* pw = lw.rel_proj.data() + d * REL_EXTENT;
                    for (int j = 0; j < REL_EXTENT; j += 4) {
                        vst1q_f32(dst + j, vmlaq_f32(vld1q_f32(dst + j), vld1q_f32(pw + j), rv));
                    }
                }
            }
        });

        // K/V sconv
        if (!lw.is_full) {
            shortconv4_bf16(st.k_raw.data(), lw.k_sconv_w, cache.k_hist.data(), st.k.data(), KV_DIM);
            shortconv4_bf16(st.v_raw.data(), lw.v_sconv_w, cache.v_hist.data(), st.v.data(), KV_DIM);
        } else {
            INKLING_CALL("k_conv_projection", dense_bf16(lw.k_sconv_proj, st.k_in.data(), st.dyn_w.data(), NUM_KV_HEADS * 4, HIDDEN_SIZE, pool));
            dynamic_shortconv4_bf16(st.k_raw.data(), lw.k_sconv_static, st.dyn_w.data(), cache.k_hist.data(), st.k.data(), NUM_KV_HEADS, HEAD_DIM);
            INKLING_CALL("v_conv_projection", dense_bf16(lw.v_sconv_proj, st.v_in.data(), st.dyn_w.data(), NUM_KV_HEADS * 4, HIDDEN_SIZE, pool));
            dynamic_shortconv4_bf16(st.v_raw.data(), lw.v_sconv_static, st.dyn_w.data(), cache.v_hist.data(), st.v.data(), NUM_KV_HEADS, HEAD_DIM);
        }

        // K L2 clip, V unweighted RMSNorm
        for (int kh = 0; kh < NUM_KV_HEADS; ++kh) {
            l2_clip_head(st.k.data() + kh * HEAD_DIM, HEAD_DIM, QK_L2_CLIP);
            rms_norm(st.v.data() + kh * HEAD_DIM, nullptr, st.v.data() + kh * HEAD_DIM, HEAD_DIM, RMS_EPS);
        }

        // Store K, V into cache
        cache.prepare_write(pos, pos + 1);
        std::memcpy(cache.k_at(pos), st.k.data(), KV_DIM * sizeof(float));
        std::memcpy(cache.v_at(pos), st.v.data(), KV_DIM * sizeof(float));
        cache.len = pos + 1;

        INKLING_SECTION(3);
        // 3. Attention (parallelized across 8 KV head groups, online softmax with sink)
        const int kv_start = lw.is_full ? 0 : std::max(0, pos - SLIDING_WINDOW + 1);
        const int kv_end = pos + 1;
        const float q_scale_factor = 1.0f / std::sqrt(float(HEAD_DIM));

        pool.parallel_for(0, NUM_KV_HEADS, [&](int kh_beg, int kh_end) {
            for (int kh = kh_beg; kh < kh_end; ++kh) {
                for (int g = 0; g < KV_GROUPS; ++g) {
                    const int h = kh * KV_GROUPS + g;
                    const float* qh = st.q.data() + h * HEAD_DIM;
                    const float* rel_h = st.rel_logits.data() + h * REL_EXTENT;
                    float* out_h = st.attn_out.data() + h * HEAD_DIM;
                    std::fill(out_h, out_h + HEAD_DIM, 0.f);

                    float m = st.sinks[h]; // sink participates in softmax max and sum!
                    float l = 1.0f;        // exp(sink - sink) = 1.0

                    for (int t = kv_start; t < kv_end; ++t) {
                        const float* kt = cache.k_at(t) + kh * HEAD_DIM;
                        const float* vt = cache.v_at(t) + kh * HEAD_DIM;

                        float32x4_t acc0 = vdupq_n_f32(0.f), acc1 = vdupq_n_f32(0.f);
                        for (int d = 0; d < HEAD_DIM; d += 8) {
                            acc0 = vmlaq_f32(acc0, vld1q_f32(qh + d), vld1q_f32(kt + d));
                            acc1 = vmlaq_f32(acc1, vld1q_f32(qh + d + 4), vld1q_f32(kt + d + 4));
                        }
                        float score = vaddvq_f32(vaddq_f32(acc0, acc1)) * q_scale_factor;
                        const int dist = pos - t;
                        if (dist >= 0 && dist < REL_EXTENT) score += rel_h[dist];

                        if (score > m) {
                            float alpha = std::exp(m - score);
                            l = l * alpha + 1.0f;
                            float32x4_t av = vdupq_n_f32(alpha);
                            for (int d = 0; d < HEAD_DIM; d += 4) {
                                vst1q_f32(out_h + d, vmlaq_f32(vld1q_f32(vt + d), vld1q_f32(out_h + d), av));
                            }
                            m = score;
                        } else {
                            float p = std::exp(score - m);
                            l += p;
                            float32x4_t pv = vdupq_n_f32(p);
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

        INKLING_SECTION(4);
        // 4. Gated O projection + post_attention_convolution
        for (int i = 0; i < Q_DIM; ++i) {
            float g = 1.0f / (1.0f + std::exp(-st.attn_gate[i]));
            st.attn_out[i] *= g;
        }
        INKLING_CALL("output_projection", dense_bf16(lw.wo, st.attn_out.data(), st.o_proj_out.data(), HIDDEN_SIZE, Q_DIM, pool));
        shortconv4_bf16(st.o_proj_out.data(), lw.attn_sconv_w, cache.attn_hist.data(), st.conv_out.data(), HIDDEN_SIZE);

        // 5. Block boundary / residual
        if (lw.is_block_boundary) {
            std::copy(st.conv_out.begin(), st.conv_out.end(), st.residual.begin());
            std::memcpy(st.block_states.data() + num_blocks * HIDDEN_SIZE, st.block_residual.data(), HIDDEN_SIZE * sizeof(float));
            num_blocks++;
        } else {
            for (int i = 0; i < HIDDEN_SIZE; ++i) st.residual[i] = st.block_residual[i] + st.conv_out[i];
        }

        INKLING_SECTION(5);
        // 6. MLP input residual + message gate + layernorm + MoE + post_mlp_convolution
        attn_res(st.block_states.data(), num_blocks, st.residual.data(), lw.mlp_res_q, 1,
                 st.normed_blocks.data(), st.q_in.data());
        if (messages) {
            apply_message_gate(lw.mlp_gate, st.q_in.data(), messages + 3 * HIDDEN_SIZE, st.norm_buf.data(), st, pool);
            rms_norm(st.norm_buf.data(), lw.mlp_norm, st.q_in.data(), HIDDEN_SIZE, RMS_EPS);
        } else {
            rms_norm(st.q_in.data(), lw.mlp_norm, st.q_in.data(), HIDDEN_SIZE, RMS_EPS);
        }
        INKLING_SECTION(6);
        INKLING_CALL("moe", moe_forward_fast(lw.moe, st.q_in.data(), st.moe_out.data(), st.moe_hidden.data(), pool));
        shortconv4_bf16(st.moe_out.data(), lw.mlp_sconv_w, cache.mlp_hist.data(), st.conv_out.data(), HIDDEN_SIZE);

        for (int i = 0; i < HIDDEN_SIZE; ++i) st.x[i] = st.residual[i] + st.conv_out[i];
    }

public:
    // With a pool (which must outlive the model) and gpu_config.enabled, the text model runs on the GPU.
    explicit InklingModel(const std::filesystem::path& checkpoint_path, [[maybe_unused]] ThreadPool* gpu_pool = nullptr)
        : ckpt_(checkpoint_path, LoadFilter::All) {
        vision_.init(ckpt_);
        embed_w_ = bf16_ptr(ckpt_, "model.llm.embed.weight");
        embed_norm_w_ = bf16_ptr(ckpt_, "model.llm.embed_norm.weight");
        final_norm_w_ = bf16_ptr(ckpt_, "model.llm.norm.weight");
        unembed_w_ = bf16_bytes(ckpt_, "model.llm.unembed.weight");
        final_res_q_ = f32_ptr(ckpt_, "model.llm.attn_res.output_query");

        const float* q_mlp_q = f32_ptr(ckpt_, "model.llm.middle_cycle_cross_pass_queries");
        const float* kv_q = f32_ptr(ckpt_, "model.llm.middle_cycle_cross_pass_kv_queries");
        for (int i = 0; i < NUM_LOOP_LAYERS; ++i) {
            float* dst = msg_queries_[i].data();
            std::memcpy(dst + 0 * HIDDEN_SIZE, q_mlp_q + (2 * i + 0) * HIDDEN_SIZE, HIDDEN_SIZE * sizeof(float));
            std::memcpy(dst + 1 * HIDDEN_SIZE, kv_q + (2 * i + 0) * HIDDEN_SIZE, HIDDEN_SIZE * sizeof(float));
            std::memcpy(dst + 2 * HIDDEN_SIZE, kv_q + (2 * i + 1) * HIDDEN_SIZE, HIDDEN_SIZE * sizeof(float));
            std::memcpy(dst + 3 * HIDDEN_SIZE, q_mlp_q + (2 * i + 1) * HIDDEN_SIZE, HIDDEN_SIZE * sizeof(float));
        }

        for (int L = 0; L < NUM_LAYERS; ++L) {
            auto& lw = layers_[L];
            lw.is_full = (L % 6) == 5;
            lw.is_block_boundary = (L % 6) == 0;
            lw.is_loop = (L >= LOOP_START && L < LOOP_END);

            if (L > 0) lw.attn_res_q = f32_ptr(ckpt_, "model.llm.attn_res.attn_queries." + std::to_string(L - 1));
            lw.mlp_res_q = f32_ptr(ckpt_, "model.llm.attn_res.mlp_queries." + std::to_string(L));

            const std::string p = "model.llm.layers." + std::to_string(L) + ".";
            if (!lw.is_full) {
                lw.attn_norm = bf16_ptr(ckpt_, p + "attn_norm.weight");
                lw.k_sconv_w = bf16_ptr(ckpt_, p + "attn.k_sconv.weight");
                lw.v_sconv_w = bf16_ptr(ckpt_, p + "attn.v_sconv.weight");
            } else {
                lw.q_input_norm = bf16_ptr(ckpt_, p + "q_input_norm.weight");
                lw.k_input_norm = bf16_ptr(ckpt_, p + "k_input_norm.weight");
                lw.v_input_norm = bf16_ptr(ckpt_, p + "v_input_norm.weight");
                lw.k_sconv_static = bf16_ptr(ckpt_, p + "attn.k_sconv.static_w");
                lw.k_sconv_proj = bf16_bytes(ckpt_, p + "attn.k_sconv.weight_proj");
                lw.v_sconv_static = bf16_ptr(ckpt_, p + "attn.v_sconv.static_w");
                lw.v_sconv_proj = bf16_bytes(ckpt_, p + "attn.v_sconv.weight_proj");
            }

            lw.wq = bf16_bytes(ckpt_, p + "attn.wq_du.weight");
            lw.wk = bf16_bytes(ckpt_, p + "attn.wk_dv.weight");
            lw.wv = bf16_bytes(ckpt_, p + "attn.wv_dv.weight");
            lw.wo = bf16_bytes(ckpt_, p + "attn.wo_ud.weight");
            lw.gate_attn = bf16_bytes(ckpt_, p + "attn.gate_attn.weight");
            lw.sink_proj = bf16_bytes(ckpt_, p + "attn.attn_sink_proj.weight");
            lw.wr = bf16_bytes(ckpt_, p + "attn.wr_du.weight");

            lw.q_scale = bf16_to_f32(get_tensor(ckpt_, p + "attn.q_l2_clip.scale"));
            lw.rel_scale = bf16_to_f32(get_tensor(ckpt_, p + "attn.rel_l2_clip.scale"));
            lw.rel_proj = bf16_to_f32(get_tensor(ckpt_, p + "attn.rel_logits_proj.proj"));

            lw.attn_sconv_w = bf16_ptr(ckpt_, p + "attn_sconv.weight");
            lw.mlp_norm = bf16_ptr(ckpt_, p + "mlp_norm.weight");
            lw.mlp_sconv_w = bf16_ptr(ckpt_, p + "mlp_sconv.weight");
            lw.moe.init(ckpt_, L);

            if (lw.is_loop) {
                auto load_ctrl = [&](const char* kind, MessageGateWeights& mg) {
                    mg.down = bf16_bytes(ckpt_, p + "controllers." + kind + ".down_weight");
                    mg.forget = bf16_bytes(ckpt_, p + "controllers." + kind + ".forget_weight");
                    mg.gain = bf16_bytes(ckpt_, p + "controllers." + kind + ".gain_weight");
                };
                load_ctrl("attn", lw.q_gate);
                load_ctrl("k", lw.k_gate);
                load_ctrl("v", lw.v_gate);
                load_ctrl("mlp", lw.mlp_gate);
            }
        }
#ifdef INKLING_CUDA
        if (gpu_pool && gpu_config.enabled) init_gpu(*gpu_pool);
#endif
    }

#ifdef INKLING_CUDA
    bool on_gpu() const { return gpu_ != nullptr; }
    int gpu_chunk() const { return gpu_->chunk(); }
    bool half_window() const { return gpu_ && gpu_->half_window(); }
    KvPage new_page() const {
        return gpu_ ? gpu_->new_page() : KvPage(new float[size_t(2) * KV_PAGE * KV_DIM], [](void* f) { delete[] static_cast<float*>(f); });
    }
    size_t page_bytes() const { return size_t(2) * KV_PAGE * KV_DIM * (gpu_ ? 2 : 4); }

    // Speculative decoding: runs n <= gpu::MAX_DRAFT tokens and gives the scores after each of them, [n, UNPADDED_VOCAB].
    void forward_draft(const int* ids, int n, InferenceState& st, std::vector<float>& logits) const {
        std::vector<float> x(size_t(n) * HIDDEN_SIZE), raw(HIDDEN_SIZE);
        for (int t = 0; t < n; ++t) {
            require(ids[t] >= 0 && ids[t] < 201024, "Token ID out of range");
            const uint16_t* row = embed_w_ + size_t(ids[t]) * HIDDEN_SIZE;
            for (int i = 0; i < HIDDEN_SIZE; ++i) raw[size_t(i)] = bf16(row[i]);
            rms_norm(raw.data(), embed_norm_w_, x.data() + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);
        }
        logits.resize(size_t(n) * UNPADDED_VOCAB);
        to_card(st);
        gpu_->forward(x.data(), n, st.pos, logits.data(), true);
        st.device_newer = true;
        st.pos += n;
    }
    // Directly after forward_draft: keeps only the tokens before position len.
    void rewind(InferenceState& st, int len) const { gpu_->rewind(len); st.pos = len; }
    bool attach_mtp(const gpu::MtpDesc& d) const { return gpu_ && gpu_->attach_mtp(d); }
    bool has_mtp() const { return gpu_ && gpu_->has_mtp(); }
    void mtp_reset() const { if (gpu_) gpu_->mtp_reset(); }
    void mtp_commit(int start_pos, int count) const { if (gpu_) gpu_->mtp_commit(start_pos, count); }
    void mtp_draft(int anchor_tok, int anchor_pos, int k_spec, int* out_ids) const {
        std::vector<float> raw(HIDDEN_SIZE), emb(HIDDEN_SIZE);
        const uint16_t* row = embed_w_ + size_t(anchor_tok) * HIDDEN_SIZE;
        for (int i = 0; i < HIDDEN_SIZE; ++i) raw[size_t(i)] = bf16(row[i]);
        rms_norm(raw.data(), embed_norm_w_, emb.data(), HIDDEN_SIZE, RMS_EPS);
        gpu_->mtp_draft(emb.data(), anchor_tok, anchor_pos, k_spec, out_ids);
    }
    std::string gpu_summary() const {
        if (!gpu_) return "";
        const auto s = gpu_->stats();
        const double seen = double(s.expert_hits + s.expert_misses);
        char buf[300];
        std::snprintf(buf, sizeof(buf), "GPU: %d of 3584 expert units cached (%.2f GiB), hit rate %.1f%%, %.2f GB streamed; history: %d pages in VRAM, %d in RAM, %.2f GB streamed",
                      s.cache_slots, double(s.cache_bytes) / (1 << 30), seen > 0 ? 100.0 * double(s.expert_hits) / seen : 0.0,
                      double(s.streamed_bytes) / 1e9, s.kv_pages, s.kv_host_pages, double(s.kv_streamed_bytes) / 1e9);
        return buf;
    }
    // Makes st.slots current after GPU steps.
    void sync_to_host(InferenceState& st) const {
        if (!gpu_ || !st.device_newer) return;
        copy_slots(true, st);
        st.device_newer = false;
    }
#else
    bool on_gpu() const { return false; }
    int gpu_chunk() const { return 0; }
    bool half_window() const { return false; }
    void forward_draft(const int*, int, InferenceState&, std::vector<float>&) const { throw std::runtime_error("Guessed tokens need the GPU backend"); }
    void rewind(InferenceState&, int) const { throw std::runtime_error("Guessed tokens need the GPU backend"); }
    KvPage new_page() const { return KvPage(new float[size_t(2) * KV_PAGE * KV_DIM], [](void* f) { delete[] static_cast<float*>(f); }); }
    size_t page_bytes() const { return size_t(2) * KV_PAGE * KV_DIM * 4; }
    std::string gpu_summary() const { return ""; }
    void sync_to_host(InferenceState&) const {}
#endif

    struct BatchScratch {
        int cap = 0;
        std::vector<float> x, block_residual, residual;
        std::vector<float> block_states, pre_loop_hidden, pre_loop_blocks, prev_hidden, prev_blocks;
        std::vector<float> messages, normed_blocks;
        std::vector<float> q_in, k_in, v_in, norm_buf;
        std::vector<float> q, attn_gate, attn_out;
        std::vector<float> k_raw, k, v_raw, v;
        std::vector<float> rel_states, rel_logits, sinks;
        std::vector<float> o_proj_out, conv_out, moe_out, dyn_w;
        std::vector<float> msg_cat, msg_down, msg_forget, msg_gain;
        std::vector<float> qkv_res;

        explicit BatchScratch(int max_b) : cap(max_b) {
            const size_t B = size_t(max_b);
            x.resize(B * HIDDEN_SIZE);
            block_residual.resize(B * HIDDEN_SIZE);
            residual.resize(B * HIDDEN_SIZE);
            block_states.resize(B * 8 * HIDDEN_SIZE);
            pre_loop_hidden.resize(B * HIDDEN_SIZE);
            pre_loop_blocks.resize(B * 8 * HIDDEN_SIZE);
            prev_hidden.resize(B * HIDDEN_SIZE);
            prev_blocks.resize(B * 8 * HIDDEN_SIZE);
            messages.resize(B * 4 * HIDDEN_SIZE);
            normed_blocks.resize(B * 8 * HIDDEN_SIZE);
            q_in.resize(B * HIDDEN_SIZE);
            k_in.resize(B * HIDDEN_SIZE);
            v_in.resize(B * HIDDEN_SIZE);
            norm_buf.resize(B * HIDDEN_SIZE);
            q.resize(B * Q_DIM);
            attn_gate.resize(B * Q_DIM);
            attn_out.resize(B * Q_DIM);
            k_raw.resize(B * KV_DIM);
            k.resize(B * KV_DIM);
            v_raw.resize(B * KV_DIM);
            v.resize(B * KV_DIM);
            rel_states.resize(B * NUM_HEADS * D_REL);
            rel_logits.resize(B * NUM_HEADS * REL_EXTENT);
            sinks.resize(B * NUM_HEADS);
            o_proj_out.resize(B * HIDDEN_SIZE);
            conv_out.resize(B * HIDDEN_SIZE);
            moe_out.resize(B * HIDDEN_SIZE);
            dyn_w.resize(B * NUM_KV_HEADS * 4);
            msg_cat.resize(B * 2 * HIDDEN_SIZE);
            msg_down.resize(B * GATE_RANK);
            msg_forget.resize(B * HIDDEN_SIZE);
            msg_gain.resize(B * HIDDEN_SIZE);
            qkv_res.resize(B * 3 * HIDDEN_SIZE);
        }
    };

    static void apply_message_gate_batch(const MessageGateWeights& gw, const float* h, int h_stride,
                                         const float* m, int m_stride, float* out, int B,
                                         BatchScratch& bs, ThreadPool& pool) {
        pool.parallel_for(0, B, [&](int t_beg, int t_end) {
            for (int t = t_beg; t < t_end; ++t) {
                float* cat = bs.msg_cat.data() + size_t(t) * 2 * HIDDEN_SIZE;
                rms_norm(h + size_t(t) * h_stride, nullptr, cat, HIDDEN_SIZE, RMS_EPS);
                rms_norm(m + size_t(t) * m_stride, nullptr, cat + HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);
            }
        });
        dense_bf16_batch(gw.down, bs.msg_cat.data(), bs.msg_down.data(), B, GATE_RANK, 2 * HIDDEN_SIZE, pool);
        dense_bf16_batch(gw.forget, bs.msg_down.data(), bs.msg_forget.data(), B, HIDDEN_SIZE, GATE_RANK, pool);
        dense_bf16_batch(gw.gain, bs.msg_down.data(), bs.msg_gain.data(), B, HIDDEN_SIZE, GATE_RANK, pool);
        pool.parallel_for(0, B, [&](int t_beg, int t_end) {
            for (int t = t_beg; t < t_end; ++t) {
                const float* ht = h + size_t(t) * h_stride;
                const float* mt = m + size_t(t) * m_stride;
                const float* ft = bs.msg_forget.data() + size_t(t) * HIDDEN_SIZE;
                const float* gt = bs.msg_gain.data() + size_t(t) * HIDDEN_SIZE;
                float* ot = out + size_t(t) * HIDDEN_SIZE;
                for (int i = 0; i < HIDDEN_SIZE; ++i) {
                    ot[i] = (1.0f - std::tanh(ft[i])) * ht[i] + std::tanh(gt[i]) * mt[i];
                }
            }
        });
    }

    void run_layer_batch(int layer_idx, int cache_slot, int start_pos, int B, const float* messages,
                         int& num_blocks, BatchScratch& bs, InferenceState& st, ThreadPool& pool,
                         VerifySnapshot* vs = nullptr) const {
        INKLING_PROFILE_SCOPE;
        INKLING_SECTION(0);
        const auto& lw = layers_[layer_idx];
        SlotCache& cache = st.slots[cache_slot];
        std::memcpy(bs.block_residual.data(), bs.x.data(), size_t(B) * HIDDEN_SIZE * sizeof(float));

        // 1. Attention input residual + norm + message gates
        if (!lw.is_full) {
            float* h_attn = bs.residual.data();
            if (lw.attn_res_q) {
                pool.parallel_for(0, B, [&](int t_beg, int t_end) {
                    for (int t = t_beg; t < t_end; ++t) {
                        attn_res(bs.block_states.data() + size_t(t) * 8 * HIDDEN_SIZE, num_blocks,
                                 bs.x.data() + size_t(t) * HIDDEN_SIZE, lw.attn_res_q, 1,
                                 bs.normed_blocks.data() + size_t(t) * 8 * HIDDEN_SIZE,
                                 bs.residual.data() + size_t(t) * HIDDEN_SIZE);
                    }
                });
            } else {
                std::memcpy(bs.residual.data(), bs.x.data(), size_t(B) * HIDDEN_SIZE * sizeof(float));
            }
            if (messages) {
                apply_message_gate_batch(lw.q_gate, h_attn, HIDDEN_SIZE, messages + 0 * HIDDEN_SIZE, 4 * HIDDEN_SIZE, bs.norm_buf.data(), B, bs, pool);
                pool.parallel_for(0, B, [&](int t_beg, int t_end) {
                    for (int t = t_beg; t < t_end; ++t)
                        rms_norm(bs.norm_buf.data() + size_t(t) * HIDDEN_SIZE, lw.attn_norm, bs.q_in.data() + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);
                });
                apply_message_gate_batch(lw.k_gate, h_attn, HIDDEN_SIZE, messages + 1 * HIDDEN_SIZE, 4 * HIDDEN_SIZE, bs.norm_buf.data(), B, bs, pool);
                pool.parallel_for(0, B, [&](int t_beg, int t_end) {
                    for (int t = t_beg; t < t_end; ++t)
                        rms_norm(bs.norm_buf.data() + size_t(t) * HIDDEN_SIZE, lw.attn_norm, bs.k_in.data() + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);
                });
                apply_message_gate_batch(lw.v_gate, h_attn, HIDDEN_SIZE, messages + 2 * HIDDEN_SIZE, 4 * HIDDEN_SIZE, bs.norm_buf.data(), B, bs, pool);
                pool.parallel_for(0, B, [&](int t_beg, int t_end) {
                    for (int t = t_beg; t < t_end; ++t)
                        rms_norm(bs.norm_buf.data() + size_t(t) * HIDDEN_SIZE, lw.attn_norm, bs.v_in.data() + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);
                });
            } else {
                pool.parallel_for(0, B, [&](int t_beg, int t_end) {
                    for (int t = t_beg; t < t_end; ++t)
                        rms_norm(h_attn + size_t(t) * HIDDEN_SIZE, lw.attn_norm, bs.q_in.data() + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);
                });
                std::memcpy(bs.k_in.data(), bs.q_in.data(), size_t(B) * HIDDEN_SIZE * sizeof(float));
                std::memcpy(bs.v_in.data(), bs.q_in.data(), size_t(B) * HIDDEN_SIZE * sizeof(float));
            }
        } else {
            if (lw.attn_res_q) {
                pool.parallel_for(0, B, [&](int t_beg, int t_end) {
                    for (int t = t_beg; t < t_end; ++t) {
                        attn_res(bs.block_states.data() + size_t(t) * 8 * HIDDEN_SIZE, num_blocks,
                                 bs.x.data() + size_t(t) * HIDDEN_SIZE, lw.attn_res_q, 3,
                                 bs.normed_blocks.data() + size_t(t) * 8 * HIDDEN_SIZE,
                                 bs.qkv_res.data() + size_t(t) * 3 * HIDDEN_SIZE);
                    }
                });
            } else {
                for (int t = 0; t < B; ++t) {
                    const float* xt = bs.x.data() + size_t(t) * HIDDEN_SIZE;
                    float* dst = bs.qkv_res.data() + size_t(t) * 3 * HIDDEN_SIZE;
                    std::memcpy(dst, xt, HIDDEN_SIZE * sizeof(float));
                    std::memcpy(dst + HIDDEN_SIZE, xt, HIDDEN_SIZE * sizeof(float));
                    std::memcpy(dst + 2 * HIDDEN_SIZE, xt, HIDDEN_SIZE * sizeof(float));
                }
            }
            if (messages) {
                apply_message_gate_batch(lw.q_gate, bs.qkv_res.data() + 0 * HIDDEN_SIZE, 3 * HIDDEN_SIZE, messages + 0 * HIDDEN_SIZE, 4 * HIDDEN_SIZE, bs.norm_buf.data(), B, bs, pool);
                pool.parallel_for(0, B, [&](int t_beg, int t_end) {
                    for (int t = t_beg; t < t_end; ++t)
                        rms_norm(bs.norm_buf.data() + size_t(t) * HIDDEN_SIZE, lw.q_input_norm, bs.q_in.data() + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);
                });
                apply_message_gate_batch(lw.k_gate, bs.qkv_res.data() + 1 * HIDDEN_SIZE, 3 * HIDDEN_SIZE, messages + 1 * HIDDEN_SIZE, 4 * HIDDEN_SIZE, bs.norm_buf.data(), B, bs, pool);
                pool.parallel_for(0, B, [&](int t_beg, int t_end) {
                    for (int t = t_beg; t < t_end; ++t)
                        rms_norm(bs.norm_buf.data() + size_t(t) * HIDDEN_SIZE, lw.k_input_norm, bs.k_in.data() + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);
                });
                apply_message_gate_batch(lw.v_gate, bs.qkv_res.data() + 2 * HIDDEN_SIZE, 3 * HIDDEN_SIZE, messages + 2 * HIDDEN_SIZE, 4 * HIDDEN_SIZE, bs.norm_buf.data(), B, bs, pool);
                pool.parallel_for(0, B, [&](int t_beg, int t_end) {
                    for (int t = t_beg; t < t_end; ++t)
                        rms_norm(bs.norm_buf.data() + size_t(t) * HIDDEN_SIZE, lw.v_input_norm, bs.v_in.data() + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);
                });
            } else {
                pool.parallel_for(0, B, [&](int t_beg, int t_end) {
                    for (int t = t_beg; t < t_end; ++t) {
                        const float* qr = bs.qkv_res.data() + size_t(t) * 3 * HIDDEN_SIZE;
                        rms_norm(qr + 0 * HIDDEN_SIZE, lw.q_input_norm, bs.q_in.data() + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);
                        rms_norm(qr + 1 * HIDDEN_SIZE, lw.k_input_norm, bs.k_in.data() + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);
                        rms_norm(qr + 2 * HIDDEN_SIZE, lw.v_input_norm, bs.v_in.data() + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);
                    }
                });
            }
        }

        INKLING_SECTION(1);
        // 2. Batched Q, K, V, Rel, Sink, Gate projections
        const float* proj_in[3] = {bs.q_in.data(), bs.k_in.data(), bs.v_in.data()};
        const DenseJob proj_jobs[6] = {
            {lw.wq, 0, bs.q.data(), Q_DIM},
            {lw.gate_attn, 0, bs.attn_gate.data(), Q_DIM},
            {lw.wr, 0, bs.rel_states.data(), NUM_HEADS * D_REL},
            {lw.sink_proj, 0, bs.sinks.data(), NUM_HEADS},
            {lw.wk, 1, bs.k_raw.data(), KV_DIM},
            {lw.wv, 2, bs.v_raw.data(), KV_DIM},
        };
        INKLING_CALL("attention_projections", dense_bf16_batch_fused(proj_in, 3, proj_jobs, 6, B, HIDDEN_SIZE, pool));

        INKLING_SECTION(2);
        // Q norm + Rel norm + rel_logits
        pool.parallel_for(0, B * NUM_HEADS, [&](int item_beg, int item_end) {
            for (int item = item_beg; item < item_end; ++item) {
                const int t = item / NUM_HEADS;
                const int h = item % NUM_HEADS;
                const int pos_t = start_pos + t;
                const float log_tau = lw.is_full
                    ? (1.0f + LOG_ALPHA * std::log(std::max(1.0f, float(pos_t + 1) / LOG_N_FLOOR)))
                    : 1.0f;

                float* qh = bs.q.data() + (size_t(t) * Q_DIM + h * HEAD_DIM);
                const float* qs = lw.q_scale.data() + h * HEAD_DIM;
                for (int d = 0; d < HEAD_DIM; ++d) qh[d] *= qs[d];
                l2_clip_head(qh, HEAD_DIM, QK_L2_CLIP);
                if (lw.is_full && log_tau != 1.0f) {
                    for (int d = 0; d < HEAD_DIM; ++d) qh[d] *= log_tau;
                }

                float* rh = bs.rel_states.data() + (size_t(t) * NUM_HEADS + h) * D_REL;
                const float* rs = lw.rel_scale.data() + h * D_REL;
                for (int d = 0; d < D_REL; ++d) rh[d] *= rs[d];
                l2_clip_head(rh, D_REL, REL_L2_CLIP);
                if (lw.is_full && log_tau != 1.0f) {
                    for (int d = 0; d < D_REL; ++d) rh[d] *= log_tau;
                }

                float* dst = bs.rel_logits.data() + (size_t(t) * NUM_HEADS + h) * REL_EXTENT;
                std::fill(dst, dst + REL_EXTENT, 0.f);
                for (int d = 0; d < D_REL; ++d) {
                    const float32x4_t rv = vdupq_n_f32(rh[d]);
                    const float* pw = lw.rel_proj.data() + d * REL_EXTENT;
                    for (int j = 0; j < REL_EXTENT; j += 4) {
                        vst1q_f32(dst + j, vmlaq_f32(vld1q_f32(dst + j), vld1q_f32(pw + j), rv));
                    }
                }
            }
        });

        // K/V sconv (sequential across t due to lag-1..3 causal history)
        if (vs) {
            auto& ss = vs->slots[cache_slot];
            std::memcpy(ss.raw_k.data(), bs.k_raw.data(), size_t(B) * KV_DIM * sizeof(float));
            std::memcpy(ss.raw_v.data(), bs.v_raw.data(), size_t(B) * KV_DIM * sizeof(float));
        }
        if (lw.is_full) {
            cache.prepare_write(start_pos, start_pos + B);
            INKLING_CALL("k_conv_projection", dense_bf16_batch(lw.k_sconv_proj, bs.k_in.data(), bs.dyn_w.data(), B, NUM_KV_HEADS * 4, HIDDEN_SIZE, pool));
            for (int t = 0; t < B; ++t) {
                dynamic_shortconv4_bf16(bs.k_raw.data() + size_t(t) * KV_DIM, lw.k_sconv_static,
                                        bs.dyn_w.data() + size_t(t) * NUM_KV_HEADS * 4,
                                        cache.k_hist.data(), bs.k.data() + size_t(t) * KV_DIM, NUM_KV_HEADS, HEAD_DIM);
            }
            INKLING_CALL("v_conv_projection", dense_bf16_batch(lw.v_sconv_proj, bs.v_in.data(), bs.dyn_w.data(), B, NUM_KV_HEADS * 4, HIDDEN_SIZE, pool));
            for (int t = 0; t < B; ++t) {
                dynamic_shortconv4_bf16(bs.v_raw.data() + size_t(t) * KV_DIM, lw.v_sconv_static,
                                        bs.dyn_w.data() + size_t(t) * NUM_KV_HEADS * 4,
                                        cache.v_hist.data(), bs.v.data() + size_t(t) * KV_DIM, NUM_KV_HEADS, HEAD_DIM);
            }
        } else {
            for (int t = 0; t < B; ++t) {
                shortconv4_bf16(bs.k_raw.data() + size_t(t) * KV_DIM, lw.k_sconv_w, cache.k_hist.data(), bs.k.data() + size_t(t) * KV_DIM, KV_DIM);
                shortconv4_bf16(bs.v_raw.data() + size_t(t) * KV_DIM, lw.v_sconv_w, cache.v_hist.data(), bs.v.data() + size_t(t) * KV_DIM, KV_DIM);
            }
        }

        // K L2 clip, V unweighted RMSNorm, and KV cache write
        pool.parallel_for(0, B, [&](int t_beg, int t_end) {
            for (int t = t_beg; t < t_end; ++t) {
                float* kt = bs.k.data() + size_t(t) * KV_DIM;
                float* vt = bs.v.data() + size_t(t) * KV_DIM;
                for (int kh = 0; kh < NUM_KV_HEADS; ++kh) {
                    l2_clip_head(kt + kh * HEAD_DIM, HEAD_DIM, QK_L2_CLIP);
                    rms_norm(vt + kh * HEAD_DIM, nullptr, vt + kh * HEAD_DIM, HEAD_DIM, RMS_EPS);
                }
                const int pos_t = start_pos + t;
                std::memcpy(cache.k_at(pos_t), kt, KV_DIM * sizeof(float));
                std::memcpy(cache.v_at(pos_t), vt, KV_DIM * sizeof(float));
            }
        });
        cache.len = start_pos + B;

        INKLING_SECTION(3);
        // 3. Causal Attention across B tokens x 8 KV heads
        const float q_scale_factor = 1.0f / std::sqrt(float(HEAD_DIM));
        pool.parallel_for(0, B * NUM_KV_HEADS, [&](int item_beg, int item_end) {
            for (int item = item_beg; item < item_end; ++item) {
                const int t = item / NUM_KV_HEADS;
                const int kh = item % NUM_KV_HEADS;
                const int pos_t = start_pos + t;
                const int kv_start = lw.is_full ? 0 : std::max(0, pos_t - SLIDING_WINDOW + 1);
                const int kv_end = pos_t + 1;

                for (int g = 0; g < KV_GROUPS; ++g) {
                    const int h = kh * KV_GROUPS + g;
                    const float* qh = bs.q.data() + size_t(t) * Q_DIM + h * HEAD_DIM;
                    const float* rel_h = bs.rel_logits.data() + (size_t(t) * NUM_HEADS + h) * REL_EXTENT;
                    float* out_h = bs.attn_out.data() + size_t(t) * Q_DIM + h * HEAD_DIM;
                    std::fill(out_h, out_h + HEAD_DIM, 0.f);

                    float m = bs.sinks[size_t(t) * NUM_HEADS + h];
                    float l = 1.0f;

                    for (int kv_t = kv_start; kv_t < kv_end; ++kv_t) {
                        const float* kt = cache.k_at(kv_t) + kh * HEAD_DIM;
                        const float* vt = cache.v_at(kv_t) + kh * HEAD_DIM;

                        float32x4_t acc0 = vdupq_n_f32(0.f), acc1 = vdupq_n_f32(0.f);
                        for (int d = 0; d < HEAD_DIM; d += 8) {
                            acc0 = vmlaq_f32(acc0, vld1q_f32(qh + d), vld1q_f32(kt + d));
                            acc1 = vmlaq_f32(acc1, vld1q_f32(qh + d + 4), vld1q_f32(kt + d + 4));
                        }
                        float score = vaddvq_f32(vaddq_f32(acc0, acc1)) * q_scale_factor;
                        const int dist = pos_t - kv_t;
                        if (dist >= 0 && dist < REL_EXTENT) score += rel_h[dist];

                        if (score > m) {
                            float alpha = std::exp(m - score);
                            l = l * alpha + 1.0f;
                            float32x4_t av = vdupq_n_f32(alpha);
                            for (int d = 0; d < HEAD_DIM; d += 4) {
                                vst1q_f32(out_h + d, vmlaq_f32(vld1q_f32(vt + d), vld1q_f32(out_h + d), av));
                            }
                            m = score;
                        } else {
                            float p = std::exp(score - m);
                            l += p;
                            float32x4_t pv = vdupq_n_f32(p);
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

        INKLING_SECTION(4);
        // 4. Gated O projection + attn_sconv
        pool.parallel_for(0, B, [&](int t_beg, int t_end) {
            for (int t = t_beg; t < t_end; ++t) {
                float* ao = bs.attn_out.data() + size_t(t) * Q_DIM;
                const float* ag = bs.attn_gate.data() + size_t(t) * Q_DIM;
                for (int i = 0; i < Q_DIM; ++i) {
                    ao[i] *= 1.0f / (1.0f + std::exp(-ag[i]));
                }
            }
        });
        INKLING_CALL("output_projection", dense_bf16_batch(lw.wo, bs.attn_out.data(), bs.o_proj_out.data(), B, HIDDEN_SIZE, Q_DIM, pool));
        if (vs) {
            std::memcpy(vs->slots[cache_slot].raw_attn.data(), bs.o_proj_out.data(), size_t(B) * HIDDEN_SIZE * sizeof(float));
        }
        for (int t = 0; t < B; ++t) {
            shortconv4_bf16(bs.o_proj_out.data() + size_t(t) * HIDDEN_SIZE, lw.attn_sconv_w,
                            cache.attn_hist.data(), bs.conv_out.data() + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE);
        }

        // 5. Block boundary / residual
        if (lw.is_block_boundary) {
            std::memcpy(bs.residual.data(), bs.conv_out.data(), size_t(B) * HIDDEN_SIZE * sizeof(float));
            for (int t = 0; t < B; ++t) {
                std::memcpy(bs.block_states.data() + (size_t(t) * 8 + num_blocks) * HIDDEN_SIZE,
                            bs.block_residual.data() + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE * sizeof(float));
            }
            num_blocks++;
        } else {
            for (size_t i = 0; i < size_t(B) * HIDDEN_SIZE; ++i) {
                bs.residual[i] = bs.block_residual[i] + bs.conv_out[i];
            }
        }

        INKLING_SECTION(5);
        // 6. MLP input residual + message gate + layernorm + MoE + mlp_sconv
        pool.parallel_for(0, B, [&](int t_beg, int t_end) {
            for (int t = t_beg; t < t_end; ++t) {
                attn_res(bs.block_states.data() + size_t(t) * 8 * HIDDEN_SIZE, num_blocks,
                         bs.residual.data() + size_t(t) * HIDDEN_SIZE, lw.mlp_res_q, 1,
                         bs.normed_blocks.data() + size_t(t) * 8 * HIDDEN_SIZE,
                         bs.q_in.data() + size_t(t) * HIDDEN_SIZE);
            }
        });
        if (messages) {
            apply_message_gate_batch(lw.mlp_gate, bs.q_in.data(), HIDDEN_SIZE, messages + 3 * HIDDEN_SIZE, 4 * HIDDEN_SIZE, bs.norm_buf.data(), B, bs, pool);
            pool.parallel_for(0, B, [&](int t_beg, int t_end) {
                for (int t = t_beg; t < t_end; ++t)
                    rms_norm(bs.norm_buf.data() + size_t(t) * HIDDEN_SIZE, lw.mlp_norm, bs.q_in.data() + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);
            });
        } else {
            pool.parallel_for(0, B, [&](int t_beg, int t_end) {
                for (int t = t_beg; t < t_end; ++t)
                    rms_norm(bs.q_in.data() + size_t(t) * HIDDEN_SIZE, lw.mlp_norm, bs.q_in.data() + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);
            });
        }
        INKLING_SECTION(6);
        INKLING_CALL("moe", moe_forward_batch_fast(lw.moe, bs.q_in.data(), bs.moe_out.data(), size_t(B), pool));
        if (vs) {
            std::memcpy(vs->slots[cache_slot].raw_mlp.data(), bs.moe_out.data(), size_t(B) * HIDDEN_SIZE * sizeof(float));
        }
        for (int t = 0; t < B; ++t) {
            shortconv4_bf16(bs.moe_out.data() + size_t(t) * HIDDEN_SIZE, lw.mlp_sconv_w,
                            cache.mlp_hist.data(), bs.conv_out.data() + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE);
        }
        for (size_t i = 0; i < size_t(B) * HIDDEN_SIZE; ++i) {
            bs.x[i] = bs.residual[i] + bs.conv_out[i];
        }
    }

    void forward_hidden_batch(int start_pos, int B, BatchScratch& bs,
                              InferenceState& st, ThreadPool& pool, bool compute_last_logits,
                              float* out_features = nullptr, float* out_logits_all = nullptr,
                              VerifySnapshot* vs = nullptr) const {
        auto store_feat = [&](int slot, const float* src) {
            if (!out_features) return;
            for (int t = 0; t < B; ++t) {
                std::memcpy(out_features + (size_t(t) * 4 + slot) * HIDDEN_SIZE,
                            src + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE * sizeof(float));
            }
        };

        int num_blocks = 0;
        for (int L = 0; L < LOOP_START; ++L) {
            run_layer_batch(L, L, start_pos, B, nullptr, num_blocks, bs, st, pool, vs);
        }
        store_feat(0, bs.x.data());
        const int pre_loop_blocks = num_blocks; // 1
        std::memcpy(bs.pre_loop_hidden.data(), bs.x.data(), size_t(B) * HIDDEN_SIZE * sizeof(float));
        std::memcpy(bs.pre_loop_blocks.data(), bs.block_states.data(), size_t(B) * 8 * HIDDEN_SIZE * sizeof(float));

        for (int L = LOOP_START; L < LOOP_END; ++L) {
            run_layer_batch(L, L, start_pos, B, nullptr, num_blocks, bs, st, pool, vs);
        }

        for (int loop_idx = 1; loop_idx < LOOP_PASSES; ++loop_idx) {
            const int prev_nblocks = num_blocks - (pre_loop_blocks + 1);
            for (int t = 0; t < B; ++t) {
                std::memcpy(bs.prev_blocks.data() + size_t(t) * 8 * HIDDEN_SIZE,
                            bs.block_states.data() + (size_t(t) * 8 + pre_loop_blocks + 1) * HIDDEN_SIZE,
                            size_t(prev_nblocks) * HIDDEN_SIZE * sizeof(float));
            }
            std::memcpy(bs.prev_hidden.data(), bs.x.data(), size_t(B) * HIDDEN_SIZE * sizeof(float));

            std::memcpy(bs.x.data(), bs.pre_loop_hidden.data(), size_t(B) * HIDDEN_SIZE * sizeof(float));
            num_blocks = pre_loop_blocks;
            std::memcpy(bs.block_states.data(), bs.pre_loop_blocks.data(), size_t(B) * 8 * HIDDEN_SIZE * sizeof(float));

            const int cache_offset = NUM_LAYERS + (loop_idx - 1) * NUM_LOOP_LAYERS - LOOP_START;
            for (int li = 0; li < NUM_LOOP_LAYERS; ++li) {
                pool.parallel_for(0, B, [&](int t_beg, int t_end) {
                    for (int t = t_beg; t < t_end; ++t) {
                        attn_res(bs.prev_blocks.data() + size_t(t) * 8 * HIDDEN_SIZE, prev_nblocks,
                                 bs.prev_hidden.data() + size_t(t) * HIDDEN_SIZE,
                                 msg_queries_[li].data(), 4,
                                 bs.normed_blocks.data() + size_t(t) * 8 * HIDDEN_SIZE,
                                 bs.messages.data() + size_t(t) * 4 * HIDDEN_SIZE);
                    }
                });
                run_layer_batch(LOOP_START + li, LOOP_START + li + cache_offset, start_pos, B,
                                bs.messages.data(), num_blocks, bs, st, pool, vs);
                if (loop_idx == 1 && li == 5) store_feat(1, bs.x.data());
                if (loop_idx == 2 && li == 11) store_feat(2, bs.x.data());
            }
        }

        for (int L = LOOP_END; L < NUM_LAYERS; ++L) {
            run_layer_batch(L, L, start_pos, B, nullptr, num_blocks, bs, st, pool, vs);
        }

        if (out_features || out_logits_all) {
            pool.parallel_for(0, B, [&](int t_beg, int t_end) {
                for (int t = t_beg; t < t_end; ++t) {
                    attn_res(bs.block_states.data() + size_t(t) * 8 * HIDDEN_SIZE, num_blocks,
                             bs.x.data() + size_t(t) * HIDDEN_SIZE, final_res_q_, 1,
                             bs.normed_blocks.data() + size_t(t) * 8 * HIDDEN_SIZE,
                             bs.norm_buf.data() + size_t(t) * HIDDEN_SIZE);
                    rms_norm(bs.norm_buf.data() + size_t(t) * HIDDEN_SIZE, final_norm_w_,
                             bs.q_in.data() + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);
                }
            });
            store_feat(3, bs.q_in.data());
            if (out_logits_all) {
                INKLING_CALL("output_head", dense_bf16_batch(unembed_w_, bs.q_in.data(), out_logits_all, B, UNPADDED_VOCAB, HIDDEN_SIZE, pool));
                const size_t total_logits = size_t(B) * UNPADDED_VOCAB;
                pool.parallel_for(0, int(total_logits), [&](int begin, int end) {
                    for (int i = begin; i < end; ++i) {
                        out_logits_all[i] = FINAL_SOFTCAP * std::tanh(out_logits_all[i] / FINAL_SOFTCAP);
                    }
                });
            } else if (compute_last_logits) {
                const int last = B - 1;
                std::memcpy(st.x.data(), bs.q_in.data() + size_t(last) * HIDDEN_SIZE, HIDDEN_SIZE * sizeof(float));
                INKLING_CALL("output_head", dense_bf16(unembed_w_, st.x.data(), st.logits.data(), UNPADDED_VOCAB, HIDDEN_SIZE, pool));
                pool.parallel_for(0, UNPADDED_VOCAB, [&](int begin, int end) {
                    for (int i = begin; i < end; ++i) {
                        st.logits[i] = FINAL_SOFTCAP * std::tanh(st.logits[i] / FINAL_SOFTCAP);
                    }
                });
            }
        } else if (compute_last_logits) {
            const int last = B - 1;
            attn_res(bs.block_states.data() + size_t(last) * 8 * HIDDEN_SIZE, num_blocks,
                     bs.x.data() + size_t(last) * HIDDEN_SIZE, final_res_q_, 1,
                     st.normed_blocks.data(), st.norm_buf.data());
            rms_norm(st.norm_buf.data(), final_norm_w_, st.x.data(), HIDDEN_SIZE, RMS_EPS);
            INKLING_CALL("output_head", dense_bf16(unembed_w_, st.x.data(), st.logits.data(), UNPADDED_VOCAB, HIDDEN_SIZE, pool));
            pool.parallel_for(0, UNPADDED_VOCAB, [&](int begin, int end) {
                for (int i = begin; i < end; ++i) {
                    st.logits[i] = FINAL_SOFTCAP * std::tanh(st.logits[i] / FINAL_SOFTCAP);
                }
            });
        }
        st.pos = start_pos + B;
    }

    void forward_hidden(int pos, InferenceState& st, ThreadPool& pool, bool compute_logits = true,
                        float* out_features = nullptr) const {
        int num_blocks = 0;

        // Pre-loop layers 0..5
        for (int L = 0; L < LOOP_START; ++L) {
            run_layer(L, L, pos, nullptr, num_blocks, st, pool);
        }
        if (out_features) std::memcpy(out_features + 0 * HIDDEN_SIZE, st.x.data(), HIDDEN_SIZE * sizeof(float));
        const int pre_loop_blocks = num_blocks; // 1
        std::copy(st.x.begin(), st.x.end(), st.pre_loop_hidden.begin());
        std::memcpy(st.pre_loop_blocks.data(), st.block_states.data(), size_t(pre_loop_blocks) * HIDDEN_SIZE * sizeof(float));

        // Loop pass 0: layers 6..17
        for (int L = LOOP_START; L < LOOP_END; ++L) {
            run_layer(L, L, pos, nullptr, num_blocks, st, pool);
        }

        // Loop passes 1..2
        for (int loop_idx = 1; loop_idx < LOOP_PASSES; ++loop_idx) {
            const int prev_nblocks = num_blocks - (pre_loop_blocks + 1);
            std::memcpy(st.prev_blocks.data(), st.block_states.data() + (pre_loop_blocks + 1) * HIDDEN_SIZE,
                        size_t(prev_nblocks) * HIDDEN_SIZE * sizeof(float));
            std::copy(st.x.begin(), st.x.end(), st.prev_hidden.begin());

            std::copy(st.pre_loop_hidden.begin(), st.pre_loop_hidden.end(), st.x.begin());
            num_blocks = pre_loop_blocks;
            std::memcpy(st.block_states.data(), st.pre_loop_blocks.data(), size_t(pre_loop_blocks) * HIDDEN_SIZE * sizeof(float));

            const int cache_offset = NUM_LAYERS + (loop_idx - 1) * NUM_LOOP_LAYERS - LOOP_START;
            for (int li = 0; li < NUM_LOOP_LAYERS; ++li) {
                attn_res(st.prev_blocks.data(), prev_nblocks, st.prev_hidden.data(),
                         msg_queries_[li].data(), 4, st.normed_blocks.data(), st.messages.data());
                run_layer(LOOP_START + li, LOOP_START + li + cache_offset, pos,
                          st.messages.data(), num_blocks, st, pool);
                if (out_features && loop_idx == 1 && li == 5) {
                    std::memcpy(out_features + 1 * HIDDEN_SIZE, st.x.data(), HIDDEN_SIZE * sizeof(float));
                }
                if (out_features && loop_idx == 2 && li == 11) {
                    std::memcpy(out_features + 2 * HIDDEN_SIZE, st.x.data(), HIDDEN_SIZE * sizeof(float));
                }
            }
        }

        // Post-loop layers 18..23
        for (int L = LOOP_END; L < NUM_LAYERS; ++L) {
            run_layer(L, L, pos, nullptr, num_blocks, st, pool);
        }

        if (!compute_logits && !out_features) {
            st.pos = pos + 1;
            return;
        }

        // Final attn_res + norm + lm_head + softcap
        attn_res(st.block_states.data(), num_blocks, st.x.data(), final_res_q_, 1,
                 st.normed_blocks.data(), st.norm_buf.data());
        rms_norm(st.norm_buf.data(), final_norm_w_, st.x.data(), HIDDEN_SIZE, RMS_EPS);
        if (out_features) std::memcpy(out_features + 3 * HIDDEN_SIZE, st.x.data(), HIDDEN_SIZE * sizeof(float));
        if (compute_logits) {
            INKLING_CALL("output_head", dense_bf16(unembed_w_, st.x.data(), st.logits.data(), UNPADDED_VOCAB, HIDDEN_SIZE, pool));
            pool.parallel_for(0, UNPADDED_VOCAB, [&](int begin, int end) {
                for (int i = begin; i < end; ++i) {
                    st.logits[i] = FINAL_SOFTCAP * std::tanh(st.logits[i] / FINAL_SOFTCAP);
                }
            });
        }
        st.pos = pos + 1;
    }

    const uint16_t* embed_w() const { return embed_w_; }
    const uint16_t* embed_norm_w() const { return embed_norm_w_; }
    const uint8_t* unembed_w() const { return unembed_w_; }

    void forward_token(int token_id, int pos, InferenceState& st, ThreadPool& pool,
                       bool compute_logits = true, float* out_features = nullptr) const {
        require(token_id >= 0 && token_id < 201024, "Token ID out of range");
        const uint16_t* emb_row = embed_w_ + size_t(token_id) * HIDDEN_SIZE;
        for (int i = 0; i < HIDDEN_SIZE; ++i) st.norm_buf[i] = bf16(emb_row[i]);
        rms_norm(st.norm_buf.data(), embed_norm_w_, st.x.data(), HIDDEN_SIZE, RMS_EPS);
#ifdef INKLING_CUDA
        if (gpu_) { forward_gpu(st.x.data(), 1, pos, st, compute_logits, out_features); return; }
#endif
        forward_hidden(pos, st, pool, compute_logits, out_features);
    }

    void forward_tokens(const int* token_ids, int num_tokens, int start_pos,
                        InferenceState& st, ThreadPool& pool, bool compute_last_logits = true,
                        float* out_features = nullptr) const {
        if (num_tokens <= 0) return;
        if (num_tokens == 1) {
            forward_token(token_ids[0], start_pos, st, pool, compute_last_logits, out_features);
            return;
        }
#ifdef INKLING_CUDA
        if (gpu_) {
            const int chunk = gpu_->chunk();
            std::vector<float> x(size_t(std::min(num_tokens, chunk)) * HIDDEN_SIZE), raw(HIDDEN_SIZE);
            for (int offset = 0; offset < num_tokens; offset += chunk) {
                const int B = std::min(chunk, num_tokens - offset);
                for (int t = 0; t < B; ++t) {
                    const int tid = token_ids[offset + t];
                    require(tid >= 0 && tid < 201024, "Token ID out of range");
                    const uint16_t* row = embed_w_ + size_t(tid) * HIDDEN_SIZE;
                    for (int i = 0; i < HIDDEN_SIZE; ++i) raw[i] = bf16(row[i]);
                    rms_norm(raw.data(), embed_norm_w_, x.data() + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);
                }
                forward_gpu(x.data(), B, start_pos + offset, st, compute_last_logits && offset + B == num_tokens, out_features);
            }
            return;
        }
#endif
        BatchScratch bs(std::min(num_tokens, CPU_CHUNK));
        for (int offset = 0; offset < num_tokens; offset += CPU_CHUNK) {
            const int B = std::min(CPU_CHUNK, num_tokens - offset);
            const int pos0 = start_pos + offset;
            pool.parallel_for(0, B, [&](int t_beg, int t_end) {
                for (int t = t_beg; t < t_end; ++t) {
                    const int tid = token_ids[offset + t];
                    require(tid >= 0 && tid < 201024, "Token ID out of range");
                    const uint16_t* emb_row = embed_w_ + size_t(tid) * HIDDEN_SIZE;
                    float* nb = bs.norm_buf.data() + size_t(t) * HIDDEN_SIZE;
                    for (int i = 0; i < HIDDEN_SIZE; ++i) nb[i] = bf16(emb_row[i]);
                    rms_norm(nb, embed_norm_w_, bs.x.data() + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);
                }
            });
            const bool is_last_chunk = (offset + B == num_tokens);
            float* chunk_feat = out_features ? (out_features + size_t(offset) * 4 * HIDDEN_SIZE) : nullptr;
            forward_hidden_batch(pos0, B, bs, st, pool, compute_last_logits && is_last_chunk, chunk_feat);
        }
    }

    void forward_tokens_verify(const int* token_ids, int B, int start_pos,
                               InferenceState& st, ThreadPool& pool,
                               float* out_logits, float* out_features,
                               VerifySnapshot& vs) const {
        require(!on_gpu(), "MTP is not available on the GPU");
        require(B > 0 && B <= VerifySnapshot::MAX_VERIFY_B, "Invalid verify batch size");
        vs.prepare(st, B);
        BatchScratch bs(B);
        pool.parallel_for(0, B, [&](int t_beg, int t_end) {
            for (int t = t_beg; t < t_end; ++t) {
                const int tid = token_ids[t];
                require(tid >= 0 && tid < 201024, "Token ID out of range");
                const uint16_t* emb_row = embed_w_ + size_t(tid) * HIDDEN_SIZE;
                float* nb = bs.norm_buf.data() + size_t(t) * HIDDEN_SIZE;
                for (int i = 0; i < HIDDEN_SIZE; ++i) nb[i] = bf16(emb_row[i]);
                rms_norm(nb, embed_norm_w_, bs.x.data() + size_t(t) * HIDDEN_SIZE, HIDDEN_SIZE, RMS_EPS);
            }
        });
        forward_hidden_batch(start_pos, B, bs, st, pool, false, out_features, out_logits, &vs);
    }

    static void rollback_verify(InferenceState& st, const VerifySnapshot& vs,
                                int start_pos, int accepted_count) {
        const int B = vs.B;
        if (accepted_count >= B) return;
        st.pos = start_pos + accepted_count;
        auto restore_hist = [&](const float* pre_hist, const float* raw, int dim, float* dst_hist) {
            for (int c = 0; c < dim; ++c) {
                float* h = dst_hist + size_t(c) * 3;
                const float* ph = pre_hist + size_t(c) * 3;
                if (accepted_count >= 3) {
                    h[0] = raw[size_t(accepted_count - 3) * dim + c];
                    h[1] = raw[size_t(accepted_count - 2) * dim + c];
                    h[2] = raw[size_t(accepted_count - 1) * dim + c];
                } else if (accepted_count == 2) {
                    h[0] = ph[2];
                    h[1] = raw[0 * dim + c];
                    h[2] = raw[1 * dim + c];
                } else if (accepted_count == 1) {
                    h[0] = ph[1];
                    h[1] = ph[2];
                    h[2] = raw[0 * dim + c];
                } else {
                    h[0] = ph[0];
                    h[1] = ph[1];
                    h[2] = ph[2];
                }
            }
        };
        // Keys and values of rejected tokens need no undoing: SLIDING_RING is large enough that they replaced nothing still in the window.
        for (int slot = 0; slot < TOTAL_CACHE_SLOTS; ++slot) {
            auto& cache = st.slots[slot];
            const auto& ss = vs.slots[slot];
            cache.len = start_pos + accepted_count;
            restore_hist(ss.pre_k_hist.data(), ss.raw_k.data(), KV_DIM, cache.k_hist.data());
            restore_hist(ss.pre_v_hist.data(), ss.raw_v.data(), KV_DIM, cache.v_hist.data());
            restore_hist(ss.pre_attn_hist.data(), ss.raw_attn.data(), HIDDEN_SIZE, cache.attn_hist.data());
            restore_hist(ss.pre_mlp_hist.data(), ss.raw_mlp.data(), HIDDEN_SIZE, cache.mlp_hist.data());
        }
    }

    void forward_embed(const float* embed, int pos, InferenceState& st, ThreadPool& pool,
                       bool compute_logits = true, float* out_features = nullptr) const {
#ifdef INKLING_CUDA
        if (gpu_) { forward_gpu(embed, 1, pos, st, compute_logits, out_features); return; }
#endif
        std::memcpy(st.x.data(), embed, size_t(HIDDEN_SIZE) * sizeof(float));
        forward_hidden(pos, st, pool, compute_logits, out_features);
    }

    // n consecutive embeddings: one batch on the GPU, one token at a time on the CPU.
    void forward_embeds(const float* embeds, int n, int pos, InferenceState& st, ThreadPool& pool,
                        bool compute_logits = true, float* out_features = nullptr) const {
#ifdef INKLING_CUDA
        if (gpu_) { forward_gpu(embeds, n, pos, st, compute_logits, out_features); return; }
#endif
        for (int i = 0; i < n; ++i) {
            forward_embed(embeds + size_t(i) * HIDDEN_SIZE, pos + i, st, pool, compute_logits && i + 1 == n,
                          out_features ? out_features + size_t(i) * 4 * HIDDEN_SIZE : nullptr);
        }
    }

    std::vector<float> encode_image(const PreprocessedImage& img, ThreadPool& pool) const {
        return vision_.encode(img, pool);
    }
};

} // namespace inkling
