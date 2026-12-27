// CUDA backend: the whole text model runs on the card. Everything except the experts and the embedding table is kept in VRAM;
// the remaining VRAM caches experts, and missing ones are streamed from the mapped checkpoint. See backend.cu.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace inkling::gpu {

struct GateDesc { const void *down = nullptr, *forget = nullptr, *gain = nullptr; };

// Host pointers into the checkpoint, in the checkpoint's own layout.
struct LayerDesc {
    bool full = false, boundary = false, loop = false, nvfp4 = true;
    const float *attn_res_q = nullptr, *mlp_res_q = nullptr;
    const void *q_norm = nullptr, *k_norm = nullptr, *v_norm = nullptr; // sliding layers: all three are attn_norm
    const void *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr, *gate_attn = nullptr, *sink = nullptr, *wr = nullptr;
    const float *q_scale = nullptr, *rel_scale = nullptr, *rel_proj = nullptr;
    const void *k_conv = nullptr, *v_conv = nullptr;           // sliding [1024, 4], full: static [4, 1024]
    const void *k_conv_proj = nullptr, *v_conv_proj = nullptr; // full only
    const void *attn_conv = nullptr, *mlp_norm = nullptr, *mlp_conv = nullptr, *router = nullptr;
    std::array<float, 128> router_bias{};
    const uint8_t *w13 = nullptr, *w13_scales = nullptr, *w2 = nullptr, *w2_scales = nullptr;
    std::array<float, 128> w13_global{}, w2_global{};
    GateDesc gates[4]; // q, k, v, mlp
};

struct ModelDesc {
    std::array<LayerDesc, 24> layers;
    const void *final_norm = nullptr, *unembed = nullptr;
    const float *final_res_q = nullptr;
    const float *msg_queries[12] = {}; // [4, 2304] each
};

struct Options {
    int ctx = 262144;     // most tokens in a context; memory for them is taken as the context grows
    int chunk = 0;         // zero selects the prompt capacity from available VRAM
    int reserve_mb = 200; // VRAM left free
    // -1 enables host experts and enables host head and half window below 6 GB
    int host_experts = -1; // compute experts that are not in VRAM on the CPU when few tokens need them
    int host_head = -1;    // keep the output matrix (0.9 GB) in RAM and compute the scores of the next token there
    int half_window = -1;  // half floats for the sliding layers' history too, as for the full layers
    int host_tokens = 3;   // most tokens per expert for which the CPU computes it; for more, it is copied to the card
    int host_share = -1;   // passes of many tokens: percent of the CPU time beside the card's experts to fill with experts; -1: 100 or 0 by card
    bool pin_experts = false; // keep all experts in page-locked RAM (14.6 GB): copies to the card then skip one step
};

// One expert for one or more tokens on the CPU. x: [2304] each, out: [2304] each.
struct HostJob {
    bool nvfp4;
    const uint8_t *w13, *w13_scales, *w2, *w2_scales;
    float w13_global, w2_global;
    int tokens;
    const float* const* x;
    float* const* out;
};
// One expert for many tokens on the CPU. x: [., 2304], entries: token * 8 + rank, out: BF16 [tokens, 2304].
struct HostBatch {
    bool nvfp4;
    const uint8_t *w13, *w13_scales, *w2, *w2_scales;
    float w13_global, w2_global;
    int tokens;
    const int* entries;
    const float* x;
    uint16_t* out;
};
struct Host { // what the CPU side provides; all but the first may be empty
    std::function<void(int, const std::function<void(int, int)>&)> parallel; // runs fn(begin, end) over [0, n) on the thread pool
    std::function<void(const HostJob*, int)> experts;
    std::function<void(const HostBatch*, int)> batches; // on the thread pool: other users of the pool wait
    int threads = 0;
    std::function<void(const float* x, int tokens, float* logits)> head;
};

// 1024 tokens of one full-attention layer in page-locked host memory: half floats, keys [1024, 1024], then values.
using KvPage = std::shared_ptr<void>;

struct Stats {
    uint64_t expert_hits = 0, expert_misses = 0, expert_host = 0, streamed_bytes = 0, kv_streamed_bytes = 0;
    int cache_slots = 0, kv_pages = 0, kv_host_pages = 0;
    size_t cache_bytes = 0;
};

constexpr int MAX_DRAFT = 8; // tokens of a pass that can be taken back

struct MtpLayerDesc {
    bool is_local = false;
    const void *dflare_norm = nullptr, *input_norm = nullptr, *post_attn_norm = nullptr;
    const void *q_norm = nullptr, *k_norm = nullptr, *k_norm_ctx = nullptr;
    const void *q_proj = nullptr, *k_proj = nullptr, *v_proj = nullptr;
    const void *k_proj_ctx = nullptr, *v_proj_ctx = nullptr, *o_proj = nullptr;
    const void *gate_proj = nullptr, *up_proj = nullptr, *down_proj = nullptr;
};

struct MtpDesc {
    std::array<MtpLayerDesc, 3> layers;
    std::array<std::array<float, 4>, 4> fuse_alpha{};
    const float* mask_embed = nullptr;        // [2304]
    const void* norm = nullptr;               // BF16 [2304]
    const void* markov_dflare_norm = nullptr; // BF16 [2304]
    const void* rnn_proj_state = nullptr;     // BF16 [768, 512]
    const void* rnn_proj_ctx = nullptr;       // BF16 [768, 4608]
    const float* rnn_proj_bias = nullptr;     // F32 [768]
    const void* fold_weight = nullptr;        // BF16 [200058, 256]
    const float* fold_bias = nullptr;         // F32 [200058]
    const uint16_t* markov_w1 = nullptr;      // host BF16 [201024, 256]
};

class Backend {
public:
    static std::unique_ptr<Backend> create(const ModelDesc& model, const Options& options, Host host);
    virtual ~Backend() = default;
    virtual int ctx() const = 0;
    virtual int chunk() const = 0;
    // x: [tokens, 2304] normalized embeddings. logits: [200058] of the last token, or null.
    // draft: at most MAX_DRAFT tokens, and logits gets a row for every token; rewind() can then take back the last ones.
    virtual void forward(const float* x, int tokens, int pos, float* logits, bool draft = false) = 0;
    // Only directly after a forward with draft: forgets the tokens from position `len` on. At least one token of the pass must stay.
    virtual void rewind(int len) = 0;
    virtual KvPage new_page() = 0;
    virtual bool half_window() const = 0;
    virtual void reset() = 0;
    // Copies one cache slot holding `len` tokens. Sliding slots use k and v, the host's rings (position % ring), full ones `pages`.
    // Pages are shared, not copied: the backend writes to a page only while nobody else holds it, and duplicates it otherwise.
    virtual void copy_slot(bool to_host, int slot, int len, float* k, float* v, int ring, std::vector<KvPage>& pages,
                           float* k_hist, float* v_hist, float* attn_hist, float* mlp_hist) = 0;
    virtual Stats stats() const = 0;
    // Optional GPU MTP drafter (returns false when disabled or when VRAM is insufficient).
    virtual bool attach_mtp(const MtpDesc&) { return false; }
    virtual bool has_mtp() const { return false; }
    virtual void mtp_reset() {}
    virtual void mtp_commit(int /*start_pos*/, int /*count*/) {}
    virtual void mtp_draft(const float* /*anchor_emb*/, int /*anchor_tok*/, int /*anchor_pos*/, int /*k_spec*/, int* /*out_ids*/) {}
};

} // namespace inkling::gpu
