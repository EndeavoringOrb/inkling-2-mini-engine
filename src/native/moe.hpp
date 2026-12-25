#pragma once
#include "profile.hpp"
#include "checkpoint.hpp"
#include "dense.hpp"
#include "numeric.hpp"
#include "thread_pool.hpp"
#include <array>
#include <cstring>

namespace inkling {
inline const TensorView& get_tensor(const Checkpoint& c, const std::string& name) {
    auto it = c.tensors.find(name); require(it != c.tensors.end(), "Missing tensor: " + name); return it->second;
}
inline float round_bf16(float x) {
    uint32_t bits = std::bit_cast<uint32_t>(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) return std::bit_cast<float>((bits | 0x00400000U) & 0xffff0000U);
    return std::bit_cast<float>((bits + 0x7fffU + ((bits >> 16) & 1U)) & 0xffff0000U);
}

class ExpertMatrix {
    const TensorView& w_; const TensorView& scales_;
    const TensorView* amax_ = nullptr; float denominator_ = 1.f;
    bool nvfp4_;
public:
    size_t experts, rows, cols;
    ExpertMatrix(const Checkpoint& c, const std::string& name, bool nvfp4)
        : w_(get_tensor(c, name)), scales_(get_tensor(c, name + "_scale")), nvfp4_(nvfp4) {
        require(w_.shape.size() == 3 && scales_.shape.size() == 3, "Invalid expert shape");
        experts = w_.shape[0]; rows = w_.shape[1]; cols = w_.shape[2] * (nvfp4 ? 2 : 1);
        require(w_.dtype == (nvfp4 ? "U8" : "F8_E4M3") && scales_.dtype == (nvfp4 ? "F8_E4M3" : "U8") &&
                scales_.shape[0] == experts && scales_.shape[1] == rows && cols % (nvfp4 ? 16 : 32) == 0 &&
                scales_.shape[2] == cols / (nvfp4 ? 16 : 32), "Invalid expert storage");
        if (nvfp4_) {
            amax_ = &get_tensor(c, name + "_amax"); const auto& den = get_tensor(c, name + "_outer_scale_denominator");
            require(amax_->dtype == "F32" && amax_->bytes == experts * 4 && den.dtype == "F32" && den.bytes == 4, "Invalid expert global scale");
            std::memcpy(&denominator_, den.data, 4); require(std::isfinite(denominator_) && denominator_ > 0, "Invalid denominator");
        }
    }
    float dot(size_t expert, size_t row, const float* x) const {
        const size_t idx = expert * rows + row;
        const auto* p = w_.data + idx * w_.shape[2]; const auto* s = scales_.data + idx * scales_.shape[2];
        if (!nvfp4_) return dot_mxfp8(p, s, x, cols);
        float a; std::memcpy(&a, amax_->data + expert * 4, 4);
        return dot_nvfp4(p, s, a / denominator_, x, cols);
    }
};

// One-token routed MoE. Each gate/up pair is interleaved in the checkpoint.
inline std::vector<float> moe_forward(const Checkpoint& c, int layer, const std::vector<float>& input, ThreadPool& pool) {
    require(layer >= 0 && layer < 24 && input.size() == 2304, "Invalid MoE input");
    const auto root = "model.llm.layers." + std::to_string(layer) + ".mlp.";
    const auto& router = get_tensor(c, root + "gate.weight"); const auto& bias = get_tensor(c, root + "gate.bias");
    require(router.dtype == "BF16" && router.shape == std::vector<uint64_t>({128,2304}) && bias.dtype == "F32" && bias.bytes == 128*4, "Invalid router weights");
    std::array<float,128> logits{}, biases{};
    std::memcpy(biases.data(), bias.data, bias.bytes);
    pool.parallel_for(0, 128, [&](int begin, int end) {
        for (int e = begin; e < end; ++e) {
            float sum = 0;
            for (size_t i = 0; i < input.size(); ++i) {
                uint16_t v; std::memcpy(&v, router.data + (size_t(e)*2304+i)*2, 2);
                sum += bf16(v) * input[i];
            }
            logits[e] = sum;
        }
    });
    auto selected = route_experts(logits.data(), biases.data(), 128, 8, 8.f);
    ExpertMatrix gate_up(c, root + "experts.w13_weight", layer < 20);
    ExpertMatrix down(c, root + "experts.w2_weight", layer < 20);
    require(gate_up.experts == 128 && gate_up.rows == 2304 && gate_up.cols == 2304 && down.experts == 128 && down.rows == 2304 && down.cols == 1152, "Invalid MoE dimensions");
    std::vector<float> result(2304, 0.f), hidden(1152);
    // Transformers accumulates in ascending expert order, independently of routing order.
    std::sort(selected.begin(), selected.end(), [](auto a, auto b) { return a.expert < b.expert; });
    for (auto route : selected) {
        pool.parallel_for(0, 1152, [&](int begin, int end) {
            for (int i = begin; i < end; ++i) {
                float gate = round_bf16(gate_up.dot(route.expert, size_t(i)*2, input.data()));
                float up = round_bf16(gate_up.dot(route.expert, size_t(i)*2+1, input.data()));
                hidden[i] = round_bf16(softcapped_swiglu(gate, up));
            }
        });
        pool.parallel_for(0, 2304, [&](int begin, int end) {
            for (int i = begin; i < end; ++i)
                result[i] += round_bf16(down.dot(route.expert, size_t(i), hidden.data())) * route.weight;
        });
    }
    for (float& x : result) x = round_bf16(x);
    return result;
}

// Group a prompt batch by expert so rows shared by multiple tokens are read
// together. Each token still uses its own router scores and combination weights.
inline void moe_forward_batch(const Checkpoint& c, int layer, const float* input,
                              float* output, size_t tokens, ThreadPool& pool) {
    require(layer >= 0 && layer < 24 && input && output && tokens > 0 && tokens <= 8192, "Invalid batched MoE input");
    const auto root = "model.llm.layers." + std::to_string(layer) + ".mlp.";
    const auto& router = get_tensor(c, root + "gate.weight"); const auto& bias = get_tensor(c, root + "gate.bias");
    require(router.dtype == "BF16" && router.shape == std::vector<uint64_t>({128,2304}) && bias.dtype == "F32" && bias.bytes == 128*4, "Invalid router weights");
    std::array<float,128> biases{}; std::memcpy(biases.data(), bias.data, bias.bytes);
    std::vector<float> logits(tokens * 128);
    pool.parallel_for(0, int(tokens * 128), [&](int begin, int end) {
        for (int item = begin; item < end; ++item) {
            const size_t t = size_t(item) / 128, e = size_t(item) % 128;
            const float* x = input + t * 2304; float sum = 0;
            for (size_t i = 0; i < 2304; ++i) {
                uint16_t w; std::memcpy(&w, router.data + (e * 2304 + i) * 2, 2); sum += bf16(w) * x[i];
            }
            logits[size_t(item)] = sum;
        }
    });
    struct Entry { size_t token; float weight; };
    std::array<std::vector<Entry>,128> groups;
    for (size_t t = 0; t < tokens; ++t) {
        auto selected = route_experts(logits.data() + t * 128, biases.data(), 128, 8, 8.f);
        for (auto route : selected) groups[route.expert].push_back({t, route.weight});
    }
    ExpertMatrix gate_up(c, root + "experts.w13_weight", layer < 20);
    ExpertMatrix down(c, root + "experts.w2_weight", layer < 20);
    require(gate_up.experts == 128 && gate_up.rows == 2304 && gate_up.cols == 2304 && down.experts == 128 && down.rows == 2304 && down.cols == 1152, "Invalid MoE dimensions");
    std::fill(output, output + tokens * 2304, 0.f);
    for (size_t e = 0; e < groups.size(); ++e) {
        const auto& group = groups[e]; if (group.empty()) continue;
        std::vector<float> hidden(group.size() * 1152);
        pool.parallel_for(0, 1152, [&](int begin, int end) {
            for (int row = begin; row < end; ++row) for (size_t j = 0; j < group.size(); ++j) {
                const float* x = input + group[j].token * 2304;
                float gate = round_bf16(gate_up.dot(e, size_t(row)*2, x));
                float up = round_bf16(gate_up.dot(e, size_t(row)*2+1, x));
                hidden[j*1152+row] = round_bf16(softcapped_swiglu(gate, up));
            }
        });
        pool.parallel_for(0, 2304, [&](int begin, int end) {
            for (int row = begin; row < end; ++row) for (size_t j = 0; j < group.size(); ++j)
                output[group[j].token*2304+row] += round_bf16(down.dot(e, size_t(row), hidden.data()+j*1152)) * group[j].weight;
        });
    }
    for (size_t i=0; i<tokens*2304; ++i) output[i] = round_bf16(output[i]);
}

struct MoELayerWeights {
    const uint8_t* router_w = nullptr;
    std::array<float, 128> router_bias{};
    const uint8_t* w13_data = nullptr;
    const uint8_t* w13_scales = nullptr;
    const float* w13_amax = nullptr;
    float w13_inv_den = 1.f;
    size_t w13_row_bytes = 0;
    size_t w13_scale_bytes = 0;

    const uint8_t* w2_data = nullptr;
    const uint8_t* w2_scales = nullptr;
    const float* w2_amax = nullptr;
    float w2_inv_den = 1.f;
    size_t w2_row_bytes = 0;
    size_t w2_scale_bytes = 0;
    bool nvfp4 = true;

    void init(const Checkpoint& c, int layer) {
        const auto root = "model.llm.layers." + std::to_string(layer) + ".mlp.";
        const auto& router = get_tensor(c, root + "gate.weight");
        const auto& bias = get_tensor(c, root + "gate.bias");
        require(router.dtype == "BF16" && router.shape == std::vector<uint64_t>({128, 2304}), "Invalid router weight");
        require(bias.dtype == "F32" && bias.bytes == 128 * 4, "Invalid router bias");
        router_w = router.data;
        std::memcpy(router_bias.data(), bias.data, bias.bytes);
        nvfp4 = layer < 20;

        auto load_exp = [&](const std::string& name, const uint8_t*& w_ptr, const uint8_t*& s_ptr,
                            const float*& amax_ptr, float& inv_den, size_t& row_b, size_t& scale_b) {
            const auto& w = get_tensor(c, name);
            const auto& s = get_tensor(c, name + "_scale");
            w_ptr = w.data;
            s_ptr = s.data;
            row_b = w.shape[2];
            scale_b = s.shape[2];
            if (nvfp4) {
                const auto& amax = get_tensor(c, name + "_amax");
                const auto& den = get_tensor(c, name + "_outer_scale_denominator");
                amax_ptr = reinterpret_cast<const float*>(amax.data);
                float d = 1.f;
                std::memcpy(&d, den.data, 4);
                inv_den = 1.f / d;
            }
        };
        load_exp(root + "experts.w13_weight", w13_data, w13_scales, w13_amax, w13_inv_den, w13_row_bytes, w13_scale_bytes);
        load_exp(root + "experts.w2_weight", w2_data, w2_scales, w2_amax, w2_inv_den, w2_row_bytes, w2_scale_bytes);
    }
};

// Zero-allocation single-token MoE forward with 2 parallel_fors total.
// hidden_buf must hold 8 * 1152 floats.
inline void moe_forward_fast(const MoELayerWeights& m, const float* input, float* output,
                             float* hidden_buf, ThreadPool& pool) {
    alignas(16) float logits[128];
    const uint16_t* rw = reinterpret_cast<const uint16_t*>(m.router_w);
    INKLING_CALL("moe_router", pool.parallel_for(0, 128, [&](int begin, int end) {
        for (int e = begin; e < end; ++e) {
            const uint16_t* row = rw + size_t(e) * 2304;
            float32x4_t acc0 = vdupq_n_f32(0.f), acc1 = vdupq_n_f32(0.f);
            for (int i = 0; i < 2304; i += 8) {
                uint16x8_t wu = vld1q_u16(row + i);
                acc0 = vmlaq_f32(acc0, vld1q_f32(input + i), vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(wu), 16)));
                acc1 = vmlaq_f32(acc1, vld1q_f32(input + i + 4), vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(wu), 16)));
            }
            logits[e] = vaddvq_f32(vaddq_f32(acc0, acc1));
        }
    }));

    struct Cand { size_t expert; float score; float rank; };
    Cand cands[128];
    for (size_t i = 0; i < 128; ++i) {
        float s = 1.f / (1.f + std::exp(-logits[i]));
        cands[i] = {i, s, s + m.router_bias[i]};
    }
    std::partial_sort(cands, cands + 8, cands + 128, [](const Cand& a, const Cand& b) {
        return a.rank == b.rank ? a.expert < b.expert : a.rank > b.rank;
    });
    float wsum = 1e-20f;
    for (int i = 0; i < 8; ++i) wsum += cands[i].score;
    Route routes[8];
    for (int i = 0; i < 8; ++i) routes[i] = {cands[i].expert, 8.f * cands[i].score / wsum};
    std::sort(routes, routes + 8, [](const Route& a, const Route& b) { return a.expert < b.expert; });

    alignas(16) bfloat16_t xb[2304];
    alignas(16) bfloat16_t hb[8 * 1152];
    convert_f32_to_bf16(input, xb, 2304);

    // 1st parallel_for: gate_up for all 8 experts (8 * 576 = 4608 2-pair items)
    INKLING_CALL("moe_gate_up", pool.parallel_for(0, 8 * 576, [&](int begin, int end) {
        for (int idx = begin; idx < end; ++idx) {
            const int k = idx / 576;
            const size_t pair_idx = size_t(idx % 576) * 2;
            const size_t exp = routes[k].expert;
            const size_t base = exp * 2304 + pair_idx * 2;
            const uint8_t* p0 = m.w13_data + base * m.w13_row_bytes;
            const uint8_t* s0 = m.w13_scales + base * m.w13_scale_bytes;
            float d4[4];
            if (m.nvfp4) {
                dot_nvfp4_4rows_bfdot(p0, s0, m.w13_row_bytes, m.w13_scale_bytes,
                                      m.w13_amax[exp] * m.w13_inv_den, xb, 2304, d4);
            } else {
                dot_mxfp8_4rows_bfdot(p0, s0, m.w13_row_bytes, m.w13_scale_bytes, xb, 2304, d4);
            }
            float h0 = round_bf16(softcapped_swiglu(round_bf16(d4[0]), round_bf16(d4[1])));
            float h1 = round_bf16(softcapped_swiglu(round_bf16(d4[2]), round_bf16(d4[3])));
            hidden_buf[k * 1152 + pair_idx] = h0;
            hidden_buf[k * 1152 + pair_idx + 1] = h1;
            hb[k * 1152 + pair_idx] = vcvth_bf16_f32(h0);
            hb[k * 1152 + pair_idx + 1] = vcvth_bf16_f32(h1);
        }
    }));

    // 2nd parallel_for: down projection in groups of 4 rows (576 groups * 4 = 2304)
    INKLING_CALL("moe_down", pool.parallel_for(0, 2304 / 4, [&](int g_beg, int g_end) {
        for (int grp = g_beg; grp < g_end; ++grp) {
            const int row = grp * 4;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            for (int k = 0; k < 8; ++k) {
                const size_t exp = routes[k].expert;
                const size_t base = exp * 2304 + size_t(row);
                const uint8_t* p = m.w2_data + base * m.w2_row_bytes;
                const uint8_t* s = m.w2_scales + base * m.w2_scale_bytes;
                const float w = routes[k].weight;
                float d4[4];
                if (m.nvfp4) {
                    dot_nvfp4_4rows_bfdot(p, s, m.w2_row_bytes, m.w2_scale_bytes,
                                          m.w2_amax[exp] * m.w2_inv_den, hb + k * 1152, 1152, d4);
                } else {
                    dot_mxfp8_4rows_bfdot(p, s, m.w2_row_bytes, m.w2_scale_bytes,
                                          hb + k * 1152, 1152, d4);
                }
                for (int r = 0; r < 4; ++r) acc[r] += round_bf16(d4[r]) * w;
            }
            for (int r = 0; r < 4; ++r) output[row + r] = round_bf16(acc[r]);
        }
    }));
}

// Fast batched MoE forward using preloaded MoELayerWeights, dense_bf16_batch for router,
// and 4-row x 4-token NVFP4 bfdot tiling.
inline void moe_forward_batch_fast(const MoELayerWeights& m, const float* input,
                                   float* output, size_t tokens, ThreadPool& pool) {
    if (tokens == 1) {
        std::vector<float> hbuf(8 * 1152);
        moe_forward_fast(m, input, output, hbuf.data(), pool);
        return;
    }
    std::vector<float> logits(tokens * 128);
    dense_bf16_batch(m.router_w, input, logits.data(), int(tokens), 128, 2304, pool);

    struct Entry { size_t token; float weight; };
    std::array<std::vector<Entry>, 128> groups;
    for (size_t t = 0; t < tokens; ++t) {
        auto selected = route_experts(logits.data() + t * 128, m.router_bias.data(), 128, 8, 8.f);
        for (auto route : selected) groups[route.expert].push_back({t, route.weight});
    }

    std::vector<bfloat16_t> xb(tokens * 2304);
    INKLING_CALL("moe_convert", pool.parallel_for(0, int(tokens), [&](int t_beg, int t_end) {
        for (int t = t_beg; t < t_end; ++t) {
            convert_f32_to_bf16(input + size_t(t) * 2304, xb.data() + size_t(t) * 2304, 2304);
        }
    }));

    std::fill(output, output + tokens * 2304, 0.f);

    // Two parallel sections per layer instead of two per active expert: every thread keeps one range of rows and walks all active
    // experts inside it. Experts are added to an output row in the same order as before, so the result is bit-identical.
    struct Active { size_t e; size_t hidden; };
    std::vector<Active> active;
    active.reserve(128);
    size_t hidden_rows = 0;
    for (size_t e = 0; e < groups.size(); ++e) {
        if (groups[e].empty()) continue;
        active.push_back({e, hidden_rows});
        hidden_rows += groups[e].size();
    }
    std::vector<bfloat16_t> hidden_all(hidden_rows * 1152);

    INKLING_CALL("moe_gate_up", pool.parallel_for(0, 576, [&](int g_beg, int g_end) {
        for (const auto& act : active) {
            const size_t e = act.e;
            const auto& group = groups[e];
            const size_t G = group.size();
            bfloat16_t* hidden_bf = hidden_all.data() + act.hidden * 1152;
            const float g13 = m.nvfp4 ? (m.w13_amax[e] * m.w13_inv_den) : 1.0f;
            for (int grp = g_beg; grp < g_end; ++grp) {
                const size_t pair_idx = size_t(grp) * 2;
                const size_t base = e * 2304 + pair_idx * 2;
                const uint8_t* p0 = m.w13_data + base * m.w13_row_bytes;
                const uint8_t* s0 = m.w13_scales + base * m.w13_scale_bytes;
                size_t j = 0;
                for (; j + 4 <= G; j += 4) {
                    float out4x4[16];
                    if (m.nvfp4) {
                        dot_nvfp4_4rows_4tok_bfdot(
                            p0, s0, m.w13_row_bytes, m.w13_scale_bytes, g13,
                            xb.data() + group[j].token * 2304,
                            xb.data() + group[j + 1].token * 2304,
                            xb.data() + group[j + 2].token * 2304,
                            xb.data() + group[j + 3].token * 2304,
                            2304, out4x4);
                    } else {
                        dot_mxfp8_4rows_4tok_bfdot(
                            p0, s0, m.w13_row_bytes, m.w13_scale_bytes,
                            xb.data() + group[j].token * 2304,
                            xb.data() + group[j + 1].token * 2304,
                            xb.data() + group[j + 2].token * 2304,
                            xb.data() + group[j + 3].token * 2304,
                            2304, out4x4);
                    }
                    for (size_t t = 0; t < 4; ++t) {
                        const float* d = out4x4 + t * 4;
                        float h0 = round_bf16(softcapped_swiglu(round_bf16(d[0]), round_bf16(d[1])));
                        float h1 = round_bf16(softcapped_swiglu(round_bf16(d[2]), round_bf16(d[3])));
                        hidden_bf[(j + t) * 1152 + pair_idx] = vcvth_bf16_f32(h0);
                        hidden_bf[(j + t) * 1152 + pair_idx + 1] = vcvth_bf16_f32(h1);
                    }
                }
                for (; j < G; ++j) {
                    float d4[4];
                    if (m.nvfp4) {
                        dot_nvfp4_4rows_bfdot(
                            p0, s0, m.w13_row_bytes, m.w13_scale_bytes, g13,
                            xb.data() + group[j].token * 2304, 2304, d4);
                    } else {
                        dot_mxfp8_4rows_bfdot(
                            p0, s0, m.w13_row_bytes, m.w13_scale_bytes,
                            xb.data() + group[j].token * 2304, 2304, d4);
                    }
                    float h0 = round_bf16(softcapped_swiglu(round_bf16(d4[0]), round_bf16(d4[1])));
                    float h1 = round_bf16(softcapped_swiglu(round_bf16(d4[2]), round_bf16(d4[3])));
                    hidden_bf[j * 1152 + pair_idx] = vcvth_bf16_f32(h0);
                    hidden_bf[j * 1152 + pair_idx + 1] = vcvth_bf16_f32(h1);
                }
            }
        }
    }));
    INKLING_CALL("moe_down", pool.parallel_for(0, 576, [&](int g_beg, int g_end) {
        for (const auto& act : active) {
            const size_t e = act.e;
            const auto& group = groups[e];
            const size_t G = group.size();
            const bfloat16_t* hidden_bf = hidden_all.data() + act.hidden * 1152;
            const float g2 = m.nvfp4 ? (m.w2_amax[e] * m.w2_inv_den) : 1.0f;
            for (int grp = g_beg; grp < g_end; ++grp) {
                const size_t row = size_t(grp) * 4;
                const size_t base = e * 2304 + row;
                const uint8_t* p = m.w2_data + base * m.w2_row_bytes;
                const uint8_t* s = m.w2_scales + base * m.w2_scale_bytes;
                size_t j = 0;
                for (; j + 4 <= G; j += 4) {
                    float out4x4[16];
                    if (m.nvfp4) {
                        dot_nvfp4_4rows_4tok_bfdot(
                            p, s, m.w2_row_bytes, m.w2_scale_bytes, g2,
                            hidden_bf + j * 1152,
                            hidden_bf + (j + 1) * 1152,
                            hidden_bf + (j + 2) * 1152,
                            hidden_bf + (j + 3) * 1152,
                            1152, out4x4);
                    } else {
                        dot_mxfp8_4rows_4tok_bfdot(
                            p, s, m.w2_row_bytes, m.w2_scale_bytes,
                            hidden_bf + j * 1152,
                            hidden_bf + (j + 1) * 1152,
                            hidden_bf + (j + 2) * 1152,
                            hidden_bf + (j + 3) * 1152,
                            1152, out4x4);
                    }
                    for (size_t t = 0; t < 4; ++t) {
                        float* dst = output + group[j + t].token * 2304 + row;
                        const float w = group[j + t].weight;
                        const float* d = out4x4 + t * 4;
                        for (int r = 0; r < 4; ++r) dst[r] += round_bf16(d[r]) * w;
                    }
                }
                for (; j < G; ++j) {
                    float d4[4];
                    if (m.nvfp4) {
                        dot_nvfp4_4rows_bfdot(
                            p, s, m.w2_row_bytes, m.w2_scale_bytes, g2,
                            hidden_bf + j * 1152, 1152, d4);
                    } else {
                        dot_mxfp8_4rows_bfdot(
                            p, s, m.w2_row_bytes, m.w2_scale_bytes,
                            hidden_bf + j * 1152, 1152, d4);
                    }
                    float* dst = output + group[j].token * 2304 + row;
                    const float w = group[j].weight;
                    for (int r = 0; r < 4; ++r) dst[r] += round_bf16(d4[r]) * w;
                }
            }
        }
    }));
    pool.parallel_for(0, int(tokens), [&](int t_beg, int t_end) {
        for (int t = t_beg; t < t_end; ++t) {
            float* dst = output + size_t(t) * 2304;
            for (int i = 0; i < 2304; ++i) dst[i] = round_bf16(dst[i]);
        }
    });
}
} // namespace inkling
