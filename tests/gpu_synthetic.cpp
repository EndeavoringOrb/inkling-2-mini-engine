// Checks the GPU backend without the real model: random weights of the right shapes, shared by all layers (about 3 GB of RAM).
// Compares the ways to run it (CPU experts, CPU output head, half-float window) with the plain one, and tests drafts and state copies.
// The yardstick is how much the plain way differs from itself between one batch and single tokens, which is BF16 rounding.
#include "../src/native/model.hpp"
#include <chrono>
#include <iostream>
#include <random>
using namespace inkling;

namespace {
std::vector<uint16_t> dense, ones;
std::vector<float> floats, unit;
std::vector<uint8_t> nv, nv_s, mx, mx_s;

gpu::ModelDesc make_model() {
    std::mt19937_64 rng(7);
    dense.resize(size_t(UNPADDED_VOCAB) * HIDDEN_SIZE);
    for (size_t i = 0; i < dense.size(); i += 4) {
        const uint64_t r = rng();
        for (size_t k = 0; k < 4 && i + k < dense.size(); ++k) { const uint16_t v = uint16_t(r >> (16 * k)); dense[i + k] = uint16_t((v & 0x8000) | (0x3c00 + (v & 0xff))); }
    }
    ones.assign(HIDDEN_SIZE * 4, 0x3f80);
    floats.resize(size_t(4) * HIDDEN_SIZE * 16);
    for (float& f : floats) f = float(int(rng() % 2001) - 1000) / 20000.f;
    unit.assign(Q_DIM, 1.f);
    auto fill = [&](std::vector<uint8_t>& v, size_t n) { v.resize(n); for (size_t i = 0; i + 8 <= n; i += 8) { const uint64_t r = rng(); std::memcpy(&v[i], &r, 8); } };
    const size_t rows = size_t(128) * 2304;
    fill(nv, rows * 1152 + (1 << 20)); fill(mx, rows * 2304 + (1 << 20));
    for (uint8_t& c : mx) c = uint8_t((c & 0x9f) | 0x20);
    nv_s.resize(rows * 144); for (uint8_t& s : nv_s) s = uint8_t(0x34 + rng() % 8);
    mx_s.resize(rows * 72); for (uint8_t& s : mx_s) s = uint8_t(120 + rng() % 2);
    gpu::ModelDesc md;
    for (int L = 0; L < 24; ++L) {
        auto& d = md.layers[size_t(L)];
        const uint16_t* w = dense.data() + size_t(L) * 4096;
        d.full = L % 6 == 5; d.boundary = L % 6 == 0; d.loop = L >= 6 && L < 18; d.nvfp4 = L < 20;
        d.attn_res_q = L ? floats.data() + L * 64 : nullptr; d.mlp_res_q = floats.data() + L * 96;
        d.q_norm = d.k_norm = d.v_norm = d.mlp_norm = ones.data();
        d.wq = w; d.wk = w + 1024; d.wv = w + 2048; d.wo = w + 3072; d.gate_attn = w + 512; d.sink = w + 256; d.wr = w + 128;
        d.q_scale = d.rel_scale = unit.data(); d.rel_proj = floats.data();
        d.k_conv = d.v_conv = d.attn_conv = d.mlp_conv = w + 64;
        d.k_conv_proj = w + 32; d.v_conv_proj = w + 96; d.router = w + 777 * 64;
        const size_t shift = size_t(L) * 4608; // so that layers differ
        d.w13 = (d.nvfp4 ? nv.data() : mx.data()) + shift; d.w2 = d.w13 + 2304;
        d.w13_scales = d.w2_scales = d.nvfp4 ? nv_s.data() : mx_s.data();
        // With random weights a rounding difference would soon change a route, and then everything. The bias fixes the routes, differently per layer.
        for (int e = 0; e < 128; ++e) d.router_bias[size_t(e)] = float((e * 37 + L * 11) % 128) * 4.f;
        d.w13_global.fill(0.008f); d.w2_global.fill(0.011f);
        for (auto& g : d.gates) g = {w + 640, w + 320, w + 960};
    }
    md.final_norm = ones.data(); md.unembed = dense.data(); md.final_res_q = floats.data() + 5000;
    for (int i = 0; i < 12; ++i) md.msg_queries[i] = floats.data() + i * 512;
    return md;
}
void copy_all(gpu::Backend& b, bool to_host, InferenceState& st, int len) {
    for (int i = 0; i < TOTAL_CACHE_SLOTS; ++i) {
        auto& s = st.slots[size_t(i)];
        b.copy_slot(to_host, i, len, s.k.data(), s.v.data(), SLIDING_RING, s.pages, s.k_hist.data(), s.v_hist.data(), s.attn_hist.data(), s.mlp_hist.data());
    }
}
double diff(const float* a, const float* b) { double s = 0; for (int i = 0; i < UNPADDED_VOCAB; ++i) s += std::fabs(double(a[i]) - b[i]); return s / UNPADDED_VOCAB; }
}

int main() {
    try {
        ThreadPool pool(4);
        const auto md = make_model();
        constexpr int N = 24;
        std::vector<float> x(size_t(N + 8) * HIDDEN_SIZE);
        std::mt19937 rng(3); std::normal_distribution<float> normal;
        for (float& f : x) f = normal(rng);
        auto at = [&](int t) { return x.data() + size_t(t) * HIDDEN_SIZE; };
        gpu::Host host;
        host.parallel = [&](int n, const std::function<void(int, int)>& fn) { pool.parallel_for(0, n, fn); };
        host.experts = [&](const gpu::HostJob* j, int n) { host::run_experts(j, n, pool); };
        host.batches = [&](const gpu::HostBatch* j, int n) { host::run_batches(j, n, pool); };
        host.threads = pool.size();
        host.head = [&](const float* in, int n, float* out) { host::run_head(dense.data(), in, n, out, UNPADDED_VOCAB, pool); };
        auto open = [&](bool on) {
            gpu::Options o;
            o.ctx = 4096; o.chunk = 64; o.reserve_mb = on ? 5950 : 4750; // so few cache slots that most experts have to be copied or computed on the CPU
            o.host_experts = o.host_head = o.half_window = on; o.host_share = on ? 100 : 0;
            return gpu::Backend::create(md, o, host);
        };
        const size_t V = UNPADDED_VOCAB;
        std::vector<float> batch(V), single(V), l(V * 8), m(V * 8), after(V), again(V);
        double yard = 0;
        bool ok = true;
        auto check = [&](const char* what, double d, double most) {
            const bool good = std::isfinite(d) && d <= most;
            std::cout << (good ? "ok    " : "WRONG ") << what << ": " << d << " (at most " << most << ")\n" << std::flush;
            ok = ok && good;
        };
        for (const bool on : {false, true}) {
            auto b = open(on);
            std::cout << (on ? "CPU experts, CPU head, half window\n" : "plain\n");
            b->forward(x.data(), N, 0, l.data());
            if (!on) std::copy_n(l.data(), V, batch.data());
            b->reset();
            const auto t0 = std::chrono::steady_clock::now();
            for (int t = 0; t < N; ++t) b->forward(at(t), 1, t, t + 1 == N ? m.data() : nullptr);
            std::cout << "      " << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N << " ms per single token, "
                      << b->stats().expert_host << " experts on the CPU, " << b->stats().expert_misses << " copied\n";
            if (!on) {
                std::copy_n(m.data(), V, single.data());
                yard = diff(batch.data(), single.data());
                double size = 0; for (float f : batch) size += std::fabs(f) / double(V);
                check("batch against single tokens, relative to the size of the scores", yard / size, 0.2);
            } else {
                check("batch against the plain way", diff(l.data(), batch.data()), 2 * yard);
                check("single tokens against the plain way", diff(m.data(), single.data()), 2 * yard);
            }
            // A draft of 3 tokens of which 2 are right, against running just those 2.
            b->forward(at(N), 3, N, l.data(), true);
            b->rewind(N + 2);
            b->forward(at(N + 6), 1, N + 2, after.data());
            b->reset();
            for (int t = 0; t < N; ++t) b->forward(at(t), 1, t, nullptr);
            b->forward(at(N), 1, N, m.data(), true);
            check("first row of a draft", diff(l.data(), m.data()), 2 * yard);
            b->forward(at(N + 1), 1, N + 1, m.data());
            check("second row of a draft", diff(l.data() + V, m.data()), 2 * yard);
            InferenceState st;
            copy_all(*b, true, st, N + 2);
            b->forward(at(N + 6), 1, N + 2, again.data());
            check("next token after a rewind", diff(after.data(), again.data()), 2 * yard);
            check("(a different token would give)", -diff(l.data(), again.data()), -4 * yard);
            // Through the host's memory and back nothing may change, if the same experts are computed in the same place.
            copy_all(*b, false, st, N + 2);
            b->forward(at(N + 6), 1, N + 2, after.data());
            check("state through host memory", diff(after.data(), again.data()), on ? yard : 0);
        }
        std::cout << (ok ? "passed\n" : "FAILED\n");
        return ok ? 0 : 1;
    } catch (const std::exception& e) { std::cerr << "Error: " << e.what() << "\n"; return 1; }
}
