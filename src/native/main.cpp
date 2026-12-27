#include "server.hpp"
#include "platform.hpp"
#include "checkpoint.hpp"
#include "numeric.hpp"
#include "moe.hpp"
#include "dense.hpp"
#include "model.hpp"
#include "mtp.hpp"
#include "tokenizer.hpp"
#include <array>
#include <cmath>
#include <iostream>
#include <map>
#include <iomanip>
#include <chrono>
#include <memory>

static const inkling::TensorView& tensor(const inkling::Checkpoint& c, const std::string& name) {
    auto it = c.tensors.find(name);
    inkling::require(it != c.tensors.end(), "Missing tensor: " + name);
    return it->second;
}
static void check_expert(const std::filesystem::path& path, int layer, size_t expert, size_t row) {
    using namespace inkling;
    require(layer >= 0 && layer < 24, "Invalid layer");
    Checkpoint c{path};
    const std::string prefix = "model.llm.layers." + std::to_string(layer) + ".mlp.experts.w13_weight";
    const auto& w = tensor(c, prefix); const auto& s = tensor(c, prefix + "_scale");
    require(w.shape.size() == 3 && s.shape.size() == 3 && expert < w.shape[0] && row < w.shape[1] && s.shape[0] == w.shape[0] && s.shape[1] == w.shape[1], "Unexpected expert dimensions");
    const bool nvfp4 = layer < 20;
    require(w.dtype == (nvfp4 ? "U8" : "F8_E4M3") && s.dtype == (nvfp4 ? "F8_E4M3" : "U8"), "Unexpected expert dtype");
    const size_t cols = size_t(w.shape[2]) * (nvfp4 ? 2 : 1), index = expert * w.shape[1] + row;
    require(cols % (nvfp4 ? 16 : 32) == 0 && s.shape[2] == cols / (nvfp4 ? 16 : 32), "Unexpected block scale shape");
    std::vector<float> x(cols);
    for (size_t i = 0; i < cols; ++i) x[i] = float(int(i % 17) - 8) / 8.f;
    float result;
    if (nvfp4) {
        const auto& a = tensor(c, prefix + "_amax"); const auto& d = tensor(c, prefix + "_outer_scale_denominator");
        require(a.dtype == "F32" && a.bytes == w.shape[0]*4 && d.dtype == "F32" && d.bytes == 4, "Unexpected expert scale");
        float am, den; std::memcpy(&am, a.data + expert * 4, 4); std::memcpy(&den, d.data, 4);
        require(std::isfinite(am) && std::isfinite(den) && den != 0.f, "Invalid expert scale");
        result = dot_nvfp4(w.data + index * w.shape[2], s.data + index * s.shape[2], am / den, x.data(), cols);
    } else result = dot_mxfp8(w.data + index * w.shape[2], s.data + index * s.shape[2], x.data(), cols);
    std::cout << std::setprecision(9) << result << "\n";
}

// Runs several token sequences through the CPU engine and the GPU backend, each as a batch and token by token, and compares the logits
// of the last token. BF16 rounding makes even the CPU engine differ from itself between the two ways, so that difference, averaged
// over the sequences, is the yardstick for the GPU.
static int check_gpu(const std::filesystem::path& model_dir, int tokens, int samples, int threads) {
    using namespace inkling;
    Tokenizer tok{model_dir / "tokenizer.json"};
    ThreadPool pool(threads);
    InklingModel gpu{model_dir / "model-00001-of-00001.safetensors", &pool};
    require(gpu.on_gpu(), "This build or command line has no GPU backend");
    require(tokens > 0 && samples > 0, "Invalid --check-gpu arguments");
    InklingModel cpu{model_dir / "model-00001-of-00001.safetensors"};
    const std::string text = "The lighthouse keeper counted the ships each evening and wrote their names in a green book. In 1893 a storm took the "
                             "lamp, so she lit 14 fires along the cliff. def total(xs): return sum(x * x for x in xs) # squares. Der Zug nach Bern "
                             "hat heute zwanzig Minuten Verspaetung. Water boils at a lower temperature on a mountain because the air pressure is "
                             "lower there. SELECT name, age FROM people WHERE age > 30 ORDER BY name; ";
    const std::vector<int> unit = tok.encode(text);
    auto best = [](const std::vector<float>& l) { return int(std::max_element(l.begin(), l.end()) - l.begin()); };
    auto diff = [](const std::vector<float>& x, const std::vector<float>& y) {
        double sum = 0;
        for (size_t i = 0; i < x.size(); ++i) sum += std::fabs(double(x[i]) - y[i]);
        return sum / double(x.size());
    };
    double cpu_self = 0, gpu_self = 0, single = 0, batch = 0;
    int top_cpu = 0, top_gpu = 0;
    bool same = true;
    InferenceState a, b;
    for (int s = 0; s < samples; ++s) {
        std::vector<int> ids(static_cast<size_t>(tokens));
        for (int i = 0; i < tokens; ++i) ids[size_t(i)] = unit[(size_t(s) * 17 + size_t(i)) % unit.size()];
        auto run = [&](const InklingModel& m, InferenceState& st, bool one_by_one) {
            st.reset();
            if (one_by_one) for (int i = 0; i < tokens; ++i) m.forward_token(ids[size_t(i)], i, st, pool, i + 1 == tokens);
            else m.forward_tokens(ids.data(), tokens, 0, st, pool);
            return st.logits;
        };
        const auto cs = run(cpu, a, true), cb = run(cpu, a, false), gs = run(gpu, b, true), gb = run(gpu, b, false);
        const double d[4] = {diff(cs, cb), diff(gs, gb), diff(cs, gs), diff(cb, gb)};
        cpu_self += d[0] / samples; gpu_self += d[1] / samples; single += d[2] / samples; batch += d[3] / samples;
        top_cpu += best(cs) == best(cb); top_gpu += best(cs) == best(gs);
        std::cout << "sample " << s + 1 << ": CPU self " << d[0] << ", GPU self " << d[1] << ", CPU/GPU single " << d[2] << ", CPU/GPU batch " << d[3]
                  << ", top " << best(cs) << " " << best(cb) << " " << best(gs) << " " << best(gb) << "\n" << std::flush;
        // Through the host's memory and back, as the server's prompt cache does: the next token must not change at all.
        gpu.sync_to_host(b);
        InferenceState c;
        c.slots = b.slots; c.pos = b.pos;
        gpu.forward_token(best(gb), tokens, b, pool);
        const std::vector<float> direct = b.logits;
        gpu.sync_to_host(b);
        gpu.forward_token(best(gb), tokens, c, pool);
        gpu.sync_to_host(c);
        same = same && direct == c.logits;
    }
    const double worst = std::max({gpu_self, single, batch});
    const bool ok = std::isfinite(worst) && worst <= std::max(0.02, 1.5 * cpu_self) && top_gpu >= top_cpu - 1 && same;
    std::cout << "mean logit difference: CPU self " << cpu_self << ", GPU self " << gpu_self << ", CPU/GPU single " << single << ", CPU/GPU batch " << batch
              << "\nsame top token: CPU self " << top_cpu << "/" << samples << ", CPU/GPU " << top_gpu << "/" << samples
              << "\nstate through host memory: " << (same ? "identical" : "DIFFERENT")
              << "\n" << gpu.gpu_summary() << "\n" << (ok ? "GPU check passed" : "GPU check FAILED") << "\n";
    return ok ? 0 : 1;
}

#ifdef INKLING_HOST_EXPERTS
// The AVX2 expert against the scalar reference, for both formats and for 1 to 5 tokens.
static void check_host_experts() {
    using namespace inkling;
    constexpr size_t H = 2304, EH = 1152;
    ThreadPool pool(3);
    std::mt19937 rng(5);
    for (const bool nv : {true, false}) {
        std::vector<uint8_t> w13(H * (nv ? H / 2 : H)), s13(H * (nv ? H / 16 : H / 32)), w2(H * (nv ? EH / 2 : EH)), s2(H * (nv ? EH / 16 : EH / 32));
        for (auto* w : {&w13, &w2}) for (uint8_t& c : *w) { c = uint8_t(rng()); if (!nv && (c & 0x7f) >= 0x60) c &= 0x9f; }
        for (auto* s : {&s13, &s2}) for (uint8_t& c : *s) c = uint8_t(nv ? 0x30 + rng() % 16 : 118 + rng() % 3);
        const float g13 = nv ? 0.004f : 1.f, g2 = nv ? 0.006f : 1.f;
        constexpr int T = 5;
        std::vector<float> x(T * H), y(T * H), hidden(EH);
        for (float& f : x) f = round_bf16(float(int(rng() % 4001) - 2000) / 1000.f);
        const float* in[T]; float* out[T];
        for (int t = 0; t < T; ++t) { in[t] = &x[size_t(t) * H]; out[t] = &y[size_t(t) * H]; }
        const gpu::HostJob jobs[2] = {{nv, w13.data(), s13.data(), w2.data(), s2.data(), g13, g2, 4, in, out}, {nv, w13.data(), s13.data(), w2.data(), s2.data(), g13, g2, 1, in + 4, out + 4}};
        host::run_experts(jobs, 2, pool);
        for (int t = 0; t < T; ++t) {
            auto dot = [&](const std::vector<uint8_t>& w, const std::vector<uint8_t>& s, size_t row, size_t cols, float g, const float* v) {
                double sum = 0;
                for (size_t i = 0; i < cols; ++i)
                    sum += nv ? double(fp4_e2m1(i % 2 ? w[(row * cols + i) / 2] >> 4 : w[(row * cols + i) / 2] & 15)) * fp8_e4m3(s[(row * cols + i) / 16]) * v[i]
                              : double(fp8_e4m3(w[row * cols + i])) * fp8_e8m0(s[(row * cols + i) / 32]) * v[i];
                return round_bf16(float(sum * g));
            };
            for (size_t i = 0; i < EH; ++i) hidden[i] = round_bf16(softcapped_swiglu(dot(w13, s13, 2 * i, H, g13, in[t]), dot(w13, s13, 2 * i + 1, H, g13, in[t])));
            double error = 0, size = 0;
            for (size_t r = 0; r < H; ++r) { const float want = dot(w2, s2, r, EH, g2, hidden.data()); error += std::fabs(double(want) - out[t][r]); size += std::fabs(want); }
            require(size > 0 && error / size < 2e-3, "Host expert");
        }
        // The path for many tokens against the one above, which is compared with the reference
        std::vector<float> many(20 * H), want(20 * H);
        std::vector<uint16_t> got(20 * H);
        std::vector<int> entries;
        std::vector<const float*> from; std::vector<float*> to;
        for (float& f : many) f = float(int(rng() % 4001) - 2000) / 1000.f;
        for (size_t t = 0; t < 20; ++t) { entries.push_back(int((19 - t) * 8 + t % 8)); from.push_back(&many[(19 - t) * H]); to.push_back(&want[t * H]); }
        for (const int n : {1, 7, 13, 20}) {
            const gpu::HostJob job{nv, w13.data(), s13.data(), w2.data(), s2.data(), g13, g2, n, from.data(), to.data()};
            const gpu::HostBatch batch{nv, w13.data(), s13.data(), w2.data(), s2.data(), g13, g2, n, entries.data(), many.data(), got.data()};
            host::run_experts(&job, 1, pool);
            host::run_batches(&batch, 1, pool);
            double error = 0, size = 0;
            for (size_t i = 0; i < size_t(n) * H; ++i) { error += std::fabs(double(bf16(got[i])) - want[i]); size += std::fabs(want[i]); }
            require(size > 0 && error / size < 2e-3, "Host expert batch");
        }
    }
    std::vector<uint16_t> w(300 * H);
    for (uint16_t& v : w) v = uint16_t(0x3c00 | (rng() & 0x80ff));
    std::vector<float> x(3 * H), y(3 * 300);
    for (float& f : x) f = round_bf16(float(int(rng() % 4001) - 2000) / 1000.f);
    host::run_head(w.data(), x.data(), 3, y.data(), 300, pool);
    for (size_t t = 0; t < 3; ++t) for (size_t r = 0; r < 300; ++r) {
        double sum = 0;
        for (size_t i = 0; i < H; ++i) sum += double(bf16(w[r * H + i])) * x[t * H + i];
        require(std::fabs(30 * std::tanh(sum / 30) - y[t * 300 + r]) < 1e-3, "Host output head");
    }
}
#endif

static void self_test() {
    using namespace inkling;
    require(fp4_e2m1(7) == 6.f && fp4_e2m1(15) == -6.f, "FP4 decode");
    require(fp8_e4m3(0x38) == 1.f && fp8_e4m3(0x7e) == 448.f && std::isnan(fp8_e4m3(0x7f)), "FP8 decode");
    require(fp8_e8m0(127) == 1.f && fp8_e8m0(128) == 2.f && std::isnan(fp8_e8m0(255)), "E8M0 decode");
    require(bf16(0x3f80) == 1.f, "BF16 decode");
    std::array<uint8_t, 8> q4{}; q4.fill(0x21);
    std::array<uint8_t, 1> s4{0x38};
    std::array<float, 16> x4{}; x4.fill(1.f);
    require(dot_nvfp4(q4.data(), s4.data(), .5f, x4.data(), x4.size()) == 6.f, "NVFP4 dot");
    std::array<uint8_t, 32> varied_q{}; std::array<uint8_t, 4> varied_s{0x38, 0x30, 0x40, 0x28};
    std::array<float, 64> varied_x{}; float expected = 0.f;
    for (size_t i = 0; i < varied_q.size(); ++i) varied_q[i] = uint8_t((i * 37) & 255);
    for (size_t i = 0; i < varied_x.size(); ++i) {
        varied_x[i] = float(int(i % 13) - 6) / 8.f;
        const uint8_t code = i % 2 ? varied_q[i / 2] >> 4 : varied_q[i / 2] & 15;
        expected += fp4_e2m1(code) * varied_x[i] * fp8_e4m3(varied_s[i / 16]);
    }
    require(std::fabs(dot_nvfp4(varied_q.data(), varied_s.data(), 1.f, varied_x.data(), varied_x.size()) - expected) < 1e-5f, "NVFP4 varied dot");
    std::array<uint8_t, 32> q8{}; q8.fill(0x38);
    std::array<uint8_t, 1> s8{128};
    std::array<float, 32> x8{}; x8.fill(.5f);
    require(dot_mxfp8(q8.data(), s8.data(), x8.data(), x8.size()) == 32.f, "MXFP8 dot");
    const float logits[] = {0.f, 0.f, 0.f};
    const float bias[] = {0.f, -.2f, .2f};
    const auto routes = route_experts(logits, bias, 3, 2, 8.f);
    require(routes[0].expert == 2 && routes[1].expert == 0 && routes[0].weight == 4.f && routes[1].weight == 4.f, "Expert routing");
    require(softcapped_swiglu(0.f, 5.f) == 0.f, "Expert activation");
    const uint16_t dense_weight[] = {0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0};
    const float dense_input[] = {1, 1, 1, 1, 1}; float dense_output[1];
    ThreadPool single(1);
    dense_bf16(reinterpret_cast<const uint8_t*>(dense_weight), dense_input, dense_output, 1, 5, single);
    require(dense_output[0] == 15.f, "BF16 dense dot");
    float norm_output[5]; rms_norm(dense_input, nullptr, norm_output, 5);
    require(std::fabs(norm_output[0] - 1.f) < 1e-5f, "RMS norm");
    float history[] = {1.f, 2.f, 3.f}; const float taps[] = {1.f, 2.f, 3.f, 4.f};
    const float next[] = {4.f}; float conv[1]; shortconv4(next, taps, history, conv, 1);
    require(std::fabs(conv[0] - 34.f / std::sqrt(5.f)) < 1e-5f && history[0] == 2 && history[1] == 3 && history[2] == 4, "Causal convolution");
    std::array<uint8_t, 4> px_rgba{255, 0, 128, 255};
    DecodedImage tiny{1, 1, {px_rgba[0], px_rgba[1], px_rgba[2], px_rgba[3]}};
    auto prep = preprocess_rgba_image(tiny);
    require(prep.rows == 1 && prep.cols == 1 && prep.patches.size() == 4 * 1200, "Vision preprocess shape");
    require(std::fabs(prep.patches[0] - 1.f) < 1e-5f && std::fabs(prep.patches[1] + 1.f) < 1e-5f, "Vision preprocess pixel");
    auto b64 = decode_base64("SGVsbG8=");
    require(b64.size() == 5 && std::string(b64.begin(), b64.end()) == "Hello", "Base64 decode");
    SlotCache slot;
    slot.init(true);
    slot.prepare_write(0, KV_PAGE + 8);
    slot.k_at(KV_PAGE + 3)[5] = 1.f; slot.v_at(KV_PAGE + 3)[5] = 2.f;
    SlotCache copy = slot;
    copy.prepare_write(KV_PAGE + 3, KV_PAGE + 4);
    copy.k_at(KV_PAGE + 3)[5] = 3.f;
    require(slot.k_at(KV_PAGE + 3)[5] == 1.f && copy.k_at(KV_PAGE + 3)[5] == 3.f && copy.v_at(KV_PAGE + 3)[5] == 2.f, "A shared page is duplicated before writing");
    require(slot.pages.size() == 2 && slot.pages[0] == copy.pages[0] && slot.pages[1] != copy.pages[1], "Untouched pages stay shared");
#ifdef INKLING_HOST_EXPERTS
    check_host_experts();
#endif
    std::cout << "Numeric self-test passed\n";
}
int main(int argc, char** argv) {
    inkling::disable_ecoqos();
    try {
        // Options of the GPU backend, accepted anywhere on the command line.
        auto& gpu = inkling::gpu_config;
        int kept = 1;
        for (int i = 1; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--cpu") gpu.enabled = false;
            else if (flag == "--ctx" && i + 1 < argc) gpu.ctx = std::stoi(argv[++i]);
            else if (flag == "--chunk" && i + 1 < argc) gpu.chunk = std::stoi(argv[++i]);
            else if (flag == "--vram-reserve" && i + 1 < argc) gpu.reserve_mb = std::stoi(argv[++i]);
            else if (flag == "--host-experts" && i + 1 < argc) gpu.host_experts = std::stoi(argv[++i]);
            else if (flag == "--host-head" && i + 1 < argc) gpu.host_head = std::stoi(argv[++i]);
            else if (flag == "--half-window" && i + 1 < argc) gpu.half_window = std::stoi(argv[++i]);
            else if (flag == "--host-tokens" && i + 1 < argc) gpu.host_tokens = std::stoi(argv[++i]);
            else if (flag == "--host-share" && i + 1 < argc) gpu.host_share = std::stoi(argv[++i]);
            else if (flag == "--pin-experts") gpu.pin_experts = true;
            else argv[kept++] = argv[i];
        }
        argc = kept;
        argv[argc] = nullptr;
        // With the GPU, threads copy experts and encode images. If they also compute experts, one per physical core is best.
        const int default_threads = !gpu.enabled ? 12 : gpu.host_experts != 0 ? std::clamp(int(std::thread::hardware_concurrency()) / 2, 4, 8) : 4;
        if (argc >= 2 && std::string(argv[1]) == "--check-gpu") {
            return check_gpu(argc >= 3 ? argv[2] : "model", argc >= 4 ? std::stoi(argv[3]) : 24, argc >= 5 ? std::stoi(argv[4]) : 8, default_threads);
        }
        if (argc == 2 && std::string(argv[1]) == "--self-test") { self_test(); return 0; }
        if (argc == 2 && std::string(argv[1]) == "--bench-nvfp4") {
            std::array<uint8_t,1152> w{}; std::array<uint8_t,144> s{}; std::array<float,2304> x{};
            for (size_t i=0; i<w.size(); ++i) w[i]=uint8_t(i*37);
            s.fill(0x38); for (size_t i=0; i<x.size(); ++i) x[i]=float(int(i%17)-8)/8;
            float checksum=0; auto start=std::chrono::steady_clock::now();
            for (int i=0;i<10000;++i) { checksum += inkling::dot_nvfp4(w.data(),s.data(),1.f,x.data(),x.size()); x[i%x.size()] += 0.000001f; }
            double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            std::cout << "10000 NVFP4 row dots: " << elapsed << " s; checksum " << checksum << "\n"; return 0;
        }
        if (argc == 6 && std::string(argv[1]) == "--check-expert") {
            check_expert(argv[2], std::stoi(argv[3]), std::stoull(argv[4]), std::stoull(argv[5])); return 0;
        }
        if (argc == 4 && std::string(argv[1]) == "--check-moe") {
            inkling::Checkpoint checkpoint{std::filesystem::path(argv[2]), true};
            std::vector<float> input(2304);
            for (size_t i = 0; i < input.size(); ++i) input[i] = float(int(i % 17) - 8) / 32.f;
            ThreadPool pool(10);
            auto output = inkling::moe_forward(checkpoint, std::stoi(argv[3]), input, pool);
            std::cout << std::setprecision(9) << "[";
            for (size_t i = 0; i < output.size(); ++i) std::cout << (i ? "," : "") << output[i];
            std::cout << "]\n"; return 0;
        }
        if (argc == 4 && std::string(argv[1]) == "--check-moe-batch") {
            inkling::Checkpoint checkpoint{std::filesystem::path(argv[2]), true}; ThreadPool pool(10);
            std::vector<float> input(2*2304), output(2*2304);
            for (size_t i=0;i<input.size();++i) input[i]=float(int((i*7)%17)-8)/32.f;
            auto t0 = std::chrono::steady_clock::now();
            inkling::moe_forward_batch(checkpoint, std::stoi(argv[3]), input.data(), output.data(), 2, pool);
            double batch_time = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
            t0 = std::chrono::steady_clock::now();
            float max_error=0;
            for (int t=0;t<2;++t) {
                std::vector<float> one(input.begin()+t*2304,input.begin()+(t+1)*2304);
                auto expected=inkling::moe_forward(checkpoint, std::stoi(argv[3]), one, pool);
                for (size_t i=0;i<2304;++i) max_error=std::max(max_error,std::fabs(output[t*2304+i]-expected[i]));
            }
            double separate_time = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
            std::cout << "Batched versus individual maximum error: " << max_error << "; times " << batch_time << " s and " << separate_time << " s\n";
            inkling::require(max_error == 0, "Batched MoE mismatch"); return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--test-tokenizer") {
            inkling::Tokenizer tok{std::filesystem::path(argv[2])};
            minijson::Value msgs;
            msgs.type = minijson::Type::Array;
            minijson::Value m;
            m["role"] = "user";
            m["content"] = "Hi";
            msgs.push_back(m);
            std::string formatted = inkling::apply_chat_template(msgs, nullptr, "none", true);
            auto ids = tok.encode(formatted);
            std::cout << "Formatted: " << formatted << "\nIDs (" << ids.size() << "): [";
            for (size_t i = 0; i < ids.size(); ++i) std::cout << (i ? "," : "") << ids[i];
            std::cout << "]\nDecoded: " << tok.decode(ids, false) << "\n";
            const std::vector<int> expected = {200002,200004,34182,279,154554,150628,25,220,15,200010,200000,200004,4896,200010};
            inkling::require(ids == expected, "Tokenizer IDs mismatch vs hi-transformers.json");
            std::cout << "Tokenizer test passed!\n";
            return 0;
        }
        if (argc == 4 && std::string(argv[1]) == "--score-ref") {
            auto t0 = std::chrono::steady_clock::now();
            inkling::InklingModel model{std::filesystem::path(argv[2])};
            double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "Loaded model in " << load_s << " s\n";
            std::ifstream ifs(argv[3]);
            inkling::require(ifs.is_open(), "Cannot open reference file");
            std::ostringstream ss; ss << ifs.rdbuf();
            auto ref = minijson::parse(ss.str());
            const auto& in_ids = ref.get("input_ids")->arr_val;
            inkling::InferenceState state;
            ThreadPool pool(8);
            auto t1 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < in_ids.size(); ++i) {
                int tid = int(in_ids[i].as_int());
                bool is_last = (i + 1 == in_ids.size());
                model.forward_token(tid, int(i), state, pool, is_last);
            }
            double fwd_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            int best_id = 0;
            float best_val = state.logits[0];
            for (int i = 1; i < inkling::UNPADDED_VOCAB; ++i) {
                if (state.logits[i] > best_val) { best_val = state.logits[i]; best_id = i; }
            }
            std::cout << "Prefill (" << in_ids.size() << " tokens) in " << fwd_s << " s (" << (in_ids.size() / fwd_s) << " tok/s)\n";
            std::cout << "Top-1 token: " << best_id << " (logit=" << best_val << "), expected: "
                      << int(ref.get("output_ids")->arr_val[0].as_int()) << "\n";
            const auto& top_ref = ref.get("top_logits")->arr_val[0].arr_val;
            for (size_t k = 0; k < std::min<size_t>(5, top_ref.size()); ++k) {
                int ref_id = int(top_ref[k].arr_val[0].as_int());
                double ref_logit = top_ref[k].arr_val[1].as_number();
                std::cout << "  rank " << k << " id=" << ref_id << " ref=" << ref_logit << " native=" << state.logits[ref_id] << "\n";
            }
            inkling::require(best_id == int(ref.get("output_ids")->arr_val[0].as_int()), "Top-1 token mismatch!");
            return 0;
        }
        if (argc >= 4 && std::string(argv[1]) == "--check-vision") {
            inkling::Checkpoint ckpt{std::filesystem::path(argv[2]), inkling::LoadFilter::VisionOnly};
            inkling::VisionModel vision;
            vision.init(ckpt);
            auto img = inkling::decode_image_url(argv[3]);
            auto prep = inkling::preprocess_rgba_image(img);
            ThreadPool pool(10);
            auto t0 = std::chrono::steady_clock::now();
            auto embeds = vision.encode(prep, pool);
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cerr << "Vision encoded (" << img.width << "x" << img.height << " -> "
                      << prep.rows << "x" << prep.cols << " tokens) in " << dt << " s\n";
            std::ostream* out_stream = &std::cout;
            std::ofstream ofs;
            if (argc >= 5) {
                ofs.open(argv[4]);
                inkling::require(ofs.is_open(), "Cannot open output JSON");
                out_stream = &ofs;
            }
            *out_stream << std::setprecision(9) << "{\"rows\":" << prep.rows << ",\"cols\":" << prep.cols
                        << ",\"patches\":[";
            for (size_t i = 0; i < prep.patches.size(); ++i) *out_stream << (i ? "," : "") << prep.patches[i];
            *out_stream << "],\"embeds\":[";
            for (size_t i = 0; i < embeds.size(); ++i) *out_stream << (i ? "," : "") << embeds[i];
            *out_stream << "]}\n";
            return 0;
        }
        if (argc >= 5 && std::string(argv[1]) == "--score-vision-ref") {
            inkling::Tokenizer tok{std::filesystem::path(argv[2]).parent_path() / "tokenizer.json"};
            inkling::InklingModel model{std::filesystem::path(argv[2])};
            std::ifstream ifs(argv[4]);
            inkling::require(ifs.is_open(), "Cannot open reference file");
            std::ostringstream ss; ss << ifs.rdbuf();
            auto ref = minijson::parse(ss.str());
            const auto& in_ids = ref.get("input_ids")->arr_val;
            auto prep = inkling::preprocess_rgba_image(inkling::decode_image_url(argv[3]));
            ThreadPool pool(8);
            auto img_embeds = model.encode_image(prep, pool);
            const int img_toks = prep.rows * prep.cols;
            int img_pos = 0;
            inkling::InferenceState state;
            auto t1 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < in_ids.size(); ++i) {
                int tid = int(in_ids[i].as_int());
                bool is_last = (i + 1 == in_ids.size());
                if (tid == tok.image_token_id) {
                    inkling::require(img_pos < img_toks, "Image token count mismatch vs reference");
                    model.forward_embed(img_embeds.data() + size_t(img_pos) * inkling::HIDDEN_SIZE, int(i), state, pool, is_last);
                    ++img_pos;
                } else {
                    model.forward_token(tid, int(i), state, pool, is_last);
                }
            }
            inkling::require(img_pos == img_toks, "Unused image tokens vs reference");
            double fwd_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            int best_id = 0;
            float best_val = state.logits[0];
            for (int i = 1; i < inkling::UNPADDED_VOCAB; ++i) {
                if (state.logits[i] > best_val) { best_val = state.logits[i]; best_id = i; }
            }
            std::cout << "Vision+Text prefill (" << in_ids.size() << " tokens, " << img_toks << " image) in " << fwd_s << " s\n";
            std::cout << "Top-1 token: " << best_id << " (logit=" << best_val << "), expected: "
                      << int(ref.get("output_ids")->arr_val[0].as_int()) << "\n";
            const auto& top_ref = ref.get("top_logits")->arr_val[0].arr_val;
            for (size_t k = 0; k < std::min<size_t>(5, top_ref.size()); ++k) {
                int ref_id = int(top_ref[k].arr_val[0].as_int());
                double ref_logit = top_ref[k].arr_val[1].as_number();
                std::cout << "  rank " << k << " id=" << ref_id << " ref=" << ref_logit << " native=" << state.logits[ref_id] << "\n";
            }
            inkling::require(best_id == int(ref.get("output_ids")->arr_val[0].as_int()), "Top-1 token mismatch!");
            return 0;
        }
        if (argc == 3 && (std::string(argv[1]) == "--inspect" || std::string(argv[1]) == "--inspect-moe")) {
            inkling::Checkpoint checkpoint{std::filesystem::path(argv[2]), std::string(argv[1]) == "--inspect-moe"};
            std::map<std::string, uint64_t> sizes, counts;
            for (const auto& [name, tensor] : checkpoint.tensors) { sizes[tensor.dtype] += tensor.bytes; counts[tensor.dtype]++; }
            std::cout << "Tensors: " << checkpoint.tensors.size() << "\n";
            for (const auto& [dtype, bytes] : sizes) std::cout << dtype << ": " << counts[dtype] << " tensors, " << bytes << " bytes\n";
            return 0;
        }
        if (argc >= 2 && std::string(argv[1]) == "--prompt") {
            std::string prompt_text = argc >= 3 ? argv[2] : "Hi";
            std::filesystem::path model_dir = "model";
            int max_tokens = 64;
            int threads = default_threads;
            bool use_mtp = true;
            bool require_mtp = false;
            for (int i = 3; i < argc; ++i) {
                std::string flag = argv[i];
                if (flag == "--model" && i + 1 < argc) model_dir = argv[++i];
                else if (flag == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
                else if (flag == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
                else if (flag == "--mtp") { use_mtp = true; require_mtp = true; }
                else if (flag == "--no-mtp") use_mtp = false;
            }
            inkling::Tokenizer tok{model_dir / "tokenizer.json"};
            ThreadPool pool(threads);
            inkling::InklingModel model{model_dir / "model-00001-of-00001.safetensors", &pool};
            if (model.on_gpu()) {
                inkling::require(!require_mtp, "--mtp is not available on the GPU in this mode (add --cpu to use it)");
                use_mtp = false;
                std::cerr << model.gpu_summary() << "\n";
            }
            std::unique_ptr<inkling::MtpModel> mtp;
            auto mtp_path = model_dir / "mtp.safetensors";
            if (use_mtp && std::filesystem::exists(mtp_path)) {
                mtp = std::make_unique<inkling::MtpModel>(mtp_path, model, pool);
            } else if (require_mtp) {
                throw std::runtime_error("Missing MTP checkpoint: " + mtp_path.string());
            }
            minijson::Value msgs; msgs.type = minijson::Type::Array;
            minijson::Value m; m["role"] = "user"; m["content"] = prompt_text;
            msgs.push_back(m);
            auto ids = tok.encode(inkling::apply_chat_template(msgs, nullptr, "none", true));
            inkling::InferenceState state;
            inkling::MtpState mtp_state;
            auto t0 = std::chrono::steady_clock::now();
            if (mtp) {
                std::vector<float> prefill_feats(ids.size() * inkling::MTP_NUM_TARGET_LAYERS * inkling::HIDDEN_SIZE);
                model.forward_tokens(ids.data(), int(ids.size()), 0, state, pool, true, prefill_feats.data());
                mtp->store_context_kv(prefill_feats.data(), 0, int(ids.size()), mtp_state, pool);
            } else {
                model.forward_tokens(ids.data(), int(ids.size()), 0, state, pool, true);
            }
            auto t1 = std::chrono::steady_clock::now();
            std::mt19937 rng(42);
            int gen = 0;
            if (mtp) {
                int cur_tok = inkling::sample_token(state.logits.data(), inkling::UNPADDED_VOCAB, 0.0f, 1.0f, rng);
                ++gen;
                std::cout << tok.decode_token(cur_tok, false) << std::flush;
                if (cur_tok != tok.eos_id) {
                    int out_tokens[inkling::MTP_BLOCK_SIZE];
                    while (gen < max_tokens) {
                        int committed = mtp->step_verify(cur_tok, model, state, mtp_state, pool, 0.0f, 1.0f, rng, out_tokens);
                        bool stop = false;
                        for (int k = 0; k < committed && gen < max_tokens; ++k) {
                            int nt = out_tokens[k];
                            ++gen;
                            std::cout << tok.decode_token(nt, false) << std::flush;
                            if (nt == tok.eos_id) { stop = true; break; }
                        }
                        if (stop || gen >= max_tokens) break;
                        cur_tok = out_tokens[committed - 1];
                    }
                }
            } else {
                for (int s = 0; s < max_tokens; ++s) {
                    int tok_id = inkling::sample_token(state.logits.data(), inkling::UNPADDED_VOCAB, 0.0f, 1.0f, rng);
                    ++gen;
                    std::cout << tok.decode_token(tok_id, false) << std::flush;
                    if (tok_id == tok.eos_id) break;
                    if (s + 1 < max_tokens) model.forward_token(tok_id, int(ids.size()) + s, state, pool, true);
                }
            }
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            std::cout << "\n[" << gen << " tok in " << dt << " s = " << (gen / dt) << " tok/s]\n";
            if (model.on_gpu()) std::cerr << model.gpu_summary() << "\n";
            return 0;
        }
        if (argc >= 2 && std::string(argv[1]) == "--bench") {
            std::filesystem::path model_dir = "model";
            int prefill_n = 512;
            int gen_n = 16;
            int threads = default_threads;
            int warmup_n = 0;
            int rounds_n = 1;
            bool json_out = false;
            bool use_mtp = true;
            bool require_mtp = false;
            for (int i = 2; i < argc; ++i) {
                std::string flag = argv[i];
                if (flag == "--model" && i + 1 < argc) model_dir = argv[++i];
                else if (flag == "--prefill" && i + 1 < argc) prefill_n = std::stoi(argv[++i]);
                else if (flag == "--gen" && i + 1 < argc) gen_n = std::stoi(argv[++i]);
                else if (flag == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
                else if (flag == "--warmup" && i + 1 < argc) warmup_n = std::stoi(argv[++i]);
                else if (flag == "--rounds" && i + 1 < argc) rounds_n = std::stoi(argv[++i]);
                else if (flag == "--json") json_out = true;
                else if (flag == "--mtp") { use_mtp = true; require_mtp = true; }
                else if (flag == "--no-mtp") use_mtp = false;
            }
            inkling::require(prefill_n > 0 && gen_n > 0 && threads > 0 && warmup_n >= 0 && rounds_n > 0, "Invalid --bench arguments");
            auto t_load0 = std::chrono::steady_clock::now();
            inkling::Tokenizer tok{model_dir / "tokenizer.json"};
            ThreadPool pool(threads);
            inkling::InklingModel model{model_dir / "model-00001-of-00001.safetensors", &pool};
            std::unique_ptr<inkling::MtpModel> mtp;
            auto mtp_path = model_dir / "mtp.safetensors";
            if (model.on_gpu()) {
                if (use_mtp && std::filesystem::exists(mtp_path)) {
                    auto cand = std::make_unique<inkling::MtpModel>(mtp_path, model, pool);
                    if (model.attach_mtp(cand->gpu_desc())) {
                        mtp = std::move(cand);
                        std::cerr << "GPU MTP enabled\n";
                    } else {
                        inkling::require(!require_mtp, "--mtp did not fit on the GPU (add --cpu to use it)");
                        use_mtp = false;
                    }
                } else {
                    inkling::require(!require_mtp, "--mtp requires mtp.safetensors");
                    use_mtp = false;
                }
                std::cerr << model.gpu_summary() << "\n";
            } else if (use_mtp && std::filesystem::exists(mtp_path)) {
                mtp = std::make_unique<inkling::MtpModel>(mtp_path, model, pool);
            } else if (require_mtp) {
                throw std::runtime_error("Missing MTP checkpoint: " + mtp_path.string());
            }
            double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();

            minijson::Value msgs; msgs.type = minijson::Type::Array;
            minijson::Value m; m["role"] = "user";
            m["content"] = "Explain how a sparse mixture-of-experts transformer balances compute across experts during prefill and autoregressive decoding on CPU.";
            msgs.push_back(m);
            auto seed_ids = tok.encode(inkling::apply_chat_template(msgs, nullptr, "none", true));
            inkling::require(!seed_ids.empty(), "Empty seed prompt");
            std::vector<int> ids(static_cast<size_t>(prefill_n));
            for (int i = 0; i < prefill_n; ++i) ids[size_t(i)] = seed_ids[size_t(i) % seed_ids.size()];

            inkling::InferenceState state;
            inkling::MtpState mtp_state;
            std::vector<float> prefill_feats;
            if (mtp && !model.on_gpu()) prefill_feats.resize(size_t(prefill_n) * inkling::MTP_NUM_TARGET_LAYERS * inkling::HIDDEN_SIZE);

            int decode_steps = 0;  // model passes of the last round's decode: with MTP, tok/s also depends on how many drafts were accepted
            auto run_one_round = [&](double& out_pre_s, double& out_gen_s, std::vector<int>& out_ids, std::string& out_hash) {
                state.reset();
                mtp_state.reset();
                model.mtp_reset();
                auto t_pre0 = std::chrono::steady_clock::now();
                if (mtp && !model.on_gpu()) {
                    model.forward_tokens(ids.data(), prefill_n, 0, state, pool, true, prefill_feats.data());
                    mtp->store_context_kv(prefill_feats.data(), 0, prefill_n, mtp_state, pool);
                } else {
                    model.forward_tokens(ids.data(), prefill_n, 0, state, pool, true);
                }
                out_pre_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pre0).count();

                std::mt19937 rng(42);
                int cur_tok = inkling::sample_token(state.logits.data(), inkling::UNPADDED_VOCAB, 0.0f, 1.0f, rng);
                out_ids.clear();
                out_ids.reserve(size_t(gen_n) + 1);
                out_ids.push_back(cur_tok);

                decode_steps = (mtp || model.has_mtp()) ? 0 : gen_n;
                auto t_gen0 = std::chrono::steady_clock::now();
                if (model.has_mtp()) {
                    const char* sp_env = std::getenv("INKLING_MTP_SPEC");
                    const int k_spec_cfg = sp_env ? std::clamp(std::atoi(sp_env), 1, inkling::gpu::MAX_DRAFT - 1) : 7;
                    std::vector<float> rows;
                    int draft_ids[inkling::gpu::MAX_DRAFT];
                    while (out_ids.size() < size_t(gen_n) + 1) {
                        const int remain = gen_n + 1 - int(out_ids.size());
                        const int k_spec = std::min({k_spec_cfg, remain, inkling::gpu_config.ctx - state.pos - 1});
                        if (k_spec < 1) {
                            model.forward_token(cur_tok, state.pos, state, pool, true);
                            cur_tok = inkling::sample_token(state.logits.data(), inkling::UNPADDED_VOCAB, 0.0f, 1.0f, rng);
                            out_ids.push_back(cur_tok);
                            ++decode_steps;
                            continue;
                        }
                        model.mtp_draft(cur_tok, state.pos, k_spec, draft_ids);
                        int block[inkling::gpu::MAX_DRAFT];
                        block[0] = cur_tok;
                        for (int k = 0; k < k_spec; ++k) block[k + 1] = draft_ids[k];
                        const int at = state.pos;
                        model.forward_draft(block, k_spec + 1, state, rows);
                        int right = 0;
                        while (true) {
                            cur_tok = inkling::sample_token(rows.data() + size_t(right) * inkling::UNPADDED_VOCAB,
                                                            inkling::UNPADDED_VOCAB, 0.0f, 1.0f, rng);
                            out_ids.push_back(cur_tok);
                            if (out_ids.size() >= size_t(gen_n) + 1 || right == k_spec || cur_tok != block[right + 1]) break;
                            ++right;
                        }
                        const int committed = 1 + right;
                        model.rewind(state, at + committed);
                        model.mtp_commit(at, committed);
                        ++decode_steps;
                    }
                } else if (mtp) {
                    int out_tokens[inkling::MTP_BLOCK_SIZE];
                    while (out_ids.size() < size_t(gen_n) + 1) {
                        int committed = mtp->step_verify(cur_tok, model, state, mtp_state, pool, 0.0f, 1.0f, rng, out_tokens);
                        ++decode_steps;
                        for (int k = 0; k < committed && out_ids.size() < size_t(gen_n) + 1; ++k) {
                            out_ids.push_back(out_tokens[k]);
                        }
                        cur_tok = out_tokens[committed - 1];
                    }
                } else {
                    for (int s = 0; s < gen_n; ++s) {
                        model.forward_token(cur_tok, prefill_n + s, state, pool, true);
                        cur_tok = inkling::sample_token(state.logits.data(), inkling::UNPADDED_VOCAB, 0.0f, 1.0f, rng);
                        out_ids.push_back(cur_tok);
                    }
                }
                out_gen_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_gen0).count();

                uint64_t hash = 14695981039346656037ULL;
                for (int id : out_ids) {
                    hash ^= uint64_t(uint32_t(id));
                    hash *= 1099511628211ULL;
                }
                std::ostringstream hash_ss;
                hash_ss << std::hex << std::setw(16) << std::setfill('0') << hash;
                out_hash = hash_ss.str();
            };

            std::vector<int> gen_ids;
            std::string first_hash;
            if (warmup_n > 0 || rounds_n > 1) {
                std::cerr << std::setprecision(2) << std::fixed
                          << "  [bench] loaded in " << load_s << " s" << (mtp ? " (MTP)" : " (no-MTP)") << "\n" << std::flush;
            }
            for (int w = 0; w < warmup_n; ++w) {
                double wp = 0, wg = 0;
                std::string wh;
                if (warmup_n > 0 || rounds_n > 1) {
                    std::cerr << "  [bench] warmup " << (w + 1) << "/" << warmup_n << "... " << std::flush;
                }
                run_one_round(wp, wg, gen_ids, wh);
                if (warmup_n > 0 || rounds_n > 1) {
                    std::cerr << "prefill " << (prefill_n / wp) << " tok/s, decode " << (gen_n / wg) << " tok/s\n" << std::flush;
                }
            }

            std::vector<double> pre_s_list, gen_s_list, pre_tps_list, gen_tps_list;
            for (int r = 0; r < rounds_n; ++r) {
                double ps = 0, gs = 0;
                std::string rh;
                if (warmup_n > 0 || rounds_n > 1) {
                    std::cerr << "  [bench] round " << (r + 1) << "/" << rounds_n << "... " << std::flush;
                }
                run_one_round(ps, gs, gen_ids, rh);
                if (r == 0) first_hash = rh;
                else inkling::require(rh == first_hash, "Non-deterministic hash across bench rounds");
                pre_s_list.push_back(ps);
                gen_s_list.push_back(gs);
                pre_tps_list.push_back(prefill_n / ps);
                gen_tps_list.push_back(gen_n / gs);
                if (warmup_n > 0 || rounds_n > 1) {
                    std::cerr << "prefill " << pre_tps_list.back() << " tok/s, decode " << gen_tps_list.back() << " tok/s\n" << std::flush;
                }
            }

            if (model.on_gpu()) std::cerr << "  [bench] " << model.gpu_summary() << "\n";
            auto median_of = [](std::vector<double> v) {
                std::sort(v.begin(), v.end());
                size_t n = v.size();
                return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
            };
            double prefill_s = median_of(pre_s_list);
            double gen_s = median_of(gen_s_list);
            double prefill_tok_s = median_of(pre_tps_list);
            double gen_tok_s = median_of(gen_tps_list);

            if (json_out) {
                std::cout << std::setprecision(6) << std::fixed
                          << "{\"load_s\":" << load_s
                          << ",\"threads\":" << threads
                          << ",\"warmup\":" << warmup_n
                          << ",\"rounds\":" << rounds_n
                          << ",\"prefill_tokens\":" << prefill_n
                          << ",\"prefill_s\":" << prefill_s
                          << ",\"prefill_tok_s\":" << prefill_tok_s
                          << ",\"gen_tokens\":" << gen_n
                          << ",\"gen_s\":" << gen_s
                          << ",\"gen_tok_s\":" << gen_tok_s
                          << ",\"decode_steps\":" << decode_steps
                          << ",\"decode_ms_per_step\":" << (decode_steps ? 1000.0 * gen_s / decode_steps : 0.0)
                          << ",\"prefill_tok_s_rounds\":[";
                for (size_t i = 0; i < pre_tps_list.size(); ++i) std::cout << (i ? "," : "") << pre_tps_list[i];
                std::cout << "],\"gen_tok_s_rounds\":[";
                for (size_t i = 0; i < gen_tps_list.size(); ++i) std::cout << (i ? "," : "") << gen_tps_list[i];
                std::cout << "],\"output_hash\":\"" << first_hash << "\""
                          << ",\"generated_ids\":[";
                for (size_t i = 0; i < gen_ids.size(); ++i) std::cout << (i ? "," : "") << gen_ids[i];
                std::cout << "]}\n";
            } else {
                std::cout << std::setprecision(3) << std::fixed
                          << "Load: " << load_s << " s | Threads: " << threads
                          << " | Warmup: " << warmup_n << " | Rounds: " << rounds_n << "\n"
                          << "Prefill " << prefill_n << " tok: " << prefill_s << " s (" << prefill_tok_s << " tok/s median)\n"
                          << "Decode  " << gen_n << " tok @ " << prefill_n << " ctx: " << gen_s << " s (" << gen_tok_s << " tok/s median)\n"
                          << "Output hash: " << first_hash << "\n";
            }
            return 0;
        }
        // Default or --serve: start HTTP + Chat UI server
        if (argc == 1 || std::string(argv[1]) == "--serve" || std::string(argv[1]) == "--port" ||
            std::string(argv[1]) == "--host" || std::string(argv[1]) == "--model" || std::string(argv[1]) == "--threads" ||
            std::string(argv[1]) == "--mtp" || std::string(argv[1]) == "--no-mtp") {
            inkling::ServerOptions options;
            std::string host = "127.0.0.1";
            int port = 9931;
            std::filesystem::path model_dir = "model";
            int threads = default_threads;
            bool use_mtp = true;
            bool require_mtp = false;
            int idx = (argc >= 2 && std::string(argv[1]) == "--serve") ? 2 : 1;
            for (; idx < argc; ++idx) {
                std::string flag = argv[idx];
                if (flag == "--host" && idx + 1 < argc) host = argv[++idx];
                else if (flag == "--port" && idx + 1 < argc) port = std::stoi(argv[++idx]);
                else if (flag == "--model" && idx + 1 < argc) model_dir = argv[++idx];
                else if (flag == "--threads" && idx + 1 < argc) threads = std::stoi(argv[++idx]);
                else if (flag == "--mtp") { use_mtp = true; require_mtp = true; }
                else if (flag == "--no-mtp") use_mtp = false;
                else if (flag == "--no-draft") options.draft = false;
                else if (flag == "--kv-cache" && idx + 1 < argc) options.cache_dir = argv[++idx];
                else if (flag == "--kv-cache-gb" && idx + 1 < argc) options.cache_gb = std::stod(argv[++idx]);
            }
            std::cout << "Loading Inkling 2 Mini from " << model_dir << " (" << threads << " threads)...\n" << std::flush;
            auto t0 = std::chrono::steady_clock::now();
            inkling::Tokenizer tok{model_dir / "tokenizer.json"};
            ThreadPool pool(threads);
            inkling::InklingModel model{model_dir / "model-00001-of-00001.safetensors", &pool};
            if (model.on_gpu()) {
                inkling::require(!require_mtp, "--mtp is not available on the GPU in this mode (add --cpu to use it)");
                use_mtp = false;
                std::cerr << model.gpu_summary() << "\n";
            }
            std::unique_ptr<inkling::MtpModel> mtp;
            auto mtp_path = model_dir / "mtp.safetensors";
            if (use_mtp && std::filesystem::exists(mtp_path)) {
                mtp = std::make_unique<inkling::MtpModel>(mtp_path, model, pool);
            } else if (require_mtp) {
                throw std::runtime_error("Missing MTP checkpoint: " + mtp_path.string());
            }
            double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "Ready in " << load_s << " s" << (mtp ? " (MTP DSpark enabled)" : "") << "\n" << std::flush;
            uint64_t model_id = 14695981039346656037ULL; // size and beginning of the weights file, which holds the names and places of all tensors
            {
                const auto file = model_dir / "model-00001-of-00001.safetensors";
                std::vector<char> head(1 << 16);
                std::ifstream(file, std::ios::binary).read(head.data(), std::streamsize(head.size()));
                for (char c : head) model_id = (model_id ^ uint8_t(c)) * 1099511628211ULL;
                model_id ^= std::filesystem::file_size(file);
            }
            inkling::HttpServer server{model, tok, pool, mtp.get(), options, model_id};
            server.serve(host, port);
            return 0;
        }
        std::cerr << "Usage: inkling.exe [--serve] [--host 127.0.0.1] [--port 9931] [--model model] [--threads N] [--kv-cache DIR] [--kv-cache-gb 20] [--no-draft]\n"
                  << "       GPU builds: [--ctx 262144] [--chunk N (0=auto)] [--vram-reserve MB] [--cpu] [--host-experts 0|1] [--host-tokens N] [--host-share PERCENT] [--host-head 0|1]\n"
                  << "                   [--half-window 0|1] [--pin-experts] | --check-gpu MODEL_DIR [TOKENS [SAMPLES]]\n"
                  << "       inkling.exe --prompt TEXT [--max-tokens 64] | --self-test | --test-tokenizer TOKENIZER.JSON | --score-ref CKPT REF.JSON\n";
        return 2;
    } catch (const std::exception& e) { std::cerr << "Error: " << e.what() << "\n"; return 1; }
}
