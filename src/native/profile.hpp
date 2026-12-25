#pragma once
#ifdef INKLING_PROFILE
#include <array>
#include <chrono>
#include <cstdio>
#include <map>
#include <string>
#endif

namespace inkling {
#ifdef INKLING_PROFILE
struct KernelProfile {
    double seconds[2][7]{};
    unsigned long long calls[2][7]{};
    double layer_seconds[2][48]{};
    unsigned long long layer_calls[2][48]{};
    int phase = 0;
    std::map<std::string, std::array<double, 2>> kernel_seconds;
    std::map<std::string, std::array<unsigned long long, 2>> kernel_calls;
    void clear() { *this = {}; }
    void print() const {
        const char* names[] = {"input_norm_gates", "qkv_projections", "relative_and_kv", "attention", "output_projection", "mlp_norm_gates", "moe_and_output"};
        for (int p = 0; p < 2; ++p)
            for (int i = 0; i < 7; ++i)
                std::printf("[profile] %s %-22s %9.3f ms calls=%llu\n", p ? "decode " : "prefill", names[i], seconds[p][i] * 1000, calls[p][i]);
        for (int p = 0; p < 2; ++p)
            for (int i = 0; i < 48; ++i)
                if (layer_calls[p][i]) std::printf("[profile layer] %s slot=%02d %9.3f ms calls=%llu\n", p ? "decode " : "prefill", i, layer_seconds[p][i] * 1000, layer_calls[p][i]);
        for (const auto& [name, times] : kernel_seconds) {
            const auto& counts = kernel_calls.at(name);
            for (int p = 0; p < 2; ++p)
                if (counts[p]) std::printf("[profile kernel] %s %-24s %9.3f ms calls=%llu\n", p ? "decode " : "prefill", name.c_str(), times[p] * 1000, counts[p]);
        }
        std::fflush(stdout);
    }
};
inline KernelProfile kernel_profile;
template<class F> inline void profile_call(const char* name, F&& fn) {
    const auto start = std::chrono::steady_clock::now();
    fn();
    auto& p = kernel_profile;
    p.kernel_seconds[name][p.phase] += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    ++p.kernel_calls[name][p.phase];
}
#define INKLING_CALL(name, ...) profile_call(name, [&] { __VA_ARGS__; })
struct ProfileSections {
    int section = -1;
    int slot;
    std::chrono::steady_clock::time_point layer_start = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point start;
    explicit ProfileSections(int cache_slot) : slot(cache_slot) {}
    void next(int n) {
        auto now = std::chrono::steady_clock::now();
        if (section >= 0) { kernel_profile.seconds[kernel_profile.phase][section] += std::chrono::duration<double>(now - start).count(); ++kernel_profile.calls[kernel_profile.phase][section]; }
        section = n; start = now;
    }
    ~ProfileSections() {
        next(-1);
        kernel_profile.layer_seconds[kernel_profile.phase][slot] += std::chrono::duration<double>(std::chrono::steady_clock::now() - layer_start).count();
        ++kernel_profile.layer_calls[kernel_profile.phase][slot];
    }
};
#define INKLING_SECTION(n) profile_sections.next(n)
#define INKLING_PROFILE_SCOPE ProfileSections profile_sections(cache_slot)
#else
#define INKLING_SECTION(n) ((void)0)
#define INKLING_PROFILE_SCOPE ((void)0)
#define INKLING_CALL(name, ...) __VA_ARGS__
#endif

} // namespace inkling
