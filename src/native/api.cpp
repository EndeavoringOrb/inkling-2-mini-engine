#include "moe.hpp"
#include <memory>
#include <string>

namespace {
std::unique_ptr<inkling::Checkpoint> checkpoint;
std::unique_ptr<ThreadPool> pool;
thread_local std::string error;
}
extern "C" {
__declspec(dllexport) const char* inkling_error() { return error.c_str(); }
__declspec(dllexport) int inkling_open(const wchar_t* path, int threads) {
    try {
        if (checkpoint) throw std::runtime_error("Engine already open");
        if (threads < 1 || threads > 64) throw std::runtime_error("Invalid thread count");
        checkpoint = std::make_unique<inkling::Checkpoint>(std::filesystem::path(path), true);
        pool = std::make_unique<ThreadPool>(threads);
        return 0;
    } catch (const std::exception& e) { checkpoint.reset(); error = e.what(); return 1; }
}
__declspec(dllexport) int inkling_moe(int layer, const float* input, float* output) {
    try {
        if (!checkpoint || !pool || !input || !output) throw std::runtime_error("Engine not open or null buffer");
        auto result = inkling::moe_forward(*checkpoint, layer, std::vector<float>(input, input + 2304), *pool);
        std::copy(result.begin(), result.end(), output);
        return 0;
    } catch (const std::exception& e) { error = e.what(); return 1; }
}
__declspec(dllexport) int inkling_moe_batch(int layer, int tokens, const float* input, float* output) {
    try {
        if (!checkpoint || !pool || !input || !output || tokens <= 0) throw std::runtime_error("Engine not open or invalid buffer");
        inkling::moe_forward_batch(*checkpoint, layer, input, output, size_t(tokens), *pool);
        return 0;
    } catch (const std::exception& e) { error = e.what(); return 1; }
}
__declspec(dllexport) void inkling_close() { pool.reset(); checkpoint.reset(); }
}
