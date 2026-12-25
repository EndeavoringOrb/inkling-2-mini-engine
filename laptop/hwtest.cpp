// RAM read bandwidth per thread count, and PCIe bandwidth with page-locked memory. Prints one "name value" line per result.
// hwtest [--no-gpu]
#include <cuda_runtime.h>
#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static void ram_read() {
    const size_t bytes = size_t(2) << 30;  // far larger than any cache
    auto* data = static_cast<uint8_t*>(std::aligned_alloc(64, bytes));
    if (!data) { std::printf("ram_error no_memory\n"); return; }
    const int cores = std::max(1u, std::thread::hardware_concurrency());
    const auto in_parallel = [&](int n, auto&& fn) {
        std::vector<std::thread> pool;
        for (int t = 0; t < n; ++t) pool.emplace_back([&, t] { fn(data + bytes / n / 64 * 64 * t, bytes / n / 64 * 64); });
        for (auto& th : pool) th.join();
    };
    in_parallel(cores, [](uint8_t* p, size_t n) { std::memset(p, 1, n); });
    for (int n : {1, 4, 8, 12, 16}) {
        if (n > cores) break;
        double best = 0;
        for (int round = 0; round < 4; ++round) {
            const double t0 = now();
            in_parallel(n, [](uint8_t* p, size_t len) {
                __m256i a = _mm256_setzero_si256(), b = a;
                for (size_t i = 0; i < len; i += 64) {
                    a = _mm256_xor_si256(a, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + i)));
                    b = _mm256_xor_si256(b, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + i + 32)));
                }
                volatile int keep = _mm256_extract_epi32(_mm256_xor_si256(a, b), 0);
                (void)keep;
            });
            best = std::max(best, double(bytes / n / 64 * 64 * n) / (now() - t0) / 1e9);
        }
        std::printf("ram_read_gb_s_%d_threads %.1f\n", n, best);
    }
    std::free(data);
}

static bool pcie() {
    const size_t bytes = size_t(256) << 20;
    void *host = nullptr, *card = nullptr;
    if (cudaHostAlloc(&host, bytes, cudaHostAllocDefault) != cudaSuccess || cudaMalloc(&card, bytes) != cudaSuccess) {
        std::printf("pcie_error %s\n", cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    std::memset(host, 1, bytes);
    for (const bool up : {true, false}) {
        double best = 0;
        for (int round = 0; round < 12; ++round) {  // the first rounds wake the link up
            const double t0 = now();
            const cudaError_t e = up ? cudaMemcpy(card, host, bytes, cudaMemcpyHostToDevice) : cudaMemcpy(host, card, bytes, cudaMemcpyDeviceToHost);
            if (e != cudaSuccess) { std::printf("pcie_error %s\n", cudaGetErrorString(e)); return false; }
            best = std::max(best, double(bytes) / (now() - t0) / 1e9);
        }
        std::printf("%s %.1f\n", up ? "pcie_ram_to_card_gb_s" : "pcie_card_to_ram_gb_s", best);
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) std::printf("card_free_mib_during_test %zu\n", free_b >> 20);
    cudaFree(card);
    cudaFreeHost(host);
    return true;
}

int main(int argc, char** argv) {
    ram_read();
    if (argc > 1 && !std::strcmp(argv[1], "--no-gpu")) return 0;
    return pcie() ? 0 : 1;
}
