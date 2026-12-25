#pragma once
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include "json.hpp"

namespace inkling {
inline void require(bool condition, const std::string& error) {
    if (!condition) throw std::runtime_error(error);
}
inline const minijson::Value& field(const minijson::Value& value, const char* key) {
    auto p = value.get(key); require(p != nullptr, std::string("Missing field: ") + key); return *p;
}
struct TensorView {
    std::string dtype;
    std::vector<uint64_t> shape;
    const uint8_t* data = nullptr;
    uint64_t bytes = 0;
};

enum class LoadFilter { All, MoeOnly, LlmOnly, VisionOnly };

// Windows: own one contiguous arena; the checkpoint is read explicitly, never mapped.
// Linux: map the file read-only. Its pages are page cache the kernel can drop, so 19 GB of weights cannot exhaust the RAM.
class Checkpoint {
#ifdef _WIN32
    HANDLE file_ = INVALID_HANDLE_VALUE;
#else
    size_t mapped_ = 0;
#endif
    uint8_t* base_ = nullptr;
    void close() noexcept {
#ifndef _WIN32
        if (base_) munmap(base_, mapped_);
        base_ = nullptr; mapped_ = 0;
#else
        if (base_) VirtualFree(base_, 0, MEM_RELEASE);
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
        base_ = nullptr; file_ = INVALID_HANDLE_VALUE;
#endif
    }
public:
    std::unordered_map<std::string, TensorView> tensors;
    explicit Checkpoint(const std::filesystem::path& path, bool moe_only = false)
        : Checkpoint(path, moe_only ? LoadFilter::MoeOnly : LoadFilter::All) {}
    Checkpoint(const std::filesystem::path& path, LoadFilter filter) {
        try {
#ifndef _WIN32
            const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
            require(fd >= 0, "Cannot open checkpoint: " + path.string());
            struct stat info{};
            const bool sized = fstat(fd, &info) == 0 && info.st_size >= 8;
            void* mapping = sized ? mmap(nullptr, size_t(info.st_size), PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
            ::close(fd);
            require(sized, "Invalid checkpoint length");
            require(mapping != MAP_FAILED, "Cannot map checkpoint: " + path.string());
            base_ = static_cast<uint8_t*>(mapping); mapped_ = size_t(info.st_size);
            const uint64_t size = mapped_;
            uint64_t header = 0; std::memcpy(&header, base_, 8);
            require(header > 1 && header <= 100000000 && header <= size - 8, "Invalid safetensors header size");
            std::string header_data(reinterpret_cast<const char*>(base_) + 8, size_t(header));
#else
            file_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            require(file_ != INVALID_HANDLE_VALUE, "Cannot open checkpoint: " + path.string());
            LARGE_INTEGER length{};
            require(GetFileSizeEx(file_, &length) && length.QuadPart >= 8, "Invalid checkpoint length");
            const uint64_t size = uint64_t(length.QuadPart);
            uint64_t header = 0; DWORD read = 0;
            require(ReadFile(file_, &header, 8, &read, nullptr) && read == 8, "Cannot read checkpoint header size");
            require(header > 1 && header <= 100000000 && header <= size - 8, "Invalid safetensors header size");
            std::string header_data(size_t(header), '\0');
            require(ReadFile(file_, header_data.data(), DWORD(header), &read, nullptr) && read == header, "Cannot read checkpoint header");
#endif
            auto json = minijson::parse(header_data);
            require(json.is_object(), "Invalid safetensors header");
            std::vector<std::pair<uint64_t,uint64_t>> ranges;
            std::vector<std::pair<uint64_t,std::string>> selected;
            uint64_t arena_size = 0;
            for (const auto& [name, desc] : json.obj_val) {
                if (name == "__metadata__") continue;
                TensorView view;
                auto& dtype = field(desc, "dtype"); auto& shape = field(desc, "shape"); auto& offsets = field(desc, "data_offsets");
                require(dtype.is_string() && shape.is_array() && offsets.is_array() && offsets.arr_val.size() == 2, "Invalid tensor metadata: " + name);
                view.dtype = dtype.as_string();
                uint64_t element_size = view.dtype == "F64" || view.dtype == "I64" || view.dtype == "U64" ? 8 :
                    view.dtype == "F32" || view.dtype == "I32" || view.dtype == "U32" ? 4 :
                    view.dtype == "BF16" || view.dtype == "F16" || view.dtype == "I16" ? 2 :
                    view.dtype == "F8_E4M3" || view.dtype == "F8_E5M2" || view.dtype == "F8_E8M0" || view.dtype == "U8" || view.dtype == "I8" || view.dtype == "BOOL" ? 1 : 0;
                require(element_size != 0, "Unsupported tensor dtype: " + view.dtype);
                uint64_t count = 1;
                for (const auto& dim : shape.arr_val) {
                    require(dim.is_number() && dim.as_number() >= 0 && dim.as_number() <= double(size), "Invalid tensor dimension: " + name);
                    const auto n = uint64_t(dim.as_number());
                    require(double(n) == dim.as_number() && (n == 0 || count <= size / n), "Invalid tensor dimensions: " + name);
                    view.shape.push_back(n); count *= n;
                }
                require(offsets.arr_val[0].is_number() && offsets.arr_val[1].is_number(), "Invalid tensor offsets: " + name);
                const double a = offsets.arr_val[0].as_number(), b = offsets.arr_val[1].as_number();
                require(a >= 0 && b >= a && b <= double(size - 8 - header), "Tensor range outside file: " + name);
                const uint64_t start = uint64_t(a), end = uint64_t(b);
                require(double(start) == a && double(end) == b && count <= size / element_size && end - start == count * element_size, "Tensor size mismatch: " + name);
                view.bytes = end - start;
                ranges.emplace_back(start, end);
                const bool keep = filter == LoadFilter::All ||
                    (filter == LoadFilter::MoeOnly && name.find("model.llm.layers.") == 0 && name.find(".mlp.") != std::string::npos) ||
                    (filter == LoadFilter::LlmOnly && name.find("model.llm.") == 0) ||
                    (filter == LoadFilter::VisionOnly && name.find("model.visual.") == 0);
                if (keep) {
#ifndef INKLING_TEST_MODEL
                    require(arena_size <= size - view.bytes, "Arena size overflow");
#endif
                    arena_size += view.bytes;
                    tensors.emplace(name, std::move(view));
                    selected.emplace_back(start, name);
                }
            }
#ifndef INKLING_TEST_MODEL // tests/make_test_model.py lets tensors share their data
            std::sort(ranges.begin(), ranges.end()); uint64_t end = 0;
            for (auto range : ranges) { require(range.first == end, "Overlapping or missing tensor data"); end = range.second; }
            require(end == size - 8 - header, "Unaccounted checkpoint data");
#endif
            require(arena_size > 0, "Checkpoint contains no selected tensors");
#ifndef _WIN32
            for (const auto& [start, name] : selected) tensors.at(name).data = base_ + 8 + header + start;
#else
            base_ = static_cast<uint8_t*>(VirtualAlloc(nullptr, size_t(arena_size), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
            require(base_ != nullptr, "Cannot allocate checkpoint arena (Windows error " + std::to_string(GetLastError()) + ")");
            std::sort(selected.begin(), selected.end());
            uint64_t arena_offset = 0;
            for (const auto& [start, name] : selected) {
                auto& view = tensors.at(name); view.data = base_ + arena_offset;
                LARGE_INTEGER pos; pos.QuadPart = 8 + header + start;
                require(SetFilePointerEx(file_, pos, nullptr, FILE_BEGIN), "Cannot seek checkpoint");
                uint64_t remaining = view.bytes;
                while (remaining) {
                    DWORD amount = DWORD(std::min<uint64_t>(remaining, 16 * 1024 * 1024));
                    require(ReadFile(file_, base_ + arena_offset, amount, &read, nullptr) && read == amount, "Failed to read checkpoint into arena");
                    arena_offset += read; remaining -= read;
                }
            }
#endif
        } catch (...) { close(); throw; }
    }
    Checkpoint(const Checkpoint&) = delete;
    Checkpoint& operator=(const Checkpoint&) = delete;
    ~Checkpoint() { close(); }
};
} // namespace inkling
