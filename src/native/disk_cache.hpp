// The server's prompt cache on disk, so that a long prompt has to be read only once, also after a restart.
//
// A state is one file "<key>.state": the tokens, the sliding layers' window, the convolution histories and the last, incomplete page of
// attention history. Complete pages (1024 tokens, all 8 full layers) are files of their own, "<key of all tokens up to its end>.page", which
// all states with the same beginning share. Files appear under their final name only when complete.
#pragma once
#include "model.hpp"
#include <chrono>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace inkling {

// One prompt the server has read: everything needed to go on after its last token.
struct PromptState {
    std::vector<int> ids;
    std::vector<std::pair<int, uint64_t>> image_hashes;
    std::array<SlotCache, TOTAL_CACHE_SLOTS> slots;
    bool shared = false;    // the system prompt and tools, which every conversation starts with
    bool unfinished = false; // read while the person was still typing
};

class DiskCache {
    using Path = std::filesystem::path;
    using Clock = std::chrono::steady_clock;
    static constexpr uint64_t MAGIC = 0x31305641434b4e49ull; // "INKCAV01"
    struct Header { uint64_t magic, model; uint32_t tokens, images, half, shared; };
    struct Entry { Path file; std::vector<int> ids; std::vector<std::pair<int, uint64_t>> image_hashes; bool shared; std::filesystem::file_time_type used; };

    Path dir_;
    uint64_t limit_, model_;
    size_t page_bytes_;
    bool half_; // window values are exact half floats
    std::function<KvPage()> new_page_;
    std::vector<Entry> entries_;
    std::mutex mutex_; // entries_, queue_
    std::condition_variable wake_;
    std::deque<std::shared_ptr<const PromptState>> queue_;
    Clock::time_point quiet_since_ = Clock::now();
    bool busy_ = false, stop_ = false;
    std::thread writer_;

    static uint64_t mix(uint64_t h, uint64_t v) {
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
        return h ^ (h >> 27);
    }
    std::string key(const std::vector<int>& ids, const std::vector<std::pair<int, uint64_t>>& images, size_t n) const {
        uint64_t a = mix(model_, 1), b = mix(model_, 2);
        for (size_t i = 0; i < n; ++i) { a = mix(a, uint64_t(ids[i])); b = mix(b, uint64_t(ids[i]) * 3 + 1); }
        for (const auto& [at, hash] : images) if (size_t(at) < n) { a = mix(mix(a, uint64_t(at)), hash); b = mix(mix(b, hash), uint64_t(at)); }
        char text[40];
        std::snprintf(text, sizeof text, "%016llx%016llx", static_cast<unsigned long long>(a), static_cast<unsigned long long>(b));
        return text;
    }
    Path page_file(const std::vector<int>& ids, const std::vector<std::pair<int, uint64_t>>& images, size_t page) const {
        return dir_ / (key(ids, images, (page + 1) * KV_PAGE) + ".page");
    }

    // A file that only this user can read, written under another name first.
    struct Output {
        Path final, temp;
        std::ofstream out;
        explicit Output(const Path& p) : final(p), temp(p.string() + ".tmp") {
#ifndef _WIN32
            const int fd = ::open(temp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
            if (fd >= 0) ::close(fd);
#endif
            out.open(temp, std::ios::binary | std::ios::trunc);
        }
        void write(const void* p, size_t n) { out.write(static_cast<const char*>(p), std::streamsize(n)); }
        bool finish() {
            out.close();
            std::error_code e;
            if (out.good()) std::filesystem::rename(temp, final, e);
            if (!out.good() || e) { std::filesystem::remove(temp, e); return false; }
            return true;
        }
    };

    // The window: only the tokens a next one can see. Written as half floats when they are exactly that.
    template <class F> static void for_window(int len, F&& f) {
        for (int p = std::max(0, len - SLIDING_WINDOW); p < len;) {
            const int at = p % SLIDING_RING, n = std::min(len - p, SLIDING_RING - at);
            f(size_t(at) * KV_DIM, size_t(n) * KV_DIM);
            p += n;
        }
    }
    void write_floats(Output& o, const float* x, size_t n) const {
#ifdef __F16C__
        if (half_) {
            std::vector<uint16_t> h(n);
            for (size_t i = 0; i < n; i += 8) _mm_storeu_si128(reinterpret_cast<__m128i*>(&h[i]), _mm256_cvtps_ph(_mm256_loadu_ps(x + i), _MM_FROUND_TO_NEAREST_INT));
            o.write(h.data(), n * 2);
            return;
        }
#endif
        o.write(x, n * 4);
    }
    bool read_floats(std::ifstream& in, float* x, size_t n) const {
#ifdef __F16C__
        if (half_) {
            std::vector<uint16_t> h(n);
            in.read(reinterpret_cast<char*>(h.data()), std::streamsize(n * 2));
            for (size_t i = 0; i < n; i += 8) _mm256_storeu_ps(x + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&h[i]))));
            return in.good();
        }
#endif
        in.read(reinterpret_cast<char*>(x), std::streamsize(n * 4));
        return in.good();
    }

    bool save(const PromptState& s) {
        const size_t n = s.ids.size(), whole = n / KV_PAGE, rest = n % KV_PAGE, row = page_bytes_ / (2 * KV_PAGE);
        for (size_t p = 0; p < whole; ++p) {
            const Path file = page_file(s.ids, s.image_hashes, p);
            std::error_code e;
            if (std::filesystem::file_size(file, e) == page_bytes_ * 8 && !e) continue;
            Output o(file);
            for (const auto& slot : s.slots) if (slot.is_full) o.write(slot.pages[p].get(), page_bytes_);
            if (!o.finish()) return false;
        }
        const Path file = dir_ / (key(s.ids, s.image_hashes, n) + ".state");
        Output o(file);
        const Header h{MAGIC, model_, uint32_t(n), uint32_t(s.image_hashes.size()), half_, s.shared};
        o.write(&h, sizeof h);
        o.write(s.ids.data(), n * sizeof(int));
        for (const auto& [at, hash] : s.image_hashes) { const uint64_t v[2] = {uint64_t(at), hash}; o.write(v, sizeof v); }
        for (const auto& slot : s.slots) {
            if (slot.is_full) {
                if (rest) for (size_t part = 0; part < 2; ++part) o.write(static_cast<const char*>(slot.pages[whole].get()) + part * KV_PAGE * row, rest * row);
            } else {
                for (const auto* ring : {&slot.k, &slot.v}) for_window(int(n), [&](size_t at, size_t count) { write_floats(o, ring->data() + at, count); });
            }
            for (const auto* hist : {&slot.k_hist, &slot.v_hist, &slot.attn_hist, &slot.mlp_hist}) o.write(hist->data(), hist->size() * 4);
        }
        if (!o.finish()) return false;
        std::lock_guard<std::mutex> lock(mutex_);
        // Of a growing conversation only the newest state is of use; its pages stay.
        std::erase_if(entries_, [&](const Entry& e) {
            const bool older = !e.shared && e.ids.size() <= n && std::equal(e.ids.begin(), e.ids.end(), s.ids.begin());
            std::error_code err;
            if (older && e.file != file) std::filesystem::remove(e.file, err);
            return older || e.file == file;
        });
        entries_.push_back({file, s.ids, s.image_hashes, s.shared, std::filesystem::file_time_type::clock::now()});
        return true;
    }

    // Removes the states that were not used for longest until the rest fits, and pages that no state needs.
    void trim() {
        std::lock_guard<std::mutex> lock(mutex_);
        std::sort(entries_.begin(), entries_.end(), [](const Entry& a, const Entry& b) { return a.used > b.used; });
        std::set<Path> keep;
        uint64_t total = 0;
        std::error_code e;
        size_t kept = 0;
        for (; kept < entries_.size(); ++kept) {
            const Entry& s = entries_[kept];
            std::vector<Path> files{s.file};
            for (size_t p = 0; p < s.ids.size() / KV_PAGE; ++p) files.push_back(page_file(s.ids, s.image_hashes, p));
            uint64_t more = 0;
            for (const Path& f : files) if (!keep.count(f)) { const auto size = std::filesystem::file_size(f, e); if (!e) more += size; }
            if (kept && total + more > limit_) break;
            total += more;
            keep.insert(files.begin(), files.end());
        }
        entries_.resize(kept);
        for (const auto& item : std::filesystem::directory_iterator(dir_, e)) {
            const auto ext = item.path().extension();
            if ((ext == ".page" || ext == ".state" || ext == ".tmp") && !keep.count(item.path())) { std::error_code err; std::filesystem::remove(item.path(), err); }
        }
    }

    void write_loop() {
        std::unique_lock<std::mutex> lock(mutex_);
        while (true) {
            // Writing waits for a quiet moment: in a running task only the last of many states is worth the disk's time.
            wake_.wait_for(lock, std::chrono::seconds(1), [&] { return stop_; });
            if (queue_.empty()) { if (stop_) return; continue; }
            if (!stop_ && (busy_ || Clock::now() - quiet_since_ < std::chrono::seconds(8))) continue;
            auto next = queue_.front();
            queue_.pop_front();
            lock.unlock();
            bool ok = false;
            try { ok = save(*next); trim(); } catch (const std::exception& e) { std::cerr << "Prompt cache: " << e.what() << "\n"; }
            if (!ok) std::cerr << "Prompt cache: could not write to " << dir_ << "\n";
            next.reset();
            lock.lock();
        }
    }

public:
    // model: anything that identifies the weights and the kind of engine; states of another one are not touched by reading, but trimmed.
    DiskCache(const Path& dir, uint64_t limit, uint64_t model, size_t page_bytes, bool half, std::function<KvPage()> new_page)
        : dir_(dir), limit_(limit), model_(mix(mix(model, page_bytes), half)), page_bytes_(page_bytes), half_(half), new_page_(std::move(new_page)) {
        std::filesystem::create_directories(dir_);
        std::error_code e;
        std::filesystem::permissions(dir_, std::filesystem::perms::owner_all, e);
        for (const auto& item : std::filesystem::directory_iterator(dir_)) {
            if (item.path().extension() != ".state") continue;
            std::ifstream in(item.path(), std::ios::binary);
            Header h{};
            in.read(reinterpret_cast<char*>(&h), sizeof h);
            if (!in.good() || h.magic != MAGIC || h.model != model_ || h.tokens > (1u << 21) || h.images > h.tokens) continue;
            Entry s{item.path(), std::vector<int>(h.tokens), {}, h.shared != 0, item.last_write_time()};
            in.read(reinterpret_cast<char*>(s.ids.data()), std::streamsize(size_t(h.tokens) * sizeof(int)));
            for (uint32_t i = 0; i < h.images; ++i) { uint64_t v[2]; in.read(reinterpret_cast<char*>(v), sizeof v); s.image_hashes.emplace_back(int(v[0]), v[1]); }
            if (in.good()) entries_.push_back(std::move(s));
        }
        writer_ = std::thread([this] { write_loop(); });
    }
    ~DiskCache() { // what is still waiting gets written
        { std::lock_guard<std::mutex> lock(mutex_); stop_ = true; }
        wake_.notify_all();
        writer_.join();
    }
    size_t size() { std::lock_guard<std::mutex> lock(mutex_); return entries_.size(); }

    void set_busy(bool busy) { std::lock_guard<std::mutex> lock(mutex_); busy_ = busy; quiet_since_ = Clock::now(); }
    // Will be written when the server is idle, unless a longer state of the same conversation comes before that.
    void offer(std::shared_ptr<const PromptState> s) {
        if (s->unfinished || s->ids.size() < 256) return;
        std::lock_guard<std::mutex> lock(mutex_);
        for (const Entry& e : entries_) if (e.ids == s->ids && e.image_hashes == s->image_hashes) return;
        std::erase_if(queue_, [&](const auto& q) { return q->ids == s->ids || (!q->shared && q->ids.size() <= s->ids.size() && std::equal(q->ids.begin(), q->ids.end(), s->ids.begin())); });
        queue_.push_back(std::move(s));
        if (queue_.size() > 3) queue_.pop_front(); // they hold memory
    }

    // The longest stored state that `ids` starts with, if it is longer than `at_least` tokens and at most `at_most`; null if there is none.
    std::shared_ptr<PromptState> load(const std::vector<int>& ids, const std::vector<std::pair<int, uint64_t>>& images, size_t at_least, size_t at_most) {
        Entry best;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            Entry* found = nullptr;
            for (Entry& e : entries_) {
                const size_t n = e.ids.size();
                if (n <= at_least || n > at_most || (found && n <= found->ids.size()) || !std::equal(e.ids.begin(), e.ids.end(), ids.begin())) continue;
                const auto end = std::find_if(images.begin(), images.end(), [&](const auto& i) { return size_t(i.first) >= n; });
                if (!std::equal(images.begin(), end, e.image_hashes.begin(), e.image_hashes.end())) continue;
                found = &e;
            }
            if (!found) return nullptr;
            found->used = std::filesystem::file_time_type::clock::now();
            std::error_code e;
            std::filesystem::last_write_time(found->file, found->used, e);
            best = *found;
        }
        auto s = std::make_shared<PromptState>();
        const size_t n = best.ids.size(), whole = n / KV_PAGE, rest = n % KV_PAGE, row = page_bytes_ / (2 * KV_PAGE);
        std::ifstream in(best.file, std::ios::binary);
        in.seekg(std::streamoff(sizeof(Header) + n * sizeof(int) + best.image_hashes.size() * 16));
        s->ids = best.ids; s->image_hashes = best.image_hashes; s->shared = best.shared;
        for (int i = 0; i < TOTAL_CACHE_SLOTS; ++i) {
            SlotCache& slot = s->slots[size_t(i)];
            const int layer = i < NUM_LAYERS ? i : LOOP_START + (i - NUM_LAYERS) % NUM_LOOP_LAYERS;
            slot.is_full = layer % 6 == 5;
            slot.len = int(n);
            if (slot.is_full) {
                for (size_t p = 0; p < whole + (rest > 0); ++p) slot.pages.push_back(new_page_());
                if (rest) for (size_t part = 0; part < 2; ++part) in.read(static_cast<char*>(slot.pages[whole].get()) + part * KV_PAGE * row, std::streamsize(rest * row));
            } else {
                const size_t floats = std::min(n, size_t(SLIDING_RING)) * KV_DIM;
                slot.k.resize(floats); slot.v.resize(floats);
                for (auto* ring : {&slot.k, &slot.v}) for_window(int(n), [&](size_t at, size_t count) { read_floats(in, ring->data() + at, count); });
            }
            slot.k_hist.resize(KV_DIM * 3); slot.v_hist.resize(KV_DIM * 3); slot.attn_hist.resize(HIDDEN_SIZE * 3); slot.mlp_hist.resize(HIDDEN_SIZE * 3);
            for (auto* hist : {&slot.k_hist, &slot.v_hist, &slot.attn_hist, &slot.mlp_hist}) in.read(reinterpret_cast<char*>(hist->data()), std::streamsize(hist->size() * 4));
        }
        bool ok = in.good() && in.peek() == std::ifstream::traits_type::eof();
        for (size_t p = 0; ok && p < whole; ++p) {
            std::ifstream page(page_file(best.ids, best.image_hashes, p), std::ios::binary);
            for (auto& slot : s->slots) if (slot.is_full) page.read(static_cast<char*>(slot.pages[p].get()), std::streamsize(page_bytes_));
            ok = page.good() && page.peek() == std::ifstream::traits_type::eof();
        }
        if (ok) return s;
        std::cerr << "Prompt cache: a damaged or incomplete state was dropped\n";
        std::lock_guard<std::mutex> lock(mutex_);
        std::erase_if(entries_, [&](const Entry& e) { return e.file == best.file; });
        std::error_code e;
        std::filesystem::remove(best.file, e);
        return nullptr;
    }
};

} // namespace inkling
