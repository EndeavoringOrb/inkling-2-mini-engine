// Checks the prompt cache on disk and the token guesses, without a model.
#include "../src/native/disk_cache.hpp"
#include "../src/native/draft.hpp"
#include <iostream>
#include <random>
using namespace inkling;
namespace fs = std::filesystem;

static KvPage page() { return KvPage(new float[size_t(2) * KV_PAGE * KV_DIM], [](void* f) { delete[] static_cast<float*>(f); }); }
static constexpr size_t PAGE = size_t(2) * KV_PAGE * KV_DIM * 4;

static float value(int slot, int what, int token, int channel) { return float((slot * 7 + what * 13 + token * 31 + channel) % 2048 - 1024) / 64.f; } // exact as half floats

static std::shared_ptr<PromptState> make(std::vector<int> ids) {
    auto s = std::make_shared<PromptState>();
    const int n = int(ids.size());
    s->ids = std::move(ids);
    for (int i = 0; i < TOTAL_CACHE_SLOTS; ++i) {
        auto& c = s->slots[size_t(i)];
        c.is_full = (i < NUM_LAYERS ? i : LOOP_START + (i - NUM_LAYERS) % NUM_LOOP_LAYERS) % 6 == 5;
        c.len = n;
        if (c.is_full) {
            for (int p = 0; p * KV_PAGE < n; ++p) {
                c.pages.push_back(page());
                float* f = static_cast<float*>(c.pages.back().get());
                for (int kv = 0; kv < 2; ++kv) for (int t = 0; t < KV_PAGE; ++t) for (int d = 0; d < KV_DIM; ++d)
                    f[(size_t(kv) * KV_PAGE + size_t(t)) * KV_DIM + size_t(d)] = p * KV_PAGE + t < n ? value(i, kv, p * KV_PAGE + t, d) : 0.f;
            }
        } else {
            const size_t floats = std::min(size_t(n), size_t(SLIDING_RING)) * KV_DIM;
            c.k.resize(floats); c.v.resize(floats);
            for (int t = std::max(0, n - SLIDING_WINDOW); t < n; ++t) for (int d = 0; d < KV_DIM; ++d) {
                c.k[size_t(t % SLIDING_RING) * KV_DIM + size_t(d)] = value(i, 0, t, d);
                c.v[size_t(t % SLIDING_RING) * KV_DIM + size_t(d)] = value(i, 1, t, d);
            }
        }
        c.k_hist.assign(KV_DIM * 3, float(i)); c.v_hist.assign(KV_DIM * 3, float(i) + .1f);
        c.attn_hist.assign(HIDDEN_SIZE * 3, float(i) + .2f); c.mlp_hist.assign(HIDDEN_SIZE * 3, float(i) + .3f);
    }
    return s;
}
static bool same(const PromptState& a, const PromptState& b) {
    if (a.ids != b.ids) return false;
    const int n = int(a.ids.size());
    for (size_t i = 0; i < a.slots.size(); ++i) {
        const auto &x = a.slots[i], &y = b.slots[i];
        if (x.is_full != y.is_full || x.len != y.len || x.k_hist != y.k_hist || x.v_hist != y.v_hist || x.attn_hist != y.attn_hist || x.mlp_hist != y.mlp_hist) return false;
        for (int t = x.is_full ? 0 : std::max(0, n - SLIDING_WINDOW); t < n; ++t) for (size_t kv = 0; kv < 2; ++kv) {
            auto row = [&](const SlotCache& c) {
                if (c.is_full) return static_cast<const float*>(c.pages[size_t(t / KV_PAGE)].get()) + (kv * KV_PAGE + size_t(t % KV_PAGE)) * KV_DIM;
                return (kv ? c.v : c.k).data() + size_t(t % SLIDING_RING) * KV_DIM;
            };
            if (std::memcmp(row(x), row(y), KV_DIM * 4) != 0) return false;
        }
    }
    return true;
}
static int count(const fs::path& d, const char* ext) { int n = 0; for (const auto& f : fs::directory_iterator(d)) n += f.path().extension() == ext; return n; }
static void expect(bool ok, const char* what) { std::cout << (ok ? "ok    " : "WRONG ") << what << "\n"; if (!ok) std::exit(1); }

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const fs::path dir = fs::path(argv[1]) / "kv-cache-test";
    fs::remove_all(dir);
    std::mt19937 rng(1);
    std::vector<int> a(1500), b;
    for (int& i : a) i = int(rng() % 200000);
    b = a; b.resize(1100); // same first page, then different
    for (int i = 0; i < 300; ++i) b.push_back(int(rng() % 200000));
    const auto sa = make(a), sb = make(b);
    auto open = [&](uint64_t limit, uint64_t model, bool half) { return std::make_unique<DiskCache>(dir, limit, model, PAGE, half, page); };
    const uint64_t big = 1ull << 40;
    { auto c = open(big, 1, true); c->offer(sa); c->offer(sb); }
    expect(count(dir, ".state") == 2 && count(dir, ".page") == 1, "two prompts share the page they have in common");
    expect((fs::status(dir).permissions() & fs::perms::all) == fs::perms::owner_all, "only the owner can open the directory");
    std::vector<int> longer = a; longer.push_back(5); longer.push_back(6);
    {
        auto c = open(big, 1, true);
        expect(c->size() == 2, "found again after a restart");
        const auto l = c->load(longer, {}, 0, longer.size() - 1);
        expect(l && same(*l, *sa), "loaded state is the saved one");
        expect(!c->load(longer, {}, a.size(), longer.size()), "not loaded when memory already has as much");
        expect(!c->load(a, {}, 0, a.size() - 1), "not longer than allowed");
        auto changed = longer; changed[700]++;
        expect(!c->load(changed, {}, 0, changed.size()), "other tokens do not match");
        expect(!c->load(longer, {{5, 99}}, 0, longer.size()), "other images do not match");
    }
    expect(open(big, 2, true)->size() == 0, "another model does not see them");
    expect(open(big, 1, false)->size() == 0, "another number format does not see them");
    { auto c = open(big, 1, true); c->offer(make(longer)); }
    expect(count(dir, ".state") == 2, "a longer state replaces the shorter one of the same conversation");
    for (const auto& f : fs::directory_iterator(dir)) if (f.path().extension() == ".page") fs::resize_file(f.path(), 1000);
    { auto c = open(big, 1, true); expect(!c->load(longer, {}, 0, longer.size()), "a damaged page is noticed"); }
    { auto c = open(1, 1, true); c->offer(sa); }
    expect(count(dir, ".state") == 1, "the size limit is kept");
    fs::remove_all(dir);

    PromptLookup p({1, 2, 3, 4, 5, 6, 7, 1, 2, 3});
    expect(p.guess(7) == std::vector<int>({4, 5, 6}), "guesses what followed before");
    p.learn(3, 3);
    expect(p.guess(7).size() == 6 && p.guess(2).size() == 2, "longer after a right guess, never more than allowed");
    PromptLookup q({1, 2, 3, 4});
    expect(q.guess(7).empty(), "no guess without a repetition");
    std::cout << "passed\n";
}
