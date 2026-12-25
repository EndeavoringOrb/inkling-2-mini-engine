// Guesses the next tokens by looking for the last few in the text so far and proposing what followed them there. Code edits and tool calls
// repeat much of the conversation, and a wrong guess never changes the answer: the model's own scores decide about every token.
#pragma once
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace inkling {
class PromptLookup {
    static constexpr int N = 3; // tokens that must match
    std::vector<int> ids_;
    std::unordered_map<uint64_t, int> last_; // three tokens -> index after their latest occurrence
    int length_ = 3, misses_ = 0, pause_ = 0;
    static uint64_t key(const int* p) { return (uint64_t(uint32_t(p[0])) << 42) ^ (uint64_t(uint32_t(p[1])) << 21) ^ uint64_t(uint32_t(p[2])); }

public:
    explicit PromptLookup(const std::vector<int>& ids) { ids_.reserve(ids.size() + 1024); for (int id : ids) add(id); }
    void add(int id) {
        // the group that ends with the newest token is entered only when another one follows, so a search never finds itself
        if (ids_.size() >= N) last_[key(ids_.data() + ids_.size() - N)] = int(ids_.size());
        ids_.push_back(id);
    }
    // At most `most` tokens that may follow; often none.
    std::vector<int> guess(int most) {
        if (pause_ > 0) { --pause_; return {}; }
        if (int(ids_.size()) < N) return {};
        const auto it = last_.find(key(ids_.data() + ids_.size() - N));
        if (it == last_.end()) return {};
        const auto from = ids_.begin() + it->second;
        return {from, from + std::min<ptrdiff_t>(ids_.end() - from, std::min(most, length_))};
    }
    // Longer guesses while they are right, shorter ones and then a pause when they are not: every guessed token costs time.
    void learn(int guessed, int right) {
        if (guessed == 0) return;
        if (right == guessed) { length_ = std::min(length_ * 2, 7); misses_ = 0; }
        else if (right == 0) { length_ = std::max(length_ / 2, 1); if (++misses_ >= 3) { pause_ = 12; misses_ = 0; length_ = 2; } }
        else { length_ = std::max(right, 2); misses_ = 0; }
    }
};
} // namespace inkling
