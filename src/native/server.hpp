#pragma once
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <csignal>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using SOCKET = int;
constexpr SOCKET INVALID_SOCKET = -1;
inline int closesocket(SOCKET s) { return ::close(s); }
#endif
#include "disk_cache.hpp"
#include "draft.hpp"
#include <atomic>
#include <deque>
#include <filesystem>
#include <memory>
#include "model.hpp"
#include "mtp.hpp"
#include "tokenizer.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace inkling {

inline int sample_token(const float* logits, int vocab_size, float temperature, float top_p, std::mt19937& rng) {
    if (temperature <= 0.0f) {
        int best = 0;
        float best_v = logits[0];
        for (int i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }
    float max_l = logits[0];
    for (int i = 1; i < vocab_size; ++i) max_l = std::max(max_l, logits[i]);
    const float inv_t = 1.0f / temperature;

    if (top_p >= 1.0f) {
        std::vector<float> probs(vocab_size);
        double sum = 0.0;
        for (int i = 0; i < vocab_size; ++i) {
            float p = std::exp((logits[i] - max_l) * inv_t);
            probs[i] = p;
            sum += p;
        }
        std::uniform_real_distribution<double> dist(0.0, sum);
        double r = dist(rng), acc = 0.0;
        for (int i = 0; i < vocab_size; ++i) {
            acc += probs[i];
            if (acc >= r) return i;
        }
        return vocab_size - 1;
    }

    // Nucleus (top-p) sampling: collect candidates above a loose threshold or sort top 256
    struct Item { int id; float p; };
    std::vector<Item> items;
    items.reserve(vocab_size);
    double sum = 0.0;
    for (int i = 0; i < vocab_size; ++i) {
        float p = std::exp((logits[i] - max_l) * inv_t);
        sum += p;
        if (p > 1e-7f) items.push_back({i, p});
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.p > b.p; });
    double cutoff = sum * top_p, cum = 0.0;
    size_t keep = 0;
    for (; keep < items.size(); ++keep) {
        cum += items[keep].p;
        if (cum >= cutoff) { ++keep; break; }
    }
    if (keep == 0) return items[0].id;
    std::uniform_real_distribution<double> dist(0.0, cum);
    double r = dist(rng), acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += items[i].p;
        if (acc >= r) return items[i].id;
    }
    return items[keep - 1].id;
}

inline const char* CHAT_UI_HTML = R"HTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Inkling 2 Mini</title>
<style>
  :root { color-scheme: dark; --bg:#0d1117; --panel:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --user:#1f6feb; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); height:100vh; display:flex; flex-direction:column; }
  header { padding:12px 18px; border-bottom:1px solid var(--border); background:var(--panel); display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; }
  header h1 { font-size:15px; margin:0; font-weight:600; display:flex; align-items:center; gap:8px; }
  .badge { font-size:11px; color:var(--accent); border:1px solid var(--border); padding:2px 8px; border-radius:99px; font-weight:500; }
  .controls { display:flex; align-items:center; gap:10px; font-size:12px; color:var(--muted); flex-wrap:wrap; }
  select, input[type=number] { background:var(--bg); color:var(--text); border:1px solid var(--border); border-radius:6px; padding:4px 8px; font-size:12px; }
  button { background:var(--panel); color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 12px; font-size:12px; cursor:pointer; }
  button:hover { border-color:var(--accent); }
  button.primary { background:var(--user); border-color:var(--user); font-weight:600; }
  button:disabled { opacity:.5; cursor:not-allowed; }
  #chat { flex:1; overflow-y:auto; padding:20px; display:flex; flex-direction:column; gap:14px; max-width:900px; width:100%; margin:0 auto; }
  .msg { display:flex; flex-direction:column; gap:6px; max-width:85%; }
  .msg.user { align-self:flex-end; }
  .msg.assistant { align-self:flex-start; width:100%; max-width:85%; }
  .bubble { padding:10px 14px; border-radius:12px; line-height:1.5; white-space:pre-wrap; word-break:break-word; font-size:14px; }
  .user .bubble { background:var(--user); color:#fff; border-bottom-right-radius:4px; }
  .assistant .bubble { background:var(--panel); border:1px solid var(--border); border-bottom-left-radius:4px; }
  details.thinking { background:#0f141b; border:1px solid var(--border); border-radius:8px; padding:6px 10px; font-size:12px; color:var(--muted); }
  details.thinking summary { cursor:pointer; user-select:none; color:var(--accent); }
  details.thinking pre { white-space:pre-wrap; margin:6px 0 0; font-family:inherit; color:var(--muted); }
  .meta { font-size:11px; color:var(--muted); }
  footer { border-top:1px solid var(--border); background:var(--panel); padding:12px 18px; }
  .composer { max-width:900px; margin:0 auto; display:flex; gap:10px; align-items:flex-end; }
  textarea { flex:1; resize:none; background:var(--bg); color:var(--text); border:1px solid var(--border); border-radius:10px; padding:10px 12px; font-family:inherit; font-size:14px; min-height:44px; max-height:180px; }
  textarea:focus { outline:none; border-color:var(--accent); }
</style>
</head>
<body>
<header>
  <h1>Inkling 2 Mini <span class="badge">Native C++</span></h1>
  <div class="controls">
    <label>Effort
      <select id="effort">
        <option value="none" selected>none</option>
        <option value="low">low</option>
        <option value="medium">medium</option>
        <option value="high">high</option>
      </select>
    </label>
    <label>Temp <input id="temp" type="number" value="0.0" min="0" max="2" step="0.1" style="width:60px"></label>
    <label>Max <input id="max_tokens" type="number" value="512" min="1" max="4096" step="64" style="width:72px"></label>
    <button id="clear">Clear</button>
  </div>
</header>
<div id="chat"></div>
<footer>
  <div class="composer">
    <textarea id="input" rows="1" placeholder="Message Inkling 2 Mini... (Enter to send, Shift+Enter for newline)"></textarea>
    <button id="send" class="primary">Send</button>
  </div>
</footer>
<script>
const chat = document.getElementById('chat');
const input = document.getElementById('input');
const sendBtn = document.getElementById('send');
const clearBtn = document.getElementById('clear');
let history = [];
let busy = false;

function addMsg(role, text, reasoning) {
  const wrap = document.createElement('div');
  wrap.className = 'msg ' + role;
  let thinkPre = null;
  if (role === 'assistant') {
    const det = document.createElement('details');
    det.className = 'thinking';
    det.style.display = reasoning ? 'block' : 'none';
    const sum = document.createElement('summary');
    sum.textContent = 'Thinking';
    thinkPre = document.createElement('pre');
    thinkPre.textContent = reasoning || '';
    det.append(sum, thinkPre);
    wrap.appendChild(det);
  }
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = text;
  const meta = document.createElement('div');
  meta.className = 'meta';
  wrap.append(bubble, meta);
  chat.appendChild(wrap);
  chat.scrollTop = chat.scrollHeight;
  return { wrap, bubble, thinkPre, meta, det: thinkPre ? thinkPre.parentElement : null };
}

async function send() {
  const text = input.value.trim();
  if (!text || busy) return;
  input.value = '';
  input.style.height = 'auto';
  history.push({ role: 'user', content: text });
  addMsg('user', text);

  busy = true; sendBtn.disabled = true;
  const ui = addMsg('assistant', '', '');
  let content = '', reasoning = '';
  const t0 = performance.now();

  try {
    const res = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: 'inkling-2-mini',
        messages: history,
        stream: true,
        reasoning_effort: document.getElementById('effort').value,
        temperature: parseFloat(document.getElementById('temp').value) || 0,
        max_tokens: parseInt(document.getElementById('max_tokens').value, 10) || 512
      })
    });
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    let usage = null;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split('\n');
      buf = lines.pop();
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        const payload = line.slice(6).trim();
        if (payload === '[DONE]') continue;
        const obj = JSON.parse(payload);
        if (obj.error) throw new Error(obj.error.message);
        if (obj.usage) usage = obj.usage;
        const delta = obj.choices && obj.choices[0] && obj.choices[0].delta;
        if (!delta) continue;
        if (delta.reasoning_content) {
          reasoning += delta.reasoning_content;
          ui.det.style.display = 'block';
          ui.thinkPre.textContent = reasoning;
        }
        if (delta.content) {
          content += delta.content;
          ui.bubble.textContent = content;
        }
        chat.scrollTop = chat.scrollHeight;
      }
    }
    const dt = (performance.now() - t0) / 1000;
    if (usage) {
      ui.meta.textContent = `${usage.completion_tokens} tok in ${dt.toFixed(2)}s (${(usage.completion_tokens/dt).toFixed(2)} tok/s)`;
    }
    history.push({ role: 'assistant', content, ...(reasoning ? { reasoning_content: reasoning } : {}) });
  } catch (err) {
    ui.bubble.textContent = 'Error: ' + err.message;
  } finally {
    busy = false; sendBtn.disabled = false; input.focus();
  }
}

sendBtn.onclick = send;
clearBtn.onclick = () => { if (!busy) { history = []; chat.innerHTML = ''; } };
input.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});
input.addEventListener('input', () => {
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight, 180) + 'px';
});
</script>
</body>
</html>)HTML";

inline bool send_all(SOCKET s, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int n = send(s, data + sent, int(std::min<size_t>(len - sent, 65536)), 0);
        if (n <= 0) return false;
        sent += size_t(n);
    }
    return true;
}

inline bool send_str(SOCKET s, const std::string& str) {
    return send_all(s, str.data(), str.size());
}

inline void send_http_json(SOCKET s, int code, const std::string& status_text, const std::string& body) {
    std::string hdr = "HTTP/1.1 " + std::to_string(code) + " " + status_text +
        "\r\nContent-Type: application/json; charset=utf-8\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n";
    send_str(s, hdr);
    send_str(s, body);
}

inline void send_http_html(SOCKET s, const std::string& html) {
    std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"
        "Content-Length: " + std::to_string(html.size()) + "\r\nConnection: close\r\n\r\n";
    send_str(s, hdr);
    send_str(s, html);
}

// Whether the other side has closed the connection. Its request is not worth any more work then.
inline bool client_gone(SOCKET s) {
    fd_set set;
    FD_ZERO(&set);
#ifndef _WIN32
    if (s >= FD_SETSIZE) return false;
#endif
    FD_SET(s, &set);
    timeval none{0, 0};
    if (select(int(s) + 1, &set, nullptr, nullptr, &none) <= 0) return false;
    char c;
    return recv(s, &c, 1, MSG_PEEK) <= 0;
}

struct ServerOptions {
    std::filesystem::path cache_dir; // empty: the prompt cache is only in RAM
    double cache_gb = 20;
    bool draft = true;               // guess tokens from the text so far (GPU only; the CPU engine has MTP)
};

inline std::atomic<bool> server_stop{false};
inline std::atomic<SOCKET> server_socket{INVALID_SOCKET};

class HttpServer {
    const InklingModel& model_;
    const Tokenizer& tok_;
    ThreadPool& pool_;
    const MtpModel* mtp_ = nullptr;
    std::mutex infer_mutex_;
    InferenceState state_;
    MtpState mtp_state_;
    // Snapshots hold only the populated prefix, including all causal-convolution histories.
    struct PrefixSnapshot : PromptState {
        std::array<MtpSlotCache, MTP_NUM_LAYERS> mtp_slots;
        std::vector<float> mtp_last_features;
    };
    static constexpr size_t MAX_PREFIX_CACHE = 6;
    std::vector<std::shared_ptr<PrefixSnapshot>> prefix_cache_; // the oldest first; never changed once they are in here
    std::unique_ptr<DiskCache> disk_;
    ServerOptions options_;
#ifdef INKLING_TEST_MODEL
    std::vector<int> test_last_, test_now_;
#endif
    struct EncodedImage { size_t hash, length; int count; std::vector<float> embeds; };
    std::deque<EncodedImage> images_; // images come again with every turn of a conversation
    std::vector<std::vector<int>> recent_prompts_;

    static uint64_t hash_embed(const float* embed) {
        uint64_t h = 14695981039346656037ULL;
        const auto* bytes = reinterpret_cast<const uint8_t*>(embed);
        for (size_t i = 0; i < size_t(HIDDEN_SIZE) * sizeof(float); ++i) {
            h ^= bytes[i];
            h *= 1099511628211ULL;
        }
        return h;
    }

    static std::vector<std::pair<int, uint64_t>> collect_image_hashes(
        const std::vector<const float*>& ptrs, size_t len) {
        std::vector<std::pair<int, uint64_t>> hashes;
        for (size_t i = 0; i < len; ++i) {
            if (ptrs[i]) hashes.emplace_back(int(i), hash_embed(ptrs[i]));
        }
        return hashes;
    }

    void save_prefix_snapshot(const int* ids, size_t len,
                              const std::vector<std::pair<int, uint64_t>>& img_hashes, bool shared = false, bool unfinished = false) {
        if (len == 0) return;
        model_.sync_to_host(state_);
        for (size_t idx = 0; idx < prefix_cache_.size(); ++idx) {
            auto& existing = *prefix_cache_[idx];
            if (existing.ids.size() == len &&
                existing.image_hashes == img_hashes &&
                std::equal(existing.ids.begin(), existing.ids.end(), ids)) {
                if (idx + 1 < prefix_cache_.size()) {
                    auto tmp = prefix_cache_[idx];
                    prefix_cache_.erase(prefix_cache_.begin() + ptrdiff_t(idx));
                    prefix_cache_.push_back(std::move(tmp));
                }
                return;
            }
        }
        // What was read while the person typed is of no use on its own once more is known.
        std::erase_if(prefix_cache_, [&](const auto& old) {
            return old->unfinished && old->ids.size() <= len && std::equal(old->ids.begin(), old->ids.end(), ids);
        });
        auto owner = std::make_shared<PrefixSnapshot>();
        PrefixSnapshot& entry = *owner;
        entry.shared = shared;
        entry.unfinished = unfinished;
        entry.ids.assign(ids, ids + len);
        entry.image_hashes = img_hashes;
        for (int slot = 0; slot < TOTAL_CACHE_SLOTS; ++slot) {
            const auto& src = state_.slots[slot];
            auto& dst = entry.slots[slot];
            dst.is_full = src.is_full;
            dst.len = src.len;
            const size_t count = src.is_full ? 0 : size_t(std::min(src.len, SLIDING_RING)) * KV_DIM;
            dst.k.assign(src.k.begin(), src.k.begin() + count);
            dst.v.assign(src.v.begin(), src.v.begin() + count);
            dst.pages = src.pages;
            dst.k_hist = src.k_hist;
            dst.v_hist = src.v_hist;
            dst.attn_hist = src.attn_hist;
            dst.mlp_hist = src.mlp_hist;
        }
        if (mtp_) {
            for (int i = 0; i < MTP_NUM_LAYERS; ++i) {
                const auto& src = mtp_state_.slots[i];
                auto& dst = entry.mtp_slots[i];
                dst.is_local = src.is_local;
                dst.len = src.len;
                const size_t count = size_t(src.is_local ? std::min(src.len, MTP_KV_RING) : src.len) * KV_DIM;
                if (src.is_local && src.len >= MTP_KV_RING) {
                    dst.k = src.k;
                    dst.v = src.v;
                } else {
                    dst.k.assign(src.k.begin(), src.k.begin() + count);
                    dst.v.assign(src.v.begin(), src.v.begin() + count);
                }
            }
            entry.mtp_last_features = mtp_state_.last_features;
        }
        if (prefix_cache_.size() >= MAX_PREFIX_CACHE) {
            // In a growing conversation drop an older turn first and keep the shortest prefix (system prompt and tools),
            // which the next conversation needs. The newest entry stays too: after an answer it is that answer's prompt, which the
            // next turn starts with.
            std::vector<size_t> chain;
            for (size_t idx = 0; idx + 1 < prefix_cache_.size(); ++idx) {
                const auto& old = prefix_cache_[idx]->ids;
                if (old.size() < len && std::equal(old.begin(), old.end(), ids)) chain.push_back(idx);
            }
            std::sort(chain.begin(), chain.end(), [&](size_t a, size_t b) { return prefix_cache_[a]->ids.size() < prefix_cache_[b]->ids.size(); });
            prefix_cache_.erase(prefix_cache_.begin() + ptrdiff_t(chain.size() >= 2 ? chain[1] : 0));
        }
        prefix_cache_.push_back(owner);
        if (disk_) disk_->offer(owner);
    }

    int restore_best_snapshot(const std::vector<int>& prompt_ids,
                              const std::vector<std::pair<int, uint64_t>>& prompt_img_hashes, bool whole = false) {
        if (prompt_ids.size() <= 1) return 0;
        const size_t max_usable = prompt_ids.size() - (whole ? 0 : 1); // whole: no scores of a next token are needed
        ptrdiff_t best_idx = -1;
        for (size_t idx = 0; idx < prefix_cache_.size(); ++idx) {
            const auto& entry = *prefix_cache_[idx];
            const size_t elen = entry.ids.size();
            if (elen == 0 || elen > max_usable) continue;
            if (best_idx >= 0 && elen <= prefix_cache_[size_t(best_idx)]->ids.size()) continue;
            if (!std::equal(entry.ids.begin(), entry.ids.end(), prompt_ids.begin())) continue;
            // Verify any image embeddings within [0, elen) match identically.
            size_t p_img_count = 0;
            while (p_img_count < prompt_img_hashes.size() &&
                   size_t(prompt_img_hashes[p_img_count].first) < elen) {
                ++p_img_count;
            }
            if (entry.image_hashes.size() != p_img_count ||
                !std::equal(entry.image_hashes.begin(), entry.image_hashes.end(),
                            prompt_img_hashes.begin())) {
                continue;
            }
            best_idx = ptrdiff_t(idx);
        }
        if (disk_) {
            const size_t have = best_idx < 0 ? 0 : prefix_cache_[size_t(best_idx)]->ids.size();
            const auto from = std::chrono::steady_clock::now();
            if (auto stored = disk_->load(prompt_ids, prompt_img_hashes, have + 64, max_usable)) { // less is read again as fast as loaded
                std::cout << "Prompt cache: " << stored->ids.size() << " tokens from disk in "
                          << std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count() << " s\n";
                auto owner = std::make_shared<PrefixSnapshot>();
                static_cast<PromptState&>(*owner) = std::move(*stored);
                if (prefix_cache_.size() >= MAX_PREFIX_CACHE) prefix_cache_.erase(prefix_cache_.begin());
                prefix_cache_.push_back(owner);
                best_idx = ptrdiff_t(prefix_cache_.size()) - 1;
            }
        }
        if (best_idx < 0) return 0;
        const auto owner = prefix_cache_[size_t(best_idx)];
        const PrefixSnapshot& hit = *owner;
        prefix_cache_.erase(prefix_cache_.begin() + best_idx);
        const int cached_tokens = int(hit.ids.size());
        for (int slot = 0; slot < TOTAL_CACHE_SLOTS; ++slot) {
            auto& dst = state_.slots[slot];
            const auto& src = hit.slots[slot];
            std::copy(src.k.begin(), src.k.end(), dst.k.begin());
            std::copy(src.v.begin(), src.v.end(), dst.v.begin());
            dst.pages = src.pages;
            dst.k_hist = src.k_hist;
            dst.v_hist = src.v_hist;
            dst.attn_hist = src.attn_hist;
            dst.mlp_hist = src.mlp_hist;
            dst.len = src.len;
        }
        state_.pos = cached_tokens;
        if (mtp_) {
            for (int i = 0; i < MTP_NUM_LAYERS; ++i) {
                auto& dst = mtp_state_.slots[i];
                const auto& src = hit.mtp_slots[i];
                if (!dst.is_local) dst.ensure_cap(src.len);
                std::copy(src.k.begin(), src.k.end(), dst.k.begin());
                std::copy(src.v.begin(), src.v.end(), dst.v.begin());
                dst.len = src.len;
            }
            if (!hit.mtp_last_features.empty()) {
                mtp_state_.last_features = hit.mtp_last_features;
            }
        }
        prefix_cache_.push_back(owner);
        return cached_tokens;
    }

    // Cached prompts share the pages of a common beginning. The pages they hold beyond the current prompt, plus what that will need
    // (expected_len tokens), are kept within one full context (--ctx) by dropping the oldest prompts.
    void trim_prefix_cache(int expected_len) {
        constexpr size_t FULL_SLOTS = 8;
        auto pages_for = [](int tokens) { return size_t(tokens / KV_PAGE + 1) * FULL_SLOTS; };
        while (!prefix_cache_.empty()) {
            std::unordered_set<const void*> pages;
            for (const auto& s : state_.slots) for (const auto& p : s.pages) pages.insert(p.get());
            const size_t current = pages.size();
            for (const auto& entry : prefix_cache_) for (const auto& s : entry->slots) for (const auto& p : s.pages) pages.insert(p.get());
            if (pages_for(expected_len) + pages.size() - current <= pages_for(gpu_config.ctx)) return;
            prefix_cache_.erase(prefix_cache_.begin());
        }
    }
    std::mt19937 rng_{42};
    uint64_t total_requests_ = 0;
    uint64_t total_chat_requests_ = 0;
    uint64_t total_prompt_tokens_ = 0;
    uint64_t total_cached_tokens_ = 0;
    uint64_t total_completion_tokens_ = 0;
    double total_vision_s_ = 0.0;
    double total_prefill_s_ = 0.0;
    double total_decode_s_ = 0.0;

    static std::string to_lower(std::string s) {
        for (char& c : s) c = char(std::tolower(uint8_t(c)));
        return s;
    }

    static std::vector<minijson::Value> parse_tool_calls(const std::string& raw) {
        std::vector<minijson::Value> calls;
        size_t pos = 0;
        const std::string tag = "<|content_invoke_tool_json|>";
        while ((pos = raw.find(tag, pos)) != std::string::npos) {
            pos += tag.size();
            size_t end = raw.find("<|end_message|>", pos);
            std::string json_str = (end == std::string::npos) ? raw.substr(pos) : raw.substr(pos, end - pos);
            try {
                auto obj = minijson::parse(json_str);
                if (obj.is_object() && obj.get("name") && obj.get("args")) {
                    minijson::Value call;
                    call["id"] = "call_" + std::to_string(calls.size());
                    call["type"] = "function";
                    minijson::Value fn;
                    fn["name"] = obj.get("name")->as_string();
                    // As the model wrote them, if the template will render them the same way: then the next prompt repeats the answer
                    // token for token, and the state after the answer can be used.
                    const std::string head = "{\"name\":" + fn["name"].dump() + ",\"args\":";
                    if (json_str.size() > head.size() && json_str.compare(0, head.size(), head) == 0 && json_str.back() == '}')
                        fn["arguments"] = json_str.substr(head.size(), json_str.size() - head.size() - 1);
                    else fn["arguments"] = obj.get("args")->dump();
                    call["function"] = fn;
                    calls.push_back(call);
                }
            } catch (...) {}
            if (end == std::string::npos) break;
            pos = end;
        }
        return calls;
    }

    void handle_client(SOCKET client) {
        const auto t_req_start = std::chrono::steady_clock::now();
        const uint64_t req_id = ++total_requests_;
        std::string req;
        char buf[8192];
        size_t header_end = std::string::npos;
        while (req.size() < 4 * 1024 * 1024) {
            int n = recv(client, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, n);
            header_end = req.find("\r\n\r\n");
            if (header_end != std::string::npos) break;
        }
        if (header_end == std::string::npos) { closesocket(client); return; }

        std::string headers = req.substr(0, header_end);
        size_t line_end = headers.find("\r\n");
        std::string req_line = headers.substr(0, line_end);
        std::string method, path;
        {
            std::istringstream iss(req_line);
            iss >> method >> path;
        }
        size_t qpos = path.find('?');
        if (qpos != std::string::npos) path.resize(qpos);

        size_t content_len = 0;
        {
            std::string low = to_lower(headers);
            size_t cl = low.find("content-length:");
            if (cl != std::string::npos) {
                content_len = size_t(std::stoull(low.substr(cl + 15)));
            }
        }
        std::string body = req.substr(header_end + 4);
        while (body.size() < content_len && body.size() < 32 * 1024 * 1024) {
            int n = recv(client, buf, int(std::min<size_t>(sizeof(buf), content_len - body.size())), 0);
            if (n <= 0) break;
            body.append(buf, n);
        }

        if (method == "OPTIONS") {
            send_http_json(client, 200, "OK", "{}");
            closesocket(client);
            return;
        }
        if (method == "GET" && (path == "/" || path == "/index.html")) {
            send_http_html(client, CHAT_UI_HTML);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_req_start).count();
            char logbuf[256];
            std::snprintf(logbuf, sizeof(logbuf), "[req #%llu] GET %s -> 200 (%.1f ms)\n",
                          static_cast<unsigned long long>(req_id), path.c_str(), ms);
            std::cout << logbuf << std::flush;
            closesocket(client);
            return;
        }
        if (method == "GET" && path == "/v1/models") {
            send_http_json(client, 200, "OK",
                R"({"object":"list","data":[{"id":"inkling-2-mini","object":"model","owned_by":"local","prefill":true,"continue_final_message":true,"context_length":)" +
                    std::to_string(gpu_config.ctx) + "}]}");
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_req_start).count();
            char logbuf[256];
            std::snprintf(logbuf, sizeof(logbuf), "[req #%llu] GET /v1/models -> 200 (%.1f ms)\n",
                          static_cast<unsigned long long>(req_id), ms);
            std::cout << logbuf << std::flush;
            closesocket(client);
            return;
        }
        // Reads a prompt and answers nothing: the same body as for a chat, plus "partial_user", the beginning of a user message that is still being
        // written. If the client closes the connection, the tokens read so far are kept.
        const bool prefill_only = path == "/v1/prefill";
        if (method != "POST" || (path != "/v1/chat/completions" && !prefill_only)) {
            send_http_json(client, 404, "Not Found", R"({"error":{"message":"Not found"}})");
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_req_start).count();
            char logbuf[256];
            std::snprintf(logbuf, sizeof(logbuf), "[req #%llu] %s %s -> 404 (%.1f ms)\n",
                          static_cast<unsigned long long>(req_id), method.c_str(), path.c_str(), ms);
            std::cout << logbuf << std::flush;
            closesocket(client);
            return;
        }

        bool streaming = false;
        try {
            auto req_json = minijson::parse(body);
            const auto* msgs = req_json.get("messages");
            require(msgs && msgs->is_array(), "Missing messages array");
            const auto* tools = req_json.get("tools");
            std::string effort = "none";
            if (const auto* e = req_json.get("reasoning_effort"); e && e->is_string()) effort = e->as_string();
            int max_tokens = 512;
            if (const auto* mt = req_json.get("max_completion_tokens"); mt && mt->is_number()) max_tokens = int(mt->as_int());
            else if (const auto* mt2 = req_json.get("max_tokens"); mt2 && mt2->is_number()) max_tokens = int(mt2->as_int());
            max_tokens = std::clamp(max_tokens, 1, 4096);

            float temperature = 0.0f;
            if (const auto* t = req_json.get("temperature"); t && t->is_number()) temperature = float(t->as_number());
            float top_p = 1.0f;
            if (const auto* tp = req_json.get("top_p"); tp && tp->is_number()) top_p = float(tp->as_number());
            if (const auto* st = req_json.get("stream"); st && st->is_bool()) streaming = st->as_bool();

            const auto* cont_flag = req_json.get("continue_final_message");
            bool continue_final = cont_flag && cont_flag->is_bool() && cont_flag->as_bool() &&
                                  !msgs->arr_val.empty();
            std::string continue_mode;
            std::string formatted;
            if (continue_final) {
                const auto& last_msg = msgs->arr_val.back();
                const auto* role_v = last_msg.get("role");
                const bool is_assistant = role_v && role_v->is_string() && role_v->as_string() == "assistant";
                const auto* tc_v = last_msg.get("tool_calls");
                const bool has_calls = tc_v && tc_v->is_array() && !tc_v->arr_val.empty();
                if (!is_assistant || has_calls) {
                    continue_final = false;
                } else {
                    minijson::Value prefix_msgs;
                    prefix_msgs.type = minijson::Type::Array;
                    for (size_t i = 0; i + 1 < msgs->arr_val.size(); ++i) prefix_msgs.push_back(msgs->arr_val[i]);
                    formatted = apply_chat_template(prefix_msgs, tools, effort, false);
                    std::string reasoning, content;
                    if (const auto* rv = last_msg.get("reasoning_content"); rv && rv->is_string()) reasoning = rv->as_string();
                    if (const auto* cv = last_msg.get("content"); cv && cv->is_string()) content = cv->as_string();
                    if (!content.empty()) {
                        if (!reasoning.empty()) formatted += "<|message_model|><|content_thinking|>" + reasoning + "<|end_message|>";
                        formatted += "<|message_model|><|content_text|>" + content;
                        continue_mode = "content";
                    } else if (!reasoning.empty()) {
                        formatted += "<|message_model|><|content_thinking|>" + reasoning;
                        continue_mode = "reasoning_content";
                    } else {
                        continue_final = false;
                    }
                }
            }
            if (!continue_final) {
                formatted = apply_chat_template(*msgs, tools, effort, true);
            }
            const auto* partial = prefill_only ? req_json.get("partial_user") : nullptr;
            const bool unfinished = partial && partial->is_string() && !partial->as_string().empty();
            if (unfinished) formatted += "<|message_user|><|content_text|>" + partial->as_string();
            std::vector<int> raw_ids = tok_.encode(formatted);
            if (unfinished) raw_ids.resize(raw_ids.size() - std::min<size_t>(raw_ids.size() - 1, 2)); // more text can change the last tokens
            else if (prefill_only && raw_ids.size() > 1) raw_ids.pop_back(); // whoever sends exactly this prompt later needs the scores after its last token
            std::vector<std::string> image_urls = extract_image_urls(*msgs);

            std::lock_guard<std::mutex> lock(infer_mutex_);
            const auto t_vision_start = std::chrono::steady_clock::now();
            std::vector<std::vector<float>> encoded_images;
            std::vector<int> image_token_counts;
            encoded_images.reserve(image_urls.size());
            image_token_counts.reserve(image_urls.size());
            for (const auto& url : image_urls) {
                const size_t hash = std::hash<std::string>{}(url);
                const bool fixed = url.compare(0, 5, "data:") == 0; // a file could change
                auto known = std::find_if(images_.begin(), images_.end(), [&](const EncodedImage& i) { return fixed && i.hash == hash && i.length == url.size(); });
                if (known == images_.end()) {
                    auto prep = preprocess_rgba_image(decode_image_url(url));
                    images_.push_back({hash, fixed ? url.size() : 0, prep.rows * prep.cols, model_.encode_image(prep, pool_)});
                    known = images_.end() - 1;
                }
                image_token_counts.push_back(known->count);
                encoded_images.push_back(known->embeds);
                if (images_.size() > 16) images_.pop_front();
            }
            const auto t_vision_end = std::chrono::steady_clock::now();
            const double vision_s = std::chrono::duration<double>(t_vision_end - t_vision_start).count();

            std::vector<int> prompt_ids;
            std::vector<const float*> image_embed_ptrs;
            prompt_ids.reserve(raw_ids.size());
            image_embed_ptrs.reserve(raw_ids.size());
            size_t img_idx = 0;
            for (int tid : raw_ids) {
                if (tid == tok_.image_token_id) {
                    require(img_idx < encoded_images.size(), "More image placeholders than image parts");
                    const int count = image_token_counts[img_idx];
                    const float* base_ptr = encoded_images[img_idx].data();
                    for (int k = 0; k < count; ++k) {
                        prompt_ids.push_back(tid);
                        image_embed_ptrs.push_back(base_ptr + size_t(k) * HIDDEN_SIZE);
                    }
                    ++img_idx;
                } else {
                    prompt_ids.push_back(tid);
                    image_embed_ptrs.push_back(nullptr);
                }
            }
            require(img_idx == encoded_images.size(), "Unused image parts in request");
            const int prompt_len = int(prompt_ids.size());
            if (model_.on_gpu()) {
                // Refuse at once instead of after reading most of the prompt; an answer ends at the limit with finish_reason "length".
                require(prompt_len <= gpu_config.ctx, "Prompt is too long: " + std::to_string(prompt_len) + " tokens, the limit is " +
                                                          std::to_string(gpu_config.ctx) + " (--ctx)");
                max_tokens = std::min(max_tokens, gpu_config.ctx - prompt_len + 1);
            }

#ifdef INKLING_PROFILE
            kernel_profile.clear();
#endif
            const auto t_prefill_start = std::chrono::steady_clock::now();
            // Cache stable prefixes and persisted decode state with an exact token
            // and image-hash check. Reserve at least one token so the final logits
            // are always freshly computed.
            const auto* cache_setting = req_json.get("cache_prompt");
            const bool cache_enabled = !cache_setting || !cache_setting->is_bool() || cache_setting->as_bool();
            const auto prompt_img_hashes = collect_image_hashes(image_embed_ptrs, prompt_ids.size());

            state_.reset();
            mtp_state_.reset();
            int cached_tokens = 0;
            size_t stable_len = 0, system_len = 0;
            if (cache_enabled && prompt_len > 1) {
                cached_tokens = restore_best_snapshot(prompt_ids, prompt_img_hashes, prefill_only);

                minijson::Value system_messages; system_messages.type = minijson::Type::Array;
                for (const auto& msg : msgs->arr_val) {
                    const auto* role = msg.get("role");
                    if (!role || !role->is_string() || (role->as_string() != "system" && role->as_string() != "developer")) break;
                    system_messages.push_back(msg);
                }
                auto candidate = tok_.encode(apply_chat_template(system_messages, tools, effort, false));
                system_len = candidate.size();
                const size_t max_prefix = size_t(prompt_len - 1);
                const size_t candidate_len = std::min(candidate.size(), max_prefix);
                while (stable_len < candidate_len && !image_embed_ptrs[stable_len] && candidate[stable_len] == prompt_ids[stable_len]) {
                    ++stable_len;
                }
                // Learn shared prefixes from recent prompts (up to the first image or prompt_len - 1).
                size_t text_limit = max_prefix;
                for (size_t i = 0; i < text_limit; ++i) {
                    if (image_embed_ptrs[i]) { text_limit = i; break; }
                }
                for (const auto& previous : recent_prompts_) {
                    size_t n = 0;
                    const size_t limit = std::min(previous.size(), text_limit);
                    while (n < limit && previous[n] == prompt_ids[n]) ++n;
                    stable_len = std::max(stable_len, n);
                }
                if (!unfinished) recent_prompts_.emplace_back(prompt_ids.begin(), prompt_ids.begin() + ptrdiff_t(text_limit));
                if (recent_prompts_.size() > 4) recent_prompts_.erase(recent_prompts_.begin());
            }

            trim_prefix_cache(prompt_len + max_tokens);

            // Reads tokens [start, end) in passes. Stops early if the client is gone; the state then ends at the returned position.
            auto prefill_range = [&](int start, int end, bool compute_last_logits) -> int {
                if (start >= end) return start;
                std::vector<float> prefill_feats;
                if (mtp_) prefill_feats.resize(size_t(end - start) * MTP_NUM_TARGET_LAYERS * HIDDEN_SIZE);
                const int pass = model_.on_gpu() ? model_.gpu_chunk() : 4 * CPU_CHUNK;
                int i = start;
                while (i < end && !(i > start && (client_gone(client) || server_stop))) {
                    float* feat_ptr = mtp_ ? (prefill_feats.data() + size_t(i - start) * MTP_NUM_TARGET_LAYERS * HIDDEN_SIZE) : nullptr;
                    const int most = std::min(end, i + pass);
                    int j = i + 1;
                    if (image_embed_ptrs[i]) {
                        // embeddings of one image are contiguous
                        while (j < most && image_embed_ptrs[j] == image_embed_ptrs[i] + size_t(j - i) * HIDDEN_SIZE) ++j;
                        model_.forward_embeds(image_embed_ptrs[i], j - i, i, state_, pool_, compute_last_logits && (j == end), feat_ptr);
                    } else {
                        while (j < most && !image_embed_ptrs[j]) ++j;
                        model_.forward_tokens(prompt_ids.data() + i, j - i, i, state_, pool_, compute_last_logits && (j == end), feat_ptr);
                    }
                    i = j;
                }
                if (mtp_) {
                    mtp_->store_context_kv(prefill_feats.data(), start, i - start, mtp_state_, pool_);
                }
                return i;
            };

            const bool extend_snapshot = cache_enabled && stable_len > size_t(cached_tokens);
            int reached = cached_tokens;
            if (extend_snapshot) {
                reached = prefill_range(cached_tokens, int(stable_len), false);
                save_prefix_snapshot(prompt_ids.data(), size_t(reached), collect_image_hashes(image_embed_ptrs, size_t(reached)),
                                     reached == int(stable_len) && stable_len == system_len, reached < int(stable_len));
            }
            if (!extend_snapshot || reached == int(stable_len)) reached = prefill_range(reached, prompt_len, !prefill_only);
            // The next turn of a conversation starts with this whole prompt. Its answer often does not come back token for token
            // (tool-call arguments are rendered again), so the state after the answer alone is not enough.
            if (cache_enabled && reached > 0)
                save_prefix_snapshot(prompt_ids.data(), size_t(reached), collect_image_hashes(image_embed_ptrs, size_t(reached)),
                                     size_t(reached) == system_len, unfinished || reached < prompt_len);
            if (reached < prompt_len || prefill_only) {
                std::cout << "[req #" << req_id << "] POST " << path << " read " << reached - cached_tokens << " new tokens, " << cached_tokens << " cached"
                          << (reached < prompt_len ? ", stopped: the client is gone" : "") << " ("
                          << std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prefill_start).count() << " s)\n" << std::flush;
                send_http_json(client, 200, "OK", "{\"prompt_tokens\":" + std::to_string(reached) + ",\"cached_tokens\":" + std::to_string(cached_tokens) + "}");
                closesocket(client);
                return;
            }
            const auto t_prefill_end = std::chrono::steady_clock::now();
            const double prefill_s = std::chrono::duration<double>(t_prefill_end - t_prefill_start).count();

            const std::string ident = "chatcmpl-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
            const int64_t now = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();

            if (streaming) {
                std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
                send_str(client, hdr);
            }

            auto emit_chunk = [&](const minijson::Value& delta, const char* finish, const minijson::Value* usage) {
                minijson::Value item;
                item["id"] = ident;
                item["object"] = "chat.completion.chunk";
                item["created"] = now;
                item["model"] = "inkling-2-mini";
                minijson::Value choice;
                choice["index"] = 0;
                choice["delta"] = delta;
                if (finish) choice["finish_reason"] = finish;
                else choice["finish_reason"] = minijson::Value();
                minijson::Value choices;
                choices.push_back(choice);
                item["choices"] = choices;
                if (usage) item["usage"] = *usage;
                send_str(client, "data: " + item.dump() + "\n\n");
            };

            if (streaming) {
                minijson::Value d; d["role"] = "assistant";
                emit_chunk(d, nullptr, nullptr);
            }

            std::string raw_out;
            std::string content_acc, thinking_acc;
            std::string mode = continue_final ? continue_mode : std::string{}; // "content" or "reasoning_content" or ""
            std::vector<int> mode_ids;
            std::string mode_sent;
            int gen_count = 0;
            int last_tok = -1;
            int drafted = 0, accepted = 0;

            auto flush_mode = [&](bool final_flush) {
                if (mode.empty() || mode_ids.empty()) return;
                std::string decoded = tok_.decode(mode_ids, false);
                if (!final_flush) {
                    // Trim trailing UTF-8 replacement chars if incomplete sequence
                    while (decoded.size() >= 3 &&
                           uint8_t(decoded[decoded.size()-3]) == 0xEF &&
                           uint8_t(decoded[decoded.size()-2]) == 0xBF &&
                           uint8_t(decoded[decoded.size()-1]) == 0xBD) {
                        decoded.resize(decoded.size() - 3);
                    }
                }
                if (decoded.size() > mode_sent.size() && decoded.compare(0, mode_sent.size(), mode_sent) == 0) {
                    std::string extra = decoded.substr(mode_sent.size());
                    if (!extra.empty()) {
                        if (mode == "content") content_acc += extra;
                        else thinking_acc += extra;
                        if (streaming) {
                            minijson::Value d; d[mode] = extra;
                            emit_chunk(d, nullptr, nullptr);
                        }
                    }
                    mode_sent = decoded;
                }
            };

#ifdef INKLING_PROFILE
            kernel_profile.phase = 1;
#endif
            const auto t_decode_start = std::chrono::steady_clock::now();
            std::vector<int> forwarded_gen_ids;
            std::string test_tokens;
            auto emit_tok = [&](int next_tok) -> bool {
                last_tok = next_tok;
                ++gen_count;
#ifdef INKLING_TEST_MODEL
                if (gen_count == 1) test_last_.swap(test_now_), test_now_.clear();
                test_now_.push_back(next_tok);
                test_tokens += (test_tokens.empty() ? "" : " ") + std::to_string(next_tok); // its answers are no text
#endif
                raw_out += tok_.decode_token(next_tok, false);
                if (next_tok == tok_.eos_id) {
                    flush_mode(true);
                    return false;
                }
                if (tok_.is_special_id(next_tok)) {
                    flush_mode(true);
                    mode_ids.clear();
                    mode_sent.clear();
                    if (next_tok == tok_.text_id) mode = "content";
                    else if (next_tok == tok_.thinking_id) mode = "reasoning_content";
                    else mode.clear();
                } else if (!mode.empty()) {
                    mode_ids.push_back(next_tok);
                    flush_mode(false);
                }
                return true;
            };

            if (mtp_) {
                int cur_tok = sample_token(state_.logits.data(), UNPADDED_VOCAB, temperature, top_p, rng_);
                if (emit_tok(cur_tok)) {
                    int out_tokens[MTP_BLOCK_SIZE];
                    while (gen_count < max_tokens) {
                        if (client_gone(client) || server_stop) break;
                        int committed = mtp_->step_verify(cur_tok, model_, state_, mtp_state_, pool_,
                                                          temperature, top_p, rng_, out_tokens);
                        forwarded_gen_ids.push_back(cur_tok);
                        bool stop = false;
                        for (int k = 0; k < committed && gen_count < max_tokens; ++k) {
                            int nt = out_tokens[k];
                            if (!emit_tok(nt)) { stop = true; break; }
                            if (k + 1 < committed && gen_count < max_tokens) {
                                forwarded_gen_ids.push_back(nt);
                            }
                        }
                        if (stop || gen_count >= max_tokens) break;
                        cur_tok = out_tokens[committed - 1];
                    }
                }
            } else {
                PromptLookup lookup(options_.draft && model_.on_gpu() ? prompt_ids : std::vector<int>{});
                std::vector<float> rows;
                int cur = sample_token(state_.logits.data(), UNPADDED_VOCAB, temperature, top_p, rng_);
                bool go = emit_tok(cur);
                while (go && gen_count < max_tokens && !client_gone(client) && !server_stop) {
                    forwarded_gen_ids.push_back(cur);
                    std::vector<int> ids{cur};
                    if (options_.draft && model_.on_gpu()) {
                        lookup.add(cur);
                        auto guess = lookup.guess(std::min({7, max_tokens - gen_count - 1, gpu_config.ctx - state_.pos - 1}));
#ifdef INKLING_TEST_MODEL // its answers never repeat anything: guess the last answer again, with mistakes
                        guess.clear();
                        for (int i = gen_count; i < std::min({int(test_last_.size()), gen_count + 5, max_tokens - 1}); ++i) guess.push_back(test_last_[size_t(i)] + (i % 7 == 6));
#endif
                        ids.insert(ids.end(), guess.begin(), guess.end());
                    }
                    if (ids.size() == 1) {
                        model_.forward_token(cur, state_.pos, state_, pool_, true);
                        cur = sample_token(state_.logits.data(), UNPADDED_VOCAB, temperature, top_p, rng_);
                        go = emit_tok(cur);
                        continue;
                    }
                    // Every token is still sampled from the model's own scores. A guess only decides how many of them one pass gives.
                    const int at = state_.pos, guessed = int(ids.size()) - 1;
                    model_.forward_draft(ids.data(), int(ids.size()), state_, rows);
                    int right = 0;
                    while (true) {
                        cur = sample_token(rows.data() + size_t(right) * UNPADDED_VOCAB, UNPADDED_VOCAB, temperature, top_p, rng_);
                        go = emit_tok(cur);
                        if (!go || gen_count >= max_tokens || right == guessed || cur != ids[size_t(right) + 1]) break;
                        forwarded_gen_ids.push_back(cur);
                        lookup.add(cur);
                        ++right;
                    }
                    model_.rewind(state_, at + 1 + right);
                    lookup.learn(guessed, right);
                    drafted += guessed; accepted += right;
                }
            }
            flush_mode(true);
            const auto t_decode_end = std::chrono::steady_clock::now();
            const double decode_s = std::chrono::duration<double>(t_decode_end - t_decode_start).count();
            const double total_s = std::chrono::duration<double>(t_decode_end - t_req_start).count();

            if (cache_enabled && state_.pos > cached_tokens) {
                std::vector<int> full_ids = prompt_ids;
                full_ids.insert(full_ids.end(), forwarded_gen_ids.begin(), forwarded_gen_ids.end());
                if (state_.pos == int(full_ids.size())) {
                    save_prefix_snapshot(full_ids.data(), full_ids.size(), prompt_img_hashes);
                }
            }

            auto calls = parse_tool_calls(raw_out);
            const char* finish = !calls.empty() ? "tool_calls" : (last_tok == tok_.eos_id ? "stop" : "length");

            ++total_chat_requests_;
            total_prompt_tokens_ += static_cast<uint64_t>(prompt_len);
            total_cached_tokens_ += static_cast<uint64_t>(cached_tokens);
            total_completion_tokens_ += static_cast<uint64_t>(gen_count);
            total_vision_s_ += vision_s;
            total_prefill_s_ += prefill_s;
            total_decode_s_ += decode_s;

            const double prefill_tps = prefill_s > 0.0 ? ((prompt_len - cached_tokens) / prefill_s) : 0.0;
            const double decode_tps = decode_s > 0.0 ? (gen_count / decode_s) : 0.0;
            const double req_cache_pct = prompt_len > 0 ? (100.0 * cached_tokens / prompt_len) : 0.0;
            const double avg_cache_pct = total_prompt_tokens_ > 0
                ? (100.0 * total_cached_tokens_ / total_prompt_tokens_) : 0.0;
            const double avg_prefill_tps = total_prefill_s_ > 0.0 ? ((total_prompt_tokens_ - total_cached_tokens_) / total_prefill_s_) : 0.0;
            const double avg_decode_tps = total_decode_s_ > 0.0 ? (total_completion_tokens_ / total_decode_s_) : 0.0;

            char logbuf[512];
            std::snprintf(
                logbuf, sizeof(logbuf),
                "[req #%llu] POST /v1/chat/completions stream=%d effort=%s imgs=%zu prompt=%d gen=%d finish=%s | "
                "vision=%.2fs prefill=%.2fs (%.1f tok/s) decode=%.2fs (%.1f tok/s) total=%.2fs | "
                "kv_cache=%d/%d (%.1f%%) | session: chats=%llu cache=%.1f%% avg_prefill=%.1f tok/s avg_decode=%.1f tok/s\n",
                static_cast<unsigned long long>(req_id), streaming ? 1 : 0, effort.c_str(), image_urls.size(),
                prompt_len, gen_count, finish,
                vision_s, prefill_s, prefill_tps, decode_s, decode_tps, total_s,
                cached_tokens, prompt_len, req_cache_pct,
                static_cast<unsigned long long>(total_chat_requests_), avg_cache_pct, avg_prefill_tps, avg_decode_tps
            );
            std::cout << logbuf;
            if (drafted) std::cout << "    guessed tokens: " << accepted << " of " << drafted << " right\n";
            std::cout << std::flush;
#ifdef INKLING_PROFILE
            kernel_profile.print();
#endif

            minijson::Value usage;
            usage["prompt_tokens"] = prompt_len;
            usage["prompt_tokens_details"]["cached_tokens"] = cached_tokens;
            usage["completion_tokens"] = gen_count;
#ifdef INKLING_TEST_MODEL
            usage["tokens"] = test_tokens;
#endif
            usage["total_tokens"] = prompt_len + gen_count;

            if (streaming) {
                if (!calls.empty()) {
                    minijson::Value tcs; tcs.type = minijson::Type::Array;
                    for (size_t i = 0; i < calls.size(); ++i) {
                        minijson::Value c = calls[i];
                        c["index"] = int(i);
                        tcs.push_back(c);
                    }
                    minijson::Value d; d["tool_calls"] = tcs;
                    emit_chunk(d, nullptr, nullptr);
                }
                minijson::Value empty_d; empty_d.type = minijson::Type::Object;
                emit_chunk(empty_d, finish, &usage);
                send_str(client, "data: [DONE]\n\n");
            } else {
                minijson::Value msg;
                msg["role"] = "assistant";
                if (!content_acc.empty()) msg["content"] = content_acc;
                else msg["content"] = minijson::Value();
                if (!thinking_acc.empty()) msg["reasoning_content"] = thinking_acc;
                if (!calls.empty()) {
                    minijson::Value tcs; tcs.type = minijson::Type::Array;
                    for (const auto& c : calls) tcs.push_back(c);
                    msg["tool_calls"] = tcs;
                }
                minijson::Value choice;
                choice["index"] = 0;
                choice["message"] = msg;
                choice["finish_reason"] = finish;
                minijson::Value resp;
                resp["id"] = ident;
                resp["object"] = "chat.completion";
                resp["created"] = now;
                resp["model"] = "inkling-2-mini";
                minijson::Value choices; choices.push_back(choice);
                resp["choices"] = choices;
                resp["usage"] = usage;
                send_http_json(client, 200, "OK", resp.dump());
            }
        } catch (const std::exception& e) {
            double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_req_start).count();
            std::cout << "[req #" << req_id << "] POST /v1/chat/completions ERROR (" << total_s << "s): "
                      << e.what() << "\n" << std::flush;
            minijson::Value err;
            err["error"]["message"] = std::string(e.what());
            if (!streaming) send_http_json(client, 400, "Bad Request", err.dump());
            else send_str(client, "data: " + err.dump() + "\n\n");
        }
        closesocket(client);
    }

public:
    // model_id: identifies the weights for states on disk
    HttpServer(const InklingModel& model, const Tokenizer& tok, ThreadPool& pool, const MtpModel* mtp = nullptr, ServerOptions options = {}, uint64_t model_id = 0)
        : model_(model), tok_(tok), pool_(pool), mtp_(mtp), options_(std::move(options)) {
        if (options_.cache_dir.empty()) return;
        if (mtp_) { std::cout << "The prompt cache on disk does not work together with MTP and is off\n"; return; }
        disk_ = std::make_unique<DiskCache>(options_.cache_dir, uint64_t(options_.cache_gb * 1e9), model_id, model_.page_bytes(), model_.half_window(), [this] { return model_.new_page(); });
        std::cout << "Prompt cache in " << options_.cache_dir << ": " << disk_->size() << " prompts\n";
    }

    void serve(const std::string& host, int port) {
#ifdef _WIN32
        WSADATA wsa;
        require(WSAStartup(MAKEWORD(2, 2), &wsa) == 0, "WSAStartup failed");
#else
        std::signal(SIGPIPE, SIG_IGN); // a client that disconnects must not end the server
#endif

        SOCKET srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        require(srv != INVALID_SOCKET, "socket() failed");

        int opt = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(uint16_t(port));
        inet_pton(AF_INET, host.c_str(), &addr.sin_addr);

        require(bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0,
                "bind() failed on " + host + ":" + std::to_string(port));
        require(listen(srv, 16) == 0, "listen() failed");

        std::cout << "Inkling 2 Mini listening on http://" << host << ":" << port << "/ (Chat UI) and http://"
                  << host << ":" << port << "/v1\n" << std::flush;

        server_socket = srv;
#ifndef _WIN32
        for (int sig : {SIGINT, SIGTERM}) std::signal(sig, [](int) { server_stop = true; ::shutdown(server_socket, SHUT_RDWR); }); // ends accept()
#endif
        while (!server_stop) {
            SOCKET client = accept(srv, nullptr, nullptr);
            if (client == INVALID_SOCKET) continue;
            if (disk_) disk_->set_busy(true);
            handle_client(client);
            if (disk_) disk_->set_busy(false);
        }
        closesocket(srv);
        disk_.reset(); // writes what is waiting
#ifdef _WIN32
        WSACleanup();
#endif
    }
};

} // namespace inkling
