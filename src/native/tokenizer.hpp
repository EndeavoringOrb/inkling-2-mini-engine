#pragma once
#include "json.hpp"
#include "checkpoint.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace inkling {

class Tokenizer {
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int> token_to_id_;
    std::unordered_map<uint64_t, uint32_t> merge_ranks_;
    std::vector<std::pair<std::string, int>> added_tokens_; // sorted longest-first
    std::array<std::string, 256> byte_to_utf8_;
    std::unordered_map<std::string, uint8_t> utf8_to_byte_;
    std::vector<bool> is_special_;

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(char(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(char(0xC0 | (cp >> 6)));
            out.push_back(char(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(char(0xE0 | (cp >> 12)));
            out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(char(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(char(0xF0 | (cp >> 18)));
            out.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(char(0x80 | (cp & 0x3F)));
        }
    }

    static uint32_t decode_utf8(const std::string& s, size_t& i) {
        uint8_t c = uint8_t(s[i]);
        if (c < 0x80) { ++i; return c; }
        if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            uint32_t cp = ((c & 0x1F) << 6) | (uint8_t(s[i + 1]) & 0x3F);
            i += 2; return cp;
        }
        if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            uint32_t cp = ((c & 0x0F) << 12) | ((uint8_t(s[i + 1]) & 0x3F) << 6) | (uint8_t(s[i + 2]) & 0x3F);
            i += 3; return cp;
        }
        if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            uint32_t cp = ((c & 0x07) << 18) | ((uint8_t(s[i + 1]) & 0x3F) << 12) |
                          ((uint8_t(s[i + 2]) & 0x3F) << 6) | (uint8_t(s[i + 3]) & 0x3F);
            i += 4; return cp;
        }
        ++i; return c;
    }

    void init_byte_tables() {
        std::array<bool, 256> direct{};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? uint32_t(b) : uint32_t(256 + n++);
            std::string u;
            append_utf8(u, cp);
            byte_to_utf8_[b] = u;
            utf8_to_byte_[u] = uint8_t(b);
        }
    }

    static uint32_t parse_hex4(const char* p) {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = p[i];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
            else throw std::runtime_error("Invalid unicode escape in tokenizer.json");
        }
        return v;
    }

    static std::string read_json_string(const std::string& src, size_t& pos) {
        require(pos < src.size() && src[pos] == '"', "Expected '\"'");
        ++pos;
        std::string out;
        while (pos < src.size()) {
            char c = src[pos++];
            if (c == '"') return out;
            if (c == '\\') {
                require(pos < src.size(), "Unterminated escape");
                char e = src[pos++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        require(pos + 4 <= src.size(), "Truncated \\u escape");
                        uint32_t cp = parse_hex4(src.data() + pos);
                        pos += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= src.size() && src[pos] == '\\' && src[pos + 1] == 'u') {
                            uint32_t lo = parse_hex4(src.data() + pos + 2);
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                pos += 6;
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated string in tokenizer.json");
    }

    static void skip_ws(const std::string& src, size_t& pos) {
        while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\n' || src[pos] == '\r' || src[pos] == '\t')) ++pos;
    }

    static int read_json_int(const std::string& src, size_t& pos) {
        skip_ws(src, pos);
        int val = 0;
        while (pos < src.size() && src[pos] >= '0' && src[pos] <= '9') {
            val = val * 10 + (src[pos++] - '0');
        }
        return val;
    }

    // Unicode character classification helpers for GPT-4/o200k pre-tokenizer regex
    static bool is_space(uint32_t cp) {
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' || cp == 0xA0 || cp == 0x2000 || cp == 0x200B || cp == 0x3000;
    }
    static bool is_newline(uint32_t cp) { return cp == '\r' || cp == '\n'; }
    static bool is_digit(uint32_t cp) {
        return (cp >= '0' && cp <= '9');
    }
    static bool is_upper(uint32_t cp) {
        return (cp >= 'A' && cp <= 'Z') || (cp >= 0xC0 && cp <= 0xD6) || (cp >= 0xD8 && cp <= 0xDE);
    }
    static bool is_lower(uint32_t cp) {
        return (cp >= 'a' && cp <= 'z') || (cp >= 0xDF && cp <= 0xF6) || (cp >= 0xF8 && cp <= 0xFF);
    }
    static bool is_letter(uint32_t cp) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
        if (cp >= 0xC0 && cp <= 0x2AF && cp != 0xD7 && cp != 0xF7) return true;
        if (cp >= 0x370 && cp <= 0x1FFF) return true;
        if (cp >= 0x2C00 && cp <= 0xD7FF) return true;
        if (cp >= 0xF900 && cp <= 0x2FA1F) return true;
        return false;
    }

    static size_t match_contraction(const std::string& s, size_t pos) {
        if (pos + 2 <= s.size() && s[pos] == '\'') {
            char c1 = char(std::tolower(uint8_t(s[pos + 1])));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return pos + 2;
            if (pos + 3 <= s.size()) {
                char c2 = char(std::tolower(uint8_t(s[pos + 2])));
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return pos + 3;
            }
        }
        return pos;
    }

    static std::vector<std::string> pretokenize(const std::string& text) {
        std::vector<std::string> pieces;
        size_t i = 0;
        const size_t n = text.size();
        auto peek = [&](size_t p) -> std::pair<uint32_t, size_t> {
            size_t q = p;
            uint32_t cp = decode_utf8(text, q);
            return {cp, q};
        };

        while (i < n) {
            auto [cp0, next0] = peek(i);

            // Alt 1 & 2: [^\r\n\p{L}\p{N}]? (letters...) (?i:'s|'t|'re|'ve|'m|'ll|'d)?
            bool starts_letter = is_letter(cp0);
            bool opt_prefix = (!is_newline(cp0) && !is_letter(cp0) && !is_digit(cp0));
            if (starts_letter || (opt_prefix && next0 < n && is_letter(peek(next0).first))) {
                size_t p = starts_letter ? i : next0;
                // Consume letters (split Upper*Lower+ vs Upper+Lower*)
                // First check if we have Upper*Lower+
                size_t q = p;
                while (q < n) {
                    auto [c, nq] = peek(q);
                    if (!is_letter(c) || is_lower(c)) break;
                    q = nq;
                }
                if (q < n && is_lower(peek(q).first)) {
                    while (q < n && is_lower(peek(q).first)) q = peek(q).second;
                    q = match_contraction(text, q);
                    pieces.push_back(text.substr(i, q - i));
                    i = q;
                    continue;
                }
                // Else Upper+ (or general letters) + Lower*
                if (q > p) {
                    while (q < n && is_lower(peek(q).first)) q = peek(q).second;
                    q = match_contraction(text, q);
                    pieces.push_back(text.substr(i, q - i));
                    i = q;
                    continue;
                }
            }

            // Alt 3: \p{N}{1,3}
            if (is_digit(cp0)) {
                size_t q = next0;
                int cnt = 1;
                while (cnt < 3 && q < n && is_digit(peek(q).first)) { q = peek(q).second; ++cnt; }
                pieces.push_back(text.substr(i, q - i));
                i = q;
                continue;
            }

            // Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
            if ((!is_space(cp0) && !is_letter(cp0) && !is_digit(cp0)) ||
                (cp0 == ' ' && next0 < n && !is_space(peek(next0).first) && !is_letter(peek(next0).first) && !is_digit(peek(next0).first))) {
                size_t q = (cp0 == ' ') ? next0 : i;
                while (q < n) {
                    auto [c, nq] = peek(q);
                    if (is_space(c) || is_letter(c) || is_digit(c)) break;
                    q = nq;
                }
                while (q < n && (text[q] == '\r' || text[q] == '\n' || text[q] == '/')) ++q;
                pieces.push_back(text.substr(i, q - i));
                i = q;
                continue;
            }

            // Alt 5: \s*[\r\n]+
            if (is_space(cp0)) {
                size_t q = i;
                size_t last_nl = std::string::npos;
                while (q < n) {
                    auto [c, nq] = peek(q);
                    if (!is_space(c)) break;
                    if (is_newline(c)) last_nl = nq;
                    q = nq;
                }
                if (last_nl != std::string::npos) {
                    pieces.push_back(text.substr(i, last_nl - i));
                    i = last_nl;
                    continue;
                }
                // Alt 6: \s+(?!\S) or Alt 7: \s+
                if (q < n && q - i > 1) {
                    // Leave the last space for the next token if followed by non-space
                    size_t prev = i;
                    while (true) {
                        auto [c, np] = peek(prev);
                        if (np >= q) break;
                        prev = np;
                    }
                    pieces.push_back(text.substr(i, prev - i));
                    i = prev;
                    continue;
                }
                pieces.push_back(text.substr(i, q - i));
                i = q;
                continue;
            }

            pieces.push_back(text.substr(i, next0 - i));
            i = next0;
        }
        return pieces;
    }

    std::vector<int> bpe_encode_piece(const std::string& raw_piece) const {
        std::string bl;
        bl.reserve(raw_piece.size() * 2);
        for (uint8_t b : raw_piece) bl += byte_to_utf8_[b];

        auto exact = token_to_id_.find(bl);
        if (exact != token_to_id_.end()) return {exact->second};

        std::vector<int> ids;
        for (size_t i = 0; i < bl.size();) {
            size_t start = i;
            decode_utf8(bl, i);
            auto it = token_to_id_.find(bl.substr(start, i - start));
            if (it != token_to_id_.end()) ids.push_back(it->second);
        }
        if (ids.size() <= 1) return ids;

        while (ids.size() > 1) {
            uint32_t best_rank = std::numeric_limits<uint32_t>::max();
            size_t best_idx = std::string::npos;
            for (size_t j = 0; j + 1 < ids.size(); ++j) {
                uint64_t key = (uint64_t(uint32_t(ids[j])) << 32) | uint32_t(ids[j + 1]);
                auto it = merge_ranks_.find(key);
                if (it != merge_ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = j;
                }
            }
            if (best_idx == std::string::npos) break;
            std::string merged = id_to_token_[ids[best_idx]] + id_to_token_[ids[best_idx + 1]];
            auto it = token_to_id_.find(merged);
            if (it == token_to_id_.end()) break;
            ids[best_idx] = it->second;
            ids.erase(ids.begin() + best_idx + 1);
        }
        return ids;
    }

public:
    int eos_id = 200006;
    int text_id = 200004;
    int thinking_id = -1;
    int image_token_id = 200054;

    explicit Tokenizer(const std::filesystem::path& tokenizer_json_path) {
        init_byte_tables();
        std::ifstream ifs(tokenizer_json_path, std::ios::binary);
        require(ifs.is_open(), "Cannot open tokenizer.json: " + tokenizer_json_path.string());
        std::ostringstream ss;
        ss << ifs.rdbuf();
        std::string src = ss.str();

        id_to_token_.resize(201024);
        is_special_.assign(201024, false);

        // 1. Parse added_tokens
        size_t pos = src.find("\"added_tokens\"");
        require(pos != std::string::npos, "Missing added_tokens in tokenizer.json");
        pos = src.find('[', pos);
        require(pos != std::string::npos, "Invalid added_tokens");
        ++pos;
        while (pos < src.size()) {
            skip_ws(src, pos);
            if (src[pos] == ']') break;
            if (src[pos] == ',') { ++pos; continue; }
            require(src[pos] == '{', "Expected '{' in added_tokens");
            size_t end_obj = src.find('}', pos);
            std::string obj_str = src.substr(pos, end_obj - pos + 1);
            auto obj = minijson::parse(obj_str);
            int id = int(obj.get("id")->as_int());
            std::string content = obj.get("content")->as_string();
            bool special = obj.get("special") && obj.get("special")->as_bool();
            if (id >= int(id_to_token_.size())) {
                id_to_token_.resize(id + 1);
                is_special_.resize(id + 1, false);
            }
            id_to_token_[id] = content;
            token_to_id_[content] = id;
            is_special_[id] = special;
            added_tokens_.emplace_back(content, id);
            pos = end_obj + 1;
        }
        std::sort(added_tokens_.begin(), added_tokens_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        // 2. Parse model.vocab
        size_t vpos = src.find("\"vocab\"", pos);
        require(vpos != std::string::npos, "Missing vocab in tokenizer.json");
        vpos = src.find('{', vpos);
        require(vpos != std::string::npos, "Invalid vocab");
        ++vpos;
        token_to_id_.reserve(210000);
        while (vpos < src.size()) {
            skip_ws(src, vpos);
            if (src[vpos] == '}') { ++vpos; break; }
            if (src[vpos] == ',') { ++vpos; continue; }
            std::string tok = read_json_string(src, vpos);
            skip_ws(src, vpos);
            require(src[vpos] == ':', "Expected ':' in vocab");
            ++vpos;
            int id = read_json_int(src, vpos);
            if (id >= int(id_to_token_.size())) {
                id_to_token_.resize(id + 1);
                is_special_.resize(id + 1, false);
            }
            id_to_token_[id] = tok;
            token_to_id_[tok] = id;
        }

        // 3. Parse model.merges
        size_t mpos = src.find("\"merges\"", vpos);
        require(mpos != std::string::npos, "Missing merges in tokenizer.json");
        mpos = src.find('[', mpos);
        require(mpos != std::string::npos, "Invalid merges");
        ++mpos;
        merge_ranks_.reserve(450000);
        uint32_t rank = 0;
        while (mpos < src.size()) {
            skip_ws(src, mpos);
            if (src[mpos] == ']') break;
            if (src[mpos] == ',') { ++mpos; continue; }
            std::string a, b;
            if (src[mpos] == '[') {
                ++mpos; skip_ws(src, mpos);
                a = read_json_string(src, mpos);
                skip_ws(src, mpos);
                if (src[mpos] == ',') ++mpos;
                skip_ws(src, mpos);
                b = read_json_string(src, mpos);
                skip_ws(src, mpos);
                require(src[mpos] == ']', "Expected ']' in merge pair");
                ++mpos;
            } else {
                std::string pair_str = read_json_string(src, mpos);
                size_t sp = pair_str.find(' ');
                require(sp != std::string::npos, "Invalid merge string");
                a = pair_str.substr(0, sp);
                b = pair_str.substr(sp + 1);
            }
            auto ia = token_to_id_.find(a);
            auto ib = token_to_id_.find(b);
            if (ia != token_to_id_.end() && ib != token_to_id_.end()) {
                uint64_t key = (uint64_t(uint32_t(ia->second)) << 32) | uint32_t(ib->second);
                merge_ranks_[key] = rank;
            }
            ++rank;
        }

        if (auto it = token_to_id_.find("<|content_model_end_sampling|>"); it != token_to_id_.end()) eos_id = it->second;
        if (auto it = token_to_id_.find("<|content_text|>"); it != token_to_id_.end()) text_id = it->second;
        if (auto it = token_to_id_.find("<|content_thinking|>"); it != token_to_id_.end()) thinking_id = it->second;
        if (auto it = token_to_id_.find("<|unused_200054|>"); it != token_to_id_.end()) image_token_id = it->second;
    }

    bool is_special_id(int id) const {
        return id >= 0 && size_t(id) < is_special_.size() && is_special_[id];
    }

    std::vector<int> encode(const std::string& text) const {
        std::vector<int> result;
        size_t pos = 0;
        size_t plain_start = 0;
        while (pos < text.size()) {
            int matched_id = -1;
            size_t matched_len = 0;
            if (text[pos] == '<') {
                for (const auto& [tok, id] : added_tokens_) {
                    if (pos + tok.size() <= text.size() && text.compare(pos, tok.size(), tok) == 0) {
                        matched_id = id;
                        matched_len = tok.size();
                        break;
                    }
                }
            }
            if (matched_id >= 0) {
                if (pos > plain_start) {
                    for (const auto& piece : pretokenize(text.substr(plain_start, pos - plain_start))) {
                        auto ids = bpe_encode_piece(piece);
                        result.insert(result.end(), ids.begin(), ids.end());
                    }
                }
                result.push_back(matched_id);
                pos += matched_len;
                plain_start = pos;
            } else {
                ++pos;
            }
        }
        if (plain_start < text.size()) {
            for (const auto& piece : pretokenize(text.substr(plain_start))) {
                auto ids = bpe_encode_piece(piece);
                result.insert(result.end(), ids.begin(), ids.end());
            }
        }
        return result;
    }

    std::string decode_token(int id, bool skip_special = false) const {
        if (id < 0 || size_t(id) >= id_to_token_.size()) return "";
        if (is_special_[id]) return skip_special ? "" : id_to_token_[id];
        const std::string& bl = id_to_token_[id];
        std::string out;
        for (size_t i = 0; i < bl.size();) {
            size_t s = i;
            decode_utf8(bl, i);
            auto it = utf8_to_byte_.find(bl.substr(s, i - s));
            if (it != utf8_to_byte_.end()) out.push_back(char(it->second));
            else out.append(bl, s, i - s);
        }
        return out;
    }

    std::string decode(const std::vector<int>& ids, bool skip_special = false) const {
        std::string out;
        for (int id : ids) out += decode_token(id, skip_special);
        return out;
    }
};

// Format OpenAI messages + tools + reasoning_effort matching model/chat_template.jinja
inline std::string apply_chat_template(const minijson::Value& messages,
                                       const minijson::Value* tools,
                                       const std::string& reasoning_effort,
                                       bool add_generation_prompt = true) {
    auto effort_str = [&](const std::string& eff) -> std::string {
        if (eff == "none" || eff == "0" || eff == "0.0") return "0";
        if (eff == "minimal") return "0.1";
        if (eff == "low") return "0.2";
        if (eff == "medium") return "0.7";
        if (eff == "high" || eff.empty()) return "0.9";
        if (eff == "xhigh" || eff == "max") return "0.99";
        return eff;
    };
    std::string effort_msg = "<|message_system|><|content_text|>Thinking effort level: " + effort_str(reasoning_effort) + "<|end_message|>";
    std::string out;

    if (tools && tools->is_array() && !tools->arr_val.empty()) {
        minijson::Value specs;
        specs.type = minijson::Type::Array;
        for (const auto& t : tools->arr_val) {
            const auto* fn = t.get("function") ? t.get("function") : &t;
            minijson::Value spec;
            spec["description"] = fn->get("description") && fn->get("description")->is_string() ? fn->get("description")->as_string() : "";
            spec["name"] = fn->get("name") ? fn->get("name")->as_string() : "";
            spec["parameters"] = fn->get("parameters") ? *fn->get("parameters") : minijson::Value();
            if (spec["parameters"].is_null()) spec["parameters"].type = minijson::Type::Object;
            spec["type"] = t.get("type") && t.get("type")->is_string() ? t.get("type")->as_string() : "function";
            specs.push_back(spec);
        }
        out += "<|message_system|>tool_declare<|content_xml|>" + specs.dump() + "<|end_message|>";
    }

    bool effort_emitted = false;
    for (const auto& msg : messages.arr_val) {
        std::string role = msg.get("role") ? msg.get("role")->as_string() : "";
        if (role == "developer") role = "system";
        std::string rtok;
        if (role == "user") rtok = "<|message_user|>";
        else if (role == "assistant") rtok = "<|message_model|>";
        else if (role == "system") rtok = "<|message_system|>";
        else if (role == "tool") rtok = "<|message_tool|>";
        else throw std::runtime_error("unsupported message role: " + role);

        if (!effort_emitted && role != "system") {
            out += effort_msg;
            effort_emitted = true;
        }
        if (role == "tool") {
            if (msg.get("name") && msg.get("name")->is_string()) rtok += msg.get("name")->as_string();
        } else if (role == "assistant" && msg.get("name") && msg.get("name")->is_string()) {
            rtok += msg.get("name")->as_string();
        }

        if (role == "assistant" && msg.get("reasoning_content") && msg.get("reasoning_content")->is_string() && !msg.get("reasoning_content")->as_string().empty()) {
            out += rtok + "<|content_thinking|>" + msg.get("reasoning_content")->as_string() + "<|end_message|>";
        }

        if (const auto* content = msg.get("content")) {
            if (content->is_string()) {
                bool has_other = (role == "assistant") && ((msg.get("tool_calls") && !msg.get("tool_calls")->arr_val.empty()) ||
                    (msg.get("reasoning_content") && !msg.get("reasoning_content")->as_string().empty()));
                if (!content->as_string().empty() || !has_other) {
                    out += rtok + "<|content_text|>" + content->as_string() + "<|end_message|>";
                }
            } else if (content->is_array()) {
                for (const auto& part : content->arr_val) {
                    if (part.is_string()) {
                        out += rtok + "<|content_text|>" + part.as_string() + "<|end_message|>";
                    } else {
                        std::string ptype = part.get("type") && part.get("type")->is_string() ? part.get("type")->as_string() : "text";
                        if (ptype == "image" || ptype == "input_image" || ptype == "image_url") {
                            out += rtok + "<|content_image|><|unused_200054|><|end_message|>";
                        } else {
                            std::string txt = part.get("text") && part.get("text")->is_string() ? part.get("text")->as_string() : "";
                            out += rtok + "<|content_text|>" + txt + "<|end_message|>";
                        }
                    }
                }
            }
        }
        if (role == "assistant" && msg.get("tool_calls") && msg.get("tool_calls")->is_array()) {
            for (const auto& tc : msg.get("tool_calls")->arr_val) {
                const auto* fn = tc.get("function");
                if (!fn) continue;
                std::string name = fn->get("name")->as_string();
                std::string args_str = "{}";
                if (const auto* a = fn->get("arguments")) {
                    args_str = a->is_string() ? a->as_string() : a->dump();
                }
                out += "<|message_model|>" + name + "<|content_invoke_tool_json|>{\"name\":" + minijson::Value(name).dump() +
                       ",\"args\":" + args_str + "}<|end_message|>";
            }
        }
        if (role == "assistant") out += "<|content_model_end_sampling|>";
    }
    if (!effort_emitted) out += effort_msg;
    if (add_generation_prompt) {
        // Inkling 2 starts model turn with <|message_model|> generated by the model (just like chat_template.jinja!)
    }
    return out;
}

inline std::vector<std::string> extract_image_urls(const minijson::Value& messages) {
    std::vector<std::string> urls;
    if (!messages.is_array()) return urls;
    for (const auto& msg : messages.arr_val) {
        const auto* content = msg.get("content");
        if (!content || !content->is_array()) continue;
        for (const auto& part : content->arr_val) {
            if (!part.is_object()) continue;
            std::string ptype = part.get("type") && part.get("type")->is_string() ? part.get("type")->as_string() : "";
            if (ptype == "image" || ptype == "input_image" || ptype == "image_url") {
                std::string url;
                if (const auto* iu = part.get("image_url")) {
                    if (iu->is_string()) url = iu->as_string();
                    else if (iu->is_object() && iu->get("url") && iu->get("url")->is_string()) url = iu->get("url")->as_string();
                } else if (const auto* im = part.get("image")) {
                    if (im->is_string()) url = im->as_string();
                    else if (im->is_object() && im->get("url") && im->get("url")->is_string()) url = im->get("url")->as_string();
                } else if (const auto* u = part.get("url")) {
                    if (u->is_string()) url = u->as_string();
                }
                if (!url.empty()) urls.push_back(std::move(url));
            }
        }
    }
    return urls;
}

} // namespace inkling
