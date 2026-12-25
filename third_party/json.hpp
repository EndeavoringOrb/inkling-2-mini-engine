#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <sstream>
#include <stdexcept>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <limits>

namespace minijson {

enum class Type { Null, Bool, Number, String, Array, Object };

struct Value {
    Type type = Type::Null;
    bool bool_val = false;
    double num_val = 0.0;
    std::string str_val;
    std::vector<Value> arr_val;
    std::unordered_map<std::string, Value> obj_val;

    Value() : type(Type::Null) {}
    Value(bool b) : type(Type::Bool), bool_val(b) {}
    Value(int n) : type(Type::Number), num_val(n) {}
    Value(int64_t n) : type(Type::Number), num_val(static_cast<double>(n)) {}
    Value(size_t n) : type(Type::Number), num_val(static_cast<double>(n)) {}
    Value(double n) : type(Type::Number), num_val(n) {}
    Value(const char* s) : type(Type::String), str_val(s) {}
    Value(const std::string& s) : type(Type::String), str_val(s) {}

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Number; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    const std::string& as_string() const { return str_val; }
    double as_number() const { return num_val; }
    int64_t as_int() const { return static_cast<int64_t>(num_val); }
    bool as_bool() const { return bool_val; }

    Value& operator[](const std::string& key) {
        if (type != Type::Object) {
            type = Type::Object;
            obj_val.clear();
        }
        return obj_val[key];
    }

    const Value* get(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        auto it = obj_val.find(key);
        if (it != obj_val.end()) return &it->second;
        return nullptr;
    }

    Value& operator[](size_t index) {
        if (type != Type::Array) {
            type = Type::Array;
            arr_val.clear();
        }
        if (index >= arr_val.size()) {
            arr_val.resize(index + 1);
        }
        return arr_val[index];
    }

    void push_back(const Value& val) {
        if (type != Type::Array) {
            type = Type::Array;
            arr_val.clear();
        }
        arr_val.push_back(val);
    }

    std::string dump() const {
        switch (type) {
            case Type::Null: return "null";
            case Type::Bool: return bool_val ? "true" : "false";
            case Type::Number: {
                if (num_val == static_cast<int64_t>(num_val)) {
                    return std::to_string(static_cast<int64_t>(num_val));
                }
                std::ostringstream ss;
                ss.precision(std::numeric_limits<double>::max_digits10);
                ss << num_val;
                return ss.str();
            }
            case Type::String: return quote(str_val);
            case Type::Array: {
                std::string res = "[";
                for (size_t i = 0; i < arr_val.size(); ++i) {
                    if (i > 0) res += ",";
                    res += arr_val[i].dump();
                }
                res += "]";
                return res;
            }
            case Type::Object: {
                std::string res = "{";
                size_t idx = 0;
                for (const auto& kv : obj_val) {
                    if (idx++ > 0) res += ",";
                    res += quote(kv.first) + ":" + kv.second.dump();
                }
                res += "}";
                return res;
            }
        }
        return "null";
    }

    // UTF-8 is emitted as-is; only quotes, backslashes and control characters are escaped.
    static std::string quote(const std::string& s) {
        std::string res = "\"";
        for (char c : s) {
            if (c == '"') res += "\\\"";
            else if (c == '\\') res += "\\\\";
            else if (c == '\b') res += "\\b";
            else if (c == '\f') res += "\\f";
            else if (c == '\n') res += "\\n";
            else if (c == '\r') res += "\\r";
            else if (c == '\t') res += "\\t";
            else if (static_cast<unsigned char>(c) < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                res += buf;
            }
            else res += c;
        }
        res += "\"";
        return res;
    }
};

inline void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

class Parser {
    const std::string& src;
    size_t pos = 0;

    void skip_whitespace() {
        while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\n' || src[pos] == '\r')) {
            pos++;
        }
    }

public:
    Parser(const std::string& s) : src(s) {}

    Value parse() {
        skip_whitespace();
        if (pos >= src.size()) return Value();
        char c = src[pos];
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return parse_string();
        if (c == 't' || c == 'f') return parse_bool();
        if (c == 'n') return parse_null();
        if (c == '-' || std::isdigit(c)) return parse_number();
        return Value();
    }

private:
    Value parse_object() {
        pos++; // skip '{'
        Value val;
        val.type = Type::Object;
        while (pos < src.size()) {
            skip_whitespace();
            if (pos >= src.size()) break;
            if (src[pos] == '}') {
                pos++;
                break;
            }
            if (src[pos] == ',') {
                pos++;
                continue;
            }
            Value k = parse_string();
            skip_whitespace();
            if (pos < src.size() && src[pos] == ':') pos++;
            Value v = parse();
            val.obj_val[k.as_string()] = v;
        }
        return val;
    }

    Value parse_array() {
        pos++; // skip '['
        Value val;
        val.type = Type::Array;
        while (pos < src.size()) {
            skip_whitespace();
            if (pos >= src.size()) break;
            if (src[pos] == ']') {
                pos++;
                break;
            }
            if (src[pos] == ',') {
                pos++;
                continue;
            }
            val.arr_val.push_back(parse());
        }
        return val;
    }

    Value parse_string() {
        pos++; // skip '"'
        std::string s;
        while (pos < src.size()) {
            char c = src[pos++];
            if (c == '"') break;
            if (c == '\\' && pos < src.size()) {
                char esc = src[pos++];
                if (esc == '"') s += '"';
                else if (esc == '\\') s += '\\';
                else if (esc == '/') s += '/';
                else if (esc == 'b') s += '\b';
                else if (esc == 'f') s += '\f';
                else if (esc == 'n') s += '\n';
                else if (esc == 'r') s += '\r';
                else if (esc == 't') s += '\t';
                else if (esc == 'u') {
                    // \uXXXX, with UTF-16 surrogate pairs combined (e.g. "😊" -> U+1F60A)
                    uint32_t cp = parse_hex4();
                    if (cp >= 0xD800 && cp < 0xDC00 && src.compare(pos, 2, "\\u") == 0) {
                        size_t save = pos;
                        pos += 2;
                        uint32_t lo = parse_hex4();
                        if (lo >= 0xDC00 && lo < 0xE000) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        } else {
                            pos = save;
                        }
                    }
                    if (cp >= 0xD800 && cp < 0xE000) cp = 0xFFFD; // unpaired surrogate
                    append_utf8(s, cp);
                }
                else s += esc;
            } else {
                s += c;
            }
        }
        Value val;
        val.type = Type::String;
        val.str_val = s;
        return val;
    }

    uint32_t parse_hex4() {
        uint32_t v = 0;
        for (int i = 0; i < 4 && pos < src.size(); ++i, ++pos) {
            char h = src[pos];
            int d = (h >= '0' && h <= '9') ? h - '0' : (h >= 'a' && h <= 'f') ? h - 'a' + 10 : (h >= 'A' && h <= 'F') ? h - 'A' + 10 : -1;
            if (d < 0) break;
            v = v * 16 + static_cast<uint32_t>(d);
        }
        return v;
    }

    Value parse_number() {
        size_t start = pos;
        if (src[pos] == '-') pos++;
        while (pos < src.size() && (std::isdigit(src[pos]) || src[pos] == '.' || src[pos] == 'e' || src[pos] == 'E' || src[pos] == '+' || src[pos] == '-')) {
            pos++;
        }
        double d = std::stod(src.substr(start, pos - start));
        Value val;
        val.type = Type::Number;
        val.num_val = d;
        return val;
    }

    Value parse_bool() {
        if (src.substr(pos, 4) == "true") {
            pos += 4;
            return Value(true);
        }
        if (src.substr(pos, 5) == "false") {
            pos += 5;
            return Value(false);
        }
        return Value(false);
    }

    Value parse_null() {
        if (src.substr(pos, 4) == "null") {
            pos += 4;
        }
        return Value();
    }
};

inline Value parse(const std::string& str) {
    Parser p(str);
    return p.parse();
}

} // namespace minijson
