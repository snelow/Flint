#pragma once

#include "gguf.hpp"
#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

class Qwen3Tokenizer {
public:
    std::vector<std::string> id_to_token;
    std::vector<int32_t> token_types;
    std::unordered_map<std::string, int32_t> token_to_id;

    struct PairHash {
        size_t operator()(const std::pair<std::string, std::string> & p) const {
            return std::hash<std::string>{}(p.first) ^ (std::hash<std::string>{}(p.second) * 1099511628211ULL);
        }
    };
    std::unordered_map<std::pair<std::string, std::string>, int32_t, PairHash> bpe_ranks;

    std::vector<std::pair<std::string, int32_t>> special_tokens;

    int32_t bos_id = 151643;
    int32_t eos_id = 151645; // <|im_end|>
    int32_t im_start_id = 151644;
    int32_t im_end_id = 151645;
    int32_t vision_start_id = 151652;
    int32_t vision_end_id = 151653;
    int32_t image_pad_id = 151655;
    int32_t tool_call_start_id = 151657;
    int32_t tool_call_end_id = 151658;
    int32_t turn_end_id = 151645; // alias for server.hpp compatibility
    int32_t pad_id = 151643;

    std::string byte_to_gpt2[256];
    std::unordered_map<std::string, uint8_t> gpt2_to_byte;

    Qwen3Tokenizer() { init_byte_tables(); }

    void init_byte_tables() {
        auto codepoint_to_utf8 = [](int cp) -> std::string {
            std::string s;
            if (cp < 0x80) {
                s.push_back((char)cp);
            } else if (cp < 0x800) {
                s.push_back((char)(0xC0 | (cp >> 6)));
                s.push_back((char)(0x80 | (cp & 0x3F)));
            } else {
                s.push_back((char)(0xE0 | (cp >> 12)));
                s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                s.push_back((char)(0x80 | (cp & 0x3F)));
            }
            return s;
        };

        bool is_direct[256] = {};
        for (int b = 33; b <= 126; ++b) is_direct[b] = true;
        for (int b = 161; b <= 172; ++b) is_direct[b] = true;
        for (int b = 174; b <= 255; ++b) is_direct[b] = true;

        int n = 0;
        for (int b = 0; b < 256; ++b) {
            int cp = is_direct[b] ? b : (256 + n++);
            byte_to_gpt2[b] = codepoint_to_utf8(cp);
            gpt2_to_byte[byte_to_gpt2[b]] = (uint8_t)b;
        }
    }

    void load(const GGUFFile & gguf) {
        bos_id = (int32_t)gguf.get_i64("tokenizer.ggml.bos_token_id", 151643);
        eos_id = (int32_t)gguf.get_i64("tokenizer.ggml.eos_token_id", 151645);
        pad_id = (int32_t)gguf.get_i64("tokenizer.ggml.padding_token_id", 151643);

        id_to_token = gguf.get_str_array("tokenizer.ggml.tokens");
        token_types = gguf.get_i32_array("tokenizer.ggml.token_type");

        token_to_id.reserve(id_to_token.size() * 2);
        for (int32_t i = 0; i < (int32_t)id_to_token.size(); ++i) {
            const std::string & tok = id_to_token[i];
            token_to_id[tok] = i;
            if (tok == "<|im_start|>") im_start_id = i;
            else if (tok == "<|im_end|>") { im_end_id = i; turn_end_id = i; }
            else if (tok == "<|vision_start|>") vision_start_id = i;
            else if (tok == "<|vision_end|>") vision_end_id = i;
            else if (tok == "<|image_pad|>") image_pad_id = i;
            else if (tok == "<tool_call>") tool_call_start_id = i;
            else if (tok == "</tool_call>") tool_call_end_id = i;

            bool is_ctrl = (i < (int32_t)token_types.size() && (token_types[i] == 3 || token_types[i] == 4));
            if (is_ctrl && !tok.empty()) {
                special_tokens.emplace_back(tok, i);
            }
        }
        // Also ensure <tool_call>, </tool_call>, <tool_response>, </tool_response>, <think>, </think> are matched as special tokens
        for (const char * extra : {"<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>"}) {
            auto it = token_to_id.find(extra);
            if (it != token_to_id.end()) {
                bool found = false;
                for (const auto & sp : special_tokens) {
                    if (sp.second == it->second) { found = true; break; }
                }
                if (!found) special_tokens.emplace_back(extra, it->second);
            }
        }
        std::sort(special_tokens.begin(), special_tokens.end(),
                  [](const auto & a, const auto & b) { return a.first.size() > b.first.size(); });

        auto merges = gguf.get_str_array("tokenizer.ggml.merges");
        bpe_ranks.reserve(merges.size() * 2);
        for (int32_t i = 0; i < (int32_t)merges.size(); ++i) {
            const std::string & w = merges[i];
            size_t pos = w.find(' ', 1);
            if (pos != std::string::npos) {
                bpe_ranks.emplace(std::make_pair(w.substr(0, pos), w.substr(pos + 1)), i);
            }
        }
    }

    static inline size_t utf8_len(uint8_t c) {
        if ((c & 0x80) == 0) return 1;
        if ((c & 0xE0) == 0xC0) return 2;
        if ((c & 0xF0) == 0xE0) return 3;
        if ((c & 0xF8) == 0xF0) return 4;
        return 1;
    }

    static inline bool is_ascii_letter(uint8_t c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    }
    static inline bool is_ascii_digit(uint8_t c) {
        return (c >= '0' && c <= '9');
    }

    // Qwen2/3 BPE pre-tokenizer: splits text into regex-like chunks before byte-level BPE
    std::vector<std::string> pre_tokenize(const std::string & s) const {
        std::vector<std::string> chunks;
        size_t i = 0, n = s.size();
        while (i < n) {
            uint8_t c = (uint8_t)s[i];
            // 1. Contractions: 's, 't, 're, 've, 'm, 'll, 'd (case-insensitive)
            if (c == '\'' && i + 1 < n) {
                char n1 = (char)std::tolower((unsigned char)s[i + 1]);
                if (n1 == 's' || n1 == 't' || n1 == 'm' || n1 == 'd') {
                    chunks.push_back(s.substr(i, 2));
                    i += 2;
                    continue;
                }
                if (i + 2 < n) {
                    char n2 = (char)std::tolower((unsigned char)s[i + 2]);
                    if ((n1 == 'r' && n2 == 'e') || (n1 == 'v' && n2 == 'e') || (n1 == 'l' && n2 == 'l')) {
                        chunks.push_back(s.substr(i, 3));
                        i += 3;
                        continue;
                    }
                }
            }
            // 2. Newlines run
            if (c == '\n' || c == '\r') {
                size_t j = i;
                while (j < n && (s[j] == '\n' || s[j] == '\r')) ++j;
                chunks.push_back(s.substr(i, j - i));
                i = j;
                continue;
            }
            // 3. Single digit (Qwen splits digits 1-by-1!)
            if (is_ascii_digit(c)) {
                chunks.push_back(s.substr(i, 1));
                i += 1;
                continue;
            }
            // 4. Optional leading space + letters (or non-ASCII UTF-8 letters)
            if (c == ' ' && i + 1 < n && (is_ascii_letter((uint8_t)s[i + 1]) || ((uint8_t)s[i + 1] & 0x80))) {
                size_t j = i + 1;
                while (j < n) {
                    uint8_t cj = (uint8_t)s[j];
                    if (is_ascii_letter(cj)) { ++j; }
                    else if (cj & 0x80) { j += std::min(utf8_len(cj), n - j); }
                    else break;
                }
                chunks.push_back(s.substr(i, j - i));
                i = j;
                continue;
            }
            if (is_ascii_letter(c) || (c & 0x80)) {
                size_t j = i;
                while (j < n) {
                    uint8_t cj = (uint8_t)s[j];
                    if (is_ascii_letter(cj)) { ++j; }
                    else if (cj & 0x80) { j += std::min(utf8_len(cj), n - j); }
                    else break;
                }
                chunks.push_back(s.substr(i, j - i));
                i = j;
                continue;
            }
            // 5. Spaces (if followed by non-newline space or punctuation/digit)
            if (c == ' ' || c == '\t') {
                size_t j = i;
                while (j < n && (s[j] == ' ' || s[j] == '\t')) ++j;
                if (j < n && !is_ascii_letter((uint8_t)s[j]) && !is_ascii_digit((uint8_t)s[j]) &&
                    !((uint8_t)s[j] & 0x80) && s[j] != '\n' && s[j] != '\r') {
                    // Attach single leading space to punctuation run
                    if (j - i > 1) {
                        chunks.push_back(s.substr(i, j - i - 1));
                        i = j - 1;
                    }
                    size_t k = j;
                    while (k < n) {
                        uint8_t ck = (uint8_t)s[k];
                        if (!is_ascii_letter(ck) && !is_ascii_digit(ck) && !(ck & 0x80) &&
                            ck != ' ' && ck != '\t' && ck != '\n' && ck != '\r') {
                            ++k;
                        } else break;
                    }
                    chunks.push_back(s.substr(i, k - i));
                    i = k;
                } else {
                    chunks.push_back(s.substr(i, j - i));
                    i = j;
                }
                continue;
            }
            // 6. Punctuation run
            size_t j = i + 1;
            while (j < n) {
                uint8_t cj = (uint8_t)s[j];
                if (!is_ascii_letter(cj) && !is_ascii_digit(cj) && !(cj & 0x80) &&
                    cj != ' ' && cj != '\t' && cj != '\n' && cj != '\r' && cj != '\'') {
                    ++j;
                } else break;
            }
            chunks.push_back(s.substr(i, j - i));
            i = j;
        }
        return chunks;
    }

    void encode_chunk(const std::string & chunk, std::vector<int32_t> & out) const {
        if (chunk.empty()) return;
        std::vector<std::string> word;
        word.reserve(chunk.size());
        for (unsigned char b : chunk) {
            word.push_back(byte_to_gpt2[b]);
        }
        while (word.size() > 1) {
            int32_t best_rank = 0x7fffffff;
            size_t best_idx = 0;
            bool found = false;
            for (size_t i = 0; i + 1 < word.size(); ++i) {
                auto it = bpe_ranks.find(std::make_pair(word[i], word[i + 1]));
                if (it != bpe_ranks.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                    found = true;
                }
            }
            if (!found) break;
            std::string merged = word[best_idx] + word[best_idx + 1];
            word[best_idx] = std::move(merged);
            word.erase(word.begin() + (ptrdiff_t)best_idx + 1);
        }
        for (const auto & w : word) {
            auto it = token_to_id.find(w);
            if (it != token_to_id.end()) {
                out.push_back(it->second);
            }
        }
    }

    std::vector<int32_t> encode(const std::string & text, bool /*add_bos*/ = false) const {
        std::vector<int32_t> tokens;
        size_t pos = 0;
        while (pos < text.size()) {
            size_t best_off = std::string::npos;
            int32_t best_id = -1;
            size_t best_len = 0;
            for (const auto & sp : special_tokens) {
                size_t found = text.find(sp.first, pos);
                if (found != std::string::npos) {
                    if (found < best_off || (found == best_off && sp.first.size() > best_len)) {
                        best_off = found;
                        best_id = sp.second;
                        best_len = sp.first.size();
                    }
                }
            }
            if (best_off == std::string::npos) {
                for (const auto & ch : pre_tokenize(text.substr(pos))) {
                    encode_chunk(ch, tokens);
                }
                break;
            }
            if (best_off > pos) {
                for (const auto & ch : pre_tokenize(text.substr(pos, best_off - pos))) {
                    encode_chunk(ch, tokens);
                }
            }
            tokens.push_back(best_id);
            pos = best_off + best_len;
        }
        return tokens;
    }

    std::string decode_token(int32_t id) const {
        if (id < 0 || id >= (int32_t)id_to_token.size()) return "";
        if (id < (int32_t)token_types.size() && (token_types[id] == 3 || token_types[id] == 4)) {
            return "";
        }
        const std::string & tok = id_to_token[id];
        std::string out;
        out.reserve(tok.size());
        size_t i = 0;
        while (i < tok.size()) {
            size_t l = std::min(utf8_len((uint8_t)tok[i]), tok.size() - i);
            std::string ch = tok.substr(i, l);
            auto it = gpt2_to_byte.find(ch);
            if (it != gpt2_to_byte.end()) {
                out.push_back((char)it->second);
            } else {
                out += ch;
            }
            i += l;
        }
        return out;
    }

    bool is_eog(int32_t id) const {
        return id == eos_id || id == bos_id || id == im_end_id;
    }
};

