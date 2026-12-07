#pragma once

#include "quants.cuh"

#include <cstdint>
#include <cstring>
#include <cstdio>
#include <string>
#include <vector>
#include <unordered_map>
#include <queue>
#include <algorithm>
#include <functional>
#include <stdexcept>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>

enum gguf_val_type : uint32_t {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12,
};

struct GGUFTensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    int64_t ne[4] = {1, 1, 1, 1};
    uint32_t type = 0;
    uint64_t offset = 0;
    size_t nbytes = 0;
    const void * host_ptr = nullptr;
};

struct GGUFKV {
    uint32_t type = 0;
    uint64_t u64 = 0;
    int64_t  i64 = 0;
    double   f64 = 0.0;
    bool     b   = false;
    std::string str;
    // For arrays, store raw offset in mmap buffer + count + elem type to avoid copying 514k merges needlessly twice
    uint32_t arr_type = 0;
    uint64_t arr_len  = 0;
    const uint8_t * arr_ptr = nullptr;
};

class GGUFFile {
public:
    int fd = -1;
    const uint8_t * base = nullptr;
    size_t file_size = 0;
    uint64_t alignment = 32;
    uint64_t data_offset = 0;

    std::unordered_map<std::string, GGUFKV> kvs;
    std::vector<GGUFTensorInfo> tensors;
    std::unordered_map<std::string, size_t> tensor_map;

    GGUFFile() = default;
    ~GGUFFile() { close(); }

    GGUFFile(const GGUFFile &) = delete;
    GGUFFile & operator=(const GGUFFile &) = delete;

    void close() {
        if (base && base != MAP_FAILED) {
            munmap((void *)base, file_size);
            base = nullptr;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }

    static inline size_t scalar_size(uint32_t t) {
        switch (t) {
            case GGUF_TYPE_UINT8:
            case GGUF_TYPE_INT8:
            case GGUF_TYPE_BOOL:    return 1;
            case GGUF_TYPE_UINT16:
            case GGUF_TYPE_INT16:   return 2;
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:
            case GGUF_TYPE_FLOAT32: return 4;
            case GGUF_TYPE_UINT64:
            case GGUF_TYPE_INT64:
            case GGUF_TYPE_FLOAT64: return 8;
            default: return 0;
        }
    }

    void open(const std::string & path) {
        close();
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Failed to open GGUF: " + path);
        struct stat st{};
        if (fstat(fd, &st) != 0) throw std::runtime_error("fstat failed: " + path);
        file_size = (size_t)st.st_size;

        void * p = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
        base = (const uint8_t *)p;
        madvise((void *)base, file_size, MADV_RANDOM);

        size_t cur = 0;
        auto read_u32 = [&]() -> uint32_t {
            uint32_t v; std::memcpy(&v, base + cur, 4); cur += 4; return v;
        };
        auto read_i32 = [&]() -> int32_t {
            int32_t v; std::memcpy(&v, base + cur, 4); cur += 4; return v;
        };
        auto read_u64 = [&]() -> uint64_t {
            uint64_t v; std::memcpy(&v, base + cur, 8); cur += 8; return v;
        };
        auto read_i64 = [&]() -> int64_t {
            int64_t v; std::memcpy(&v, base + cur, 8); cur += 8; return v;
        };
        auto read_f32 = [&]() -> float {
            float v; std::memcpy(&v, base + cur, 4); cur += 4; return v;
        };
        auto read_f64 = [&]() -> double {
            double v; std::memcpy(&v, base + cur, 8); cur += 8; return v;
        };
        auto read_str = [&]() -> std::string {
            uint64_t len = read_u64();
            std::string s((const char *)(base + cur), (size_t)len);
            cur += (size_t)len;
            return s;
        };

        if (std::memcmp(base, "GGUF", 4) != 0) {
            throw std::runtime_error("Invalid GGUF magic: " + path);
        }
        cur += 4;
        uint32_t version = read_u32();
        if (version < 2 || version > 3) {
            throw std::runtime_error("Unsupported GGUF version");
        }
        uint64_t n_tensors = read_u64();
        uint64_t n_kv      = read_u64();

        std::function<void(uint32_t)> skip_val = [&](uint32_t vt) {
            if (vt == GGUF_TYPE_STRING) {
                uint64_t len = read_u64();
                cur += (size_t)len;
            } else if (vt == GGUF_TYPE_ARRAY) {
                uint32_t at = read_u32();
                uint64_t al = read_u64();
                size_t ss = scalar_size(at);
                if (ss > 0) {
                    cur += ss * (size_t)al;
                } else {
                    for (uint64_t i = 0; i < al; ++i) skip_val(at);
                }
            } else {
                cur += scalar_size(vt);
            }
        };

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = read_str();
            uint32_t vt = read_u32();
            GGUFKV kv;
            kv.type = vt;
            switch (vt) {
                case GGUF_TYPE_UINT8:   kv.u64 = base[cur++]; kv.i64 = (int64_t)kv.u64; break;
                case GGUF_TYPE_INT8:    kv.i64 = (int8_t)base[cur++]; kv.u64 = (uint64_t)kv.i64; break;
                case GGUF_TYPE_UINT16:  { uint16_t v; std::memcpy(&v, base + cur, 2); cur += 2; kv.u64 = v; kv.i64 = v; break; }
                case GGUF_TYPE_INT16:   { int16_t  v; std::memcpy(&v, base + cur, 2); cur += 2; kv.i64 = v; kv.u64 = (uint64_t)v; break; }
                case GGUF_TYPE_UINT32:  kv.u64 = read_u32(); kv.i64 = (int64_t)kv.u64; break;
                case GGUF_TYPE_INT32:   kv.i64 = read_i32(); kv.u64 = (uint64_t)kv.i64; break;
                case GGUF_TYPE_UINT64:  kv.u64 = read_u64(); kv.i64 = (int64_t)kv.u64; break;
                case GGUF_TYPE_INT64:   kv.i64 = read_i64(); kv.u64 = (uint64_t)kv.i64; break;
                case GGUF_TYPE_FLOAT32: kv.f64 = read_f32(); break;
                case GGUF_TYPE_FLOAT64: kv.f64 = read_f64(); break;
                case GGUF_TYPE_BOOL:    kv.b = base[cur++] != 0; kv.u64 = kv.b ? 1 : 0; break;
                case GGUF_TYPE_STRING:  kv.str = read_str(); break;
                case GGUF_TYPE_ARRAY: {
                    kv.arr_type = read_u32();
                    kv.arr_len  = read_u64();
                    kv.arr_ptr  = base + cur;
                    size_t ss = scalar_size(kv.arr_type);
                    if (ss > 0) {
                        cur += ss * (size_t)kv.arr_len;
                    } else {
                        for (uint64_t j = 0; j < kv.arr_len; ++j) skip_val(kv.arr_type);
                    }
                    break;
                }
                default: throw std::runtime_error("Unknown KV type in GGUF");
            }
            if (key == "general.alignment") alignment = kv.u64;
            kvs.emplace(std::move(key), std::move(kv));
        }

        tensors.resize(n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            GGUFTensorInfo & ti = tensors[i];
            ti.name = read_str();
            ti.n_dims = read_u32();
            for (uint32_t d = 0; d < ti.n_dims; ++d) {
                ti.ne[d] = (int64_t)read_u64();
            }
            ti.type = read_u32();
            ti.offset = read_u64();
            int64_t nrows = ti.ne[1] * ti.ne[2] * ti.ne[3];
            ti.nbytes = flint_row_nbytes(ti.type, ti.ne[0]) * (size_t)nrows;
            tensor_map[ti.name] = (size_t)i;
        }

        data_offset = (cur + alignment - 1) & ~(alignment - 1);
        for (auto & ti : tensors) {
            ti.host_ptr = base + data_offset + ti.offset;
        }
    }

    const GGUFTensorInfo * find_tensor(const std::string & name) const {
        auto it = tensor_map.find(name);
        if (it == tensor_map.end()) return nullptr;
        return &tensors[it->second];
    }

    const GGUFTensorInfo & get_tensor(const std::string & name) const {
        const GGUFTensorInfo * t = find_tensor(name);
        if (!t) throw std::runtime_error("Missing tensor: " + name);
        return *t;
    }

    int64_t get_i64(const std::string & key, int64_t def = 0) const {
        auto it = kvs.find(key);
        return it == kvs.end() ? def : it->second.i64;
    }

    double get_f64(const std::string & key, double def = 0.0) const {
        auto it = kvs.find(key);
        return it == kvs.end() ? def : it->second.f64;
    }

    std::string get_str(const std::string & key, const std::string & def = "") const {
        auto it = kvs.find(key);
        return it == kvs.end() ? def : it->second.str;
    }

    std::vector<std::string> get_str_array(const std::string & key) const {
        std::vector<std::string> out;
        auto it = kvs.find(key);
        if (it == kvs.end() || it->second.type != GGUF_TYPE_ARRAY || it->second.arr_type != GGUF_TYPE_STRING) {
            return out;
        }
        const uint8_t * p = it->second.arr_ptr;
        uint64_t n = it->second.arr_len;
        out.reserve((size_t)n);
        for (uint64_t i = 0; i < n; ++i) {
            uint64_t len; std::memcpy(&len, p, 8); p += 8;
            out.emplace_back((const char *)p, (size_t)len);
            p += (size_t)len;
        }
        return out;
    }

    std::vector<int32_t> get_i32_array(const std::string & key) const {
        std::vector<int32_t> out;
        auto it = kvs.find(key);
        if (it == kvs.end() || it->second.type != GGUF_TYPE_ARRAY) return out;
        const uint8_t * p = it->second.arr_ptr;
        uint64_t n = it->second.arr_len;
        out.resize((size_t)n);
        if (it->second.arr_type == GGUF_TYPE_INT32 || it->second.arr_type == GGUF_TYPE_UINT32) {
            std::memcpy(out.data(), p, (size_t)n * 4);
        }
        return out;
    }
};

// -----------------------------------------------------------------------------
// Gemma-4 SPM-BPE Tokenizer (matches llama.cpp LLAMA_VOCAB_PRE_TYPE_GEMMA4)
// -----------------------------------------------------------------------------

class Gemma4Tokenizer {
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

    // Special / control / user-defined tokens sorted longest-first for greedy matching
    std::vector<std::pair<std::string, int32_t>> special_tokens;
    std::vector<int32_t> suppress_tokens;

    int32_t bos_id = 2;
    int32_t eos_id = 1;
    int32_t unk_id = 3;
    int32_t pad_id = 0;
    int32_t turn_end_id = -1; // <turn|>

    void load(const GGUFFile & gguf) {
        bos_id = (int32_t)gguf.get_i64("tokenizer.ggml.bos_token_id", 2);
        eos_id = (int32_t)gguf.get_i64("tokenizer.ggml.eos_token_id", 1);
        unk_id = (int32_t)gguf.get_i64("tokenizer.ggml.unknown_token_id", 3);
        pad_id = (int32_t)gguf.get_i64("tokenizer.ggml.padding_token_id", 0);

        id_to_token = gguf.get_str_array("tokenizer.ggml.tokens");
        token_types = gguf.get_i32_array("tokenizer.ggml.token_type");
        suppress_tokens = gguf.get_i32_array("tokenizer.ggml.suppress_tokens");

        token_to_id.reserve(id_to_token.size() * 2);
        for (int32_t i = 0; i < (int32_t)id_to_token.size(); ++i) {
            token_to_id[id_to_token[i]] = i;
            if (id_to_token[i] == "<turn|>") turn_end_id = i;
            if (i < (int32_t)token_types.size() && (token_types[i] == 3 || token_types[i] == 4)) {
                if (!id_to_token[i].empty()) {
                    special_tokens.emplace_back(id_to_token[i], i);
                }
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

    static std::string escape_spaces(const std::string & s) {
        std::string out;
        out.reserve(s.size() * 2);
        for (char c : s) {
            if (c == ' ') out += "\xe2\x96\x81"; // U+2581 '▁'
            else out.push_back(c);
        }
        return out;
    }

    static std::string unescape_spaces(const std::string & s) {
        std::string out;
        out.reserve(s.size());
        for (size_t i = 0; i < s.size();) {
            if (i + 2 < s.size() && (uint8_t)s[i] == 0xe2 && (uint8_t)s[i + 1] == 0x96 && (uint8_t)s[i + 2] == 0x81) {
                out.push_back(' ');
                i += 3;
            } else {
                out.push_back(s[i]);
                i += 1;
            }
        }
        return out;
    }

    void bpe_segment(const std::string & seg, std::vector<int32_t> & out) const {
        if (seg.empty()) return;

        // If pure newlines and in vocab, emit directly (llama.cpp PR #21343)
        if (seg.find_first_not_of('\n') == std::string::npos) {
            auto it = token_to_id.find(seg);
            if (it != token_to_id.end()) {
                out.push_back(it->second);
                return;
            }
        }

        struct Sym {
            size_t off;
            size_t len;
            int prev;
            int next;
        };
        std::vector<Sym> syms;
        size_t pos = 0;
        while (pos < seg.size()) {
            size_t cl = std::min(seg.size() - pos, utf8_len((uint8_t)seg[pos]));
            int idx = (int)syms.size();
            syms.push_back({pos, cl, idx - 1, -1});
            if (idx > 0) syms[idx - 1].next = idx;
            pos += cl;
        }

        struct Cand {
            int left;
            int right;
            int rank;
            size_t size;
            bool operator>(const Cand & o) const {
                return rank != o.rank ? rank > o.rank : left > o.left;
            }
        };
        std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;

        auto try_add = [&](int l, int r) {
            if (l < 0 || r < 0 || syms[l].len == 0 || syms[r].len == 0) return;
            auto it = bpe_ranks.find(std::make_pair(
                seg.substr(syms[l].off, syms[l].len),
                seg.substr(syms[r].off, syms[r].len)));
            if (it != bpe_ranks.end()) {
                pq.push({l, r, it->second, syms[l].len + syms[r].len});
            }
        };

        for (int i = 1; i < (int)syms.size(); ++i) {
            try_add(i - 1, i);
        }

        while (!pq.empty()) {
            Cand c = pq.top();
            pq.pop();
            Sym & L = syms[c.left];
            Sym & R = syms[c.right];
            if (L.len == 0 || R.len == 0 || L.len + R.len != c.size) continue;
            L.len += R.len;
            R.len = 0;
            L.next = R.next;
            if (R.next >= 0) syms[R.next].prev = c.left;
            try_add(L.prev, c.left);
            try_add(c.left, L.next);
        }

        for (const auto & s : syms) {
            if (s.len == 0) continue;
            std::string piece = seg.substr(s.off, s.len);
            auto it = token_to_id.find(piece);
            if (it != token_to_id.end()) {
                out.push_back(it->second);
            } else {
                // Byte fallback <0xXX>
                for (uint8_t b : piece) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
                    auto bit = token_to_id.find(buf);
                    out.push_back(bit != token_to_id.end() ? bit->second : unk_id);
                }
            }
        }
    }

    std::vector<int32_t> encode(const std::string & text, bool add_bos = true) const {
        std::vector<int32_t> out;
        if (add_bos && bos_id >= 0) out.push_back(bos_id);

        // Split on special tokens first (longest match at earliest offset)
        size_t pos = 0;
        while (pos < text.size()) {
            size_t best_pos = std::string::npos;
            size_t best_len = 0;
            int32_t best_id = -1;
            for (const auto & sp : special_tokens) {
                size_t f = text.find(sp.first, pos);
                if (f != std::string::npos) {
                    if (f < best_pos || (f == best_pos && sp.first.size() > best_len)) {
                        best_pos = f;
                        best_len = sp.first.size();
                        best_id  = sp.second;
                    }
                }
            }

            size_t chunk_end = (best_pos == std::string::npos) ? text.size() : best_pos;
            if (chunk_end > pos) {
                std::string norm = escape_spaces(text.substr(pos, chunk_end - pos));
                // Split on [^\n]+|[\n]+
                size_t i = 0;
                while (i < norm.size()) {
                    bool is_nl = (norm[i] == '\n');
                    size_t j = i + 1;
                    while (j < norm.size() && ((norm[j] == '\n') == is_nl)) ++j;
                    bpe_segment(norm.substr(i, j - i), out);
                    i = j;
                }
            }

            if (best_pos != std::string::npos) {
                out.push_back(best_id);
                pos = best_pos + best_len;
            } else {
                pos = text.size();
            }
        }
        return out;
    }

    std::string decode_token(int32_t id) const {
        if (id < 0 || id >= (int32_t)id_to_token.size()) return "";
        const std::string & tok = id_to_token[id];
        int32_t tt = (id < (int32_t)token_types.size()) ? token_types[id] : 1;
        if (tt == 6 && tok.size() == 6 && tok.rfind("<0x", 0) == 0 && tok.back() == '>') {
            unsigned int b = 0;
            if (std::sscanf(tok.c_str(), "<0x%02X>", &b) == 1) {
                return std::string(1, (char)(uint8_t)b);
            }
        }
        if (tt == 3 || tt == 4) {
            return ""; // Do not print raw control tokens in clean stream unless desired
        }
        return unescape_spaces(tok);
    }

    bool is_eog(int32_t id) const {
        return id == eos_id || id == turn_end_id;
    }
};
