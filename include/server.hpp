#pragma once

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <signal.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace flint_srv {

// -----------------------------------------------------------------------------
// Minimal Zero-Dependency JSON Helpers
// -----------------------------------------------------------------------------

inline std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

inline size_t skip_ws(const std::string & s, size_t i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    return i;
}

inline size_t find_json_key_val(const std::string & body, const std::string & key) {
    std::string needle = "\"" + key + "\"";
    size_t pos = 0;
    bool in_str = false;
    while (pos < body.size()) {
        char c = body[pos];
        if (c == '\\' && in_str) { pos += 2; continue; }
        if (c == '"') {
            if (!in_str && body.compare(pos, needle.size(), needle) == 0) {
                size_t after = skip_ws(body, pos + needle.size());
                if (after < body.size() && body[after] == ':') {
                    return skip_ws(body, after + 1);
                }
            }
            in_str = !in_str;
        }
        ++pos;
    }
    return std::string::npos;
}

inline std::string parse_json_str_at(const std::string & body, size_t i, size_t * end_pos = nullptr) {
    if (i >= body.size() || body[i] != '"') return "";
    ++i;
    std::string out;
    while (i < body.size()) {
        char c = body[i++];
        if (c == '"') {
            if (end_pos) *end_pos = i;
            return out;
        }
        if (c == '\\' && i < body.size()) {
            char e = body[i++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u':
                    if (i + 4 <= body.size()) {
                        unsigned code = 0;
                        std::sscanf(body.substr(i, 4).c_str(), "%4x", &code);
                        if (code < 0x80) {
                            out.push_back((char)code);
                        } else if (code < 0x800) {
                            out.push_back((char)(0xC0 | (code >> 6)));
                            out.push_back((char)(0x80 | (code & 0x3F)));
                        } else {
                            out.push_back((char)(0xE0 | (code >> 12)));
                            out.push_back((char)(0x80 | ((code >> 6) & 0x3F)));
                            out.push_back((char)(0x80 | (code & 0x3F)));
                        }
                        i += 4;
                    }
                    break;
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    if (end_pos) *end_pos = i;
    return out;
}

inline std::string json_get_string(const std::string & body, const std::string & key, const std::string & def = "") {
    size_t v = find_json_key_val(body, key);
    if (v == std::string::npos || v >= body.size() || body[v] != '"') return def;
    return parse_json_str_at(body, v);
}

inline bool json_get_bool(const std::string & body, const std::string & key, bool def = false) {
    size_t v = find_json_key_val(body, key);
    if (v == std::string::npos) return def;
    if (body.compare(v, 4, "true") == 0) return true;
    if (body.compare(v, 5, "false") == 0) return false;
    return def;
}

inline double json_get_double(const std::string & body, const std::string & key, double def = 0.0) {
    size_t v = find_json_key_val(body, key);
    if (v == std::string::npos) return def;
    char * endp = nullptr;
    double d = std::strtod(body.c_str() + v, &endp);
    return (endp != body.c_str() + v) ? d : def;
}

inline int json_get_int(const std::string & body, const std::string & key, int def = 0) {
    size_t v = find_json_key_val(body, key);
    if (v == std::string::npos) return def;
    char * endp = nullptr;
    long val = std::strtol(body.c_str() + v, &endp, 10);
    return (endp != body.c_str() + v) ? (int)val : def;
}

inline std::string json_get_raw_array(const std::string & body, const std::string & key) {
    size_t v = find_json_key_val(body, key);
    if (v == std::string::npos || v >= body.size() || body[v] != '[') return "";
    int depth = 0;
    bool in_str = false;
    for (size_t i = v; i < body.size(); ++i) {
        char c = body[i];
        if (c == '"' && (i == v || body[i - 1] != '\\')) in_str = !in_str;
        else if (!in_str) {
            if (c == '[') depth++;
            else if (c == ']') {
                depth--;
                if (depth == 0) return body.substr(v, i - v + 1);
            }
        }
    }
    return "";
}

// Extract last user prompt from OpenAI {"messages":[{"role":"user","content":"..."}]} if present
inline std::string extract_openai_last_user_prompt(const std::string & body) {
    size_t m = find_json_key_val(body, "messages");
    if (m == std::string::npos) return "";
    std::string last_user;
    size_t pos = m;
    while (pos < body.size()) {
        size_t r = body.find("\"role\"", pos);
        if (r == std::string::npos) break;
        size_t colon = skip_ws(body, r + 6);
        if (colon < body.size() && body[colon] == ':') {
            size_t vs = skip_ws(body, colon + 1);
            std::string role = parse_json_str_at(body, vs);
            if (role == "user") {
                size_t c = body.find("\"content\"", vs);
                if (c != std::string::npos) {
                    size_t cc = skip_ws(body, c + 9);
                    if (cc < body.size() && body[cc] == ':') {
                        size_t cv = skip_ws(body, cc + 1);
                        if (cv < body.size() && body[cv] == '"') {
                            last_user = parse_json_str_at(body, cv);
                        }
                    }
                }
            }
        }
        pos = r + 6;
    }
    return last_user;
}

// -----------------------------------------------------------------------------
// Socket I/O Utilities
// -----------------------------------------------------------------------------

inline bool write_all(int fd, const char * data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

inline bool write_str(int fd, const std::string & s) {
    return write_all(fd, s.data(), s.size());
}

inline void send_http_response(int fd, int status, const char * status_text,
                               const char * content_type, const std::string & body,
                               const char * extra_hdrs = "") {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization, X-Client-Id\r\n"
        << "Connection: close\r\n"
        << extra_hdrs
        << "\r\n";
    std::string hdr = oss.str();
    write_str(fd, hdr);
    if (!body.empty()) write_str(fd, body);
}

inline void send_static_file(int cli_fd, const std::string & method,
                             const std::string & file_path, const char * content_type,
                             bool clear_cache_on_404 = false) {
    static constexpr const char * no_cache_hdrs =
        "Cache-Control: no-store, no-cache, must-revalidate, max-age=0\r\n"
        "Pragma: no-cache\r\n"
        "Expires: 0\r\n";
    std::ifstream ifs(file_path, std::ios::binary);
    if (!ifs) {
        std::string extra = no_cache_hdrs;
        if (clear_cache_on_404) extra += "Clear-Site-Data: \"cache\"\r\n";
        send_http_response(cli_fd, 404, "Not Found", "text/plain",
                           method == "HEAD" ? "" : "Not Found", extra.c_str());
        return;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string body = ss.str();
    if (method == "HEAD") {
        std::ostringstream hdr;
        hdr << "HTTP/1.1 200 OK\r\n"
            << "Content-Type: " << content_type << "\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Access-Control-Allow-Origin: *\r\n"
            << no_cache_hdrs
            << "Connection: close\r\n\r\n";
        write_str(cli_fd, hdr.str());
    } else {
        send_http_response(cli_fd, 200, "OK", content_type, body, no_cache_hdrs);
    }
}

inline const char * static_mime_type(const std::string & path) {
    auto ends_with = [&](const char * ext) {
        size_t elen = std::strlen(ext);
        return path.size() >= elen && path.compare(path.size() - elen, elen, ext) == 0;
    };
    if (ends_with(".css"))   return "text/css; charset=utf-8";
    if (ends_with(".js"))    return "application/javascript; charset=utf-8";
    if (ends_with(".woff2")) return "font/woff2";
    if (ends_with(".woff"))  return "font/woff";
    if (ends_with(".ttf"))   return "font/ttf";
    if (ends_with(".svg"))   return "image/svg+xml";
    if (ends_with(".png"))   return "image/png";
    if (ends_with(".jpg") || ends_with(".jpeg")) return "image/jpeg";
    if (ends_with(".webp"))  return "image/webp";
    if (ends_with(".gif"))   return "image/gif";
    if (ends_with(".mp3"))   return "audio/mpeg";
    if (ends_with(".wav"))   return "audio/wav";
    if (ends_with(".ogg"))   return "audio/ogg";
    if (ends_with(".m4a"))   return "audio/mp4";
    if (ends_with(".flac"))  return "audio/flac";
    if (ends_with(".webm"))  return "audio/webm";
    if (ends_with(".opus"))  return "audio/opus";
    if (ends_with(".json"))  return "application/json";
    if (ends_with(".html"))  return "text/html; charset=utf-8";
    return "application/octet-stream";
}

inline void ensure_user_files_dirs() {
    std::error_code ec;
    std::filesystem::create_directories("User Files/chats", ec);
    std::filesystem::create_directories("User Files/config", ec);
    std::filesystem::create_directories("User Files/uploads/web", ec);
    std::filesystem::create_directories("User Files/uploads/discord", ec);
    std::filesystem::create_directories("User Files/generated/images", ec);
    std::filesystem::create_directories("User Files/generated/plots", ec);
}

inline bool is_safe_id(const std::string & s) {
    if (s.empty() || s.size() > 80) return false;
    for (unsigned char c : s) {
        if (!(std::isalnum(c) || c == '_' || c == '-')) return false;
    }
    return true;
}

inline bool is_safe_filename(const std::string & s) {
    if (s.empty() || s.size() > 120) return false;
    if (s.find("..") != std::string::npos) return false;
    for (unsigned char c : s) {
        if (!(std::isalnum(c) || c == '_' || c == '-' || c == '.')) return false;
    }
    return true;
}

inline bool resolve_media_file(const std::string & url_path, std::string & out_fpath, std::string & out_fname) {
    std::string sub_dir;
    std::string fname;
    if (url_path.rfind("/uploads/web/", 0) == 0) {
        sub_dir = "User Files/uploads/web";
        fname = url_path.substr(13);
    } else if (url_path.rfind("/uploads/discord/", 0) == 0) {
        sub_dir = "User Files/uploads/discord";
        fname = url_path.substr(17);
    } else if (url_path.rfind("/generated/images/", 0) == 0) {
        sub_dir = "User Files/generated/images";
        fname = url_path.substr(18);
    } else if (url_path.rfind("/generated/plots/", 0) == 0) {
        sub_dir = "User Files/generated/plots";
        fname = url_path.substr(17);
    } else if (url_path.rfind("/uploads/", 0) == 0) {
        fname = url_path.substr(9);
    } else {
        return false;
    }
    if (!is_safe_filename(fname)) return false;

    std::vector<std::string> search_dirs;
    if (!sub_dir.empty()) search_dirs.push_back(sub_dir);
    search_dirs.push_back("User Files/uploads/web");
    search_dirs.push_back("User Files/uploads/discord");
    search_dirs.push_back("User Files/generated/images");
    search_dirs.push_back("User Files/generated/plots");
    search_dirs.push_back("User Files/uploads");

    std::error_code ec;
    for (const auto & d : search_dirs) {
        std::string cand = d + "/" + fname;
        if (std::filesystem::exists(cand, ec) && std::filesystem::is_regular_file(cand, ec)) {
            out_fpath = cand;
            out_fname = fname;
            return true;
        }
    }
    auto ascii_lower = [](std::string s) {
        for (char & c : s) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
        return s;
    };
    std::string target_low = ascii_lower(fname);
    for (const auto & d : search_dirs) {
        if (!std::filesystem::exists(d, ec)) continue;
        for (const auto & entry : std::filesystem::directory_iterator(d, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            std::string cname = entry.path().filename().string();
            if (ascii_lower(cname) == target_low) {
                out_fpath = entry.path().string();
                out_fname = cname;
                return true;
            }
        }
    }
    return false;
}

inline bool read_file_str(const std::string & path, std::string & out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    out = ss.str();
    return true;
}

inline bool write_file_str(const std::string & path, const std::string & data) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    ofs.write(data.data(), (std::streamsize)data.size());
    return ofs.good();
}

inline std::string decode_base64_str(const std::string & in) {
    static const int T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::string out;
    out.reserve((in.size() * 3) / 4);
    int val = 0, valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        int d = T[c];
        if (d == -1) continue;
        val = (val << 6) + d;
        valb += 6;
        if (valb >= 0) {
            out.push_back((char)((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

inline std::string trim_ws(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

inline bool begin_sse_response(int fd) {
    const char * hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "X-Accel-Buffering: no\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Connection: close\r\n"
        "\r\n";
    return write_all(fd, hdr, std::strlen(hdr));
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string query;
    std::string client_id;
    std::string content_type;
    std::string body;
};

inline std::string query_get_param(const std::string & q, const std::string & key) {
    size_t pos = 0;
    while (pos < q.size()) {
        size_t amp = q.find('&', pos);
        std::string pair = (amp == std::string::npos) ? q.substr(pos) : q.substr(pos, amp - pos);
        size_t eq = pair.find('=');
        if (eq != std::string::npos && pair.substr(0, eq) == key) {
            return pair.substr(eq + 1);
        }
        if (amp == std::string::npos) break;
        pos = amp + 1;
    }
    return "";
}

inline bool read_http_request(int fd, HttpRequest & req) {
    std::string buf;
    buf.reserve(4096);
    char tmp[8192];
    size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, (size_t)n);
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > 64 * 1024 && hdr_end == std::string::npos) return false;
    }

    std::string hdrs = buf.substr(0, hdr_end);
    size_t body_start = hdr_end + 4;

    // Parse request line
    size_t sp1 = hdrs.find(' ');
    size_t sp2 = (sp1 != std::string::npos) ? hdrs.find(' ', sp1 + 1) : std::string::npos;
    size_t eol = hdrs.find("\r\n");
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    req.method = hdrs.substr(0, sp1);
    req.path   = hdrs.substr(sp1 + 1, sp2 - (sp1 + 1));
    size_t qm = req.path.find('?');
    if (qm != std::string::npos) {
        req.query = req.path.substr(qm + 1);
        req.path.resize(qm);
    }
    req.client_id = query_get_param(req.query, "client_id");

    // Case-insensitive header lookup for Content-Length & Content-Type
    size_t content_len = 0;
    std::string lower_hdrs = hdrs;
    for (char & c : lower_hdrs) c = (char)std::tolower((unsigned char)c);

    size_t cl_pos = lower_hdrs.find("content-length:");
    if (cl_pos != std::string::npos) {
        content_len = (size_t)std::strtoull(hdrs.c_str() + cl_pos + 15, nullptr, 10);
    }
    size_t ct_pos = lower_hdrs.find("content-type:");
    if (ct_pos != std::string::npos) {
        size_t ct_end = lower_hdrs.find("\r\n", ct_pos);
        req.content_type = lower_hdrs.substr(ct_pos + 13, ct_end == std::string::npos ? std::string::npos : ct_end - (ct_pos + 13));
    }
    if (req.client_id.empty()) {
        size_t cid_pos = lower_hdrs.find("x-client-id:");
        if (cid_pos != std::string::npos) {
            size_t cid_end = hdrs.find("\r\n", cid_pos);
            std::string raw_cid = hdrs.substr(cid_pos + 12, cid_end == std::string::npos ? std::string::npos : cid_end - (cid_pos + 12));
            size_t a = 0; while (a < raw_cid.size() && (raw_cid[a] == ' ' || raw_cid[a] == '\t')) a++;
            size_t b = raw_cid.size(); while (b > a && (raw_cid[b - 1] == ' ' || raw_cid[b - 1] == '\t' || raw_cid[b - 1] == '\r')) b--;
            req.client_id = raw_cid.substr(a, b - a);
        }
    }

    if (content_len > 16 * 1024 * 1024) return false; // 16 MB guard

    req.body = buf.substr(body_start);
    req.body.reserve(content_len);
    while (req.body.size() < content_len) {
        ssize_t n = ::recv(fd, tmp, std::min(sizeof(tmp), content_len - req.body.size()), 0);
        if (n <= 0) break;
        req.body.append(tmp, (size_t)n);
    }
    if (req.body.size() > content_len) req.body.resize(content_len);
    return true;
}

// -----------------------------------------------------------------------------
// Stateful Session + KV Time Scrubber State
// -----------------------------------------------------------------------------

struct TokenTapeSlot {
    int32_t id;
    int32_t pos;
    uint8_t kind; // 0=vision, 1=ctrl/user, 2=thought, 3=output
};

struct PendingVisionItem {
    std::vector<float> embds;
    std::vector<float> energies;
    int n_tokens = 0;
    int grid_x = 0;
    int grid_y = 0;
};

struct FlintSessionState {
    std::mutex mu;
    std::vector<int32_t> kv_tokens;        // tokens occupying [0 .. current_pos - 1]
    std::vector<TokenTapeSlot> tape;       // UI visualization slots [0 .. current_pos - 1]
    std::vector<float> cached_mm_embds;    // legacy single-image buffer
    std::vector<float> patch_energies;     // latest patch norms for Vision Patch Inspector
    std::vector<PendingVisionItem> pending_vision; // queued images for next user turn
    int n_mm_cached = 0;                   // total pending vision tokens
    bool mm_injected = false;              // true once cached_mm_embds is prefilled into KV
    int32_t current_pos = 0;
    double last_mm_encode_ms = 0.0;
    double last_mm_prefill_ms = 0.0;
    double last_decode_tps = 0.0;
    double last_prefill_tps = 0.0;
};

template <typename EngineT>
inline std::string build_status_json(EngineT & engine, FlintSessionState & sess) {
    size_t vram_free = 0, vram_total = 0;
    cudaMemGetInfo(&vram_free, &vram_total);

    std::ostringstream oss;
    oss << "{"
        << "\"status\":\"online\","
        << "\"engine\":\"flint\","
        << "\"stage\":" << engine.stage << ","
#ifdef FLINT_QWEN3VL_ENGINE
        << "\"model\":\"Qwen3.5-4B-Uncensored-HauhauCS-Q4_K_M\","
#else
        << "\"model\":\"Gemma-4-E4B-Uncensored-Q3_K_P\","
#endif
        << "\"cpu_lmhead\":" << (engine.cpu_lmhead ? "true" : "false") << ","
        << "\"q8_kv\":" << (engine.q8_kv ? "true" : "false") << ","
        << "\"max_ctx\":" << engine.cfg.max_ctx_full << ","
        << "\"swa_window\":" << engine.cfg.n_swa << ","
        << "\"kv_pos\":" << sess.current_pos << ","
        << "\"n_mm_cached\":" << sess.n_mm_cached << ","
        << "\"last_mm_encode_ms\":" << sess.last_mm_encode_ms << ","
        << "\"last_decode_tps\":" << sess.last_decode_tps << ","
        << "\"last_prefill_tps\":" << sess.last_prefill_tps << ","
        << "\"vram_weights_mib\":" << (engine.vram_weights_bytes / (1024.0 * 1024.0)) << ","
        << "\"vram_kv_mib\":" << (engine.vram_kv_bytes / (1024.0 * 1024.0)) << ","
        << "\"vram_free_mib\":" << (vram_free / (1024.0 * 1024.0)) << ","
        << "\"vram_total_mib\":" << (vram_total / (1024.0 * 1024.0)) << ","
        << "\"ram_vocab_mib\":" << ((engine.cpu_lmhead ? 2730.0 : 2205.0)) << ","
        << "\"ram_mmproj_mib\":" << (engine.ram_mmproj_bytes / (1024.0 * 1024.0)) << ","
        << "\"wire_limit_tps\":71.9,"
        << "\"tape_len\":" << sess.tape.size() << ","
        << "\"tape\":[";
    // Send compact run-length or sampled slots if huge, full slots up to 2048
    size_t start = sess.tape.size() > 512 ? (sess.tape.size() - 512) : 0;
    for (size_t i = start; i < sess.tape.size(); ++i) {
        if (i > start) oss << ",";
        oss << "{\"p\":" << sess.tape[i].pos
            << ",\"k\":" << (int)sess.tape[i].kind
            << ",\"t\":" << sess.tape[i].id << "}";
    }
    oss << "]}";
    return oss.str();
}

inline std::string exec_discord_cli(const std::string & arg, const std::string & stdin_data) {
    int in_pipe[2], out_pipe[2];
    if (::pipe(in_pipe) != 0) return "{}";
    if (::pipe(out_pipe) != 0) { ::close(in_pipe[0]); ::close(in_pipe[1]); return "{}"; }
    pid_t pid = ::fork();
    if (pid == 0) {
        ::dup2(in_pipe[0], STDIN_FILENO);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(out_pipe[1], STDERR_FILENO);
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        ::execlp("/usr/bin/python3", "python3", "tools/flint_discord_bot.py", arg.c_str(), (char *)nullptr);
        ::execlp("python3", "python3", "tools/flint_discord_bot.py", arg.c_str(), (char *)nullptr);
        ::_exit(127);
    }
    ::close(in_pipe[0]);
    ::close(out_pipe[1]);
    if (!stdin_data.empty()) {
        size_t off = 0;
        while (off < stdin_data.size()) {
            ssize_t w = ::write(in_pipe[1], stdin_data.data() + off, stdin_data.size() - off);
            if (w <= 0) break;
            off += (size_t)w;
        }
    }
    ::close(in_pipe[1]);
    std::string out;
    char buf[4096];
    ssize_t n;
    while ((n = ::read(out_pipe[0], buf, sizeof(buf))) > 0) out.append(buf, (size_t)n);
    ::close(out_pipe[0]);
    int st = 0;
    ::waitpid(pid, &st, 0);
    std::string trimmed = trim_ws(out);
    if (trimmed.empty() || trimmed.front() != '{') return "{\"error\":\"discord helper failed\"}";
    return trimmed;
}

inline std::string exec_python_tool_cli(const std::string & arg, const std::string & stdin_data) {
    int in_pipe[2], out_pipe[2];
    if (::pipe(in_pipe) != 0) return "{}";
    if (::pipe(out_pipe) != 0) {
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        return "{}";
    }
    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        return "{}";
    }
    if (pid == 0) {
        ::dup2(in_pipe[0], STDIN_FILENO);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        const char * argv[] = {"python3", "tools/flint_tools.py", arg.c_str(), nullptr};
        ::execvp("python3", const_cast<char * const *>(argv));
        ::_exit(127);
    }
    ::close(in_pipe[0]);
    ::close(out_pipe[1]);
    if (!stdin_data.empty()) {
        size_t off = 0;
        while (off < stdin_data.size()) {
            ssize_t w = ::write(in_pipe[1], stdin_data.data() + off, stdin_data.size() - off);
            if (w <= 0) break;
            off += (size_t)w;
        }
    }
    ::close(in_pipe[1]);
    std::string out;
    char buf[4096];
    while (true) {
        ssize_t r = ::read(out_pipe[0], buf, sizeof(buf));
        if (r <= 0) break;
        out.append(buf, (size_t)r);
    }
    ::close(out_pipe[0]);
    int status = 0;
    ::waitpid(pid, &status, 0);
    return out.empty() ? "{}" : out;
}

template <typename ProgressCb>
inline std::string exec_python_tool_stream(const std::string & arg, const std::string & stdin_data,
                                           ProgressCb && on_progress,
                                           std::atomic<pid_t> * active_pgid_out = nullptr) {
    int in_pipe[2], out_pipe[2];
    if (::pipe(in_pipe) != 0) return "{}";
    if (::pipe(out_pipe) != 0) {
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        return "{}";
    }
    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        return "{}";
    }
    if (pid == 0) {
        ::setpgid(0, 0);
        ::dup2(in_pipe[0], STDIN_FILENO);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        const char * argv[] = {"python3", "-u", "tools/flint_tools.py", arg.c_str(), nullptr};
        ::execvp("python3", const_cast<char * const *>(argv));
        ::_exit(127);
    }
    ::setpgid(pid, pid);
    if (active_pgid_out) active_pgid_out->store(pid);
    ::close(in_pipe[0]);
    ::close(out_pipe[1]);
    if (!stdin_data.empty()) {
        size_t off = 0;
        while (off < stdin_data.size()) {
            ssize_t w = ::write(in_pipe[1], stdin_data.data() + off, stdin_data.size() - off);
            if (w <= 0) break;
            off += (size_t)w;
        }
    }
    ::close(in_pipe[1]);
    std::string out;
    FILE * fp = ::fdopen(out_pipe[0], "r");
    if (fp) {
        char buf[65536];
        std::string line_acc;
        while (std::fgets(buf, sizeof(buf), fp)) {
            line_acc += buf;
            if (!line_acc.empty() && line_acc.back() == '\n') {
                while (!line_acc.empty() && (line_acc.back() == '\n' || line_acc.back() == '\r')) {
                    line_acc.pop_back();
                }
                if (line_acc.rfind("PROGRESS:", 0) == 0) {
                    on_progress(line_acc.substr(9));
                } else if (!line_acc.empty()) {
                    if (!out.empty()) out.push_back('\n');
                    out += line_acc;
                }
                line_acc.clear();
            }
        }
        if (!line_acc.empty()) {
            if (line_acc.rfind("PROGRESS:", 0) == 0) {
                on_progress(line_acc.substr(9));
            } else {
                if (!out.empty()) out.push_back('\n');
                out += line_acc;
            }
        }
        ::fclose(fp);
    } else {
        ::close(out_pipe[0]);
    }
    int status = 0;
    ::waitpid(pid, &status, 0);
    if (active_pgid_out) {
        pid_t expected = pid;
        active_pgid_out->compare_exchange_strong(expected, 0);
    }
    return out.empty() ? "{}" : out;
}

inline std::string get_local_time_str() {
    std::time_t now = std::time(nullptr);
    std::tm tm_local{};
    localtime_r(&now, &tm_local);
    char buf[96];
    if (std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S %z (%A)", &tm_local) > 0) {
        return std::string(buf);
    }
    return "unknown";
}

inline std::string get_safe_host_summary(int max_ctx, bool q8_kv) {
    static std::string cached_hw;
    if (cached_hw.empty()) {
        std::string os_name = "Linux";
        {
            std::ifstream f("/etc/os-release");
            std::string ln;
            while (std::getline(f, ln)) {
                if (ln.rfind("PRETTY_NAME=", 0) == 0) {
                    std::string v = ln.substr(12);
                    if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
                    if (!v.empty()) os_name = v;
                    break;
                }
            }
        }
        std::string cpu_name;
        {
            std::ifstream f("/proc/cpuinfo");
            std::string ln;
            while (std::getline(f, ln)) {
                if (ln.rfind("model name", 0) == 0) {
                    size_t c = ln.find(':');
                    if (c != std::string::npos) {
                        cpu_name = trim_ws(ln.substr(c + 1));
                        break;
                    }
                }
            }
        }
        std::string ram_str;
        {
            std::ifstream f("/proc/meminfo");
            std::string ln;
            while (std::getline(f, ln)) {
                if (ln.rfind("MemTotal:", 0) == 0) {
                    long kb = 0;
                    if (std::sscanf(ln.c_str(), "MemTotal: %ld kB", &kb) == 1 && kb > 0) {
                        int gb = (int)((kb + 524288) / 1048576);
                        ram_str = std::to_string(gb) + " GB";
                    }
                    break;
                }
            }
        }
        std::string gpu_str;
        {
            int dev = 0;
            cudaDeviceProp prop{};
            if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
                int vram_mb = (int)(prop.totalGlobalMem / (1024ULL * 1024ULL));
                gpu_str = std::string(prop.name) + " (" + std::to_string(vram_mb) + " MiB VRAM)";
            }
        }
        std::string hw;
        if (!gpu_str.empty()) hw += "GPU: " + gpu_str;
        if (!cpu_name.empty()) hw += (hw.empty() ? "" : " | ") + std::string("CPU: ") + cpu_name;
        if (!ram_str.empty()) hw += (hw.empty() ? "" : " | ") + std::string("RAM: ") + ram_str;
        hw += (hw.empty() ? "" : " | ") + std::string("OS: ") + os_name;
        cached_hw = hw;
    }
    return "Local Flint Engine | LLM: Qwen3.5-4B (Q4_K_M, " + std::string(q8_kv ? "Q8_0" : "FP16") +
           " KV, " + std::to_string(max_ctx) + " ctx) | Image Engine: Qwen-Image-2.1-Turbo | " + cached_hw;
}

inline std::string escape_gemma4_str(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (s.compare(i, 5, "<|\"|>") == 0) {
            out += "\"";
            i += 5;
        } else {
            out += s[i++];
        }
    }
    return out;
}

inline bool parse_gemma4_tool_call(const std::string & raw, std::string & out_name, std::string & out_args_json) {
    out_name.clear();
    out_args_json = "{}";
    size_t pos = raw.find("call:");
    if (pos == std::string::npos) return false;
    pos += 5;
    size_t brace = raw.find('{', pos);
    if (brace == std::string::npos) return false;
    out_name = trim_ws(raw.substr(pos, brace - pos));
    if (out_name.empty()) return false;
    size_t end_brace = raw.rfind('}');
    if (end_brace == std::string::npos || end_brace <= brace) return true;
    std::string body = raw.substr(brace + 1, end_brace - brace - 1);

    std::ostringstream js;
    js << "{";
    size_t p = 0;
    bool first = true;
    while (p < body.size()) {
        while (p < body.size() && (body[p] == ',' || body[p] == ' ' || body[p] == '\n' || body[p] == '\r' || body[p] == '\t')) ++p;
        if (p >= body.size()) break;
        size_t colon = body.find(':', p);
        if (colon == std::string::npos) break;
        std::string key = trim_ws(body.substr(p, colon - p));
        if (key.size() >= 10 && key.compare(0, 5, "<|\"|>") == 0 && key.compare(key.size() - 5, 5, "<|\"|>") == 0) {
            key = key.substr(5, key.size() - 10);
        }
        p = colon + 1;
        while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) ++p;
        std::string val;
        bool is_str = false;
        if (body.compare(p, 5, "<|\"|>") == 0) {
            is_str = true;
            p += 5;
            size_t end_q = body.find("<|\"|>", p);
            if (end_q == std::string::npos) {
                val = body.substr(p);
                p = body.size();
            } else {
                val = body.substr(p, end_q - p);
                p = end_q + 5;
            }
        } else if (p < body.size() && body[p] == '"') {
            is_str = true;
            ++p;
            while (p < body.size() && body[p] != '"') {
                if (body[p] == '\\' && p + 1 < body.size()) ++p;
                val += body[p++];
            }
            if (p < body.size()) ++p;
        } else {
            size_t comma = body.find(',', p);
            if (comma == std::string::npos) {
                val = trim_ws(body.substr(p));
                p = body.size();
            } else {
                val = trim_ws(body.substr(p, comma - p));
                p = comma + 1;
            }
        }
        if (!first) js << ",";
        first = false;
        js << "\"" << json_escape(key) << "\":";
        if (is_str) {
            js << "\"" << json_escape(val) << "\"";
        } else if (val == "true" || val == "false" || val == "null" ||
                   (!val.empty() && (std::isdigit((unsigned char)val[0]) || val[0] == '-'))) {
            js << val;
        } else {
            js << "\"" << json_escape(val) << "\"";
        }
    }
    js << "}";
    out_args_json = js.str();
    return true;
}

inline std::string build_gemma4_tool_declarations(bool en_search, bool en_fetch, bool en_web_model) {
    std::string out;
    if (en_search) {
        out += "<|tool>declaration:web_search{description:<|\"|>Search the live internet for up-to-date facts, current events, documentation, or unknown details.<|\"|>,parameters:{properties:{query:{description:<|\"|>Concise search query string.<|\"|>,type:<|\"|>STRING<|\"|>}},required:[<|\"|>query<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>";
    }
    if (en_fetch) {
        out += "<|tool>declaration:web_fetch{description:<|\"|>Fetch and extract readable text from a specific http/https URL when search snippets are not enough.<|\"|>,parameters:{properties:{url:{description:<|\"|>Full http:// or https:// URL to read.<|\"|>,type:<|\"|>STRING<|\"|>}},required:[<|\"|>url<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>";
    }
    if (en_web_model) {
        out += "<|tool>declaration:ask_web_model{description:<|\"|>Ask an external cloud API model for factual verification or up-to-date information ONLY when you cannot verify it locally or via web_search. Never call for routine questions, math, coding, or facts you already know.<|\"|>,parameters:{properties:{question:{description:<|\"|>Focused factual verification question.<|\"|>,type:<|\"|>STRING<|\"|>}},required:[<|\"|>question<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>";
    }
    return out;
}

inline std::string build_qwen3_tool_declarations(bool en_search, bool en_fetch, bool en_web_model,
                                                bool en_gen_img = false, bool en_edit_img = false,
                                                bool en_read_skill = false, bool en_python = false,
                                                bool en_terminal = false) {
    (void)en_read_skill;
    if (!en_search && !en_fetch && !en_web_model && !en_gen_img && !en_edit_img && !en_python && !en_terminal) return "";
    std::string out = "# Tools\n\n<tools>";
    if (en_search) {
        out += "\n{\"type\":\"function\",\"function\":{\"name\":\"web_search\",\"description\":\"Search live internet (Wikipedia/news/docs) for current events, dates, lore, or facts you aren't 100% sure of. Never use for coding, math, or reading attached images.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\",\"description\":\"Concise search query.\"}},\"required\":[\"query\"]}}}";
    }
    if (en_fetch) {
        out += "\n{\"type\":\"function\",\"function\":{\"name\":\"web_fetch\",\"description\":\"Fetch readable text from an external http/https URL returned by web_search or the user. Never use on local /uploads/ files.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"url\":{\"type\":\"string\",\"description\":\"Full http/https URL.\"}},\"required\":[\"url\"]}}}";
    }
    if (en_web_model) {
        out += "\n{\"type\":\"function\",\"function\":{\"name\":\"ask_web_model\",\"description\":\"Ask an external cloud/Antigravity model (requires user approval) when explicitly requested (e.g. 'ask agy' or 'ask web model') or when deep verification fails locally.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"question\":{\"type\":\"string\",\"description\":\"Focused question for the external model.\"}},\"required\":[\"question\"]}}}";
    }
    if (en_gen_img) {
        out += "\n{\"type\":\"function\",\"function\":{\"name\":\"generate_image\",\"description\":\"Generate a new image. Prompt: 2-3 concrete sentences [framing+subject+pose] + [outfit/details] + [scene+lighting], keeping user's exact subject words. Display returned URL with ![image](url).\",\"parameters\":{\"type\":\"object\",\"properties\":{\"prompt\":{\"type\":\"string\",\"description\":\"Detailed visual description.\"},\"width\":{\"type\":\"integer\",\"description\":\"512-1024 (default 768).\"},\"height\":{\"type\":\"integer\",\"description\":\"512-1024 (default 768).\"}},\"required\":[\"prompt\"]}}}";
    }
    if (en_edit_img) {
        out += "\n{\"type\":\"function\",\"function\":{\"name\":\"edit_image\",\"description\":\"Edit 1-3 attached images. `images` order matches `<image1>`, `<image2>`, `<image3>` (use this turn's images unless told otherwise). Write `prompt` as one natural 2-3 sentence present-tense paragraph (no lists or 'should'), keeping user's exact subject words and preserving unchanged identity/lighting/background. Face swaps: never name the original person in `<image1>`; replace face/hair/skin with `<image2>` and set `edit_complexity='complex'`. Use `'complex'` for pose/outfit/swap/merge, `'normal'` for local tweaks. Display returned URL with ![image](url).\",\"parameters\":{\"type\":\"object\",\"properties\":{\"prompt\":{\"type\":\"string\",\"description\":\"Natural 2-3 sentence visual paragraph referencing <image1>, <image2>, etc.\"},\"images\":{\"type\":\"array\",\"items\":{\"type\":\"string\"},\"description\":\"Ordered 1-3 /uploads/... URLs (`images[0]`=<image1>).\"},\"edit_complexity\":{\"type\":\"string\",\"enum\":[\"normal\",\"complex\"],\"description\":\"'normal' for local tweaks, 'complex' for pose/outfit/swap/merge.\"},\"resolution\":{\"type\":\"integer\",\"description\":\"512-1024 (default 768).\"}},\"required\":[\"prompt\",\"images\"]}}}";
    }
    if (en_python) {
        out += "\n{\"type\":\"function\",\"function\":{\"name\":\"run_python\",\"description\":\"Run offline Python (stdlib + numpy/sympy/scipy/pandas/matplotlib) for exact math, conversions, algorithms, or verification. Print output or leave expression on last line.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"code\":{\"type\":\"string\",\"description\":\"Python 3 snippet.\"}},\"required\":[\"code\"]}}}";
    }
    if (en_terminal) {
        out += "\n{\"type\":\"function\",\"function\":{\"name\":\"run_terminal\",\"description\":\"Run a bash command on the host (requires user approval; 5-180s timeout) for shell commands, CLI tools, or local files. Never fake command output in a code block.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\",\"description\":\"Bash command.\"},\"cwd\":{\"type\":\"string\",\"description\":\"Optional working dir.\"},\"timeout\":{\"type\":\"integer\",\"description\":\"5-180s (default 90).\"}},\"required\":[\"command\"]}}}";
    }
    out += "\n</tools>\n\nTo call a function, reply ONLY with:\n<tool_call>\n<function=name>\n<parameter=key>\nvalue\n</parameter>\n</function>\n</tool_call>";
    return out;
}

inline std::string strip_any_quotes(std::string s) {
    s = trim_ws(s);
    auto match_prefix = [&](std::string & str) -> bool {
        if (str.size() >= 2 && str[0] == '\\' && (str[1] == '"' || str[1] == '\'')) {
            str = trim_ws(str.substr(2));
            return true;
        }
        if (!str.empty() && (str[0] == '"' || str[0] == '\'' || str[0] == '`')) {
            str = trim_ws(str.substr(1));
            return true;
        }
        if (str.size() >= 3 && (unsigned char)str[0] == 0xE2 && (unsigned char)str[1] == 0x80 &&
            ((unsigned char)str[2] == 0x98 || (unsigned char)str[2] == 0x99 ||
             (unsigned char)str[2] == 0x9C || (unsigned char)str[2] == 0x9D)) {
            str = trim_ws(str.substr(3));
            return true;
        }
        return false;
    };
    auto match_suffix = [&](std::string & str) -> bool {
        size_t n = str.size();
        if (n >= 2 && str[n - 2] == '\\' && (str[n - 1] == '"' || str[n - 1] == '\'')) {
            str = trim_ws(str.substr(0, n - 2));
            return true;
        }
        if (n >= 1 && (str[n - 1] == '"' || str[n - 1] == '\'' || str[n - 1] == '`')) {
            str = trim_ws(str.substr(0, n - 1));
            return true;
        }
        if (n >= 3 && (unsigned char)str[n - 3] == 0xE2 && (unsigned char)str[n - 2] == 0x80 &&
            ((unsigned char)str[n - 1] == 0x98 || (unsigned char)str[n - 1] == 0x99 ||
             (unsigned char)str[n - 1] == 0x9C || (unsigned char)str[n - 1] == 0x9D)) {
            str = trim_ws(str.substr(0, n - 3));
            return true;
        }
        return false;
    };
    while (match_prefix(s)) {}
    while (match_suffix(s)) {}
    return s;
}

inline std::string sanitize_llm_json_quotes(const std::string & src) {
    std::string out;
    out.reserve(src.size());
    auto prev_non_ws = [&]() -> char {
        for (size_t k = out.size(); k > 0; --k) {
            char ch = out[k - 1];
            if (ch != ' ' && ch != '\t' && ch != '\n' && ch != '\r') return ch;
        }
        return '\0';
    };
    auto next_non_ws = [&](size_t idx) -> char {
        for (size_t k = idx; k < src.size(); ++k) {
            char ch = src[k];
            if (ch != ' ' && ch != '\t' && ch != '\n' && ch != '\r') return ch;
        }
        return '\0';
    };
    auto is_delim_adj = [&](size_t after_idx) {
        char pv = prev_non_ws();
        char nx = next_non_ws(after_idx);
        bool opens_token  = (pv == '[' || pv == '{' || pv == ':' || pv == ',');
        bool closes_token = (nx == ']' || nx == '}' || nx == ':' || nx == ',');
        return opens_token || closes_token;
    };
    for (size_t i = 0; i < src.size(); ++i) {
        if (src[i] == '\\' && i + 1 < src.size() && (src[i + 1] == '"' || src[i + 1] == '\'')) {
            if (is_delim_adj(i + 2)) {
                out.push_back('"');
                ++i;
                continue;
            }
        }
        if (src[i] == '\'' && is_delim_adj(i + 1)) {
            out.push_back('"');
            continue;
        }
        if (i + 2 < src.size() && (unsigned char)src[i] == 0xE2 && (unsigned char)src[i + 1] == 0x80 &&
            ((unsigned char)src[i + 2] == 0x98 || (unsigned char)src[i + 2] == 0x99 ||
             (unsigned char)src[i + 2] == 0x9C || (unsigned char)src[i + 2] == 0x9D)) {
            if (is_delim_adj(i + 3)) {
                out.push_back('"');
                i += 2;
                continue;
            }
        }
        out.push_back(src[i]);
    }
    return out;
}

inline bool parse_qwen3_tool_call(const std::string & raw_in, std::string & out_name, std::string & out_args_json) {
    // 1. Native Qwen3.5 <function=name><parameter=k>v</parameter></function> format
    size_t fn_pos = raw_in.find("<function=");
    if (fn_pos != std::string::npos) {
        size_t name_start = fn_pos + 10;
        size_t name_end = raw_in.find('>', name_start);
        if (name_end == std::string::npos) return false;
        out_name = strip_any_quotes(raw_in.substr(name_start, name_end - name_start));
        if (out_name.empty()) return false;

        std::vector<std::string> fields;
        size_t pos = name_end + 1;
        while (true) {
            size_t p_start = raw_in.find("<parameter=", pos);
            if (p_start == std::string::npos) break;
            size_t pk_start = p_start + 11;
            size_t pk_end = raw_in.find('>', pk_start);
            if (pk_end == std::string::npos) break;
            std::string key = strip_any_quotes(raw_in.substr(pk_start, pk_end - pk_start));

            size_t pv_start = pk_end + 1;
            size_t p_close = raw_in.find("</parameter>", pv_start);
            size_t next_p  = raw_in.find("<parameter=", pv_start);
            size_t fn_end  = raw_in.find("</function>", pv_start);
            size_t pv_end  = std::min(p_close, std::min(next_p, fn_end));
            if (pv_end == std::string::npos) pv_end = raw_in.size();

            std::string val = trim_ws(raw_in.substr(pv_start, pv_end - pv_start));
            if (!key.empty()) {
                auto is_all_digits = [](const std::string & s) {
                    if (s.empty()) return false;
                    size_t i = (s[0] == '-') ? 1 : 0;
                    if (i >= s.size()) return false;
                    for (; i < s.size(); ++i) if (s[i] < '0' || s[i] > '9') return false;
                    return true;
                };
                const bool is_num_key = (key == "width" || key == "height" || key == "resolution" || key == "steps" || key == "seed");
                if (key == "images") {
                    std::string inner = val;
                    if (inner.size() >= 2 && inner.front() == '[' && inner.back() == ']') {
                        inner = trim_ws(inner.substr(1, inner.size() - 2));
                    }
                    std::string arr = "[";
                    size_t cur = 0;
                    bool first_u = true;
                    while (cur <= inner.size()) {
                        size_t sep = inner.find_first_of(",\n", cur);
                        std::string item = strip_any_quotes(sep == std::string::npos ? inner.substr(cur) : inner.substr(cur, sep - cur));
                        if (!item.empty()) {
                            if (!first_u) arr += ",";
                            arr += "\"" + json_escape(item) + "\"";
                            first_u = false;
                        }
                        if (sep == std::string::npos) break;
                        cur = sep + 1;
                    }
                    arr += "]";
                    fields.push_back("\"" + json_escape(key) + "\":" + arr);
                } else if (is_num_key && is_all_digits(val)) {
                    fields.push_back("\"" + json_escape(key) + "\":" + val);
                } else {
                    val = strip_any_quotes(val);
                    fields.push_back("\"" + json_escape(key) + "\":\"" + json_escape(val) + "\"");
                }
            }
            pos = (p_close == pv_end && p_close != std::string::npos) ? (p_close + 12) : pv_end;
        }
        out_args_json = "{";
        for (size_t i = 0; i < fields.size(); ++i) {
            if (i > 0) out_args_json += ",";
            out_args_json += fields[i];
        }
        out_args_json += "}";
        return true;
    }

    // 2. Fallback JSON tool call parser (with stray quote repair)
    std::string raw = sanitize_llm_json_quotes(raw_in);
    out_name = json_get_string(raw, "name", "");
    if (out_name.empty()) return false;
    size_t ak = raw.find("\"arguments\"");
    if (ak != std::string::npos) {
        size_t ob = raw.find('{', ak);
        if (ob != std::string::npos) {
            int depth = 0;
            bool in_str = false;
            for (size_t i = ob; i < raw.size(); ++i) {
                char c = raw[i];
                if (c == '"' && (i == 0 || raw[i - 1] != '\\')) in_str = !in_str;
                else if (!in_str) {
                    if (c == '{') depth++;
                    else if (c == '}') {
                        depth--;
                        if (depth == 0) {
                            out_args_json = raw.substr(ob, i - ob + 1);
                            return true;
                        }
                    }
                }
            }
        }
    }
    out_args_json = "{}";
    return true;
}

template <typename EngineT>
inline int32_t find_channel_end_id(const EngineT & engine) {
    auto it = engine.tok.token_to_id.find("<channel|>");
    return (it != engine.tok.token_to_id.end()) ? it->second : 101;
}

struct SyncClient {
    std::string client_id;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> queue;
    bool closed = false;
};

struct SyncHub {
    std::mutex mu;
    std::vector<std::shared_ptr<SyncClient>> clients;

    bool gen_active = false;
    std::string gen_chat_id;
    std::string gen_client_id;
    std::string gen_user_text;
    std::string gen_think_level;
    std::string gen_images_json = "[]";
    std::string gen_thought_buf;
    std::string gen_output_buf;

    std::shared_ptr<SyncClient> subscribe(const std::string & cid, std::string & init_payload_out) {
        auto c = std::make_shared<SyncClient>();
        c->client_id = cid;
        size_t n_clients = 0;
        {
            std::lock_guard<std::mutex> lk(mu);
            clients.push_back(c);
            n_clients = clients.size();
            std::ostringstream ss;
            ss << "{\"type\":\"sync_connected\",\"clients\":" << n_clients;
            if (gen_active && !gen_chat_id.empty()) {
                ss << ",\"active_gen\":{\"chat_id\":\"" << json_escape(gen_chat_id) << "\""
                   << ",\"client_id\":\"" << json_escape(gen_client_id) << "\""
                   << ",\"user_text\":\"" << json_escape(gen_user_text) << "\""
                   << ",\"think_level\":\"" << json_escape(gen_think_level) << "\""
                   << ",\"images\":" << (gen_images_json.empty() ? "[]" : gen_images_json)
                   << ",\"thought\":\"" << json_escape(gen_thought_buf) << "\""
                   << ",\"output\":\"" << json_escape(gen_output_buf) << "\"}";
            }
            ss << "}";
            init_payload_out = "data: " + ss.str() + "\n\n";
        }
        broadcast("{\"type\":\"sync_peers\",\"clients\":" + std::to_string(n_clients) + "}", cid);
        return c;
    }

    void unsubscribe(const std::shared_ptr<SyncClient> & c) {
        size_t n_clients = 0;
        {
            std::lock_guard<std::mutex> lk(mu);
            clients.erase(std::remove(clients.begin(), clients.end(), c), clients.end());
            n_clients = clients.size();
        }
        broadcast("{\"type\":\"sync_peers\",\"clients\":" + std::to_string(n_clients) + "}", "");
    }

    void broadcast(const std::string & json_payload, const std::string & exclude_cid = "") {
        std::string frame = "data: " + json_payload + "\n\n";
        std::vector<std::shared_ptr<SyncClient>> snap;
        {
            std::lock_guard<std::mutex> lk(mu);
            snap = clients;
        }
        for (auto & c : snap) {
            if (!exclude_cid.empty() && c->client_id == exclude_cid) continue;
            std::lock_guard<std::mutex> clk(c->mu);
            if (c->closed) continue;
            if (c->queue.size() >= 512) c->queue.pop_front();
            c->queue.push_back(frame);
            c->cv.notify_one();
        }
    }

    void start_gen(const std::string & chat_id, const std::string & cid,
                   const std::string & user_text, const std::string & think_level,
                   const std::string & images_json) {
        if (chat_id.empty()) return;
        std::string img_j = (images_json.size() >= 2 && images_json.front() == '[') ? images_json : "[]";
        {
            std::lock_guard<std::mutex> lk(mu);
            gen_active = true;
            gen_chat_id = chat_id;
            gen_client_id = cid;
            gen_user_text = user_text;
            gen_think_level = think_level;
            gen_images_json = img_j;
            gen_thought_buf.clear();
            gen_output_buf.clear();
        }
        std::ostringstream ss;
        ss << "{\"type\":\"live_start\",\"chat_id\":\"" << json_escape(chat_id) << "\""
           << ",\"client_id\":\"" << json_escape(cid) << "\""
           << ",\"user_text\":\"" << json_escape(user_text) << "\""
           << ",\"think_level\":\"" << json_escape(think_level) << "\""
           << ",\"images\":" << img_j << "}";
        broadcast(ss.str(), cid);
    }

    void emit_live_ev(const std::string & chat_id, const std::string & cid,
                      const std::string & ev_json, int tok_channel = 0,
                      const std::string & tok_piece = "") {
        if (chat_id.empty()) return;
        if (tok_channel != 0 && !tok_piece.empty()) {
            std::lock_guard<std::mutex> lk(mu);
            if (gen_active && gen_chat_id == chat_id) {
                if (tok_channel == 1 && gen_thought_buf.size() < 65536) gen_thought_buf += tok_piece;
                else if (tok_channel == 2 && gen_output_buf.size() < 65536) gen_output_buf += tok_piece;
            }
        }
        broadcast("{\"type\":\"live_ev\",\"chat_id\":\"" + json_escape(chat_id) + "\",\"ev\":" + ev_json + "}", cid);
    }

    void end_gen(const std::string & chat_id, const std::string & cid) {
        if (chat_id.empty()) return;
        bool was_active = false;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (gen_active && gen_chat_id == chat_id) {
                gen_active = false;
                was_active = true;
            }
        }
        if (was_active) {
            broadcast("{\"type\":\"live_end\",\"chat_id\":\"" + json_escape(chat_id) + "\"}", cid);
        }
    }
};

struct TermApprovalEntry {
    std::mutex mu;
    std::condition_variable cv;
    bool decided = false;
    bool allowed = false;
    std::string feedback;
};

struct TerminalApprovalHub {
    std::mutex mu;
    std::vector<std::pair<std::string, std::shared_ptr<TermApprovalEntry>>> pending;
    std::atomic<uint64_t> seq{1};

    std::string create_request() {
        std::string id = "term_" + std::to_string(seq.fetch_add(1));
        auto entry = std::make_shared<TermApprovalEntry>();
        std::lock_guard<std::mutex> lk(mu);
        pending.push_back({id, entry});
        return id;
    }

    bool wait_decision(const std::string & id, int timeout_sec, std::string & feedback_out) {
        feedback_out.clear();
        std::shared_ptr<TermApprovalEntry> entry;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (auto & kv : pending) {
                if (kv.first == id) { entry = kv.second; break; }
            }
        }
        if (!entry) return false;
        bool allowed = false;
        {
            std::unique_lock<std::mutex> elk(entry->mu);
            entry->cv.wait_for(elk, std::chrono::seconds(timeout_sec), [&]() { return entry->decided; });
            allowed = entry->decided && entry->allowed;
            if (entry->decided) feedback_out = entry->feedback;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            pending.erase(std::remove_if(pending.begin(), pending.end(),
                [&](const auto & kv) { return kv.first == id; }), pending.end());
        }
        return allowed;
    }

    bool resolve(const std::string & id, bool allow, const std::string & feedback = "") {
        std::shared_ptr<TermApprovalEntry> entry;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (auto & kv : pending) {
                if (kv.first == id) { entry = kv.second; break; }
            }
        }
        if (!entry) return false;
        {
            std::lock_guard<std::mutex> elk(entry->mu);
            entry->decided = true;
            entry->allowed = allow;
            entry->feedback = feedback;
        }
        entry->cv.notify_all();
        return true;
    }

    void cancel_all() {
        std::vector<std::shared_ptr<TermApprovalEntry>> entries;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (auto & kv : pending) entries.push_back(kv.second);
            pending.clear();
        }
        for (auto & entry : entries) {
            {
                std::lock_guard<std::mutex> elk(entry->mu);
                entry->decided = true;
                entry->allowed = false;
            }
            entry->cv.notify_all();
        }
    }
};

template <typename EngineT>
inline void run_flint_http_server(EngineT & engine, int port, const std::string & web_dir) {
    ::signal(SIGPIPE, SIG_IGN);
    ensure_user_files_dirs();
    std::mutex user_files_mu;
    SyncHub sync_hub;
    TerminalApprovalHub term_hub;
    std::atomic<pid_t> active_tool_pgid{0};
    std::atomic<bool> cancel_requested{false};

    FlintSessionState sess;
    const int32_t channel_end_id = find_channel_end_id(engine);

    int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd < 0) {
        std::perror("socket");
        return;
    }
    int opt = 1;
    ::setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons((uint16_t)port);

    if (::bind(srv_fd, (sockaddr *)&addr, sizeof(addr)) < 0) {
        std::perror("bind");
        ::close(srv_fd);
        return;
    }
    if (::listen(srv_fd, 32) < 0) {
        std::perror("listen");
        ::close(srv_fd);
        return;
    }

    printf("\n=== Flint Telemetry Deck Server Listening ===\n");
    printf("  WebUI  : http://127.0.0.1:%d/  (and http://<LAN-IP>:%d/ for Phone)\n", port, port);
    printf("  API    : /api/status | /api/generate | /api/rewind | /api/vision | /v1/chat/completions\n");
    printf("  Mode   : Stage %d | %s | MaxCtx %d\n\n",
           engine.stage, engine.q8_kv ? "Q8_0 KV" : "FP16 KV", engine.cfg.max_ctx_full);
    fflush(stdout);

    while (true) {
        sockaddr_in cli_addr{};
        socklen_t cli_len = sizeof(cli_addr);
        int cli_fd = ::accept(srv_fd, (sockaddr *)&cli_addr, &cli_len);
        if (cli_fd < 0) continue;

        std::thread([&engine, &sess, &web_dir, &user_files_mu, &sync_hub, &term_hub, &active_tool_pgid, &cancel_requested, channel_end_id, cli_fd]() {
            struct timeval rcv_tv{3, 0};
            ::setsockopt(cli_fd, SOL_SOCKET, SO_RCVTIMEO, &rcv_tv, sizeof(rcv_tv));
            do {
        HttpRequest req;
        if (!read_http_request(cli_fd, req)) {
            ::close(cli_fd);
            continue;
        }

        if (req.method == "OPTIONS") {
            send_http_response(cli_fd, 204, "No Content", "text/plain", "");
            ::close(cli_fd);
            continue;
        }

        // 1. Static WebUI & Modular Assets (GET / HEAD)
        if (req.method == "GET" || req.method == "HEAD") {
            if (req.path == "/" || req.path == "/index.html" || req.path == "/chat" || req.path == "/flint" ||
                (req.path.rfind("/c/", 0) == 0 && is_safe_id(req.path.substr(3)))) {
                send_static_file(cli_fd, req.method, web_dir + "/index.html", "text/html; charset=utf-8");
                ::close(cli_fd);
                continue;
            }
            if ((req.path.rfind("/css/", 0) == 0 || req.path.rfind("/js/", 0) == 0 || req.path.rfind("/vendor/", 0) == 0) &&
                req.path.find("..") == std::string::npos) {
                send_static_file(cli_fd, req.method, web_dir + req.path, static_mime_type(req.path), false);
                ::close(cli_fd);
                continue;
            }
            if (req.path.rfind("/uploads/", 0) == 0 || req.path.rfind("/generated/", 0) == 0) {
                std::string fpath, fname;
                if (resolve_media_file(req.path, fpath, fname)) {
                    send_static_file(cli_fd, req.method, fpath, static_mime_type(fname), false);
                } else {
                    send_http_response(cli_fd, 404, "Not Found", "text/plain", "Not Found");
                }
                ::close(cli_fd);
                continue;
            }
        }

        // 1b. User Files: Uploads, Settings & Conversation History
        if (req.method == "POST" && req.path == "/api/uploads") {
            std::string raw_name = json_get_string(req.body, "filename", "upload.png");
            std::string chat_id  = json_get_string(req.body, "chat_id", "");
            std::string data_url = json_get_string(req.body, "data_url", "");
            std::string ext = ".png";
            bool is_audio_upload = false;
            if (data_url.find("audio/mpeg") != std::string::npos || data_url.find("audio/mp3") != std::string::npos) { ext = ".mp3"; is_audio_upload = true; }
            else if (data_url.find("audio/wav") != std::string::npos || data_url.find("audio/x-wav") != std::string::npos || data_url.find("audio/wave") != std::string::npos) { ext = ".wav"; is_audio_upload = true; }
            else if (data_url.find("audio/ogg") != std::string::npos || data_url.find("audio/opus") != std::string::npos) { ext = ".ogg"; is_audio_upload = true; }
            else if (data_url.find("audio/mp4") != std::string::npos || data_url.find("audio/m4a") != std::string::npos || data_url.find("audio/x-m4a") != std::string::npos) { ext = ".m4a"; is_audio_upload = true; }
            else if (data_url.find("audio/webm") != std::string::npos) { ext = ".webm"; is_audio_upload = true; }
            else if (data_url.find("audio/flac") != std::string::npos) { ext = ".flac"; is_audio_upload = true; }
            else if (data_url.find("image/jpeg") != std::string::npos || data_url.find("image/jpg") != std::string::npos) ext = ".jpg";
            else if (data_url.find("image/webp") != std::string::npos) ext = ".webp";
            else if (data_url.find("image/gif") != std::string::npos) ext = ".gif";
            size_t comma = data_url.find(',');
            std::string b64 = (comma != std::string::npos) ? data_url.substr(comma + 1) : data_url;
            std::string bin = decode_base64_str(b64);
            if (bin.empty()) {
                send_http_response(cli_fd, 400, "Bad Request", "application/json", "{\"error\":\"empty upload\"}");
                ::close(cli_fd);
                continue;
            }
            std::string clean_chat;
            for (unsigned char c : chat_id) {
                if (std::isalnum(c) || c == '_' || c == '-') clean_chat.push_back((char)c);
                if (clean_chat.size() >= 40) break;
            }
            std::string short_name;
            std::string out_name;
            const bool is_discord_up = (clean_chat.rfind("discord_", 0) == 0);
            const std::string sub_dir = is_discord_up ? "User Files/uploads/discord" : "User Files/uploads/web";
            const std::string url_prefix = is_discord_up ? "/uploads/discord/" : "/uploads/web/";
            {
                std::lock_guard<std::mutex> ulk(user_files_mu);
                ensure_user_files_dirs();
                const std::string kind_word = is_audio_upload ? "audio" : "image";
                std::string stem_prefix = (clean_chat.empty() ? std::string("") : clean_chat + "_") + kind_word;
                int max_idx = 0;
                std::error_code ec;
                for (const auto & ent : std::filesystem::directory_iterator(sub_dir, ec)) {
                    if (!ent.is_regular_file()) continue;
                    std::string fn = ent.path().filename().string();
                    if (fn.rfind(stem_prefix, 0) == 0) {
                        size_t p = stem_prefix.size();
                        size_t q = p;
                        while (q < fn.size() && std::isdigit((unsigned char)fn[q])) ++q;
                        if (q > p) {
                            try {
                                int idx = std::stoi(fn.substr(p, q - p));
                                if (idx > max_idx) max_idx = idx;
                            } catch (...) {}
                        }
                    }
                }
                int next_idx = max_idx + 1;
                short_name = kind_word + std::to_string(next_idx) + ext;
                out_name = (clean_chat.empty() ? std::string("") : clean_chat + "_") + short_name;
                write_file_str(sub_dir + "/" + out_name, bin);
            }
            send_http_response(cli_fd, 200, "OK", "application/json",
                "{\"ok\":true,\"url\":\"" + url_prefix + out_name + "\",\"stored_name\":\"" + out_name + "\",\"display_name\":\"" + short_name + "\"}");
            ::close(cli_fd);
            continue;
        }

        if (req.path == "/api/settings") {
            std::lock_guard<std::mutex> ulk(user_files_mu);
            ensure_user_files_dirs();
            if (req.method == "GET") {
                std::string data;
                if ((!read_file_str("User Files/config/settings.json", data) || data.empty()) &&
                    (!read_file_str("User Files/settings.json", data) || data.empty())) {
                    data = "{}";
                }
                send_http_response(cli_fd, 200, "OK", "application/json", data);
            } else if (req.method == "POST") {
                write_file_str("User Files/config/settings.json", req.body.empty() ? "{}" : req.body);
                send_http_response(cli_fd, 200, "OK", "application/json", "{\"ok\":true}");
                sync_hub.broadcast("{\"type\":\"settings_updated\"}", req.client_id);
            } else {
                send_http_response(cli_fd, 405, "Method Not Allowed", "application/json", "{\"error\":\"method\"}");
            }
            ::close(cli_fd);
            continue;
        }

        if (req.path == "/api/storage" && req.method == "GET") {
            std::lock_guard<std::mutex> ulk(user_files_mu);
            ensure_user_files_dirs();
            auto scan_dir = [](const char * path) -> std::pair<int, uint64_t> {
                int cnt = 0;
                uint64_t bytes = 0;
                std::error_code ec;
                if (std::filesystem::exists(path, ec)) {
                    for (const auto & ent : std::filesystem::directory_iterator(path, ec)) {
                        if (!ent.is_regular_file(ec)) continue;
                        cnt++;
                        bytes += (uint64_t)ent.file_size(ec);
                    }
                }
                return {cnt, bytes};
            };
            auto c_chats   = scan_dir("User Files/chats");
            auto c_web     = scan_dir("User Files/uploads/web");
            auto c_discord = scan_dir("User Files/uploads/discord");
            auto c_gen     = scan_dir("User Files/generated/images");
            auto c_plots   = scan_dir("User Files/generated/plots");
            uint64_t total_bytes = c_chats.second + c_web.second + c_discord.second + c_gen.second + c_plots.second;
            int total_files = c_chats.first + c_web.first + c_discord.first + c_gen.first + c_plots.first;
            std::ostringstream ss;
            ss << "{\"ok\":true"
               << ",\"total_files\":" << total_files
               << ",\"total_bytes\":" << total_bytes
               << ",\"chats\":{\"count\":" << c_chats.first << ",\"bytes\":" << c_chats.second << "}"
               << ",\"uploads_web\":{\"count\":" << c_web.first << ",\"bytes\":" << c_web.second << "}"
               << ",\"uploads_discord\":{\"count\":" << c_discord.first << ",\"bytes\":" << c_discord.second << "}"
               << ",\"generated_images\":{\"count\":" << c_gen.first << ",\"bytes\":" << c_gen.second << "}"
               << ",\"generated_plots\":{\"count\":" << c_plots.first << ",\"bytes\":" << c_plots.second << "}"
               << "}";
            send_http_response(cli_fd, 200, "OK", "application/json", ss.str());
            ::close(cli_fd);
            continue;
        }

        if (req.path == "/api/storage/cleanup" && req.method == "POST") {
            std::lock_guard<std::mutex> ulk(user_files_mu);
            ensure_user_files_dirs();
            std::string target = json_get_string(req.body, "target", "orphans");
            std::error_code ec;
            int removed = 0;
            uint64_t freed = 0;
            if (target == "plots") {
                for (const auto & ent : std::filesystem::directory_iterator("User Files/generated/plots", ec)) {
                    if (!ent.is_regular_file(ec)) continue;
                    uint64_t sz = (uint64_t)ent.file_size(ec);
                    if (std::filesystem::remove(ent.path(), ec)) { removed++; freed += sz; }
                }
            } else {
                // Remove media files in uploads/web & generated/images not referenced by any saved chat
                std::string all_chats_blob;
                for (const auto & ent : std::filesystem::directory_iterator("User Files/chats", ec)) {
                    if (!ent.is_regular_file(ec) || ent.path().extension() != ".json") continue;
                    std::string raw;
                    if (read_file_str(ent.path().string(), raw)) {
                        all_chats_blob += raw;
                        all_chats_blob += '\n';
                    }
                }
                for (const char * d : {"User Files/uploads/web", "User Files/generated/images", "User Files/generated/plots"}) {
                    for (const auto & ent : std::filesystem::directory_iterator(d, ec)) {
                        if (!ent.is_regular_file(ec)) continue;
                        std::string fn = ent.path().filename().string();
                        if (all_chats_blob.find(fn) == std::string::npos) {
                            uint64_t sz = (uint64_t)ent.file_size(ec);
                            if (std::filesystem::remove(ent.path(), ec)) { removed++; freed += sz; }
                        }
                    }
                }
            }
            std::ostringstream ss;
            ss << "{\"ok\":true,\"removed\":" << removed << ",\"freed_bytes\":" << freed << "}";
            send_http_response(cli_fd, 200, "OK", "application/json", ss.str());
            ::close(cli_fd);
            continue;
        }

        if (req.path == "/api/library" && req.method == "GET") {
            std::lock_guard<std::mutex> ulk(user_files_mu);
            ensure_user_files_dirs();
            std::error_code ec;

            // Load chat JSONs once so each media item can link directly back to its conversation
            struct ChatBlob { std::string id; std::string title; std::string raw; };
            std::vector<ChatBlob> chats;
            if (std::filesystem::exists("User Files/chats", ec)) {
                for (const auto & ent : std::filesystem::directory_iterator("User Files/chats", ec)) {
                    if (!ent.is_regular_file(ec) || ent.path().extension() != ".json") continue;
                    std::string raw;
                    if (read_file_str(ent.path().string(), raw)) {
                        std::string cid = ent.path().stem().string();
                        std::string title = json_get_string(raw, "title", "Conversation");
                        chats.push_back({std::move(cid), std::move(title), std::move(raw)});
                    }
                }
            }

            struct LibItem {
                std::string url, name, category, chat_id, chat_title;
                uint64_t bytes = 0;
                int64_t mtime = 0;
            };
            std::vector<LibItem> items;
            const std::vector<std::tuple<const char*, const char*, const char*>> sources = {
                {"User Files/generated/images", "/generated/images/", "generated"},
                {"User Files/generated/plots",  "/generated/plots/",  "plots"},
                {"User Files/uploads/web",      "/uploads/web/",      "web"},
                {"User Files/uploads/discord",  "/uploads/discord/",  "discord"}
            };
            auto is_img_ext = [](const std::string & fn) {
                std::string low = fn;
                for (char & c : low) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                auto ew = [&](const char * suf) {
                    size_t sl = std::strlen(suf);
                    return low.size() >= sl && low.compare(low.size() - sl, sl, suf) == 0;
                };
                return ew(".png") || ew(".jpg") || ew(".jpeg") || ew(".webp") || ew(".gif");
            };
            for (const auto & [dir_path, url_prefix, cat] : sources) {
                if (!std::filesystem::exists(dir_path, ec)) continue;
                for (const auto & ent : std::filesystem::directory_iterator(dir_path, ec)) {
                    if (!ent.is_regular_file(ec)) continue;
                    std::string fn = ent.path().filename().string();
                    if (!is_img_ext(fn)) continue;
                    LibItem it;
                    it.url = std::string(url_prefix) + fn;
                    it.name = fn;
                    it.category = cat;
                    it.bytes = (uint64_t)ent.file_size(ec);
                    auto ftime = ent.last_write_time(ec);
                    it.mtime = (int64_t)std::chrono::duration_cast<std::chrono::seconds>(ftime.time_since_epoch()).count();
                    for (const auto & ch : chats) {
                        if (ch.raw.find(fn) != std::string::npos) {
                            it.chat_id = ch.id;
                            it.chat_title = ch.title;
                            break;
                        }
                    }
                    items.push_back(std::move(it));
                }
            }
            std::sort(items.begin(), items.end(), [](const LibItem & a, const LibItem & b) {
                return a.mtime > b.mtime;
            });

            std::ostringstream ss;
            ss << "{\"ok\":true,\"count\":" << items.size() << ",\"items\":[";
            for (size_t i = 0; i < items.size(); ++i) {
                const auto & it = items[i];
                if (i) ss << ",";
                ss << "{\"url\":\"" << json_escape(it.url) << "\""
                   << ",\"name\":\"" << json_escape(it.name) << "\""
                   << ",\"category\":\"" << it.category << "\""
                   << ",\"bytes\":" << it.bytes
                   << ",\"mtime\":" << it.mtime;
                if (!it.chat_id.empty()) {
                    ss << ",\"chat_id\":\"" << json_escape(it.chat_id) << "\""
                       << ",\"chat_title\":\"" << json_escape(it.chat_title) << "\"";
                }
                ss << "}";
            }
            ss << "]}";
            send_http_response(cli_fd, 200, "OK", "application/json", ss.str());
            ::close(cli_fd);
            continue;
        }

        if (req.path == "/api/library" && req.method == "DELETE") {
            std::lock_guard<std::mutex> ulk(user_files_mu);
            std::string url = json_get_string(req.body, "url", "");
            std::string fpath, fname;
            std::error_code ec;
            bool ok = false;
            if (!url.empty() && resolve_media_file(url, fpath, fname)) {
                ok = std::filesystem::remove(fpath, ec);
            }
            send_http_response(cli_fd, ok ? 200 : 404, ok ? "OK" : "Not Found", "application/json",
                ok ? "{\"ok\":true}" : "{\"ok\":false,\"error\":\"not found\"}");
            ::close(cli_fd);
            continue;
        }

        if (req.method == "GET" && req.path == "/api/events") {
            if (!begin_sse_response(cli_fd)) {
                ::close(cli_fd);
                continue;
            }
            std::string init_frame;
            auto client = sync_hub.subscribe(req.client_id, init_frame);
            bool alive = write_str(cli_fd, init_frame);
            while (alive) {
                std::deque<std::string> batch;
                {
                    std::unique_lock<std::mutex> clk(client->mu);
                    client->cv.wait_for(clk, std::chrono::seconds(15), [&]() {
                        return !client->queue.empty() || client->closed;
                    });
                    if (client->closed) break;
                    batch.swap(client->queue);
                }
                if (batch.empty()) {
                    if (!write_str(cli_fd, ": keepalive\n\n")) break;
                } else {
                    for (const auto & msg : batch) {
                        if (!write_str(cli_fd, msg)) {
                            alive = false;
                            break;
                        }
                    }
                }
            }
            {
                std::lock_guard<std::mutex> clk(client->mu);
                client->closed = true;
            }
            sync_hub.unsubscribe(client);
            ::close(cli_fd);
            continue;
        }

        if (req.method == "POST" && req.path == "/api/terminal/approve") {
            std::string req_id = json_get_string(req.body, "id", "");
            bool allow = json_get_bool(req.body, "allow", false);
            std::string feedback = trim_ws(json_get_string(req.body, "feedback", ""));
            bool found = term_hub.resolve(req_id, allow, feedback);
            sync_hub.broadcast(
                "{\"type\":\"terminal_approval_resolved\",\"id\":\"" + json_escape(req_id) +
                "\",\"allow\":" + std::string(allow ? "true" : "false") + "}",
                ""
            );
            send_http_response(cli_fd, 200, "OK", "application/json",
                               found ? "{\"ok\":true}" : "{\"ok\":false,\"error\":\"expired\"}");
            ::close(cli_fd);
            continue;
        }

        if (req.method == "POST" && req.path == "/api/cancel") {
            cancel_requested.store(true);
            term_hub.cancel_all();
            sync_hub.broadcast("{\"type\":\"terminal_approval_resolved\",\"id\":\"\",\"allow\":false}", "");
            pid_t pg = active_tool_pgid.exchange(0);
            if (pg > 0) {
                ::kill(-pg, SIGTERM);
            }
            send_http_response(cli_fd, 200, "OK", "application/json", "{\"ok\":true}");
            ::close(cli_fd);
            continue;
        }

        if (req.path == "/api/chats") {
            std::lock_guard<std::mutex> ulk(user_files_mu);
            ensure_user_files_dirs();
            if (req.method == "GET") {
                struct ChatMeta { std::string id, title, preview; double updated_at; double created_at; };
                std::vector<ChatMeta> items;
                std::error_code ec;
                for (const auto & ent : std::filesystem::directory_iterator("User Files/chats", ec)) {
                    if (!ent.is_regular_file()) continue;
                    std::string fname = ent.path().filename().string();
                    if (fname.size() < 6 || fname.compare(fname.size() - 5, 5, ".json") != 0) continue;
                    std::string raw;
                    if (!read_file_str(ent.path().string(), raw)) continue;
                    std::string id = json_get_string(raw, "id", fname.substr(0, fname.size() - 5));
                    if (!is_safe_id(id)) continue;
                    ChatMeta m;
                    m.id = id;
                    m.title = json_get_string(raw, "title", "New Chat");
                    m.preview = json_get_string(raw, "preview", "");
                    m.created_at = json_get_double(raw, "created_at", 0.0);
                    m.updated_at = json_get_double(raw, "updated_at", m.created_at);
                    items.push_back(std::move(m));
                }
                std::sort(items.begin(), items.end(), [](const ChatMeta & a, const ChatMeta & b) {
                    return a.updated_at > b.updated_at;
                });
                std::ostringstream out;
                out << "{\"chats\":[";
                for (size_t i = 0; i < items.size(); ++i) {
                    if (i > 0) out << ",";
                    out << "{\"id\":\"" << json_escape(items[i].id) << "\""
                        << ",\"title\":\"" << json_escape(items[i].title) << "\""
                        << ",\"preview\":\"" << json_escape(items[i].preview) << "\""
                        << ",\"created_at\":" << (long long)items[i].created_at
                        << ",\"updated_at\":" << (long long)items[i].updated_at << "}";
                }
                out << "]}";
                send_http_response(cli_fd, 200, "OK", "application/json", out.str());
            } else if (req.method == "POST") {
                std::string id = json_get_string(req.body, "id", "");
                if (!is_safe_id(id)) {
                    send_http_response(cli_fd, 400, "Bad Request", "application/json", "{\"error\":\"invalid chat id\"}");
                } else {
                    write_file_str("User Files/chats/" + id + ".json", req.body);
                    send_http_response(cli_fd, 200, "OK", "application/json", "{\"ok\":true,\"id\":\"" + id + "\"}");
                    std::string title = json_get_string(req.body, "title", "New Chat");
                    long long upd_at = (long long)json_get_double(req.body, "updated_at", 0.0);
                    std::ostringstream ev;
                    ev << "{\"type\":\"chat_updated\",\"chat_id\":\"" << json_escape(id) << "\""
                       << ",\"title\":\"" << json_escape(title) << "\""
                       << ",\"updated_at\":" << upd_at << "}";
                    sync_hub.broadcast(ev.str(), req.client_id);
                }
            } else {
                send_http_response(cli_fd, 405, "Method Not Allowed", "application/json", "{\"error\":\"method\"}");
            }
            ::close(cli_fd);
            continue;
        }

        if (req.path.rfind("/api/chats/", 0) == 0) {
            std::string id = req.path.substr(11);
            if (!is_safe_id(id)) {
                send_http_response(cli_fd, 400, "Bad Request", "application/json", "{\"error\":\"invalid id\"}");
                ::close(cli_fd);
                continue;
            }
            std::lock_guard<std::mutex> ulk(user_files_mu);
            std::string fpath = "User Files/chats/" + id + ".json";
            if (req.method == "GET") {
                std::string raw;
                if (!read_file_str(fpath, raw)) {
                    send_http_response(cli_fd, 404, "Not Found", "application/json", "{\"error\":\"not found\"}");
                } else {
                    send_http_response(cli_fd, 200, "OK", "application/json", raw);
                }
            } else if (req.method == "DELETE") {
                std::error_code ec;
                std::vector<std::string> candidate_files;
                std::string raw_chat;
                if (read_file_str(fpath, raw_chat)) {
                    for (const std::string & needle : std::vector<std::string>{
                            "/uploads/web/", "/uploads/discord/", "/generated/images/", "/generated/plots/", "/uploads/"}) {
                        size_t pos = 0;
                        while ((pos = raw_chat.find(needle, pos)) != std::string::npos) {
                            size_t start = pos + needle.size();
                            size_t end = start;
                            while (end < raw_chat.size()) {
                                unsigned char ch = (unsigned char)raw_chat[end];
                                if (std::isalnum(ch) || ch == '_' || ch == '-' || ch == '.') end++;
                                else break;
                            }
                            if (end > start) {
                                std::string fname = raw_chat.substr(start, end - start);
                                if (is_safe_filename(fname)) {
                                    candidate_files.push_back(fname);
                                }
                            }
                            pos = end;
                        }
                    }
                }
                const std::string prefix = id + "_";
                for (const char * udir : {"User Files/uploads/web", "User Files/uploads/discord", "User Files/uploads"}) {
                    for (const auto & ent : std::filesystem::directory_iterator(udir, ec)) {
                        if (!ent.is_regular_file()) continue;
                        std::string fn = ent.path().filename().string();
                        if (fn.rfind(prefix, 0) == 0 && is_safe_filename(fn)) {
                            candidate_files.push_back(fn);
                        }
                    }
                }
                std::filesystem::remove(fpath, ec);
                // Only remove upload files not referenced by any other remaining chat
                if (!candidate_files.empty()) {
                    std::string other_chats_blob;
                    for (const auto & ent : std::filesystem::directory_iterator("User Files/chats", ec)) {
                        if (!ent.is_regular_file() || ent.path().extension() != ".json") continue;
                        std::string other_raw;
                        if (read_file_str(ent.path().string(), other_raw)) {
                            other_chats_blob += other_raw;
                            other_chats_blob += '\n';
                        }
                    }
                    std::sort(candidate_files.begin(), candidate_files.end());
                    candidate_files.erase(std::unique(candidate_files.begin(), candidate_files.end()), candidate_files.end());
                    for (const auto & fname : candidate_files) {
                        if (other_chats_blob.find(fname) == std::string::npos) {
                            std::string del_path, del_name;
                            if (resolve_media_file("/uploads/" + fname, del_path, del_name)) {
                                std::filesystem::remove(del_path, ec);
                            }
                        }
                    }
                }
                send_http_response(cli_fd, 200, "OK", "application/json", "{\"ok\":true}");
                sync_hub.broadcast("{\"type\":\"chat_deleted\",\"chat_id\":\"" + json_escape(id) + "\"}", req.client_id);
            } else {
                send_http_response(cli_fd, 405, "Method Not Allowed", "application/json", "{\"error\":\"method\"}");
            }
            ::close(cli_fd);
            continue;
        }

        if (req.path == "/api/discord/config") {
            std::lock_guard<std::mutex> lk(user_files_mu);
            if (req.method == "GET") {
                std::string res = exec_discord_cli("--get-config", "");
                send_http_response(cli_fd, 200, "OK", "application/json", res);
            } else if (req.method == "POST") {
                std::string res = exec_discord_cli("--set-config", req.body);
                send_http_response(cli_fd, 200, "OK", "application/json", res);
            } else {
                send_http_response(cli_fd, 405, "Method Not Allowed", "application/json", "{\"error\":\"method\"}");
            }
            ::close(cli_fd);
            continue;
        }

        if (req.path == "/api/discord/status" && req.method == "GET") {
            std::lock_guard<std::mutex> lk(user_files_mu);
            std::string res = exec_discord_cli("--status", "");
            send_http_response(cli_fd, 200, "OK", "application/json", res);
            ::close(cli_fd);
            continue;
        }

        if (req.path == "/api/tools/agy-status" && req.method == "GET") {
            bool refresh = (req.query.find("refresh=1") != std::string::npos);
            std::string res = exec_python_tool_cli("--agy-status", refresh ? "{\"refresh\":true}" : "{}");
            send_http_response(cli_fd, 200, "OK", "application/json", res);
            ::close(cli_fd);
            continue;
        }

        if (req.path == "/api/tools/config") {
            if (req.method == "GET") {
                std::lock_guard<std::mutex> lk(user_files_mu);
                std::string res = exec_python_tool_cli("--get-config", "");
                send_http_response(cli_fd, 200, "OK", "application/json", res);
            } else if (req.method == "POST") {
                std::lock_guard<std::mutex> lk(user_files_mu);
                std::string res = exec_python_tool_cli("--set-config", req.body);
                send_http_response(cli_fd, 200, "OK", "application/json", res);
            } else {
                send_http_response(cli_fd, 405, "Method Not Allowed", "application/json", "{\"error\":\"method\"}");
            }
            ::close(cli_fd);
            continue;
        }

        static const char* kDefaultCoreDirectives =
            "[Core Directives]\n"
            "- Honesty: Never invent verbatim episode/track lists, quotes, dates, URLs, or flags. If not 100% certain, state what you know and say you cannot verify the exact details.\n"
            "- Vision & Images: Describe visible details plainly without euphemisms. When transcribing text/code from images, copy exact visible characters literally (put notes after). Display attached/generated `/uploads/...` or `/generated/...` URLs inline via `![alt](url)`; never invent URLs.\n"
            "- Tone: Be natural, clear, and helpful by default. Only switch to direct, unfiltered adult vocabulary if the user explicitly requests mature/erotic content or roleplay; never lecture or moralize.";

        if (req.path == "/api/core-directives" && req.method == "GET") {
            send_http_response(cli_fd, 200, "OK", "application/json",
                "{\"core_directives\":\"" + json_escape(kDefaultCoreDirectives) + "\"}");
            ::close(cli_fd);
            continue;
        }

        auto build_full_system_turn = [&](const std::string & sys_prompt_in, bool is_webui, bool allow_terminal) -> std::string {
            const std::string widget_cap = is_webui
                ? "\n\n[Widgets] Render normal prose/tables/math/code as Markdown. ONLY use a self-contained ```html / ```widget / ```svg block (no external CDNs) when explicitly asked for an interactive widget, chart, dashboard, or diagram; use transparent body + theme vars (`--surface`, `--surface-2`, `--border`, `--border-strong`, `--text`, `--text-strong`, `--muted`, `--ok`, `--warn`, `--danger`, `--info`, `--radius`, `--mono`) — never hardcode `#000`/`#fff`."
                : "";

            const std::string tcfg = exec_python_tool_cli("--get-config", "");
            const bool is_online = json_get_bool(tcfg, "online", false);
            const bool en_search = is_online && json_get_bool(tcfg, "web_search", true);
            const bool en_fetch  = is_online && json_get_bool(tcfg, "web_fetch", true);
            const bool en_wmodel = is_online && json_get_bool(tcfg, "ask_web_model", false);
            const bool en_gen_img    = json_get_bool(tcfg, "generate_image", true);
            const bool en_edit_img   = json_get_bool(tcfg, "edit_image", true);
            const bool en_python     = json_get_bool(tcfg, "run_python", true);
            const bool en_terminal   = allow_terminal && json_get_bool(tcfg, "run_terminal", true);
            const bool en_read_skill = false;
            const std::string env_block =
                "\n\n[Environment] Time: " + get_local_time_str() +
                " | Net: " + std::string(is_online ? "ONLINE" : "OFFLINE") +
                " | Host: " + get_safe_host_summary(engine.cfg.max_ctx_full, engine.q8_kv);
            std::string tool_policy;
            std::string tool_decls;
            if (en_search || en_fetch || en_wmodel || en_gen_img || en_edit_img || en_python || en_terminal) {
                tool_policy = "\n\n[Tool Routing]";
                if (en_search) tool_policy += "\n- Live facts/news/lore/dates -> `web_search`" + std::string(en_fetch ? " (then `web_fetch` on returned URL if needed)" : "");
                if (en_wmodel) tool_policy += "\n- User says 'ask agy' / 'ask web model' or local verification fails -> `ask_web_model`";
                if (en_python) tool_policy += "\n- Exact math/conversions/data -> `run_python`";
                if (en_terminal) tool_policy += "\n- Shell commands/CLI tools/host checks -> `run_terminal` (never fake output)";
                if (en_gen_img || en_edit_img) {
                    tool_policy += "\n- ";
                    if (en_gen_img) tool_policy += "Create new image -> `generate_image`";
                    if (en_gen_img && en_edit_img) tool_policy += " | ";
                    if (en_edit_img) tool_policy += "Modify attached image(s) -> `edit_image`";
                }
#ifdef FLINT_QWEN3VL_ENGINE
                tool_decls = build_qwen3_tool_declarations(en_search, en_fetch, en_wmodel, en_gen_img, en_edit_img, en_read_skill, en_python, en_terminal);
#else
                tool_decls = build_gemma4_tool_declarations(en_search, en_fetch, en_wmodel);
#endif
            } else if (!is_online) {
                tool_policy = "\n\n[Tool Routing] Internet is OFFLINE; answer from local knowledge or say you cannot verify online.";
            }

            std::string custom_style = trim_ws(sys_prompt_in);
            // Backwards-compat: strip if a stale client still sent legacy [Core Directives...]
            if (custom_style.rfind("[Core Directives", 0) == 0) {
                size_t p = custom_style.find("[Personality & Style Instructions]:");
                custom_style = (p != std::string::npos) ? trim_ws(custom_style.substr(p + 35)) : "";
            }
            const std::string effective_sys = std::string(kDefaultCoreDirectives)
                + (custom_style.empty() ? "" : ("\n\n[Personality & Style]\n" + custom_style))
                + widget_cap + env_block + tool_policy;
#ifdef FLINT_QWEN3VL_ENGINE
            return tool_decls.empty()
                ? ("<|im_start|>system\n" + effective_sys + "<|im_end|>\n")
                : ("<|im_start|>system\n" + tool_decls + "\n\n" + effective_sys + "<|im_end|>\n");
#else
            return "<|turn>system\n<|think|>" + effective_sys + tool_decls + "<turn|>\n";
#endif
        };

        if (req.method == "POST" && req.path == "/api/restore") {
            std::lock_guard<std::mutex> lk(sess.mu);
            cancel_requested.store(false);
            sess.kv_tokens.clear();
            sess.cached_mm_embds.clear();
            sess.patch_energies.clear();
            sess.pending_vision.clear();
            sess.n_mm_cached = 0;
            sess.mm_injected = false;
            sess.current_pos = 0;
            sess.tape.clear();
            std::string sys_prompt = trim_ws(json_get_string(req.body, "system_prompt", ""));
            std::string hist_text  = json_get_string(req.body, "history_text", "");
            if (!hist_text.empty()) {
                std::string full = build_full_system_turn(sys_prompt, true, true) + hist_text;
                std::vector<int32_t> toks = engine.tok.encode(full, true);
                if ((int)toks.size() < engine.cfg.max_ctx_full - 256) {
                    engine.forward_prefill_batch(toks, nullptr, 0, false, 0);
                    sess.kv_tokens = std::move(toks);
                    sess.current_pos = (int)sess.kv_tokens.size();
                    for (int i = 0; i < sess.current_pos; ++i) {
                        sess.tape.push_back({sess.kv_tokens[(size_t)i], i, 1});
                    }
                }
            }
            send_http_response(cli_fd, 200, "OK", "application/json",
                "{\"ok\":true,\"kv_pos\":" + std::to_string(sess.current_pos) + "}");
            ::close(cli_fd);
            continue;
        }

        // 2. Live Status (GET /api/status)
        if (req.method == "GET" && (req.path == "/api/status" || req.path == "/v1/models")) {
            std::lock_guard<std::mutex> lk(sess.mu);
            cancel_requested.store(false);
            if (req.path == "/v1/models") {
                send_http_response(cli_fd, 200, "OK", "application/json",
                    "{\"object\":\"list\",\"data\":[{\"id\":\"gemma-4-e4b-flint\",\"object\":\"model\"}]}");
            } else {
                send_http_response(cli_fd, 200, "OK", "application/json", build_status_json(engine, sess));
            }
            ::close(cli_fd);
            continue;
        }

        // 3. Reset Session (POST /api/reset)
        if (req.method == "POST" && req.path == "/api/reset") {
            std::lock_guard<std::mutex> lk(sess.mu);
            cancel_requested.store(false);
            bool keep_vision = json_get_bool(req.body, "keep_vision", false);
            sess.kv_tokens.clear();
            if (keep_vision && sess.n_mm_cached > 0 && sess.current_pos >= sess.n_mm_cached) {
                // Ensure SWA vision tokens remain valid if current_pos drifted beyond n_swa
                if (sess.current_pos > engine.cfg.n_swa) {
                    engine.forward_prefill_batch({}, sess.cached_mm_embds.data(), sess.n_mm_cached, false, 0);
                }
                sess.current_pos = sess.n_mm_cached;
                sess.tape.resize((size_t)sess.n_mm_cached);
            } else {
                sess.cached_mm_embds.clear();
                sess.patch_energies.clear();
                sess.pending_vision.clear();
                sess.n_mm_cached = 0;
                sess.mm_injected = false;
                sess.current_pos = 0;
                sess.tape.clear();
#ifdef FLINT_QWEN35_ENGINE
                engine.reset_ssm_states();
#endif
            }
            send_http_response(cli_fd, 200, "OK", "application/json", build_status_json(engine, sess));
            ::close(cli_fd);
            continue;
        }

        // 4. 0ms KV-Cache Time Scrubber (POST /api/rewind {"pos": N})
        if (req.method == "POST" && req.path == "/api/rewind") {
            std::lock_guard<std::mutex> lk(sess.mu);
            cancel_requested.store(false);
            int target_pos = json_get_int(req.body, "pos", sess.current_pos);
            if (target_pos < sess.n_mm_cached) target_pos = sess.n_mm_cached;
            if (target_pos > sess.current_pos) target_pos = sess.current_pos;

            auto t0 = std::chrono::high_resolution_clock::now();
            std::string mode = "instant_0ms";
            int delta = sess.current_pos - target_pos;
            int min_valid_swa_pos = std::max(0, sess.current_pos - (engine.cfg.n_swa - 1));

            size_t new_tok_len = (size_t)(target_pos - sess.n_mm_cached);
            if (new_tok_len < sess.kv_tokens.size()) {
                sess.kv_tokens.resize(new_tok_len);
            }
            sess.tape.resize((size_t)target_pos);
            sess.current_pos = target_pos;

#ifdef FLINT_QWEN35_ENGINE
            if (delta > 0) {
                int restored_pos = engine.restore_ssm_checkpoint(target_pos);
                if (restored_pos < target_pos && target_pos > sess.n_mm_cached) {
                    int rebuild_from = std::max(restored_pos, sess.n_mm_cached);
                    int off = rebuild_from - sess.n_mm_cached;
                    if (off >= 0 && off < (int)sess.kv_tokens.size()) {
                        std::vector<int32_t> slice(sess.kv_tokens.begin() + off, sess.kv_tokens.end());
                        bool has_non_tok = false;
                        for (int32_t t : slice) {
                            if (t < 0 || t == engine.tok.pad_id) { has_non_tok = true; break; }
                        }
                        if (!has_non_tok && !slice.empty()) {
                            mode = "ssm_replay";
                            engine.forward_prefill_batch(slice, nullptr, 0, false, rebuild_from);
                        }
                    }
                }
            }
#endif

            // If we rewound past the 512-token SWA circular ring wrap boundary, refresh only the SWA window
            if (delta > 0 && target_pos > 0 && min_valid_swa_pos > std::max(0, target_pos - engine.cfg.n_swa)) {
                mode = "swa_refresh";
                int rebuild_from = std::max(0, target_pos - engine.cfg.n_swa);
                if (rebuild_from < sess.n_mm_cached && sess.n_mm_cached > 0) {
                    engine.forward_prefill_batch({}, sess.cached_mm_embds.data(), sess.n_mm_cached, false, 0);
                    rebuild_from = sess.n_mm_cached;
                }
                if (target_pos > rebuild_from) {
                    int off = rebuild_from - sess.n_mm_cached;
                    std::vector<int32_t> slice(sess.kv_tokens.begin() + off, sess.kv_tokens.end());
                    engine.forward_prefill_batch(slice, nullptr, 0, false, rebuild_from);
                }
            }
            auto t1 = std::chrono::high_resolution_clock::now();
            double rewind_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            std::ostringstream oss;
            oss << "{"
                << "\"ok\":true,"
                << "\"pos\":" << sess.current_pos << ","
                << "\"mode\":\"" << mode << "\","
                << "\"rewind_ms\":" << rewind_ms << ","
                << "\"n_mm_cached\":" << sess.n_mm_cached
                << "}";
            send_http_response(cli_fd, 200, "OK", "application/json", oss.str());
            ::close(cli_fd);
            continue;
        }

        // 5. Vision Patch Inspector & CPU MMProj Cache (POST /api/vision | /api/vision/append)
        if (req.method == "POST" && (req.path == "/api/vision" || req.path == "/api/vision/append")) {
            const bool append_mode = (req.path == "/api/vision/append");
            if (!engine.mmproj.loaded) {
                send_http_response(cli_fd, 400, "Bad Request", "application/json", "{\"error\":\"mmproj not loaded\"}");
                ::close(cli_fd);
                continue;
            }
            int img_w = engine.mmproj.image_size;
            int img_h = engine.mmproj.image_size;
            std::vector<float> rgb;

            if (req.content_type.find("octet-stream") != std::string::npos && req.body.size() >= 8) {
                uint32_t hw = 0, hh = 0;
                std::memcpy(&hw, req.body.data(), 4);
                std::memcpy(&hh, req.body.data() + 4, 4);
                size_t dyn_bytes = (size_t)hw * (size_t)hh * 3 * sizeof(float);
                if (hw >= 128 && hw <= 1024 && (hw % 32) == 0 &&
                    hh >= 128 && hh <= 1024 && (hh % 32) == 0 &&
                    req.body.size() == 8 + dyn_bytes) {
                    img_w = (int)hw;
                    img_h = (int)hh;
                    rgb.resize((size_t)img_w * img_h * 3);
                    std::memcpy(rgb.data(), req.body.data() + 8, dyn_bytes);
                }
            }
            if (rgb.empty()) {
                const int expected_floats = img_w * img_h * 3;
                const size_t expected_bytes = (size_t)expected_floats * sizeof(float);
                rgb.resize((size_t)expected_floats);
                if (req.content_type.find("octet-stream") != std::string::npos && req.body.size() == expected_bytes) {
                    std::memcpy(rgb.data(), req.body.data(), expected_bytes);
                } else {
                    const int S = img_w;
                    for (int y = 0; y < S; ++y) {
                        for (int x = 0; x < S; ++x) {
                            bool checker = (((x / 32) + (y / 32)) & 1) != 0;
                            float dx = (float)x / S - 0.5f;
                            float dy = (float)y / S - 0.5f;
                            float r_dist = std::sqrt(dx * dx + dy * dy);
                            bool ring = (r_dist > 0.22f && r_dist < 0.28f);
                            float * p = &rgb[((size_t)y * S + x) * 3];
                            p[0] = ring ? 1.0f : (checker ? 0.85f : 0.12f);
                            p[1] = ring ? 0.33f : (float)y / S * 0.6f;
                            p[2] = ring ? 0.0f : (float)x / S * 0.9f;
                        }
                    }
                }
            }

            std::lock_guard<std::mutex> lk(sess.mu);
            cancel_requested.store(false);
            auto t0 = std::chrono::high_resolution_clock::now();
            std::vector<float> embds = engine.mmproj.encode_image_rgb_wh(rgb.data(), img_w, img_h, 2);
            auto t1 = std::chrono::high_resolution_clock::now();
            double encode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

#if defined(FLINT_QWEN3VL_ENGINE) && !defined(FLINT_QWEN35_ENGINE)
            const int vis_stride = engine.cfg.n_embd * 4;
#else
            const int vis_stride = engine.cfg.n_embd;
#endif
            int n_mm = (int)(embds.size() / vis_stride);

            // Per-patch RMS energy for the 7x7 heatmap
            std::vector<float> energies((size_t)n_mm);
            float max_e = 1e-6f;
            for (int p = 0; p < n_mm; ++p) {
                const float * v = embds.data() + (size_t)p * vis_stride;
                double ss = 0.0;
                for (int d = 0; d < engine.cfg.n_embd; ++d) ss += (double)v[d] * v[d];
                energies[p] = (float)std::sqrt(ss / engine.cfg.n_embd);
                if (energies[p] > max_e) max_e = energies[p];
            }
            for (float & e : energies) e /= max_e;

            if (!append_mode) sess.pending_vision.clear();
            PendingVisionItem vitem;
            vitem.embds = std::move(embds);
            vitem.energies = energies;
            vitem.n_tokens = n_mm;
            vitem.grid_x = img_w / 32;
            vitem.grid_y = img_h / 32;
            sess.pending_vision.push_back(std::move(vitem));

            int total_mm = 0;
            for (const auto & pv : sess.pending_vision) total_mm += pv.n_tokens;
            sess.patch_energies = energies;
#ifdef FLINT_QWEN3VL_ENGINE
            sess.n_mm_cached = 0;
#else
            sess.n_mm_cached = total_mm;
#endif
            sess.mm_injected = false;
            sess.last_mm_encode_ms = encode_ms;
            sess.last_mm_prefill_ms = 0.0;

            std::ostringstream oss;
            oss << "{"
                << "\"ok\":true,"
                << "\"n_tokens\":" << n_mm << ","
                << "\"total_tokens\":" << total_mm << ","
                << "\"count\":" << sess.pending_vision.size() << ","
                << "\"encode_ms\":" << encode_ms << ","
                << "\"prefill_ms\":0.0,"
                << "\"vram_mmproj_mib\":0.0,"
                << "\"kv_pos\":" << sess.current_pos << ","
                << "\"energies\":[";
            for (size_t i = 0; i < energies.size(); ++i) {
                if (i > 0) oss << ",";
                oss << energies[i];
            }
            oss << "]}";
            send_http_response(cli_fd, 200, "OK", "application/json", oss.str());
            ::close(cli_fd);
            continue;
        }

        // 6. Clear cached vision (POST /api/vision/clear)
        if (req.method == "POST" && req.path == "/api/vision/clear") {
            std::lock_guard<std::mutex> lk(sess.mu);
            cancel_requested.store(false);
            int idx = json_get_int(req.body, "index", -1);
            if (idx >= 0 && idx < (int)sess.pending_vision.size()) {
                sess.pending_vision.erase(sess.pending_vision.begin() + idx);
                int total_mm = 0;
                for (const auto & pv : sess.pending_vision) total_mm += pv.n_tokens;
                sess.n_mm_cached = total_mm;
                if (sess.pending_vision.empty()) sess.patch_energies.clear();
                else sess.patch_energies = sess.pending_vision.back().energies;
            } else {
                sess.cached_mm_embds.clear();
                sess.patch_energies.clear();
                sess.pending_vision.clear();
                sess.n_mm_cached = 0;
                sess.mm_injected = false;
            }
            send_http_response(cli_fd, 200, "OK", "application/json", build_status_json(engine, sess));
            ::close(cli_fd);
            continue;
        }

        // 7. Streaming Inference (POST /api/generate or OpenAI POST /v1/chat/completions)
        if (req.method == "POST" && (req.path == "/api/generate" || req.path == "/v1/chat/completions")) {
            bool is_oai = (req.path == "/v1/chat/completions");
            std::string prompt = is_oai ? extract_openai_last_user_prompt(req.body) : json_get_string(req.body, "prompt", "");
            if (prompt.empty()) prompt = json_get_string(req.body, "prompt", "Hello");
            std::string system_prompt = trim_ws(json_get_string(req.body, "system_prompt", ""));
            std::string think_level = json_get_string(req.body, "think_level", "");
            if (think_level.empty()) {
                think_level = json_get_bool(req.body, "think", true) ? "medium" : "off";
            }
            int soft_thought_toks = 600, max_thought_toks = 1200;
            float bias_step = 0.05f;
            std::string thought_opener = "Concise step-by-step check (brief, no fluff): ";
            if (think_level == "off") {
                soft_thought_toks = 0;    max_thought_toks = 0;    bias_step = 0.0f;
                thought_opener = "";
            } else if (think_level == "low") {
                soft_thought_toks = 250;  max_thought_toks = 600;  bias_step = 0.08f;
                thought_opener = "Brief check (one short paragraph, no numbered lists): ";
            } else if (think_level == "high") {
                soft_thought_toks = 1400; max_thought_toks = 2500; bias_step = 0.04f;
                thought_opener = "";
            } else {
                think_level = "medium";
                soft_thought_toks = 600;  max_thought_toks = 1200; bias_step = 0.05f;
            }

            int max_tokens = json_get_int(req.body, "max_tokens", 2048);
            if (max_tokens < 1) max_tokens = 1;
            if (max_tokens > 4096) max_tokens = 4096;
            float temp = (float)json_get_double(req.body, "temp", json_get_double(req.body, "temperature", 0.0));
            float min_p = (float)json_get_double(req.body, "min_p", 0.05);
            int rewind_pos = json_get_int(req.body, "rewind_pos", -1);
            std::string image_name     = json_get_string(req.body, "image_name", "");
            std::string image_url      = json_get_string(req.body, "image_url", "");
            std::string image_manifest = json_get_string(req.body, "image_manifest", "");
            std::string gen_chat_id    = is_oai ? "" : json_get_string(req.body, "chat_id", "");
            std::string gen_client_id  = !req.client_id.empty() ? req.client_id : json_get_string(req.body, "client_id", "");
            const bool allow_terminal_req = is_oai ? false : json_get_bool(req.body, "allow_terminal", true);
            std::string sync_imgs_json = json_get_raw_array(req.body, "sync_images");
            if (sync_imgs_json.empty()) {
                sync_imgs_json = !image_url.empty()
                    ? ("[{\"url\":\"" + json_escape(image_url) + "\",\"name\":\"" + json_escape(image_name) + "\"}]")
                    : "[]";
            }

            if (!begin_sse_response(cli_fd)) {
                ::close(cli_fd);
                continue;
            }
            struct GenEndGuard {
                SyncHub & hub;
                std::string chat_id, client_id;
                ~GenEndGuard() { hub.end_gen(chat_id, client_id); }
            } gen_end_guard{sync_hub, gen_chat_id, gen_client_id};
            if (!gen_chat_id.empty()) {
                sync_hub.start_gen(gen_chat_id, gen_client_id, prompt, think_level, sync_imgs_json);
            }
            auto emit_sse = [&](const std::string & ev_json, int tok_ch = 0, const std::string & tok_txt = "") -> bool {
                if (!gen_chat_id.empty()) {
                    sync_hub.emit_live_ev(gen_chat_id, gen_client_id, ev_json, tok_ch, tok_txt);
                }
                return write_str(cli_fd, "data: " + ev_json + "\n\n");
            };

            std::lock_guard<std::mutex> lk(sess.mu);
            cancel_requested.store(false);

            // Optional inline rewind before generation
            if (rewind_pos >= sess.n_mm_cached && rewind_pos < sess.current_pos) {
                int delta = sess.current_pos - rewind_pos;
                int min_valid_swa_pos = std::max(0, sess.current_pos - (engine.cfg.n_swa - 1));
                size_t new_tok_len = (size_t)(rewind_pos - sess.n_mm_cached);
                if (new_tok_len < sess.kv_tokens.size()) sess.kv_tokens.resize(new_tok_len);
                sess.tape.resize((size_t)rewind_pos);
                sess.current_pos = rewind_pos;
#ifdef FLINT_QWEN35_ENGINE
                if (delta > 0) {
                    int restored_pos = engine.restore_ssm_checkpoint(rewind_pos);
                    if (restored_pos < rewind_pos && rewind_pos > sess.n_mm_cached) {
                        int rebuild_from = std::max(restored_pos, sess.n_mm_cached);
                        int off = rebuild_from - sess.n_mm_cached;
                        if (off >= 0 && off < (int)sess.kv_tokens.size()) {
                            std::vector<int32_t> slice(sess.kv_tokens.begin() + off, sess.kv_tokens.end());
                            bool has_non_tok = false;
                            for (int32_t t : slice) {
                                if (t < 0 || t == engine.tok.pad_id) { has_non_tok = true; break; }
                            }
                            if (!has_non_tok && !slice.empty()) {
                                engine.forward_prefill_batch(slice, nullptr, 0, false, rebuild_from);
                            }
                        }
                    }
                }
#endif
                if (delta > 0 && min_valid_swa_pos > std::max(0, rewind_pos - engine.cfg.n_swa)) {
                    int rebuild_from = std::max(0, rewind_pos - engine.cfg.n_swa);
                    if (rebuild_from < sess.n_mm_cached && sess.n_mm_cached > 0) {
                        engine.forward_prefill_batch({}, sess.cached_mm_embds.data(), sess.n_mm_cached, false, 0);
                        rebuild_from = sess.n_mm_cached;
                    }
                    if (rewind_pos > rebuild_from) {
                        int off = rebuild_from - sess.n_mm_cached;
                        std::vector<int32_t> slice(sess.kv_tokens.begin() + off, sess.kv_tokens.end());
                        engine.forward_prefill_batch(slice, nullptr, 0, false, rebuild_from);
                    }
                }
            }

            // If conversation is near ctx cap, prevent overflow cleanly
            if (sess.current_pos + max_tokens + max_thought_toks + 64 >= engine.cfg.max_ctx_full) {
                sess.kv_tokens.clear();
                sess.tape.resize((size_t)sess.n_mm_cached);
                sess.current_pos = sess.n_mm_cached;
                if (sess.n_mm_cached > 0) {
                    engine.forward_prefill_batch({}, sess.cached_mm_embds.data(), sess.n_mm_cached, false, 0);
                }
            }

            // Build incremental Gemma-4 turn suffix onto live KV cache using native <|think|> header on turn 1
            bool first_text_turn = sess.kv_tokens.empty();
            std::string formatted;
            if (first_text_turn) {
                formatted = build_full_system_turn(system_prompt, !gen_chat_id.empty(), allow_terminal_req);
            } else {
#ifdef FLINT_QWEN3VL_ENGINE
                if (sess.kv_tokens.back() != engine.tok.turn_end_id) formatted += "<|im_end|>";
#else
                if (sess.kv_tokens.back() != engine.tok.turn_end_id) formatted += "<turn|>";
#endif
                formatted += "\n";
            }
            const bool inject_mm = !sess.pending_vision.empty();
            std::string effective_prompt = prompt;
            if (inject_mm) {
                const std::string mm_note =
                    "\n[The attached image(s) above are already loaded in your vision input — read them directly.]\n";
                if (!image_manifest.empty()) {
                    effective_prompt = image_manifest + mm_note + prompt;
                } else if (!image_name.empty()) {
                    effective_prompt = "[Attached image file: " + image_name + (image_url.empty() ? "" : " | url: " + image_url) + "]" + mm_note + prompt;
                }
            }
#ifdef FLINT_QWEN3VL_ENGINE
            const std::string model_header = engine.is_thinking_model
                ? ((think_level == "off")
                    ? "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n"
                    : "<|im_end|>\n<|im_start|>assistant\n<think>\n")
                : "<|im_end|>\n<|im_start|>assistant\n";
#else
            const std::string model_header = (think_level == "off")
                ? "<turn|>\n<|turn>model\n<|channel>thought\nProceed to the response.<channel|>"
                : ("<turn|>\n<|turn>model\n<|channel>thought\n" + thought_opener);
#endif

            int32_t start_pos = sess.current_pos;
#ifdef FLINT_QWEN35_ENGINE
            engine.save_ssm_checkpoint(sess.current_pos);
#endif
            int32_t next_tok = -1;
            size_t total_prefill_toks = 0;
            auto t_pp0 = std::chrono::high_resolution_clock::now();

            if (inject_mm) {
#ifdef FLINT_QWEN3VL_ENGINE
                std::string pre_str = formatted + "<|im_start|>user\n";
#else
                std::string pre_str = formatted + "<|turn>user\n";
#endif
                std::vector<int32_t> pre_toks = engine.tok.encode(pre_str, first_text_turn);
                engine.forward_prefill_batch(pre_toks, nullptr, 0, false, sess.current_pos);
                for (size_t i = 0; i < pre_toks.size(); ++i) {
                    sess.kv_tokens.push_back(pre_toks[i]);
                    sess.tape.push_back({pre_toks[i], sess.current_pos++, 1});
                }
                total_prefill_toks += pre_toks.size();

#ifdef FLINT_QWEN3VL_ENGINE
                const std::vector<int32_t> boi_toks = engine.tok.encode("<|vision_start|>", false);
                const std::vector<int32_t> eoi_toks = engine.tok.encode("<|vision_end|>", false);
#else
                const std::vector<int32_t> boi_toks = engine.tok.encode("<|image>", false);
                const std::vector<int32_t> eoi_toks = engine.tok.encode("<image|>\n", false);
#endif
                for (const auto & pv : sess.pending_vision) {
                    engine.forward_prefill_batch(boi_toks, nullptr, 0, false, sess.current_pos);
                    for (int32_t tid : boi_toks) {
                        sess.kv_tokens.push_back(tid);
                        sess.tape.push_back({tid, sess.current_pos++, 1});
                    }
                    total_prefill_toks += boi_toks.size();

#ifdef FLINT_QWEN3VL_ENGINE
                    engine.set_next_vision_grid(pv.grid_x, pv.grid_y);
#endif
                    engine.forward_prefill_batch({}, pv.embds.data(), pv.n_tokens, false, sess.current_pos);
                    for (int i = 0; i < pv.n_tokens; ++i) {
                        sess.kv_tokens.push_back(engine.tok.pad_id);
                        sess.tape.push_back({-1, sess.current_pos++, 0});
                    }
                    total_prefill_toks += (size_t)pv.n_tokens;

                    engine.forward_prefill_batch(eoi_toks, nullptr, 0, false, sess.current_pos);
                    for (int32_t tid : eoi_toks) {
                        sess.kv_tokens.push_back(tid);
                        sess.tape.push_back({tid, sess.current_pos++, 1});
                    }
                    total_prefill_toks += eoi_toks.size();
                }

                std::string post_str = effective_prompt + model_header;
                std::vector<int32_t> post_toks = engine.tok.encode(post_str, false);
                next_tok = engine.forward_prefill_batch(
                    post_toks, nullptr, 0, true, sess.current_pos, temp, min_p, 1.05f, &sess.kv_tokens);
                for (size_t i = 0; i < post_toks.size(); ++i) {
                    sess.kv_tokens.push_back(post_toks[i]);
                    sess.tape.push_back({post_toks[i], sess.current_pos++, 1});
                }
                total_prefill_toks += post_toks.size();

                sess.mm_injected = true;
                sess.n_mm_cached = 0;
                sess.cached_mm_embds.clear();
                sess.pending_vision.clear();
            } else {
#ifdef FLINT_QWEN3VL_ENGINE
                formatted += "<|im_start|>user\n" + effective_prompt + model_header;
#else
                formatted += "<|turn>user\n" + effective_prompt + model_header;
#endif
                std::vector<int32_t> turn_toks = engine.tok.encode(formatted, first_text_turn);
                next_tok = engine.forward_prefill_batch(
                    turn_toks, nullptr, 0, true, sess.current_pos, temp, min_p, 1.05f, &sess.kv_tokens);
                for (size_t i = 0; i < turn_toks.size(); ++i) {
                    sess.kv_tokens.push_back(turn_toks[i]);
                    sess.tape.push_back({turn_toks[i], sess.current_pos++, 1});
                }
                total_prefill_toks = turn_toks.size();
            }

            auto t_pp1 = std::chrono::high_resolution_clock::now();
            double pp_ms = std::chrono::duration<double, std::milli>(t_pp1 - t_pp0).count();
            double pp_tps = (double)total_prefill_toks / std::max(pp_ms / 1000.0, 1e-6);

            if (!is_oai) {
                std::ostringstream pre;
                pre << "{\"type\":\"prefill\",\"start_pos\":" << start_pos
                    << ",\"end_pos\":" << sess.current_pos
                    << ",\"prefill_tokens\":" << total_prefill_toks
                    << ",\"prefill_ms\":" << pp_ms
                    << ",\"prefill_tps\":" << pp_tps
                    << ",\"think_level\":\"" << think_level << "\""
                    << ",\"mm_reused\":" << (inject_mm ? "true" : "false")
                    << "}";
                emit_sse(pre.str());
            }

#ifdef FLINT_QWEN3VL_ENGINE
            const int32_t qwen_think_start = [&]() {
                auto it = engine.tok.token_to_id.find("<think>");
                return (it != engine.tok.token_to_id.end()) ? it->second : 151667;
            }();
            const int32_t qwen_think_end = [&]() {
                auto it = engine.tok.token_to_id.find("</think>");
                return (it != engine.tok.token_to_id.end()) ? it->second : 151668;
            }();
            const int32_t channel_start_id = engine.is_thinking_model ? qwen_think_start : -1;
            const int32_t eff_channel_end_id = engine.is_thinking_model ? qwen_think_end : -1;
            const int32_t tool_call_start_id = engine.tok.tool_call_start_id;
            const int32_t tool_call_end_id = engine.tok.tool_call_end_id;
            bool in_thought = engine.is_thinking_model && (think_level != "off");
#else
            const int32_t channel_start_id = [&]() {
                auto it = engine.tok.token_to_id.find("<|channel>");
                return (it != engine.tok.token_to_id.end()) ? it->second : 100;
            }();
            const int32_t eff_channel_end_id = channel_end_id;
            const int32_t tool_call_start_id = [&]() {
                auto it = engine.tok.token_to_id.find("<|tool_call>");
                return (it != engine.tok.token_to_id.end()) ? it->second : 48;
            }();
            const int32_t tool_call_end_id = [&]() {
                auto it = engine.tok.token_to_id.find("<tool_call|>");
                return (it != engine.tok.token_to_id.end()) ? it->second : 49;
            }();
            bool in_thought = (think_level != "off");
#endif
            bool in_tool_call = false;
            int skip_ch_hdr = 0;
            int tool_rounds = 0;
            std::string tool_call_buf;
            std::string utf8_pending;
            auto take_complete_utf8 = [&](const std::string & add) -> std::string {
                utf8_pending += add;
                size_t n = utf8_pending.size();
                if (n == 0) return "";
                // Check up to last 3 bytes for an incomplete multi-byte UTF-8 sequence
                size_t cut = n;
                for (size_t back = 1; back <= std::min<size_t>(3, n); ++back) {
                    unsigned char b = (unsigned char)utf8_pending[n - back];
                    if ((b & 0x80) == 0) break; // ASCII, complete
                    if ((b & 0xC0) == 0xC0) {   // UTF-8 leading byte
                        size_t expected = ((b & 0xE0) == 0xC0) ? 2 : (((b & 0xF0) == 0xE0) ? 3 : (((b & 0xF8) == 0xF0) ? 4 : 1));
                        if (back < expected) cut = n - back;
                        break;
                    }
                }
                std::string ready = utf8_pending.substr(0, cut);
                utf8_pending.erase(0, cut);
                return ready;
            };
            int thought_toks = 0;
            int total_thought_toks = 0;
            int output_toks = 0;
            int decode_steps = 0;
            double pure_decode_ms = 0.0;
            double tool_ms = 0.0;
            double peak_tps = 0.0;
            double win_decode_ms = 0.0;
            int win_decode_steps = 0;
            int emitted = 0;
            std::string prev_tc_name, prev_tc_args;
            std::string known_urls_blob = prompt;
            int consecutive_tool_failures = 0;
            std::string pending_ws_out;
            bool any_output_emitted = false;
            const int total_guard = std::max(max_tokens + max_thought_toks + 1024, 4096);
            auto t_tg0 = std::chrono::high_resolution_clock::now();
#ifdef FLINT_QWEN35_ENGINE
            std::vector<int32_t> spec_queue;
            size_t spec_q_idx = 0;
            int32_t spec_after_tok = -1;
            int spec_drafted_total = 0;
            int spec_accepted_total = 0;
            int spec_cooldown = 0;
            // Only match against recent user/assistant conversation (skip static system prompt at start)
            const int spec_scan_floor = std::max(0, (int)sess.kv_tokens.size() - std::max(512, (int)total_prefill_toks + 256));
            auto lookup_ngram_draft = [&](int32_t cur_tok, int max_k, int32_t * out_draft) -> int {
                const auto & h = sess.kv_tokens;
                const int H = (int)h.size();
                if (H < 8 || max_k < 1) return 0;
                const int scan_min = std::max(spec_scan_floor, H - 6144);
                for (int n = 5; n >= 3; --n) {
                    if (H < n) continue;
                    int lim_k = (n >= 4) ? max_k : std::min(max_k, 3);
                    for (int j = H - 2; j >= scan_min + n - 1; --j) {
                        if (h[j] != cur_tok) continue;
                        bool ok = true;
                        for (int k = 1; k < n; ++k) {
                            if (h[j - k] != h[H - k]) { ok = false; break; }
                        }
                        if (!ok) continue;
                        int got = 0;
                        for (int d = 1; d <= lim_k && j + d < H; ++d) {
                            int32_t dt = h[j + d];
                            if (dt < 0 || engine.tok.is_eog(dt) ||
                                dt == eff_channel_end_id || dt == channel_start_id ||
                                dt == tool_call_start_id || dt == tool_call_end_id || dt >= 248000) break;
                            out_draft[got++] = dt;
                        }
                        if (got >= 2) return got;
                    }
                }
                return 0;
            };
#endif

            for (int g = 0; g < total_guard && output_toks < max_tokens; ++g) {
#ifdef FLINT_QWEN35_ENGINE
                bool from_spec_queue = (spec_q_idx < spec_queue.size());
                int32_t cur_tok = from_spec_queue ? spec_queue[spec_q_idx++] : next_tok;
                if (from_spec_queue && spec_q_idx >= spec_queue.size()) {
                    spec_queue.clear();
                    spec_q_idx = 0;
                    next_tok = spec_after_tok;
                }
                if (!from_spec_queue) {
                    if (cur_tok < 0 || engine.tok.is_eog(cur_tok)) break;
                    if (sess.current_pos + 8 >= engine.cfg.max_ctx_full) break;
                }
#else
                if (next_tok < 0 || engine.tok.is_eog(next_tok)) break;
                if (sess.current_pos + 8 >= engine.cfg.max_ctx_full) break;

                int32_t cur_tok = next_tok;
#endif
                if (cur_tok == tool_call_start_id && !in_tool_call) {
                    in_tool_call = true;
                    in_thought = false;
                    pending_ws_out.clear();
                    tool_call_buf.clear();
                }

                if (in_tool_call && cur_tok == tool_call_end_id) {
                    auto t_tool0 = std::chrono::high_resolution_clock::now();
                    in_tool_call = false;
                    int32_t tok_pos = sess.current_pos;
                    engine.forward_token(cur_tok, tok_pos, false, nullptr, temp, min_p, 1.05f, &sess.kv_tokens);
                    sess.kv_tokens.push_back(cur_tok);
                    sess.tape.push_back({cur_tok, tok_pos, 1});
                    sess.current_pos = tok_pos + 1;

                    std::string t_name, t_args_json;
                    std::string t_result = "Error: malformed tool call.";
                    bool t_ok = false;
                    bool dup_detected = false;
                    bool blocked_hallucination = false;
                    std::string vis_bin_path;
#ifdef FLINT_QWEN3VL_ENGINE
                    bool parsed_tc = parse_qwen3_tool_call(tool_call_buf, t_name, t_args_json);
#else
                    bool parsed_tc = parse_gemma4_tool_call(tool_call_buf, t_name, t_args_json);
#endif
                    if (parsed_tc) {
                        if (!is_oai) {
                            std::ostringstream tc_ev;
                            tc_ev << "{\"type\":\"tool_call\",\"name\":\"" << json_escape(t_name)
                                  << "\",\"args\":" << t_args_json << "}";
                            emit_sse(tc_ev.str());
                        }
                        if (tool_rounds >= 6) {
                            if (!is_oai) {
                                std::ostringstream tr_ev;
                                tr_ev << "{\"type\":\"tool_result\",\"name\":\"" << json_escape(t_name)
                                      << "\",\"ok\":false,\"preview\":\"Tool call limit reached (6).\"}";
                                emit_sse(tr_ev.str());
                            }
                            break;
                        }
                        bool is_dup_call = (!prev_tc_name.empty() && t_name == prev_tc_name && t_args_json == prev_tc_args);
                        dup_detected = is_dup_call;
                        if (is_dup_call) {
                            t_result = "[Warning: Duplicate tool call] Do not repeat the exact same call. Answer using the information already gathered or try a different step.";
                        } else if (t_name == "run_terminal") {
                            if (!allow_terminal_req) {
                                t_ok = false;
                                t_result = "[Blocked] Terminal execution is restricted to the owner and is not permitted for this user.";
                            } else {
                                prev_tc_name = t_name;
                                prev_tc_args = t_args_json;
                                std::string term_cmd = json_get_string(t_args_json, "command", "");
                                std::string term_cwd = json_get_string(t_args_json, "cwd", "");
                                std::string ap_id = term_hub.create_request();
                                if (!is_oai) {
                                    std::ostringstream ap_ev;
                                    ap_ev << "{\"type\":\"terminal_approval\",\"id\":\"" << json_escape(ap_id)
                                          << "\",\"command\":\"" << json_escape(term_cmd)
                                          << "\",\"cwd\":\"" << json_escape(term_cwd) << "\"}";
                                    emit_sse(ap_ev.str());
                                }
                                std::string term_feedback;
                                bool approved = term_hub.wait_decision(ap_id, 120, term_feedback);
                                if (!approved) {
                                    if (!is_oai) {
                                        emit_sse("{\"type\":\"terminal_approval_resolved\",\"id\":\"" + json_escape(ap_id) + "\",\"allow\":false}");
                                    }
                                    t_ok = false;
                                    if (!term_feedback.empty()) {
                                        t_result = "User declined this command and replied: \"" + term_feedback + "\". Follow the user's instruction now (e.g., retry with the exact command/flags they requested).";
                                    } else {
                                        t_result = "Permission denied (or timed out) by user. Do NOT retry this command unless the user asks again.";
                                    }
                                } else {
                                    std::string req_json = "{\"name\":\"run_terminal\",\"arguments\":" + t_args_json + "}";
                                    std::string raw_res = exec_python_tool_stream("--run", req_json, [&](const std::string & pjson) {
                                        if (!is_oai && !pjson.empty() && pjson.front() == '{') {
                                            emit_sse("{\"type\":\"tool_progress\",\"data\":" + pjson + "}");
                                        }
                                    }, &active_tool_pgid);
                                    t_ok = json_get_bool(raw_res, "ok", false);
                                    t_result = json_get_string(raw_res, "result", raw_res);
                                    if (cancel_requested.load()) break;
                                }
                            }
                        } else if (t_name == "ask_web_model") {
                            if (!allow_terminal_req || is_oai) {
                                t_ok = false;
                                t_result = "[Blocked] External model queries (ask_web_model) require interactive owner approval on the WebUI.";
                            } else {
                                prev_tc_name = t_name;
                                prev_tc_args = t_args_json;
                                std::string wm_q = json_get_string(t_args_json, "question", "");
                                std::string ap_id = term_hub.create_request();
                                {
                                    std::ostringstream ap_ev;
                                    ap_ev << "{\"type\":\"terminal_approval\",\"kind\":\"ask_web_model\",\"id\":\"" << json_escape(ap_id)
                                          << "\",\"command\":\"" << json_escape(wm_q)
                                          << "\",\"cwd\":\"External Model (ask_web_model)\"}";
                                    emit_sse(ap_ev.str());
                                }
                                std::string wm_feedback;
                                bool approved = term_hub.wait_decision(ap_id, 120, wm_feedback);
                                if (!approved) {
                                    emit_sse("{\"type\":\"terminal_approval_resolved\",\"id\":\"" + json_escape(ap_id) + "\",\"allow\":false}");
                                    t_ok = false;
                                    if (!wm_feedback.empty()) {
                                        t_result = "User declined sending this prompt to the external model and replied: \"" + wm_feedback + "\". Follow the user's instruction now.";
                                    } else {
                                        t_result = "Permission denied (or timed out) by user. Do NOT send this prompt to ask_web_model — answer locally instead.";
                                    }
                                } else {
                                    std::string req_json = "{\"name\":\"ask_web_model\",\"arguments\":" + t_args_json + "}";
                                    std::string raw_res = exec_python_tool_stream("--run", req_json, [&](const std::string & pjson) {
                                        if (!pjson.empty() && pjson.front() == '{') {
                                            emit_sse("{\"type\":\"tool_progress\",\"data\":" + pjson + "}");
                                        }
                                    }, &active_tool_pgid);
                                    t_ok = json_get_bool(raw_res, "ok", false);
                                    t_result = json_get_string(raw_res, "result", raw_res);
                                    if (cancel_requested.load()) break;
                                }
                            }
                        } else if (t_name == "web_fetch") {
                            std::string fetch_url = trim_ws(json_get_string(t_args_json, "url", ""));
                            std::string norm_url = fetch_url;
                            while (!norm_url.empty() && norm_url.back() == '/') norm_url.pop_back();
                            bool url_known = (!norm_url.empty() && known_urls_blob.find(norm_url) != std::string::npos);
                            if (!url_known) {
                                blocked_hallucination = true;
                                t_ok = false;
                                t_result = "[Warning: Hallucinated URL blocked] '" + fetch_url +
                                           "' was not provided by the user or returned by web_search. Do NOT call web_fetch on attached images or invented URLs — answer directly from the context already loaded.";
                            } else {
                                prev_tc_name = t_name;
                                prev_tc_args = t_args_json;
                                std::string req_json = "{\"name\":\"" + json_escape(t_name) + "\",\"arguments\":" + t_args_json + "}";
                                std::string raw_res = exec_python_tool_stream("--run", req_json, [&](const std::string & pjson) {
                                    if (!is_oai && !pjson.empty() && pjson.front() == '{') {
                                        emit_sse("{\"type\":\"tool_progress\",\"data\":" + pjson + "}");
                                    }
                                });
                                t_ok = json_get_bool(raw_res, "ok", false);
                                t_result = json_get_string(raw_res, "result", raw_res);
                            }
                        } else {
                            prev_tc_name = t_name;
                            prev_tc_args = t_args_json;
                            std::string req_json = "{\"name\":\"" + json_escape(t_name) + "\",\"arguments\":" + t_args_json + "}";
#ifdef FLINT_QWEN3VL_ENGINE
                            bool needs_vram_swap = (t_name == "generate_image" || t_name == "edit_image");
                            if (needs_vram_swap) engine.suspend_vram(sess.current_pos);
#endif
                            std::string raw_res = exec_python_tool_stream("--run", req_json, [&](const std::string & pjson) {
                                if (!is_oai && !pjson.empty() && pjson.front() == '{') {
                                    emit_sse("{\"type\":\"tool_progress\",\"data\":" + pjson + "}");
                                }
                            }, &active_tool_pgid);
#ifdef FLINT_QWEN3VL_ENGINE
                            if (needs_vram_swap) {
                                auto t_res0 = std::chrono::high_resolution_clock::now();
                                if (!is_oai) {
                                    emit_sse("{\"type\":\"tool_progress\",\"data\":{\"phase\":\"Loading LLM back into VRAM...\",\"pct\":94,\"eta_s\":2.0}}");
                                }
                                engine.resume_vram([&](int done_l, int tot_l) {
                                    if (!is_oai) {
                                        double el = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_res0).count();
                                        int pct = 94 + (5 * done_l) / std::max(1, tot_l);
                                        double eta = (done_l > 0) ? (el * (tot_l - done_l) / (double)done_l) : 1.5;
                                        std::ostringstream pe;
                                        pe << "{\"type\":\"tool_progress\",\"data\":{\"phase\":\"Loading LLM back into VRAM ("
                                           << done_l << "/" << tot_l << ")...\",\"pct\":" << pct
                                           << ",\"eta_s\":" << std::max(0.1, eta) << "}}";
                                        emit_sse(pe.str());
                                    }
                                });
                                if (!is_oai) {
                                    emit_sse("{\"type\":\"tool_progress\",\"data\":{\"phase\":\"LLM ready — inspecting result...\",\"pct\":100,\"eta_s\":0.0}}");
                                }
                            }
#endif
                            if (cancel_requested.load()) break;
                            t_ok = json_get_bool(raw_res, "ok", false);
                            t_result = json_get_string(raw_res, "result", raw_res);
                            vis_bin_path = json_get_string(raw_res, "vis_bin", "");
                            if (t_name == "web_search" && t_ok) {
                                known_urls_blob += "\n" + t_result;
                            }
                        }
                        if (t_ok) {
                            consecutive_tool_failures = 0;
                        } else {
                            consecutive_tool_failures++;
                        }
                        tool_rounds++;
                        if (!is_oai) {
                            std::string ui_res = t_result;
                            if (!t_ok && !blocked_hallucination && !dup_detected && ui_res.rfind("[Warning:", 0) != 0) {
                                ui_res = "[Warning: Tool failed — possible no-internet/network error or hallucinated args] " + ui_res;
                            }
                            std::string prev = ui_res.size() > 2000 ? (ui_res.substr(0, 2000) + "\n...[truncated]") : ui_res;
                            std::ostringstream tr_ev;
                            tr_ev << "{\"type\":\"tool_result\",\"name\":\"" << json_escape(t_name)
                                  << "\",\"ok\":" << (t_ok ? "true" : "false")
                                  << ",\"preview\":\"" << json_escape(prev) << "\"}";
                            emit_sse(tr_ev.str());
                        }
                    } else {
                        t_name = "unknown";
                        consecutive_tool_failures++;
                    }

#ifdef FLINT_QWEN3VL_ENGINE
                    bool injected_vis = false;
                    if (t_ok && !vis_bin_path.empty()) {
                        FILE * vfp = std::fopen(vis_bin_path.c_str(), "rb");
                        if (vfp) {
                            uint32_t vw = 0, vh = 0;
                            bool hdr_ok = (std::fread(&vw, sizeof(uint32_t), 1, vfp) == 1 &&
                                           std::fread(&vh, sizeof(uint32_t), 1, vfp) == 1 &&
                                           vw >= 64 && vw <= 1024 && vh >= 64 && vh <= 1024);
                            std::vector<float> vrgb;
                            if (hdr_ok) {
                                size_t n_floats = (size_t)vw * (size_t)vh * 3;
                                vrgb.resize(n_floats);
                                if (std::fread(vrgb.data(), sizeof(float), n_floats, vfp) != n_floats) {
                                    vrgb.clear();
                                }
                            }
                            std::fclose(vfp);
                            std::error_code rm_ec;
                            std::filesystem::remove(vis_bin_path, rm_ec);

                            if (!vrgb.empty()) {
                                std::vector<float> vembds = engine.mmproj.encode_image_rgb_wh(vrgb.data(), (int)vw, (int)vh, 2);
#if defined(FLINT_QWEN3VL_ENGINE) && !defined(FLINT_QWEN35_ENGINE)
                                const int vis_stride = engine.cfg.n_embd * 4;
#else
                                const int vis_stride = engine.cfg.n_embd;
#endif
                                int n_vis = (int)(vembds.size() / vis_stride);
                                if (n_vis > 0) {
                                    std::string pre_vis = "<|im_end|>\n<|im_start|>user\n<tool_response>\n{\"name\":\"" +
                                        json_escape(t_name) + "\",\"result\":\"" + json_escape(t_result) +
                                        "\"}\n[Tool output preview — generated by " + t_name + ", NOT uploaded by the user]:\n";
                                    std::vector<int32_t> pre_toks = engine.tok.encode(pre_vis, false);
                                    std::vector<int32_t> boi_toks = { engine.tok.vision_start_id };
                                    std::vector<int32_t> eoi_toks = engine.tok.encode(
                                        "<|vision_end|>\n</tool_response>\n[Rendered output preview from `" + t_name + "` is attached above. Always display the returned `![image](/uploads/...)` URL inline to the user and briefly describe what is in the rendered image.]" + model_header,
                                        false);
                                    size_t needed = pre_toks.size() + boi_toks.size() + (size_t)n_vis + eoi_toks.size() + 32;
                                    if (sess.current_pos + (int)needed < engine.cfg.max_ctx_full) {
                                        engine.forward_prefill_batch(pre_toks, nullptr, 0, false, sess.current_pos);
                                        for (int32_t tid : pre_toks) {
                                            sess.kv_tokens.push_back(tid);
                                            sess.tape.push_back({tid, sess.current_pos++, 1});
                                        }
                                        engine.forward_prefill_batch(boi_toks, nullptr, 0, false, sess.current_pos);
                                        for (int32_t tid : boi_toks) {
                                            sess.kv_tokens.push_back(tid);
                                            sess.tape.push_back({tid, sess.current_pos++, 1});
                                        }
                                        engine.set_next_vision_grid((int)vw / 32, (int)vh / 32);
                                        engine.forward_prefill_batch({}, vembds.data(), n_vis, false, sess.current_pos);
                                        for (int vi = 0; vi < n_vis; ++vi) {
                                            sess.kv_tokens.push_back(engine.tok.pad_id);
                                            sess.tape.push_back({-1, sess.current_pos++, 0});
                                        }
                                        next_tok = engine.forward_prefill_batch(
                                            eoi_toks, nullptr, 0, true, sess.current_pos, temp, min_p, 1.05f, &sess.kv_tokens);
                                        for (int32_t tid : eoi_toks) {
                                            sess.kv_tokens.push_back(tid);
                                            sess.tape.push_back({tid, sess.current_pos++, 1});
                                        }
                                        total_prefill_toks += pre_toks.size() + boi_toks.size() + (size_t)n_vis + eoi_toks.size();
                                        thought_toks = 0;
                                        in_thought = engine.is_thinking_model && (think_level != "off");
                                        injected_vis = true;
                                    }
                                }
                            }
                        }
                    }
                    if (!injected_vis) {
                        const bool force_answer = dup_detected || blocked_hallucination || (consecutive_tool_failures >= 2);
                        const std::string follow_hdr = force_answer
                            ? "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n"
                            : model_header;
                        std::string fail_hint;
                        if (!t_ok) {
                            if (blocked_hallucination) {
                                fail_hint = "\n[System Warning: Hallucinated URL blocked. Do NOT call web_fetch again. Answer the user directly using the attached image or conversation context.]";
                            } else if (consecutive_tool_failures >= 2) {
                                fail_hint = "\n[System Warning: Repeated tool failures (possible no-internet/network error or invalid/hallucinated arguments). Stop calling tools, warn the user about the failure, and answer directly from what you have.]";
                            } else {
                                fail_hint = "\n[System Warning: The tool call above FAILED (possible no-internet/network error or invalid arguments). Do NOT invent URLs or repeat the same failing call; warn the user if network/tool access failed and answer directly.]";
                            }
                        }
                        std::string tr_str = (t_name == "read_skill" && t_ok)
                            ? ("<|im_end|>\n<|im_start|>user\n<tool_response>\n[Skill: image-edit]\n" + t_result + "\n</tool_response>" + follow_hdr)
                            : ("<|im_end|>\n<|im_start|>user\n<tool_response>\n{\"name\":\"" +
                               json_escape(t_name) + "\",\"ok\":" + (t_ok ? "true" : "false") +
                               ",\"result\":\"" + json_escape(t_result) + "\"}" +
                               fail_hint +
                               "\n</tool_response>" + follow_hdr);
                        std::vector<int32_t> tr_toks = engine.tok.encode(tr_str, false);
                        if (sess.current_pos + (int)tr_toks.size() + 32 >= engine.cfg.max_ctx_full) break;
                        next_tok = engine.forward_prefill_batch(
                            tr_toks, nullptr, 0, true, sess.current_pos, temp, min_p, 1.05f, &sess.kv_tokens);
                        for (int32_t tid : tr_toks) {
                            sess.kv_tokens.push_back(tid);
                            sess.tape.push_back({tid, sess.current_pos++, 1});
                        }
                        total_prefill_toks += tr_toks.size();
                        thought_toks = 0;
                        in_thought = (!force_answer) && engine.is_thinking_model && (think_level != "off");
                    }
#else
                    std::string tr_str = "<|tool_response>response:" + t_name +
                        "{result:<|\"|>" + escape_gemma4_str(t_result) + "<|\"|>}<tool_response|>";
                    std::vector<int32_t> tr_toks = engine.tok.encode(tr_str, false);
                    if (sess.current_pos + (int)tr_toks.size() + 32 >= engine.cfg.max_ctx_full) break;
                    next_tok = engine.forward_prefill_batch(
                        tr_toks, nullptr, 0, true, sess.current_pos, temp, min_p, 1.05f, &sess.kv_tokens);
                    for (int32_t tid : tr_toks) {
                        sess.kv_tokens.push_back(tid);
                        sess.tape.push_back({tid, sess.current_pos++, 1});
                    }
                    total_prefill_toks += tr_toks.size();
#endif
                    tool_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::high_resolution_clock::now() - t_tool0).count();
                    continue;
                }

                bool is_ctrl_switch = (cur_tok == eff_channel_end_id) || (cur_tok == channel_start_id) || (cur_tok == tool_call_start_id);
                if (cur_tok == channel_start_id) {
                    in_thought = true;
                    skip_ch_hdr = 2;
                } else if (in_thought && cur_tok == eff_channel_end_id) {
                    in_thought = false;
                    skip_ch_hdr = 0;
                }

                std::string piece = engine.tok.decode_token(cur_tok);
                int32_t tok_pos = sess.current_pos;
                uint8_t slot_kind = in_tool_call ? 1 : (in_thought ? 2 : 3);

                if (in_tool_call) {
                    if (cur_tok != tool_call_start_id) {
                        tool_call_buf += piece;
                    }
                } else if (!is_ctrl_switch) {
                    if (skip_ch_hdr > 0 && (piece == "thought" || piece == "\n" || piece == "thought\n")) {
                        skip_ch_hdr--;
                    } else {
                        skip_ch_hdr = 0;
                        if (in_thought) { thought_toks++; total_thought_toks++; }
                        else output_toks++;
                        if (!(think_level == "off" && in_thought)) {
                            std::string emit_piece = take_complete_utf8(piece);
                            if (!in_thought && !any_output_emitted && !emit_piece.empty()) {
                                bool all_ws = true;
                                for (unsigned char c : emit_piece) {
                                    if (c != ' ' && c != '\t' && c != '\n' && c != '\r') { all_ws = false; break; }
                                }
                                if (all_ws) {
                                    pending_ws_out += emit_piece;
                                    emit_piece.clear();
                                } else {
                                    emit_piece = pending_ws_out + emit_piece;
                                    pending_ws_out.clear();
                                    any_output_emitted = true;
                                }
                            }
                            if (is_oai) {
                                if (!emit_piece.empty() && !in_thought) {
                                    std::ostringstream chunk;
                                    chunk << "data: {\"id\":\"chatcmpl-flint\",\"object\":\"chat.completion.chunk\","
                                          << "\"model\":\"gemma-4-e4b-flint\","
                                          << "\"choices\":[{\"index\":0,\"delta\":{\"content\":\""
                                          << json_escape(emit_piece) << "\"},\"finish_reason\":null}]}\n\n";
                                    if (!write_str(cli_fd, chunk.str())) break;
                                }
                            } else if (!emit_piece.empty()) {
                                double avg_tps_so_far = 0.0;
                                double step_ms_est = 0.0;
                                if (decode_steps > 0 && pure_decode_ms > 0.1) {
                                    avg_tps_so_far = (decode_steps / (pure_decode_ms / 1000.0));
                                    step_ms_est = pure_decode_ms / decode_steps;
                                }
                                std::ostringstream ev;
                                ev << "{\"type\":\"token\",\"tok_id\":" << cur_tok
                                   << ",\"pos\":" << tok_pos
                                   << ",\"channel\":\"" << (in_thought ? "thought" : "output") << "\""
                                   << ",\"text\":\"" << json_escape(emit_piece) << "\""
                                   << ",\"step_ms\":" << step_ms_est
                                   << ",\"tps\":" << sess.last_decode_tps
                                   << ",\"avg_tps\":" << avg_tps_so_far
                                   << "}";
                                if (!emit_sse(ev.str(), in_thought ? 1 : 2, emit_piece)) break;
                            }
                        }
                    }
                }
                emitted++;

                bool want_logits = (g + 1 < total_guard &&
                                    output_toks < max_tokens &&
                                    sess.current_pos + 8 < engine.cfg.max_ctx_full);
                float end_bias = 0.0f;
                int32_t bias_tok = -1;
                char last_ch = piece.empty() ? '\0' : piece.back();
                bool mid_clause = (last_ch == ':' || last_ch == ',' || last_ch == '(' ||
                                   last_ch == '[' || last_ch == '=' || last_ch == '+' ||
                                   last_ch == '-' || last_ch == '*');
                if (want_logits && !in_tool_call && in_thought && thought_toks > soft_thought_toks && !mid_clause) {
                    bias_tok = eff_channel_end_id;
                    end_bias = std::min(9.0f, (float)(thought_toks - soft_thought_toks) * bias_step);
                }

                auto t_s0 = std::chrono::high_resolution_clock::now();
                int step_produced = 1;
#ifdef FLINT_QWEN35_ENGINE
                if (from_spec_queue) {
                    // Already verified & committed to GPU KV/SSM state during forward_verify_batch
                    sess.kv_tokens.push_back(cur_tok);
                    sess.tape.push_back({cur_tok, tok_pos, slot_kind});
                    sess.current_pos = tok_pos + 1;
                    continue;
                }
                bool used_spec = false;
                if (spec_cooldown > 0) {
                    spec_cooldown--;
                } else if (want_logits && !in_tool_call && bias_tok < 0 && tok_pos > 0 &&
                    sess.current_pos + 16 < engine.cfg.max_ctx_full) {
                    int max_k = std::min(5, std::max(0, max_tokens - output_toks - 2));
                    if (in_thought) max_k = std::min(max_k, std::max(0, soft_thought_toks - thought_toks - 2));
                    int32_t spec_batch[6];
                    spec_batch[0] = cur_tok;
                    int k_draft = (max_k >= 2) ? lookup_ngram_draft(cur_tok, max_k, spec_batch + 1) : 0;
                    if (k_draft >= 2) {
                        used_spec = true;
                        spec_drafted_total += k_draft;
                        auto vr = engine.forward_verify_batch(
                            spec_batch, 1 + k_draft, tok_pos, temp, min_p, 1.05f, &sess.kv_tokens);
                        spec_accepted_total += vr.accepted;
                        step_produced = 1 + vr.accepted;
                        if (vr.accepted > 0) {
                            spec_queue.assign(spec_batch + 1, spec_batch + 1 + vr.accepted);
                            spec_q_idx = 0;
                            spec_after_tok = vr.next_tok;
                        } else {
                            spec_cooldown = 2;
                            next_tok = vr.next_tok;
                        }
                    }
                }
                if (!used_spec) {
                    next_tok = engine.forward_token(
                        cur_tok, tok_pos, want_logits, nullptr, temp, min_p, 1.05f, &sess.kv_tokens,
                        bias_tok, end_bias);
                }
#else
                next_tok = engine.forward_token(
                    cur_tok, tok_pos, want_logits, nullptr, temp, min_p, 1.05f, &sess.kv_tokens,
                    bias_tok, end_bias);
#endif
                auto t_s1 = std::chrono::high_resolution_clock::now();

                sess.kv_tokens.push_back(cur_tok);
                sess.tape.push_back({cur_tok, tok_pos, slot_kind});
                sess.current_pos = tok_pos + 1;

                if (want_logits) {
                    decode_steps += step_produced;
                    double step_ms = std::chrono::duration<double, std::milli>(t_s1 - t_s0).count();
                    pure_decode_ms += step_ms;
                    win_decode_ms += step_ms;
                    win_decode_steps += step_produced;
                    if (win_decode_steps >= 8) {
                        if (win_decode_ms > 0.1) peak_tps = std::max(peak_tps, (win_decode_steps * 1000.0) / win_decode_ms);
                        win_decode_ms = 0.0;
                        win_decode_steps = 0;
                    }
                    if (step_ms > 0.05) sess.last_decode_tps = (step_produced * 1000.0) / step_ms;

                    // Safety ceiling only: wait for sentence/line boundary before injecting <channel|>
                    bool at_boundary = (last_ch == '.' || last_ch == '\n');
                    if (in_thought && next_tok != eff_channel_end_id && !engine.tok.is_eog(next_tok) &&
                        ((thought_toks >= max_thought_toks && at_boundary) || thought_toks >= max_thought_toks + 48)) {
                        auto tf0 = std::chrono::high_resolution_clock::now();
                        next_tok = engine.forward_token(eff_channel_end_id, sess.current_pos, true, nullptr, temp, min_p, 1.05f, &sess.kv_tokens);
                        auto tf1 = std::chrono::high_resolution_clock::now();
                        sess.kv_tokens.push_back(eff_channel_end_id);
                        sess.tape.push_back({eff_channel_end_id, sess.current_pos, 1});
                        sess.current_pos += 1;
                        decode_steps++;
                        double sm = std::chrono::duration<double, std::milli>(tf1 - tf0).count();
                        pure_decode_ms += sm;
                        if (sm > 0.05) sess.last_decode_tps = 1000.0 / sm;
                        in_thought = false;
                    }
                }
            }
#ifdef FLINT_QWEN35_ENGINE
            while (spec_q_idx < spec_queue.size()) {
                int32_t dt = spec_queue[spec_q_idx++];
                sess.kv_tokens.push_back(dt);
                sess.tape.push_back({dt, sess.current_pos++, 3});
            }
#endif

            auto t_tg1 = std::chrono::high_resolution_clock::now();
            if (win_decode_steps >= 2 && win_decode_ms > 0.1) {
                peak_tps = std::max(peak_tps, (win_decode_steps * 1000.0) / win_decode_ms);
            }
            double wall_ms = std::chrono::duration<double, std::milli>(t_tg1 - t_tg0).count() + pp_ms;
            double tg_ms = (pure_decode_ms > 0.1) ? pure_decode_ms : std::chrono::duration<double, std::milli>(t_tg1 - t_tg0).count();
            double tg_tps = (decode_steps > 0) ? ((double)decode_steps / std::max(tg_ms / 1000.0, 1e-6)) : 0.0;
            if (peak_tps < tg_tps) peak_tps = tg_tps;
            sess.last_decode_tps = tg_tps;
            sess.last_prefill_tps = pp_tps;

            if (is_oai) {
                write_str(cli_fd, "data: {\"id\":\"chatcmpl-flint\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n");
                write_str(cli_fd, "data: [DONE]\n\n");
            } else {
                size_t vram_free = 0, vram_total = 0;
                cudaMemGetInfo(&vram_free, &vram_total);
                std::ostringstream done;
                done << "{\"type\":\"done\""
                     << ",\"think_level\":\"" << think_level << "\""
                     << ",\"thought_tokens\":" << total_thought_toks
                     << ",\"output_tokens\":" << output_toks
                     << ",\"prefill_tokens\":" << total_prefill_toks
                     << ",\"prefill_ms\":" << pp_ms
                     << ",\"prefill_tps\":" << pp_tps
                     << ",\"decode_steps\":" << decode_steps
                     << ",\"emitted_tokens\":" << emitted
                     << ",\"decode_ms\":" << tg_ms
                     << ",\"decode_tps\":" << tg_tps
                     << ",\"peak_tps\":" << peak_tps
#ifdef FLINT_QWEN35_ENGINE
                     << ",\"spec_drafted\":" << spec_drafted_total
                     << ",\"spec_accepted\":" << spec_accepted_total
#endif
                     << ",\"tool_ms\":" << tool_ms
                     << ",\"tool_calls\":" << tool_rounds
                     << ",\"wall_ms\":" << wall_ms
                     << ",\"ms_per_tok\":" << (decode_steps > 0 ? (tg_ms / decode_steps) : 0.0)
                     << ",\"kv_pos\":" << sess.current_pos
                     << ",\"max_ctx\":" << engine.cfg.max_ctx_full
                     << ",\"vram_free_mib\":" << (vram_free / (1024.0 * 1024.0))
                     << ",\"status\":" << build_status_json(engine, sess)
                     << "}";
                emit_sse(done.str());
            }

            ::close(cli_fd);
            continue;
        }

        send_http_response(
            cli_fd, 404, "Not Found", "application/json",
            req.method == "HEAD" ? "" : "{\"error\":\"not found\"}",
            "Clear-Site-Data: \"cache\"\r\n"
            "Cache-Control: no-store, no-cache, must-revalidate, max-age=0\r\n");
        ::close(cli_fd);
            } while (false);
        }).detach();
    }
}

} // namespace flint_srv
