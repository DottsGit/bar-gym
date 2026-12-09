// BarGymAI: High-speed synchronous TCP IPC Skirmish AI for Beyond All Reason (Recoil engine).
//
// Design:
// - Runs entirely inside Recoil's native C Skirmish AI interface (zero LuaUI dependency, zero file polling).
// - Opens one persistent localhost TCP connection (TCP_NODELAY) on EVENT_INIT.
// - On EVENT_INIT: sends static game/map/unitdef/weapondef/metal metadata ("hello") and awaits "welcome".
// - On EVENT_UPDATE (every `cadence` frames): sends the team's fog-of-war-compliant observation ("obs")
//   and blocks synchronously on recv() for the action batch ("act"). Recoil's simulation thread pauses
//   naturally with zero polling and zero CPU spin while inference runs, then dispatches orders immediately
//   on the exact same simulation frame.
// - On EVENT_UNIT_DAMAGED / EVENT_ENEMY_DAMAGED / EVENT_UNIT_DESTROYED / EVENT_ENEMY_DESTROYED:
//   records damage events and cumulative team combat statistics natively.
// - On EVENT_RELEASE: sends a "done" notification with Recoil's release reason (1=game ended, 2=team died)
//   so the Python Gymnasium environment terminates immediately without waiting on timeouts.

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

#include "ExternalAI/Interface/AISCommands.h"
#include "ExternalAI/Interface/AISEvents.h"
#include "ExternalAI/Interface/SSkirmishAICallback.h"
#include "ExternalAI/Interface/aidefines.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

#ifdef _WIN32
using SocketHandle = SOCKET;
constexpr SocketHandle INVALID_SOCK = INVALID_SOCKET;
inline void close_socket(SocketHandle s) {
    if (s != INVALID_SOCK) ::closesocket(s);
}
struct WsaGuard {
    bool ok = false;
    WsaGuard() {
        WSADATA wsa{};
        ok = (::WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
    }
    ~WsaGuard() {
        if (ok) ::WSACleanup();
    }
};
void ensure_sockets_init() {
    static WsaGuard guard;
    (void)guard;
}
#else
using SocketHandle = int;
constexpr SocketHandle INVALID_SOCK = -1;
inline void close_socket(SocketHandle s) {
    if (s != INVALID_SOCK) ::close(s);
}
void ensure_sockets_init() {}
#endif

constexpr int MAX_UNITS = 32768;
constexpr int MAX_DEFS = 4096;
constexpr int MAX_DAMAGE_EVENTS = 200;
constexpr int MAX_FEEDBACK = 256;
constexpr uint32_t MAX_PACKET_BYTES = 32u * 1024u * 1024u;

// --------------------------------------------------------------------------- Minimal JSON writer

class JsonWriter {
public:
    explicit JsonWriter(size_t reserve_bytes = 4096) { buf_.reserve(reserve_bytes); }

    const std::string& str() const { return buf_; }
    std::string take() { return std::move(buf_); }

    void raw(char c) { buf_.push_back(c); }
    void raw(const char* s) { buf_.append(s); }

    void key(const char* k, bool comma = false) {
        if (comma) buf_.push_back(',');
        str_val(k);
        buf_.push_back(':');
    }

    void str_val(const char* s) {
        buf_.push_back('"');
        if (s) {
            for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
                unsigned char c = *p;
                switch (c) {
                    case '"': buf_.append("\\\""); break;
                    case '\\': buf_.append("\\\\"); break;
                    case '\b': buf_.append("\\b"); break;
                    case '\f': buf_.append("\\f"); break;
                    case '\n': buf_.append("\\n"); break;
                    case '\r': buf_.append("\\r"); break;
                    case '\t': buf_.append("\\t"); break;
                    default:
                        if (c < 0x20) {
                            char tmp[8];
                            std::snprintf(tmp, sizeof(tmp), "\\u%04x", static_cast<unsigned int>(c));
                            buf_.append(tmp);
                        } else {
                            buf_.push_back(static_cast<char>(c));
                        }
                        break;
                }
            }
        }
        buf_.push_back('"');
    }

    void str_val(const std::string& s) { str_val(s.c_str()); }

    void bool_val(bool v) { buf_.append(v ? "true" : "false"); }

    void int_val(long long v) {
        char tmp[32];
        int n = std::snprintf(tmp, sizeof(tmp), "%lld", v);
        if (n > 0) buf_.append(tmp, static_cast<size_t>(n));
    }

    void float_val(double v) {
        if (!std::isfinite(v)) {
            buf_.append("0");
            return;
        }
        // Emit integers without trailing decimals when exact and small
        if (v == 0.0) {
            buf_.push_back('0');
            return;
        }
        char tmp[48];
        int n = std::snprintf(tmp, sizeof(tmp), "%.7g", v);
        if (n > 0) buf_.append(tmp, static_cast<size_t>(n));
    }

private:
    std::string buf_;
};

// --------------------------------------------------------------------------- Minimal JSON parser

struct JsonValue {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool b = false;
    double num = 0.0;
    std::string s;
    std::vector<JsonValue> arr;
    std::map<std::string, JsonValue> obj;

    const JsonValue* get(const std::string& k) const {
        if (type != Object) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }

    std::string as_str(const std::string& def = "") const { return type == String ? s : def; }
    double as_num(double def = 0.0) const { return type == Number ? num : def; }
    int as_int(int def = 0) const { return type == Number ? static_cast<int>(std::llround(num)) : def; }
    bool as_bool(bool def = false) const {
        if (type == Bool) return b;
        if (type == Number) return num != 0.0;
        return def;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src), i_(0) {}

    bool parse(JsonValue& out) {
        skip_ws();
        if (!parse_value(out)) return false;
        skip_ws();
        return i_ == s_.size();
    }

private:
    void skip_ws() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\r' || s_[i_] == '\n')) ++i_;
    }

    bool parse_value(JsonValue& out) {
        skip_ws();
        if (i_ >= s_.size()) return false;
        char c = s_[i_];
        if (c == '{') return parse_object(out);
        if (c == '[') return parse_array(out);
        if (c == '"') {
            out.type = JsonValue::String;
            return parse_string(out.s);
        }
        if (c == 't' && s_.compare(i_, 4, "true") == 0) {
            out.type = JsonValue::Bool;
            out.b = true;
            i_ += 4;
            return true;
        }
        if (c == 'f' && s_.compare(i_, 5, "false") == 0) {
            out.type = JsonValue::Bool;
            out.b = false;
            i_ += 5;
            return true;
        }
        if (c == 'n' && s_.compare(i_, 4, "null") == 0) {
            out.type = JsonValue::Null;
            i_ += 4;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out);
        return false;
    }

    bool parse_string(std::string& out) {
        if (i_ >= s_.size() || s_[i_] != '"') return false;
        ++i_;
        out.clear();
        while (i_ < s_.size()) {
            char c = s_[i_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i_ >= s_.size()) return false;
                char e = s_[i_++];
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
                        if (i_ + 4 > s_.size()) return false;
                        unsigned int code = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s_[i_++];
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= static_cast<unsigned int>(h - '0');
                            else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned int>(10 + h - 'a');
                            else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned int>(10 + h - 'A');
                            else return false;
                        }
                        if (code < 0x80) out.push_back(static_cast<char>(code));
                        else if (code < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (code >> 6)));
                            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (code >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        }
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_number(JsonValue& out) {
        const char* start = s_.c_str() + i_;
        char* end = nullptr;
        double v = std::strtod(start, &end);
        if (end == start || !std::isfinite(v)) return false;
        out.type = JsonValue::Number;
        out.num = v;
        i_ = static_cast<size_t>(end - s_.c_str());
        return true;
    }

    bool parse_array(JsonValue& out) {
        ++i_;  // '['
        out.type = JsonValue::Array;
        out.arr.clear();
        skip_ws();
        if (i_ < s_.size() && s_[i_] == ']') {
            ++i_;
            return true;
        }
        while (i_ < s_.size()) {
            JsonValue elem;
            if (!parse_value(elem)) return false;
            out.arr.push_back(std::move(elem));
            skip_ws();
            if (i_ >= s_.size()) return false;
            if (s_[i_] == ']') {
                ++i_;
                return true;
            }
            if (s_[i_] != ',') return false;
            ++i_;
        }
        return false;
    }

    bool parse_object(JsonValue& out) {
        ++i_;  // '{'
        out.type = JsonValue::Object;
        out.obj.clear();
        skip_ws();
        if (i_ < s_.size() && s_[i_] == '}') {
            ++i_;
            return true;
        }
        while (i_ < s_.size()) {
            skip_ws();
            std::string k;
            if (!parse_string(k)) return false;
            skip_ws();
            if (i_ >= s_.size() || s_[i_] != ':') return false;
            ++i_;
            JsonValue v;
            if (!parse_value(v)) return false;
            out.obj[std::move(k)] = std::move(v);
            skip_ws();
            if (i_ >= s_.size()) return false;
            if (s_[i_] == '}') {
                ++i_;
                return true;
            }
            if (s_[i_] != ',') return false;
            ++i_;
        }
        return false;
    }

    const std::string& s_;
    size_t i_;
};

// --------------------------------------------------------------------------- TCP Framing

bool send_all(SocketHandle sock, const void* data, size_t len) {
    const char* p = static_cast<const char*>(data);
    size_t sent_total = 0;
    while (sent_total < len) {
#ifdef _WIN32
        int n = ::send(sock, p + sent_total, static_cast<int>(len - sent_total), 0);
#else
        ssize_t n = ::send(sock, p + sent_total, len - sent_total, MSG_NOSIGNAL);
#endif
        if (n <= 0) return false;
        sent_total += static_cast<size_t>(n);
    }
    return true;
}

bool recv_all(SocketHandle sock, void* data, size_t len) {
    char* p = static_cast<char*>(data);
    size_t got_total = 0;
    while (got_total < len) {
#ifdef _WIN32
        int n = ::recv(sock, p + got_total, static_cast<int>(len - got_total), 0);
#else
        ssize_t n = ::recv(sock, p + got_total, len - got_total, 0);
#endif
        if (n <= 0) return false;
        got_total += static_cast<size_t>(n);
    }
    return true;
}

bool send_packet(SocketHandle sock, const std::string& payload) {
    if (sock == INVALID_SOCK || payload.size() > MAX_PACKET_BYTES) return false;
    uint32_t len_be = htonl(static_cast<uint32_t>(payload.size()));
    return send_all(sock, &len_be, 4) && (payload.empty() || send_all(sock, payload.data(), payload.size()));
}

bool recv_packet(SocketHandle sock, std::string& out) {
    if (sock == INVALID_SOCK) return false;
    uint32_t len_be = 0;
    if (!recv_all(sock, &len_be, 4)) return false;
    uint32_t len = ntohl(len_be);
    if (len > MAX_PACKET_BYTES) return false;
    out.resize(len);
    if (len == 0) return true;
    return recv_all(sock, &out[0], len);
}

SocketHandle connect_tcp(const std::string& host, int port, int timeout_ms) {
    ensure_sockets_init();
    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;

    struct addrinfo* res = nullptr;
    std::string port_s = std::to_string(port);
    if (::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) {
        return INVALID_SOCK;
    }

    SocketHandle sock = INVALID_SOCK;
    for (struct addrinfo* p = res; p; p = p->ai_next) {
        sock = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (sock == INVALID_SOCK) continue;
        int flag = 1;
        ::setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&flag), sizeof(flag));
#ifdef _WIN32
        DWORD tv = static_cast<DWORD>(std::max(1000, timeout_ms));
        ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
        ::setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
#else
        struct timeval tv{};
        tv.tv_sec = std::max(1, timeout_ms / 1000);
        tv.tv_usec = (timeout_ms % 1000) * 1000;
        ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
        if (::connect(sock, p->ai_addr, static_cast<int>(p->ai_addrlen)) == 0) {
            break;
        }
        close_socket(sock);
        sock = INVALID_SOCK;
    }
    ::freeaddrinfo(res);
    return sock;
}

// --------------------------------------------------------------------------- AI State

struct DefMeta {
    bool is_factory = false;
    bool is_building = false;
    float extracts_metal = 0.0f;
};

struct DamageEvent {
    int unit = -1;
    int def = 0;
    float damage = 0.0f;
    float x = 0.0f, z = 0.0f;
    int para = 0;
    int weapon = -1;
    int frame = 0;
    bool has_vel = false;
    float vx = 0.0f, vy = 0.0f, vz = 0.0f;
    bool has_attacker = false;
    float ax = 0.0f, az = 0.0f;
};

struct FeedbackItem {
    std::string id;
    std::string status;
    std::string reason;
    int frame = 0;
    bool has_site = false;
    float sx = 0.0f, sz = 0.0f;
};

struct TeamMeta {
    int team = 0;
    int ally = 0;
    std::string faction;
    float x = -1.0f;
    float z = -1.0f;
};

struct GymBot {
    const SSkirmishAICallback* cb = nullptr;
    SocketHandle sock = INVALID_SOCK;
    int team = 0;
    int ally = 0;
    int metal_res = -1;
    int energy_res = -1;
    int cadence = 15;
    int timeout_ms = 60000;
    bool include_defs = true;
    bool factory_rally_compat = true;
    bool connected = false;
    bool closing = false;
    bool awaiting_reply = false;
    int seq = 0;
    int last_obs_frame = -1;
    int dispatched = 0;
    int acknowledged = 0;

    // Cumulative stats (matches LuaUI GetTeamStatsHistory fields)
    double dmg_dealt = 0.0;
    double dmg_received = 0.0;
    int units_killed = 0;
    int units_died = 0;

    std::string map_name;
    int map_w = 0;
    int map_h = 0;

    std::unordered_map<int, DefMeta> def_meta;
    std::unordered_map<int, int> expected;
    std::unordered_map<int, int> headings;
    std::vector<TeamMeta> teams;
    std::vector<DamageEvent> damage_events;
    std::vector<FeedbackItem> feedback;
    std::vector<std::string> lua_messages;
    std::vector<JsonValue> pending_orders;
    std::vector<std::string> pending_lua_rules;
    std::set<int> enemy_ai_seen;
    std::set<int> eliminated_teams;
    bool game_over = false;
};

std::map<int, GymBot> bots;

std::string get_option(const SSkirmishAICallback* cb, int id, const char* key, const char* def = "") {
    const char* v = cb->SkirmishAI_OptionValues_getValueByKey(id, key);
    return (v && *v) ? std::string(v) : std::string(def);
}

bool parse_bool_opt(const std::string& v, bool def) {
    if (v.empty()) return def;
    std::string low = v;
    std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (low == "1" || low == "true" || low == "yes" || low == "on") return true;
    if (low == "0" || low == "false" || low == "no" || low == "off") return false;
    return def;
}

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

// Parse StartPosX / StartPosZ for each [TEAMk] from Game_getSetupScript()
void parse_setup_teams(GymBot& b, int id) {
    const auto* cb = b.cb;
    b.teams.clear();
    const char* raw_script = cb->Game_getSetupScript(id);
    std::string script = raw_script ? raw_script : "";

    std::map<int, std::pair<float, float>> start_pos;
    std::set<int> scripted_teams;
    {
        std::string low = to_lower(script);
        size_t pos = 0;
        while ((pos = low.find("[team", pos)) != std::string::npos) {
            size_t close_br = low.find(']', pos + 5);
            if (close_br == std::string::npos) break;
            std::string num_s = low.substr(pos + 5, close_br - (pos + 5));
            bool all_digits = !num_s.empty() && std::all_of(num_s.begin(), num_s.end(), ::isdigit);
            if (all_digits) {
                int tid = std::stoi(num_s);
                size_t brace_open = low.find('{', close_br);
                size_t brace_close = (brace_open != std::string::npos) ? low.find('}', brace_open) : std::string::npos;
                if (brace_open != std::string::npos && brace_close != std::string::npos) {
                    scripted_teams.insert(tid);
                    std::string body = low.substr(brace_open + 1, brace_close - brace_open - 1);
                    auto find_num = [&](const char* field) -> float {
                        size_t fp = body.find(field);
                        if (fp == std::string::npos) return -1.0f;
                        size_t eq = body.find('=', fp);
                        if (eq == std::string::npos) return -1.0f;
                        return std::strtof(body.c_str() + eq + 1, nullptr);
                    };
                    float sx = find_num("startposx");
                    float sz = find_num("startposz");
                    if (sx >= 0.0f && sz >= 0.0f) start_pos[tid] = {sx, sz};
                    pos = brace_close + 1;
                    continue;
                }
            }
            pos = close_br + 1;
        }
    }

    const int n_teams = cb->Game_getTeams(id);
    for (int t = 0; t < n_teams; ++t) {
        // Exclude Gaia team when setup script lists teams explicitly
        if (!scripted_teams.empty() && !scripted_teams.count(t)) continue;
        const char* side = cb->Game_getTeamSide(id, t);
        TeamMeta tm;
        tm.team = t;
        tm.ally = cb->Game_getTeamAllyTeam(id, t);
        tm.faction = to_lower(side ? side : "");
        auto it = start_pos.find(t);
        if (it != start_pos.end()) {
            tm.x = it->second.first;
            tm.z = it->second.second;
        } else if (t == b.team) {
            float sp[3] = {-1.0f, 0.0f, -1.0f};
            cb->Map_getStartPos(id, sp);
            if (sp[0] > 0.0f || sp[2] > 0.0f) {
                tm.x = sp[0];
                tm.z = sp[2];
            }
        }
        b.teams.push_back(std::move(tm));
    }
}

void write_players_json(const GymBot& b, JsonWriter& w) {
    w.raw('[');
    for (size_t i = 0; i < b.teams.size(); ++i) {
        if (i > 0) w.raw(',');
        const auto& tm = b.teams[i];
        w.raw('{');
        w.key("team"); w.int_val(tm.team);
        w.key("ally", true); w.int_val(tm.ally);
        w.key("faction", true); w.str_val(tm.faction);
        w.key("x", true); w.float_val(tm.x);
        w.key("z", true); w.float_val(tm.z);
        w.key("dead", true); w.bool_val(false);
        w.raw('}');
    }
    w.raw(']');
}

// Build static map/defs/weapons/metal info (exact schema parity with policy_player.lua:writeMap)
void write_map_info_json(GymBot& b, int id, JsonWriter& w) {
    const auto* cb = b.cb;
    b.map_name = cb->Map_getName(id) ? cb->Map_getName(id) : "";
    b.map_w = cb->Map_getWidth(id) * 8;
    b.map_h = cb->Map_getHeight(id) * 8;

    const char* mod_short = cb->Mod_getShortName(id);
    const char* mod_human = cb->Mod_getHumanName(id);
    const char* mod_ver = cb->Mod_getVersion(id);
    std::string game_ver = mod_ver ? mod_ver : "";
    std::string game_name = (mod_human && *mod_human) ? std::string(mod_human) : (mod_short ? std::string(mod_short) : "");
    if (!game_ver.empty() && game_name.size() > game_ver.size() + 1 &&
        game_name.compare(game_name.size() - game_ver.size(), game_ver.size(), game_ver) == 0 &&
        game_name[game_name.size() - game_ver.size() - 1] == ' ') {
        game_name.resize(game_name.size() - game_ver.size() - 1);
    }

    w.raw('{');
    w.key("map"); w.str_val(b.map_name);
    w.key("map_size", true); w.raw('['); w.int_val(b.map_w); w.raw(','); w.int_val(b.map_h); w.raw(']');
    w.key("game", true); w.str_val(game_name);
    w.key("game_version", true); w.str_val(game_ver);
    w.key("gravity", true); w.float_val(cb->Map_getGravity(id));
    w.key("wind_min", true); w.float_val(cb->Map_getMinWind(id));
    w.key("wind_max", true); w.float_val(cb->Map_getMaxWind(id));
    w.key("tidal", true); w.float_val(cb->Map_getTidalStrength(id));
    w.key("unit_stats_schema", true); w.int_val(1);

    // Pre-cache weapon defs for unit DPS/range aggregation and weapons dict
    const int n_weapons = cb->getWeaponDefs(id);
    struct WeaponSummary {
        std::string name;
        std::string type;
        float range = 0.0f;
        float reload = 0.0f;
        float speed = 0.0f;
        float damage = 0.0f;
        int salvo = 1;
        int projectiles = 1;
        int high = 0;
    };
    std::unordered_map<int, WeaponSummary> weapons;
    std::vector<float> dmg_types(64, 0.0f);
    for (int wid = 0; wid < n_weapons; ++wid) {
        const char* wname = cb->WeaponDef_getName(id, wid);
        if (!wname || !*wname) continue;
        WeaponSummary ws;
        ws.name = wname;
        const char* wtype = cb->WeaponDef_getType(id, wid);
        ws.type = wtype ? wtype : "";
        ws.range = cb->WeaponDef_getRange(id, wid);
        ws.reload = cb->WeaponDef_getReload(id, wid);
        ws.speed = cb->WeaponDef_getProjectileSpeed(id, wid);
        ws.salvo = std::max(1, cb->WeaponDef_getSalvoSize(id, wid));
        ws.projectiles = std::max(1, cb->WeaponDef_getProjectilesPerShot(id, wid));
        ws.high = cb->WeaponDef_getHighTrajectory(id, wid);
        int nd = cb->WeaponDef_Damage_getTypes(id, wid, dmg_types.data(), static_cast<int>(dmg_types.size()));
        ws.damage = (nd > 0) ? dmg_types[0] : 0.0f;
        weapons[wid] = std::move(ws);
    }

    // UnitDefs
    std::vector<int> def_ids(MAX_DEFS);
    int n_defs = cb->getUnitDefs(id, def_ids.data(), MAX_DEFS);
    if (n_defs < 0) n_defs = 0;
    if (n_defs > MAX_DEFS) n_defs = MAX_DEFS;

    std::vector<int> build_opts(256);
    std::vector<const char*> cp_keys(256), cp_vals(256);

    w.key("defs", true);
    w.raw('{');
    bool first_def = true;
    for (int i = 0; i < n_defs; ++i) {
        int d = def_ids[i];
        const char* uname = cb->UnitDef_getName(id, d);
        if (!uname || !*uname) continue;

        int n_bo = cb->UnitDef_getBuildOptions(id, d, build_opts.data(), static_cast<int>(build_opts.size()));
        if (n_bo < 0) n_bo = 0;
        if (n_bo > static_cast<int>(build_opts.size())) n_bo = static_cast<int>(build_opts.size());

        const bool is_builder = cb->UnitDef_isBuilder(id, d);
        const bool can_fly = cb->UnitDef_isAbleToFly(id, d);
        const float speed = cb->UnitDef_getSpeed(id, d);
        const bool able_to_move = cb->UnitDef_isAbleToMove(id, d);
        const bool is_building = !able_to_move || (speed <= 0.0f && !can_fly);
        const bool is_factory = is_building && is_builder && n_bo > 0;
        const float extracts_metal = (b.metal_res >= 0) ? cb->UnitDef_getExtractsResource(id, d, b.metal_res) : 0.0f;

        b.def_meta[d] = DefMeta{is_factory, is_building, extracts_metal};

        if (!b.include_defs) continue;

        // Weapon mount aggregation
        const int n_mounts = cb->UnitDef_getWeaponMounts(id, d);
        float max_range = 0.0f, max_reload = 0.0f, dps = 0.0f;
        for (int m = 0; m < n_mounts; ++m) {
            int wid = cb->UnitDef_WeaponMount_getWeaponDef(id, d, m);
            auto wit = weapons.find(wid);
            if (wit != weapons.end()) {
                const auto& ws = wit->second;
                max_range = std::max(max_range, ws.range);
                max_reload = std::max(max_reload, ws.reload);
                if (ws.reload > 0.0f) {
                    dps += ws.damage * static_cast<float>(ws.salvo) * static_cast<float>(ws.projectiles) / ws.reload;
                }
            }
        }

        // CustomParams: techlevel (may be fractional, e.g. 1.5 for hovercraft/amphibious platforms)
        double tech_level = 1.0;
        int n_cp = cb->UnitDef_getCustomParams(id, d, cp_keys.data(), cp_vals.data());
        for (int c = 0; c < n_cp && c < static_cast<int>(cp_keys.size()); ++c) {
            if (cp_keys[c] && cp_vals[c] && std::strcmp(cp_keys[c], "techlevel") == 0) {
                double parsed = std::atof(cp_vals[c]);
                if (parsed > 0.0 && std::isfinite(parsed)) tech_level = parsed;
                break;
            }
        }

        if (!first_def) w.raw(',');
        first_def = false;
        std::string did_key = std::to_string(d);
        w.key(did_key.c_str());
        w.raw('{');
        w.key("name"); w.str_val(uname);
        w.key("buildOptions", true); w.raw('[');
        for (int k = 0; k < n_bo; ++k) {
            if (k > 0) w.raw(',');
            w.int_val(build_opts[k]);
        }
        w.raw(']');
        w.key("isFactory", true); w.bool_val(is_factory);
        w.key("isBuilding", true); w.bool_val(is_building);
        w.key("metalCost", true); w.float_val(b.metal_res >= 0 ? cb->UnitDef_getCost(id, d, b.metal_res) : 0.0f);
        w.key("energyCost", true); w.float_val(b.energy_res >= 0 ? cb->UnitDef_getCost(id, d, b.energy_res) : 0.0f);
        w.key("weapons", true); w.bool_val(n_mounts > 0);
        w.key("speed", true); w.float_val(speed);
        w.key("health", true); w.float_val(cb->UnitDef_getHealth(id, d));
        w.key("buildTime", true); w.float_val(cb->UnitDef_getBuildTime(id, d));
        w.key("buildSpeed", true); w.float_val(cb->UnitDef_getBuildSpeed(id, d));
        w.key("buildDistance", true); w.float_val(cb->UnitDef_getBuildDistance(id, d));
        w.key("extractsMetal", true); w.float_val(extracts_metal);
        w.key("energyMake", true); w.float_val(b.energy_res >= 0 ? cb->UnitDef_getResourceMake(id, d, b.energy_res) : 0.0f);
        w.key("windGenerator", true); w.float_val(b.energy_res >= 0 ? cb->UnitDef_getWindResourceGenerator(id, d, b.energy_res) : 0.0f);
        w.key("tidalGenerator", true); w.float_val(b.energy_res >= 0 ? cb->UnitDef_getTidalResourceGenerator(id, d, b.energy_res) : 0.0f);
        w.key("radarRadius", true); w.int_val(cb->UnitDef_getRadarRadius(id, d));
        w.key("sonarRadius", true); w.int_val(cb->UnitDef_getSonarRadius(id, d));
        w.key("sightDistance", true); w.float_val(cb->UnitDef_getLosRadius(id, d));
        w.key("canFly", true); w.bool_val(can_fly);
        w.key("canSubmerge", true); w.bool_val(cb->UnitDef_isAbleToSubmerge(id, d));
        w.key("floatOnWater", true); w.bool_val(cb->UnitDef_isFloater(id, d));
        w.key("isBuilder", true); w.bool_val(is_builder);
        w.key("weaponRange", true); w.float_val(max_range);
        w.key("nominalDps", true); w.float_val(dps);
        w.key("weaponReload", true); w.float_val(max_reload);
        w.key("xsize", true); w.int_val(cb->UnitDef_getXSize(id, d));
        w.key("zsize", true); w.int_val(cb->UnitDef_getZSize(id, d));
        w.key("techLevel", true); w.float_val(tech_level);
        w.raw('}');
    }
    w.raw('}');

    // Metal map (16x16 elmo grid, matches Spring.GetMetalAmount(x, z) = raw * metalScale)
    w.key("metal", true);
    w.raw('[');
    if (b.include_defs && b.metal_res >= 0) {
        const int mw = cb->Map_getWidth(id) / 2;
        const int mh = cb->Map_getHeight(id) / 2;
        const float metal_scale = cb->Map_getMaxResource(id, b.metal_res);
        const float scale = (metal_scale > 0.0f && std::isfinite(metal_scale)) ? metal_scale : 1.0f;
        if (mw > 0 && mh > 0) {
            std::vector<short> raw_metal(static_cast<size_t>(mw) * static_cast<size_t>(mh), 0);
            int got = cb->Map_getResourceMapRaw(id, b.metal_res, raw_metal.data(), static_cast<int>(raw_metal.size()));
            bool first_m = true;
            for (int z = 0; z < mh; ++z) {
                for (int x = 0; x < mw; ++x) {
                    int idx = z * mw + x;
                    if (idx < got && raw_metal[idx] > 0) {
                        if (!first_m) w.raw(',');
                        first_m = false;
                        w.raw('['); w.int_val(x); w.raw(','); w.int_val(z); w.raw(','); w.float_val(raw_metal[idx] * scale); w.raw(']');
                    }
                }
            }
        }
    }
    w.raw(']');

    // Weapons dict
    w.key("weapons", true);
    w.raw('{');
    if (b.include_defs) {
        bool first_w = true;
        for (const auto& kv : weapons) {
            if (!first_w) w.raw(',');
            first_w = false;
            std::string wk = std::to_string(kv.first);
            const auto& ws = kv.second;
            w.key(wk.c_str());
            w.raw('{');
            w.key("name"); w.str_val(ws.name);
            w.key("range", true); w.float_val(ws.range);
            w.key("type", true); w.str_val(ws.type);
            w.key("high", true); w.int_val(ws.high);
            w.key("speed", true); w.float_val(ws.speed);
            w.key("damage", true); w.float_val(ws.damage);
            w.key("reload", true); w.float_val(ws.reload);
            w.raw('}');
        }
    }
    w.raw('}');

    // Downsampled terrain elevation grid (48 x 32) for visualization / terrain awareness
    if (b.include_defs && b.map_w > 0 && b.map_h > 0) {
        constexpr int GW = 48, GH = 32;
        w.key("elevation", true);
        w.raw('{');
        w.key("w"); w.int_val(GW);
        w.key("h", true); w.int_val(GH);
        w.key("min", true); w.float_val(cb->Map_getMinHeight(id));
        w.key("max", true); w.float_val(cb->Map_getMaxHeight(id));
        w.key("data", true); w.raw('[');
        for (int gz = 0; gz < GH; ++gz) {
            float wz = (static_cast<float>(gz) + 0.5f) * static_cast<float>(b.map_h) / static_cast<float>(GH);
            for (int gx = 0; gx < GW; ++gx) {
                if (gz > 0 || gx > 0) w.raw(',');
                float wx = (static_cast<float>(gx) + 0.5f) * static_cast<float>(b.map_w) / static_cast<float>(GW);
                w.int_val(static_cast<long long>(std::llround(cb->Map_getElevationAt(id, wx, wz))));
            }
        }
        w.raw("]}");
    }

    w.raw('}');
}

bool supports(const SSkirmishAICallback* cb, int id, int unit, int command) {
    const int n = cb->Unit_getSupportedCommands(id, unit);
    for (int i = 0; i < n; ++i) {
        if (cb->Unit_SupportedCommand_getId(id, unit, i) == command) return true;
    }
    return false;
}

int estimate_heading(GymBot& b, int id, int unit, const float* vel) {
    if (vel[0] * vel[0] + vel[2] * vel[2] > 0.0025f) {
        const double h = std::atan2(vel[0], vel[2]) * 32768.0 / 3.14159265358979323846;
        b.headings[unit] = static_cast<int>(std::lround(std::fmax(-32768.0, std::fmin(32767.0, h))));
    }
    const auto it = b.headings.find(unit);
    if (it != b.headings.end()) return it->second;
    const int facing = b.cb->Unit_getBuildingFacing(id, unit);
    return facing == 2 ? -32768 : facing == 3 ? -16384 : facing * 16384;
}

void write_unit_json(GymBot& b, int id, JsonWriter& w, int unit, int rel, int los, std::set<int>* own, bool& first_unit) {
    const auto* cb = b.cb;
    float pos[3] = {0.0f, 0.0f, 0.0f};
    float vel[3] = {0.0f, 0.0f, 0.0f};
    cb->Unit_getPos(id, unit, pos);
    const bool known = rel <= 2;
    if (known) cb->Unit_getVel(id, unit, vel);
    int def = cb->Unit_getDef(id, unit);
    if (def < 0) def = 0;

    float hp = -1.0f, maxhp = -1.0f, para = 0.0f, build = 0.0f;
    if (known) {
        hp = cb->Unit_getHealth(id, unit);
        maxhp = cb->Unit_getMaxHealth(id, unit);
        para = std::fmax(0.0f, cb->Unit_getParalyzeDamage(id, unit));
        build = std::fmax(0.0f, cb->Unit_getBuildProgress(id, unit));
    }

    int command = 0, queued = 0;
    float params[16] = {0.0f, 0.0f, 0.0f};
    if (rel == 0) {
        own->insert(unit);
        queued = cb->Unit_getCurrentCommands(id, unit);
        if (queued > 0) {
            command = cb->Unit_CurrentCommand_getId(id, unit, 0);
            cb->Unit_CurrentCommand_getParams(id, unit, 0, params, 16);
        }
        const auto it = b.expected.find(unit);
        if (it != b.expected.end() && queued > 0 && command == it->second) {
            b.acknowledged++;
            b.expected.erase(it);
        }
        // Factory rally compatibility with LuaUI (policy_player.lua:206-212):
        // LuaUI reports a factory's rally command head (0 when no rally set) while qlen is the production queue length.
        if (b.factory_rally_compat) {
            auto dit = b.def_meta.find(def);
            if (dit != b.def_meta.end() && dit->second.is_factory && command < 0) {
                command = 0;
                params[0] = params[1] = params[2] = 0.0f;
            }
        }
    }

    if (!first_unit) w.raw(',');
    first_unit = false;
    w.raw('{');
    w.key("id"); w.int_val(unit);
    w.key("def", true); w.int_val(def);
    w.key("team", true); w.int_val(cb->Unit_getTeam(id, unit));
    w.key("x", true); w.float_val(pos[0]);
    w.key("y", true); w.float_val(pos[1]);
    w.key("z", true); w.float_val(pos[2]);
    w.key("rel", true); w.int_val(rel);
    w.key("los", true); w.int_val(los);
    w.key("heading", true); w.int_val(known ? estimate_heading(b, id, unit, vel) : 0);
    w.key("vx", true); w.float_val(vel[0]);
    w.key("vz", true); w.float_val(vel[2]);
    w.key("hp", true); w.float_val(hp);
    w.key("maxhp", true); w.float_val(maxhp);
    w.key("para", true); w.float_val(para);
    w.key("build", true); w.float_val(build);
    w.key("cmd", true); w.int_val(command);
    w.key("p1", true); w.float_val(params[0]);
    w.key("p2", true); w.float_val(params[1]);
    w.key("p3", true); w.float_val(params[2]);
    w.key("qlen", true); w.int_val(queued);
    w.key("commands", true); w.raw('[');
    if (rel == 0) {
        const int n = cb->Unit_getSupportedCommands(id, unit);
        for (int i = 0; i < n; ++i) {
            if (i > 0) w.raw(',');
            w.int_val(cb->Unit_SupportedCommand_getId(id, unit, i));
        }
    }
    w.raw(']');
    w.raw('}');
}

void push_feedback(GymBot& b, const std::string& oid, const char* status, const char* reason, int frame, const float* site) {
    if (b.feedback.size() >= MAX_FEEDBACK) return;
    FeedbackItem f;
    f.id = oid;
    f.status = status;
    f.reason = reason;
    f.frame = frame;
    if (site) {
        f.has_site = true;
        f.sx = site[0];
        f.sz = site[2];
    }
    b.feedback.push_back(std::move(f));
}

void execute_order(GymBot& b, int id, int frame, const JsonValue& obj) {
    const auto* cb = b.cb;
    const auto* v_cmd = obj.get("command");
    const auto* v_units = obj.get("units");
    if (!v_cmd || v_cmd->type != JsonValue::Number || !v_units || v_units->type != JsonValue::Array) return;

    const int orig_command = v_cmd->as_int(0);
    const std::string oid = obj.get("id") ? obj.get("id")->as_str("-") : "-";
    const std::string mode = obj.get("mode") ? obj.get("mode")->as_str("none") : "none";
    std::string placement = obj.get("placement") ? obj.get("placement")->as_str("auto") : "auto";
    const int orig_options = obj.get("options") ? obj.get("options")->as_int(0) : 0;
    const int repeat = std::max(1, std::min(100, obj.get("repeat") ? obj.get("repeat")->as_int(1) : 1));

    if (v_units->arr.empty() || v_units->arr.size() > 1024) {
        push_feedback(b, oid, "rejected", "invalid_units", frame, nullptr);
        return;
    }

    std::vector<int> units;
    units.reserve(v_units->arr.size());
    for (const auto& u : v_units->arr) {
        if (u.type == JsonValue::Number) units.push_back(u.as_int(-1));
    }

    std::vector<float> orig_params;
    if (const auto* v_params = obj.get("params"); v_params && v_params->type == JsonValue::Array) {
        if (v_params->arr.size() > 16) {
            push_feedback(b, oid, "rejected", "invalid_params", frame, nullptr);
            return;
        }
        orig_params.reserve(v_params->arr.size());
        for (const auto& p : v_params->arr) {
            float fv = static_cast<float>(p.as_num(0.0));
            if (!std::isfinite(fv)) {
                push_feedback(b, oid, "rejected", "invalid_params", frame, nullptr);
                return;
            }
            orig_params.push_back(fv);
        }
    } else if (mode == "point") {
        if (const auto* v_pt = obj.get("point"); v_pt && v_pt->type == JsonValue::Array && v_pt->arr.size() >= 2) {
            float x = static_cast<float>(v_pt->arr[0].as_num(0.0));
            float z = static_cast<float>(v_pt->arr[1].as_num(0.0));
            if (std::isfinite(x) && std::isfinite(z)) {
                orig_params = {x, 0.0f, z};
            }
        }
    } else if (mode == "unit") {
        if (const auto* v_t = obj.get("target"); v_t && v_t->type == JsonValue::Number) {
            orig_params = {static_cast<float>(v_t->as_int(-1))};
        }
    }

    // Resolve placement mode for negative (build) commands
    if (orig_command < 0 && mode == "point") {
        if (placement.empty() || placement == "auto") {
            auto dit = b.def_meta.find(-orig_command);
            if (dit != b.def_meta.end()) {
                placement = (dit->second.extracts_metal > 0.0f) ? "exact" : (dit->second.is_factory ? "near3" : "near0");
            } else {
                placement = "near0";
            }
        }
    } else if (placement == "auto") {
        placement = "none";
    }

    constexpr int INSERT_AFTER = 1;
    constexpr int CMD_INSERT = 1;

    const bool factory_prod = (orig_command < 0 && placement == "none");
    const bool ok_opts = (orig_options == 0 || orig_options == 32 || orig_options == INSERT_AFTER ||
                          (factory_prod && (orig_options == 16 || orig_options == 48 || orig_options == 128 || orig_options == 160)));
    if (!ok_opts) {
        push_feedback(b, oid, "rejected", "unsupported_options", frame, nullptr);
        return;
    }

    std::vector<int> valid;
    valid.reserve(units.size());
    for (int u : units) {
        if (cb->Unit_getTeam(id, u) == b.team && supports(cb, id, u, orig_command)) valid.push_back(u);
    }
    if (valid.empty()) {
        push_feedback(b, oid, "rejected", "invalid_units", frame, nullptr);
        return;
    }

    std::vector<float> params = orig_params;
    if (mode == "point" && params.size() >= 3) {
        params[1] = cb->Map_getElevationAt(id, params[0], params[2]);
    }

    float site[3] = {0.0f, 0.0f, 0.0f};
    const bool placed = (orig_command < 0 && placement != "none");
    if (factory_prod) {
        params.clear();
    } else if (orig_command < 0) {
        if (params.size() < 3) {
            push_feedback(b, oid, "rejected", "invalid_params", frame, nullptr);
            return;
        }
        const int facing = (params.size() > 3) ? (static_cast<int>(params[3]) & 3) : 0;
        float pos[3] = {params[0], params[1], params[2]};
        if (placement == "exact") {
            cb->Map_findClosestBuildSite(id, -orig_command, pos, 16.0f, 0, facing, site);
        } else if (placement.rfind("near", 0) == 0 && placement.size() == 5 &&
                   std::isdigit(static_cast<unsigned char>(placement[4]))) {
            cb->Map_findClosestBuildSite(id, -orig_command, pos, 640.0f, placement[4] - '0', facing, site);
        } else {
            push_feedback(b, oid, "rejected", "invalid_placement", frame, nullptr);
            return;
        }
        if (site[0] < 0.0f) {
            push_feedback(b, oid, "rejected", "invalid_build_site", frame, nullptr);
            return;
        }
        params = {site[0], site[1], site[2], static_cast<float>(facing)};
    }

    int command = orig_command;
    int options = orig_options;
    if (options == INSERT_AFTER) {
        if (!placed) {
            push_feedback(b, oid, "rejected", "unsupported_options", frame, nullptr);
            return;
        }
        params.insert(params.begin(), {1.0f, static_cast<float>(command), 0.0f});
        command = CMD_INSERT;
        options = 0;
    }

    int total_sent = 0;
    for (int r = 0; r < repeat; ++r) {
        int sent = 0;
        for (int u : valid) {
            SCustomUnitCommand cmd{};
            cmd.unitId = u;
            cmd.groupId = -1;
            cmd.options = static_cast<short>(options);
            cmd.timeOut = INT_MAX;
            cmd.cmdId = command;
            cmd.params = params.empty() ? nullptr : params.data();
            cmd.params_size = static_cast<int>(params.size());
            if (cb->Engine_handleCommand(id, COMMAND_TO_ID_ENGINE, -1, COMMAND_UNIT_CUSTOM, &cmd) == 0) {
                if (options == 0 && command != CMD_INSERT) b.expected[u] = command;
                sent++;
            }
        }
        if (sent > 0) {
            b.dispatched++;
            total_sent += sent;
            push_feedback(b, oid, "dispatched", "sent_to_engine", frame, placed ? site : nullptr);
        } else {
            push_feedback(b, oid, "rejected", "engine_rejected", frame, nullptr);
        }
    }
    (void)total_sent;
}

void execute_lua_rules(GymBot& b, int id, const std::string& msg) {
    char out_buf[8192] = {0};
    SCallLuaRulesCommand cmd{};
    cmd.inData = msg.c_str();
    cmd.inSize = static_cast<int>(msg.size());
    cmd.ret_outData = out_buf;
    b.cb->Engine_handleCommand(id, COMMAND_TO_ID_ENGINE, -1, COMMAND_CALL_LUA_RULES, &cmd);
    if (out_buf[0] != '\0' && b.lua_messages.size() < 64) {
        b.lua_messages.emplace_back(out_buf);
    }
}

int on_init(int id, const SInitEvent* event) {
    GymBot b;
    b.cb = event->callback;
    b.team = b.cb->SkirmishAI_getTeamId(id);
    b.ally = b.cb->Game_getMyAllyTeam(id);
    b.metal_res = b.cb->getResourceByName(id, "Metal");
    b.energy_res = b.cb->getResourceByName(id, "Energy");

    std::string host = get_option(b.cb, id, "gym_host", "127.0.0.1");
    int port = std::atoi(get_option(b.cb, id, "gym_port", "0").c_str());
    std::string token = get_option(b.cb, id, "gym_token", "");
    b.cadence = std::max(1, std::atoi(get_option(b.cb, id, "gym_cadence", "15").c_str()));
    b.timeout_ms = std::max(1000, std::atoi(get_option(b.cb, id, "gym_timeout_ms", "60000").c_str()));
    b.include_defs = parse_bool_opt(get_option(b.cb, id, "gym_include_defs", "1"), true);
    b.factory_rally_compat = parse_bool_opt(get_option(b.cb, id, "gym_factory_rally_compat", "1"), true);

    parse_setup_teams(b, id);

    if (port <= 0) {
        b.cb->Log_log(id, "BarGym: gym_port not configured; running passive");
        bots[id] = std::move(b);
        return 0;
    }

    b.sock = connect_tcp(host, port, b.timeout_ms);
    if (b.sock == INVALID_SOCK) {
        b.cb->Log_log(id, ("BarGym: failed to connect to " + host + ":" + std::to_string(port)).c_str());
        bots[id] = std::move(b);
        return -1;
    }

    JsonWriter w(65536);
    w.raw('{');
    w.key("type"); w.str_val("hello");
    w.key("token", true); w.str_val(token);
    w.key("team", true); w.int_val(b.team);
    w.key("ally", true); w.int_val(b.ally);
    w.key("ai_id", true); w.int_val(id);
    w.key("cadence", true); w.int_val(b.cadence);
    w.key("players", true); write_players_json(b, w);
    w.key("map_info", true); write_map_info_json(b, id, w);
    w.raw('}');

    if (!send_packet(b.sock, w.str())) {
        close_socket(b.sock);
        b.sock = INVALID_SOCK;
        b.cb->Log_log(id, "BarGym: failed to send hello packet");
        bots[id] = std::move(b);
        return -1;
    }

    std::string reply_raw;
    if (!recv_packet(b.sock, reply_raw)) {
        close_socket(b.sock);
        b.sock = INVALID_SOCK;
        b.cb->Log_log(id, "BarGym: failed to receive welcome packet");
        bots[id] = std::move(b);
        return -1;
    }

    JsonValue reply;
    JsonParser parser(reply_raw);
    if (parser.parse(reply) && reply.type == JsonValue::Object) {
        if (const auto* v_cad = reply.get("cadence"); v_cad && v_cad->type == JsonValue::Number) {
            b.cadence = std::max(1, v_cad->as_int(b.cadence));
        }
        if (const auto* v_spawn = reply.get("spawn"); v_spawn && v_spawn->type == JsonValue::Array && v_spawn->arr.size() >= 2) {
            float sx = static_cast<float>(v_spawn->arr[0].as_num(-1.0));
            float sz = static_cast<float>(v_spawn->arr[1].as_num(-1.0));
            if (sx >= 0.0f && sz >= 0.0f) {
                float pos[3] = {sx, b.cb->Map_getElevationAt(id, sx, sz), sz};
                SSendStartPosCommand cmd{true, pos};
                b.cb->Engine_handleCommand(id, COMMAND_TO_ID_ENGINE, -1, COMMAND_SEND_START_POS, &cmd);
            }
        }
    }

    b.connected = true;
    b.cb->Log_log(id, ("BarGym: connected to " + host + ":" + std::to_string(port) +
                       " (cadence=" + std::to_string(b.cadence) + ")").c_str());
    bots[id] = std::move(b);
    return 0;
}

int on_update(GymBot& b, int id, int frame) {
    if (!b.connected || b.closing || b.sock == INVALID_SOCK) return 0;
    if (frame <= 0) return 0;

    // Execute any deferred multi-seat commands strictly inside this AI's own EVENT_UPDATE callback
    // (Recoil drops Engine_handleCommand(id0, ...) when invoked during id1's EVENT_UPDATE).
    if (!b.pending_orders.empty()) {
        auto orders = std::move(b.pending_orders);
        b.pending_orders.clear();
        for (const auto& ord : orders) {
            execute_order(b, id, frame, ord);
        }
    }
    if (!b.pending_lua_rules.empty()) {
        auto rules = std::move(b.pending_lua_rules);
        b.pending_lua_rules.clear();
        for (const auto& m : rules) {
            execute_lua_rules(b, id, m);
        }
    }

    if (b.last_obs_frame >= 0 && frame - b.last_obs_frame < b.cadence) return 0;

    b.last_obs_frame = frame;
    b.seq++;
    if (b.seq == 1) {
        float sp[3] = {-1.0f, 0.0f, -1.0f};
        b.cb->Map_getStartPos(id, sp);
        if (sp[0] > 0.0f || sp[2] > 0.0f) {
            for (auto& tm : b.teams) {
                if (tm.team == b.team && tm.x < 0.0f && tm.z < 0.0f) {
                    tm.x = sp[0];
                    tm.z = sp[2];
                }
            }
        }
    }

    const auto* cb = b.cb;
    JsonWriter w(32768);
    w.raw('{');
    w.key("type"); w.str_val("obs");
    w.key("seq", true); w.int_val(b.seq);
    w.key("frame", true); w.int_val(frame);
    w.key("team", true); w.int_val(b.team);
    w.key("ally", true); w.int_val(b.ally);
    w.key("map", true); w.str_val(b.map_name);
    w.key("map_size", true); w.raw('['); w.int_val(b.map_w); w.raw(','); w.int_val(b.map_h); w.raw(']');
    w.key("control_kind", true); w.str_val("praetor");
    w.key("paused", true); w.bool_val(false);
    w.key("spectator", true); w.bool_val(false);
    w.key("wind", true); w.float_val(cb->Map_getCurWind(id));
    w.key("dispatched", true); w.int_val(b.dispatched);
    w.key("acknowledged", true); w.int_val(b.acknowledged);

    // Resources (10 floats: metal current/storage/pull/income/usage, then energy)
    w.key("resources", true);
    w.raw('[');
    int res_ids[2] = {b.metal_res, b.energy_res};
    for (int ri = 0; ri < 2; ++ri) {
        if (ri > 0) w.raw(',');
        int r = res_ids[ri];
        if (r >= 0) {
            w.float_val(cb->Economy_getCurrent(id, r)); w.raw(',');
            w.float_val(cb->Economy_getStorage(id, r)); w.raw(',');
            w.float_val(cb->Economy_getPull(id, r)); w.raw(',');
            w.float_val(cb->Economy_getIncome(id, r)); w.raw(',');
            w.float_val(cb->Economy_getUsage(id, r));
        } else {
            w.raw("0,0,0,0,0");
        }
    }
    w.raw(']');

    // Combat stats
    w.key("stats", true);
    w.raw('{');
    w.key("dealt"); w.float_val(b.dmg_dealt);
    w.key("received", true); w.float_val(b.dmg_received);
    w.key("killed", true); w.int_val(b.units_killed);
    w.key("died", true); w.int_val(b.units_died);
    w.key("frame", true); w.int_val(frame);
    w.raw('}');

    // Players
    w.key("players", true);
    write_players_json(b, w);

    // Units (own, allied, enemy LOS, enemy radar)
    w.key("units", true);
    w.raw('[');
    std::vector<int> units_buf(MAX_UNITS), seen_buf(MAX_UNITS);
    std::set<int> own;
    bool first_unit = true;

    const int friendly = cb->getFriendlyUnits(id, units_buf.data(), MAX_UNITS);
    for (int i = 0; i < friendly && i < MAX_UNITS; ++i) {
        int u = units_buf[i];
        int rel = (cb->Unit_getTeam(id, u) == b.team) ? 0 : 1;
        write_unit_json(b, id, w, u, rel, 7, &own, first_unit);
    }

    const int in_los = cb->getEnemyUnits(id, seen_buf.data(), MAX_UNITS);
    const std::set<int> visible(seen_buf.begin(), seen_buf.begin() + std::min(std::max(0, in_los), MAX_UNITS));
    const int sensed = cb->getEnemyUnitsInRadarAndLos(id, units_buf.data(), MAX_UNITS);
    for (int i = 0; i < sensed && i < MAX_UNITS; ++i) {
        int u = units_buf[i];
        if (visible.count(u)) {
            write_unit_json(b, id, w, u, 2, 7, &own, first_unit);
        } else {
            int los_bits = 2 | (cb->Unit_getDef(id, u) >= 0 ? 4 : 0);
            write_unit_json(b, id, w, u, 3, los_bits, &own, first_unit);
        }
    }
    w.raw(']');

    // Prune dead units from tracking maps
    for (auto it = b.expected.begin(); it != b.expected.end();) {
        it = own.count(it->first) ? std::next(it) : b.expected.erase(it);
    }
    for (auto it = b.headings.begin(); it != b.headings.end();) {
        it = (cb->Unit_getDef(id, it->first) >= 0) ? std::next(it) : b.headings.erase(it);
    }

    // Damage events since previous observation
    w.key("damage", true);
    w.raw('[');
    for (size_t i = 0; i < b.damage_events.size(); ++i) {
        if (i > 0) w.raw(',');
        const auto& e = b.damage_events[i];
        w.raw('{');
        w.key("unit"); w.int_val(e.unit);
        w.key("def", true); w.int_val(e.def);
        w.key("damage", true); w.float_val(e.damage);
        w.key("x", true); w.float_val(e.x);
        w.key("z", true); w.float_val(e.z);
        w.key("para", true); w.int_val(e.para);
        w.key("weapon", true); w.int_val(e.weapon);
        w.key("frame", true); w.int_val(e.frame);
        if (e.has_vel) {
            w.key("vx", true); w.float_val(e.vx);
            w.key("vy", true); w.float_val(e.vy);
            w.key("vz", true); w.float_val(e.vz);
        }
        if (e.has_attacker) {
            w.key("ax", true); w.float_val(e.ax);
            w.key("az", true); w.float_val(e.az);
        }
        w.raw('}');
    }
    w.raw(']');
    b.damage_events.clear();

    // Order execution feedback since previous observation
    w.key("feedback", true);
    w.raw('[');
    for (size_t i = 0; i < b.feedback.size(); ++i) {
        if (i > 0) w.raw(',');
        const auto& f = b.feedback[i];
        w.raw('{');
        w.key("id"); w.str_val(f.id);
        w.key("status", true); w.str_val(f.status);
        w.key("reason", true); w.str_val(f.reason);
        w.key("frame", true); w.int_val(f.frame);
        if (f.has_site) {
            w.key("site", true); w.raw('['); w.float_val(f.sx); w.raw(','); w.float_val(f.sz); w.raw(']');
        }
        w.raw('}');
    }
    w.raw(']');
    b.feedback.clear();

    // Track enemy AI controller liveness: when an enemy AI team dies, Recoil releases its AI and
    // Team_hasAIController flips true -> false immediately on that frame (even before infolog flushes).
    if (frame >= 30) {
        for (const auto& tm : b.teams) {
            if (tm.ally == b.ally) continue;
            bool has_ai = cb->Team_hasAIController(id, tm.team);
            if (has_ai) {
                b.enemy_ai_seen.insert(tm.team);
            } else if (b.enemy_ai_seen.count(tm.team)) {
                b.eliminated_teams.insert(tm.team);
            }
        }
    }
    if (cb->Game_getRulesParamFloat(id, "gameOver", 0.0f) > 0.0f ||
        cb->Game_getRulesParamFloat(id, "isGameOver", 0.0f) > 0.0f) {
        b.game_over = true;
    }

    // Synced LuaRules messages / responses since previous observation
    w.key("lua_messages", true);
    w.raw('[');
    for (size_t i = 0; i < b.lua_messages.size(); ++i) {
        if (i > 0) w.raw(',');
        w.str_val(b.lua_messages[i]);
    }
    w.raw(']');
    b.lua_messages.clear();

    w.key("eliminated_teams", true);
    w.raw('[');
    {
        bool first_elim = true;
        for (int et : b.eliminated_teams) {
            if (!first_elim) w.raw(',');
            first_elim = false;
            w.int_val(et);
        }
    }
    w.raw(']');
    w.key("game_over", true);
    w.bool_val(b.game_over);

    w.raw('}');

    // Synchronous lockstep: send obs now; in multi-seat self-play, let all due seats send their
    // observations on this frame first before blocking on replies so Python can batch both seats
    // simultaneously without deadlocking Recoil's single-threaded EVENT_UPDATE loop.
    if (!send_packet(b.sock, w.str())) {
        b.closing = true;
        close_socket(b.sock);
        b.sock = INVALID_SOCK;
        return 0;
    }
    b.awaiting_reply = true;

    for (const auto& kv : bots) {
        if (kv.first > id) {
            const GymBot& other = kv.second;
            if (other.connected && !other.closing && other.sock != INVALID_SOCK &&
                (other.last_obs_frame < 0 || frame - other.last_obs_frame >= other.cadence)) {
                return 0;
            }
        }
    }

    for (auto& kv : bots) {
        int bid = kv.first;
        GymBot& bot = kv.second;
        if (!bot.awaiting_reply) continue;
        bot.awaiting_reply = false;
        if (bot.closing || bot.sock == INVALID_SOCK) continue;

        std::string reply_raw;
        if (!recv_packet(bot.sock, reply_raw)) {
            bot.closing = true;
            close_socket(bot.sock);
            bot.sock = INVALID_SOCK;
            continue;
        }

        JsonValue reply;
        JsonParser parser(reply_raw);
        if (!parser.parse(reply) || reply.type != JsonValue::Object) continue;

        if (const auto* v_cad = reply.get("cadence"); v_cad && v_cad->type == JsonValue::Number) {
            bot.cadence = std::max(1, v_cad->as_int(bot.cadence));
        }

        const bool defer_exec = (bots.size() > 1);
        if (const auto* v_orders = reply.get("orders"); v_orders && v_orders->type == JsonValue::Array) {
            for (const auto& ord : v_orders->arr) {
                if (ord.type != JsonValue::Object) continue;
                if (defer_exec) {
                    bot.pending_orders.push_back(ord);
                } else {
                    execute_order(bot, bid, frame, ord);
                }
            }
        }

        if (const auto* v_rules = reply.get("lua_rules"); v_rules && v_rules->type == JsonValue::Array) {
            for (const auto& m : v_rules->arr) {
                if (m.type != JsonValue::String || m.s.empty()) continue;
                if (defer_exec && bid != id) {
                    bot.pending_lua_rules.push_back(m.s);
                } else {
                    execute_lua_rules(bot, bid, m.s);
                }
            }
        }

        if (const auto* v_quit = reply.get("quit"); v_quit && v_quit->as_bool(false)) {
            bot.closing = true;
            close_socket(bot.sock);
            bot.sock = INVALID_SOCK;
        }
    }

    return 0;
}

void on_unit_damaged(GymBot& b, int id, const SUnitDamagedEvent* ev) {
    if (!ev || ev->damage <= 0.0f) return;
    b.dmg_received += ev->damage;
    if (b.damage_events.size() >= MAX_DAMAGE_EVENTS) return;

    float pos[3] = {0.0f, 0.0f, 0.0f};
    b.cb->Unit_getPos(id, ev->unit, pos);
    DamageEvent de;
    de.unit = ev->unit;
    de.def = std::max(0, b.cb->Unit_getDef(id, ev->unit));
    de.damage = ev->damage;
    de.x = pos[0];
    de.z = pos[2];
    de.para = ev->paralyzer ? 1 : 0;
    de.weapon = ev->weaponDefId;
    de.frame = b.cb->Game_getCurrentFrame(id);
    if (ev->dir_posF3) {
        float dx = ev->dir_posF3[0], dy = ev->dir_posF3[1], dz = ev->dir_posF3[2];
        if (std::isfinite(dx) && std::isfinite(dy) && std::isfinite(dz) && (dx * dx + dy * dy + dz * dz) > 1e-8f) {
            de.has_vel = true;
            de.vx = dx;
            de.vy = dy;
            de.vz = dz;
        }
    }
    if (ev->attacker >= 0) {
        float apos[3] = {0.0f, 0.0f, 0.0f};
        b.cb->Unit_getPos(id, ev->attacker, apos);
        if (std::isfinite(apos[0]) && std::isfinite(apos[2]) && (apos[0] != 0.0f || apos[2] != 0.0f)) {
            de.has_attacker = true;
            de.ax = apos[0];
            de.az = apos[2];
        }
    }
    b.damage_events.push_back(de);
}

void on_release(int id, const SReleaseEvent* ev) {
    auto it = bots.find(id);
    if (it == bots.end()) return;
    GymBot& b = it->second;
    if (b.sock != INVALID_SOCK && !b.closing) {
        JsonWriter w(256);
        w.raw('{');
        w.key("type"); w.str_val("done");
        w.key("reason", true); w.int_val(ev ? ev->reason : 0);
        w.key("frame", true); w.int_val(b.cb ? b.cb->Game_getCurrentFrame(id) : b.last_obs_frame);
        w.key("team", true); w.int_val(b.team);
        w.key("stats", true);
        w.raw('{');
        w.key("dealt"); w.float_val(b.dmg_dealt);
        w.key("received", true); w.float_val(b.dmg_received);
        w.key("killed", true); w.int_val(b.units_killed);
        w.key("died", true); w.int_val(b.units_died);
        w.raw('}');
        w.raw('}');
        send_packet(b.sock, w.str());
        close_socket(b.sock);
        b.sock = INVALID_SOCK;
    }
    bots.erase(it);
}

}  // namespace

extern "C" EXPORT(int) handleEvent(int id, int topic, const void* data) {
    if (topic == EVENT_INIT) {
        return on_init(id, static_cast<const SInitEvent*>(data));
    }
    if (topic == EVENT_RELEASE) {
        on_release(id, static_cast<const SReleaseEvent*>(data));
        return 0;
    }
    auto it = bots.find(id);
    if (it == bots.end()) return 0;
    GymBot& b = it->second;

    switch (topic) {
        case EVENT_UPDATE:
            return on_update(b, id, static_cast<const SUpdateEvent*>(data)->frame);
        case EVENT_UNIT_DAMAGED:
            on_unit_damaged(b, id, static_cast<const SUnitDamagedEvent*>(data));
            return 0;
        case EVENT_ENEMY_DAMAGED: {
            const auto* ev = static_cast<const SEnemyDamagedEvent*>(data);
            if (ev && ev->damage > 0.0f) b.dmg_dealt += ev->damage;
            return 0;
        }
        case EVENT_UNIT_DESTROYED: {
            const auto* ev = static_cast<const SUnitDestroyedEvent*>(data);
            b.units_died++;
            if (ev) {
                b.expected.erase(ev->unit);
                b.headings.erase(ev->unit);
            }
            return 0;
        }
        case EVENT_ENEMY_DESTROYED: {
            const auto* ev = static_cast<const SEnemyDestroyedEvent*>(data);
            b.units_killed++;
            if (ev) b.headings.erase(ev->enemy);
            return 0;
        }
        case EVENT_MESSAGE: {
            const auto* ev = static_cast<const SMessageEvent*>(data);
            if (ev && ev->message && ev->message[0] != '\0') {
                std::string msg(ev->message);
                if (msg.find("is no more") != std::string::npos) {
                    size_t pos = msg.find("Team");
                    if (pos != std::string::npos && pos + 4 < msg.size() &&
                        std::isdigit(static_cast<unsigned char>(msg[pos + 4]))) {
                        int tid = std::atoi(msg.c_str() + pos + 4);
                        b.eliminated_teams.insert(tid);
                    }
                }
                std::string low = to_lower(msg);
                if (low.find("game over") != std::string::npos || low.find("gameover") != std::string::npos) {
                    b.game_over = true;
                }
            }
            return 0;
        }
        case EVENT_LUA_MESSAGE: {
            const auto* ev = static_cast<const SLuaMessageEvent*>(data);
            if (ev && ev->inData && ev->inData[0] != '\0' && b.lua_messages.size() < 64) {
                b.lua_messages.emplace_back(ev->inData);
            }
            return 0;
        }
        default:
            return 0;
    }
}
