#include "csrc/distributed/node_router.h"
#include "csrc/distributed/node_router_metrics.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <tuple>
#include <unordered_map>

#include <signal.h>

#include "csrc/server/tnd_httplib.h"
#include "csrc/server/deadline_header.h"
#include "csrc/server/client_socket.h"

#include "csrc/distributed/node_router_fds.h"
#include "csrc/server/http_empty_body.h"
#include "csrc/server/identity_stage.h"

namespace tnd {
namespace distributed {

namespace {

using json = nlohmann::json;

// ---------------------------------------------------------------------------
// SHA-1 (FIPS 180-4), for routing keys and HRW scores only -- never for
// authentication. The same algorithm as csrc/distributed/gateway_router.cpp,
// whose copy is file-private and built only with discovery on.
// ---------------------------------------------------------------------------
inline uint32_t rol32(uint32_t v, int s) { return (v << s) | (v >> (32 - s)); }

void sha1_block(const uint8_t *block, uint32_t h[5]) {
  uint32_t w[80];
  for (int i = 0; i < 16; ++i) {
    w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
           (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
           (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
           static_cast<uint32_t>(block[i * 4 + 3]);
  }
  for (int i = 16; i < 80; ++i)
    w[i] = rol32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
  uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
  for (int i = 0; i < 80; ++i) {
    uint32_t f = 0, k = 0;
    if (i < 20) {
      f = (b & c) | ((~b) & d);
      k = 0x5A827999u;
    } else if (i < 40) {
      f = b ^ c ^ d;
      k = 0x6ED9EBA1u;
    } else if (i < 60) {
      f = (b & c) | (b & d) | (c & d);
      k = 0x8F1BBCDCu;
    } else {
      f = b ^ c ^ d;
      k = 0xCA62C1D6u;
    }
    const uint32_t t = rol32(a, 5) + f + e + k + w[i];
    e = d;
    d = c;
    c = rol32(b, 30);
    b = a;
    a = t;
  }
  h[0] += a;
  h[1] += b;
  h[2] += c;
  h[3] += d;
  h[4] += e;
}

void sha1(const uint8_t *data, size_t len, uint8_t out[20]) {
  uint32_t h[5] = {0x67452301u, 0xEFCDAB89u, 0x98BADCFEu, 0x10325476u,
                   0xC3D2E1F0u};
  size_t i = 0;
  for (; i + 64 <= len; i += 64)
    sha1_block(data + i, h);
  const size_t rem = len - i;
  uint8_t block[64];
  std::memset(block, 0, sizeof(block));
  if (rem > 0)
    std::memcpy(block, data + i, rem);
  block[rem] = 0x80;
  if (rem >= 56) {
    sha1_block(block, h);
    std::memset(block, 0, sizeof(block));
  }
  const uint64_t bits = static_cast<uint64_t>(len) * 8ULL;
  for (int b = 0; b < 8; ++b)
    block[56 + b] = static_cast<uint8_t>(bits >> (56 - 8 * b));
  sha1_block(block, h);
  for (int j = 0; j < 5; ++j) {
    out[j * 4 + 0] = static_cast<uint8_t>(h[j] >> 24);
    out[j * 4 + 1] = static_cast<uint8_t>(h[j] >> 16);
    out[j * 4 + 2] = static_cast<uint8_t>(h[j] >> 8);
    out[j * 4 + 3] = static_cast<uint8_t>(h[j]);
  }
}

size_t utf8_length(const std::string &s) {
  size_t n = 0;
  for (unsigned char c : s)
    if ((c & 0xC0) != 0x80)
      ++n;
  return n;
}

// The first `n` code points of UTF-8 `s` (Python's s[:n]).
std::string utf8_prefix(const std::string &s, size_t n) {
  size_t points = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    if ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80) {
      if (points == n)
        return s.substr(0, i);
      ++points;
    }
  }
  return s;
}

std::string trim_ws(const std::string &s) {
  const auto b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos)
    return "";
  const auto e = s.find_last_not_of(" \t\r\n");
  return s.substr(b, e - b + 1);
}

// json.dumps(v, separators=(",", ":"), sort_keys=True, ensure_ascii=False):
// nlohmann's object keys are sorted and dump() is compact and UTF-8.
std::string dump_compact(const json &v) {
  return v.dump(-1, ' ', false, json::error_handler_t::replace);
}

constexpr const char *kSessionSep = "\x1f";
constexpr size_t kSessionPromptChars = 4096;

void log_line(const std::string &msg) {
  std::fprintf(stdout, "[TND-NODE] %s\n", msg.c_str());
  std::fflush(stdout);
}

} // namespace

std::string node_sha1_hex(const std::string &s) {
  uint8_t digest[20];
  sha1(reinterpret_cast<const uint8_t *>(s.data()), s.size(), digest);
  static const char *kHex = "0123456789abcdef";
  std::string out;
  out.reserve(40);
  for (int i = 0; i < 20; ++i) {
    out.push_back(kHex[digest[i] >> 4]);
    out.push_back(kHex[digest[i] & 0xF]);
  }
  return out;
}

uint64_t node_sha1_u64_be(const std::string &s) {
  uint8_t digest[20];
  sha1(reinterpret_cast<const uint8_t *>(s.data()), s.size(), digest);
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i)
    v = (v << 8) | static_cast<uint64_t>(digest[i]);
  return v;
}

// C++ port of python/tnd/router.py:prefix_signature (the same rules as
// GatewayRouter::prefix_signature): all turns but the last as "role:content"
// lines, else the prompt; sha1 hex of that text; tokens ~ characters / 4.
std::pair<std::string, int> node_prefix_signature(const std::string &json_body) {
  std::string text;
  try {
    const json j = json::parse(json_body);
    if (!j.is_object())
      return {"", 0};
    const auto msgs_it = j.find("messages");
    if (msgs_it != j.end() && msgs_it->is_array() && !msgs_it->empty()) {
      const json &msgs = *msgs_it;
      const size_t upto = msgs.size() > 1 ? msgs.size() - 1 : msgs.size();
      bool first = true;
      for (size_t i = 0; i < upto; ++i) {
        const json &m = msgs[i];
        if (!m.is_object())
          continue;
        std::string role;
        const auto role_it = m.find("role");
        if (role_it != m.end() && role_it->is_string())
          role = role_it->get<std::string>();
        std::string content;
        const auto content_it = m.find("content");
        if (content_it != m.end()) {
          if (content_it->is_string()) {
            content = content_it->get<std::string>();
          } else if (content_it->is_array()) {
            bool first_part = true;
            for (const json &part : *content_it) {
              if (!part.is_string())
                continue;
              if (!first_part)
                content += "\n";
              content += part.get<std::string>();
              first_part = false;
            }
          } else if (!content_it->is_null()) {
            content = content_it->dump();
          }
        }
        if (!first)
          text += "\n";
        text += role;
        text += ":";
        text += content;
        first = false;
      }
    } else {
      const auto prompt_it = j.find("prompt");
      if (prompt_it != j.end()) {
        if (prompt_it->is_string()) {
          text = prompt_it->get<std::string>();
        } else if (prompt_it->is_array()) {
          bool first = true;
          for (const json &p : *prompt_it) {
            if (!first)
              text += "\n";
            text += p.is_string() ? p.get<std::string>() : p.dump();
            first = false;
          }
        } else if (!prompt_it->is_null()) {
          text = prompt_it->dump();
        }
      }
    }
  } catch (const std::exception &) {
    return {"", 0};
  }
  if (text.empty())
    return {"", 0};
  return {node_sha1_hex(text), static_cast<int>(utf8_length(text) / 4)};
}

std::string node_canon_content(const json &content) {
  if (content.is_null())
    return "";
  if (content.is_string())
    return content.get<std::string>();
  if (!content.is_array())
    return dump_compact(content);
  std::string out;
  bool first = true;
  for (const json &part : content) {
    if (!first)
      out += "\n";
    first = false;
    if (part.is_string()) {
      out += part.get<std::string>();
      continue;
    }
    if (part.is_object()) {
      const auto type_it = part.find("type");
      const auto text_it = part.find("text");
      if (type_it != part.end() && type_it->is_string() &&
          type_it->get<std::string>() == "text" && text_it != part.end() &&
          text_it->is_string()) {
        out += text_it->get<std::string>();
        continue;
      }
    }
    out += dump_compact(part);
  }
  return out;
}

// C++ port of python/tnd/router.py:session_key. Keep the two in step: the
// tests pin both to the same keys.
std::pair<std::string, int> node_session_key(const std::string &json_body,
                                             const std::string &session_header) {
  const std::string sid = trim_ws(session_header);
  std::string text;
  size_t est_chars = 0;
  try {
    const json j = json::parse(json_body);
    if (j.is_object()) {
      std::string user;
      const auto user_it = j.find("user");
      if (user_it != j.end() && user_it->is_string())
        user = user_it->get<std::string>();
      const auto msgs_it = j.find("messages");
      if (msgs_it != j.end() && msgs_it->is_array() && !msgs_it->empty()) {
        json first_system; // null = not found yet (Python None)
        json first_user;
        for (const json &m : *msgs_it) {
          if (!m.is_object())
            continue;
          json content;
          const auto content_it = m.find("content");
          if (content_it != m.end())
            content = *content_it;
          if (content.is_string())
            est_chars += utf8_length(content.get_ref<const std::string &>());
          std::string role;
          const auto role_it = m.find("role");
          if (role_it != m.end() && role_it->is_string())
            role = role_it->get<std::string>();
          if (first_system.is_null() && (role == "system" || role == "developer"))
            first_system = content;
          else if (first_user.is_null() && role == "user")
            first_user = content;
        }
        if (!first_system.is_null() || !first_user.is_null() || !user.empty())
          text = "user=" + user + kSessionSep + "system=" +
                 node_canon_content(first_system) + kSessionSep + "first_user=" +
                 node_canon_content(first_user);
      } else {
        json prompt;
        const auto prompt_it = j.find("prompt");
        if (prompt_it != j.end())
          prompt = *prompt_it;
        if (prompt.is_array())
          prompt = prompt.empty() ? json() : json(prompt[0]);
        std::string head;
        if (prompt.is_string()) {
          const std::string &p = prompt.get_ref<const std::string &>();
          head = utf8_prefix(p, kSessionPromptChars);
          est_chars = utf8_length(p);
        } else if (!prompt.is_null()) {
          head = utf8_prefix(dump_compact(prompt), kSessionPromptChars);
        }
        if (!head.empty() || !user.empty())
          text = "user=" + user + kSessionSep + "prompt=" + head;
      }
    }
  } catch (const std::exception &) {
    // Not JSON: only a session header can key it.
  }
  if (!sid.empty())
    text = "session-id=" + sid;
  if (text.empty())
    return {"", 0};
  return {node_sha1_hex(text), static_cast<int>(est_chars / 4)};
}

int64_t node_prompt_chars(const std::string &json_body) {
  try {
    const json j = json::parse(json_body);
    if (!j.is_object())
      return 0;
    const auto prompt_it = j.find("prompt");
    if (prompt_it != j.end() && prompt_it->is_string())
      return static_cast<int64_t>(utf8_length(prompt_it->get_ref<const std::string &>()));
    if (prompt_it != j.end() && prompt_it->is_array()) {
      int64_t n = 0;
      for (const json &p : *prompt_it)
        n += p.is_string() ? static_cast<int64_t>(utf8_length(p.get_ref<const std::string &>())) : 1;
      return n;
    }
    const auto msgs_it = j.find("messages");
    if (msgs_it == j.end() || !msgs_it->is_array())
      return 0;
    int64_t n = 0;
    for (const json &m : *msgs_it) {
      if (!m.is_object())
        continue;
      const auto content_it = m.find("content");
      if (content_it == m.end())
        continue;
      n += static_cast<int64_t>(utf8_length(content_it->is_string()
                                                ? content_it->get_ref<const std::string &>()
                                                : dump_compact(*content_it)));
    }
    return n;
  } catch (const std::exception &) {
    return 0;
  }
}

std::pair<std::string, int> parse_upstream(const std::string &url) {
  std::string rest = url;
  const auto scheme = rest.find("://");
  if (scheme != std::string::npos) {
    if (rest.compare(0, scheme, "http") != 0)
      throw std::invalid_argument("upstream '" + url + "': only http:// is supported");
    rest = rest.substr(scheme + 3);
  }
  while (!rest.empty() && rest.back() == '/')
    rest.pop_back();
  const auto colon = rest.rfind(':');
  if (colon == std::string::npos || colon == 0 || colon + 1 >= rest.size())
    throw std::invalid_argument("upstream '" + url + "': expected host:port");
  int port = 0;
  try {
    size_t used = 0;
    port = std::stoi(rest.substr(colon + 1), &used);
    if (used != rest.size() - colon - 1)
      throw std::invalid_argument("trailing characters");
  } catch (const std::exception &) {
    throw std::invalid_argument("upstream '" + url + "': bad port");
  }
  if (port <= 0 || port > 65535)
    throw std::invalid_argument("upstream '" + url + "': port out of range");
  return {rest.substr(0, colon), port};
}

// ---------------------------------------------------------------------------
// Policy
// ---------------------------------------------------------------------------

NodeRouterPolicy::NodeRouterPolicy(int copies, double watermark, int shed_floor,
                                   OnDead on_dead, int session_choices,
                                   double session_ttl_s, size_t session_cap,
                                   int group_size, bool start_unverified,
                                   int active_slack, bool seats_enabled,
                                   bool seats_vram_only)
    : copies_(copies), watermark_(watermark), shed_floor_(shed_floor),
      on_dead_(on_dead), session_choices_(session_choices),
      session_ttl_s_(session_ttl_s), session_cap_(session_cap), group_size_(group_size),
      active_slack_(active_slack), seats_enabled_(seats_enabled),
      seats_vram_only_(seats_vram_only),
      inflight_(copies > 0 ? copies : 0, 0), pending_(copies > 0 ? copies : 0, 0),
      seat_budget_(copies > 0 ? copies : 0),
      host_free_seats_(copies > 0 ? copies : 0, 0),
      dead_(copies > 0 ? copies : 0, start_unverified ? "unverified" : ""),
      done_(copies > 0 ? copies : 0, 0), errors_(copies > 0 ? copies : 0, 0),
      pins_(copies > 0 ? copies : 0, 0), residents_(copies > 0 ? copies : 0, 0),
      ever_up_(copies > 0 ? copies : 0, false),
      exited_(copies > 0 ? copies : 0, false), up_seq_(copies > 0 ? copies : 0, 0) {
  if (copies < 1)
    throw std::invalid_argument("node router: need at least one upstream");
  if (group_size < 1 || copies % group_size != 0)
    throw std::invalid_argument("node router: group_size must divide the number of upstreams");
  if (session_choices < 1)
    throw std::invalid_argument("node router: session_choices must be >= 1");
  if (session_cap < 1)
    throw std::invalid_argument("node router: session_cap must be >= 1");
}

std::vector<int> NodeRouterPolicy::top_ranks(const std::string &key, int k) const {
  std::vector<std::pair<uint64_t, int>> scored;
  scored.reserve(static_cast<size_t>(copies_));
  for (int r = 0; r < copies_; ++r)
    scored.emplace_back(node_sha1_u64_be(key + "#" + std::to_string(r)), r);
  // Highest score first; equal scores keep the lower copy first, as Python's
  // sorted((-score, r)) does.
  std::sort(scored.begin(), scored.end(), [](const auto &a, const auto &b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  });
  std::vector<int> out;
  for (int i = 0; i < k && i < copies_; ++i)
    out.push_back(scored[static_cast<size_t>(i)].second);
  return out;
}

bool NodeRouterPolicy::over_watermark_locked(int copy) const {
  std::vector<int> live;
  for (int r = 0; r < copies_; ++r)
    if (dead_[r].empty())
      live.push_back(inflight_[r]);
  if (live.empty())
    return false;
  std::sort(live.begin(), live.end());
  const size_t m = live.size();
  const double median = (m % 2) ? live[m / 2] : 0.5 * (live[m / 2 - 1] + live[m / 2]);
  return inflight_[copy] >= shed_floor_ && inflight_[copy] > watermark_ * median;
}

void NodeRouterPolicy::pin_locked(const std::string &key, int copy, double now_s) {
  auto it = sessions_.find(key);
  if (it != sessions_.end()) {
    lru_.splice(lru_.end(), lru_, it->second.lru);
    --pins_[it->second.copy];
    if (it->second.copy != copy)
      it->second.warm = false; // nothing is cached for it on the new copy
    it->second.copy = copy;
    it->second.last_seen = now_s;
    it->second.up_seen = up_events_;
  } else {
    lru_.push_back(key);
    auto ins = sessions_.emplace(key, Session{copy, now_s, std::prev(lru_.end())});
    ins.first->second.up_seen = up_events_;
  }
  ++pins_[copy];
  while (sessions_.size() > session_cap_)
    unpin_locked(sessions_.find(lru_.front()));
}

void NodeRouterPolicy::unpin_locked(std::unordered_map<std::string, Session>::iterator it) const {
  drop_idle_residents_on_unpin_locked(it->first);
  --pins_[it->second.copy];
  lru_.erase(it->second.lru);
  sessions_.erase(it);
}

double NodeRouterPolicy::resolve_now_locked(double now_s) const {
  if (now_s >= 0) {
    last_injected_s_ = now_s;
    return now_s;
  }
  if (last_injected_s_ >= 0)
    return last_injected_s_;
  return std::chrono::duration<double>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

void NodeRouterPolicy::drop_idle_residents_on_unpin_locked(const std::string &key) const {
  auto it = resident_sessions_.find(key);
  if (it == resident_sessions_.end())
    return;
  bool active = false;
  for (int r = 0; r < copies_; ++r) {
    auto &state = it->second.by_copy[r];
    if (state.unsettled) {
      active = true;
    } else if (state.counted) {
      --residents_[r];
      state.counted = false;
      if (state.in_idle_list) {
        idle_residents_.erase(state.idle_it);
        state.in_idle_list = false;
      }
    }
  }
  if (!active)
    resident_sessions_.erase(it);
}

void NodeRouterPolicy::sweep_expired_sessions_locked(double now_s) const {
  while (!lru_.empty()) {
    auto it = sessions_.find(lru_.front());
    if (!(now_s - it->second.last_seen > session_ttl_s_))
      break;
    unpin_locked(it);
  }
}

void NodeRouterPolicy::expire_idle_residents_locked(double now_s) const {
  while (!idle_residents_.empty()) {
    const auto &idle = idle_residents_.front();
    if (inter_turn_gap_ema_s_ >= 0 &&
        !(now_s - idle.last_settle_s > 4 * inter_turn_gap_ema_s_))
      break;
    auto it = resident_sessions_.find(idle.key);
    auto &state = it->second.by_copy[idle.copy];
    --residents_[idle.copy];
    state.counted = false;
    state.in_idle_list = false;
    idle_residents_.pop_front();
  }
}

void NodeRouterPolicy::snapshot_locked(NodeRoute &out, bool with_pending) const {
  out.seen_inflight = inflight_;
  out.seen_live.resize(static_cast<size_t>(copies_));
  for (int r = 0; r < copies_; ++r)
    out.seen_live[static_cast<size_t>(r)] = dead_[r].empty();
  if (with_pending)
    out.seen_pending = pending_;
}

void NodeRouterPolicy::update_rank_load(int copy, bool reported, int64_t seats,
                                        int64_t host_seats) {
  std::lock_guard<std::mutex> lk(mu_);
  if (copy < 0 || copy >= copies_)
    return;
  set_seat_budget_locked(copy, reported, seats, host_seats);
}

void NodeRouterPolicy::set_seat_prices(const SeatPrices &prices) {
  std::lock_guard<std::mutex> lk(mu_);
  seat_prices_ = prices;
}

SeatPrices NodeRouterPolicy::seat_prices() const {
  std::lock_guard<std::mutex> lk(mu_);
  return seat_prices_;
}

void NodeRouterPolicy::set_seat_budget_locked(int copy, bool reported, int64_t seats,
                                             int64_t host_seats) {
  auto &budget = seat_budget_[static_cast<size_t>(copy)];
  auto &host_free = host_free_seats_[static_cast<size_t>(copy)];
  if (!reported || seats < 0 || host_seats < 0) {
    budget.reset();
    host_free = 0;
    return;
  }
  budget = seats;
  host_free = 0;
  if (!seats_vram_only_) {
    const int64_t max = std::numeric_limits<int64_t>::max();
    budget = host_seats > max - seats ? max : seats + host_seats;
    host_free = host_seats;
  }
}

bool NodeRouterPolicy::rank_eligible_locked(int r) const {
  // Under EP every rank steps with its group: a rank whose group is not live
  // cannot take new work. Replicas are independent copies.
  return group_size_ > 1 ? group_live_locked(r) : dead_[static_cast<size_t>(r)].empty();
}

bool NodeRouterPolicy::fallback_eligible_locked(int r) const {
  return seats_enabled_ && group_size_ > 1 ? rank_eligible_locked(r) : dead_[r].empty();
}

int64_t NodeRouterPolicy::seat_free_locked(int r) const {
  const int64_t budget = seat_budget_[static_cast<size_t>(r)].value_or(0);
  return budget - static_cast<int64_t>(residents_[static_cast<size_t>(r)]);
}

bool NodeRouterPolicy::seat_prices_measured_locked() const {
  return seat_prices_.restore_us_per_block > 0.0 && seat_prices_.prefill_us_per_token > 0.0 &&
         seat_prices_.block_tokens > 0;
}

bool NodeRouterPolicy::host_restore_preferred_locked(int r, int64_t tokens) const {
  if (!seat_prices_measured_locked() || tokens <= 0)
    return false;
  if (r < 0 || r >= copies_ || host_free_seats_[static_cast<size_t>(r)] <= 0)
    return false;
  const int64_t blocks =
      (tokens + seat_prices_.block_tokens - 1) / seat_prices_.block_tokens;
  const double restore_us = seat_prices_.restore_us_per_block * static_cast<double>(blocks);
  const double prefill_us = seat_prices_.prefill_us_per_token * static_cast<double>(tokens);
  return restore_us < prefill_us;
}

bool NodeRouterPolicy::resident_on_locked(const std::string &key, int r) const {
  auto it = resident_sessions_.find(key);
  if (it == resident_sessions_.end() ||
      it->second.by_copy.size() <= static_cast<size_t>(r))
    return false;
  return it->second.by_copy[static_cast<size_t>(r)].counted;
}

bool NodeRouterPolicy::seats_usable_locked() const {
  bool any = false;
  for (int r = 0; r < copies_; ++r) {
    if (!rank_eligible_locked(r))
      continue;
    any = true;
    if (!seat_budget_[static_cast<size_t>(r)].has_value())
      return false; // mixed versions: one unbudgeted live rank keeps the legacy rule
  }
  return any;
}

int NodeRouterPolicy::seat_pick_locked(const std::vector<int> &order, int skip_group) const {
  int best = -1;
  int64_t best_free = 0, best_pending = 0;
  for (const int r : order) {
    if (!rank_eligible_locked(r))
      continue;
    if (skip_group >= 0 && r / group_size_ == skip_group)
      continue;
    if (!seat_budget_[static_cast<size_t>(r)].has_value())
      continue;
    const int64_t free = seat_free_locked(r);
    const int64_t pending = pending_[static_cast<size_t>(r)];
    if (best < 0 || free > best_free || (free == best_free && pending < best_pending)) {
      best = r;
      best_free = free;
      best_pending = pending;
    }
  }
  return best;
}

NodeRoute NodeRouterPolicy::decide_session(const std::string &key, double now_s,
                                           int64_t prompt_chars) {
  if (key.empty())
    return decide(key);
  std::lock_guard<std::mutex> lk(mu_);
  const double at = resolve_now_locked(now_s);
  return admit_route_locked(decide_session_locked(key, at, prompt_chars), key, at,
                            prompt_chars);
}

NodeRoute NodeRouterPolicy::decide_session_locked(const std::string &key, double now_s,
                                                 int64_t prompt_chars) {
  now_s = resolve_now_locked(now_s);
  prompt_chars = std::max<int64_t>(0, prompt_chars);
  NodeRoute out;
  // Every copy in HRW order; the first `session_choices_` are the key's preferred copies.
  const std::vector<int> order = top_ranks(key, copies_);
  const std::vector<int> top(order.begin(),
                             order.begin() + std::min<size_t>(order.size(),
                                                              static_cast<size_t>(session_choices_)));
  out.hashed = top.front();
  auto it = sessions_.find(key);
  if (it != sessions_.end() && now_s - it->second.last_seen > session_ttl_s_) {
    unpin_locked(it);
    it = sessions_.end();
  }
  // Seats (F2.2). With the flag on and every live rank reporting a budget, a
  // pin is forward-only while it is resident (or has a free seat of its own);
  // otherwise the rank with the most signed free seats takes it. One live rank
  // without a budget (a mixed-version node) drops this decision back onto the
  // legacy rule below, exactly as the flag-off path.
  const bool by_group = group_size_ > 1;
  const bool seat_path = seats_enabled_ && seats_usable_locked();
  if (seats_enabled_)
    expire_idle_residents_locked(now_s);
  if (seat_path) {
    if (it != sessions_.end()) {
      const int pinned = it->second.copy;
      const bool live = by_group ? group_live_locked(pinned) : dead_[pinned].empty();
      if (!live) {
        if (on_dead_ == OnDead::kFail) {
          out.hashed = pinned;
          out.reason = "dead-excluded";
          return out;
        }
        // A dead EP group recovers outside itself: a rank of another live group.
        out.copy = seat_pick_locked(order, by_group ? pinned / group_size_ : -1);
        out.reason = out.copy < 0 ? "none-live" : "dead-rerouted";
      } else if (resident_on_locked(key, pinned)) {
        // A resident holds its seat and is never held.
        out.copy = pinned;
        out.reason = "session";
      } else if (seat_free_locked(pinned) > 0) {
        // A returning non-resident session with a free seat of its own keeps
        // its KV on that rank (F2.2). F4.3: when that rank's host tier still
        // holds the session's blocks and the measured restore costs less than
        // the re-prefill it replaces, the pin also beats a roomier rank; when
        // the restore costs at least the prefill, the preference drops and the
        // roomiest rank with a free seat takes the turn (never a capacity
        // override, and the single-copy and EP paths stay as they were).
        // Tokens follow node_session_key's chars/4 estimate; an unknown prompt
        // or unmeasured price never moves the session.
        const int64_t tokens = prompt_chars / 4;
        int best = pinned;
        if (!by_group && copies_ > 1 && tokens > 0 && seat_prices_measured_locked() &&
            !host_restore_preferred_locked(pinned, tokens)) {
          const int room = seat_pick_locked(order, -1);
          if (room >= 0 && seat_free_locked(room) > 0)
            best = room;
        }
        out.copy = best;
        out.reason = best == pinned ? "session" : "session-repin";
      } else if (by_group) {
        // EP: the group's ranks share every step, so a full own rank is no
        // reason to move the session to a sibling (a re-prefill there saves no
        // step time). A non-resident session waits for its own rank (F2.6);
        // only a dead group moves, handled above.
        out.copy = pinned;
        out.reason = "session-group-held";
      } else {
        // Replicas: the most signed free seats win, ties to the least pending
        // prompt work, then HRW. Placing even when every free value is <= 0
        // keeps this a placement rule, not a hard admission.
        const int best = seat_pick_locked(order, -1);
        out.copy = best;
        out.reason = best < 0 ? "none-live" : (best == pinned ? "session" : "session-repin");
      }
    } else {
      // A new conversation: the live rank with the most free seats, ties by the
      // least pending prompt work, then HRW (nothing is cached anywhere for it).
      out.copy = seat_pick_locked(order, -1);
      if (out.copy >= 0) {
        out.reason = "session-new";
      } else if (on_dead_ == OnDead::kFail) {
        out.reason = "dead-excluded";
        return out;
      } else {
        out.reason = "none-live";
      }
    }
  } else if (it != sessions_.end()) {
    const int pinned = it->second.copy;
    if (!fallback_eligible_locked(pinned)) {
      if (on_dead_ == OnDead::kFail) {
        out.hashed = pinned;
        out.reason = "dead-excluded";
        return out;
      }
      out.copy = least_loaded_live_locked();
      out.reason = out.copy < 0 ? "none-live" : "dead-rerouted";
    } else {
      out.copy = pinned;
      out.reason = "session";
      // Under EP (group_size_ > 1) a lockstep group is one copy for a re-pin:
      // its ranks share every step, so the session moves only to another group
      //. Replicas (group 1) are unchanged.
      const int cold = cold_repin_target_locked(it->second, pinned, by_group);
      if (cold >= 0) {
        out.copy = cold;
        out.reason = "session-cold-repin";
      } else if (over_watermark_locked(pinned)) {
        const int least = least_loaded_outside_group_locked(pinned);
        if (least >= 0 && inflight_[least] < inflight_[pinned]) {
          out.copy = least;
          out.reason = "session-repin";
        } else if (by_group) {
          out.reason = "session-group-held";
        }
      }
    }
  } else {
    int best = -1;
    for (const int r : top) { // ties keep HRW order
      if (!fallback_eligible_locked(r))
        continue;
      if (best < 0 || inflight_[r] < inflight_[best])
        best = r;
    }
    if (best >= 0) {
      // A NEW CONVERSATION HAS NOTHING CACHED ON ANY COPY, so its HRW preference buys no
      // reuse. When a live copy outside its top choices carries fewer requests in flight,
      // the conversation goes there: the least loaded live copy, the first in HRW order
      // among equals. 4x B300 replicas, q_nc4 c128 (2026-11-24): with the top-2 rule the
      // copies served 119/130/131/132 of 512 requests (in-flight spread 8 at c128), and
      // lg4 c128 136/110/133/133; a cell ends with its busiest copy.
      for (const int r : order)
        if (fallback_eligible_locked(r) && inflight_[r] < inflight_[best])
          best = r;
      out.copy = best;
      out.reason = "session-new";
    } else if (on_dead_ == OnDead::kFail) {
      out.reason = "dead-excluded";
      return out;
    } else {
      out.copy = least_loaded_live_locked();
      out.reason = out.copy < 0 ? "none-live" : "dead-rerouted";
    }
  }
  return out; // placement only: pin/admit/charge is admit_route_locked's
}

// decide_session_locked's admission tail: pin the placement, mint its seat
// ticket and charge its prompt chars. Called under mu_ by decide_session and
// by decide_session_held's grant path, so both admit exactly once, through
// the same ledger.
NodeRoute NodeRouterPolicy::admit_route_locked(const NodeRoute &placement, const std::string &key,
                                               double now_s, int64_t prompt_chars) {
  NodeRoute out = placement;
  if (out.copy < 0)
    return out;
  pin_locked(key, out.copy, now_s);
  snapshot_locked(out, false);
  out.seat_id = admit_locked(out.copy, key, true);
  active_ = true;
  if (seats_enabled_) {
    pending_[static_cast<size_t>(out.copy)] += prompt_chars;
    out.charged = prompt_chars;
  }
  return out;
}


int NodeRouterPolicy::cold_repin_target_locked(const Session &s, int pinned,
                                              bool by_group) const {
  // Constant time on the common path: a warm pin, or no copy came UP since.
  if (s.warm || s.up_seen == up_events_)
    return -1;
  // Under load routing a lockstep group is one copy: its own ranks returning
  // is the pinned copy coming back, not a new one.
  const int own_group = by_group ? pinned / group_size_ : -1;
  int best = -1;
  for (int r = 0; r < copies_; ++r) {
    if (r == pinned || up_seq_[r] <= s.up_seen || (by_group && r / group_size_ == own_group))
      continue;
    if (by_group ? !group_live_locked(r) : !dead_[r].empty())
      continue;
    if (inflight_[r] >= inflight_[pinned])
      continue;
    if (best < 0 || inflight_[r] < inflight_[best])
      best = r;
  }
  return best;
}

void NodeRouterPolicy::note_first_byte(const std::string &key, int copy) {
  if (key.empty())
    return;
  std::lock_guard<std::mutex> lk(mu_);
  auto it = sessions_.find(key);
  if (it != sessions_.end() && it->second.copy == copy)
    it->second.warm = true;
}

namespace {
double steady_now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
std::string join_ints(const std::vector<int> &v) {
  std::string out;
  for (const int x : v)
    out += (out.empty() ? "" : ",") + std::to_string(x);
  return out;
}
} // namespace
// F2.3 bounded FIFO holding. Every path takes hold_mu_ first, then mu_ (that
// order, everywhere), so a grant's decide_session_locked placement + admission
// is atomic against settles, probes and other decisions; no lock is ever held
// across network IO.
int64_t NodeRouterPolicy::seat_total_locked() const {
  int64_t total = 0;
  for (int r = 0; r < copies_; ++r)
    if (seat_budget_[r])
      total += *seat_budget_[r];
  return total;
}

int64_t NodeRouterPolicy::resident_total_locked() const {
  // residents_ is per copy (F2.1): the sum is the node's resident conversations.
  int64_t total = 0;
  for (const int n : residents_)
    total += n;
  return total;
}

bool NodeRouterPolicy::hold_queued_locked(uint64_t hold_id) const {
  for (const HeldTicket &h : holds_)
    if (h.id == hold_id)
      return true;
  return false;
}

bool NodeRouterPolicy::hold_head_locked(uint64_t hold_id) const {
  return !holds_.empty() && holds_.front().id == hold_id;
}

void NodeRouterPolicy::hold_erase_locked(uint64_t hold_id) {
  for (auto it = holds_.begin(); it != holds_.end(); ++it)
    if (it->id == hold_id) {
      holds_.erase(it);
      return;
    }
}

std::string NodeRouterPolicy::hold_head_key() const {
  std::lock_guard<std::mutex> lk(hold_mu_);
  return holds_.empty() ? std::string() : holds_.front().key;
}

int64_t NodeRouterPolicy::active_forwards_locked() const {
  int64_t active = 0;
  for (const int n : inflight_)
    active += n;
  return active;
}

NodeRoute NodeRouterPolicy::decide_session_held(const std::string &key, uint64_t hold_id,
                                                double now_s, int64_t prompt_chars) {
  // Keyless, flag-off, or no ticket minted for this request: plain placement.
  // A 0 ticket would otherwise add a queue entry that can never be granted.
  if (key.empty() || !seats_enabled_ || hold_id == 0)
    return decide_session(key, now_s, prompt_chars);
  std::unique_lock<std::mutex> hold_lk(hold_mu_);
  if (holds_stopped_) {
    NodeRoute out;
    out.reason = "held-stopped";
    return out;
  }
  const double now_steady = steady_now_s();
  const bool queued = hold_id != 0 && hold_queued_locked(hold_id);
  std::lock_guard<std::mutex> lk(mu_);
  now_s = resolve_now_locked(now_s);
  const NodeRoute placement = decide_session_locked(key, now_s, prompt_chars);
  // Direct categories, never queued behind anyone: a resident turn (its rank
  // is never pre-empted), a legacy fallback placement (a mixed-version rank
  // without a budget), a dead-pin reroute, and a refusal (copy < 0).
  const bool seated =
      seats_usable_locked() && placement.copy >= 0 &&
      (placement.reason == "session-new" || placement.reason == "session-repin" ||
       placement.reason == "session-group-held") &&
      !resident_on_locked(key, placement.copy);
  const bool capacity_ok =
      placement.copy >= 0 && (seat_free_locked(placement.copy) > 0 ||
                              resident_on_locked(key, placement.copy));
  auto grant = [&]() -> NodeRoute {
    if (queued) {
      // F2.8: the wait a ticket actually spent queued.
      ++holds_granted_;
      hold_waits_ms_.push_back((now_steady - hold_enqueued_locked(hold_id)) * 1000.0);
      if (hold_waits_ms_.size() > kHoldSamples)
        hold_waits_ms_.pop_front();
      hold_erase_locked(hold_id);
    }
    hold_gen_.fetch_add(1);
    hold_cv_.notify_all();
    NodeRoute out = admit_route_locked(placement, key, now_s, prompt_chars);
    out.hold_gen = hold_gen_.load();
    return out;
  };
  if (!seated)
    return grant();
  // A seated new/repin/group-held placement: the FIFO owns fairness. Only the
  // head is granted when its rank has capacity; while anyone waits, a session
  // whose rank has a free seat still joins the queue, because otherwise the
  // freed seat would go to whichever caller happened to arrive next.
  if (queued && hold_head_locked(hold_id) && capacity_ok)
    return grant();
  if (!queued && capacity_ok && holds_.empty())
    return grant(); // no queue and a seat is free: plain admission
  const bool worker_allows =
      hold_threads_ > kHoldReserve &&
      active_forwards_locked() + static_cast<int64_t>(holds_.size()) +
              (queued ? 0 : 1) <=
          hold_threads_ - kHoldReserve;
  if (!worker_allows) {
    // The worker budget is checked at ENQUEUE only (plan F2.3). A waiter that
    // is already queued keeps its place; evicting whoever re-checks first
    // would answer the FIFO head with 503 while newer waiters survived.
    if (queued) {
      NodeRoute out;
      out.reason = "held";
      out.hold_gen = hold_gen_.load();
      return out;
    }
    ++seat_overflows_; // F2.8
    NodeRoute out;
    out.reason = "held-overflow";
    return out;
  }
  if (!queued)
    holds_.push_back({hold_id, key, now_steady});
  hold_gen_.fetch_add(1);
  hold_cv_.notify_all();
  NodeRoute out;
  out.reason = "held";
  out.hold_gen = hold_gen_.load();
  return out;
}

bool NodeRouterPolicy::wait_for_hold_change(double deadline_s, uint64_t seen_gen) {
  std::unique_lock<std::mutex> hold_lk(hold_mu_);
  if (holds_stopped_)
    return false;
  // The predicate turns a settle that landed between the decision and this
  // call into a wakeup instead of a lost notification.
  const bool changed = hold_cv_.wait_until(
      hold_lk,
      std::chrono::steady_clock::now() +
          std::chrono::milliseconds(
              static_cast<long long>((deadline_s - steady_now_s()) * 1000.0)),
      [&] { return hold_gen_.load() != seen_gen || holds_stopped_; });
  return changed && !holds_stopped_ && steady_now_s() < deadline_s;
}

// Wakes every waiter. The bump happens under hold_mu_ -- the mutex a waiter
// holds while it evaluates its predicate -- so a waiter cannot read the old
// generation and then block before this bump lands. callers arrive here with
// mu_ released, so the hold_mu_ -> mu_ order is not inverted.
void NodeRouterPolicy::bump_holds() {
  {
    std::lock_guard<std::mutex> hold_lk(hold_mu_);
    hold_gen_.fetch_add(1);
  }
  hold_cv_.notify_all();
}

void NodeRouterPolicy::cancel_held(uint64_t hold_id, bool timed_out) {
  if (hold_id == 0)
    return;
  std::lock_guard<std::mutex> hold_lk(hold_mu_);
  if (timed_out && hold_queued_locked(hold_id)) {
    ++seat_timeouts_;
    hold_waits_ms_.push_back((steady_now_s() - hold_enqueued_locked(hold_id)) * 1000.0);
    if (hold_waits_ms_.size() > kHoldSamples)
      hold_waits_ms_.pop_front();
  }
  hold_erase_locked(hold_id);
  hold_gen_.fetch_add(1);
  hold_cv_.notify_all();
}

void NodeRouterPolicy::set_hold_limits(int64_t http_threads) {
  std::lock_guard<std::mutex> hold_lk(hold_mu_);
  hold_threads_ = http_threads;
}

size_t NodeRouterPolicy::held_count() const {
  std::lock_guard<std::mutex> hold_lk(hold_mu_);
  return holds_.size();
}

double NodeRouterPolicy::hold_enqueued_locked(uint64_t hold_id) const {
  for (const HeldTicket &h : holds_)
    if (h.id == hold_id)
      return h.enqueued_s;
  return steady_now_s();
}

NodeRouterPolicy::HoldStats NodeRouterPolicy::hold_stats() const {
  std::lock_guard<std::mutex> hold_lk(hold_mu_);
  HoldStats out;
  out.held = static_cast<int64_t>(holds_.size());
  out.granted = holds_granted_;
  out.seat_timeouts = seat_timeouts_;
  out.seat_overflows = seat_overflows_;
  if (!hold_waits_ms_.empty()) {
    std::vector<double> v(hold_waits_ms_.begin(), hold_waits_ms_.end());
    std::sort(v.begin(), v.end());
    out.wait_p50_ms = v[(v.size() - 1) / 2];      // nearest rank
    out.wait_p99_ms = v[(v.size() - 1) * 99 / 100];
  }
  return out;
}

double NodeRouterPolicy::held_since_s(uint64_t hold_id) const {
  if (hold_id == 0)
    return -1.0;
  std::lock_guard<std::mutex> hold_lk(hold_mu_);
  for (const HeldTicket &h : holds_)
    if (h.id == hold_id)
      return h.enqueued_s;
  return -1.0;
}

void NodeRouterPolicy::stop_holds() {
  std::lock_guard<std::mutex> hold_lk(hold_mu_);
  holds_stopped_ = true;
  holds_.clear();
  hold_gen_.fetch_add(1);
  hold_cv_.notify_all();
}

void NodeRouterPolicy::arm_ready_gate(double deadline_s, double now_s) {
  if (copies_ < 2)
    return; // one copy: "every copy up" is what /v1/models already checks
  std::lock_guard<std::mutex> lk(mu_);
  gate_start_s_ = now_s < 0 ? steady_now_s() : now_s;
  gate_deadline_s_ = deadline_s;
  ready_.store(false, std::memory_order_release);
}

std::string NodeRouterPolicy::waiting_list_locked() const {
  std::vector<int> waiting;
  for (int r = 0; r < copies_; ++r)
    if (!ever_up_[r] && !exited_[r])
      waiting.push_back(r);
  return join_ints(waiting);
}

bool NodeRouterPolicy::check_ready(double now_s) {
  if (ready())
    return true;
  if (now_s < 0)
    now_s = steady_now_s();
  std::lock_guard<std::mutex> lk(mu_);
  if (ready())
    return true;
  int up = 0;
  std::vector<int> missing, exited;
  for (int r = 0; r < copies_; ++r) {
    if (ever_up_[r])
      ++up;
    else if (exited_[r])
      exited.push_back(r);
    else
      missing.push_back(r);
  }
  const std::string of = std::to_string(up) + " of " + std::to_string(copies_) + " copies UP";
  const double waited = now_s - gate_start_s_;
  const std::string after = " after " + std::to_string(static_cast<long>(waited)) + " s";
  const std::string gone = exited.empty() ? std::string()
                                          : "; copies " + join_ints(exited) +
                                                " exited before they came UP";
  if (up > 0 && missing.empty()) {
    ready_.store(true, std::memory_order_release);
    log_line("ready: " + of + after + gone);
    return true;
  }
  const bool past_deadline = !(waited < gate_deadline_s_); // also for a NaN deadline
  if (up > 0 && past_deadline) {
    ready_.store(true, std::memory_order_release);
    log_line("WARNING ready at the start-up deadline (" +
             std::to_string(static_cast<long>(gate_deadline_s_)) + " s) with only " + of +
             "; copies " + join_ints(missing) + " never came UP" + gone);
    return true;
  }
  if (up == 0 && past_deadline && !no_copy_warned_) {
    no_copy_warned_ = true;
    log_line("WARNING the start-up deadline (" +
             std::to_string(static_cast<long>(gate_deadline_s_)) +
             " s) passed with no copy UP; still not ready" + gone);
  }
  if (up != last_up_logged_) {
    last_up_logged_ = up;
    log_line("starting: " + of + "; waiting for copies " + join_ints(missing) + gone);
  }
  return false;
}

void NodeRouterPolicy::mark_exited(int copy) {
  std::lock_guard<std::mutex> lk(mu_);
  if (copy < 0 || copy >= copies_ || exited_[copy])
    return;
  exited_[copy] = true;
  if (!ready() && !ever_up_[copy])
    log_line("copy " + std::to_string(copy) +
             " exited before it came UP; the start-up gate no longer waits for it");
}

std::string NodeRouterPolicy::readiness_text(double now_s) const {
  if (now_s < 0)
    now_s = steady_now_s();
  std::lock_guard<std::mutex> lk(mu_);
  int up = 0;
  for (int r = 0; r < copies_; ++r)
    up += ever_up_[r] ? 1 : 0;
  const double left = gate_deadline_s_ - (now_s - gate_start_s_);
  return std::to_string(up) + " of " + std::to_string(copies_) +
         " copies up; waiting for copies " + waiting_list_locked() +
         "; start-up deadline in " + std::to_string(static_cast<long>(left > 0 ? left : 0)) +
         " s";
}

json NodeRouterPolicy::readiness() const {
  std::lock_guard<std::mutex> lk(mu_);
  json waiting = json::array(), exited = json::array();
  int up = 0;
  for (int r = 0; r < copies_; ++r) {
    up += ever_up_[r] ? 1 : 0;
    if (!ever_up_[r] && !exited_[r])
      waiting.push_back(r);
    if (exited_[r])
      exited.push_back(r);
  }
  return {{"ready", ready()}, {"up", up}, {"copies", copies_}, {"waiting", waiting},
          {"exited", exited}};
}

std::string NodeRouterPolicy::first_down_locked(int copy) const {
  const int first = (copy / group_size_) * group_size_;
  for (int r = first; r < first + group_size_; ++r)
    if (!dead_[r].empty())
      return "rank " + std::to_string(r) + ": " + dead_[r];
  return "";
}

bool NodeRouterPolicy::group_live_locked(int copy) const {
  const int first = (copy / group_size_) * group_size_;
  for (int r = first; r < first + group_size_; ++r)
    if (!dead_[r].empty())
      return false;
  return true;
}

// tnd.ep_router.pick over the ranks of fully live groups: the least pending
// prompt work, then the fewest in flight, among the ranks within `slack`
// requests of the least busy one (every rank when `slack` < 0). -1 when no
// group is live.
//
// A chat stays on its rank for its whole life, so an exact tie goes to the rank
// holding the fewest live pins: chats that arrive one at a time on idle ranks
// spread instead of all landing on one. Still tied: the highest sha1(key#rank)
// among the tied ranks, so no rank is preferred and a key always resolves the
// same way. A keyless request takes the first tied rank from keyless_start_,
// which decide_load moves on once per decision.
int NodeRouterPolicy::load_pick_locked(int slack, const std::string &key) const {
  int floor = -1;
  for (int r = 0; r < copies_; ++r)
    if (group_live_locked(r) && (floor < 0 || inflight_[r] < floor))
      floor = inflight_[r];
  if (floor < 0)
    return -1;
  const auto score = [&key](int r) { return node_sha1_u64_be(key + "#" + std::to_string(r)); };
  int best = -1;
  uint64_t best_score = 0;
  bool scored = false; // best_score is computed only once a tie needs it
  for (int i = 0; i < copies_; ++i) {
    const int r = key.empty() ? (keyless_start_ + i) % copies_ : i;
    if (!group_live_locked(r) || (slack >= 0 && inflight_[r] - floor > slack))
      continue;
    if (best >= 0) {
      const auto mine = std::make_tuple(pending_[r], inflight_[r], pins_[r]);
      const auto theirs = std::make_tuple(pending_[best], inflight_[best], pins_[best]);
      if (theirs < mine)
        continue;
      if (mine == theirs) {
        if (key.empty())
          continue;
        if (!scored) {
          best_score = score(best);
          scored = true;
        }
        const uint64_t s = score(r);
        if (s <= best_score)
          continue;
        best_score = s;
        best = r;
        continue;
      }
    }
    best = r;
    scored = false;
  }
  return best;
}

NodeRoute NodeRouterPolicy::decide_load(const std::string &key, int64_t prompt_chars,
                                        double now_s) {
  prompt_chars = std::max<int64_t>(0, prompt_chars);
  std::lock_guard<std::mutex> lk(mu_);
  now_s = resolve_now_locked(now_s);
  // Pins count toward ties only while live: drop those idle past the TTL.
  while (!lru_.empty()) {
    auto old = sessions_.find(lru_.front());
    if (!(now_s - old->second.last_seen > session_ttl_s_)) // the lookup's test, also for a NaN TTL
      break;
    unpin_locked(old);
  }
  NodeRoute out;
  auto it = key.empty() ? sessions_.end() : sessions_.find(key);
  if (it != sessions_.end() && now_s - it->second.last_seen > session_ttl_s_) {
    unpin_locked(it); // the sweep stops early when a caller passes times out of order
    it = sessions_.end();
  }
  int64_t charge = prompt_chars;
  if (it != sessions_.end()) {
    const int pinned = it->second.copy;
    out.hashed = pinned;
    const int cold = group_live_locked(pinned)
                         ? cold_repin_target_locked(it->second, pinned, /*by_group=*/true)
                         : -1;
    if (cold >= 0) {
      out.copy = cold; // nothing cached on the old rank: the whole prompt is new work
      out.reason = "load-cold-repin";
    } else if (group_live_locked(pinned)) {
      // Only the turn's new text is work the pinned rank is expected to do.
      out.copy = pinned;
      out.reason = "session";
      charge = std::max<int64_t>(0, prompt_chars - it->second.last_chars);
    } else if (on_dead_ == OnDead::kFail) {
      out.reason = "dead-excluded"; // the pin stays: the chat returns once the group is live
      out.why = first_down_locked(pinned);
      return out;
    } else {
      out.copy = load_pick_locked(active_slack_, key);
      out.reason = out.copy < 0 ? "none-live" : "dead-rerouted";
      if (out.copy < 0)
        out.why = first_down_locked(pinned);
    }
  } else {
    out.copy = load_pick_locked(active_slack_, key);
    if (out.copy < 0) {
      for (int r = 0; r < copies_; ++r)
        if (!dead_[r].empty()) {
          out.hashed = r;
          break;
        }
      out.reason = "not-ready";
      out.why = first_down_locked(out.hashed);
      return out;
    }
    out.hashed = out.copy;
    out.reason = key.empty() ? "load-keyless" : "load-new";
    out.window_override = active_slack_ >= 0 && load_pick_locked(kNoActiveSlack, key) != out.copy;
    if (key.empty()) // after both picks, so both saw the same start
      keyless_start_ = (keyless_start_ + 1) % copies_;
  }
  if (out.copy < 0)
    return out;
  if (!key.empty()) {
    pin_locked(key, out.copy, now_s);
    sessions_.at(key).last_chars = prompt_chars;
  }
  snapshot_locked(out, true);
  out.seat_id = admit_locked(out.copy, key, !key.empty());
  active_ = true;
  pending_[out.copy] += charge;
  out.charged = charge;
  return out;
}

void NodeRouterPolicy::clear_pending(int copy, int64_t chars) {
  std::lock_guard<std::mutex> lk(mu_);
  // No clamp at zero: a double clear must show up as negative pending in tests.
  if (copy >= 0 && copy < copies_)
    pending_[copy] -= chars;
}

json NodeRouterPolicy::load_state() const {
  std::lock_guard<std::mutex> lk(mu_);
  json groups = json::array();
  bool ready = false;
  for (int g = 0; g < copies_ / group_size_; ++g) {
    const bool live = group_live_locked(g * group_size_);
    ready = ready || live;
    groups.push_back({{"group", g},
                      {"first_rank", g * group_size_},
                      {"ranks", group_size_},
                      {"live", live}});
  }
  json pending = json::array();
  json pins = json::array();
  for (int r = 0; r < copies_; ++r) {
    pending.push_back(pending_[r]);
    pins.push_back(pins_[r]);
  }
  return {{"ready", ready},
          {"groups", groups},
          {"pending_prompt_chars", pending},
          {"live_pins", pins}};
}

size_t NodeRouterPolicy::session_count() const {
  std::lock_guard<std::mutex> lk(mu_);
  return sessions_.size();
}

std::vector<int> NodeRouterPolicy::live_pins() const {
  std::lock_guard<std::mutex> lk(mu_);
  return pins_;
}

std::vector<int> NodeRouterPolicy::live_residents(double now_s) const {
  std::lock_guard<std::mutex> lk(mu_);
  now_s = resolve_now_locked(now_s);
  sweep_expired_sessions_locked(now_s);
  expire_idle_residents_locked(now_s);
  return residents_;
}

int NodeRouterPolicy::hash_of(const std::string &key) const {
  int best = 0;
  uint64_t best_score = 0;
  bool have = false;
  for (int r = 0; r < copies_; ++r) {
    const uint64_t score = node_sha1_u64_be(key + "#" + std::to_string(r));
    if (!have || score > best_score) {
      best = r;
      best_score = score;
      have = true;
    }
  }
  return best;
}

int NodeRouterPolicy::least_loaded_outside_group_locked(int pinned) const {
  const int own_group = pinned / group_size_;
  int best = -1;
  for (int r = 0; r < copies_; ++r) {
    if (r / group_size_ == own_group || !group_live_locked(r))
      continue;
    if (best < 0 || inflight_[r] < inflight_[best])
      best = r;
  }
  return best;
}

int NodeRouterPolicy::least_loaded_live_locked() const {
  int best = -1;
  for (int r = 0; r < copies_; ++r) {
    if (!fallback_eligible_locked(r))
      continue;
    if (best < 0 || inflight_[r] < inflight_[best])
      best = r;
  }
  return best;
}

NodeRoute NodeRouterPolicy::decide(const std::string &key) {
  std::lock_guard<std::mutex> lk(mu_);
  NodeRoute out;
  out.hashed = hash_of(key);
  if (!dead_[out.hashed].empty()) {
    if (on_dead_ == OnDead::kFail) {
      out.reason = "dead-excluded";
      return out;
    }
    out.copy = least_loaded_live_locked();
    out.reason = out.copy < 0 ? "none-live" : "dead-rerouted";
    if (out.copy >= 0) {
      snapshot_locked(out, false);
      out.seat_id = admit_locked(out.copy, "", false);
      active_ = true;
    }
    return out;
  }
  std::vector<int> live;
  for (int r = 0; r < copies_; ++r)
    if (dead_[r].empty())
      live.push_back(inflight_[r]);
  std::sort(live.begin(), live.end());
  // statistics.median: the mean of the two middle values for an even count.
  const size_t m = live.size();
  const double median = (m % 2) ? live[m / 2] : 0.5 * (live[m / 2 - 1] + live[m / 2]);
  out.copy = out.hashed;
  out.reason = "hash";
  if (inflight_[out.hashed] >= shed_floor_ &&
      inflight_[out.hashed] > watermark_ * median) {
    const int least = least_loaded_live_locked();
    if (least >= 0 && inflight_[least] < inflight_[out.hashed]) {
      out.copy = least;
      out.reason = "fallback";
    }
  }
  snapshot_locked(out, false);
  out.seat_id = admit_locked(out.copy, "", false);
  active_ = true;
  return out;
}

void NodeRouterPolicy::settle(uint64_t seat_id, double now_s) {
  bool had = false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    had = unsettled_seats_.count(seat_id) > 0;
    settle_locked(seat_id, resolve_now_locked(now_s), nullptr);
  }
  if (had)
    bump_holds(); // F2.3: a seat freed; held waiters re-check
}

void NodeRouterPolicy::settle(int copy, uint64_t seat_id, double now_s) {
  bool had = false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    had = unsettled_seats_.count(seat_id) > 0;
    settle_locked(seat_id, resolve_now_locked(now_s), &copy);
  }
  if (had)
    bump_holds(); // F2.3: a seat freed; held waiters re-check
}

void NodeRouterPolicy::settle_locked(uint64_t seat_id, double now_s, const int *expected_copy) {
  auto ticket = unsettled_seats_.find(seat_id);
  if (ticket == unsettled_seats_.end())
    return;
  SeatEntry entry = std::move(ticket->second);
  unsettled_seats_.erase(ticket);
  if (expected_copy && *expected_copy != entry.copy)
    log_line("WARNING settle ticket copy mismatch: expected " + std::to_string(*expected_copy) +
             ", admitted " + std::to_string(entry.copy));
  --inflight_[entry.copy];
  if (entry.key.empty())
    return;
  auto it = resident_sessions_.find(entry.key);
  auto &session = it->second;
  auto &state = session.by_copy[entry.copy];
  session.last_settle_any_s = now_s;
  state.last_settle_s = now_s;
  --state.unsettled;
  if (!state.unsettled) {
    if (inter_turn_gap_ema_s_ < 0 || sessions_.find(entry.key) == sessions_.end()) {
      --residents_[entry.copy];
      state.counted = false;
    } else {
      idle_residents_.push_back({now_s, entry.key, entry.copy});
      state.idle_it = std::prev(idle_residents_.end());
      state.in_idle_list = true;
    }
  }
  if (sessions_.find(entry.key) == sessions_.end()) {
    bool active = false;
    for (const auto &s : session.by_copy)
      active = active || s.unsettled > 0;
    if (!active)
      resident_sessions_.erase(it);
  }
  expire_idle_residents_locked(now_s);
}

uint64_t NodeRouterPolicy::admit_locked(int copy, const std::string &key, bool is_session) {
  const double now_s = resolve_now_locked(-1.0);
  expire_idle_residents_locked(now_s);
  ++inflight_[copy];
  const uint64_t id = ++seat_seq_;
  SeatEntry entry{copy, is_session ? key : std::string()};
  if (!entry.key.empty()) {
    auto &session = resident_sessions_[entry.key];
    if (session.by_copy.empty())
      session.by_copy.resize(copies_);
    bool active = false;
    for (const auto &s : session.by_copy)
      active = active || s.unsettled > 0;
    // The idle rule's gap is REPLY TO NEXT TURN (scheduler_core.h:1655-1660),
    // not finish to finish: measure it here, at the first admission that does
    // not overlap an unsettled turn, from the session's previous reply. A
    // generation duration thus never inflates residency.
    if (!active && session.last_settle_any_s >= 0 && now_s >= session.last_settle_any_s) {
      const double gap = now_s - session.last_settle_any_s;
      inter_turn_gap_ema_s_ = inter_turn_gap_ema_s_ < 0
                                  ? gap
                                  : inter_turn_gap_ema_s_ + (gap - inter_turn_gap_ema_s_) / 16.0;
    }
    auto &state = session.by_copy[copy];
    if (state.in_idle_list) {
      idle_residents_.erase(state.idle_it);
      state.in_idle_list = false;
    }
    if (!state.counted) {
      ++residents_[copy];
      state.counted = true;
    }
    ++state.unsettled;
  }
  unsettled_seats_.emplace(id, std::move(entry));
  return id;
}

void NodeRouterPolicy::note_done(int copy, bool ok) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    active_ = true; // a refusal ended a request too, with no rank to charge
    if (copy >= 0 && copy < copies_) {
      ++done_[copy];
      errors_[copy] += ok ? 0 : 1;
    }
  }
  // Its sockets are closed or closing: a forward waiting for a descriptor can try again.
  std::lock_guard<std::mutex> lk(ended_mu_);
  ended_cv_.notify_all();
}

void NodeRouterPolicy::note_local_socket_error() {
  local_socket_errors_.fetch_add(1);
  std::lock_guard<std::mutex> lk(mu_);
  active_ = true;
}

void NodeRouterPolicy::wait_for_a_request_to_end(int max_ms) {
  std::unique_lock<std::mutex> lk(ended_mu_);
  ended_cv_.wait_for(lk, std::chrono::milliseconds(max_ms));
}

std::string NodeRouterPolicy::stats_line(double now_s) {
  if (now_s < 0)
    now_s = std::chrono::duration<double>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count();
  // Read BEFORE mu_ is taken: hold_stats() takes hold_mu_, and the router's
  // lock order is hold_mu_ -> mu_, never the reverse.
  const HoldStats hs = hold_stats();
  std::lock_guard<std::mutex> lk(mu_);
  if (last_stats_s_ < 0)
    last_stats_s_ = now_s;
  if (now_s - last_stats_s_ < kStatsIntervalS)
    return "";
  last_stats_s_ = now_s;
  if (!active_)
    return "";
  std::string line = "stats ranks=";
  for (int r = 0; r < copies_; ++r) {
    line += (r ? "," : "") + std::to_string(r) + ":" + std::to_string(inflight_[r]) + "/" +
            std::to_string(pending_[r]) + "/" + std::to_string(done_[r]) + "/" +
            std::to_string(errors_[r]);
    done_[r] = errors_[r] = 0;
  }
  // Appended, so a reader of the older line (stats ranks=...) still matches.
  const uint64_t local = local_socket_errors_.load();
  if (local != local_logged_)
    line += " router_local_socket_errors=" + std::to_string(local) + " (+" +
            std::to_string(local - local_logged_) + ")";
  local_logged_ = local;
  // F2.8, and only when seats are on: the default deployment's line stays
  // byte-identical to what operators and their parsers already match.
  if (seats_enabled_) {
    line += " seats=" + std::to_string(seat_total_locked());
    line += " residents=" + std::to_string(resident_total_locked());
    line += " held=" + std::to_string(hs.held);
    line += " hold_ms_p50=" + std::to_string(static_cast<long long>(hs.wait_p50_ms));
    line += " hold_ms_p99=" + std::to_string(static_cast<long long>(hs.wait_p99_ms));
    line += " seat_timeouts=" + std::to_string(hs.seat_timeouts);
    line += " seat_overflows=" + std::to_string(hs.seat_overflows);
    line += " holds_granted=" + std::to_string(hs.granted);
  }
  active_ = false;
  return line;
}

void NodeRouterPolicy::mark_dead(int copy, const std::string &why) {
  std::lock_guard<std::mutex> lk(mu_);
  if (copy < 0 || copy >= copies_)
    return;
  const bool was_alive = dead_[copy].empty();
  dead_[copy] = why.empty() ? "down" : why;
  if (was_alive)
    log_line("copy " + std::to_string(copy) + " DOWN: " + dead_[copy]);
  seat_budget_[copy].reset();
  host_free_seats_[copy] = 0;
}

void NodeRouterPolicy::mark_alive(int copy) {
  std::lock_guard<std::mutex> lk(mu_);
  if (copy < 0 || copy >= copies_)
    return;
  mark_alive_locked(copy);
}

void NodeRouterPolicy::probe_alive_with_load(int copy, bool reported, int64_t seats,
                                            int64_t host_seats) {
  std::lock_guard<std::mutex> lk(mu_);
  if (copy < 0 || copy >= copies_)
    return;
  set_seat_budget_locked(copy, reported, seats, host_seats);
  mark_alive_locked(copy);
}

void NodeRouterPolicy::mark_alive_locked(int copy) {
  // A copy that starts out live (prefix and session routing) has not come UP
  // until a probe says so: only this call counts for the start-up gate.
  ever_up_[copy] = true;
  if (dead_[copy].empty())
    return;
  dead_[copy].clear();
  up_seq_[copy] = ++up_events_;
  log_line("copy " + std::to_string(copy) + " UP");
}

bool NodeRouterPolicy::is_dead(int copy) const {
  std::lock_guard<std::mutex> lk(mu_);
  return copy >= 0 && copy < copies_ && !dead_[copy].empty();
}

int NodeRouterPolicy::live() const {
  std::lock_guard<std::mutex> lk(mu_);
  int n = 0;
  for (const auto &d : dead_)
    n += d.empty() ? 1 : 0;
  return n;
}

json NodeRouterPolicy::health() const {
  std::lock_guard<std::mutex> lk(mu_);
  json ranks = json::array();
  int live = 0, total = 0;
  for (int r = 0; r < copies_; ++r) {
    const bool alive = dead_[r].empty();
    live += alive ? 1 : 0;
    total += inflight_[r];
    ranks.push_back({{"rank", r}, {"alive", alive}, {"inflight", inflight_[r]},
                     {"detail", dead_[r]}});
  }
  return {{"status", live == copies_ ? "ok" : (live ? "degraded" : "down")},
          {"world", copies_},
          {"live", live},
          {"inflight_total", total},
          {"router_local_socket_errors", local_socket_errors_.load()},
          {"ranks", ranks}};
}

// ---------------------------------------------------------------------------
// Server
// ---------------------------------------------------------------------------

namespace {

// The upstream requests in flight, each registered as a function that breaks its blocked read.
// NodeRouter::stop() runs them all. Without it a server thread waiting on a copy that never
// answers stays in recv() for the whole I/O timeout (1,800 s), the thread pool's join waits for
// that thread, and the process stays alive: with a stream whose copy sent nothing, a stream
// that stalled after its first chunk, or a buffered request, `tnd-node-router` was still
// running 45 s after SIGTERM (2026-11-22, macOS arm64, the 20 s self-exit removed).
class InflightCuts {
public:
  using Id = uint64_t;

  // 0 once close() ran: the router is stopping and the request must not start.
  Id add(std::function<void()> cut) {
    std::lock_guard<std::mutex> lk(mu_);
    if (closed_)
      return 0;
    const Id id = ++last_id_;
    cuts_.emplace(id, std::make_shared<std::function<void()>>(std::move(cut)));
    return id;
  }
  void remove(Id id) {
    std::lock_guard<std::mutex> lk(mu_);
    cuts_.erase(id);
  }
  // From now on add() refuses.
  void close() {
    std::lock_guard<std::mutex> lk(mu_);
    closed_ = true;
  }
  bool closed() const {
    std::lock_guard<std::mutex> lk(mu_);
    return closed_;
  }
  size_t size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cuts_.size();
  }
  // Runs every registered cut once. The cuts run outside the lock: httplib::Client::stop()
  // waits for a connect in progress (up to connect_timeout_s), and a handler that is starting
  // or ending a request must not wait behind it.
  void cut_all() {
    std::vector<std::shared_ptr<std::function<void()>>> snapshot;
    {
      std::lock_guard<std::mutex> lk(mu_);
      snapshot.reserve(cuts_.size());
      for (const auto &kv : cuts_)
        snapshot.push_back(kv.second);
    }
    for (const auto &cut : snapshot)
      (*cut)();
  }

private:
  mutable std::mutex mu_;
  bool closed_ = false;
  Id last_id_ = 0;
  std::unordered_map<Id, std::shared_ptr<std::function<void()>>> cuts_;
};

// Holds one registration in an InflightCuts for as long as the request runs. release() is
// idempotent, so a request may end it early and the destructor stays a no-op.
class CutGuard {
public:
  CutGuard(InflightCuts &reg, std::function<void()> cut) : reg_(&reg), id_(reg.add(std::move(cut))) {}
  CutGuard(const CutGuard &) = delete;
  CutGuard &operator=(const CutGuard &) = delete;
  ~CutGuard() { release(); }
  // False: the router was already stopping, nothing was registered.
  explicit operator bool() const { return id_ != 0; }
  void release() {
    if (id_ != 0)
      reg_->remove(id_);
    id_ = 0;
  }

private:
  InflightCuts *reg_;
  InflightCuts::Id id_;
};

// A buffered (non-stream) forward: `cli` is the handler's own client while Post() runs, and a
// cut from another thread shuts its socket so the Post() returns.
// One buffered forward, run off the worker thread so the worker can peek at
// its client while the copy is still thinking (the same reason streams have a
// reader thread).
struct UnaryForward {
  std::mutex mu;
  std::condition_variable cv;
  httplib::Result r;
  bool done = false;
  bool client_gone = false;
  int retries = 0;
  int errno_after = 0; // errno after the last send: EMFILE vs a refused connect
};

struct ClientRef {
  std::mutex mu;
  httplib::Client *cli = nullptr;
  void set(httplib::Client *c) {
    std::lock_guard<std::mutex> lk(mu);
    cli = c;
  }
  void cut() {
    std::lock_guard<std::mutex> lk(mu);
    if (cli != nullptr)
      cli->stop();
  }
};

} // namespace

struct NodeRouter::Impl {
  // ClientSocketServer: a worker can peek at its own client's socket, which the
  // plain httplib::Server does not allow before a content provider exists.
  // ClientSocketServer: a worker can peek at its own client's socket, which the
  // plain httplib::Server does not allow before a content provider exists.
  ClientSocketServer srv;
  std::vector<std::pair<std::string, int>> ups;
  int bound_port = -1;
  InflightCuts cuts;
  // One per copy: probes of a copy run one at a time, and `last_ok` is when the last passing
  // probe started. A forward whose connect failed before that instant needs no probe of its own.
  struct ProbeSlot {
    std::mutex mu;
    std::chrono::steady_clock::time_point last_ok{};
    int unanswered = 0; // consecutive probes the copy took but did not answer
  };
  std::unique_ptr<ProbeSlot[]> probes;
  // One ticket per client request for the F2.3 hold queue (like seat_id for
  // admissions): two turns of one session must not share a deadline.
  std::atomic<uint64_t> next_hold_id{0};
  std::mutex loads_mu;
  std::vector<RankLoad> loads;
};

namespace {

// What the proxy does after a forward failed before the copy's status line.
enum class AfterFault {
  kRetry,    // try again; the attempt does not count
  kNext,     // the next attempt (another copy when rerouting), or 502 after the last
  kAnswered, // the client already has its answer
};

// How a forward failed before the copy sent a status line.
enum class ForwardFault {
  kLocal,        // the router could not open a socket: EMFILE, ENFILE, ENOBUFS, ENOMEM
  kConnect,      // the connect did not reach a listening copy (refused, timed out)
  kAfterConnect, // connected, then the read or write failed
};

// cpp-httplib 0.18.3 reports a failed socket() and a refused connect() alike, as
// Error::Connection (detail::create_client_socket); only errno tells them apart. `err` is errno
// read right after the call. A stale errno is not trusted alone: the router also tries to open a
// socket itself.
ForwardFault classify_forward_fault(httplib::Error e, int err) {
  if (e == httplib::Error::Connection)
    return (local_socket_errno(err) || local_socket_exhausted()) ? ForwardFault::kLocal
                                                                  : ForwardFault::kConnect;
  if (e == httplib::Error::ConnectionTimeout)
    return ForwardFault::kConnect;
  return ForwardFault::kAfterConnect;
}

// One upstream stream, read on its own thread and drained by the server's
// chunked content provider. The status line arrives first (response_handler),
// so a copy that refuses the connection is detected before any byte reaches
// the client -- and the request can still go to another copy.
struct UpstreamStream {
  std::mutex mu;
  std::condition_variable cv;
  std::deque<std::string> chunks;
  bool have_headers = false;
  bool done = false;
  bool client_gone = false;
  bool write_failed = false; // a write to the client failed: it hung up
  int status = 0;
  std::string content_type;
  std::string retry_after; // the copy's Retry-After header, "" when it sent none
  std::string error;
  httplib::Error error_code = httplib::Error::Success;
  int error_errno = 0; // errno right after the failed send
  std::thread reader;
  // The reader's client while its request runs, so another thread can cut the
  // upstream connection (httplib::Client::stop is safe to call from another
  // thread). Guarded by mu.
  httplib::Client *cli = nullptr;

  // The client hung up: stop forwarding and close the upstream connection now,
  // so the copy sees the close and aborts the request. Without the stop() the
  // reader would sit in recv() until the copy's next byte, or until the I/O
  // timeout when the request is still queued (2026-11-17: 1,804 s). Call with
  // mu held.
  void abandon_locked() {
    client_gone = true;
    if (cli != nullptr)
      cli->stop();
  }
};

// F2.4 header parsing: `X-Request-Deadline-Ms` is the client's budget for the
// whole request, parsed by the engine's own parser (deadline_header.h) so the
// two cannot disagree. A malformed value yields no hold bound here and is
// forwarded unchanged, which lets the copy answer its 400 as if the router were
// not in front of it.
double parse_request_deadline(const httplib::Request &req, double now_s) {
  try {
    const uint64_t ms = parse_deadline_ms(req);
    return ms == 0 ? 0.0 : now_s + static_cast<double>(ms) / 1000.0;
  } catch (const std::invalid_argument &) {
    return 0.0;
  }
}

// Headers a proxy never passes on: hop-by-hop headers (RFC 9110 7.6.1), the
// ones the upstream client writes itself (Host, Content-Length, Content-Type),
// Accept-Encoding (the router passes the copy's body through and does not pass
// its Content-Encoding back, so a compressed answer would reach the client
// undecoded), and the REMOTE_ / LOCAL_ entries cpp-httplib adds to a received
// request's header map. The deadline header is rewritten below.
bool iequal(const std::string &a, const char *lower) {
  const size_t n = std::strlen(lower);
  if (a.size() != n)
    return false;
  for (size_t i = 0; i < n; ++i)
    if (std::tolower(static_cast<unsigned char>(a[i])) !=
        std::tolower(static_cast<unsigned char>(lower[i])))
      return false;
  return true;
}

bool hop_or_local_header(const std::string &name) {
  static const char *const kDrop[] = {
      "connection", "keep-alive",     "proxy-connection", "proxy-authorization",
      "proxy-authenticate", "te",     "trailer",          "transfer-encoding",
      "upgrade",    "host",           "content-length",   "content-type",
      "expect",     "accept-encoding", "remote_addr",     "remote_port",
      "local_addr", "local_port"};
  for (const char *d : kDrop)
    if (iequal(name, d))
      return true;
  return false;
}

// The client-address headers a client can forge. The copy sees the router's
// loopback peer, which docs/user/trusted-network.md tells a provider to trust,
// so a forged value would reach the copy as if the router had vouched for it.
bool client_address_header(const std::string &name) {
  return iequal(name, "x-forwarded-for") || iequal(name, "x-real-ip") ||
         iequal(name, "forwarded");
}

// The client's end-to-end headers, for a request the router passes to a copy
// while an identity provider is loaded: the copy's own identity stage then sees
// the credential the router's stage saw, whatever header carries it. The
// client's own Forwarded, X-Forwarded-For and X-Real-IP are dropped, and
// X-Forwarded-For carries the peer address the router's socket saw.
httplib::Headers end_to_end_headers(const httplib::Request &req) {
  httplib::Headers h;
  for (const auto &kv : req.headers)
    if (!hop_or_local_header(kv.first) && !iequal(kv.first, kDeadlineHeader) &&
        !client_address_header(kv.first))
      h.emplace(kv.first, kv.second);
  if (!req.remote_addr.empty())
    h.emplace("X-Forwarded-For", req.remote_addr);
  return h;
}

// `all` false (no identity provider): the three headers the router has always
// passed on. `all` true: every end-to-end header (end_to_end_headers).
httplib::Headers forward_headers(const httplib::Request &req, double request_deadline,
                                 bool all = false) {
  httplib::Headers h;
  if (all) {
    h = end_to_end_headers(req);
  } else {
    for (const char *name : {"Authorization", "Accept", "x-session-id"}) {
      if (req.has_header(name))
        h.emplace(name, req.get_header_value(name));
    }
  }
  // F2.4: the deadline travels upstream less the time this request spent in
  // the hold, so the copy still sees the client's remaining budget. 1 ms is the
  // floor: a request that used its budget is forwarded, not silently dropped.
  if (request_deadline > 0.0) {
    const double left = request_deadline - steady_now_s();
    h.emplace(kDeadlineHeader,
              std::to_string(left > 0.0 ? static_cast<long long>(left * 1000.0) + 1 : 1LL));
  } else if (req.has_header(kDeadlineHeader)) {
    // Malformed: forwarded verbatim so the copy answers its own 400.
    h.emplace(kDeadlineHeader, req.get_header_value(kDeadlineHeader));
  }
  return h;
}

// A forward whose connect failed at once (httplib::Error::Connection: the
// socket was refused, or this process could not open one) sent nothing, so it
// is tried again on the same copy after these pauses before the copy counts as
// down. 1.55 s in all. On 4x B300 (2026-11-22) 6 of 512 c512 requests failed in
// 0-25 ms with "Could not establish connection" and all four copies were marked
// DOWN, then UP at the next probe (defect 3). The
// cause was the router's own sockets: first the 1,024 descriptor limit
// (csrc/distributed/fd_limit.h), then, with the limit raised, httplib's select()
// refusing every socket numbered 1,024 or above. Both are fixed (poll():
// csrc/server/tnd_httplib.h)
// so this retry no longer covers a known failure; a refused connect now means
// the copy is not listening.
//
// A connect that failed because this process could not open a socket (EMFILE,
// ENFILE, ENOBUFS, ENOMEM: local_socket_errno, node_router_fds.h) is not
// retried here: the forward's fault handler (after_fault below) waits for
// another request to end and close its sockets, and never charges the copy.
// So the retry here covers a copy that refused the connect; after it runs out,
// after_fault probes the copy before it is marked DOWN.
constexpr int kConnectRetryDelaysMs[] = {50, 100, 200, 400, 800};
constexpr int kConnectRetries =
    static_cast<int>(sizeof(kConnectRetryDelaysMs) / sizeof(kConnectRetryDelaysMs[0]));

// Runs `send` until it returns a response or an error other than a failed
// connect to the copy, or the retries run out, or `stopping()` says the router
// is stopping. `retries` counts the extra tries; `err` is errno read right
// after the last send (it tells EMFILE from a refused connect).
template <class Send, class Stopping>
httplib::Result send_with_connect_retry(Send send, Stopping stopping, int &retries, int &err) {
  httplib::Result r = send();
  err = errno;
  retries = 0;
  while (!r && r.error() == httplib::Error::Connection && !local_socket_errno(err) &&
         retries < kConnectRetries && !stopping()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(kConnectRetryDelaysMs[retries]));
    ++retries;
    r = send();
    err = errno;
  }
  return r;
}

void set_timeouts(httplib::Client &cli, double connect_s, double io_s) {
  const auto secs = [](double s) { return static_cast<time_t>(s); };
  const auto usecs = [](double s) {
    return static_cast<time_t>((s - static_cast<double>(static_cast<time_t>(s))) * 1e6);
  };
  cli.set_connection_timeout(secs(connect_s), usecs(connect_s));
  cli.set_read_timeout(secs(io_s), usecs(io_s));
  cli.set_write_timeout(secs(io_s), usecs(io_s));
}

void reply_error(httplib::Response &res, int status, const std::string &msg) {
  res.status = status;
  res.set_content(json({{"error", {{"message", msg}, {"type", "tnd_node_router"}}}}).dump(),
                  "application/json");
}

// The start-up gate's refusal: 503, a Retry-After of one probe interval, and
// how many copies are up of how many.
void reply_not_ready(httplib::Response &res, const NodeRouterPolicy &policy) {
  res.set_header("Retry-After", "2");
  reply_error(res, 503, "the node is starting: " + policy.readiness_text());
}

// ---- The route table and the identity stage (#1090, the #1045 finding) ------
//
// Every route the router answers is declared here once, with its method and
// route class (admission.h TND_ROUTE_*), and registered through this table
// (the NodeRouter constructor), so a loaded identity provider sees every
// router route before its handler runs. With no provider each route runs its
// handler at once: one null check per request.
enum RouterRouteIndex : size_t {
  kRouterChat = 0,
  kRouterCompletions,
  kRouterHealth,
  kRouterModels,
  kRouterMetrics,
  kRouterRouteCount
};
constexpr tnd::server::IdentityRoute kRouterRoutes[kRouterRouteCount] = {
    {"/v1/chat/completions", TND_HTTP_POST, TND_ROUTE_INFERENCE},
    {"/v1/completions", TND_HTTP_POST, TND_ROUTE_INFERENCE},
    {"/health", TND_HTTP_GET, TND_ROUTE_HEALTH},
    {"/v1/models", TND_HTTP_GET, TND_ROUTE_MODELS},
    {"/metrics", TND_HTTP_GET, TND_ROUTE_METRICS},
};

// The context the host sets before an `admit` call (admission.h): struct_size
// and req_id, every other field zero.
tnd_request_ctx host_ctx(uint64_t req_id) {
  tnd_request_ctx c{};
  c.struct_size = sizeof(c);
  c.req_id = req_id;
  return c;
}

// The identity stage's `release` for one inference request the router
// proxied. admission.h: exactly once, only when the stage's last call did not
// return REJECT. The router does not count tokens, so the usage it carries has
// zero counts and a finish reason read from how the forward ended: "ok" (the
// copy answered in full) is TND_FINISH_STOP, "client-gone" TND_FINISH_ABORT,
// anything else TND_FINISH_ERROR. The copy's own identity stage gets the
// request's real usage in its own release, under the copy's own req_id.
struct RouterIdentity {
  const tnd_admission_v1 *prov;
  void *ctx;
  uint64_t req_id;
  bool armed = true;
  std::string end = "refused"; // set by DoneRecord when the forward ends

  RouterIdentity(const tnd_admission_v1 *p, void *c, uint64_t id) : prov(p), ctx(c), req_id(id) {}
  RouterIdentity(const RouterIdentity &) = delete;
  RouterIdentity &operator=(const RouterIdentity &) = delete;
  ~RouterIdentity() {
    if (!armed || prov->release == nullptr)
      return;
    tnd_usage u{};
    u.struct_size = sizeof(u);
    u.finish_reason = end == "ok"            ? TND_FINISH_STOP
                      : end == "client-gone" ? TND_FINISH_ABORT
                                             : TND_FINISH_ERROR;
    tnd_ph_count_call(TND_KIND_ADMISSION);
    prov->release(ctx, req_id, &u);
  }
};

// The request's "model" field for the identity stage's second call, or false
// when the body is not a JSON object (the copy answers that with its own 400;
// for the identity stage the request ended between its two calls). A body with
// no string "model" gives "".
bool body_model(const std::string &body, std::string *model) {
  try {
    const json j = json::parse(body);
    if (!j.is_object())
      return false;
    const auto it = j.find("model");
    *model = (it != j.end() && it->is_string()) ? it->get<std::string>() : std::string();
    return true;
  } catch (const std::exception &) {
    return false;
  }
}

// One client request's `done` line, written once when the last holder lets go:
// the handler for a buffered answer or a refusal, the stream's releaser for a
// stream. Reroute attempts share it, so a retried request still writes one line.
struct DoneRecord {
  NodeRouterPolicy *policy;
  std::string key; // first 12 chars of the routing key
  std::string pin_key; // the full key when the mode pins conversations, else ""
  int copy = -1;
  int status = 0;
  int attempts = 0;
  std::atomic<int> connect_retries{0}; // failed connects tried again (kConnectRetryDelaysMs)
  std::string end = "refused"; // ok | client-gone | upstream-error | refused | not-ready | stopping
  const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  std::atomic<int64_t> ttfb_us{-1};
  // Set only with an identity provider: told how the forward ended, and
  // released when this record goes.
  std::shared_ptr<RouterIdentity> identity;

  DoneRecord(NodeRouterPolicy *p, std::string k) : policy(p), key(std::move(k)) {}
  DoneRecord(const DoneRecord &) = delete;
  DoneRecord &operator=(const DoneRecord &) = delete;

  int64_t elapsed_us() const {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now() - t0)
        .count();
  }
  void first_byte() {
    int64_t unset = -1;
    // Once per request: the conversation now has cached state on its copy.
    if (ttfb_us.compare_exchange_strong(unset, elapsed_us()) && !pin_key.empty())
      policy->note_first_byte(pin_key, copy);
  }
  ~DoneRecord() {
    const int64_t ttfb = ttfb_us.load();
    log_line("done copy=" + std::to_string(copy) + " key=" + key + " status=" +
             std::to_string(status) + " attempts=" + std::to_string(attempts) +
             " ttfb_ms=" + std::to_string(ttfb < 0 ? -1 : ttfb / 1000) +
             " total_ms=" + std::to_string(elapsed_us() / 1000) + " end=" + end +
             (connect_retries.load() > 0
                  ? " connect_retries=" + std::to_string(connect_retries.load())
                  : std::string()));
    policy->note_done(copy, end == "ok");
    if (identity)
      identity->end = end;
  }
};

} // namespace

std::string node_route_fields(const NodeRoute &route, RouteKey key) {
  const bool by_load = key == RouteKey::kLoad || key == RouteKey::kPending;
  std::string out = by_load ? " chars=" + std::to_string(route.charged) : std::string();
  out += " ranks=";
  for (size_t r = 0; r < route.seen_inflight.size(); ++r) {
    out += (r ? "," : "") + std::to_string(r) + ":" + std::to_string(route.seen_inflight[r]);
    if (r < route.seen_pending.size())
      out += "/" + std::to_string(route.seen_pending[r]);
    if (r < route.seen_live.size() && !route.seen_live[r])
      out += "!";
  }
  if (key == RouteKey::kLoad && route.window_override)
    out += " override=1";
  return out;
}

namespace {

const char *route_key_name(RouteKey k) {
  switch (k) {
  case RouteKey::kPrefix: return "prefix";
  case RouteKey::kSession: return "session";
  case RouteKey::kLoad: return "load";
  case RouteKey::kPending: return "pending";
  }
  return "prefix";
}

bool load_like(RouteKey k) { return k == RouteKey::kLoad || k == RouteKey::kPending; }

// A non-negative count, widening a JSON unsigned only after proving it fits
// int64_t. Negative values, floats and booleans are rejected: a rank that sends
// one did not report a usable count.
bool rank_count(const json &j, int64_t &out) {
  if (j.is_number_unsigned()) {
    const auto u = j.get<uint64_t>();
    if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
      return false;
    out = static_cast<int64_t>(u);
    return true;
  }
  if (!j.is_number_integer())
    return false;
  const auto v = j.get<int64_t>();
  if (v < 0)
    return false;
  out = v;
  return true;
}

bool parse_rank_load(const std::string &body, RankLoad &out) {
  try {
    const json j = json::parse(body);
    if (!j.is_object())
      return false;
    for (const char *k :
         {"seats", "host_seats", "kv_free_blocks", "waiting", "conversations", "kv_admission"}) {
      if (!j.contains(k))
        return false;
    }
    const json &adm = j.at("kv_admission");
    if (!adm.is_object())
      return false;
    for (const char *k : {"lpm", "fit_cap", "stay_set", "stay_rounds", "host_tier_slots"}) {
      if (!adm.contains(k))
        return false;
    }
    RankLoad parsed;
    if (!rank_count(j.at("seats"), parsed.seats) ||
        !rank_count(j.at("host_seats"), parsed.host_seats) ||
        !rank_count(j.at("kv_free_blocks"), parsed.kv_free_blocks) ||
        !rank_count(j.at("waiting"), parsed.waiting) ||
        !rank_count(j.at("conversations"), parsed.conversations) ||
        !adm.at("lpm").is_boolean() || !adm.at("fit_cap").is_boolean() ||
        !adm.at("stay_set").is_boolean() || !adm.at("stay_rounds").is_number() ||
        !rank_count(adm.at("host_tier_slots"), parsed.kv_admission.host_tier_slots))
      return false;
    if (const auto it = j.find("host_free_blocks"); it != j.end() && !it->is_null()) {
      if (!rank_count(*it, parsed.host_free_blocks))
        return false;
    }
    parsed.kv_admission.lpm = adm.at("lpm").get<bool>();
    parsed.kv_admission.fit_cap = adm.at("fit_cap").get<bool>();
    parsed.kv_admission.stay_set = adm.at("stay_set").get<bool>();
    parsed.kv_admission.stay_rounds = adm.at("stay_rounds").get<double>();
    // F4.3 prices: optional, because a rank predating them reports none, and an
    // unmeasured price (0) leaves the placement rule inert.
    if (const auto it = adm.find("restore_us_per_block");
        it != adm.end() && it->is_number() && it->get<double>() > 0.0)
      parsed.kv_admission.restore_us_per_block = it->get<double>();
    if (const auto it = adm.find("prefill_us_per_token");
        it != adm.end() && it->is_number() && it->get<double>() > 0.0)
      parsed.kv_admission.prefill_us_per_token = it->get<double>();
    if (const auto it = adm.find("block_tokens");
        it != adm.end() && it->is_number_integer() && it->get<int64_t>() > 0)
      parsed.kv_admission.block_tokens = it->get<int64_t>();
    if (const auto it = adm.find("layout"); it != adm.end() && !it->is_null()) {
      if (!it->is_string())
        return false;
      parsed.kv_admission.layout = it->get<std::string>();
    }
    parsed.reported = true;
    out = std::move(parsed);
    return true;
  } catch (const std::exception &) {
    return false;
  }
}

// A switch that is off unless the environment says "1" exactly.
bool env_flag_on(const char *name) {
  const char *v = std::getenv(name);
  return v != nullptr && std::strcmp(v, "1") == 0;
}

// The config wins when set; else the environment; absent means off. Resolved
// once, here, so the policy and the proxy never read the environment.
bool resolve_seat_flag(const std::optional<bool> &value, const char *env_name) {
  return value.has_value() ? *value : env_flag_on(env_name);
}

} // namespace

NodeRouter::NodeRouter(NodeRouterConfig cfg)
    : cfg_(std::move(cfg)),
      seats_enabled_(resolve_seat_flag(cfg_.seats_enabled, "TND_ROUTER_SEATS")),
      seats_vram_only_(resolve_seat_flag(cfg_.seats_vram_only, "TND_ROUTER_SEATS_VRAM_ONLY")),
      policy_(static_cast<int>(cfg_.upstreams.size()), cfg_.watermark,
              cfg_.shed_floor, cfg_.on_dead, cfg_.session_choices,
              cfg_.session_ttl_s, cfg_.session_cap,
              // Session routing reads it too since 2026-11-23: a re-pin never
              // stays inside one lockstep group.
              load_like(cfg_.route_key) || cfg_.route_key == RouteKey::kSession
                  ? cfg_.group_size
                  : 1,
              /*start_unverified=*/load_like(cfg_.route_key),
              cfg_.route_key == RouteKey::kPending ? kNoActiveSlack : kActiveSlack,
              seats_enabled_, seats_vram_only_),
      impl_(new Impl) {
  for (const auto &u : cfg_.upstreams)
    impl_->ups.push_back(parse_upstream(u));
  impl_->probes.reset(new Impl::ProbeSlot[impl_->ups.size()]);
  impl_->loads.resize(impl_->ups.size());
  if (!cfg_.copy_pids.empty() && cfg_.copy_pids.size() != cfg_.upstreams.size())
    throw std::invalid_argument("node router: " + std::to_string(cfg_.copy_pids.size()) +
                                " copy pids for " + std::to_string(cfg_.upstreams.size()) +
                                " upstreams");
  policy_.arm_ready_gate(cfg_.ready_deadline_s);
  // Read once at start, never per request (plugin_host.h). Null when no plugin
  // fills the identity stage, or when the plugin host was never loaded.
  identity_ = static_cast<const tnd_admission_v1 *>(
      tnd_ph_admission(TND_ADMIT_STAGE_IDENTITY, &identity_ctx_));

  const int threads = cfg_.http_threads > 0 ? cfg_.http_threads : kNodeRouterHttpThreads;
  // F2.3: the hold cap is this pool minus kHoldReserve minus active forwards.
  policy_.set_hold_limits(threads);
  impl_->srv.new_task_queue = [threads] { return new httplib::ThreadPool(threads); };
  // cpp-httplib takes whole seconds plus microseconds. A `static_cast<time_t>` of 0.5 s is
  // (0 s, 0 us), which httplib polls with a zero timeout: a request whose bytes are not in
  // the socket yet fails to parse and the router answers 400. The duration overload keeps
  // the fraction (as `set_timeouts` does for the client side).
  const std::chrono::duration<double> io(cfg_.io_timeout_s);
  impl_->srv.set_read_timeout(io);
  impl_->srv.set_write_timeout(io);
  // A bare POST (no Content-Length, not chunked) has an empty body; httplib would read until EOF.
  tnd::server::default_missing_length_to_empty_body(impl_->srv);

  auto proxy = [this](RouterRouteIndex route, const httplib::Request &req,
                      httplib::Response &res) {
    // The identity stage (admission.h), only with a provider loaded. Its first
    // call runs before the router parses the body, so a client that fails it
    // never reaches the parser. The second call carries the request's model.
    // Both carry one router-side req_id, never 0; a first call that returns
    // REJECT (or fails) owes no release, any other verdict owes exactly one.
    std::shared_ptr<RouterIdentity> identity;
    if (identity_ != nullptr) {
      const uint64_t id = next_req_id_.fetch_add(1, std::memory_order_relaxed) + 1;
      tnd_request_ctx rctx = host_ctx(id);
      uint32_t v = TND_ADMIT_REJECT;
      const bool go = tnd::server::identity_stage_admits(identity_, identity_ctx_,
                                                         kRouterRoutes[route], req, res, &rctx,
                                                         nullptr, &v);
      if (v != TND_ADMIT_REJECT)
        identity = std::make_shared<RouterIdentity>(identity_, identity_ctx_, id);
      if (!go)
        return;
      std::string model;
      if (body_model(req.body, &model)) {
        rctx = host_ctx(id); // only the second call's writes count; none are used here
        v = TND_ADMIT_REJECT;
        if (!tnd::server::identity_stage_admits(identity_, identity_ctx_, kRouterRoutes[route],
                                                req, res, &rctx, &model, &v)) {
          if (v == TND_ADMIT_REJECT)
            identity->armed = false; // the stage's last call rejected: no release
          return;
        }
      }
    }
    const bool by_load = load_like(cfg_.route_key);
    const bool by_session = cfg_.route_key == RouteKey::kSession || by_load;
    const auto sig = by_session
                         ? node_session_key(req.body, req.get_header_value("x-session-id"))
                         : node_prefix_signature(req.body);
    // The start-up gate: one atomic load once the node is ready. A refused
    // request is not routed, counted or pinned.
    if (!policy_.ready() && !policy_.check_ready()) {
      auto refused = std::make_shared<DoneRecord>(&policy_, sig.first.substr(0, 12));
      refused->identity = identity;
      refused->status = 503;
      refused->end = "not-ready";
      reply_not_ready(res, policy_);
      return;
    }
    // Load routing charges pending prompt chars per rank; with seats on, session
    // routing does too, so the seat tie-break sees a rank's queued prompt work.
    const int64_t prompt_chars =
        (by_load || (by_session && seats_enabled_)) ? node_prompt_chars(req.body) : 0;
    // F2.4: the client's own deadline for this request, as an absolute steady
    // time; 0 when the header is absent or unusable.
    const double request_deadline = parse_request_deadline(req, steady_now_s());
    bool stream = false;
    try {
      const json j = json::parse(req.body);
      stream = j.is_object() && j.value("stream", false);
    } catch (const std::exception &) {
      // Not JSON: forwarded as is; the copy answers with its own 400.
    }
    // Load routing tries once: a forward that failed may already be running on
    // its rank, and the pin would send the retry to the same rank anyway. A
    // group the probe finds down is still rerouted, in decide_load.
    const int attempts = (cfg_.on_dead == OnDead::kReroute && !by_load) ? 2 : 1;
    auto rec = std::make_shared<DoneRecord>(&policy_, sig.first.substr(0, 12));
    rec->identity = std::move(identity);
    if (by_session)
      rec->pin_key = sig.first;
    // The router is stopping: a request that arrives now, or one whose forward stop() cut,
    // is answered 503 and is not counted against a copy.
    auto refuse_stopping = [&] {
      rec->status = 503;
      rec->end = "stopping";
      reply_error(res, 503, "the router is stopping");
    };
    // A socket the router cannot open (its own descriptor limit) is not the copy's fault: the
    // copy stays live, the attempt is not used up, and the forward waits for another request to
    // end and close its sockets. It waits no longer than connect_timeout_s from the request's
    // start, the budget the router already gives a forward to reach its copy; each wait is at
    // most kClientCheckMs, so a descriptor freed by something other than a request is seen too.
    // False: the budget is spent (or the router is stopping) and the request is answered here.
    const auto local_deadline =
        std::chrono::steady_clock::now() +
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(cfg_.connect_timeout_s));
    auto wait_for_a_socket = [&]() -> bool {
      policy_.note_local_socket_error();
      const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                            local_deadline - std::chrono::steady_clock::now())
                            .count();
      if (left <= 0 || impl_->cuts.closed())
        return false;
      policy_.wait_for_a_request_to_end(static_cast<int>(std::min<long long>(left, kClientCheckMs)));
      return !impl_->cuts.closed();
    };
    auto refuse_local = [&](int copy, int err) {
      rec->copy = -1; // not the copy's error: the stats line does not charge it
      rec->status = 503;
      rec->end = "local-socket";
      res.set_header("Retry-After", "1");
      reply_error(res, 503,
                  "the router could not open a socket to copy " + std::to_string(copy) +
                      " for " + std::to_string(cfg_.connect_timeout_s) + " s (" +
                      std::strerror(err) +
                      "): the router's open-file limit is spent; the copy is live");
    };
    // What a forward that failed before the copy's status line does next.
    //  - local socket error: wait for a socket and try again (kRetry), or answer 503 (kAnswered).
    //  - connect error: the copy is marked DOWN only if a health probe fails too. One probe per
    //    copy runs at a time; a forward that failed before a passing probe started reuses its
    //    result. So DOWN takes K = 1 failed probe within probe_timeout_s, the rule the monitor
    //    already applies every health_interval_s; a request's connect error only runs that probe
    //    early. Before 2026-11-22 the request's own error marked the copy DOWN, and an EMFILE
    //    storm in the router took every copy out (run 20261122021257, 4,451 DOWN/UP events).
    //  - a read or write error after connecting: the copy answered and then failed; it is marked
    //    DOWN at once, as before. Load routing leaves liveness to the monitor in every case.
    auto after_fault = [&](int copy, httplib::Error code, int err, const std::string &why) {
      const auto failed_at = std::chrono::steady_clock::now();
      const ForwardFault fault = classify_forward_fault(code, err);
      bool local = fault == ForwardFault::kLocal;
      if (!local && !by_load) {
        if (fault == ForwardFault::kConnect)
          local = probe_copy(static_cast<size_t>(copy), failed_at, /*always=*/false) ==
                  ProbeResult::kLocal;
        else
          policy_.mark_dead(copy, why);
      }
      if (local) {
        if (wait_for_a_socket())
          return AfterFault::kRetry;
        if (impl_->cuts.closed()) {
          refuse_stopping();
          return AfterFault::kAnswered;
        }
        refuse_local(copy, local_socket_errno(err) ? err : EMFILE);
        return AfterFault::kAnswered;
      }
      rec->status = 502;
      rec->end = "upstream-error";
      return AfterFault::kNext;
    };
    // One hold ticket for this client request (retries reuse it, so a retry
    // never gets a second 30 s budget on the same queue entry).
    const uint64_t hold_id = impl_->next_hold_id.fetch_add(1) + 1;
    for (int attempt = 0; attempt < attempts; ++attempt) {
      if (impl_->cuts.closed()) {
        refuse_stopping();
        return;
      }
      // F2.3: with seats on, session routing admits through the hold queue:
      // a full node holds a new conversation here (one worker per waiter, so
      // the queue is capped by the worker pool minus kHoldReserve) for at most
      // kHoldMaxWaitS from its first enqueue. Everything else decides as before.
      auto decide_route = [&]() -> NodeRoute {
        if (!(by_session && seats_enabled_))
          return by_load ? policy_.decide_load(sig.first, prompt_chars)
                         : by_session
                               ? policy_.decide_session(sig.first, -1.0, prompt_chars)
                               : policy_.decide(sig.first);
        NodeRoute r =
            policy_.decide_session_held(sig.first, hold_id, -1.0, prompt_chars);
        // F2.4: the hold ends at whichever comes first, the 30 s bound or the
        // client's own deadline (which the client already spent part of).
        const double hold_deadline = [&] {
          const double since = policy_.held_since_s(hold_id);
          const double bound = since < 0 ? 0.0 : since + kHoldMaxWaitS;
          if (request_deadline <= 0.0)
            return bound;
          return since < 0 ? request_deadline : std::min(bound, request_deadline);
        }();
        // F2.7: while held, the client is still watched. The wait runs in
        // kClientCheckMs slices so a client that hangs up leaves the queue at
        // once instead of reserving the head of the FIFO until the deadline.
        auto client_held_lost = false;
        // The peek is on the clock, not on "nothing changed": at load, settles
        // and enqueues bump the generation hundreds of times a second, so a
        // changed-driven check would never run and a gone client would keep the
        // head of the FIFO until its deadline.
        double next_peek = steady_now_s() + kClientCheckMs / 1000.0;
        while (r.reason == "held") {
          const double since = policy_.held_since_s(hold_id);
          if (since < 0)
            break; // the entry left without a grant: answer as timed out
          const double slice = std::min(hold_deadline, next_peek);
          policy_.wait_for_hold_change(slice, r.hold_gen);
          if (impl_->cuts.closed())
            break;
          const double now_s = steady_now_s();
          if (now_s >= next_peek) {
            next_peek = now_s + kClientCheckMs / 1000.0;
            if (!client_connected()) {
              client_held_lost = true;
              break;
            }
          }
          if (now_s >= hold_deadline)
            break; // the deadline passed
          r = policy_.decide_session_held(sig.first, hold_id, -1.0, prompt_chars);
        }
        if (client_held_lost) {
          policy_.cancel_held(hold_id);
          NodeRoute gone;
          gone.reason = "client-gone";
          return gone;
        }
        return r;
      };
      const NodeRoute route = decide_route();
      rec->attempts = attempt + 1;
      if (route.reason == "client-gone") {
        // The client left while held: nothing is written and nothing is
        // charged. Its ticket is already cancelled.
        rec->status = 503;
        rec->end = "client-gone";
        return;
      }
      if (route.reason == "held-overflow" || route.reason == "held") {
        // The hold queue is full (or its wait ended): answer at once with a
        // retry hint instead of occupying a worker further. Both expiries are
        // `seat-timeout`; only the message names which bound ended the wait.
        policy_.cancel_held(hold_id, /*timed_out=*/route.reason == "held");
        rec->status = 503;
        rec->end = route.reason == "held" ? "seat-timeout" : "seat-overflow";
        res.set_header("Retry-After", "1");
        const bool client_bound =
            request_deadline > 0.0 && steady_now_s() >= request_deadline;
        reply_error(
            res, 503,
            route.reason != "held"
                ? std::string("the seat hold queue is full; retry shortly")
                : client_bound
                      ? std::string("no seat opened before the request deadline "
                                    "(X-Request-Deadline-Ms) ran out")
                      : "no seat opened for this conversation within " +
                            std::to_string(static_cast<int>(kHoldMaxWaitS)) + " s");
        return;
      }
      if (route.reason == "held-stopped") {
        policy_.cancel_held(hold_id);
        refuse_stopping();
        return;
      }
      if (route.copy < 0) {
        rec->status = 502;
        rec->end = attempt == 0 ? "refused" : "upstream-error";
        if (by_load && route.reason == "not-ready")
          reply_error(res, 502, "no EP group is ready (" + route.why + ")");
        else if (by_load)
          reply_error(res, 502,
                      "the EP group of rank " + std::to_string(route.hashed) +
                          " is not live (" + route.reason + "; " + route.why + ")");
        else
          reply_error(res, 502,
                      "copy " + std::to_string(route.hashed) + " is down (" +
                          route.reason + ")");
        return;
      }
      rec->copy = route.copy;
      // Fields after reason= are appended, so a reader of the older prefix
      // (route <kind>=<key> copy=<r> reason=<reason>) still matches.
      log_line(std::string("route ") + route_key_name(cfg_.route_key) + "=" +
               sig.first.substr(0, 12) + " copy=" + std::to_string(route.copy) +
               " reason=" + route.reason + node_route_fields(route, cfg_.route_key));
      const auto &up = impl_->ups[static_cast<size_t>(route.copy)];
      // A charged route (load routing, or session routing with seats on) leaves
      // the copy's pending prompt work exactly once -- at the first streamed
      // byte, or when the request ends first (a buffered answer, an error, a
      // refusal, a client that hung up). Prefix routing and seats-off session
      // routing charge nothing, so `cleared` is null and clear_pending_once is
      // a no-op.
      auto cleared = route.charged > 0 ? std::make_shared<std::atomic<bool>>(false) : nullptr;
      NodeRouterPolicy *policy = &policy_;
      const int64_t charged = route.charged;
      const int routed = route.copy;
      const uint64_t seat = route.seat_id;
      // Two endings, deliberately separate lambdas:
      //  - clear_pending_once ends the PROMPT-CHAR charge (load routing) at
      //    the first body byte. NOT terminal: a stream keeps its in-flight
      //    seat while it runs, so this never touches inflight_ or the ticket.
      //  - settle_seat ends the ADMISSION, on a terminal branch only, by this
      //    request's ticket. Idempotent: a second call (a branch that ran
      //    after another) settles nothing more.
      auto clear_pending_once = [cleared, policy, routed, charged] {
        if (cleared && !cleared->exchange(true))
          policy->clear_pending(routed, charged);
      };
      auto settle_seat = [policy, routed, seat] { policy->settle(routed, seat); };

      if (!stream) {
        // Registered so NodeRouter::stop() can shut this forward's socket: Post() waits for the
        // copy's whole answer, up to the I/O timeout.
        auto ref = std::make_shared<ClientRef>();
        CutGuard cut(impl_->cuts, [ref] { ref->cut(); });
        if (!cut) {
          clear_pending_once();
          settle_seat();
          refuse_stopping();
          return;
        }
        // The Post blocks for the copy's whole answer, so it runs on a reader
        // thread. The worker polls the client every kClientCheckMs instead: a
        // client that hung up frees its worker slot and its seat now, not when
        // the copy finally answers (which may be the I/O timeout later).
        auto uf = std::make_shared<UnaryForward>();
        const std::string host = up.first;
        const int port = up.second;
        const double connect_s = cfg_.connect_timeout_s, io_s = cfg_.io_timeout_s;
        const std::string path = req.path;
        const std::string body_copy = req.body;
        const std::string ctype = req.get_header_value("Content-Type", "application/json");
        Impl *impl = impl_.get();
        std::thread reader([uf, ref, host, port, connect_s, io_s, path, body_copy, ctype, impl,
                            req_headers = forward_headers(req, request_deadline, identity_ != nullptr)]() mutable {
          httplib::Client cli(host, port);
          set_timeouts(cli, connect_s, io_s);
          ref->set(&cli);
          int retried = 0;
          int failed_errno = 0;
          auto r = send_with_connect_retry(
              // Not std::move: this lambda runs once per connect retry, and a
              // moved-from Headers would drop Authorization, x-session-id and
              // the deadline on every retry.
              [&] { return cli.Post(path, req_headers, body_copy, ctype); },
              [&] {
                std::lock_guard<std::mutex> lk(uf->mu);
                return uf->client_gone || impl->cuts.closed();
              },
              retried, failed_errno);
          ref->set(nullptr);
          std::lock_guard<std::mutex> lk(uf->mu);
          uf->r = std::move(r);
          uf->retries = retried;
          uf->errno_after = failed_errno;
          uf->done = true;
          uf->cv.notify_all();
        });
        {
          std::unique_lock<std::mutex> lk(uf->mu);
          while (!uf->done) {
            uf->cv.wait_for(lk, std::chrono::milliseconds(kClientCheckMs));
            if (uf->done)
              break;
            lk.unlock();
            const bool connected = client_connected();
            lk.lock();
            if (!connected && !uf->done) {
              uf->client_gone = true;
              lk.unlock();
              ref->cut(); // stop the forward: nothing writes to the client
              lk.lock();
            }
          }
        }
        reader.join();
        cut.release();
        clear_pending_once();
        settle_seat();
        if (uf->client_gone) {
          // The forward was stopped by US, so its error is a Canceled/Read one
          // that classifies as a post-connect fault: charging it would mark a
          // healthy copy DOWN and re-send the request to another copy.
          rec->end = "client-gone";
          return;
        }
        auto &r = uf->r;
        rec->connect_retries += uf->retries;
        const int failed_errno = uf->errno_after;
        if (!r && impl_->cuts.closed()) {
          // stop() cut it: the copy is not dead, and no other copy is tried.
          refuse_stopping();
          return;
        }
        if (!r) {
          const AfterFault next =
              after_fault(route.copy, r.error(), failed_errno, httplib::to_string(r.error()));
          if (next == AfterFault::kAnswered)
            return;
          if (next == AfterFault::kRetry)
            --attempt; // the attempt was not used: nothing reached the copy
          continue;    // another copy, when rerouting is on
        }
        rec->first_byte(); // a buffered answer arrives whole
        rec->status = r->status;
        res.status = r->status;
        const std::string type = r->get_header_value("Content-Type", "application/json");
        // A copy's refusal (queue full, deadline) says when to come back.
        if (r->has_header("Retry-After"))
          res.set_header("Retry-After", r->get_header_value("Retry-After"));
        // A request with a Range header keeps the plain body: cpp-httplib
        // applies a Range to a sized provider but not to a body sent with a
        // set status, so the provider would send a slice under the full
        // Content-Length. Its write result is not seen; `ok` stays unchecked.
        if (r->body.empty() || !req.ranges.empty()) {
          rec->end = "ok";
          res.set_content(std::move(r->body), type);
          return;
        }
        // The server writes the body after this handler returns. The releaser
        // runs once that write ends and learns whether the client took it all,
        // so a client that hung up first is logged client-gone, not ok.
        auto body = std::make_shared<std::string>(std::move(r->body));
        res.set_content_provider(
            body->size(), type,
            [body](size_t offset, size_t length, httplib::DataSink &sink) {
              if (offset > body->size() || length > body->size() - offset)
                return false;
              return sink.write(body->data() + offset, length);
            },
            [rec](bool success) { rec->end = success ? "ok" : "client-gone"; });
        return;
      }

      // Streaming: read the copy on a thread, hand chunks to the client as
      // they arrive.
      auto st = std::make_shared<UpstreamStream>();
      // Registered until the stream's releaser has joined the reader, so NodeRouter::stop() can
      // shut the reader's socket whether the copy has sent nothing yet, a first chunk, or more.
      auto cut = std::make_shared<CutGuard>(impl_->cuts, [st] {
        std::lock_guard<std::mutex> lk(st->mu);
        if (st->cli != nullptr)
          st->cli->stop();
      });
      if (!*cut) {
        clear_pending_once();
        settle_seat();
        refuse_stopping();
        return;
      }
      const std::string host = up.first;
      const int port = up.second;
      const double connect_s = cfg_.connect_timeout_s, io_s = cfg_.io_timeout_s;
      httplib::Request ureq;
      ureq.method = "POST";
      ureq.path = req.path;
      ureq.headers = forward_headers(req, request_deadline, identity_ != nullptr);
      ureq.set_header("Content-Type",
                      req.get_header_value("Content-Type", "application/json"));
      ureq.body = req.body;
      Impl *impl = impl_.get();
      st->reader = std::thread([st, host, port, connect_s, io_s, ureq, clear_pending_once,
                                rec, impl]() mutable {
        httplib::Client cli(host, port);
        set_timeouts(cli, connect_s, io_s);
        {
          std::lock_guard<std::mutex> lk(st->mu);
          st->cli = &cli;
        }
        ureq.response_handler = [st](const httplib::Response &r) {
          std::lock_guard<std::mutex> lk(st->mu);
          st->status = r.status;
          st->content_type = r.get_header_value("Content-Type");
          st->retry_after = r.get_header_value("Retry-After");
          st->have_headers = true;
          st->cv.notify_all();
          return true;
        };
        ureq.content_receiver = [st, clear_pending_once, rec](const char *d, size_t n, uint64_t, uint64_t) {
          clear_pending_once(); // the prompt charge ends here; the seat does NOT
          rec->first_byte();
          std::lock_guard<std::mutex> lk(st->mu);
          if (st->client_gone)
            return false; // stop reading: the client hung up
          st->chunks.emplace_back(d, n);
          st->cv.notify_all();
          return true;
        };
        int retried = 0;
        int failed_errno = 0; // errno after the last send: it tells EMFILE from a refused connect
        auto r = send_with_connect_retry(
            [&] { return cli.send(ureq); },
            [&] {
              std::lock_guard<std::mutex> lk(st->mu);
              return st->client_gone || impl->cuts.closed();
            },
            retried, failed_errno);
        rec->connect_retries += retried;
        std::lock_guard<std::mutex> lk(st->mu);
        st->cli = nullptr; // `cli` dies with this thread
        if (!r) {
          st->error = httplib::to_string(r.error());
          st->error_code = r.error();
          st->error_errno = failed_errno;
        }
        st->done = true;
        st->cv.notify_all();
      });

      // Before the headers there is no DataSink to ask, so the wait itself is
      // bounded: every kClientCheckMs the worker peeks at its client socket. A
      // client that hung up while the copy was queueing releases its slot now,
      // not when the copy finally answers (the old unbounded wait could hold it
      // for the whole I/O timeout).
      {
        std::unique_lock<std::mutex> lk(st->mu);
        while (!st->have_headers && !st->done) {
          st->cv.wait_for(lk, std::chrono::milliseconds(kClientCheckMs));
          if (st->have_headers || st->done)
            break;
          lk.unlock();
          const bool connected = client_connected();
          lk.lock();
          if (!connected) {
            st->client_gone = true;
            st->abandon_locked();
            break;
          }
        }
      }
      if (!st->have_headers) {
        st->reader.join();
        cut->release();
        clear_pending_once();
        settle_seat();
        // The client hung up while the copy was queueing: abandon_locked()
        // stopped the forward, so the reader's error is a Canceled/Read one and
        // classifies as a post-connect fault. Charging it would mark a healthy
        // copy DOWN and re-send the request to another copy.
        if (st->client_gone) {
          rec->end = "client-gone";
          return;
        }
        if (impl_->cuts.closed()) {
          // stop() cut the forward before the copy answered: the copy is not dead.
          refuse_stopping();
          return;
        }
        const AfterFault next = after_fault(route.copy, st->error_code, st->error_errno, st->error);
        if (next == AfterFault::kAnswered)
          return;
        if (next == AfterFault::kRetry)
          --attempt; // the attempt was not used: nothing reached the copy
        continue;
      }
      res.status = st->status;
      rec->status = st->status;
      // Written once under mu before have_headers; read here after it.
      if (!st->retry_after.empty())
        res.set_header("Retry-After", st->retry_after);
      const int copy = route.copy;
      res.set_chunked_content_provider(
          st->content_type.empty() ? "text/event-stream" : st->content_type,
          [st](size_t, httplib::DataSink &sink) {
            std::unique_lock<std::mutex> lk(st->mu);
            // While no chunk comes (the copy is queueing or prefilling the
            // request), look at the client every kClientCheckMs: one
            // non-blocking peek at its socket. A client that closed is
            // abandoned here, not at the copy's next byte.
            while (st->chunks.empty() && !st->done) {
              if (st->cv.wait_for(lk, std::chrono::milliseconds(kClientCheckMs)) !=
                      std::cv_status::timeout ||
                  !st->chunks.empty() || st->done)
                continue;
              lk.unlock();
              const bool connected = sink.is_writable();
              lk.lock();
              if (!connected) {
                st->write_failed = true;
                st->abandon_locked();
                return false;
              }
            }
            while (!st->chunks.empty()) {
              std::string c = std::move(st->chunks.front());
              st->chunks.pop_front();
              lk.unlock();
              const bool ok = sink.write(c.data(), c.size());
              lk.lock();
              if (!ok) {
                st->write_failed = true;
                st->abandon_locked();
                return false;
              }
            }
            if (st->done)
              sink.done();
            return true;
          },
          [this, st, copy, clear_pending_once, settle_seat, rec, cut](bool success) {
            // Decide how the request ended before telling the reader to stop.
            // A reader stopped by client_gone records its own "Canceled" error,
            // so a failed client write is checked before any upstream error: the
            // provider sets client_gone on that failure, and the reader may
            // already have stopped by now.
            {
              std::lock_guard<std::mutex> lk(st->mu);
              const bool upstream_failed = st->done && !st->error.empty();
              // Upstream finished and every chunk was written: the client has
              // the whole answer even if it closed before the final marker.
              const bool delivered = st->done && st->error.empty() && st->chunks.empty();
              rec->end = st->write_failed  ? "client-gone"
                         : upstream_failed ? "upstream-error"
                         : delivered       ? "ok"
                         : !success        ? "client-gone"
                                           : "ok";
              st->abandon_locked(); // a no-op once the reader has finished
            }
            if (st->reader.joinable())
              st->reader.join();
            cut->release(); // the reader is gone: nothing left for stop() to cut
            clear_pending_once();
            settle_seat();
          });
      return;
    }
    rec->status = 502;
    rec->end = "upstream-error";
    reply_error(res, 502, "no copy accepted the request");
  };
  for (const RouterRouteIndex i : {kRouterChat, kRouterCompletions})
    impl_->srv.Post(kRouterRoutes[i].path,
                    [proxy, i](const httplib::Request &req, httplib::Response &res) {
                      proxy(i, req, res);
                    });

  // A route that is not an inference route: one identity call, req_id 0, no
  // release (admission.h), then the handler.
  auto add_get = [this](RouterRouteIndex i, httplib::Server::Handler h) {
    impl_->srv.Get(kRouterRoutes[i].path, [this, i, h = std::move(h)](const httplib::Request &req,
                                                                      httplib::Response &res) {
      if (identity_ != nullptr) {
        tnd_request_ctx rctx = host_ctx(0);
        if (!tnd::server::identity_stage_admits(identity_, identity_ctx_, kRouterRoutes[i], req,
                                                res, &rctx, nullptr, nullptr))
          return;
      }
      h(req, res);
    });
  };

  add_get(kRouterHealth, [this](const httplib::Request &, httplib::Response &res) {
    json h = policy_.health();
    const bool ready = policy_.ready() || policy_.check_ready();
    h["ready"] = ready;
    int status = h["live"].get<int>() > 0 ? 200 : 503;
    if (cfg_.route_key == RouteKey::kSession) { // prefix mode keeps the old shape
      h["sessions"] = policy_.session_count();
      h["policy"] = {{"route_key", "session"},
                     {"session_choices", policy_.session_choices()}};
    }
    if (load_like(cfg_.route_key)) {
      // Ready only when a whole group is live: a lockstep group cannot serve
      // with a rank missing.
      const json load = policy_.load_state();
      h["sessions"] = policy_.session_count();
      h["groups"] = load["groups"];
      for (size_t r = 0; r < h["ranks"].size(); ++r)
        h["ranks"][r]["pending_prompt_chars"] = load["pending_prompt_chars"][r];
      h["policy"] = {{"route_key", route_key_name(cfg_.route_key)},
                     {"active_slack", policy_.active_slack() < 0 ? json(nullptr)
                                                                 : json(policy_.active_slack())},
                     {"group_size", policy_.group_size()}};
      status = load["ready"].get<bool>() ? 200 : 503;
    } else if (cfg_.route_key == RouteKey::kSession && seats_enabled_) {
      const json load = policy_.load_state();
      for (size_t r = 0; r < h["ranks"].size(); ++r)
        h["ranks"][r]["pending_prompt_chars"] = load["pending_prompt_chars"][r];
    }
    {
      // F2.8: the queue's own counters, alongside the top-level `held`.
      const NodeRouterPolicy::HoldStats hs = policy_.hold_stats();
      h["held"] = hs.held;
      h["holds_granted"] = hs.granted;
      h["seat_timeouts"] = hs.seat_timeouts;
      h["seat_overflows"] = hs.seat_overflows;
      h["hold_ms_p50"] = hs.wait_p50_ms;
      h["hold_ms_p99"] = hs.wait_p99_ms;
    }
    {
      {
        // F4.3: the prices in force, so an operator can tell whether the
        // host-restore tie-break is armed (all zero = unmeasured).
        const SeatPrices sp = policy_.seat_prices();
        h["seat_prices"] = {{"restore_us_per_block", sp.restore_us_per_block},
                            {"prefill_us_per_token", sp.prefill_us_per_token},
                            {"block_tokens", sp.block_tokens}};
      }
      const std::vector<int> residents = policy_.live_residents();
      const std::vector<int> pins = policy_.live_pins();
      std::vector<RankLoad> loads;
      {
        std::lock_guard<std::mutex> load_lk(impl_->loads_mu);
        loads = impl_->loads;
      }
      for (size_t r = 0; r < h["ranks"].size() && r < loads.size(); ++r) {
        const RankLoad &rl = loads[r];
        h["ranks"][r]["seats_reported"] = rl.reported;
        h["ranks"][r]["seats"] = rl.reported ? json(rl.seats) : json(nullptr);
        if (rl.reported) {
          h["ranks"][r]["host_seats"] = rl.host_seats;
          h["ranks"][r]["kv_free_blocks"] = rl.kv_free_blocks;
          h["ranks"][r]["host_free_blocks"] = rl.host_free_blocks;
          h["ranks"][r]["waiting"] = rl.waiting;
          h["ranks"][r]["conversations"] = rl.conversations;
          h["ranks"][r]["kv_admission"] = {
              {"lpm", rl.kv_admission.lpm},
              {"fit_cap", rl.kv_admission.fit_cap},
              {"stay_set", rl.kv_admission.stay_set},
              {"stay_rounds", rl.kv_admission.stay_rounds},
              {"host_tier_slots", rl.kv_admission.host_tier_slots},
              {"layout", rl.kv_admission.layout ? json(*rl.kv_admission.layout) : json(nullptr)}};
        }
        h["ranks"][r]["residents"] = r < residents.size() ? residents[r] : 0;
        h["ranks"][r]["pinned"] = r < pins.size() ? pins[r] : 0;
        h["ranks"][r]["held"] = 0;
      }
    }
    if (!ready) {
      // The start-up gate: 503 whatever the copies' live state says.
      h["status"] = "starting";
      h["starting"] = policy_.readiness();
      h["detail"] = "the node is starting: " + policy_.readiness_text();
      res.set_header("Retry-After", "2");
      status = 503;
    }
    res.status = status;
    res.set_content(h.dump(), "application/json");
  });
  add_get(kRouterModels, [this](const httplib::Request &req, httplib::Response &res) {
    if (!policy_.ready() && !policy_.check_ready()) {
      reply_not_ready(res, policy_);
      return;
    }
    for (size_t i = 0; i < impl_->ups.size(); ++i) {
      if (policy_.is_dead(static_cast<int>(i)))
        continue;
      httplib::Client cli(impl_->ups[i].first, impl_->ups[i].second);
      set_timeouts(cli, cfg_.connect_timeout_s, cfg_.probe_timeout_s);
      // With an identity provider the copy's stage sees the client's credential.
      auto r = identity_ != nullptr ? cli.Get("/v1/models", end_to_end_headers(req))
                                    : cli.Get("/v1/models");
      if (r && r->status == 200) {
        res.set_content(r->body, "application/json");
        return;
      }
    }
    reply_error(res, 503, "no live copy answered /v1/models");
  });

  // GET /metrics -> every copy's Prometheus text in one body (node_router_metrics.h).
  // Each copy not marked dead is asked on its own thread, with the connect and probe timeouts
  // /v1/models uses, so the scrape takes at most their sum whatever the copy count. `is_dead` takes
  // the policy mutex for one read per copy; nothing is held while a copy is asked or the texts are
  // merged, and the forwarding path is not touched. Served during start-up too: the router's own
  // gauges say how many copies answered.
  add_get(kRouterMetrics, [this](const httplib::Request &req, httplib::Response &res) {
    const size_t n = impl_->ups.size();
    std::vector<CopyMetrics> got(n);
    // With an identity provider each copy's stage sees the client's credential.
    const bool pass = identity_ != nullptr;
    const httplib::Headers client = pass ? end_to_end_headers(req) : httplib::Headers();
    const auto scrape = [this, &got, pass, &client](size_t i) {
      httplib::Client cli(impl_->ups[i].first, impl_->ups[i].second);
      set_timeouts(cli, cfg_.connect_timeout_s, cfg_.probe_timeout_s);
      auto r = pass ? cli.Get("/metrics", client) : cli.Get("/metrics");
      if (r && r->status == 200) {
        got[i].body = std::move(r->body);
        got[i].state = CopyScrape::kScraped;
      }
    };
    std::vector<std::thread> asking;
    asking.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      got[i].copy = static_cast<int>(i);
      if (policy_.is_dead(static_cast<int>(i))) {
        got[i].state = CopyScrape::kDead;
        continue;
      }
      try {
        asking.emplace_back(scrape, i);
      } catch (const std::system_error &) {
        scrape(i); // no thread to be had: ask this copy on the handler's own thread
      }
    }
    for (auto &t : asking)
      t.join();
    res.set_content(merge_copy_metrics(got), kNodeMetricsContentType);
  });
}

NodeRouter::~NodeRouter() { stop(); }

ProbeResult NodeRouter::probe_copy(size_t i, std::chrono::steady_clock::time_point since,
                                   bool always) {
  const int copy = static_cast<int>(i);
  Impl::ProbeSlot &slot = impl_->probes[i];
  std::lock_guard<std::mutex> lk(slot.mu);
  if (!always) {
    if (policy_.is_dead(copy))
      return ProbeResult::kDown;
    if (slot.last_ok > since)
      return ProbeResult::kUp; // a probe that started after the failure passed
  }
  const auto started = std::chrono::steady_clock::now();
  httplib::Client cli(impl_->ups[i].first, impl_->ups[i].second);
  set_timeouts(cli, cfg_.probe_timeout_s, cfg_.probe_timeout_s);
  // The probe carries no credential. The plugin ABI (admission.h) gives the
  // router no credential of its own for internal calls, so a copy's identity
  // provider must admit TND_ROUTE_HEALTH from the router's loopback peer, or
  // every copy reads DOWN (docs/user/trusted-network.md, "Node router").
  auto r = cli.Get("/health");
  const int failed_errno = errno;
  if (r && r->status == 200) {
    slot.unanswered = 0;
    slot.last_ok = started;
    RankLoad parsed;
    const bool ok = parse_rank_load(r->body, parsed);
    policy_.probe_alive_with_load(copy, ok, parsed.seats, parsed.host_seats);
    // Every successful parse republishes the prices: a rank that stops reporting
    // one clears it (0 = unmeasured) rather than leaving a stale price the
    // tie-break would keep trusting after a block-size or restore-cost change.
    if (ok)
      policy_.set_seat_prices({parsed.kv_admission.restore_us_per_block,
                               parsed.kv_admission.prefill_us_per_token,
                               parsed.kv_admission.block_tokens});
    {
      std::lock_guard<std::mutex> load_lk(impl_->loads_mu);
      if (ok)
        impl_->loads[i] = std::move(parsed);
      else
        impl_->loads[i].reported = false;
    }
    return ProbeResult::kUp;
  }
  if (!r && classify_forward_fault(r.error(), failed_errno) == ForwardFault::kLocal) {
    // The router could not open the probe's socket: nothing is known about the copy.
    policy_.note_local_socket_error();
    return ProbeResult::kLocal;
  }
  // The copy ACCEPTED the probe and did not answer: it is busy, which is what a full worker
  // pool looks like from here, not dead. Take kProbeUnansweredBeforeDown of these in a row
  // before saying DOWN. An answered non-200 (a real health failure) and a refused connection
  // keep marking DOWN at once.
  if (!r && classify_forward_fault(r.error(), failed_errno) == ForwardFault::kAfterConnect &&
      ++slot.unanswered < kProbeUnansweredBeforeDown) {
    return ProbeResult::kUnknown;
  }
  slot.unanswered = 0;
  policy_.mark_dead(copy, r ? "health " + std::to_string(r->status) : httplib::to_string(r.error()));
  return ProbeResult::kDown;
}

int NodeRouter::bind() {
  if (impl_->bound_port > 0)
    return impl_->bound_port;
  impl_->bound_port = cfg_.port == 0 ? impl_->srv.bind_to_any_port(cfg_.host)
                                     : (impl_->srv.bind_to_port(cfg_.host, cfg_.port)
                                            ? cfg_.port
                                            : -1);
  return impl_->bound_port;
}

void NodeRouter::serve() {
  if (bind() < 0)
    throw std::runtime_error("node router: cannot bind " + cfg_.host + ":" +
                             std::to_string(cfg_.port));
  log_line("serving " + cfg_.host + ":" + std::to_string(impl_->bound_port) +
           " in front of " + std::to_string(impl_->ups.size()) + " copies");
  {
    char line[200];
    std::snprintf(line, sizeof line,
                  "metrics: GET /metrics asks each live copy for /metrics (connect %g s, read %g s: "
                  "the router's connect and probe timeouts) and answers one body, engine=<copy>",
                  cfg_.connect_timeout_s, cfg_.probe_timeout_s);
    log_line(line);
  }
  if (!policy_.ready())
    log_line("not ready until all " + std::to_string(impl_->ups.size()) +
             " copies are UP (start-up deadline " +
             std::to_string(static_cast<long>(cfg_.ready_deadline_s)) + " s" +
             (cfg_.copy_pids.empty() ? "" : "; a copy whose process exits is not waited for") +
             ")");
  // Held until both threads exist, together with stop(): either stop() already ran and nothing
  // starts, or the threads exist and `listening_` is set before stop() looks at them.
  std::unique_lock<std::mutex> life(life_mu_);
  if (stopping_.load()) {
    log_line("stop requested before serve() started; not serving");
    return;
  }
  running_.store(true);
  listening_.store(true);
  monitor_ = std::thread([this] {
    while (running_.load()) {
      for (size_t i = 0; i < impl_->ups.size() && running_.load(); ++i)
        probe_copy(i, std::chrono::steady_clock::now(), /*always=*/true);
      if (!policy_.ready()) {
        // A copy whose process is gone will never pass a probe: stop waiting
        // for it. tnd-serve reaps its children every 200 ms, so a dead copy
        // does not linger as a zombie that kill(pid, 0) still finds.
        for (size_t i = 0; i < cfg_.copy_pids.size(); ++i)
          if (cfg_.copy_pids[i] > 0 && ::kill(cfg_.copy_pids[i], 0) != 0 && errno == ESRCH)
            policy_.mark_exited(static_cast<int>(i));
        policy_.check_ready();
      }
      const auto until = std::chrono::steady_clock::now() +
                         std::chrono::milliseconds(static_cast<int>(cfg_.health_interval_s * 1000));
      while (running_.load() && std::chrono::steady_clock::now() < until)
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
  });
  // Its own thread: probes of dead or slow ranks, and a long health interval,
  // must not space the stats lines further than kStatsIntervalS.
  stats_ = std::thread([this] {
    while (running_.load()) {
      if (const std::string stats = policy_.stats_line(); !stats.empty())
        log_line(stats);
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
  });
  life.unlock();
  impl_->srv.listen_after_bind();
  listening_.store(false);
}

void NodeRouter::stop() {
  {
    std::lock_guard<std::mutex> lk(life_mu_);
    stopping_.store(true);
    running_.store(false);
  }
  if (impl_) {
    // New forwards are refused from here on; the ones in flight are cut below,
    // and every held conversation is answered 503 instead of waiting.
    impl_->cuts.close();
    policy_.stop_holds();
    // Repeat until serve() has returned: the first server stop is a no-op while serve() has not
    // reached listen() yet, and a forward registered before its socket connected is not cut by
    // the first sweep (httplib::Client::stop() only shuts a socket that is open). Each pass
    // takes microseconds; a thread stuck in a socket call we cannot reach ends the loop at the
    // budget, and node_router_main.cpp's deadline takes over.
    const auto budget = std::chrono::milliseconds(
        static_cast<long>((cfg_.connect_timeout_s + 1.0) * 1000.0));
    const auto give_up = std::chrono::steady_clock::now() + budget;
    for (;;) {
      // httplib::Server::stop() asserts that the socket is still open, so it runs once.
      if (impl_->srv.is_running() && !server_stop_sent_.exchange(true))
        impl_->srv.stop();
      impl_->cuts.cut_all();
      if (!listening_.load() && impl_->cuts.size() == 0)
        break;
      if (std::chrono::steady_clock::now() >= give_up) {
        log_line("stop: serve() still running after " + std::to_string(budget.count()) + " ms, " +
                 std::to_string(impl_->cuts.size()) +
                 " forward(s) open; a client thread is stuck reading or writing its own socket");
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  }
  if (monitor_.joinable())
    monitor_.join();
  if (stats_.joinable())
    stats_.join();
}

} // namespace distributed
} // namespace tnd
