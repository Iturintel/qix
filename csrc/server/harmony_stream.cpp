#include "csrc/server/harmony_stream.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <tuple>  // std::tuple in split(): not pulled in by the other headers under GCC 12

namespace tnd {
namespace server {

namespace {

constexpr char kStart[] = "<|start|>";
constexpr char kChannel[] = "<|channel|>";
constexpr char kConstrain[] = "<|constrain|>";
constexpr char kMessage[] = "<|message|>";
constexpr char kEnd[] = "<|end|>";
constexpr char kReturn[] = "<|return|>";
constexpr char kCall[] = "<|call|>";

std::string trim(const std::string& s) {
  size_t b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) return "";
  size_t e = s.find_last_not_of(" \t\r\n");
  return s.substr(b, e - b + 1);
}

// " to={name}" anywhere in `header` -> name, with that span erased from
// `header` so the role/channel scan below does not see it. `to=` has no
// closing marker of its own: the grammar example `<|channel|>commentary
// to=functions.get_weather <|constrain|>json` ends it at the next space or
// the next `<|...|>` marker, whichever comes first.
std::string extract_recipient(std::string& header) {
  const std::string needle = " to=";
  size_t pos = header.find(needle);
  if (pos == std::string::npos) return "";
  size_t val_start = pos + needle.size();
  size_t val_end = header.find_first_of(" <", val_start);
  if (val_end == std::string::npos) val_end = header.size();
  std::string recipient = header.substr(val_start, val_end - val_start);
  header.erase(pos, val_end - pos);
  return recipient;
}

// Pulls one `<|marker|>{value}` span out of `header`, where `{value}` runs to
// the next `<|...|>` marker or the end of the header. Returns "" and leaves
// `header` untouched when `marker` is not present.
std::string extract_tagged(std::string& header, const std::string& marker) {
  size_t pos = header.find(marker);
  if (pos == std::string::npos) return "";
  size_t val_start = pos + marker.size();
  size_t val_end = header.find("<|", val_start);
  if (val_end == std::string::npos) val_end = header.size();
  std::string value = trim(header.substr(val_start, val_end - val_start));
  header.erase(pos, val_end - pos);
  return value;
}

}  // namespace

HarmonyView harmony_view(const std::string& text) {
  HarmonyView v;
  for (const HarmonyMessage& m : HarmonyStreamSplitter().split(text)) {
    std::string body = m.content;
    // A message still growing may end in the first bytes of its terminator (`<|e` of `<|end|>`).
    // They are not text: drop an unclosed `<|` tail, so what was sent is never taken back.
    if (m.stop.empty()) {
      const size_t lt = body.rfind("<|");
      if (lt != std::string::npos && body.find("|>", lt) == std::string::npos) body.resize(lt);
      else if (!body.empty() && body.back() == '<') body.pop_back();  // the `<` of a `<|` to come
    }
    if (m.channel == "analysis") v.reasoning += body;
    else if (m.channel == "final") v.content += body;
  }
  return v;
}

std::vector<HarmonyMessage> HarmonyStreamSplitter::split(const std::string& text) const {
  // Same convention as the C++ core's ops (torch_bindings.cpp `engage_mark`): the first
  // call proves the gpt-oss Harmony path is live; a gate greps `TND-ENGAGE.*LIVE`.
  static std::atomic<uint64_t> engaged{0};
  if (engaged.fetch_add(1, std::memory_order_relaxed) == 0) {
    std::fprintf(stderr, "[TND-ENGAGE][core] harmony_stream LIVE - first invocation; "
                         "gpt-oss replies are split into Harmony channels.\n");
    std::fflush(stderr);
  }
  std::vector<HarmonyMessage> out;
  size_t pos = 0;
  const size_t n = text.size();

  while (pos < n) {
    // One message's header runs from here to the next `<|message|>`. No
    // `<|message|>` left means the stream ended mid-header (e.g. a bare
    // `<|start|>assistant` with nothing after it yet) -- nothing to split
    // out, so stop.
    size_t msg_pos = text.find(kMessage, pos);
    if (msg_pos == std::string::npos) break;

    std::string header = text.substr(pos, msg_pos - pos);
    // A leading `<|start|>` is optional (the stream's first message may
    // start straight at `<|channel|>` or even straight at the role, for a
    // `tool`-role reply with no channel at all); strip it when present.
    size_t start_pos = header.find(kStart);
    if (start_pos != std::string::npos) {
      header.erase(start_pos, std::string(kStart).size());
    }

    HarmonyMessage msg;
    msg.recipient = extract_recipient(header);
    msg.channel = extract_tagged(header, kChannel);
    msg.content_type = extract_tagged(header, kConstrain);
    // The channel is one word. The gpt-oss chat template writes an assistant tool call in the
    // history as `<|channel|>commentary json<|message|>`: the content type follows the channel
    // name with no `<|constrain|>`. Keep the first word as the channel and the rest as the
    // content type, so `commentary json` is the commentary channel.
    const size_t sp = msg.channel.find_first_of(" \t\n");
    if (sp != std::string::npos) {
      const std::string rest = trim(msg.channel.substr(sp));
      msg.channel.resize(sp);
      if (msg.content_type.empty()) msg.content_type = rest;
    }
    msg.role = trim(header);
    if (msg.role.empty()) msg.role = default_role_;

    size_t content_start = msg_pos + std::string(kMessage).size();
    size_t end_pos = text.find(kEnd, content_start);
    size_t return_pos = text.find(kReturn, content_start);
    size_t call_pos = text.find(kCall, content_start);

    size_t stop_pos = std::string::npos;
    const char* stop_marker = nullptr;
    size_t stop_len = 0;
    for (auto cand : {std::tuple<size_t, const char*, size_t>{end_pos, "end", sizeof(kEnd) - 1},
                      std::tuple<size_t, const char*, size_t>{return_pos, "return", sizeof(kReturn) - 1},
                      std::tuple<size_t, const char*, size_t>{call_pos, "call", sizeof(kCall) - 1}}) {
      size_t p = std::get<0>(cand);
      if (p != std::string::npos && (stop_pos == std::string::npos || p < stop_pos)) {
        stop_pos = p;
        stop_marker = std::get<1>(cand);
        stop_len = std::get<2>(cand);
      }
    }

    if (stop_pos == std::string::npos) {
      // Content is still growing: everything to the end of `text` is this
      // message's content so far, and it is not terminated yet.
      msg.content = text.substr(content_start);
      msg.stop = "";
      out.push_back(std::move(msg));
      break;
    }

    msg.content = text.substr(content_start, stop_pos - content_start);
    msg.stop = stop_marker;
    out.push_back(std::move(msg));
    pos = stop_pos + stop_len;
  }

  return out;
}

}  // namespace server
}  // namespace tnd
