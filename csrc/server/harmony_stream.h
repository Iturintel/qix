// Harmony channel split for the TND C++ OpenAI server.
//
// gpt-oss is trained on OpenAI's Harmony response format: every assistant
// message carries a channel -- `analysis` (chain-of-thought, never shown to
// the end user), `commentary` (tool-call bodies and multi-call preambles) or
// `final` (the user-facing answer) -- and a message ends in one of three
// markers: `<|end|>` (one message done, the turn continues), `<|return|>`
// (the turn is over) or `<|call|>` (the turn is over, run the named tool).
// Grammar and token ids verified against openai/harmony's own
// `docs/format.md` (fetched 2026-11-19, `main` branch):
//
//   <|start|>{role}[ to={recipient}]<|channel|>{channel}[ to={recipient}]
//       [<|constrain|>{content_type}]<|message|>{content}<|end|/<|return|>/<|call|>
//
// `{role}` may be a bare role ("assistant") or a tool name ("functions.
// get_weather"); `to=` can sit after the role or after the channel. A
// stream's first message may omit the leading `<|start|>{role}` entirely --
// the caller already knows who is speaking (`StreamableParser(role=...)` in
// the reference implementation) -- so `HarmonyStreamSplitter` takes that
// default role once and fills it in when a message's header is empty.
//
// This is a TEXT splitter, not a token-id state machine: it runs on the
// server's already-decoded text (`IncrementalDetokenizer`'s output), because
// gpt-oss's tokenizer decodes each special token back to its literal
// `<|type|>` bracket form unless skip_special_tokens is set, and a text
// splitter needs no per-model token-id table. The three stop ids
// (`<|return|>` 200002, `<|call|>` 200012) and a model's own EOS id (gpt-oss:
// 199999, its pad_token_id) are a separate concern -- `Tokenizer::
// stop_token_ids()` reads them from the checkpoint's own generation_config,
// not from this file -- because `<|end|>` must NOT stop generation while
// those two must.

#ifndef TND_SERVER_HARMONY_STREAM_H_
#define TND_SERVER_HARMONY_STREAM_H_

#include <string>
#include <vector>

namespace tnd {
namespace server {

// One Harmony message, as split out of a decoded text stream.
struct HarmonyMessage {
  // The header's role/author, e.g. "assistant" or "functions.get_weather".
  // Empty when the header omitted it (the stream's first message, or a
  // continuation after `<|end|>` that starts straight at `<|channel|>`):
  // the caller's default role applies.
  std::string role;
  // "analysis" | "commentary" | "final" | "" (no `<|channel|>` in the header
  // -- a `tool` role's reply to the model is not itself channel-tagged, see
  // the function-calling example in format.md).
  std::string channel;
  // From " to={name}" in the header, after the role or after the channel.
  // "" when the header has none.
  std::string recipient;
  // From "<|constrain|>{type}" in the header (e.g. "json"). "" when absent.
  std::string content_type;
  // The text between `<|message|>` and the terminator, verbatim.
  std::string content;
  // Which marker ended this message: "end", "return", "call", or "" when
  // the stream ended (or was split) before any terminator arrived -- the
  // message is still growing.
  std::string stop;
};

// What an OpenAI chat response carries from one Harmony turn: the `analysis` channel's text as
// `reasoning_content`, the `final` channel's text as `content`. `commentary` (tool preambles and
// calls) is in neither: tool_calls.h reads the calls from it. Both strings only grow as `text` grows, so a
// streaming caller emits the part past what it already sent.
struct HarmonyView {
  std::string reasoning;
  std::string content;
};
HarmonyView harmony_view(const std::string& text);

class HarmonyStreamSplitter {
 public:
  // `default_role` fills a message whose header has no role (see above).
  explicit HarmonyStreamSplitter(std::string default_role = "assistant")
      : default_role_(std::move(default_role)) {}

  // Split the full decoded text of one turn, from its first byte, into its
  // Harmony messages, in order. Call again with the same text plus whatever
  // has been decoded since -- this has no state of its own, so a growing
  // prefix always reparses cleanly. The last element's `stop` is "" when the
  // text ends mid-message (header or content not yet terminated); the
  // caller should not rely on that element's `content` being final.
  std::vector<HarmonyMessage> split(const std::string& text) const;

 private:
  std::string default_role_;
};

}  // namespace server
}  // namespace tnd

#endif  // TND_SERVER_HARMONY_STREAM_H_
