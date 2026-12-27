// BPE tokenizer read from a checkpoint's tokenizer.json, plus the streaming helpers the server
// needs (incremental detokenization, stop strings).
// Pipelines, as the checkpoint declares them:
// - Tekken v15 (NemoChonk): special tokens, case and number split, ranked raw-byte BPE;
// - byte-level (the Qwen family): added tokens matched first on the raw text (never normalised),
// NFC on the rest, the split regex (hand-coded: load refuses a pattern it does not implement),
// the GPT-2 byte-level mapping, then rank-ordered BPE merges;
// - SentencePiece-style (Llama-family checkpoints such as Nanbeige4.3: Metaspace pre-tokenizer, BPE
// with byte fallback): added tokens first, ' ' -> U+2581 and a leading U+2581 on the text's first
// piece, BPE over characters (a character outside the vocab = its bytes' <0xXX> tokens).
// The gate is id equality on a golden corpus per pipeline
// (tests/test_tokenizer.cpp; tests/data/tokenizer_golden.json, tokenizer_golden_sp.json).
// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xenithium::text {

// one span of a rendered chat prompt, from `begin` to the next span's begin (the last: to the end). special = the
// format's scaffold (control tokens are parsed there); false = request data (system / user / tool text, reasoning, tool
// schemas and calls), where special-looking text is ordinary text. Filled by ChatFormat::render (ChatOptions::spans).
struct TextSpan {
  size_t begin = 0;
  bool special = true;
};

// UTF-8 at s[i]: complete (len = its byte count), incomplete (a valid prefix cut by the end
// of s; len = bytes present) or invalid (len = 1).
enum class Utf8 : uint8_t { complete, incomplete, invalid };
Utf8 utf8_at(std::string_view s, size_t i, size_t &len);

class Tokenizer {
 public:
  Tokenizer();
  ~Tokenizer();
  Tokenizer(const Tokenizer &) = delete;
  Tokenizer &operator=(const Tokenizer &) = delete;

  // Reads `<model_dir>/tokenizer.json` (or, when the root has none, `<model_dir>/tokenizer-compat/tokenizer.json`: Qwen4's
  // layout), then <model_dir>/tekken.json (NemoChonk v15). false + err for unsupported configurations.
  bool load(const std::string &model_dir, std::string &err);

  // Text -> ids, without adding special tokens (no BOS: the
  // template carries the markers). Special and added tokens in the text are parsed as tokens.
  // Thread-safe.
  std::vector<int32_t> encode(std::string_view text) const;
  // A byte range [begin, end) of the text.
  struct TextSpan {
    size_t begin = 0, end = 0;
  };
  // Same, except that no special or added token is parsed where one would overlap a span of as_text
  // (ascending, not overlapping): those bytes are encoded as ordinary text. With no spans == encode(text).
  std::vector<int32_t> encode(std::string_view text, std::span<const TextSpan> as_text) const;
  // text -> ids with no added-token matching at all: special-looking text ("<think>", "<|im_end|>") stays ordinary
  // bytes (the Qwen4 reference encoder's data segments: tiktoken disallowed_special=()). Byte-level pipelines only (a
  // SentencePiece-style pipeline treats the text as its first piece).
  std::vector<int32_t> encode_plain(std::string_view text) const;
  // a rendered prompt tokenized span by span, as the Qwen4 reference encoder does (encoding_qwen4.py: each segment
  // on its own, so no BPE piece crosses a span boundary): a special span with encode(), a data span with encode_plain().
  // Empty spans or spans that are not ascending inside the text: encode(text) (the flat form). A data span after the first
  // takes no leading-space prefix (SentencePiece-style pipelines; byte-level BPE ignores it).
  std::vector<int32_t> encode_spans(std::string_view text, const std::vector<text::TextSpan> &spans) const;
  // q38-sec: encode() where an added token is matched only when the whole match lies in special spans, so request data
  // never becomes a control token (a prompt-injection guard: a user, a tool result or a pasted file cannot close its turn
  // and open a system turn with plain text). Re-expressed on top of encode(text, as_text): the text between the matched
  // tokens is pre-tokenized and merged as one piece across span edges, so a prompt whose data holds no added-token text
  // gets exactly encode()'s ids (the flat HF tokenization of the rendered string). Empty spans = encode(); spans that do
  // not start at 0 or are not ascending inside the text = no added token at all (the safe side).
  std::vector<int32_t> encode_guarded(std::string_view text, const std::vector<xenithium::text::TextSpan> &spans) const;
  // q38-sec: the added tokens' texts, the strings encode() matches as tokens (longest first).
  std::vector<std::string> added_texts() const;

  // Ids the tokenizer knows: max id + 1 (added tokens included). The model's vocabulary
  // (lm_head rows) may be larger; ids in between decode to nothing.
  int32_t vocab_size() const;
  // Appends the token's raw bytes (byte-level mapping undone; may be a partial UTF-8
  // sequence). skip_special: special tokens append nothing, except the chat markup the output parsers read (<think>,
  // </think>, <tool_call>, </tool_call>, <tool_response>, </tool_response>: is_markup). Unknown ids append nothing.
  void decode_piece(int32_t id, std::string &out, bool skip_special) const;
  // Whole sequence, invalid UTF-8 replaced by U+FFFD (errors="replace").
  std::string decode(const std::vector<int32_t> &ids, bool skip_special) const;
  // Tekken uses raw bytes here and preserves [THINK], [/THINK], [TOOL_CALLS], [ARGS] and [CALL_ID] as markup.
  // The id of a token's text (a vocabulary entry or an added token), -1 when absent.
  int32_t token_id(std::string_view token) const;
  bool is_special(int32_t id) const;
  // A special token the decode keeps under skip_special: the chat markup above (Qwen4 marks it special, Qwen3.8 does not).
  bool is_markup(int32_t id) const;
  // SentencePiece-style: true; then byte_value(id) is the byte of a <0xXX> token (-1 for any other id) and the
  // decode drops one leading ' ' of the whole text when strips_leading_space.
  bool byte_fallback() const;
  int byte_value(int32_t id) const;
  bool strips_leading_space() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Incremental detokenization for streaming: bytes are released only as complete UTF-8;
// an invalid byte becomes U+FFFD as soon as it is known to be invalid.
// In front of a markup token's text when a Detokenizer tags markup: a control byte no chat text holds in practice.
inline constexpr char kMarkupTag = '\x01';

class Detokenizer {
 public:
  Detokenizer(const Tokenizer &tok, bool skip_special) : tok_(&tok), skip_special_(skip_special) {}
  void push(int32_t id);
  void tag_markup(bool on) { tag_ = on; }  // (not with byte_fallback vocabularies)
  // Appends the text that is final now (keeps an incomplete trailing sequence back).
  void take(std::string &out);
  // Appends everything left (an incomplete tail becomes U+FFFD).
  void flush(std::string &out);

 private:
  const Tokenizer *tok_;
  bool skip_special_, tag_ = false;
  std::string pending_;
  // SentencePiece-style decoding (byte_fallback): the open run of byte tokens, and whether text was released yet
  std::string run_;
  bool started_ = false;
  void end_run();
  void emit(std::string &out);
};

// Stop strings over streamed text: text that could still be the start of a stop string is
// held back; at a match the text before it is released and the match (and everything after)
// dropped (stop strings are not included in the output).
class StopMatcher {
 public:
  StopMatcher() = default;
  explicit StopMatcher(std::vector<std::string> stops);
  // Appends the releasable text; true once a stop string matched (then stays true and
  // appends nothing more).
  bool feed(std::string_view piece, std::string &out);
  void flush(std::string &out);  // the held-back tail (no match came)
  bool stopped() const { return stopped_; }
  // The stop string that matched (empty until one did): the first listed of those found at the earliest position.
  const std::string &matched() const { return matched_; }

 private:
  std::vector<std::string> stops_;
  std::string held_;
  std::string matched_;
  bool stopped_ = false;
  size_t max_len_ = 0;
};

// c792: the ids that end a reply, for a model folder. Order: generation_config.json eos_token_id (int or list), else tokenizer_config.json
// eos_token (string or {"content"}), else the first of <|im_end|>, <|endoftext|>, <｜end▁of▁sentence｜> the tokenizer has. A folder with none of
// these used to give an EMPTY set and the model ran on to max_tokens (DeepSeek-1214 release blocker, c769 S2b). `source` (optional) says which rule hit.
std::vector<int32_t> resolve_eos_ids(const std::string &model_dir, const Tokenizer &tok, std::string *source = nullptr);

}  // namespace xenithium:text
