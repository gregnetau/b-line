// A model family's chat format: the template that turns OpenAI messages into prompt text,
// and the parser that turns generated text back into reasoning, content and tool calls.
// The server and the core are written only against this interface; each arch provides its
// implementation (src/arch/<id>/chat.cpp) and one line in text:open_chat_format.
// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/core/engine.hpp"     // ConstraintSpec
#include "xenithium/text/tokenizer.hpp"  // TextSpan
#include "xenithium/util/json.hpp"

namespace xenithium::text {

// A template variable as Jinja sees it: absent / undefined, the literal true, the literal
// false, or something else (a string, a number: defined, but neither `is true` nor `is false`).
enum class Flag : uint8_t { unset, yes, no, other };
Flag flag_of(const json::Value *v);  // nullptr and JSON null -> unset

struct ChatOptions {
  bool add_generation_prompt = true;
  Flag enable_thinking = Flag::unset;
  Flag preserve_thinking = Flag::unset;
  const json::Value *reasoning_effort = nullptr;  // as passed (string expected); nullptr = unset
  // The request's chat_template_kwargs object as sent (nullptr = none): a Jinja-rendered format passes every member to
  // the template, then the fields above over it.
  const json::Value *kwargs = nullptr;
  const json::Value *response_format = nullptr;  // the request's object (ChatFormat::prompts_response_format)
  // The server has image input: image_url content parts render as the template's image placeholder (one per
  // image, in message order); false = they are refused (400).
  bool images = false;
  // Qwen4: "high" and an unset effort render as xhigh.
  // The thinking-budget table still keys on the word the client sent.
  // Server: --effort-raise 1 / XEN_EFFORT_RAISE=1.
  bool effort_raise = false;
  // not null = a format that knows its reference tokenization (Qwen4: encoding_qwen4.py's segments) fills the
  // rendered text's spans here (Tokenizer::encode_spans); left empty = tokenize the text flat (Tokenizer::encode).
  std::vector<TextSpan> *spans = nullptr;
  // q38 markup guard (Qwen3.8): the added-token texts to keep as text inside request data (Tokenizer::added_texts()); the Jinja
  // path needs it (Marker). Null = no guard (the Qwen4 span encoder path above).
  const std::vector<std::string> *guard = nullptr;
};

// One piece of parsed output, in order.
// reasoning / content: text to append to that field.
// tool_start: a new tool call; text = the function name, index = 0, 1... per request.
// tool_args: that call's complete arguments (a JSON object text), once per call.
struct Delta {
  enum Kind : uint8_t { reasoning, content, tool_start, tool_args } kind = content;
  std::string text;
  int index = 0;
};

// Streaming output parser: fed the detokenized text as it is generated.
class OutputParser {
 public:
  virtual ~OutputParser() = default;
  virtual void feed(std::string_view text, std::vector<Delta> &out) = 0;
  virtual void finish(std::vector<Delta> &out) = 0;  // end of generation: release everything held back
  virtual int tool_calls() const = 0;  // tool calls emitted so far
  // Tool-call markup was seen (a call, possibly dropped: no tools, a malformed call); a
  // non-streaming result strips the content then (finish_content).
  virtual bool tool_markup() const { return tool_calls() > 0; }
  // Before the first feed. tagged: the markup tokens' text comes behind text::kMarkupTag (Detokenizer::tag_markup), so the same
  // characters written as ordinary text are text. structured: the answer is constrained (response_format, a forced call), so
  // only its own message may be content.
  virtual void configure(bool tagged, bool structured) { (void)tagged, (void)structured; }
};

class ChatFormat {
 public:
  virtual ~ChatFormat() = default;
  // messages: the request's `messages` array; tools: its `tools` array or nullptr. Applies the
  // request normalisation, then renders the template. false + err (the
  // message a 400 carries) when the template or the normalisation rejects the request.
  virtual bool render(const json::Value &messages, const json::Value *tools, const ChatOptions &opt,
                      std::string &out, std::string &err) const = 0;
  // Does the generated text start inside the reasoning block for this request? (the parser's
  // view of chat_template_kwargs.enable_thinking: Python truthiness, default true)
  virtual bool thinking(const json::Value *enable_thinking) const = 0;
  virtual std::unique_ptr<OutputParser> parser(bool thinking, bool tools) const = 0;
  // Same, given the request's `tools` array (nullptr = the request has none). Prefer this one:
  // each parsed argument is coerced to the type its parameter schema declares
  // ("5" -> 5 for an integer), which needs the schemas, not just whether tools exist.
  virtual std::unique_ptr<OutputParser> parser(bool thinking, const json::Value *tools) const {
    return parser(thinking, tools != nullptr);
  }
  // tool_choice "none" with tools: the tools are still rendered; calls in the output are
  // dropped (never returned) and the text around them is content, not stripped.
  virtual std::unique_ptr<OutputParser> parser_no_tool_calls(bool thinking) const { return parser(thinking, false); }
  // A whole (non-streamed) answer's content once the parser finished (tool_markup: the parser's
  // tool_markup): the adjustment a stream cannot know in advance.
  // qwen38: content before tool-call markup loses its leading whitespace.
  virtual void finish_content(std::string &content, bool tool_markup) const { (void)content, (void)tool_markup; }
  // tool_choice "none": true = the prompt is rendered without the tools (Flint), false = rendered with them (the
  // parser still drops calls).
  virtual bool exclude_tools_on_none() const { return false; }
  // c762: tool_choice "required" / a named function constrains the output to this format's OWN call markup
  // (text::compile_dsml_call_constraint: DeepSeek-V4.1's DSML block, which its parser reads) instead of the JSON form
  // ([{name, parameters}] / the arguments object, turned into calls by the server).
  virtual bool dsml_calls() const { return false; }
  // tool_choice "required" / a named function: the model may still answer with the format's own call markup, which the
  // JSON grammar does not reach (Muse-Glimmer's addressed messages: only a content body is constrained). true = the parser
  // gets the tools and its calls are the answer; the guided JSON is read only when it found none.
  virtual bool forced_native_calls() const { return false; }
  // The template looks up a tool result's function by its tool_call_id, over the whole conversation for every result:
  // true = the Jinja renderer sets the message's `name` to what that search finds (the text is the same).
  virtual bool names_tool_results() const { return false; }
  // The parser tells a markup token from the same characters written as text (OutputParser::configure tagged).
  virtual bool tagged_markup() const { return false; }
  // The template prints the request's response_format (ChatOptions::response_format) into the prompt.
  virtual bool prompts_response_format() const { return false; }
  // The format reports its own reference tokenization's spans (Qwen4: encoding_qwen4.py's segments) whatever the markup guard
  // says: the server then tokenizes with Tokenizer::encode_spans and never with the Qwen3.8 guard path.
  virtual bool native_spans() const { return false; }
  // The reasoning effort the template sees for the request's (nullptr = unset): the format's aliases resolved (Qwen4:
  // none -> off, minimal -> low, medium -> high, max / ultra -> xhigh), else the value itself. `store` may hold the
  // result.
  virtual const json::Value *effort_alias(const json::Value *effort, json::Value &store) const {
    (void)store;
    return effort;
  }
  // The effort the template is rendered with for this request: effort_alias(opt.reasoning_effort), and (Qwen4) an explicit
  // enable_thinking=false wins over any non-off effort (some clients, Open WebUI among them, send
  // reasoning_effort=minimal together with enable_thinking=false; that pair was a 400 "Conflicting thinking settings").
  virtual const json::Value *effort_for(const ChatOptions &opt, json::Value &store) const { return effort_alias(opt.reasoning_effort, store); }
  // The reasoning_effort values this chat format genuinely distinguishes (empty = no effort tiers, only thinking on/off).
  // Reported in GET /v1/models so clients show only the levels the loaded model really supports.
  virtual std::vector<std::string_view> reasoning_efforts() const { return {}; }
  virtual std::string_view default_reasoning_effort() const { return {}; }
  // Structured output on a format whose reply is framed by its own markup (Muse-Glimmer's addressed messages): the
  // constraint the engine gets. `inner` is the compiled grammar, starting at once; the result holds it back until the
  // reply's content body opens, so the markup around the body is written freely. Default: inner as it is (a format
  // whose reasoning ends at one token is handled by the grammar's own start_after).
  virtual std::shared_ptr<const core::ConstraintSpec> content_constraint(std::shared_ptr<const core::ConstraintSpec> inner,
                                                                         const Tokenizer &) const {
    return inner;
  }
};

// The chat format of an arch id (model:Arch:id); nullptr when the arch has none. Its renderer is the arch's
// built-in one (the checkpoint's template rendered by hand).
std::unique_ptr<ChatFormat> open_chat_format(std::string_view arch_id);

// The same with the renderer chosen by `source`:
// "auto" the checkpoint's own chat template (chat_template.jinja / tokenizer_config.json) through the Jinja
// interpreter (text/jinja.hpp); the built-in renderer when it has none or it does not parse;
// "builtin" the built-in renderer;
// "jinja" the checkpoint's template, nullptr when it has none or it does not parse;
// a path that template file through the interpreter (nullptr when it does not parse).
// The output parser, the request normalisation and the arch's options stay the built-in format's. note (optional):
// which renderer was chosen and why.
std::unique_ptr<ChatFormat> open_chat_format(std::string_view arch_id, const std::string &model_dir, std::string_view source = "auto",
                                             std::string *note = nullptr);

}  // namespace xenithium:text
