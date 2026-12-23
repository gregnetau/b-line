// Xenithium · Inkling-2-Mini chat format and streaming output parser.
#include "chat_internal.hpp"
#include "xenithium/text/chat_formats.hpp"

namespace xenithium::text {
namespace {
using namespace chat::detail;
using std::string_view;

constexpr string_view kModel = "<|message_model|>";
constexpr string_view kThink = "<|content_thinking|>";
constexpr string_view kText = "<|content_text|>";
constexpr string_view kToolJson = "<|content_invoke_tool_json|>";
constexpr string_view kToolText = "<|content_invoke_tool_text|>";
constexpr string_view kEndMsg = "<|end_message|>";
constexpr string_view kEos = "<|content_model_end_sampling|>";

class InklingParser final : public OutputParser {
 public:
  InklingParser(bool tools, bool no_calls) : tools_(tools), no_calls_(no_calls) {}

  void feed(string_view s, std::vector<Delta> &out) override {
    pending_.append(s);
    drain(out, false);
  }
  void finish(std::vector<Delta> &out) override {
    drain(out, true);
    flush_tool(out);
    pending_.clear();
  }
  int tool_calls() const override { return count_; }
  bool tool_markup() const override { return markup_; }

 private:
  enum State : uint8_t { init, reasoning, content, tool_json, tool_text };

  static size_t held(string_view s) {
    constexpr string_view kMarks[] = {kModel, kThink, kText, kToolJson, kToolText, kEndMsg, kEos};
    size_t max_len = 0;
    for (auto m : kMarks) max_len = std::max(max_len, m.size());
    for (size_t n = std::min(s.size(), max_len - 1); n > 0; --n) {
      const string_view tail = s.substr(s.size() - n);
      for (auto m : kMarks)
        if (m.size() > n && m.substr(0, n) == tail) return n;
    }
    return 0;
  }

  void emit_text(std::vector<Delta> &out, string_view chunk) {
    if (chunk.empty()) return;
    if (state_ == reasoning) {
      out.push_back(Delta{Delta::reasoning, std::string(chunk), 0});
    } else if (state_ == tool_json || state_ == tool_text) {
      tool_buf_.append(chunk);
    } else {
      out.push_back(Delta{Delta::content, std::string(chunk), 0});
    }
  }

  void flush_tool(std::vector<Delta> &out) {
    if (state_ != tool_json && state_ != tool_text) return;
    if (!tool_buf_.empty() && tools_ && !no_calls_) {
      markup_ = true;
      json::Value v;
      std::string err;
      if (json::parse(tool_buf_, v, &err) && v.is_object()) {
        const std::string *name = v.get_string("name");
        const json::Value *args = v.get("arguments");
        if (!args) args = v.get("parameters");
        if (name && !name->empty()) {
          const std::string arg_s = args ? (args->is_string() ? args->str : json::dump(*args)) : "{}";
          out.push_back(Delta{Delta::tool_start, *name, count_});
          out.push_back(Delta{Delta::tool_args, arg_s, count_});
          ++count_;
          tool_buf_.clear();
          state_ = init;
          return;
        }
      }
      // Fallback: emit unparsed tool payload as content
      out.push_back(Delta{Delta::content, tool_buf_, 0});
    }
    tool_buf_.clear();
    state_ = init;
  }

  void drain(std::vector<Delta> &out, bool final) {
    constexpr string_view kMarks[] = {kModel, kThink, kText, kToolJson, kToolText, kEndMsg, kEos};
    for (;;) {
      size_t best_pos = npos;
      string_view best_m;
      for (auto m : kMarks) {
        const size_t p = pending_.find(m);
        if (p != npos && p < best_pos) {
          best_pos = p;
          best_m = m;
        }
      }
      if (best_pos == npos) {
        const size_t keep = final ? 0 : held(pending_);
        if (pending_.size() > keep) {
          emit_text(out, string_view(pending_).substr(0, pending_.size() - keep));
          pending_.erase(0, pending_.size() - keep);
        }
        return;
      }
      if (best_pos > 0) emit_text(out, string_view(pending_).substr(0, best_pos));
      pending_.erase(0, best_pos + best_m.size());
      if (best_m == kThink) {
        flush_tool(out);
        state_ = reasoning;
      } else if (best_m == kText) {
        flush_tool(out);
        state_ = content;
      } else if (best_m == kToolJson) {
        flush_tool(out);
        state_ = tool_json;
      } else if (best_m == kToolText) {
        flush_tool(out);
        state_ = tool_text;
      } else if (best_m == kEndMsg || best_m == kModel || best_m == kEos) {
        flush_tool(out);
        state_ = init;
      }
    }
  }

  bool tools_ = false;
  bool no_calls_ = false;
  bool markup_ = false;
  int count_ = 0;
  State state_ = init;
  std::string pending_;
  std::string tool_buf_;
};

class InklingChat final : public ChatFormat {
 public:
  bool render(const Value &, const Value *, const ChatOptions &, std::string &, std::string &err) const override {
    err = "Inkling-2-Mini uses the checkpoint chat_template.jinja";
    return false;
  }
  bool thinking(const Value *) const override { return true; }
  std::unique_ptr<OutputParser> parser(bool, bool tools) const override { return std::make_unique<InklingParser>(tools, false); }
  std::unique_ptr<OutputParser> parser(bool, const Value *tools) const override {
    const bool have = tools && !tools->is_null();
    return std::make_unique<InklingParser>(have, false);
  }
  std::unique_ptr<OutputParser> parser_no_tool_calls(bool) const override { return std::make_unique<InklingParser>(false, true); }
  bool exclude_tools_on_none() const override { return true; }
  std::vector<string_view> reasoning_efforts() const override { return {"none", "minimal", "low", "medium", "high", "xhigh", "max"}; }
  string_view default_reasoning_effort() const override { return "high"; }
};

}  // namespace

std::unique_ptr<ChatFormat> make_inkling_chat_format() { return std::make_unique<InklingChat>(); }

}  // namespace xenithium::text
