// Xenithium · Muse-Glimmer's output parser and chat format: messages addressed to a recipient.
#include "chat_internal.hpp"
#include "xenithium/text/chat_formats.hpp"

namespace xenithium::text {
namespace {
using namespace chat::detail;
using std::string_view;

constexpr string_view kStart = "<|start|>", kMessage = "<|message|>", kEom = "<|eom|>", kEot = "<|eot|>";

// The reply is a run of messages. The prompt ends at "<|start|>assistant", so the output opens inside a header:
//   [ to=RECIPIENT]<|message|>BODY<|eom|><|start|>assistant to=RECIPIENT<|message|>BODY ... <|eot|>
// (the tokenizer keeps these four tokens in the decoded text: tokenizer.cpp). Recipient "self" is reasoning,
// "user" and "commentary" (and no recipient) are content, any other recipient is a tool call whose body is
//   <atem:function_calls><atem:invoke name="NAME"><atem:parameter name="K">V</atem:parameter>...</atem:invoke></atem:function_calls>
// one call a message (every <atem:invoke> is returned when the model writes several). Parameter values are taken as written and typed by the tool's schema. Messages of one kind are
// joined with a blank line. A call to a name the request does not have, or with no tools in the request, is returned
// as content, as written; so is a call the output ends inside of (max_tokens, a stop string, an error): half a value
// must not reach the client as a call. no_calls (tool_choice "none"): every call is dropped.
class MuseParser final : public OutputParser {
 public:
  MuseParser(bool tools, const Value *schemas, bool no_calls) : tools_(tools), no_calls_(no_calls), schemas_(schemas) {}

  void configure(bool tagged, bool structured) override {
    structured_ = structured;
    for (std::string *m : {&start_, &message_, &eom_, &eot_})
      if (tagged && (*m)[0] != kMarkupTag) m->insert(m->begin(), kMarkupTag);
  }
  void feed(string_view s, std::vector<Delta> &out) override {
    pending_.append(s);
    drain(out, false);
  }
  void finish(std::vector<Delta> &out) override {
    drain(out, true);
    if (!header_ && kind_ == call) end_call(out, false);
    pending_.clear();
  }
  int tool_calls() const override { return count_; }
  bool tool_markup() const override { return markup_; }

 private:
  enum Kind : uint8_t { reasoning, content, call };

  // the bytes at the end of s that may be the start of a marker: kept until more text arrives
  size_t held(string_view s) const {
    for (size_t n = std::min(s.size(), message_.size() - 1); n > 0; --n) {
      const string_view tail = s.substr(s.size() - n);
      for (string_view m : {string_view(start_), string_view(message_), string_view(eom_), string_view(eot_)})
        if (m.substr(0, n) == tail) return n;
    }
    return 0;
  }

  void drain(std::vector<Delta> &out, bool final) {
    for (;;) {
      const string_view s = pending_;
      if (header_) {
        const size_t m = s.find(message_);
        if (m == string_view::npos) {
          if (final) pending_.clear();  // a header with no body
          return;
        }
        open(s.substr(0, m));
        pending_.erase(0, m + message_.size());
        continue;
      }
      size_t end = string_view::npos, skip = 0;
      for (string_view m : {string_view(eom_), string_view(eot_), string_view(start_)}) {
        const size_t p = s.find(m);
        if (p < end) end = p, skip = m.size();
      }
      const bool closed = end != string_view::npos;
      const size_t take = closed ? end : final ? s.size() : s.size() - held(s);
      text(s.substr(0, take), out);
      if (!closed) {
        pending_.erase(0, take);
        return;
      }
      const bool start = s.substr(end, skip) == start_;
      pending_.erase(0, end + skip);
      if (kind_ == call) end_call(out, true);
      // <|eom|> and <|eot|> leave the parser between messages: text there is dropped until the next header
      header_ = true;
      between_ = !start;
    }
  }

  void open(string_view header) {
    header_ = false;
    if (between_) {  // the header starts at <|start|>: drop what came before it
      const size_t p = header.rfind(start_);
      header = p == string_view::npos ? string_view() : header.substr(p + start_.size());
    }
    between_ = false;
    const size_t to = header.find("to=");
    recipient_ = to == string_view::npos ? std::string("user") : std::string(py_strip(header.substr(to + 3)));
    // (a commentary message beside a constrained answer would make the content no document: it is reported as reasoning)
    kind_ = recipient_ == "self" || (structured_ && recipient_ == "commentary") ? reasoning : recipient_ == "user" || recipient_ == "commentary" || recipient_.empty() ? content : call;
    first_ = true;
    body_.clear();
  }

  void text(string_view t, std::vector<Delta> &out) {
    if (t.empty()) return;
    if (kind_ == call) {
      body_ += t;
      return;
    }
    emit(kind_ == reasoning ? Delta::reasoning : Delta::content, t, out);
  }

  void emit(Delta::Kind k, string_view t, std::vector<Delta> &out) {
    bool &any = k == Delta::reasoning ? any_reasoning_ : any_content_;
    std::string piece;
    if (first_ && any) piece = "\n\n";
    first_ = false;
    any = true;
    piece += t;
    if (!out.empty() && out.back().kind == k) out.back().text += piece;
    else out.push_back({k, std::move(piece), 0});
  }

  static string_view attr_name(string_view tag) {
    const size_t a = tag.find("name=\"");
    if (a == string_view::npos) return {};
    const size_t b = tag.find('"', a + 6);
    return b == string_view::npos ? string_view() : tag.substr(a + 6, b - a - 6);
  }

  struct Invoke {
    std::string name;
    Value args = Value::object();
    size_t from = 0, to = 0;  // its text in the body
    bool tag = false;         // opened by <atem:invoke ...>
    bool closed = false;      // </atem:invoke> was written
    bool cut = false;         // ends inside a tag or a parameter's value
  };

  // The calls of one message's body, in order. Values are skipped whole, so markup inside a value is not read as a tag.
  std::vector<Invoke> invokes(string_view raw) const {
    constexpr string_view inv = "<atem:invoke", iend = "</atem:invoke>", par = "<atem:parameter", pend = "</atem:parameter>";
    std::vector<Invoke> v(1);
    v[0].name = recipient_;
    v[0].to = raw.size();
    for (size_t pos = 0; (pos = raw.find('<', pos)) != string_view::npos;) {
      const string_view t = raw.substr(pos);
      const bool open = t.substr(0, inv.size()) == inv, param = t.substr(0, par.size()) == par;
      if (t.substr(0, iend.size()) == iend) {
        v.back().closed = true;
        v.back().to = pos + iend.size();
        pos += iend.size();
      } else if (open || param) {
        if (open && v.back().tag) {  // the next call
          if (!v.back().closed) v.back().to = pos;
          v.emplace_back();
          v.back().name = recipient_;
          v.back().from = pos;
          v.back().to = raw.size();
        }
        Invoke &c = v.back();
        c.tag |= open;
        const size_t e = raw.find('>', pos);
        if (e == string_view::npos) {
          c.cut = true;
          break;
        }
        const string_view key = attr_name(raw.substr(pos, e - pos));
        pos = e + 1;
        if (open) {
          if (!key.empty()) c.name = std::string(key);
          continue;
        }
        const size_t v1 = raw.find(pend, pos);
        if (v1 == string_view::npos) {
          c.cut = true;
          break;
        }
        if (!key.empty()) c.args.set(std::string(key), Value::string(std::string(raw.substr(pos, v1 - pos))));
        pos = v1 + pend.size();
      } else {
        ++pos;
      }
    }
    return v;
  }

  // ended: a marker closed the message; false = the output stopped inside it (the end of the reply too: <|eot|> is not
  // in the decoded text), where only </atem:invoke> tells a finished call from a cut one.
  void end_call(std::vector<Delta> &out, bool ended) {
    kind_ = content;
    markup_ = true;
    if (no_calls_) return;
    const string_view raw = body_;
    auto written = [&](string_view t) {
      first_ = true;
      emit(Delta::content, t, out);
    };
    if (!tools_) return written(raw);
    std::vector<Invoke> v = invokes(raw);
    auto usable = [&](Invoke &c) {
      if (!known(c.name)) c.name = declared_name(c.name);
      return known(c.name) && !c.cut && (c.closed || ended);
    };
    size_t good = 0;
    std::vector<bool> ok(v.size());
    for (size_t i = 0; i < v.size(); ++i) good += ok[i] = usable(v[i]);
    if (good == 0) return written(raw);  // not a call this request can make: the reader sees what was written
    for (size_t i = 0; i < v.size(); ++i) {
      Invoke &c = v[i];
      if (!ok[i]) {
        written(raw.substr(c.from, c.to - c.from));
        continue;
      }
      fix_arg_types(c.args, schemas_, c.name);
      out.push_back({Delta::tool_start, c.name, count_});
      out.push_back({Delta::tool_args, json::dump(c.args, json::Style::python), count_});
      ++count_;
    }
  }

  bool known(const std::string &name) const {
    if (!schemas_ || !schemas_->is_array()) return true;
    for (const auto &t : schemas_->arr) {
      const Value *f = t.get_object("function");
      const std::string *n = f ? f->get_string("name") : nullptr;
      if (n && *n == name) return true;
    }
    return false;
  }

  // Muse occasionally qualifies an un-namespaced declared tool as "Read.Read", "functions.Read",
  // "tools.Read", or "default.Read". Resolve only when the written name is undeclared, contains
  // a single dot, the prefix is redundant, and the leaf matches a declared tool.
  std::string declared_name(const std::string &name) const {
    const size_t dot = name.find('.');
    if (dot == std::string::npos || name.find('.', dot + 1) != std::string::npos || !schemas_ || !schemas_->is_array())
      return name;
    const std::string ns = name.substr(0, dot), leaf = name.substr(dot + 1);
    if (leaf.empty()) return name;
    const bool redundant = ns == leaf || ns == "functions" || ns == "tools" || ns == "default";
    return redundant && known(leaf) ? leaf : name;
  }

  const bool tools_, no_calls_;
  const Value *schemas_;
  std::string start_{kStart}, message_{kMessage}, eom_{kEom}, eot_{kEot};
  bool structured_ = false;
  bool header_ = true, between_ = false, first_ = true, any_reasoning_ = false, any_content_ = false, markup_ = false;
  Kind kind_ = content;
  std::string pending_, recipient_, body_;
  int count_ = 0;
};

// Structured output (response_format, guided_json): the grammar applies to the body of the reply's content message
// only. The reply opens inside a header and usually reasons first ("to=self"), so a grammar that starts at the first
// token writes its JSON where the header belongs: the parser above then finds no <|message|> and the content is empty.
// This holds the grammar back while headers, reasoning and tool-call bodies are written, and lets it run from the
// <|message|> of a content message to that message's end.
struct MuseGateIds {
  int32_t start, message, eom;
};

class MuseGate final : public core::TokenConstraint {
 public:
  MuseGate(std::unique_ptr<core::TokenConstraint> inner, const Tokenizer &tok, MuseGateIds ids)
      : inner_(std::move(inner)), tok_(tok), ids_(ids) {}
  const uint64_t *allowed() override { return state_ == body ? inner_->allowed() : nullptr; }
  void accept(int32_t token) override {
    if (token == ids_.start) {
      state_ = header;
      header_.clear();
    } else if (token == ids_.message && state_ == header) {
      const size_t to = header_.find("to=");
      const string_view r = to == std::string::npos ? string_view("user") : py_strip(string_view(header_).substr(to + 3));
      // as MuseParser::open: only the first message to the user is the document
      const bool content = r == "user" || r.empty();  // (a commentary message is free text: reasoning, MuseParser::configure)
      state_ = content && !used_ ? body : free;
      used_ = used_ || content;
    } else if (state_ == header) {
      tok_.decode_piece(token, header_, false);
    } else if (state_ == body) {
      if (token == ids_.eom)
        state_ = free;
      else
        inner_->accept(token);
    }
  }

 private:
  enum State : uint8_t { header, body, free };
  std::unique_ptr<core::TokenConstraint> inner_;
  const Tokenizer &tok_;
  MuseGateIds ids_;
  State state_ = header;  // the prompt ends at "<|start|>assistant"
  bool used_ = false;
  std::string header_;
};

class MuseGateSpec final : public core::ConstraintSpec {
 public:
  MuseGateSpec(std::shared_ptr<const core::ConstraintSpec> inner, const Tokenizer &tok, MuseGateIds ids)
      : inner_(std::move(inner)), tok_(tok), ids_(ids) {}
  std::unique_ptr<core::TokenConstraint> start() const override {
    return std::make_unique<MuseGate>(inner_->start(), tok_, ids_);
  }

 private:
  std::shared_ptr<const core::ConstraintSpec> inner_;
  const Tokenizer &tok_;
  MuseGateIds ids_;
};

// Prompts come from the checkpoint's chat_template.jinja (the Jinja format wraps this one): there is no built-in
// renderer. The model always reasons; the template takes reasoning_effort low / medium / high / xhigh.
class MuseChat final : public ChatFormat {
 public:
  bool render(const Value &, const Value *, const ChatOptions &, std::string &, std::string &err) const override {
    err = "Muse-Glimmer has no built-in chat template: serve it with the checkpoint's chat_template.jinja";
    return false;
  }
  bool thinking(const Value *) const override { return true; }
  std::unique_ptr<OutputParser> parser(bool, bool tools) const override { return std::make_unique<MuseParser>(tools, nullptr, false); }
  std::unique_ptr<OutputParser> parser(bool, const Value *tools) const override {
    const bool have = tools && !tools->is_null();
    return std::make_unique<MuseParser>(have, have ? tools : nullptr, false);
  }
  std::unique_ptr<OutputParser> parser_no_tool_calls(bool) const override { return std::make_unique<MuseParser>(false, nullptr, true); }
  bool exclude_tools_on_none() const override { return true; }
  bool forced_native_calls() const override { return true; }
  bool names_tool_results() const override { return true; }
  bool tagged_markup() const override { return true; }
  bool prompts_response_format() const override { return true; }
  // The template takes low / medium / high / xhigh and the model always reasons: the API's other words go to the nearest one, and
  // thinking switched off is the least of it.
  const Value *effort_alias(const Value *e, Value &store) const override {
    if (!e || e->is_null()) return e;
    const char *to = nullptr;
    if (e->is_bool()) to = e->b ? nullptr : "low";
    else if (e->is_string()) {
      const std::string k = ascii_lower(std::string(py_strip(e->str)));
      for (const char *w : {"none", "off", "false", "disabled", "minimal", "low"})
        if (k == w) to = "low";
      for (const char *w : {"medium", "high", "xhigh"})
        if (k == w) to = w;
      for (const char *w : {"max", "ultra"})
        if (k == w) to = "xhigh";
    }
    if (!to) return e->is_bool() ? nullptr : e;  // the template names the words it takes
    store = Value::string(to);
    return &store;
  }
  const Value *effort_for(const ChatOptions &opt, Value &store) const override {
    if (opt.enable_thinking == Flag::no) {
      store = Value::string("low");
      return &store;
    }
    return effort_alias(opt.reasoning_effort, store);
  }
  void finish_content(std::string &content, bool tool_markup) const override {
    if (tool_markup) content.erase(0, skip_space(content, 0));
  }
  std::vector<string_view> reasoning_efforts() const override { return {"low", "medium", "high", "xhigh"}; }
  string_view default_reasoning_effort() const override { return "xhigh"; }
  std::shared_ptr<const core::ConstraintSpec> content_constraint(std::shared_ptr<const core::ConstraintSpec> inner,
                                                                 const Tokenizer &tok) const override {
    const MuseGateIds ids{tok.token_id(kStart), tok.token_id(kMessage), tok.token_id(kEom)};
    if (!inner || ids.start < 0 || ids.message < 0) return inner;  // not Muse-Glimmer's vocabulary: as before
    return std::make_shared<MuseGateSpec>(std::move(inner), tok, ids);
  }
};

}  // namespace

std::unique_ptr<ChatFormat> make_muse_chat_format() { return std::make_unique<MuseChat>(); }

}  // namespace xenithium::text
