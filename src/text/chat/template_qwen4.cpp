// Xenithium · Qwen4's chat template (Qwen4-35B-A3B, qwen4_moe: tokenizer-compat/chat_template.jinja) rendered by hand over
// the normalised conversation, byte-equal to that template through the Jinja path (tests/test_chat.cpp,
// tests/data/chat_golden_qwen4.json, rendered by Python jinja2). The format differs from qwen38's:
//   * the first turn is always the template's own system turn "Reasoning effort is set to {xhigh|high|low|off}." (+ the
//     tools block); a request's system / developer messages follow as their own system turns, in place;
//   * an assistant turn is "<think>{reasoning}</think>{content}{calls}" with no newlines around the tags (effort off and
//     no reasoning: "<think></think>"), reasoning and content stripped;
//   * tool results are "<|im_start|>tool\n{content}\n<|im_end|>\n" turns; a run of text tool results whose every
//     tool_call_id names a call of the last assistant turn is sorted into that turn's call order;
//   * the generation prompt opens the reasoning block: "<|im_start|>assistant\n<think>" (+ "</think>" with effort off);
//   * preserve_thinking defaults to true (false: reasoning only on and after the last user turn).
// Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#include "chat_internal.hpp"

#include <algorithm>

namespace xenithium::text::chat::detail {

namespace {

bool effort_known(const std::string &e) { return e == "xhigh" || e == "high" || e == "low" || e == "off"; }

void tojson(const Value &v, std::string &out) { json::write(v, out, json::Style::python); }  // `| tojson`: json.dumps, keys unsorted

// `{{ x }}` of a non-string value: Python str()
std::string str_of(const Value &v) {
  std::string s;
  py_str(v, s, true);
  return s;
}

// The template's render_reasoning macro (before its | trim).
std::string render_reasoning(const Value &r) {
  std::string out;
  if (r.is_string()) return r.str;
  if (r.is_array()) {
    for (const Value &item : r.arr) {
      if (item.is_string()) {
        out += item.str;
      } else if (item.is_object()) {
        const Value *ty = item.get("type");
        if (!ty || ty->is_null() || (ty->is_string() && ty->str == "text")) {
          const Value *t = item.get("text");
          // item.get('text', '') | default('', true): a falsy text prints nothing
          if (t && !t->is_null() && !(t->is_string() && t->str.empty()) && !(t->is_bool() && !t->b) && !(t->is_number() && t->num == 0))
            out += t->is_string() ? t->str : str_of(*t);
        } else {
          tojson(item, out);
        }
      } else {
        tojson(item, out);  // (a number / bool / null item: `item.get` fails in Jinja; not a shape a request sends)
      }
    }
    return out;
  }
  if (!r.is_null()) tojson(r, out);
  return out;
}

constexpr std::string_view kToolsIntro =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within "
    "<tools></tools> XML tags:\n<tools>\n";
constexpr std::string_view kToolsOutro =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
    "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";

}  // namespace

// Request efforts outside Qwen4's four (the OpenAI / vLLM names clients send) onto them, so a request that served on
// qwen38 is not a 400 here: none / false / 0 / disabled -> off, minimal -> low, medium -> high, max / ultra -> xhigh;
// any case, surrounding spaces ignored. the JSON false and 0 too (the server already reads them as thinking off,
// server/chat_request.hpp, and Qwen3.8's renderer served them): off. Anything else is returned as is (the template
// rejects it).
const Value *qwen4_effort_alias(const Value *e, Value &store) {
  if (e && ((e->is_bool() && !e->b) || (e->is_number() && e->num == 0))) {
    store = Value::string("off");
    return &store;
  }
  if (!e || !e->is_string()) return e;
  std::string k(py_strip(e->str));
  k = ascii_lower(k);
  const char *to = nullptr;
  if (effort_known(k)) to = nullptr;
  else if (k == "none" || k == "false" || k == "0" || k == "disabled") to = "off";
  else if (k == "minimal") to = "low";
  else if (k == "medium") to = "high";
  else if (k == "max" || k == "ultra") to = "xhigh";
  else return e;
  if (!to) {
    if (k == e->str) return e;
    store = Value::string(k);
    return &store;
  }
  store = Value::string(to);
  return &store;
}

// enable_thinking=false (explicit) wins over a non-off effort, so every effort word a client may pair with it works:
// none / minimal / low / medium / high / xhigh / max / ultra all render as off. Without the explicit false the alias
// alone applies (none/minimal -> off/low as before: minimal alone stays low, the server maps its own "none" to
// enable_thinking=false before this point, server/chat_request.hpp). A value the template would reject (a bogus effort
// string) is still returned as is, so "banana" stays a 400 even with enable_thinking=false.
const Value *qwen4_effort_for(const text::ChatOptions &opt, Value &store) {
  // --effort-raise: the word "high" as sent, and no effort at all, think at xhigh.
  // Only the literal "high": medium (-> high by the alias) stays high, and enable_thinking=false still wins.
  if (opt.effort_raise && opt.enable_thinking != text::Flag::no && opt.enable_thinking != text::Flag::other) {
    const Value *o = opt.reasoning_effort;
    const bool unset = !o || o->is_null();
    const bool high = o && o->is_string() && ascii_lower(std::string(py_strip(o->str))) == "high";
    if (unset || high) {
      store = Value::string("xhigh");
      return &store;
    }
  }
  Value alias;
  const Value *e = qwen4_effort_alias(opt.reasoning_effort, alias);
  if (opt.enable_thinking == text::Flag::no && e && !e->is_null() && e->is_string() && effort_known(e->str)) {
    store = Value::string("off");
    return &store;
  }
  if (e == &alias) {
    store = alias;
    return &store;
  }
  return e;
}

bool render_template_qwen4(const std::vector<Message> &msgs0, const std::vector<Value> *tools, const text::ChatOptions &opt, std::string &out,
                           std::string &err) {
  using text::Flag;
  out.clear();
  // ---- the thinking settings (the template's checks, in its order) ----
  const Value *kw_et = opt.kwargs ? opt.kwargs->get("enable_thinking") : nullptr;
  if (opt.enable_thinking == Flag::other)
    return fail(err, "Unexpected enable_thinking " + (kw_et ? str_of(*kw_et) : std::string("?")) + ". Expected true, false or none.");
  const Value *re = opt.reasoning_effort && !opt.reasoning_effort->is_null() ? opt.reasoning_effort : nullptr;
  if (re && !(re->is_string() && effort_known(re->str)))
    return fail(err, "Unexpected reasoning effort " + str_of(*re) + ". Supported efforts are xhigh, high, low and off.");
  std::string effort;
  if (opt.enable_thinking == Flag::unset) {
    effort = re ? re->str : "high";
  } else if (opt.enable_thinking == Flag::yes) {
    if (re && re->str == "off") return fail(err, "Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.");
    effort = re ? re->str : "high";
  } else {
    if (re && re->str != "off") return fail(err, "Conflicting thinking settings: enable_thinking=false with reasoning_effort=" + re->str + ".");
    effort = "off";
  }
  if (opt.preserve_thinking == Flag::other) {
    const Value *pt = opt.kwargs ? opt.kwargs->get("preserve_thinking") : nullptr;
    return fail(err, "Unexpected preserve_thinking " + (pt ? str_of(*pt) : std::string("?")) + ". Expected true, false or none.");
  }
  const bool preserve = opt.preserve_thinking != Flag::no;

  // the reference encoder's segments (encoding_qwen4.py: _sp = scaffold, control tokens parsed; _dt = data, plain
  // text), one span per segment, empty segments skipped (its `if not text: return`). The text is unchanged.
  std::vector<text::TextSpan> *spans = opt.spans;
  if (spans) spans->clear();
  auto sp = [&](std::string_view t) {
    if (t.empty()) return;
    if (spans) spans->push_back({out.size(), true});
    out.append(t);
  };
  auto dt = [&](std::string_view t) {
    if (t.empty()) return;
    if (spans) spans->push_back({out.size(), false});
    out.append(t);
  };
  // a message's content parts: text = data, an image / video placeholder = scaffold (_render_content)
  auto parts = [&](const Message &m) {
    for (size_t k = 0; k < m.parts.size(); ++k) {
      if (k < m.image.size() && m.image[k]) sp(m.parts[k]);
      else dt(m.parts[k]);
    }
  };

  // the effort turn is a system message whose content is data (_render_system over {"content": "Reasoning effort ..."})
  sp("<|im_start|>system\n");
  dt("Reasoning effort is set to " + effort + ".");
  if (tools && !tools->empty()) {  // _render_tools_block
    sp("\n\n");
    sp(kToolsIntro);
    for (const Value &t : *tools) {  // normalised: {type: function, function: {...}} -> `tool | tojson`
      std::string js;
      tojson(t, js);
      dt(js);
      sp("\n");
    }
    // the outro: prose, then the example call "<tool_call>\n" + its XML-ish body (data) + "</tool_call>"
    const std::string_view outro = kToolsOutro;
    const size_t call_o = outro.find("<tool_call>\n"), call_c = outro.rfind("</tool_call>");
    sp(outro.substr(0, call_o));
    sp(outro.substr(call_o, 12));
    dt(outro.substr(call_o + 12, call_c - call_o - 12));
    sp(outro.substr(call_c));
  }
  sp("<|im_end|>\n");

  // ---- tool-result runs into their calls' order (only when every result of the run resolves) ----
  std::vector<const Message *> msgs;
  {
    std::vector<std::string> call_ids;
    struct Pending {
      int position;
      const Message *m;
    };
    std::vector<Pending> pending;
    bool unresolved = false;
    auto flush = [&] {
      if (!unresolved) std::stable_sort(pending.begin(), pending.end(), [](const Pending &a, const Pending &b) { return a.position < b.position; });
      for (const Pending &p : pending) msgs.push_back(p.m);
      pending.clear();
      unresolved = false;
    };
    for (const Message &m : msgs0) {
      if (m.role != "tool") {
        flush();
        if (m.role == "assistant") {
          call_ids.clear();
          for (const ToolCall &c : m.calls) call_ids.push_back(c.id);
        }
        msgs.push_back(&m);
        continue;
      }
      // a tool result with media parts keeps the input order
      for (uint8_t im : m.image) unresolved |= im != 0;
      int pos = -1;
      if (m.tool_call_id) {
        const std::string cid = str_of(*m.tool_call_id);
        for (size_t k = 0; k < call_ids.size(); ++k)
          if (call_ids[k] == cid) {
            pos = static_cast<int>(k);
            break;
          }
      }
      if (pos < 0) unresolved = true;
      pending.push_back({pos, &m});
    }
    flush();
  }

  // with preserve_thinking false, reasoning survives only on and after the last user turn
  int last_user = -1;
  if (!preserve)
    for (size_t i = 0; i < msgs.size(); ++i)
      if (msgs[i]->role == "user") last_user = static_cast<int>(i);

  for (size_t i = 0; i < msgs.size(); ++i) {
    const Message &m = *msgs[i];
    const std::string role = m.role == "developer" ? "system" : m.role;
    if (role == "system" || role == "user") {
      sp("<|im_start|>" + role + "\n");
      parts(m);
      sp("<|im_end|>\n");
    } else if (role == "assistant") {
      std::string reasoning;
      if (!(!preserve && static_cast<int>(i) < last_user) && m.reasoning) reasoning = std::string(py_strip(render_reasoning(*m.reasoning)));
      const std::string full = m.content();
      const std::string_view content = py_strip(full);
      sp("<|im_start|>assistant\n");
      sp("<think>");
      dt(reasoning);  // (effort off and no reasoning: "<think></think>")
      sp("</think>");
      // the content parts with the reference's outer strip (_render_assistant): leading whitespace comes off the
      // first text parts up to a media part or the first part left non-empty; trailing whitespace the same from the end.
      // Each part stays its own span. (Text-only, this is py_strip of the joined content; checked, else one data span.)
      std::vector<std::string_view> ctext(m.parts.begin(), m.parts.end());
      auto media = [&](size_t k) { return k < m.image.size() && m.image[k] != 0; };
      for (size_t k = 0; k < ctext.size(); ++k) {
        if (ctext[k].empty()) continue;
        if (media(k)) break;
        ctext[k] = ctext[k].substr(skip_space(ctext[k], 0));
        if (!ctext[k].empty()) break;
      }
      for (size_t k = ctext.size(); k-- > 0;) {
        if (ctext[k].empty()) continue;
        if (media(k)) break;
        ctext[k] = ctext[k].substr(0, last_nonspace_end(ctext[k]));
        if (!ctext[k].empty()) break;
      }
      std::string joined;
      for (std::string_view t : ctext) joined.append(t);
      if (joined == content) {
        for (size_t k = 0; k < ctext.size(); ++k) {
          if (media(k)) sp(ctext[k]);
          else dt(ctext[k]);
        }
      } else {
        dt(content);
      }
      for (const ToolCall &c : m.calls) {  // _tool_call_segments: "<tool_call>\n" + one data body + "</tool_call>"
        sp("<tool_call>\n");
        std::string body = "<function=" + c.name + ">\n";
        for (const auto &kv : c.args.obj) {
          body.append("<parameter=").append(kv.first).append(">\n");
          if (kv.second.is_string()) body += kv.second.str;
          else tojson(kv.second, body);
          body += "\n</parameter>\n";
        }
        body += "</function>\n";
        dt(body);
        sp("</tool_call>");
      }
      sp("<|im_end|>");
      sp("\n");
    } else if (role == "tool") {
      sp("<|im_start|>tool\n");
      parts(m);
      sp("\n<|im_end|>\n");
    } else {
      return fail(err, "Unexpected message role " + m.role + ". Supported roles are system, developer, user, assistant and tool.");
    }
  }
  if (opt.add_generation_prompt) {
    sp("<|im_start|>assistant\n");
    sp("<think>");
    if (effort == "off") sp("</think>");
  }
  return true;
}

}  // namespace xenithium::text::chat::detail
