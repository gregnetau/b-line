// Xenithium · host gate: Muse-Glimmer's output parser (parser_muse.cpp). No model, no device.
// Every output is fed whole, one byte at a time and in random chunks: the three must agree, and equal the expectation.
// The first two outputs are what the W4-g32 pack wrote on a B70 for those requests.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "xenithium/text/chat.hpp"
#include "xenithium/text/chat_formats.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/json.hpp"

namespace {
namespace json = xenithium::json;
namespace text = xenithium::text;
int g_pass = 0, g_fail = 0;
void check(bool ok, const std::string &what) {
  if (ok) ++g_pass;
  else {
    ++g_fail;
    std::printf("FAIL  %s\n", what.c_str());
  }
}

struct Parsed {
  std::string reasoning, content, calls;  // calls: name(args) joined with ';'
  bool operator==(const Parsed &o) const { return reasoning == o.reasoning && content == o.content && calls == o.calls; }
};

Parsed fold(const std::vector<text::Delta> &d) {
  Parsed p;
  for (const auto &x : d) {
    if (x.kind == text::Delta::reasoning) p.reasoning += x.text;
    else if (x.kind == text::Delta::content) p.content += x.text;
    else if (x.kind == text::Delta::tool_start) p.calls += (p.calls.empty() ? "" : ";") + x.text;
    else p.calls += "(" + x.text + ")";
  }
  return p;
}

enum Mode { with_tools, no_tools, choice_none };

Parsed run(const text::ChatFormat &f, const json::Value &tools, Mode mode, const std::string &out, int chunk, unsigned seed) {
  auto p = mode == choice_none ? f.parser_no_tool_calls(true) : mode == no_tools ? f.parser(true, false) : f.parser(true, &tools);
  std::vector<text::Delta> d;
  std::mt19937 rng(seed);
  for (size_t i = 0; i < out.size();) {
    const size_t n = chunk > 0 ? static_cast<size_t>(chunk) : chunk == 0 ? out.size() : 1 + rng() % 9;
    p->feed(std::string_view(out).substr(i, n), d);
    i += std::min(n, out.size() - i);
  }
  p->finish(d);
  return fold(d);
}

void expect(const text::ChatFormat &f, const json::Value &tools, Mode mode, const std::string &name, const std::string &out,
            const Parsed &want) {
  const Parsed whole = run(f, tools, mode, out, 0, 0);
  check(whole == want, name + ": whole\n  reasoning " + whole.reasoning + "\n  content " + whole.content + "\n  calls " + whole.calls);
  check(run(f, tools, mode, out, 1, 0) == whole, name + ": one byte at a time");
  for (unsigned s = 1; s <= 20; ++s) check(run(f, tools, mode, out, -1, s) == whole, name + ": random chunks");
}

// The Muse format without the renderer's own naming of tool results: the template's search does it.
class Searching final : public text::ChatFormat {
 public:
  bool render(const json::Value &, const json::Value *, const text::ChatOptions &, std::string &, std::string &) const override { return false; }
  bool thinking(const json::Value *v) const override { return f_->thinking(v); }
  std::unique_ptr<text::OutputParser> parser(bool a, bool b) const override { return f_->parser(a, b); }

 private:
  std::unique_ptr<text::ChatFormat> f_ = text::open_chat_format("muse");
};

// Tool results named by the renderer give the text the template's own search gives (XEN_MUSE_TEMPLATE = the checkpoint's
// chat_template.jinja; default: its tool branch).
void test_tool_result_names() {
  std::string tpl = R"({%- for message in messages -%}{%- if message['role'] == 'tool' -%}{%- set tname = message.get('name') -%}{%- if not tname -%}
{%- set tcid = message.get('tool_call_id') -%}{%- set tns = namespace(name=tcid if tcid else '') -%}{%- for m in messages -%}{%- if m.get('tool_calls') -%}
{%- for tc in m['tool_calls'] -%}{%- if tcid is not none and tc.id is defined and tc.id == tcid -%}{%- set tns.name = tc.function.name -%}{%- endif -%}{%- endfor -%}
{%- endif -%}{%- endfor -%}{%- set tname = tns.name -%}{%- endif -%}{%- if not tname -%}{{- raise_exception('no name') -}}{%- endif -%}[{{ tname }}]{%- endif -%}{%- endfor -%})";
  bool real = false;
  if (const char *p = std::getenv("XEN_MUSE_TEMPLATE")) {
    std::ifstream in(p);
    tpl.assign(std::istreambuf_iterator<char>(in), {});
    real = true;
  }
  std::string err;
  std::shared_ptr<const text::jinja::Template> t = text::jinja::Template::parse(tpl, &err);
  check(t != nullptr, "template parses: " + err);
  if (!t) return;
  const auto fast = text::make_jinja_chat_format(text::open_chat_format("muse"), t, json::Value::object(), false, "");
  const auto slow = text::make_jinja_chat_format(std::make_unique<Searching>(), t, json::Value::object(), false, "");
  check(fast->forced_native_calls() && fast->names_tool_results(), "the template's wrapper passes the format's answers on");
  if (real) {  // the template prints a response_format's schema
    json::Value v, rf;
    json::parse(R"([{"role":"user","content":"go"}])", v);
    json::parse(R"({"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object","properties":{"colour_word":{"type":"string"}}}}})", rf);
    text::ChatOptions o;
    std::string a, b, e;
    const bool ra = fast->render(v, nullptr, o, a, e);
    o.response_format = &rf;
    const bool rb = fast->render(v, nullptr, o, b, e);
    check(ra && rb && a.find("colour_word") == std::string::npos && b.find("colour_word") != std::string::npos, "response_format's schema is in the prompt: " + e);
  }
  for (int n : {1, 7, real ? 500 : 40}) {
    std::string m = R"([{"role":"user","content":"go"})";
    for (int k = 0; k < n; ++k) {
      const std::string id = k % 5 == 3 ? "same" : "c" + std::to_string(k);  // an id used again: the last call's name counts
      m += R"(,{"role":"assistant","content":"","tool_calls":[{"id":")" + id + R"(","type":"function","function":{"name":"tool_)" + std::to_string(k % 9) +
           R"(","arguments":"{\"a\":1}"}}]},{"role":"tool","tool_call_id":")" + (k % 11 == 10 ? "unknown" : id) + R"(","content":"out"})";
    }
    json::Value v;
    check(json::parse(m + "]", v), "messages json");
    text::ChatOptions o;
    std::string a, b, ea, eb;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ra = fast->render(v, nullptr, o, a, ea);
    const auto t1 = std::chrono::steady_clock::now();
    const bool rb = slow->render(v, nullptr, o, b, eb);
    const auto t2 = std::chrono::steady_clock::now();
    check(ra && rb && a == b && !a.empty(), "tool results named as the template's search names them, " + std::to_string(n) + ": " + ea + eb);
    std::printf("tool results %d: named %.1f ms, searched %.1f ms\n", n, std::chrono::duration<double, std::milli>(t1 - t0).count(),
                std::chrono::duration<double, std::milli>(t2 - t1).count());
  }
}
}  // namespace

int main() {
  test_tool_result_names();
  auto f = text::open_chat_format("muse");
  check(f != nullptr, "open_chat_format(muse)");
  if (!f) return 1;
  json::Value tools;
  check(json::parse(R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{
        "city":{"type":"string"},"days":{"type":"integer"},"opts":{"type":"object"},"metric":{"type":"boolean"}}}}},
        {"type":"function","function":{"name":"fs.read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}])", tools), "tools json");

  const std::string call = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                           "<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
  expect(*f, tools, no_tools, "answer", " to=self<|message|>17*23 = 391.<|eom|><|start|>assistant to=user<|message|>391",
         {"17*23 = 391.", "391", ""});
  expect(*f, tools, with_tools, "commentary and a call",
         " to=self<|message|>Need call get_weather<|eom|><|start|>assistant to=commentary<|message|>I'll check.<|eom|>"
         "<|start|>assistant to=get_weather<|message|>" + call,
         {"Need call get_weather", "I'll check.", R"(get_weather({"city": "Paris", "days": 3}))"});
  expect(*f, tools, with_tools, "two calls, typed values, a value over several lines",
         " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
         "<atem:parameter name=\"opts\">{\"a\": [1, 2]}</atem:parameter>\n<atem:parameter name=\"metric\">true</atem:parameter>\n"
         "</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant to=fs.read<|message|><atem:function_calls>\n"
         "<atem:invoke name=\"fs.read\">\n<atem:parameter name=\"path\">a\nb < c</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>",
         {"", "", R"(get_weather({"opts": {"a": [1, 2]}, "metric": true});fs.read({"path": "a\nb < c"}))"});
  expect(*f, tools, with_tools, "no recipient is the user", "<|message|>Hello <there> | you", {"", "Hello <there> | you", ""});
  expect(*f, tools, with_tools, "two reasoning messages, two content messages",
         " to=self<|message|>one<|eom|><|start|>assistant to=self<|message|>two<|eom|><|start|>assistant to=commentary<|message|>A<|eom|>"
         "<|start|>assistant to=user<|message|>B<|eot|>",
         {"one\n\ntwo", "A\n\nB", ""});
  expect(*f, tools, with_tools, "a tool the request does not have is content", " to=rm_rf<|message|><atem:invoke name=\"rm_rf\"></atem:invoke>",
         {"", "<atem:invoke name=\"rm_rf\"></atem:invoke>", ""});
  expect(*f, tools, no_tools, "a call with no tools is content", " to=get_weather<|message|>" + call, {"", call, ""});
  expect(*f, tools, choice_none, "tool_choice none drops the call",
         " to=commentary<|message|>Checking.<|eom|><|start|>assistant to=get_weather<|message|>" + call, {"", "Checking.", ""});
  // a call the output ends inside of is returned as written, never as a call: an agent would run it with half a value
  const std::string open_call = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n", city = "<atem:parameter name=\"city\">Par";
  for (const std::string &cut : {open_call + city, open_call + city + "is</atem:para", open_call + city + "is</atem:parameter>\n<atem:par",
                                 open_call + city + "is</atem:parameter>\n", std::string("<atem:function_calls>\n<atem:invoke name=\"get_wea")})
    expect(*f, tools, with_tools, "a call cut off is content: " + cut, " to=get_weather<|message|>" + cut, {"", cut, ""});
  expect(*f, tools, with_tools, "a call closed by its message keeps its parameters without </atem:invoke>",
         " to=get_weather<|message|>" + open_call + city + "is</atem:parameter>\n<|eom|><|start|>assistant to=user<|message|>ok",
         {"", "ok", R"(get_weather({"city": "Paris"}))"});
  const std::string second = "<atem:invoke name=\"fs.read\">\n<atem:parameter name=\"path\">";
  expect(*f, tools, with_tools, "two invokes in one message are two calls",
         " to=get_weather<|message|>" + open_call + city + "is</atem:parameter>\n</atem:invoke>\n" + second + "a</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
         {"", "", R"(get_weather({"city": "Paris"});fs.read({"path": "a"}))"});
  expect(*f, tools, with_tools, "the second of two invokes cut off", " to=get_weather<|message|>" + open_call + city + "is</atem:parameter>\n</atem:invoke>\n" + second + "a",
         {"", second + "a", R"(get_weather({"city": "Paris"}))"});
  expect(*f, tools, with_tools, "call markup inside a value is the value",
         " to=fs.read<|message|>" + second + "</atem:invoke><atem:invoke name=\"get_weather\"></atem:parameter>\n</atem:invoke>",
         {"", "", R"(fs.read({"path": "</atem:invoke><atem:invoke name=\"get_weather\">"}))"});
  {  // $ref schemas (Pydantic, FastMCP): the value is typed by what the reference names
    json::Value rt;
    check(json::parse(R"([{"type":"function","function":{"name":"t","parameters":{"type":"object","$defs":{"P":{"type":"object","properties":{"a":{"type":"integer"}}},
          "L":{"$ref":"#/$defs/L"},"N":{"properties":{"a":{}}}},"properties":{"p":{"$ref":"#/$defs/P"},"q":{"anyOf":[{"$ref":"#/$defs/P"},{"type":"null"}]},"l":{"$ref":"#/$defs/L"},
          "n":{"$ref":"#/$defs/N"},"m":{"$ref":"#/$defs/missing"},"s":{"type":"string"}}}}}])", rt), "$ref tools json");
    std::string b = "<atem:invoke name=\"t\">";
    for (const char *k : {"p", "q", "n", "m", "l", "s"}) b += std::string("<atem:parameter name=\"") + k + "\">{\"a\": 1}</atem:parameter>";
    expect(*f, rt, with_tools, "$ref parameters are typed", " to=t<|message|>" + b + "</atem:invoke>",
           {"", "", R"(t({"p": {"a": 1}, "q": {"a": 1}, "n": {"a": 1}, "m": "{\"a\": 1}", "l": "{\"a\": 1}", "s": "{\"a\": 1}"}))"});
  }
  // Issue #109: redundant namespaces (X.X, functions.X, tools.X, default.X) resolve to declared bare tools;
  // exact declared dotted tools (fs.read) stay intact; unknown prefixes / undeclared leaves stay content.
  const auto named = [](const std::string &n) {
    return " to=" + n + "<|message|><atem:function_calls>\n<atem:invoke name=\"" + n + "\">\n</atem:invoke>\n</atem:function_calls><|eot|>";
  };
  for (const char *q : {"get_weather.get_weather", "functions.get_weather", "tools.get_weather", "default.get_weather"})
    expect(*f, tools, with_tools, std::string("a needless namespace is dropped: ") + q, named(q), {"", "", "get_weather({})"});
  expect(*f, tools, with_tools, "resolved tool still applies schema arg typing",
         " to=get_weather.get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather.get_weather\">\n"
         "<atem:parameter name=\"metric\">true</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>",
         {"", "", R"(get_weather({"metric": true}))"});
  expect(*f, tools, with_tools, "declared dotted tool name stays intact", named("fs.read"), {"", "", "fs.read({})"});
  for (const char *q : {"other.get_weather", "functions.rm_rf", "functions.fs.read", "get_weather.rm_rf", "functions."})
    expect(*f, tools, with_tools, std::string("an undeclared name stays content: ") + q, named(q),
           {"", std::string("<atem:function_calls>\n<atem:invoke name=\"") + q + "\">\n</atem:invoke>\n</atem:function_calls>", ""});
  {  // markup tokens told from the same characters written as text (Detokenizer::tag_markup)
    auto tag = [](std::string t) {
      for (const char *m : {"<|start|>", "<|message|>", "<|eom|>"})
        for (size_t p = 0; (p = t.find(std::string("{") + m, p)) != std::string::npos; ++p) t[p] = text::kMarkupTag;
      return t;
    };
    auto parse = [&](const std::string &out, bool structured, int chunk) {
      auto p = f->parser(true, &tools);
      p->configure(true, structured);
      std::vector<text::Delta> d;
      for (size_t i = 0; i < out.size(); i += static_cast<size_t>(chunk)) p->feed(std::string_view(out).substr(i, static_cast<size_t>(chunk)), d);
      p->finish(d);
      return fold(d);
    };
    const std::string lit = "a <|start|>assistant to=self<|message|>x<|eom|><|eot|> b";
    const std::string o1 = tag(" to=self{<|message|>see <|eom|>{<|eom|>{<|start|>assistant to=user{<|message|>" + lit);
    const std::string o2 = tag(" to=fs.read{<|message|><atem:invoke name=\"fs.read\"><atem:parameter name=\"path\">" + lit + "</atem:parameter></atem:invoke>");
    const std::string o3 = tag(" to=commentary{<|message|>Working.{<|eom|>{<|start|>assistant to=user{<|message|>{\"a\": 1}");
    for (int chunk : {1, 3, 1000}) {
      check(parse(o1, false, chunk) == Parsed{"see <|eom|>", lit, ""}, "marker text in an answer is text, chunks of " + std::to_string(chunk));
      check(parse(o2, false, chunk) == Parsed{"", "", "fs.read({\"path\": \"" + lit + "\"})"}, "marker text in an argument is text, chunks of " + std::to_string(chunk));
      check(parse(o3, true, chunk) == Parsed{"Working.", "{\"a\": 1}", ""}, "a commentary message beside a constrained answer is reasoning");
      check(parse(o3, false, chunk) == Parsed{"", "Working.\n\n{\"a\": 1}", ""}, "without a constraint it is content");
    }
  }
  {  // the API's effort words
    auto eff = [&](const char *w, text::Flag think) {
      json::Value v = w ? json::Value::string(w) : json::Value(), store;
      text::ChatOptions o;
      o.reasoning_effort = w ? &v : nullptr;
      o.enable_thinking = think;
      const json::Value *e = f->effort_for(o, store);
      return e && e->is_string() ? e->str : std::string("-");
    };
    const auto un = text::Flag::unset;
    check(eff("none", un) == "low" && eff("minimal", un) == "low" && eff("low", un) == "low" && eff("Medium", un) == "medium" && eff("high", un) == "high" &&
              eff("xhigh", un) == "xhigh" && eff("max", un) == "xhigh" && eff(nullptr, un) == "-" && eff("silly", un) == "silly",
          "effort words go to the template's");
    check(eff(nullptr, text::Flag::no) == "low" && eff("high", text::Flag::no) == "low" && eff(nullptr, text::Flag::yes) == "-", "thinking off is the lowest effort");
  }
  std::printf("chat-muse: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
