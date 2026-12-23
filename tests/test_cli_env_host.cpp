// Host-only gate for q38-q4 (B1): CLI-flag env fallbacks in tools/server/options.cpp for direct xenithium-server
// launches (XEN_DRAFTER_CUT, XEN_SAMPLE_THREADS, XEN_KV_SPLIT, XEN_PREFIX_LIVE, XEN_PREFILL_GRAPHS).
// Precedence: explicit CLI flag > environment variable > compiled default; invalid env values exit 2.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../tools/server/options.hpp"
#include "xenithium/serve/options.hpp"

namespace {
int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
int parse_line(const std::vector<const char *> &args, xenithium::serve::Options &o) {
  std::vector<char *> argv;
  for (const char *a : args) argv.push_back(const_cast<char *>(a));
  return xenithium::server_cli::parse(static_cast<int>(argv.size()), argv.data(), o);
}
void clear_env() {
  for (const char *k : {"XEN_DRAFTER_CUT", "XEN_DRAFTER_FEAT_TAP", "XEN_SAMPLE_THREADS", "XEN_KV_SPLIT", "XEN_PREFIX_LIVE", "XEN_PREFILL_GRAPHS", "XEN_MAX_OUTPUT_TOKENS"})
    unsetenv(k);
}
}  // namespace

int main() {
  clear_env();
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && std::fabs(o.drafter_cut - 0.02) < 1e-9 &&
               o.sample_threads == 4 && o.kv_split == "heads" && o.prefix_live == 0 && !o.prefill_graphs && o.max_output_tokens == 0,
           "defaults unchanged when env is unset");
  }
  // Empty env vars keep defaults
  for (const char *k : {"XEN_DRAFTER_CUT", "XEN_DRAFTER_FEAT_TAP", "XEN_SAMPLE_THREADS", "XEN_KV_SPLIT", "XEN_PREFIX_LIVE", "XEN_PREFILL_GRAPHS", "XEN_MAX_OUTPUT_TOKENS"})
    setenv(k, "", 1);
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && std::fabs(o.drafter_cut - 0.02) < 1e-9 &&
               o.sample_threads == 4 && o.kv_split == "heads" && o.prefix_live == 0 && !o.prefill_graphs && o.max_output_tokens == 0,
           "empty env vars keep defaults");
  }
  // Env sets every switch when CLI flag is omitted (including XEN_DRAFTER_CUT=0 overriding 0.02)
  setenv("XEN_DRAFTER_CUT", "0", 1);
  setenv("XEN_SAMPLE_THREADS", "8", 1);
  setenv("XEN_KV_SPLIT", "tokens", 1);
  setenv("XEN_PREFIX_LIVE", "1", 1);
  setenv("XEN_PREFILL_GRAPHS", "1", 1);
  setenv("XEN_MAX_OUTPUT_TOKENS", "65536", 1);
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && o.drafter_cut == 0.0 && o.sample_threads == 8 &&
               o.kv_split == "tokens" && o.prefix_live == 1 && o.prefill_graphs && o.max_output_tokens == 65536,
           "env overrides defaults when CLI flags are omitted");
  }
  // Explicit CLI flags win over env (including explicit 0 / heads)
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--drafter-cut", "0.05", "--sample-threads", "2", "--kv-split",
                       "heads", "--prefix-live", "0", "--prefill-graphs", "0", "--max-output-tokens", "0"},
                      o) == -1 &&
               std::fabs(o.drafter_cut - 0.05) < 1e-9 && o.sample_threads == 2 && o.kv_split == "heads" && o.prefix_live == 0 &&
               !o.prefill_graphs && o.max_output_tokens == 0,
           "CLI flags win over env values");
  }
  // CLI --drafter-cut 0 wins over non-zero env
  clear_env();
  setenv("XEN_DRAFTER_CUT", "0.25", 1);
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--drafter-cut", "0"}, o) == -1 && o.drafter_cut == 0.0,
           "CLI --drafter-cut 0 wins over XEN_DRAFTER_CUT=0.25");
  }
  // Option value equal to a flag name does not suppress env fallback
  clear_env();
  setenv("XEN_SAMPLE_THREADS", "8", 1);
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--served-model-name", "--sample-threads"}, o) == -1 &&
               o.sample_threads == 8,
           "option value matching flag name does not suppress env");
  }
  // Invalid env values exit 2
  auto bad_env = [](const char *k, const char *v, const std::string &why) {
    clear_env();
    setenv(k, v, 1);
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == 2, why);
  };
  bad_env("XEN_DRAFTER_CUT", "-0.1", "XEN_DRAFTER_CUT=-0.1 exits 2");
  bad_env("XEN_DRAFTER_CUT", "1.0", "XEN_DRAFTER_CUT=1.0 exits 2");
  bad_env("XEN_DRAFTER_CUT", "abc", "XEN_DRAFTER_CUT=abc exits 2");
  bad_env("XEN_DRAFTER_CUT", "0.1x", "XEN_DRAFTER_CUT=0.1x exits 2");
  bad_env("XEN_SAMPLE_THREADS", "0", "XEN_SAMPLE_THREADS=0 exits 2");
  bad_env("XEN_SAMPLE_THREADS", "257", "XEN_SAMPLE_THREADS=257 exits 2");
  bad_env("XEN_SAMPLE_THREADS", "8x", "XEN_SAMPLE_THREADS=8x exits 2");
  bad_env("XEN_KV_SPLIT", "bogus", "XEN_KV_SPLIT=bogus exits 2");
  bad_env("XEN_PREFIX_LIVE", "2", "XEN_PREFIX_LIVE=2 exits 2");
  bad_env("XEN_PREFIX_LIVE", "yes", "XEN_PREFIX_LIVE=yes exits 2");
  bad_env("XEN_PREFILL_GRAPHS", "2", "XEN_PREFILL_GRAPHS=2 exits 2");
  bad_env("XEN_PREFILL_GRAPHS", "on", "XEN_PREFILL_GRAPHS=on exits 2");

  for (const char *v : {"-1", "16x", "2147483648"}) {
    bad_env("XEN_MAX_OUTPUT_TOKENS", v, std::string("invalid XEN_MAX_OUTPUT_TOKENS=") + v + " exits 2");
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--max-output-tokens", v}, o) == 2,
           std::string("invalid --max-output-tokens ") + v + " exits 2");
  }

  // Explicit tracking for --drafter-feat-tap / XEN_DRAFTER_FEAT_TAP
  {
    clear_env();
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && o.drafter_feat_tap == 0 && !o.drafter_feat_tap_explicit,
           "drafter_feat_tap unset leaves drafter_feat_tap_explicit=false");
  }
  {
    clear_env();
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--drafter-feat-tap", "0"}, o) == -1 && o.drafter_feat_tap == 0 && o.drafter_feat_tap_explicit,
           "explicit --drafter-feat-tap 0 sets drafter_feat_tap_explicit=true");
  }
  {
    clear_env();
    setenv("XEN_DRAFTER_FEAT_TAP", "0", 1);
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && o.drafter_feat_tap == 0 && o.drafter_feat_tap_explicit,
           "XEN_DRAFTER_FEAT_TAP=0 sets drafter_feat_tap_explicit=true");
  }
  {
    clear_env();
    setenv("XEN_DRAFTER_FEAT_TAP", "1", 1);
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && o.drafter_feat_tap == 1 && o.drafter_feat_tap_explicit,
           "XEN_DRAFTER_FEAT_TAP=1 sets drafter_feat_tap=1 and drafter_feat_tap_explicit=true");
  }
  {
    clear_env();
    setenv("XEN_DRAFTER_FEAT_TAP", "", 1);
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && o.drafter_feat_tap == 0 && !o.drafter_feat_tap_explicit,
           "empty XEN_DRAFTER_FEAT_TAP leaves drafter_feat_tap_explicit=false");
  }
  {
    clear_env();
    setenv("XEN_DRAFTER_FEAT_TAP", "2", 1);
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == 2 && !o.drafter_feat_tap_explicit,
           "invalid XEN_DRAFTER_FEAT_TAP=2 exits 2 and does not set drafter_feat_tap_explicit");
  }
  {
    clear_env();
    setenv("XEN_DRAFTER_FEAT_TAP", "1", 1);
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--drafter-feat-tap", "0"}, o) == -1 && o.drafter_feat_tap == 0 && o.drafter_feat_tap_explicit,
           "CLI --drafter-feat-tap 0 overrides XEN_DRAFTER_FEAT_TAP=1");
  }
  clear_env();
  std::printf("%s (%d failures)\n", g_failures ? "FAIL" : "PASS", g_failures);
  return g_failures ? 1 : 0;
}
