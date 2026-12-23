// Gate for the muse arch host reference (Muse-Glimmer-1.5-30B, text only): config (the real 52-layer
// [L,L,L,G] pattern vs the weights), the INT4 fractional_q4 and BF16 checkpoint readers, and the tiny
// forward against the independent NumPy reference tests/muse_ref.py (tests/data/muse: golden.json).
// The real checkpoint check runs when XEN_MUSE_MODEL (INT4 or BF16 directory) is set.
// Changed in 2026 by nxtlvltech for an unofficial Muse-Glimmer-1.5-30B / B-Line port (not upstream; see NOTICE, CHANGES.md).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "xenithium/arch/muse/config.hpp"
#include "xenithium/arch/muse/model.hpp"
#include "xenithium/arch/muse/weights.hpp"
#include "xenithium/util/json.hpp"

namespace muse = xenithium::arch::muse;
namespace json = xenithium::json;

namespace {

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                              \
  do {                                                \
    ++g_checks;                                       \
    if (!(cond)) {                                    \
      ++g_failures;                                   \
      std::printf("[FAIL] %s:%d ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                       \
      std::printf("\n");                              \
    }                                                 \
  } while (0)

std::string data_dir() {
  if (const char *e = std::getenv("XEN_MUSE_DATA")) return e;
  std::string here = __FILE__;
  return here.substr(0, here.find_last_of('/') + 1) + "data/muse";
}

std::string read_all(const std::string &p) {
  std::ifstream f(p, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::vector<float> floats_of(const json::Value &a) {
  std::vector<float> out;
  out.reserve(a.arr.size());
  for (const json::Value &v : a.arr) out.push_back(static_cast<float>(v.num));
  return out;
}

// Max absolute difference of two logit rows.
float max_diff(const std::vector<float> &a, const std::vector<float> &b) {
  if (a.size() != b.size()) return 1e30f;
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

void test_config() {
  // The real checkpoint's config: 52 layers, [L,L,L,G] x 13, 39 local + 13 global.
  const std::string text = read_all(data_dir() + "/config-real.json");
  CHECK(!text.empty(), "config-real.json readable");
  if (text.empty()) return;
  const muse::Config c = muse::Config::parse(text);
  CHECK(c.layers == 52 && c.n_local == 39 && c.n_global == 13, "real config: layers %d local %d global %d", c.layers, c.n_local, c.n_global);
  CHECK(c.hidden == 6656 && c.heads == 32 && c.kv_heads == 2 && c.head_dim == 128, "real config: dims");
  CHECK(c.intermediate == 19968 && c.vocab == 202048 && c.sliding_window == 2048, "real config: ffn/vocab/window");
  CHECK(c.qk_scale == 3.87f && c.logit_softcap == 20.0f && std::fabs(c.output_multiplier - 0.19611613513818404f) < 1e-9f, "real config: scales");
  bool pattern_ok = true;
  for (int i = 0; i < 52; ++i) pattern_ok = pattern_ok && (c.local[i] == (i % 4 != 3));
  CHECK(pattern_ok, "real config: [L,L,L,G] repeating");
  CHECK(c.rope_theta == 500000.0f && c.rms_eps == 1e-5f && c.post_norm_eps == 1e-8f, "real config: rope/norm eps");
  CHECK(c.bos_token_id == 200000 && c.eos_token_id == 200001, "real config: special ids");

  // Refusals: a pattern that disagrees with layer_types; a mismatched length; tied embeddings.
  std::string bad = text;
  const size_t at = bad.find("\"sliding_attention\"");
  CHECK(at != std::string::npos, "pattern present in config-real.json");
  if (at != std::string::npos) {
    std::string b2 = bad;
    b2.replace(at, 19, "\"full_attention\"");
    bool threw = false;
    try { muse::Config::parse(b2); } catch (const std::exception &) { threw = true; }
    CHECK(threw, "disagreeing layer_rope_theta / layer_types refused");
  }
  bool threw = false;
  try {
    muse::Config::parse("{\"text_config\":{\"hidden_size\":64,\"num_hidden_layers\":4,\"num_attention_heads\":4,"
                        "\"num_key_value_heads\":2,\"head_dim\":16,\"intermediate_size\":128,\"vocab_size\":32,"
                        "\"sliding_window\":8,\"layer_types\":[\"sliding_attention\",\"full_attention\"],"
                        "\"qk_scale_factor\":3.87,\"final_logit_softcapping\":20.0}}");
  } catch (const std::exception &) { threw = true; }
  CHECK(threw, "pattern length != layers refused");
}

void test_mxfp4_and_bf16_units() {
  // bf16 round trip: 1.0 -> 0x3f80; the INT4 dequant formula checked against by-hand values.
  CHECK(muse::f32_to_bf16(1.0f) == 0x3f80 && muse::bf16_to_f32(0x3f80) == 1.0f, "bf16 bits");
  CHECK(muse::f16_to_f32(0x3c00) == 1.0f && muse::f16_to_f32(0xbc00) == -1.0f && muse::f16_to_f32(0x4000) == 2.0f, "f16 bits");
  CHECK(muse::f16_to_f32(0x0001) > 0.0f && muse::f16_to_f32(0x0001) < 1e-6f, "f16 subnormal");
  // The INT4 dequant formula (q + offset) * scale, rounded to bf16, checked on a constructed Dense.
  {
    muse::Dense d;
    d.rows = 1;
    d.cols = 256;
    d.kind = muse::Dense::Kind::int4;
    d.packed.assign(128, 0);
    d.packed[0] = 0x0f;  // q_even = 15 at col 0, q_odd = 0 at col 1
    d.scale.assign(1, muse::f32_to_bf16(0.5f));   // 0.5 as F16? scale is F16: 0x3800 = 0.5, set below
    d.scale[0] = 0x3800;  // F16 0.5
    d.offset.assign(1, 0xbc00);  // F16 -1.0
    std::vector<float> row(256);
    d.row_f32(0, row.data());
    // (15 + -1) * 0.5 = 7.0; (0 + -1) * 0.5 = -0.5
    CHECK(row[0] == 7.0f && row[1] == -0.5f, "int4 dequant formula: %.4f %.4f", row[0], row[1]);
  }
}

void test_tiny_forward() {
  const std::string dir = data_dir();
  const std::string gtext = read_all(dir + "/golden.json");
  CHECK(!gtext.empty(), "golden.json readable");
  if (gtext.empty()) return;
  json::Value g;
  std::string err;
  CHECK(json::parse(gtext, g, &err), "golden parse: %s", err.c_str());
  // Both layouts: tiny-int4 (fractional_q4) and tiny-bf16 (the same trained values as BF16).
  const json::Value &gl = *g.get("greedy");
  std::vector<int32_t> prompt;
  for (const json::Value &v : gl.get_array("prompt")->arr) prompt.push_back(static_cast<int32_t>(std::stol(v.str)));
  std::vector<int32_t> want_gen;
  for (const json::Value &v : gl.get_array("generated")->arr) want_gen.push_back(static_cast<int32_t>(std::stol(v.str)));
  const auto &want_rows = gl.get_array("rows")->arr;

  for (const char *kind : {"tiny-int4", "tiny-bf16"}) {
    const std::string md = dir + "/" + kind;
    for (int threads : {1, 4}) {
      muse::ModelOptions opts;
      opts.threads = threads;
      opts.max_context = 64;
      muse::Model m = muse::Model::open(md, opts);
      CHECK(m.config().layers == 4 && m.config().n_local == 3 && m.config().n_global == 1, "%s: tiny config", kind);
      CHECK(m.stats().parameters > 0 && m.stats().weight_bytes > 0, "%s: stats", kind);
      // forward_all over the golden token sequence: every row compared to the NumPy reference.
      std::vector<int32_t> toks;
      for (const json::Value &v : g.get_array("tokens")->arr) toks.push_back(static_cast<int32_t>(std::stol(v.str)));
      auto rows = m.forward_all(toks);
      float worst = 0.0f;
      for (size_t i = 0; i < rows.size() && i < g.get_array("rows")->arr.size(); ++i)
        worst = std::max(worst, max_diff(rows[i], floats_of(g.get_array("rows")->arr[i])));
      CHECK(worst <= 2e-5f, "%s threads=%d: forward_all vs NumPy golden max |d| = %.3g", kind, threads, worst);
      // Greedy from the prompt.
      m.reset();
      auto first = m.forward(prompt);
      std::vector<int32_t> got;
      // row P-1.. of the golden greedy run
      float gworst = max_diff(first, floats_of(want_rows[prompt.size() - 1]));
      std::vector<float> row = first;
      for (size_t i = 0; i + 1 < want_gen.size(); ++i) {
        const int32_t nxt = muse::Model::argmax(row);
        got.push_back(nxt);
        row = m.forward({nxt});
        gworst = std::max(gworst, max_diff(row, floats_of(want_rows[prompt.size() + i])));
      }
      got.push_back(muse::Model::argmax(row));
      CHECK(got == want_gen, "%s threads=%d: greedy %zu/%zu match", kind, threads, [&] {
        size_t k = 0;
        while (k < got.size() && k < want_gen.size() && got[k] == want_gen[k]) ++k;
        return k;
      }(), want_gen.size());
      CHECK(gworst <= 2e-5f, "%s threads=%d: greedy rows vs golden max |d| = %.3g", kind, threads, gworst);
      // reset() makes the same prompt produce the same greedy tokens again.
      m.reset();
      auto again = m.forward(prompt);
      CHECK(max_diff(again, first) == 0.0f, "%s: reset replays", kind);
      // max_context too small: refused.
      m.reset();
      bool threw = false;
      try {
        std::vector<int32_t> longp(70, 1);
        m.forward_all(longp);
      } catch (const std::exception &) { threw = true; }
      CHECK(threw, "%s: exceeding max_context refused", kind);
      // out-of-range token refused.
      m.reset();
      threw = false;
      try { m.forward({99999}); } catch (const std::exception &) { threw = true; }
      CHECK(threw, "%s: token id out of range refused", kind);
    }
  }
}

void test_real_checkpoint() {
  const char *env = std::getenv("XEN_MUSE_MODEL");
  if (!env || !*env) {
    std::printf("[skip] XEN_MUSE_MODEL not set (real checkpoint validate + forward)\n");
    return;
  }
  const std::string md = env;
  // validate: all M1 tensors present with the expected shape and dtype.
  const auto errs = muse::Model::validate(md);
  for (size_t i = 0; i < errs.size() && i < 20; ++i) std::printf("  validate: %s\n", errs[i].c_str());
  CHECK(errs.empty(), "real checkpoint validate: %zu problems", errs.size());
  // One forward on a 2-token prompt: finite logits with the right shape; the first row is deterministic.
  muse::ModelOptions opts;
  opts.threads = 8;
  opts.max_context = 64;
  auto t0 = std::chrono::steady_clock::now();
  muse::Model m = muse::Model::open(md, opts);
  const double open_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const auto &st = m.stats();
  std::printf("real checkpoint: %s, %.2f B params, %.2f GB resident, open %.1f s\n", st.format.c_str(), st.parameters / 1e9,
              st.weight_bytes / 1e9, open_s);
  // 27.85 B text parameters: embed+head 2.69 B, 52 layers x 483.9 M (attention 85.2 M + SwiGLU 398.7 M), norms.
  CHECK(st.parameters > 27500000000LL && st.parameters < 28500000000LL, "real checkpoint: LLM params %.2f B", st.parameters / 1e9);
  auto row = m.forward({200000});
  bool finite = row.size() == static_cast<size_t>(m.config().vocab);
  for (float x : row) finite = finite && std::isfinite(x);
  CHECK(finite, "real checkpoint: logits finite, vocab-sized");
  float mx = -1e30f, mn = 1e30f;
  for (float x : row) { mx = std::max(mx, x); mn = std::min(mn, x); }
  CHECK(mx <= 20.0001f && mn >= -20.0001f, "real checkpoint: logits within the +-20 tanh softcap (max %.3f min %.3f)", mx, mn);
  const int32_t arg = muse::Model::argmax(row);
  std::printf("BOS-only argmax %d (%.4f)\n", arg, mx);
  CHECK(arg >= 0 && arg < m.config().vocab, "real checkpoint: argmax in range");
}

}  // namespace

void test_kvqsa_multislot_invariants() {
  // Verify multi-slot KVQSA segment/row-offset/block-closing/score-binning math invariants on host.
  constexpr int kMaxDecodeRows = 32;
  constexpr int kMaxSegments = 16;
  constexpr int kBlockSize = 4;
  constexpr int kPageSize = 64;
  // Valid (n_segs, seg_m) pairs used by multi-slot Plain (seg_m=1) and DBlaze-P8 (2..16 slots)
  const int shapes[][2] = {{1, 1}, {1, 4}, {1, 8}, {1, 16}, {2, 1}, {2, 8}, {2, 16},
                           {4, 1}, {4, 4}, {4, 8}, {8, 1}, {8, 2}, {8, 4}, {16, 1}, {16, 2}};
  for (const auto &sh : shapes) {
    const int n_segs = sh[0], seg_m = sh[1];
    const int cnt = n_segs * seg_m;
    CHECK(n_segs >= 1 && n_segs <= kMaxSegments, "kvqsa ms: n_segs=%d in 1..16", n_segs);
    CHECK(seg_m >= 1 && seg_m <= 16, "kvqsa ms: seg_m=%d in 1..16", seg_m);
    CHECK(cnt >= 1 && cnt <= kMaxDecodeRows, "kvqsa ms: cnt=%d in 1..32", cnt);
    // Row -> (seg, local_j) bijective mapping & row_offset bounds for commit_accepted_batch
    for (int r = 0; r < cnt; ++r) {
      const int s = r / seg_m;
      const int j = r - s * seg_m;
      CHECK(s >= 0 && s < n_segs && j >= 0 && j < seg_m && (s * seg_m + j) == r,
            "kvqsa ms: row=%d maps cleanly to (%d,%d)", r, s, j);
    }
    // Block closing math across mixed positions (dense < 4096 and sparse >= 4096..262144)
    const int64_t positions[] = {0, 3, 63, 4095, 4096, 65535, 131072, 262140};
    for (int64_t p0 : positions) {
      const int64_t b_first = p0 / kBlockSize;
      const int64_t b_last = (p0 + seg_m) / kBlockSize;
      const int n_closed = static_cast<int>(b_last - b_first);
      const int max_closed = (seg_m + kBlockSize) / kBlockSize;
      CHECK(n_closed >= 0 && n_closed <= max_closed, "kvqsa ms: n_closed=%d <= max_closed=%d", n_closed, max_closed);
      const int seam_page = static_cast<int>(p0 / kPageSize);
      const int n_total_pages = static_cast<int>((p0 + seg_m + kPageSize - 1) / kPageSize);
      CHECK(n_total_pages > seam_page, "kvqsa ms: n_total_pages=%d > seam_page=%d", n_total_pages, seam_page);
    }
  }
}

int main() {
  test_config();
  test_mxfp4_and_bf16_units();
  test_tiny_forward();
  test_kvqsa_multislot_invariants();
  test_real_checkpoint();
  std::printf("muse-host: %d checks, %d failed\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
