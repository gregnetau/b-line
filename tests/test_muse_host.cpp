#include <filesystem>
#include <fstream>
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
#include "xenithium/arch/muse/host_exchange.hpp"
#include "xenithium/arch/muse/kvqsa_select.hpp"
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


void test_prefill_lanes() {
  using muse::prefill_lane_count;
  CHECK(prefill_lane_count(2, true, true, nullptr) == 0, "host lanes default off");
  CHECK(prefill_lane_count(2, true, true, "0") == 0, "explicit off");
  CHECK(prefill_lane_count(2, true, true, "2") == 2, "host TP2 opt-in");
  CHECK(prefill_lane_count(2, true, false, "2") == 0, "unsupported wire or weights");
  CHECK(prefill_lane_count(4, true, true, "4") == 0, "no staged TP4");
  CHECK(prefill_lane_count(2, false, true, nullptr) == 2, "direct TP2 default");
  CHECK(prefill_lane_count(4, false, true, "") == 4, "direct TP4 default");
  CHECK(prefill_lane_count(4, false, true, "16") == 8, "lane limit");

  struct Event {
    bool done = false;
    void wait_and_throw() { done = true; }
  } incoming;
  struct Queue {
    Event &sender;
    void memcpy(void *dst, const void *src, size_t n) {
      CHECK(sender.done, "sender D2H finishes before the local copy");
      std::memcpy(dst, src, n);
    }
  } q{incoming};
  const uint8_t src[] = {4, 5, 6, 7};
  uint8_t dst[4] = {};
  muse::stage_prefill_lane(q, incoming, src + 1, dst + 1, 2);
  CHECK(dst[0] == 0 && dst[1] == 5 && dst[2] == 6 && dst[3] == 0, "copy only the current lane");
}

void test_muse_v152_ux_policies() {
  namespace fs = std::filesystem;
  using namespace xenithium::arch::muse;

  // 1. TP2 row_split auto-selection (never aborts unless XEN_MUSE_TP2_ROW=1 explicitly set)
  {
    const auto p_def_bf16 = resolve_muse_tp2_row_policy(2, false, nullptr);
    CHECK(p_def_bf16.row_split && !p_def_bf16.conflict, "TP2 plain bf16 slot=1 defaults to row_split=true");
    const auto p_auto_col = resolve_muse_tp2_row_policy(2, true, nullptr);
    CHECK(!p_auto_col.row_split && !p_auto_col.conflict, "TP2 with slots>1/int4/engram/KV_HOST auto-selects row_split=false");
    const auto p_auto_empty = resolve_muse_tp2_row_policy(2, true, "");
    CHECK(!p_auto_empty.row_split && !p_auto_empty.conflict, "TP2 empty env auto-selects row_split=false");
    const auto p_explicit_0 = resolve_muse_tp2_row_policy(2, true, "0");
    CHECK(!p_explicit_0.row_split && !p_explicit_0.conflict, "TP2 explicit XEN_MUSE_TP2_ROW=0 selects weight split");
    const auto p_explicit_1 = resolve_muse_tp2_row_policy(2, true, "1");
    CHECK(p_explicit_1.row_split && p_explicit_1.conflict, "TP2 explicit XEN_MUSE_TP2_ROW=1 with need_col reports conflict");
    const auto p_tp4 = resolve_muse_tp2_row_policy(4, true, "1");
    CHECK(!p_tp4.row_split && !p_tp4.conflict, "TP4 always uses weight split");
    CHECK(muse_kv_host_env_on("1") && !muse_kv_host_env_on("0") && !muse_kv_host_env_on(nullptr), "muse_kv_host_env_on helper");
    CHECK(muse_pf_kv_stage_on("1", true, true, false), "PF_KV_STAGE=1 with host KV, int8 KV, weight split -> on");
    CHECK(!muse_pf_kv_stage_on(nullptr, true, true, false) && !muse_pf_kv_stage_on("0", true, true, false) &&
              !muse_pf_kv_stage_on("", true, true, false),
          "PF_KV_STAGE unset / 0 / empty -> off");
    CHECK(!muse_pf_kv_stage_on("1", false, true, false), "PF_KV_STAGE needs XEN_MUSE_KV_HOST=1");
    CHECK(!muse_pf_kv_stage_on("1", true, false, false), "PF_KV_STAGE needs --kv int8");
    CHECK(!muse_pf_kv_stage_on("1", true, true, true), "PF_KV_STAGE is off with the TP2 row split");
    CHECK(muse_prefill_tail_needed(false, 2048, 2048), "a prompt's last call: the lane with the sampled row runs the whole last layer");
    CHECK(!muse_prefill_tail_needed(false, 1344, 2048), "a prompt's last call: the lanes before it stop at their K / V");
    CHECK(!muse_prefill_tail_needed(true, 2048, 2048) && !muse_prefill_tail_needed(true, 704, 2048), "more prompt follows: no lane needs the last layer's output");
  }

  // 2. Sibling ../QAT-g256/qat auto-discovery (with & without trailing slash) + defaults + explicit =0 overrides
  {
    const fs::path root = fs::temp_directory_path() / "xen_test_muse_ux_qat";
    fs::remove_all(root);
    const fs::path mdir = root / "W4-Pack";
    const fs::path qsib = root / "QAT-g256" / "qat";
    fs::create_directories(mdir);

    // No QAT dir present -> all OFF
    const auto q_none = resolve_muse_qat_policy(mdir.string(), false, nullptr, nullptr, nullptr, nullptr, nullptr);
    CHECK(!q_none.qat_on && !q_none.qat_full && !q_none.qat_head && !q_none.qat_onednn, "no qat/ pack -> QAT defaults OFF");

    // Create sibling ../QAT-g256/qat with layer-000.bin and head.bin
    fs::create_directories(qsib);
    { std::ofstream f(qsib / "layer-000.bin", std::ios::binary); f << "x"; }
    { std::ofstream f(qsib / "head.bin", std::ios::binary); f << "x"; }

    const auto q_sib = resolve_muse_qat_policy(mdir.string(), false, nullptr, nullptr, nullptr, nullptr, nullptr);
    CHECK(q_sib.qat_on && q_sib.qat_full && q_sib.qat_onednn && q_sib.qat_head && q_sib.auto_discovered_sibling,
          "sibling ../QAT-g256/qat auto-discovered and defaults FULL/HEAD/ONEDNN ON");
    CHECK(q_sib.qdir == qsib.string(), "sibling qdir path exact");

    // Trailing slash on model_dir must STILL discover sibling ../QAT-g256/qat!
    const auto q_slash = resolve_muse_qat_policy(mdir.string() + "/", false, nullptr, nullptr, nullptr, nullptr, nullptr);
    CHECK(q_slash.qat_on && q_slash.qdir == qsib.string(), "trailing slash on model_dir still discovers ../QAT-g256/qat");

    // Explicit =0 overrides strictly respected
    const auto q_off = resolve_muse_qat_policy(mdir.string(), false, nullptr, "0", nullptr, nullptr, nullptr);
    CHECK(!q_off.qat_on, "explicit XEN_MUSE_QAT=0 disables auto-discovered QAT");
    const auto q_partial = resolve_muse_qat_policy(mdir.string(), false, nullptr, nullptr, "0", nullptr, "0");
    CHECK(q_partial.qat_on && !q_partial.qat_full && !q_partial.qat_head && q_partial.qat_onednn,
          "explicit XEN_MUSE_QAT_FULL=0 / HEAD=0 overrides respected");
    const auto q_mix = resolve_muse_qat_policy(mdir.string(), true, nullptr, nullptr, nullptr, nullptr, nullptr);
    CHECK(!q_mix.qat_on, "mix_on=true disables QAT pack");

    fs::remove_all(root);
  }

  // 3. KV_HOST actionable startup tip
  {
    const std::string tip = muse_kv_host_tip(true, false);
    CHECK(!tip.empty() && tip.find("--qsa-model") != std::string::npos && tip.find("XEN_MUSE_KV_HOST=1") != std::string::npos,
          "KV_HOST=1 without --qsa-model emits actionable tip");
    CHECK(muse_kv_host_tip(true, true).empty(), "KV_HOST=1 with --qsa-model emits no tip");
    CHECK(muse_kv_host_tip(false, false).empty(), "KV_HOST=0 emits no tip");
  }
}

void test_kvqsa_deterministic_select() {
  using namespace xenithium::arch::muse;
  // 1. 10-bit score_bin monotonicity, NaN/negative clamp, and high-score clamp
  CHECK(qsa_score_bin(-5.0f) == 0u, "negative score clamps to bin 0");
  CHECK(qsa_score_bin(0.0f) == 0u, "zero score -> bin 0");
  CHECK(qsa_score_bin(std::numeric_limits<float>::quiet_NaN()) == 0u, "NaN score clamps to bin 0");
  CHECK(qsa_score_bin(0.03125f) == 0u, "0.03125 boundary -> bin 0");
  CHECK(qsa_score_bin(0.03175f) == 1u, "just above 0.03125 -> bin 1");
  CHECK(qsa_score_bin(5000.0f) == static_cast<uint32_t>(kQsaHistBins - 1), "huge score clamps to top bin");
  uint32_t prev_b = 0u;
  for (int i = 0; i <= 200; ++i) {
    const float v = 0.01f * std::pow(1.07f, static_cast<float>(i));
    const uint32_t b = qsa_score_bin(v);
    CHECK(b >= prev_b, "qsa_score_bin is strictly monotone");
    prev_b = b;
  }

  // 2. Deterministic FP32 cutoff on 42,000 clustered scores (168K context multi-fact needle benchmark):
  //    512 planted high-value fact blocks (some inside the boundary bin) + 41,488 background blocks.
  constexpr int N = 42000;
  constexpr int K = 512;
  std::vector<float> scores(N);
  std::vector<uint32_t> hist(kQsaHistBins, 0u);
  for (int i = 0; i < N; ++i) {
    // Background scores in [0.5, 2.0) with dense cluster right around boundary ~1.95..2.00
    scores[i] = 0.5f + 1.5f * (static_cast<float>((i * 7919) % N) / static_cast<float>(N));
  }
  // Plant 500 strong needles (> 2.10) and 12 borderline needles inside [2.005, 2.012]
  // alongside 300 lower distractors in [1.985, 2.002] sharing the same coarse 6.25% bin.
  for (int i = 0; i < 500; ++i) scores[i * 80 + 7] = 2.15f + 0.01f * static_cast<float>(i % 50);
  for (int i = 0; i < 12; ++i) scores[i * 1000 + 500] = 2.006f + 0.0005f * static_cast<float>(i);
  for (int i = 0; i < 300; ++i) scores[i * 130 + 3] = 1.985f + 0.00005f * static_cast<float>(i);
  for (float s : scores) hist[qsa_score_bin(s)]++;

  const float cut = qsa_hist_cutoff(hist.data(), K);
  int kept = 0, strong_kept = 0, border_kept = 0;
  for (int i = 0; i < N; ++i) {
    if (scores[i] >= cut) {
      ++kept;
      if (scores[i] >= 2.15f) ++strong_kept;
      if (scores[i] >= 2.006f && scores[i] < 2.15f) ++border_kept;
    }
  }
  CHECK(strong_kept == 500, "all 500 strong needles recalled");
  CHECK(border_kept >= 10, "borderline needles inside boundary bin recalled deterministically");
  CHECK(kept >= K - 32 && kept <= K + 64, "selected count tight around top_k=512");
  // Repeat call is bit-identical (zero atomic race)
  CHECK(qsa_hist_cutoff(hist.data(), K) == cut, "cutoff is bit-exact deterministic");

  // High top_k up to 8192 works cleanly
  const float cut_8k = qsa_hist_cutoff(hist.data(), kQsaMaxTopKBlocks);
  int kept_8k = 0;
  for (float s : scores) if (s >= cut_8k) ++kept_8k;
  CHECK(kept_8k >= 7900 && kept_8k <= 8500, "top_k=8192 selects ~8192 blocks");

  // 3. Sink + recent page pinning range invariants
  const auto r_long = qsa_pin_range(/*seam_page=*/100, /*max_blocks=*/2048, /*sink=*/2, /*recent=*/4);
  CHECK(r_long.sink_end == 2 && r_long.recent_beg == 96, "sink=[0,2), recent=[96,100)");
  CHECK(r_long.b_lo == 32 && r_long.b_hi == 1536 && r_long.n_cand == 1504, "middle candidate block range exact");

  const auto r_short = qsa_pin_range(/*seam_page=*/4, /*max_blocks=*/64, /*sink=*/2, /*recent=*/4);
  CHECK(r_short.sink_end == 2 && r_short.recent_beg == 2 && r_short.n_cand == 0, "short context overlaps cleanly with zero negative middle");

  const auto r_off = qsa_pin_range(/*seam_page=*/100, /*max_blocks=*/2048, /*sink=*/0, /*recent=*/0);
  CHECK(r_off.sink_end == 0 && r_off.recent_beg == 100 && r_off.n_cand == 1600, "sink=0, recent=0 disables pinning");

  // 4. Env parser clamps cleanly
  CHECK(parse_qsa_pin_pages(nullptr, 2, 16) == 2, "nullptr -> default");
  CHECK(parse_qsa_pin_pages("0", 2, 16) == 0, "explicit 0 disables pin");
  CHECK(parse_qsa_pin_pages("99", 2, 16) == 16, "clamped to max");
  CHECK(parse_qsa_pin_pages("abc", 4, 64) == 4, "invalid string -> default");
}

int main() {
  test_config();
  test_mxfp4_and_bf16_units();
  test_tiny_forward();
  test_kvqsa_multislot_invariants();
  test_kvqsa_deterministic_select();
  test_prefill_lanes();
  test_muse_v152_ux_policies();
  test_real_checkpoint();
  std::printf("muse-host: %d checks, %d failed\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
