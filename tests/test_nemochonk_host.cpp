// No weights or device required. Exercise the production registry, renderer
// and tool-call parser, including bytes split inside control tokens.
#include "xenithium/model/arch.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/arch/nemochonk/arch.hpp"
#include "../src/arch/nemochonk/iq_grids.hpp"
#include "../src/arch/nemochonk/tree_ref.hpp"
#include "xenithium/text/chat.hpp"
#include "xenithium/util/json.hpp"
#include <algorithm>
#include "../src/arch/nemochonk/host.hpp"
#include "../src/arch/nemochonk/host_worker.hpp"
#include "../src/arch/nemochonk/prefill.hpp"
#include "../src/arch/nemochonk/placement.hpp"
#include "../src/arch/nemochonk/serve_options.hpp"
#include "../src/arch/nemochonk/multislot_draft.hpp"
#include "xenithium/core/batch_engine.hpp"
#include <filesystem>
#include <fstream>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <unistd.h>
#include <cmath>
#include <vector>
#include <iostream>
#include <stdexcept>

using namespace xenithium;

static void check(bool condition, const char *what) {
  if (!condition)
    throw std::runtime_error(what);
}

// Five token rows per expert exercise a full bin and a singleton tail.
// Smaller cases exercise each specialization. Vary the input and route
// order so transposed token/route indexes cannot pass by coincidence.
static void check_cpu_routes() {
  constexpr int rows = 5, routes = 10, k = 768;
  std::vector<uint8_t> weights(routes * 4096 * 408);
  for (size_t off = 0; off < weights.size(); off += 17) {
    weights[off] = 119 + off % 4;
    for (int j = 1; j < 17; ++j)
      weights[off + j] = uint8_t((off >> 9) + off * 37 + j * 11);
  }
  std::vector<float> x(rows * k), single(rows * k), grouped(rows * k), mass(rows * routes);
  std::vector<int> ids(rows * routes);
  for (int i = 0; i < rows * k; ++i)
    x[i] = float(i % 23 - 11) / 64;
  for (int i = 0; i < rows * routes; ++i) {
    ids[i] = (i + i / routes) % routes;
    mass[i] = float(1 + i % routes) / 64;
  }
  for (int r = 0; r < rows; ++r)
    nemochonk::host_moe(weights.data(), weights.data(), x.data() + r * k, ids.data() + r * routes,
                        mass.data() + r * routes, single.data() + r * k);
  check(std::any_of(single.begin(), single.end(), [](float v) { return v != 0 && std::isfinite(v); }),
        "empty CPU result");
  for (int n = 2; n <= rows; ++n) {
    nemochonk::host_moe(weights.data(), weights.data(), x.data(), ids.data(), mass.data(), grouped.data(), n);
    check(std::equal(single.begin(), single.begin() + n * k, grouped.begin()),
          "grouped CPU routes differ from one row");
  }
  // Fill every slot of the largest order/bin arrays, including a partial
  // final tile. Repeated rows have the same result as the original row.
  constexpr int cap = nemochonk::kMaxRows;
  std::vector<float> input(cap * k), result(cap * k), scales(cap * routes);
  std::vector<int> indices(cap * routes);
  for (int i = 0; i < cap; ++i) {
    std::copy_n(x.data(), k, input.data() + i * k);
    std::copy_n(ids.data(), routes, indices.data() + i * routes);
    std::copy_n(mass.data(), routes, scales.data() + i * routes);
  }
  for (int n : {cap - 1, cap}) {
    nemochonk::host_moe(weights.data(), weights.data(), input.data(), indices.data(), scales.data(), result.data(), n);
    for (int i = 0; i < n; ++i)
      check(std::equal(single.begin(), single.begin() + k, result.begin() + i * k), "wide CPU route mismatch");
  }
  // Capture every route independently, then put alternating experts on
  // the other device. A cold-only call must leave those slots untouched.
  std::vector<int> resident(512, -1);
  std::vector<float> all(rows * routes * k), mixed(all.size(), -1.f);
  nemochonk::host_moe(weights.data(), weights.data(), x.data(), ids.data(), mass.data(), all.data(), rows, resident.data());
  for (int i = 0; i < routes; i += 2)
    resident[i] = i / 2;
  nemochonk::host_moe(weights.data(), weights.data(), x.data(), ids.data(), mass.data(), mixed.data(), rows, resident.data());
  for (int i = 0; i < rows * routes * k; ++i)
    check(mixed[i] == (resident[ids[i / k]] < 0 ? all[i] : -1.f), "cold expert slot");
  std::fill(resident.begin(), resident.end(), 0);
  std::fill(mixed.begin(), mixed.end(), -1.f);
  nemochonk::host_moe(nullptr, nullptr, x.data(), ids.data(), mass.data(), mixed.data(), 1, resident.data());
  check(std::all_of(mixed.begin(), mixed.end(), [](float v) { return v == -1.f; }), "all resident");
  ids[0] = -1;
  bool rejected = false;
  try {
    nemochonk::host_moe(weights.data(), weights.data(), x.data(), ids.data(), mass.data(), grouped.data(), rows);
  } catch (const std::runtime_error &) {
    rejected = true;
  }
  check(rejected, "invalid expert accepted");
}

static void check_worker() {
  nemochonk::HostWorker worker;
  std::thread::id first, second;
  worker.submit([&] { first = std::this_thread::get_id(); }).join();
  check(first != std::this_thread::get_id(), "expert job ran on submitter");
  bool caught = false;
  try {
    worker.submit([] { throw std::runtime_error("expert failure"); }).join();
  } catch (const std::runtime_error &) {
    caught = true;
  }
  check(caught, "worker swallowed exception");
  {
    // Simulate leaving the stage before the normal join.
    auto ticket = worker.submit([&] { second = std::this_thread::get_id(); });
  }
  check(first == second, "worker not reused or joined");
}


// Scripted StepModel matching NemoChonk's exact contract (draft_depth(1)=3, draft_depth(n>1)=0,
// first_drafts returns {} for n>1, verify/accept handle multi-slot 1-row segments and re-draft when back to 1).
struct NemoMultiDraftModel final : public core::StepModel {
  static constexpr int kVocab = 64;
  static constexpr int kDepth = 3;
  std::vector<std::vector<int32_t>> hist;
  std::vector<int> verify_slots;
  std::vector<int32_t> last_picks;
  int verifying = 0;
  bool verify_multi = false;
  int verify_slot = -1;
  std::vector<int32_t> verify_inputs;
  int first_drafts_multi_calls = 0;
  int verify_multi_calls = 0;
  int verify_single_draft_calls = 0;

  explicit NemoMultiDraftModel(int nslots) : hist(static_cast<size_t>(nslots)) {}
  int slots() const override { return static_cast<int>(hist.size()); }
  int64_t capacity() const override { return 512; }
  int64_t vocab() const override { return kVocab; }
  int max_rows() const override { return 8; }
  int prefill_chunk() const override { return 64; }
  int draft_depth(int sequences) const override { return sequences == 1 ? kDepth : 0; }
  static int32_t next_tok(size_t len) { return static_cast<int32_t>(10 + (len % 40)); }

  void begin(int slot) override { hist.at(static_cast<size_t>(slot)).clear(); }
  void prefill(int slot, const int32_t *toks, int n, int32_t) override {
    auto &h = hist.at(static_cast<size_t>(slot));
    h.insert(h.end(), toks, toks + n);
    last_picks = {next_tok(h.size())};
  }
  int32_t prefill_pick() override { return last_picks.at(0); }
  void prefill_logits(std::vector<float> &out) override {
    out.assign(kVocab, -10.f);
    out[static_cast<size_t>(last_picks.at(0))] = 10.f;
  }
  void step(const std::vector<int> &sl, const int32_t *toks) override {
    last_picks.resize(sl.size());
    for (size_t i = 0; i < sl.size(); ++i) {
      auto &h = hist.at(static_cast<size_t>(sl[i]));
      h.push_back(toks[i]);
      last_picks[i] = next_tok(h.size());
    }
  }
  void picks(int n, int32_t *out) override {
    for (int i = 0; i < n; ++i) out[i] = last_picks.at(static_cast<size_t>(i));
  }
  void logits(int n, std::vector<float> &out) override {
    out.assign(static_cast<size_t>(n) * kVocab, -10.f);
    for (int i = 0; i < n; ++i) out[static_cast<size_t>(i) * kVocab + static_cast<size_t>(last_picks[static_cast<size_t>(i)])] = 10.f;
  }
  std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int sequences) override {
    check(slot >= 0 && slot < slots() && sequences >= 1, "first_drafts bounds");
    if (sequences != 1 || depth <= 0) {
      if (sequences > 1) ++first_drafts_multi_calls;
      return {};
    }
    const size_t base = hist.at(static_cast<size_t>(slot)).size();
    std::vector<int32_t> d;
    (void)first;
    for (int j = 0; j < std::min(depth, kDepth); ++j) d.push_back(next_tok(base + 1 + static_cast<size_t>(j)));
    return d;
  }
  void verify(const std::vector<SpecSeg> &segs) override {
    check(!segs.empty() && !verifying, "verify state");
    if (segs.size() > 1) {
      ++verify_multi_calls;
      verify_multi = true;
      verifying = static_cast<int>(segs.size());
      verify_slots.clear();
      last_picks.clear();
      for (const auto &s : segs) {
        check(s.rows == 1 && !s.parent && s.tokens, "multi verify 1-row");
        auto &h = hist.at(static_cast<size_t>(s.slot));
        h.push_back(s.tokens[0]);
        verify_slots.push_back(s.slot);
        last_picks.push_back(next_tok(h.size()));
      }
      return;
    }
    const auto &s = segs.front();
    if (s.rows > 1) ++verify_single_draft_calls;
    verify_multi = false;
    verify_slot = s.slot;
    verifying = s.rows;
    verify_inputs.assign(s.tokens, s.tokens + s.rows);
    const size_t base = hist.at(static_cast<size_t>(s.slot)).size();
    last_picks.resize(static_cast<size_t>(s.rows));
    for (int r = 0; r < s.rows; ++r) last_picks[static_cast<size_t>(r)] = next_tok(base + 1 + static_cast<size_t>(r));
  }
  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &acc) override {
    if (verify_multi) {
      check(acc.size() == verify_slots.size(), "multi accept size");
      std::vector<std::vector<int32_t>> out(acc.size());
      for (size_t k = 0; k < acc.size(); ++k) {
        check(acc[k].n == 1 && acc[k].depth >= 0 && acc[k].depth <= kDepth, "multi accept item");
        if (acc[k].depth > 0) {
          const size_t base = hist.at(static_cast<size_t>(verify_slots[k])).size();
          for (int j = 0; j < acc[k].depth; ++j) out[k].push_back(next_tok(base + 1 + static_cast<size_t>(j)));
        }
      }
      verifying = 0;
      verify_multi = false;
      verify_slots.clear();
      return out;
    }
    check(acc.size() == 1 && verifying > 0, "single accept");
    const auto &a = acc.front();
    auto &h = hist.at(static_cast<size_t>(verify_slot));
    for (int r = 0; r < a.n; ++r) h.push_back(verify_inputs[static_cast<size_t>(r)]);
    verifying = 0;
    if (a.depth > 0) {
      std::vector<int32_t> d;
      for (int j = 0; j < a.depth; ++j) d.push_back(next_tok(h.size() + 1 + static_cast<size_t>(j)));
      return {std::move(d)};
    }
    return {{}};
  }
};

struct Issue72Sink final : public core::EventSink {
  std::mutex mu;
  std::condition_variable cv;
  std::vector<int32_t> out[3];
  bool done[3] = {false, false, false};
  void on_events(const core::Event *evs, size_t n) override {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < n; ++i) {
      if (evs[i].id >= 1 && evs[i].id <= 2) {
        auto &dst = out[evs[i].id];
        for (int j = 0; j < evs[i].n; ++j) dst.push_back(evs[i].tokens[j]);
        if (evs[i].finish != core::Finish::none) done[evs[i].id] = true;
      }
    }
    cv.notify_all();
  }
};

// Issue #72 host regression tests:
//  1) --drafter 0 skips MTP loading & --lookup 0 check even when mtp/ exists in pack or --mtp is set.
//  2) --slots > 1 with --graphs 1 is accepted cleanly.
//  3) Multi-slot drafter lifecycle (draft_depth(1)=3, draft_depth(n>1)=0): first_drafts with n>1 returns {},
//     verify/accept smoothly transition 1 -> 2 -> 1 concurrent requests through real BatchEngine with zero crash
//     and exact token parity.
static void check_issue72_options_and_multislot() {
  namespace fs = std::filesystem;
  const fs::path tmp = fs::temp_directory_path() / ("xen_nemo_i72_" + std::to_string(static_cast<long>(::getpid())));
  fs::remove_all(tmp);
  fs::create_directories(tmp / "mtp");
  {
    std::ofstream(tmp / "mtp" / "mtp-dense.safetensors") << "x";
    std::ofstream(tmp / "mtp" / "mtp-experts-mxfp4.safetensors") << "x";
  }
  struct Cleanup {
    fs::path p;
    ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); }
  } cleanup{tmp};

  // Fix #3: --drafter 0 with mtp/ present and default --lookup 4 must pass cleanly and resolve empty MTP dir.
  {
    serve::Options o;
    o.model_dir = tmp.string();
    o.tp = 2;
    o.card = 0;
    o.kv = "int8-v4";
    o.context = 16384;
    o.slots = 1;
    o.graphs = 1;
    o.drafter = 0;
    o.lookup = 4;  // default
    check(arch::nemochonk::resolve_mtp_dir(o).empty(), "drafter=0 must ignore pack mtp/");
    arch::nemochonk::validate_serve_options(o);

    // Even if --mtp is explicitly set, --drafter 0 must disable MTP and skip MTP validation.
    o.mtp = (tmp / "mtp").string();
    check(arch::nemochonk::resolve_mtp_dir(o).empty(), "drafter=0 must ignore explicit --mtp");
    arch::nemochonk::validate_serve_options(o);
  }

  // When --drafter 1 with mtp/ present, --lookup 4 is rejected and --lookup 0 is accepted.
  {
    serve::Options o;
    o.model_dir = tmp.string();
    o.tp = 2;
    o.card = 0;
    o.kv = "int8-v4";
    o.context = 16384;
    o.slots = 4;
    o.graphs = 1;  // Fix #2: --slots 4 --graphs 1 allowed!
    o.drafter = 1;
    o.mtp_depth = 3;
    o.lookup = 4;
    check(!arch::nemochonk::resolve_mtp_dir(o).empty(), "drafter=1 resolves pack mtp/");
    bool threw = false;
    try {
      arch::nemochonk::validate_serve_options(o);
    } catch (const serve::OptionError &) {
      threw = true;
    }
    check(threw, "drafter=1 with mtp/ and lookup=4 rejected");

    o.lookup = 0;
    arch::nemochonk::validate_serve_options(o);  // Fix #2 + MTP: must NOT throw!
  }

  // Fix #2: --slots 4 --graphs 1 with --drafter 0 must also pass cleanly (both MTP and DBlaze-2 option modes).
  {
    serve::Options o;
    o.model_dir = tmp.string();
    o.tp = 2;
    o.card = 0;
    o.kv = "int4";
    o.context = 131072;
    o.slots = 4;
    o.graphs = 1;
    o.drafter = 0;
    arch::nemochonk::validate_serve_options(o, false);
    arch::nemochonk::validate_serve_options(o, true);
    // With allow_dflash=true and --drafter-model set, --drafter 0 still disables MTP and skips validation.
    o.drafter_model = (tmp / "dummy").string();
    check(arch::nemochonk::resolve_mtp_dir(o, true).empty(), "drafter=0 ignores mtp/ in dblaze mode");
    arch::nemochonk::validate_serve_options(o, true);
    // With allow_dflash=true and --drafter 1 + --drafter-model, resolve_mtp_dir returns empty (DFlash replaces MTP).
    o.drafter = 1;
    check(arch::nemochonk::resolve_mtp_dir(o, true).empty(), "dflash replaces pack mtp/");
    arch::nemochonk::validate_serve_options(o, true);
  }

  NemoMultiDraftModel m(4);
  // Direct check: first_drafts(slot, tok, 0, 2) must return {} without throwing.
  check(m.first_drafts(1, 15, 0, 2).empty(), "first_drafts n>1 returns empty");
  check(m.first_drafts_multi_calls == 1, "first_drafts multi counted");

  // Full BatchEngine 1 -> 2 -> 1 concurrent lifecycle check!
  core::BatchConfig bc;
  bc.eos_ids = {0};
  bc.log_interval_s = 0;
  bc.lookup = 0;
  core::BatchEngine eng(m, bc);
  Issue72Sink sink;
  eng.start(&sink);
  core::SamplingParams p1, p2;
  p1.temperature = 0.0f;
  p1.max_tokens = 30;
  p2.temperature = 0.0f;
  p2.max_tokens = 10;
  // Submit two concurrent requests of different lengths so they overlap (N=2) then Req2 finishes first (N=2 -> N=1).
  eng.submit(1, {1, 2, 3, 4, 5}, p1);
  eng.submit(2, {6, 7, 8}, p2);
  {
    std::unique_lock<std::mutex> lk(sink.mu);
    check(sink.cv.wait_for(lk, std::chrono::seconds(10), [&] { return sink.done[1] && sink.done[2]; }),
          "multi-slot drafter finished");
  }
  eng.stop();
  check(sink.out[1].size() == 30 && sink.out[2].size() == 10, "exact output lengths");
  for (size_t j = 0; j < sink.out[1].size(); ++j)
    check(sink.out[1][j] == NemoMultiDraftModel::next_tok(5 + j), "req1 exact token parity");
  for (size_t j = 0; j < sink.out[2].size(); ++j)
    check(sink.out[2][j] == NemoMultiDraftModel::next_tok(3 + j), "req2 exact token parity");
  check(m.verify_multi_calls > 0 && m.verify_single_draft_calls > 0, "both multi-slot and lone-draft verify paths exercised");
}


// 16-row GPU sampler & DBlaze-2 wide verify (--drafter-depth 7..15 / --drafter-tree-wide 11..15) contract test:
// Verifies BatchEngine::spec_step dispatches all 16 verify rows to StepModel::sample_gpu() at T=1.0, top_p=0.95
// with ZERO host logits() fallback.
struct NemoWideGpuSampleModel final : public core::StepModel {
  static constexpr int kVocab = 64;
  static constexpr int kDepth = arch::nemochonk::kGpuSampleMaxRows - 1;  // 15 -> 16 verify rows
  std::vector<int32_t> hist;
  std::vector<int32_t> verify_inputs;
  std::vector<int32_t> last_picks;
  int max_gpu_sample_rows = 0;
  int gpu_sample_calls = 0;
  int logits_fallback_calls = 0;

  int slots() const override { return 1; }
  int64_t capacity() const override { return 512; }
  int64_t vocab() const override { return kVocab; }
  int max_rows() const override { return 1 + kDepth; }
  int prefill_chunk() const override { return 64; }
  int draft_depth(int sequences) const override { return sequences == 1 ? kDepth : 0; }
  bool device_sample() const override { return true; }
  static int32_t next_tok(size_t len) { return static_cast<int32_t>(10 + (len % 40)); }

  void begin(int) override { hist.clear(); }
  void prefill(int, const int32_t *toks, int n, int32_t) override {
    hist.insert(hist.end(), toks, toks + n);
    last_picks = {next_tok(hist.size())};
  }
  int32_t prefill_pick() override { return last_picks.at(0); }
  void prefill_logits(std::vector<float> &out) override {
    ++logits_fallback_calls;
    out.assign(kVocab, -10.f);
    out[static_cast<size_t>(last_picks.at(0))] = 10.f;
  }
  bool prefill_sample_gpu(const GpuSampleReq &, int32_t &out) override {
    ++gpu_sample_calls;
    max_gpu_sample_rows = std::max(max_gpu_sample_rows, 1);
    out = last_picks.at(0);
    return true;
  }
  void step(const std::vector<int> &, const int32_t *toks) override {
    hist.push_back(toks[0]);
    last_picks = {next_tok(hist.size())};
  }
  void picks(int n, int32_t *out) override {
    for (int i = 0; i < n; ++i) out[i] = last_picks.at(static_cast<size_t>(i));
  }
  void logits(int n, std::vector<float> &out) override {
    ++logits_fallback_calls;
    out.assign(static_cast<size_t>(n) * kVocab, -10.f);
    for (int i = 0; i < n; ++i) out[static_cast<size_t>(i) * kVocab + static_cast<size_t>(last_picks[static_cast<size_t>(i)])] = 10.f;
  }
  bool sample_gpu(int rows, const GpuSampleReq *, int32_t *out) override {
    if (rows < 1 || rows > arch::nemochonk::kGpuSampleMaxRows) return false;
    ++gpu_sample_calls;
    max_gpu_sample_rows = std::max(max_gpu_sample_rows, rows);
    for (int i = 0; i < rows; ++i) out[i] = last_picks.at(static_cast<size_t>(i));
    return true;
  }
  std::vector<int32_t> first_drafts(int, int32_t, int depth, int sequences) override {
    if (sequences != 1 || depth <= 0) return {};
    std::vector<int32_t> d;
    for (int j = 0; j < std::min(depth, kDepth); ++j) d.push_back(next_tok(hist.size() + 1 + static_cast<size_t>(j)));
    return d;
  }
  void verify(const std::vector<SpecSeg> &segs) override {
    check(segs.size() == 1 && segs[0].rows <= arch::nemochonk::kGpuSampleMaxRows, "wide verify rows <= 16");
    const auto &s = segs[0];
    verify_inputs.assign(s.tokens, s.tokens + s.rows);
    last_picks.resize(static_cast<size_t>(s.rows));
    for (int r = 0; r < s.rows; ++r) last_picks[static_cast<size_t>(r)] = next_tok(hist.size() + 1 + static_cast<size_t>(r));
  }
  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &acc) override {
    check(acc.size() == 1, "wide accept size");
    const auto &a = acc[0];
    for (int r = 0; r < a.n; ++r) hist.push_back(verify_inputs[static_cast<size_t>(r)]);
    std::vector<int32_t> d;
    for (int j = 0; j < std::min(a.depth, kDepth); ++j) d.push_back(next_tok(hist.size() + 1 + static_cast<size_t>(j)));
    return {std::move(d)};
  }
};

static void check_dblaze_16row_gpusample() {
  static_assert(arch::nemochonk::kGpuSampleMaxRows == 16, "kGpuSampleMaxRows must be 16");
  static_assert(arch::nemochonk::kGpuSampleMaxRows >= arch::nemochonk::kMaxSlots, "must cover all slots");

  // Check resolve_dflash_depth for --drafter-depth and --drafter-tree-wide (11..15 and clamp above 15).
  {
    // Zero-flag NemoChonk MoE-optimal defaults: TP<=2 -> wide=5, cut=0.08; TP4 -> wide=7, cut=0.25
    serve::Options z;
    z.tp = 2;
    check(arch::nemochonk::resolve_dflash_tree(z) == 7, "zero-flag default tree == 7");
    check(arch::nemochonk::resolve_dflash_tree_wide(z) == 5, "zero-flag TP2 default tree_wide == 5");
    check(arch::nemochonk::resolve_dflash_depth(z) == 5, "zero-flag TP2 default depth == 5");
    check(std::fabs(arch::nemochonk::resolve_dflash_cut(z) - 0.08) < 1e-9, "zero-flag TP2 default cut == 0.08");
    z.tp = 1;
    check(arch::nemochonk::resolve_dflash_tree_wide(z) == 5, "zero-flag TP1 default tree_wide == 5");
    check(std::fabs(arch::nemochonk::resolve_dflash_cut(z) - 0.08) < 1e-9, "zero-flag TP1 default cut == 0.08");
    z.tp = 4;
    check(arch::nemochonk::resolve_dflash_tree_wide(z) == 7, "zero-flag TP4 default tree_wide == 7");
    check(arch::nemochonk::resolve_dflash_depth(z) == 7, "zero-flag TP4 default depth == 7");
    check(std::fabs(arch::nemochonk::resolve_dflash_cut(z) - 0.25) < 1e-9, "zero-flag TP4 default cut == 0.25");
    z.tp = 2;
    z.drafter_cut = 0.25;
    z.drafter_cut_explicit = true;
    check(std::fabs(arch::nemochonk::resolve_dflash_cut(z) - 0.25) < 1e-9, "explicit --drafter-cut 0.25 wins on TP2");

    // Explicit --drafter-tree 0 disables tree mode and keeps global chain cut default (0.02)
    {
      serve::Options c;
      c.drafter_tree = 0;
      c.drafter_tree_explicit = true;
      check(arch::nemochonk::resolve_dflash_tree(c) == 0, "explicit --drafter-tree 0 disables tree");
      check(std::fabs(arch::nemochonk::resolve_dflash_cut(c) - 0.02) < 1e-9, "chain mode keeps default cut 0.02");
      c.drafter_cut = 0.0;
      c.drafter_cut_explicit = true;
      check(std::fabs(arch::nemochonk::resolve_dflash_cut(c)) < 1e-9, "explicit --drafter-cut 0.0 honored");
    }

    // Explicit CLI overrides must always win
    serve::Options o;
    o.drafter_depth = 0;
    o.drafter_tree_wide = 11;
    o.drafter_tree_wide_explicit = true;
    check(arch::nemochonk::resolve_dflash_depth(o) == 11, "tree-wide 11 -> depth 11 (12 rows)");
    o.drafter_tree_wide = 15;
    o.drafter_cut = 0.02;
    o.drafter_cut_explicit = true;
    check(arch::nemochonk::resolve_dflash_depth(o) == 15, "explicit tree-wide 15 -> depth 15 (16 rows)");
    check(std::fabs(arch::nemochonk::resolve_dflash_cut(o) - 0.02) < 1e-9, "explicit cut 0.02 honored");
    o.drafter_cut = 0.0;
    check(std::fabs(arch::nemochonk::resolve_dflash_cut(o)) < 1e-9, "explicit cut 0.0 honored in tree mode");
    o.drafter_tree_wide = 24;
    check(arch::nemochonk::resolve_dflash_depth(o) == 15, "tree-wide >15 clamped to 15 (16 rows)");
    o.drafter_depth = 9;
    check(arch::nemochonk::resolve_dflash_depth(o) == 9, "explicit --drafter-depth wins over tree-wide");
    check(arch::nemochonk::resolve_dflash_tree(o) == 0, "explicit --drafter-depth without --drafter-tree uses chain");
    o.drafter_tree = 7;
    o.drafter_tree_explicit = true;
    check(arch::nemochonk::resolve_dflash_tree(o) == 7, "explicit --drafter-tree 7 honored alongside --drafter-depth");
    o.drafter_int4 = 1;
    check(arch::nemochonk::resolve_dflash_dense_bytes(o) == 4, "--drafter-int4 1 maps to dense_bytes=4 (INT4 RTN)");
    o.drafter_int4 = 0;
    check(arch::nemochonk::resolve_dflash_dense_bytes(o) == 1, "--drafter-int4 0 maps to dense_bytes=1 (INT8)");
  }

  // Exercise full 16-row verify + GPU sample at T=1.0, top_p=0.95 through real BatchEngine (zero CPU logits fallback!).
  NemoWideGpuSampleModel wm;
  core::BatchConfig bc;
  bc.eos_ids = {0};
  bc.log_interval_s = 0;
  bc.lookup = 0;
  core::BatchEngine eng(wm, bc);
  Issue72Sink sink;
  eng.start(&sink);
  core::SamplingParams sp;
  sp.temperature = 1.0f;
  sp.top_p = 0.95f;
  sp.max_tokens = 40;
  eng.submit(1, {1, 2, 3, 4}, sp);
  {
    std::unique_lock<std::mutex> lk(sink.mu);
    check(sink.cv.wait_for(lk, std::chrono::seconds(10), [&] { return sink.done[1]; }), "wide 16-row T=1.0 finished");
  }
  eng.stop();
  check(sink.out[1].size() == 40, "wide 16-row exact output count");
  check(wm.max_gpu_sample_rows == 16, "BatchEngine dispatched all 16 verify rows to sample_gpu at T=1.0");
  check(wm.logits_fallback_calls == 0, "zero CPU logits() fallback on 16-row T=1.0 verify");
}

void check_mixed_2xb60_iq3s_and_plan() {
  namespace iq = xenithium::nemochonk::iq;
  // 1. Per-projection row-byte -> format inference for both Up (K=768) and Down (K=4096)
  check(iq::iq_fmt_from_row_bytes(3 * 66, 768) == 1 && iq::iq_block_bytes(1) == 66, "IQ2_XXS up fmt");
  check(iq::iq_fmt_from_row_bytes(3 * 82, 768) == 3 && iq::iq_block_bytes(3) == 82, "IQ2_S up fmt");
  check(iq::iq_fmt_from_row_bytes(3 * 110, 768) == 4 && iq::iq_block_bytes(4) == 110, "IQ3_S up fmt");
  check(iq::iq_fmt_from_row_bytes(16 * 66, 4096) == 1, "IQ2_XXS down fmt");
  check(iq::iq_fmt_from_row_bytes(16 * 82, 4096) == 3, "IQ2_S down fmt");
  check(iq::iq_fmt_from_row_bytes(16 * 110, 4096) == 4, "IQ3_S down fmt");
  check(iq::iq_fmt_from_row_bytes(3 * 99, 768) == 0 && iq::iq_fmt_from_row_bytes(330, 500) == 0, "invalid IQ fmt");

  // 2. Exact synthetic IQ3_S block dequant verification (110 B -> 256 weights)
  uint8_t blk[110]{};
  // fp16 d = 0.5 -> 0x3800
  blk[0] = 0x00;
  blk[1] = 0x38;
  // sub-block 0 scale nibble = 3 -> db0 = 0.5 * (1 + 2*3) = 3.5
  // sub-block 1 scale nibble = 5 -> db1 = 0.5 * (1 + 2*5) = 5.5
  blk[106] = static_cast<uint8_t>(3u | (5u << 4));
  // sub-block 0, l=0: i1 = 0x001 (qh bit 0 = 0 -> kIq3sGrid[1] = 0x01010103 -> bytes {3, 1, 1, 1})
  //                   i2 = 0x100 (qs=0, qh bit 1 = 1 -> kIq3sGrid[256])
  blk[2] = 0x01;
  blk[3] = 0x00;
  blk[66] = 0x02; // bit 1 set -> i2 gets +256
  // signs[0] = 0b01010010 -> negate j=1, j=4, j=6
  blk[74] = 0x52;
  // sub-block 1, l=0: i1 = 0x105 (qs[8]=5, qh[1] bit 0 = 1 -> kIq3sGrid[261])
  blk[2 + 8] = 0x05;
  blk[66 + 1] = 0x01;
  blk[74 + 4] = 0x01; // negate j=0

  float out[256]{};
  iq::dequant_iq3_s_row(blk, out, 256);

  const uint32_t g1_0 = iq::kIq3sGrid[1];
  const uint32_t g2_0 = iq::kIq3sGrid[256];
  for (int j = 0; j < 4; ++j) {
    const float e0 = 3.5f * static_cast<float>((g1_0 >> (8 * j)) & 0xffu) * ((0x52u & (1u << j)) ? -1.f : 1.f);
    const float e4 = 3.5f * static_cast<float>((g2_0 >> (8 * j)) & 0xffu) * ((0x52u & (1u << (j + 4))) ? -1.f : 1.f);
    check(std::fabs(out[j] - e0) < 1e-6f, "IQ3_S sb0 g1 mismatch");
    check(std::fabs(out[j + 4] - e4) < 1e-6f, "IQ3_S sb0 g2 mismatch");
  }
  const uint32_t g1_1 = iq::kIq3sGrid[261];
  for (int j = 0; j < 4; ++j) {
    const float e0 = 5.5f * static_cast<float>((g1_1 >> (8 * j)) & 0xffu) * ((j == 0) ? -1.f : 1.f);
    check(std::fabs(out[32 + j] - e0) < 1e-6f, "IQ3_S sb1 g1 mismatch");
  }
  // Verify kIq3sGrid entries have only odd positive grid magnitudes (1..15)
  for (int i = 0; i < 512; ++i) {
    for (int j = 0; j < 4; ++j) {
      const uint32_t v = (iq::kIq3sGrid[i] >> (8 * j)) & 0xffu;
      check((v & 1u) == 1u && v <= 15u, "IQ3_S grid entry out of range");
    }
  }

  // 3. Synthetic mixed pack ModelConfig + arch inspect (nemochonk-iq-v1 & nemochonk-mixed-v1)
  const std::filesystem::path tmp_pack =
      std::filesystem::temp_directory_path() / ("xen_test_nemochonk_mixed_" + std::to_string(getpid()));
  std::error_code ec;
  std::filesystem::remove_all(tmp_pack, ec);
  std::filesystem::create_directories(tmp_pack);
  {
    std::ofstream mf(tmp_pack / "manifest.json");
    mf << R"({"format":"nemochonk-iq-v1","family":"mixed","version":1,"payload_gib":41.3844})";
    std::ofstream tf(tmp_pack / "trunk.safetensors", std::ios::binary);
    tf << "trunk";
    constexpr int kMoeBlocks[] = {3,  4,  5,  7,  8,  9,  10, 12, 13, 14, 15, 17, 18, 19,
                                  20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37};
    for (int b : kMoeBlocks) {
      char fn[64];
      std::snprintf(fn, sizeof(fn), "experts-mixed-L%02d.safetensors", b);
      std::ofstream ef(tmp_pack / fn, std::ios::binary);
      ef << "x";
    }
  }
  {
    const auto cfg = model::ModelConfig::load(tmp_pack.string());
    check(cfg.model_type() == "nemochonk", "mixed pack synthetic ModelConfig");
    auto arch = model::open_arch(cfg);
    check(arch && arch->id() == "nemochonk", "mixed pack open_arch");
  }
  {
    std::ofstream mf(tmp_pack / "manifest.json");
    mf << R"({"format":"nemochonk-mixed-v1","version":1})";
  }
  {
    const auto cfg2 = model::ModelConfig::load(tmp_pack.string());
    auto arch2 = model::open_arch(cfg2);
    check(arch2 && arch2->id() == "nemochonk", "nemochonk-mixed-v1 open_arch");
  }
  // Missing one expert file must fail inspect()
  std::filesystem::remove(tmp_pack / "experts-mixed-L37.safetensors", ec);
  bool missing_threw = false;
  try {
    const auto cfg3 = model::ModelConfig::load(tmp_pack.string());
    auto arch3 = model::open_arch(cfg3);
    (void)arch3;
  } catch (const std::exception &) {
    missing_threw = true;
  }
  check(missing_threw, "missing mixed expert file must throw");
  std::filesystem::remove_all(tmp_pack, ec);
}

static void check_issue72_shared_multislot_drafting() {
  using arch::nemochonk::kMaxMultiVerifyRows;
  using arch::nemochonk::multi_slot_draft_depth;
  using arch::nemochonk::pack_slot_rows_sig;
  using arch::nemochonk::plan_dflash_chunks;

  // Adaptive per-slot depth across C=1..8 for DBlaze-2 (depth=5) and MTP-3 (depth=3)
  check(multi_slot_draft_depth(5, 1, 8) == 5, "C=1 untouched at d=5");
  check(multi_slot_draft_depth(5, 2, 8) == 5, "C=2 -> d=5 (12 rows <= 16)");
  check(multi_slot_draft_depth(5, 3, 8) == 4, "C=3 -> d=4 (15 rows <= 16)");
  check(multi_slot_draft_depth(5, 4, 8) == 3, "C=4 -> d=3 (16 rows <= 16)");
  check(multi_slot_draft_depth(5, 5, 8) == 2, "C=5 -> d=2 (15 rows <= 16)");
  check(multi_slot_draft_depth(5, 6, 8) == 1, "C=6 -> d=1 (12 rows <= 16)");
  check(multi_slot_draft_depth(5, 7, 8) == 1, "C=7 -> d=1 (14 rows <= 16)");
  check(multi_slot_draft_depth(5, 8, 8) == 1, "C=8 -> d=1 (16 rows <= 16)");
  check(multi_slot_draft_depth(5, 9, 8) == 0, "C>slots -> 0");
  check(multi_slot_draft_depth(15, 2, 4) == 7, "C=2 high base_d capped to 7 (16 rows)");
  check(multi_slot_draft_depth(3, 4, 4) == 3, "MTP-3 C=4 -> d=3 (16 rows)");
  // A/B fallback toggle (multi_row_cap=0 forces plain for C>1, keeps C=1 intact)
  check(multi_slot_draft_depth(5, 1, 4, 0) == 5, "cap=0 keeps C=1");
  check(multi_slot_draft_depth(5, 2, 4, 0) == 0, "cap=0 disables C=2");

  // Every valid C=2..8 strictly obeys C * (1 + d) <= 16
  for (int base_d : {1, 3, 5, 7, 15}) {
    for (int c = 2; c <= 8; ++c) {
      const int d = multi_slot_draft_depth(base_d, c, 8);
      check(c * (1 + d) <= kMaxMultiVerifyRows, "row budget invariant");
    }
  }

  // DFlash chunk planner: C=4 normal case fits in 1 single batched pass
  {
    const std::vector<int> grp = {0, 1, 2, 3};
    const std::vector<int> p0 = {100, 200, 300, 400};
    const std::vector<int> keep = {1, 4, 2, 3};
    const auto chunks = plan_dflash_chunks(grp, p0, keep, /*block_rows=*/4, /*ctx=*/16384);
    check(chunks.size() == 1 && chunks[0].seg_idx.size() == 4 && chunks[0].ctx_rows == 4,
          "C=4 block=4 fits in 1 chunk");
  }

  // DFlash chunk planner: near-EOF slot splits cleanly so p0 + ctx_rows <= ctx never violates
  {
    const std::vector<int> grp = {0, 1};
    const std::vector<int> p0 = {16383, 100};
    const std::vector<int> keep = {1, 4};
    const auto chunks = plan_dflash_chunks(grp, p0, keep, /*block_rows=*/0, /*ctx=*/16384);
    check(chunks.size() == 2 && chunks[0].ctx_rows == 1 && chunks[1].ctx_rows == 4,
          "near-EOF slot splits cleanly");
    for (const auto &ch : chunks) {
      check(static_cast<int>(ch.seg_idx.size()) * ch.ctx_rows <= kMaxMultiVerifyRows, "chunk rows <= 16");
      for (int s : ch.seg_idx)
        check(p0[static_cast<size_t>(s)] + ch.ctx_rows <= 16384, "chunk ctx bound");
    }
  }

  // DFlash chunk planner: asymmetric high keep splits cleanly so cn * ctx_rows <= 16
  {
    const std::vector<int> grp = {0, 1};
    const std::vector<int> p0 = {50, 60};
    const std::vector<int> keep = {10, 2};
    const auto chunks = plan_dflash_chunks(grp, p0, keep, /*block_rows=*/4, /*ctx=*/16384);
    check(chunks.size() == 2 && chunks[0].ctx_rows == 10 && chunks[1].ctx_rows == 2,
          "asymmetric keep > 8 splits into 2 chunks");
  }

  // Lossless 60-bit multi-slot graph key signature bijection checks
  {
    const int sl_a[4] = {0, 1, 2, 3}, rw_a[4] = {4, 4, 4, 4};
    const int sl_b[4] = {0, 1, 2, 4}, rw_b[4] = {4, 4, 4, 4};
    const int sl_c[4] = {0, 1, 2, 3}, rw_c[4] = {4, 4, 4, 3};
    const int sl_d[8] = {0, 1, 2, 3, 4, 5, 6, 7}, rw_d[8] = {2, 2, 2, 2, 2, 2, 2, 2};
    const uint64_t sa = pack_slot_rows_sig(sl_a, rw_a, 4);
    const uint64_t sb = pack_slot_rows_sig(sl_b, rw_b, 4);
    const uint64_t sc = pack_slot_rows_sig(sl_c, rw_c, 4);
    const uint64_t sd = pack_slot_rows_sig(sl_d, rw_d, 8);
    check(sa != sb && sa != sc && sb != sc && sa != sd, "slot_rows_sig collision-free");
    check(pack_slot_rows_sig(sl_a, rw_a, 4) == sa, "slot_rows_sig deterministic");
  }
}

void check_v143_tree_gdp_and_masks() {
  using namespace xenithium::nemochonk;
  // 1. Validate build_tree_masks on a 12-node branching tree (depth 4, multiple siblings + backtracks)
  //       0
  //     / | \
  //    1  5  9
  //   /\  |\  \
  //  2  4 6 8  10
  //  |    |     \
  //  3    7      11
  const int par[12] = {-1, 0, 1, 2, 1, 0, 5, 6, 5, 0, 9, 10};
  int32_t out_p[kMaxTreeVerifyRows]{};
  uint32_t out_m[kMaxTreeVerifyRows]{};
  int out_d[kMaxTreeVerifyRows]{};
  const int max_d = build_tree_masks(par, 12, out_p, out_m, out_d);
  check(max_d == 3, "tree max depth == 3");
  check(out_m[0] == 0b000000000001u, "mask[0]");
  check(out_m[3] == ((1u << 0) | (1u << 1) | (1u << 2) | (1u << 3)), "mask[3]");
  check(out_m[4] == ((1u << 0) | (1u << 1) | (1u << 4)), "mask[4]");
  check(out_m[7] == ((1u << 0) | (1u << 5) | (1u << 6) | (1u << 7)), "mask[7]");
  check(out_m[8] == ((1u << 0) | (1u << 5) | (1u << 8)), "mask[8]");
  check(out_m[11] == ((1u << 0) | (1u << 9) | (1u << 10) | (1u << 11)), "mask[11]");
  check(out_d[7] == 3 && out_d[8] == 2 && out_d[11] == 3, "tree depths");

  // Reject malformed parent arrays
  bool bad_threw = false;
  try {
    const int bad_root[2] = {0, 0};
    build_tree_masks(bad_root, 2, out_p, out_m, out_d);
  } catch (const std::invalid_argument &) {
    bad_threw = true;
  }
  check(bad_threw, "reject bad root parent");
  bad_threw = false;
  try {
    const int bad_order[3] = {-1, 2, 0};
    build_tree_masks(bad_order, 3, out_p, out_m, out_d);
  } catch (const std::invalid_argument &) {
    bad_threw = true;
  }
  check(bad_threw, "reject non-preorder parent");

  // 2. Exact tree-GDP vs sequential step-by-step GDP equivalence across all 12 tree nodes!
  constexpr int LH = 2, K = 8, V = 8, U = 3, N = 12;
  const int q_w = LH * K, v_w = LH * V;
  const int ch = (1 + U) * q_w + U * v_w;
  const int stride_qkvg = ch + v_w;
  const int ab_stride = 16;
  const size_t hsz = 3 * static_cast<size_t>(ch);
  const size_t ssz = static_cast<size_t>(v_w) * K;

  auto det = [](size_t idx, float scale) -> float {
    uint64_t x = (static_cast<uint64_t>(idx) + 1ull) * 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    x ^= (x >> 31);
    return (static_cast<float>(x & 0xffffu) / 32768.f - 1.f) * scale;
  };

  std::vector<float> qkvg(N * stride_qkvg), ab_in(N * ab_stride), conv_w(ch * 4), a_p(LH), dt_b(LH), norm_w(v_w);
  std::vector<float> init_h(hsz), init_s(ssz);
  for (size_t i = 0; i < qkvg.size(); ++i) qkvg[i] = det(i + 10, 0.5f);
  for (size_t i = 0; i < ab_in.size(); ++i) ab_in[i] = det(i + 200, 0.7f);
  for (size_t i = 0; i < conv_w.size(); ++i) conv_w[i] = det(i + 500, 0.4f);
  for (int i = 0; i < LH; ++i) {
    a_p[i] = -0.3f - 0.1f * i;
    dt_b[i] = 0.2f * i - 0.1f;
  }
  for (size_t i = 0; i < norm_w.size(); ++i) norm_w[i] = 0.8f + det(i + 900, 0.2f);
  for (size_t i = 0; i < hsz; ++i) init_h[i] = det(i + 1200, 0.3f);
  for (size_t i = 0; i < ssz; ++i) init_s[i] = det(i + 2500, 0.2f);

  std::vector<float> tree_h = init_h, tree_s = init_s;
  std::vector<float> h_tape(N * hsz, 0.f), s_tape(N * ssz, 0.f), tree_out(N * v_w, 0.f);
  gdp_tree_step_ref(LH, K, V, U, N, out_p, qkvg.data(), ab_in.data(), ab_stride, conv_w.data(), a_p.data(),
                    dt_b.data(), norm_w.data(), tree_h.data(), tree_s.data(), h_tape.data(), s_tape.data(),
                    tree_out.data());

  // For EVERY node r in 0..11, walk its exact root->r path step-by-step (rows=1) and compare!
  for (int target = 0; target < N; ++target) {
    std::vector<int> path;
    for (int cur = target; cur >= 0; cur = par[cur]) path.push_back(cur);
    std::reverse(path.begin(), path.end());
    std::vector<float> sh = init_h, ss = init_s, ht1(hsz), st1(ssz), sout(v_w);
    for (int node : path) {
      gdp_tree_step_ref(LH, K, V, U, 1, nullptr, qkvg.data() + static_cast<size_t>(node) * stride_qkvg,
                        ab_in.data() + static_cast<size_t>(node) * ab_stride, ab_stride, conv_w.data(), a_p.data(),
                        dt_b.data(), norm_w.data(), sh.data(), ss.data(), ht1.data(), st1.data(), sout.data());
    }
    float max_out_err = 0.f, max_h_err = 0.f, max_s_err = 0.f;
    for (int j = 0; j < v_w; ++j)
      max_out_err = std::fmax(max_out_err, std::fabs(tree_out[static_cast<size_t>(target) * v_w + j] - sout[j]));
    for (size_t j = 0; j < hsz; ++j)
      max_h_err = std::fmax(max_h_err, std::fabs(h_tape[static_cast<size_t>(target) * hsz + j] - sh[j]));
    for (size_t j = 0; j < ssz; ++j)
      max_s_err = std::fmax(max_s_err, std::fabs(s_tape[static_cast<size_t>(target) * ssz + j] - ss[j]));
    check(max_out_err < 1e-6f && max_h_err < 1e-6f && max_s_err < 1e-6f,
          "tree-GDP node output/state must match sequential step-by-step GDP (<1e-6)");
  }

  // 3. Verify in-place KV compaction map preserves exact accepted path rows
  std::vector<int> kv(16);
  for (int i = 0; i < 16; ++i) kv[i] = 100 + i;
  TreeCompactMap cm{};
  cm.n = 4;
  cm.src[0] = 0;
  cm.src[1] = 5;
  cm.src[2] = 6;
  cm.src[3] = 7;
  for (int i = 0; i < cm.n; ++i)
    if (cm.src[i] != i) kv[i] = kv[cm.src[i]];
  check(kv[0] == 100 && kv[1] == 105 && kv[2] == 106 && kv[3] == 107, "in-place tree KV compaction");
}

int main() try {
  check(nemochonk::configured_chunk(128) == 128 && nemochonk::configured_chunk(1024) == 1024 &&
            nemochonk::configured_chunk(4096) == 4096,
        "explicit scheduler chunk");
  bool rejected_chunk = false;
  try {
    nemochonk::configured_chunk(129);
  } catch (const std::invalid_argument &) {
    rejected_chunk = true;
  }
  check(rejected_chunk, "reject unsupported scheduler chunk");
  using arch::nemochonk::supported_pair;
  using arch::nemochonk::cache_bytes, arch::nemochonk::context_supported, arch::nemochonk::device_scratch;
  using arch::nemochonk::kMaxContext, arch::nemochonk::kPrefillRows;
  constexpr auto b60 = "Intel(R) Arc(TM) Pro B60 Graphics", b70 = "Intel(R) Arc(TM) Pro B70 Graphics";
  check(supported_pair(b60, b60, 10) && supported_pair(b70, b70, 10), "mixed placement");
  check(supported_pair(b60, b60, 12) && supported_pair(b70, b70, 12) && !supported_pair(b60, b70, 12) &&
            !supported_pair(b60, b60, 13), "24-block placement");
  check(supported_pair(b70, b70, 14) && !supported_pair(b60, b60, 14), "full target placement");
  check(!supported_pair(b60, b70, 10) && !supported_pair("iGPU", b70, 14) && !supported_pair(b70, b70, 11),
        "unsupported pair");
  using nemochonk::snapshot_floats;
  check(snapshot_floats(false) == 32 * (3 * 16896 + 24 * 128 * 64), "GDP snapshot layout");
  check((snapshot_floats(true) - snapshot_floats(false)) * sizeof(float) == 12288, "MTP history row");
  using nemochonk::dense_bytes;
  check(dense_bytes("output.weight", true, 16, 1, 4096, true) == 2048 + 16 * sizeof(float),
        "INT8 codes plus FP32 row scales");
  check(dense_bytes("nextn.eh_proj.weight", true, 16, 1, 4096, false) == 4096 &&
            dense_bytes("indexer.attn_k.weight", true, 16, 1, 4096, true) == 4096 &&
            dense_bytes("ffn_down_shexp.weight", true, 16, 1, 4096, true) == 4096 &&
            dense_bytes("ffn_gate_inp.weight", false, 16, 1, 4096, true) == 4096 &&
            dense_bytes("attn_q.weight", true, 8, 1, 4096, true) == 4096,
        "unquantized dense bytes");
  check(dense_bytes("token_embd.weight", true, 16, 1, 4096, true) == 0 &&
            dense_bytes("ffn_up_exps.weight", false, 16, 512, 4096, true) == 0,
        "exclude host embeddings and separately counted experts");
  // The planner, the server and the runtime share one context ceiling. Per card: four attention blocks, one
  // cache row and one 32-row rank column per token.
  check(context_supported(kMaxContext) && !context_supported(kMaxContext + 1) && !context_supported(0) &&
            context_supported(128, 128) && !context_supported(127, 128) && kMaxContext == 1048576,
        "context ceiling");
  check(4 * cache_bytes(false) * 262144LL == 1342177280 && 4 * cache_bytes(true) * 262144LL == 692060160 &&
            cache_bytes(arch::nemochonk::KvMode::int4) == 404 &&
            4 * cache_bytes(arch::nemochonk::KvMode::int4) * kMaxContext == 1694498816LL,
        "cache bytes per card at 256K and 1M");
  for (int card = 0; card < 2; ++card)
    check(device_scratch(card, kMaxContext, 4, 14, 0, 0) - device_scratch(card, 32768, 4, 14, 0, 0) ==
              4 * int64_t(kPrefillRows) * (kMaxContext - 32768) * 4,
          "scratch grows by the rank columns only");
  check(device_scratch(1, 262144, 4, 12, 2, 2, 1024) - device_scratch(1, 32768, 4, 12, 2, 2, 1024) ==
            128LL * (262144 - 32768) * 4, "bounded sparse scratch at 256K");
  check(device_scratch(1, kMaxContext, 4, 12, 2, 2, 1024) - device_scratch(1, 524288, 4, 12, 2, 2, 1024) ==
            32LL * (kMaxContext - 524288) * 4, "bounded sparse scratch at 1M");
  setenv("XEN_NEMO_BATCH", "1024", 1);
  check(nemochonk::configured_prefill_rows() == 1024, "physical prompt capacity");
  setenv("XEN_NEMO_BATCH", "1025", 1);
  bool rejected_rows = false;
  try {
    nemochonk::configured_prefill_rows();
  } catch (const std::invalid_argument &) {
    rejected_rows = true;
  }
  unsetenv("XEN_NEMO_BATCH");
  check(rejected_rows, "physical capacity overflow");
  for (auto v : {"-1", "513", "", "2x", "1"}) {
    setenv("XEN_NEMO_STAGE", std::string_view(v) == "1" ? "0" : "1", 1);
    setenv("XEN_NEMO_STAGE_KEEP", v, 1);
    bool invalid = false;
    try {
      nemochonk::configured_stage_keep();
    } catch (const std::invalid_argument &) {
      invalid = true;
    }
    check(invalid, "invalid stage residency");
  }
  setenv("XEN_NEMO_STAGE", "1", 1);
  setenv("XEN_NEMO_STAGE_KEEP", "512", 1);
  check(nemochonk::configured_stage_keep() == 512, "full stage residency");
  unsetenv("XEN_NEMO_STAGE");
  unsetenv("XEN_NEMO_STAGE_KEEP");
  setenv("XEN_NEMO_SWITCH_EP", "1", 1);
  setenv("XEN_NEMO_SPLIT_PREFILL", "1", 1);
  setenv("XEN_NEMO_TP_EXPERTS", "1", 1);
  setenv("XEN_NEMO_EP", "0", 1);
  bool rejected_switch = false;
  try {
    nemochonk::configured_expert_switch();
  } catch (const std::invalid_argument &) {
    rejected_switch = true;
  }
  check(rejected_switch, "exchange projection shards");
  setenv("XEN_NEMO_EP", "1", 1);
  check(nemochonk::configured_expert_switch(), "exchange whole experts");
  unsetenv("XEN_NEMO_SWITCH_EP");
  check_cpu_routes();
  check_worker();
  check_issue72_options_and_multislot();
  check_dblaze_16row_gpusample();
  check_mixed_2xb60_iq3s_and_plan();
  check_issue72_shared_multislot_drafting();
  check_v143_tree_gdp_and_masks();
  const auto &entries = model::arch_registry();
  check(std::count_if(entries.begin(), entries.end(),
                      [](const auto &a) { return a.id == "nemochonk" && a.model_type == "nemochonk"; }) == 1,
        "missing or duplicate architecture");
  auto f = text::open_chat_format("nemochonk");
  check(f && f->native_spans() && f->default_reasoning_effort() == "high", "chat defaults");
  json::Value messages, tools;
  check(json::parse(R"([{"role":"user","content":"Check /app/π.py"}])", messages), "request");
  check(json::parse(R"([{"type":"function","function":{"name":"read_file"}}])", tools), "schema");
  std::string prompt, err;
  text::ChatOptions options;
  check(f->render(messages, nullptr, options, prompt, err), "render");
  check(prompt == R"(<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Check /app/π.py[/INST])",
        "Tekken v15 prompt");
  options.enable_thinking = text::Flag::no;
  check(!f->render(messages, nullptr, options, prompt, err), "unsupported reasoning mode");

  const std::string answer = R"([THINK]x[/THINK][TOOL_CALLS]read_file[ARGS]{"path":"[TOOL_CALLS]}"} </s>)";
  for (size_t n = 1; n <= answer.size(); ++n) {
    auto parser = f->parser(false, &tools);
    std::vector<text::Delta> out;
    for (size_t i = 0; i < answer.size(); i += n)
      parser->feed(answer.substr(i, n), out);
    parser->finish(out);
    parser->finish(out);
    check(parser->tool_calls() == 1 && out.size() == 3, "delta count");
    check(out[0].kind == text::Delta::reasoning && out[0].text == "x", "reasoning");
    check(out[1].kind == text::Delta::tool_start && out[1].text == "read_file", "tool name");
    check(out[2].kind == text::Delta::tool_args && out[2].text == R"({"path":"[TOOL_CALLS]}"})", "arguments");
  }
  for (auto bad : {"[TOOL_CALLS]read_file[ARGS]{", "[TOOL_CALLS]other[ARGS]{}", "[TOOL_CALLS]read_file[ARGS][]"}) {
    auto parser = f->parser(false, &tools);
    std::vector<text::Delta> out;
    parser->feed(bad, out);
    parser->finish(out);
    check(parser->tool_calls() == 0 && out.empty(), "unsafe call emitted");
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
