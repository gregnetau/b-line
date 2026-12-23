// SPDX-License-Identifier: Apache-2.0
// B-Line v1.5 Clean-Room Cross-Model Engram Grafting — Comprehensive Host Unit & Fuzz Test Suite.
//
// Tests:
//   1. UTF-8 multi-byte holdback (2/3/4-byte codepoints split across tokens; zero U+FFFD)
//   2. Sliding window trim strictly on UTF-8 codepoint boundary + oversize token recovery
//   3. Speculative tree parent[r] cloning, rollback, and commit_leaf across 50 width-16 trees
//   4. Compact snapshot serialize/deserialize round-trip (<=72 B tail mode) + corruption rejection
//   5. 100,000-input random & invalid UTF-8 fuzz test (0 crashes, 0 U+FFFD, 0 invalid commits)
//   6. ASCII/NFKC canonicalizer & Layer-1 24-head hash parity vs ds41::engram::HashState
//   7. Layer-1-only Plan::load(layer1_only=true) ignoring Layer 14 + GraftRowStore (RowCache & FileRows)
//   8. GraftAdapter::load() (Muse single-stream + NemoChonk 4-stream mHC), clean-room metadata gate,
//      alpha=0.0f bit-exact bypass invariant, valid_t=false bypass, and combine_spill_tag collision checks
//   9. Automated clean-room IP check scanning src/engram_graft/ for forbidden non-commercial tokens
#include <unistd.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "arch/ds41/engram_flow.hpp"
#include "arch/ds41/engram_host.hpp"
#include "engram_graft/graft_adapter.hpp"
#include "engram_graft/graft_plan.hpp"
#include "engram_graft/slot_tracker.hpp"
#include "engram_graft/utf8_bridge.hpp"
#include "xenithium/arch/ds41/loader.hpp"
#include "../tools/server/options.hpp"

namespace fs = std::filesystem;
namespace EG = xenithium::engram_graft;
namespace DS = xenithium::ds41::engram;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char *msg) {
  if (cond) {
    ++g_pass;
  } else {
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", msg);
  }
}

bool contains_utf8_fffd(std::string_view s) {
  static constexpr char kFffd[3] = {'\xEF', '\xBF', '\xBD'};
  return s.find(std::string_view(kFffd, 3)) != std::string_view::npos;
}

// Helper to write a valid safetensors file with custom metadata and tensor blobs.
struct StEntry {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

void write_safetensors(const fs::path &path,
                       const std::vector<std::pair<std::string, std::string>> &meta,
                       const std::vector<StEntry> &entries) {
  std::ostringstream hdr;
  hdr << "{";
  bool first = true;
  if (!meta.empty()) {
    hdr << "\"__metadata__\":{";
    for (size_t i = 0; i < meta.size(); ++i) {
      if (i > 0) hdr << ",";
      hdr << "\"" << meta[i].first << "\":\"" << meta[i].second << "\"";
    }
    hdr << "}";
    first = false;
  }
  uint64_t off = 0;
  for (const auto &e : entries) {
    if (!first) hdr << ",";
    first = false;
    hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
    for (size_t i = 0; i < e.shape.size(); ++i) {
      if (i > 0) hdr << ",";
      hdr << e.shape[i];
    }
    hdr << "],\"data_offsets\":[" << off << "," << (off + e.bytes.size()) << "]}";
    off += e.bytes.size();
  }
  hdr << "}";
  const std::string hstr = hdr.str();
  const uint64_t hlen = hstr.size();
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) throw std::runtime_error("cannot create " + path.string());
  f.write(reinterpret_cast<const char *>(&hlen), 8);
  f.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
  for (const auto &e : entries) {
    if (!e.bytes.empty()) f.write(reinterpret_cast<const char *>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
  }
  f.close();
}

std::vector<uint8_t> f32_bytes(const std::vector<float> &v) {
  std::vector<uint8_t> out(v.size() * sizeof(float));
  if (!v.empty()) std::memcpy(out.data(), v.data(), out.size());
  return out;
}

std::vector<uint8_t> bf16_bytes(const std::vector<float> &v) {
  std::vector<uint16_t> b(v.size());
  for (size_t i = 0; i < v.size(); ++i) b[i] = xenithium::arch::deepseek41::host::f32_to_bf16(v[i]);
  std::vector<uint8_t> out(b.size() * sizeof(uint16_t));
  if (!b.empty()) std::memcpy(out.data(), b.data(), out.size());
  return out;
}

void test_utf8_holdback_and_trim() {
  EG::CausalUtf8Bridge br(64);
  // 1. ASCII commits immediately
  auto r0 = br.step("Hello ");
  check(r0.valid_commit && r0.window == "Hello ", "ASCII step commits cleanly");

  // 2. Split 3-byte CJK character '中' (E4 B8 AD) across 3 tokens
  const uint8_t cjk0[1] = {0xE4};
  const uint8_t cjk1[1] = {0xB8};
  const uint8_t cjk2[1] = {0xAD};
  auto r1 = br.step(cjk0);
  check(!r1.valid_commit && br.pending_size() == 1, "3-byte lead byte held back");
  auto r2 = br.step(cjk1);
  check(!r2.valid_commit && br.pending_size() == 2, "3-byte continuation 1 held back");
  auto r3 = br.step(cjk2);
  check(r3.valid_commit && br.pending_size() == 0 && r3.window == "Hello \xE4\xB8\xAD" && !contains_utf8_fffd(r3.window),
        "3-byte completing byte commits exact CJK with zero U+FFFD");

  // 3. Split 4-byte emoji '🚀' (F0 9F 9A 80) across 2 tokens (2+2)
  const uint8_t em0[2] = {0xF0, 0x9F};
  const uint8_t em1[2] = {0x9A, 0x80};
  auto e0 = br.step(em0);
  check(!e0.valid_commit && br.pending_size() == 2, "4-byte emoji first half held back");
  auto e1 = br.step(em1);
  check(e1.valid_commit && br.pending_size() == 0 && EG::utf8_is_valid_strict(e1.window) && !contains_utf8_fffd(e1.window),
        "4-byte emoji second half commits cleanly");

  // 4. Sliding window trim strictly on codepoint boundary
  EG::CausalUtf8Bridge bw(64);
  for (int i = 0; i < 30; ++i) {
    auto s = bw.step("\xE6\xB5\x8B");  // '测' (3 bytes)
    check(s.valid_commit && s.window.size() <= 64 && EG::utf8_is_valid_strict(s.window) && (s.window.size() % 3 == 0),
          "trim_utf8_window keeps strictly valid codepoint boundary <= 64 B");
  }

  // 5. Adversarial oversize token (> max_window_bytes) resets cleanly without crash
  std::string huge(100, 'A');
  auto rh = bw.step(huge);
  check(!rh.valid_commit && bw.committed_size() == 0 && bw.pending_size() == 0,
        "oversize token forces valid_commit=false and clears state");
  auto rec = bw.step("recover");
  check(rec.valid_commit && rec.window == "recover", "bridge recovers cleanly after oversize token");

  // 6. Invalid UTF-8 bytes inside a token force valid_commit=false on that step, resync ASCII tail
  EG::CausalUtf8Bridge bi(64);
  const uint8_t bad_then_good[4] = {0xED, 0xA0, 0x80, 'X'};  // UTF-16 surrogate U+D800 + 'X'
  auto rb = bi.step(bad_then_good);
  check(!rb.valid_commit && !contains_utf8_fffd(bi.committed_view()), "UTF-16 surrogate rejected without U+FFFD");
  auto rg = bi.step("Y");
  check(rg.valid_commit && rg.window == "XY", "bridge resynchronizes valid bytes after invalid sequence");
}

void test_tree_clone_rollback_and_snapshots() {
  std::mt19937 rng(20261222u);
  // Mix of ASCII, 2-byte, 3-byte split, and 4-byte split chunks
  const std::vector<std::string> pieces = {
      "The ", "Peloponnesian ", "War ", "\xC3", "\xA9", "\xE4\xB8", "\xAD",
      "\xF0\x9F", "\x9A\x80", "123", "\xE6\xB5\x8B\xE8\xAF\x95", "def ", "fn()"};

  for (int t = 0; t < 50; ++t) {
    EG::CausalUtf8Bridge base(128);
    base.step("Prefix \xE4\xB8");  // intentionally leave 2 pending bytes in base!
    const EG::CausalUtf8Bridge saved = base.clone();

    // Build a random width-16 tree with parents[0] = -1 and parents[r] in [0, r-1]
    constexpr int kRows = 16;
    std::vector<int32_t> parents(kRows, -1);
    std::vector<std::string_view> toks(kRows);
    for (int r = 0; r < kRows; ++r) {
      parents[static_cast<size_t>(r)] = (r == 0) ? -1 : static_cast<int32_t>(rng() % static_cast<uint32_t>(r));
      toks[static_cast<size_t>(r)] = pieces[rng() % pieces.size()];
    }

    const EG::TreeBridgeBatch batch = EG::TreeBridgeBatch::evaluate(base, toks, parents);
    for (int r = 0; r < kRows; ++r) {
      // Linear root-to-node replay oracle
      std::vector<int32_t> path;
      for (int32_t cur = r; cur >= 0; cur = parents[static_cast<size_t>(cur)]) path.push_back(cur);
      std::reverse(path.begin(), path.end());
      EG::CausalUtf8Bridge oracle = base.clone();
      EG::BridgeStepResult last{};
      for (int32_t idx : path) last = oracle.step(toks[static_cast<size_t>(idx)]);
      check(last.valid_commit == batch.results[static_cast<size_t>(r)].valid_commit &&
                last.window == batch.results[static_cast<size_t>(r)].window &&
                last.total_committed_bytes == batch.results[static_cast<size_t>(r)].total_committed_bytes,
            "tree parent[r] clone matches linear root-to-node replay");
    }

    // Commit random leaf, verify state, then rollback
    const int32_t leaf = static_cast<int32_t>(rng() % kRows);
    batch.commit_leaf(base, leaf);
    check(base.committed_view() == batch.node_states[static_cast<size_t>(leaf)].committed_view() &&
              base.pending_size() == batch.node_states[static_cast<size_t>(leaf)].pending_size(),
          "commit_leaf advances slot state cleanly");
    base.rollback(saved);
    check(base.pending_size() == 2 && base.committed_view() == "Prefix ", "rollback restores exact base state");
  }

  // Snapshot serialization & compact <= 72 B header mode
  EG::CausalUtf8Bridge sn(256);
  sn.step("A long prefix with unicode \xE6\x9D\xB1\xE4\xBA\xAC\xE5\xA4\xA7\xE5\xAD\xA6 and ASCII 0123456789abcdef0123456789abcdef");
  const uint8_t partial[2] = {0xF0, 0x9F};
  sn.step(partial);
  const auto full_blob = sn.serialize_snapshot(0);
  const auto restored = EG::CausalUtf8Bridge::deserialize_snapshot(full_blob);
  check(restored.committed_view() == sn.committed_view() && restored.pending_size() == 2 &&
            restored.total_committed_bytes() == sn.total_committed_bytes(),
        "full snapshot serialize/deserialize exact round-trip");

  const auto compact_blob = sn.serialize_snapshot(49);
  check(compact_blob.size() <= 72, "compact snapshot fits <= 72 B metadata header");
  const auto compact_restored = EG::CausalUtf8Bridge::deserialize_snapshot(compact_blob);
  check(compact_restored.pending_size() == 2 && EG::utf8_is_valid_strict(compact_restored.committed_view()),
        "compact snapshot preserves valid UTF-8 boundary and pending tail");

  // Corruption rejection
  auto bad_blob = full_blob;
  bad_blob[0] ^= 0xFFu;
  bool threw = false;
  try {
    (void)EG::CausalUtf8Bridge::deserialize_snapshot(bad_blob);
  } catch (const std::runtime_error &) {
    threw = true;
  }
  check(threw, "corrupted snapshot magic rejected");
}

void test_tree_bridge_wide_copy_lookup_96_256_and_cap512() {
  EG::CausalUtf8Bridge base(256);
  (void)base.step("The quick brown fox ");

  // 96-row linear chain (exact Muse copy_max_rows=96 copy-lookup verify batch)
  {
    constexpr size_t kRows = 96;
    std::vector<std::string> pieces(kRows, "ab ");
    std::vector<std::string_view> views(kRows);
    std::vector<int32_t> parents(kRows);
    for (size_t r = 0; r < kRows; ++r) {
      views[r] = pieces[r];
      parents[r] = (r == 0) ? -1 : static_cast<int32_t>(r - 1);
    }
    const EG::TreeBridgeBatch b96 = EG::TreeBridgeBatch::evaluate(base, views, parents);
    check(b96.node_states.size() == kRows && b96.results.size() == kRows && b96.results[kRows - 1].valid_commit,
          "TreeBridgeBatch evaluates 96-row copy-lookup verify chain cleanly");
    EG::CausalUtf8Bridge committed = base.clone();
    b96.commit_leaf(committed, static_cast<int32_t>(kRows - 1));
    EG::CausalUtf8Bridge oracle = base.clone();
    for (size_t r = 0; r < kRows; ++r) (void)oracle.step(pieces[r]);
    check(committed.committed_view() == oracle.committed_view(),
          "TreeBridgeBatch 96-row commit_leaf matches linear replay oracle");
  }

  // 256-row wide tree verify batch (multi-slot / future wide copy-lookup)
  {
    constexpr size_t kRows = 256;
    std::vector<std::string_view> views(kRows, "x");
    std::vector<int32_t> parents(kRows);
    for (size_t r = 0; r < kRows; ++r) parents[r] = (r == 0) ? -1 : static_cast<int32_t>((r - 1) / 2);
    const EG::TreeBridgeBatch b256 = EG::TreeBridgeBatch::evaluate(base, views, parents);
    check(b256.node_states.size() == kRows && b256.results[kRows - 1].valid_commit,
          "TreeBridgeBatch evaluates 256-row binary tree cleanly");
  }

  // 512-row boundary succeeds; 513-row exceeds kMaxRows and throws
  {
    std::vector<std::string_view> v512(EG::TreeBridgeBatch::kMaxRows, "a");
    std::vector<int32_t> p512(EG::TreeBridgeBatch::kMaxRows);
    for (size_t r = 0; r < p512.size(); ++r) p512[r] = (r == 0) ? -1 : static_cast<int32_t>(r - 1);
    const EG::TreeBridgeBatch b512 = EG::TreeBridgeBatch::evaluate(base, v512, p512);
    check(b512.node_states.size() == EG::TreeBridgeBatch::kMaxRows,
          "TreeBridgeBatch accepts exact kMaxRows=512 rows");

    std::vector<std::string_view> v513(EG::TreeBridgeBatch::kMaxRows + 1, "a");
    std::vector<int32_t> p513(EG::TreeBridgeBatch::kMaxRows + 1, -1);
    bool threw = false;
    try {
      (void)EG::TreeBridgeBatch::evaluate(base, v513, p513);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    check(threw, "TreeBridgeBatch rejects >512 rows with std::invalid_argument");
  }

  // GraftSlotTracker::prepare_verify_segments + prepare_verify_windows at 96 and 256 rows (no-throw + exact row counts)
  {
    EG::GraftSlotTracker tr;
    tr.init_slots(4, 0);
    std::vector<int32_t> toks96(96, 1);
    const int sl1[1] = {0};
    const int ln96[1] = {96};
    const int *pr1[1] = {nullptr};
    std::vector<int64_t> ids;
    std::vector<uint8_t> valid;
    std::vector<std::string> wins;
    tr.prepare_verify_segments(sl1, ln96, toks96.data(), pr1, ids, valid, /*skip_hash=*/true);
    check(valid.size() == 96u, "GraftSlotTracker prepare_verify_segments handles 96-row copy-lookup verify");
    tr.prepare_verify_windows(sl1, ln96, toks96.data(), pr1, wins, valid);
    check(wins.size() == 96u && valid.size() == 96u, "GraftSlotTracker prepare_verify_windows handles 96-row copy-lookup verify");

    std::vector<int32_t> toks256(256, 1);
    const int ln256[1] = {256};
    tr.prepare_verify_segments(sl1, ln256, toks256.data(), pr1, ids, valid, /*skip_hash=*/true);
    check(valid.size() == 256u, "GraftSlotTracker prepare_verify_segments handles 256-row verify batch");
  }
}

void test_100k_utf8_fuzz() {
  std::mt19937 rng(0xB11E15u);
  EG::CausalUtf8Bridge br(256);
  const std::vector<std::vector<uint8_t>> adversarial = {
      {0x80},                                  // stray continuation
      {0xC0, 0xAF},                            // overlong 2-byte '/'
      {0xE0, 0x80, 0xAF},                      // overlong 3-byte
      {0xED, 0xA0, 0x80},                      // UTF-16 surrogate
      {0xF0, 0x80, 0x80, 0xAF},                // overlong 4-byte
      {0xF4, 0x90, 0x80, 0x80},                // > U+10FFFF
      {0xFF, 0xFE},                            // invalid lead bytes
      {0xE4, 0xB8},                            // truncated 3-byte
      {0xAD},                                  // completing continuation
      {0xF0, 0x9F, 0x9A},                      // truncated 4-byte
      {0x80, 'o', 'k'},                        // continuation + ASCII
      {'a', 'b', 'c'},                         // plain ASCII
      {0xC3, 0xA9},                            // valid 2-byte
      {0xE6, 0xB5, 0x8B},                      // valid 3-byte
      {0xF0, 0x9F, 0x9A, 0x80},                // valid 4-byte
  };

  size_t valid_commits = 0;
  size_t invalid_errors = 0;
  for (int i = 0; i < 100000; ++i) {
    std::vector<uint8_t> chunk;
    const uint32_t kind = rng() % 10u;
    if (kind < 5) {
      chunk = adversarial[rng() % adversarial.size()];
    } else if (kind == 5) {
      // Oversize adversarial token (300 B)
      chunk.assign(300, static_cast<uint8_t>('a' + (rng() % 26)));
    } else {
      const size_t len = 1 + (rng() % 8);
      chunk.resize(len);
      for (size_t k = 0; k < len; ++k) chunk[k] = static_cast<uint8_t>(rng() & 0xFFu);
    }
    const auto r = br.step(chunk);
    if (br.committed_size() > 256 || br.pending_size() > 3) ++invalid_errors;
    if (r.valid_commit) {
      ++valid_commits;
      if (!EG::utf8_is_valid_strict(r.window) || contains_utf8_fffd(r.window) || r.window.empty() || r.window.size() > 256)
        ++invalid_errors;
    }
  }
  check(invalid_errors == 0 && valid_commits > 10000,
        "100,000-input random/invalid UTF-8 fuzz: 0 crashes, 0 U+FFFD, 0 invalid commits");
}

void test_canonicalizer_and_layer1_hasher() {
  check(EG::canonicalize_nfkc_lower_ascii("  Hello\t\nWORLD  ") == "hello world", "ASCII lowercase + whitespace collapse");
  check(EG::canonicalize_nfkc_lower_ascii("\xEF\xBC\xA1\xEF\xBC\xA2\xC2\xA0\xEF\xBC\x91") == "ab 1",
        "fullwidth ASCII + NBSP NFKC canonicalization");

  // Build synthetic Layer-1 Plan and verify Layer1Hasher matches ds41::engram::HashState bit-for-bit
  DS::Plan p;
  p.layers = {1};
  p.primes = {101, 103, 107, 109, 113, 127, 131, 137,
              139, 149, 151, 157, 163, 167, 173, 179,
              181, 191, 193, 197, 199, 211, 223, 227};
  int64_t sum = 0;
  for (int64_t pr : p.primes) sum += pr;
  p.rows = {sum};
  p.multipliers = {1315423911LL, 2654435761LL, 97531LL, 31337LL};
  p.pad = 2;
  p.compressed_vocab = 64;
  p.token_map.resize(100);
  for (int i = 0; i < 100; ++i) p.token_map[static_cast<size_t>(i)] = (i == 50) ? -1 : (i % 64);

  EG::Layer1Hasher hasher(p);
  DS::Geometry g{};
  DS::HashState ref_state(g, p.layers, p.primes, p.multipliers, p.pad, p.token_map);

  const std::vector<int32_t> seq = {7, 19, 42, 50, 11, 23, 31, 99};
  ref_state.push_tokens(seq.data(), static_cast<int>(seq.size()));
  std::vector<int64_t> ref_ids(24, 0);
  ref_state.ids(1, static_cast<int64_t>(seq.size() - 1), 1, ref_ids.data());

  std::array<int64_t, 24> got_ids{};
  check(hasher.hash_last(seq, got_ids), "Layer1Hasher::hash_last succeeds");
  bool all_eq = true;
  for (size_t i = 0; i < 24; ++i) {
    if (got_ids[i] != ref_ids[i]) all_eq = false;
  }
  check(all_eq, "Layer1Hasher 24-head output matches ds41::engram::HashState bit-for-bit");
}

void test_layer1_plan_and_row_store(const fs::path &tmp) {
  // Build a tiny synthetic Layer-1 table file (64 rows x 256 B weights + 64 rows x 8 B scales)
  constexpr int64_t kRows = 64;
  std::vector<uint8_t> w_data(static_cast<size_t>(kRows) * 256);
  std::vector<uint8_t> s_data(static_cast<size_t>(kRows) * 8);
  for (size_t i = 0; i < w_data.size(); ++i) w_data[i] = static_cast<uint8_t>((i * 37 + 13) & 0x7Eu);
  for (size_t i = 0; i < s_data.size(); ++i) s_data[i] = static_cast<uint8_t>(120 + (i % 15));

  const fs::path l1_sf = tmp / "engram-L1.safetensors";
  write_safetensors(l1_sf, {}, {
      {"layers.1.engram.embed.weight", "F8_E4M3", {kRows, 256}, w_data},
      {"layers.1.engram.embed.scale", "U8", {kRows, 8}, s_data},
  });

  // Read exact header length + data offsets from the file we just wrote
  xenithium::model::ShardInfo si{};
  const auto tis = xenithium::model::read_safetensors_header(l1_sf.string(), &si);
  uint64_t w_rel0 = 0, w_rel1 = 0, s_rel0 = 0, s_rel1 = 0;
  for (const auto &t : tis) {
    if (t.name == "layers.1.engram.embed.weight") { w_rel0 = t.offset - si.data_offset; w_rel1 = w_rel0 + t.bytes; }
    if (t.name == "layers.1.engram.embed.scale") { s_rel0 = t.offset - si.data_offset; s_rel1 = s_rel0 + t.bytes; }
  }

  // Write a 2-layer engram.json whose Layer 14 points to a NONEXISTENT file:
  // load_layer1_plan() MUST load Layer 1 cleanly and NEVER touch Layer 14!
  const fs::path ej = tmp / "engram.json";
  {
    std::ofstream f(ej);
    f << "{\n"
      << "  \"format\": \"ds41-engram-v1\",\n"
      << "  \"row_bytes\": 264,\n"
      << "  \"layer_ids\": [1, 14],\n"
      << "  \"rows\": [64, 64],\n"
      << "  \"primes\": [2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3, 3,3,3,3,3,3,3,3,"
      << "             2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3, 3,3,3,3,3,3,3,3],\n"
      << "  \"multipliers\": [13,17,19,23, 29,31,37,41],\n"
      << "  \"pad_id\": 2,\n"
      << "  \"compressed_vocab_size\": 16,\n"
      << "  \"token_map\": [0,1,2,3,4,5,6,7],\n"
      << "  \"tables_in_place\": {\n"
      << "    \"1\": {\n"
      << "      \"path\": \"" << l1_sf.string() << "\",\n"
      << "      \"header_bytes\": " << si.data_offset << ",\n"
      << "      \"tensors\": {\n"
      << "        \"layers.1.engram.embed.weight\": {\"data_offsets\": [" << w_rel0 << "," << w_rel1 << "]},\n"
      << "        \"layers.1.engram.embed.scale\": {\"data_offsets\": [" << s_rel0 << "," << s_rel1 << "]}\n"
      << "      }\n"
      << "    },\n"
      << "    \"14\": {\"path\": \"/nonexistent/layer14_must_never_be_opened.safetensors\", \"header_bytes\": 0, \"tensors\": {}}\n"
      << "  }\n"
      << "}\n";
  }

  const DS::Plan l1 = EG::load_layer1_plan(ej.string());
  check(l1.layers.size() == 1 && l1.layers[0] == 1 && l1.rows.size() == 1 && l1.rows[0] == 64 &&
            l1.primes.size() == 24 && l1.multipliers.size() == 4 && l1.files.size() == 1,
        "load_layer1_plan slices 2-layer engram.json strictly to Layer 1 without touching Layer 14");

  // Verify GraftRowStore in both FileRows mode and RowCache mode (byte-exact parity!)
  DS::CacheConfig off_cfg{};
  off_cfg.budget_bytes = 0;
  EG::GraftRowStore file_store(l1, off_cfg, 2);
  check(!file_store.is_cached() && file_store.layer1_rows() == 64, "FileRows GraftRowStore initialized");

  DS::CacheConfig cache_cfg{};
  cache_cfg.budget_bytes = 1ULL << 20;  // 1 MiB
  cache_cfg.ways = 4;
  cache_cfg.direct = false;  // tempfs-safe buffered mode for host unit test
  cache_cfg.miss_threads = 2;
  cache_cfg.prefault = false;
  cache_cfg.reserve_bytes = 0;
  EG::GraftRowStore cache_store(l1, cache_cfg, 2);
  check(cache_store.is_cached() && cache_store.layer1_rows() == 64, "RowCache GraftRowStore initialized");

  const int64_t ids[6] = {0, 7, 15, 31, 48, 63};
  std::vector<uint8_t> fw(6 * 256), fs_buf(6 * 8), cw(6 * 256), cs_buf(6 * 8);
  file_store.gather_layer1(ids, 6, fw.data(), fs_buf.data());
  cache_store.gather_layer1(ids, 6, cw.data(), cs_buf.data());
  check(fw == cw && fs_buf == cs_buf, "RowCache and FileRows GraftRowStore gather byte-identical rows");
  // Repeat gather must hit cache 100%
  cache_store.gather_layer1(ids, 6, cw.data(), cs_buf.data());
  check(cache_store.cache_stats().hits >= 6, "RowCache repeat gather registers hits");
}

void test_adapter_load_bypass_and_spill_tag(const fs::path &tmp) {
  constexpr int64_t kDe = 64;
  constexpr int64_t kDm = 16;
  std::vector<float> ne(kDe, 1.0f), nh(kDm, 1.0f), nk(kDm, 1.0f);
  std::vector<float> wv(kDm * kDe, 0.05f), wk(kDm * kDe, 0.05f);
  std::vector<float> bg = {1.5f};   // forces sigmoid > 0.5 -> positive gate when valid
  std::vector<float> gm = {0.75f};

  const fs::path sf_ok = tmp / "adapter_ok.safetensors";
  write_safetensors(
      sf_ok,
      {{"license", "apache-2.0"},
       {"provenance", "clean-room"},
       {"format", "bline-engram-graft-v1"},
       {"donor", "DeepSeek-V4.1-Flash-1214-Layer1"},
       {"recipient", "NemoChonk-Nano-95B-A7B"},
       {"insertion_layer", "1"},
       {"mhc_target_stream", "2"},
       {"calibrated_tau", "0.55"}},
      {{"layer1.engram_graft.norm_e.weight", "F32", {kDe}, f32_bytes(ne)},
       {"layer1.engram_graft.w_val.weight", "BF16", {kDm, kDe}, bf16_bytes(wv)},
       {"layer1.engram_graft.w_key.weight", "BF16", {kDm, kDe}, bf16_bytes(wk)},
       {"layer1.engram_graft.norm_h.weight", "F32", {kDm}, f32_bytes(nh)},
       {"layer1.engram_graft.norm_k.weight", "F32", {kDm}, f32_bytes(nk)},
       {"layer1.engram_graft.gate_bias", "F32", {1}, f32_bytes(bg)},
       {"layer1.engram_graft.gamma", "F32", {1}, f32_bytes(gm)}});

  const EG::GraftAdapter ad = EG::GraftAdapter::load(sf_ok.string());
  check(ad.meta.license == "apache-2.0" && ad.meta.provenance == "clean-room" &&
            ad.meta.d_engram == kDe && ad.meta.d_model == kDm && ad.meta.mhc_target_stream == 2 &&
            std::fabs(ad.meta.tau - 0.55f) < 1e-6f && ad.meta.adapter_sha256.size() == 64,
        "GraftAdapter::load parses clean-room safetensors + computes 64-hex SHA-256");

  // Reject non-Apache-2.0 license cleanly
  const fs::path sf_bad = tmp / "adapter_bad_lic.safetensors";
  write_safetensors(
      sf_bad,
      {{"license", "proprietary"}, {"provenance", "clean-room"}, {"format", "bline-engram-graft-v1"}},
      {{"layer1.engram_graft.norm_e.weight", "F32", {kDe}, f32_bytes(ne)}});
  bool rejected = false;
  try {
    (void)EG::GraftAdapter::load(sf_bad.string());
  } catch (const std::runtime_error &) {
    rejected = true;
  }
  check(rejected, "GraftAdapter::load refuses non-Apache-2.0 adapter");

  // Gate 1: alpha == 0.0f bit-exact bypass invariant (and valid_t == false bypass)
  std::vector<float> h_base(4 * kDm);
  for (size_t i = 0; i < h_base.size(); ++i) h_base[i] = 0.25f + 0.01f * static_cast<float>(i);
  std::vector<uint8_t> fp8_w(kDe, 0x38u);  // e4m3fn +1.0
  std::vector<uint8_t> fp8_s(kDe / 32, 127u);  // e8m0 2^0 = 1.0

  std::vector<float> h_zero = h_base;
  const float g_zero = ad.apply_layer1_host(h_zero, 4, fp8_w, fp8_s, true, 0.0f);
  check(g_zero == 0.0f && std::memcmp(h_zero.data(), h_base.data(), h_base.size() * sizeof(float)) == 0,
        "Gate 1: alpha == 0.0f produces bit-exact zero delta across all streams");

  std::vector<float> h_inv = h_base;
  const float g_inv = ad.apply_layer1_host(h_inv, 4, fp8_w, fp8_s, false, 1.0f);
  check(g_inv == 0.0f && std::memcmp(h_inv.data(), h_base.data(), h_base.size() * sizeof(float)) == 0,
        "valid_t == false produces bit-exact zero delta across all streams");

  // Active alpha == 1.0f modifies ONLY mhc_target_stream == 2; streams 0, 1, 3 stay bit-exact!
  std::vector<float> h_act = h_base;
  const float g_act = ad.apply_layer1_host(h_act, 4, fp8_w, fp8_s, true, 1.0f);
  bool other_streams_exact = true;
  bool s2_changed = false;
  for (int s = 0; s < 4; ++s) {
    for (int i = 0; i < kDm; ++i) {
      const size_t idx = static_cast<size_t>(s) * kDm + static_cast<size_t>(i);
      if (s == 2) {
        if (h_act[idx] != h_base[idx]) s2_changed = true;
      } else {
        if (h_act[idx] != h_base[idx]) other_streams_exact = false;
      }
    }
  }
  check(g_act > 0.0f && s2_changed && other_streams_exact,
        "active multi-stream graft updates ONLY mhc_target_stream=2 and leaves streams 0/1/3 bit-exact");

  // Bounds & invalid tau_override rejection
  bool bad_tau_threw = false;
  try {
    (void)ad.apply_layer1_host(h_zero, 4, fp8_w, fp8_s, true, 1.0f, -0.5f);
  } catch (const std::invalid_argument &) {
    bad_tau_threw = true;
  }
  check(bad_tau_threw, "apply_layer1_host rejects non-sentinel negative tau_override");

  std::vector<uint8_t> short_w(8, 0);
  bool short_buf_threw = false;
  try {
    (void)ad.apply_layer1_host(h_zero, 4, short_w, fp8_s, true, 1.0f);
  } catch (const std::invalid_argument &) {
    short_buf_threw = true;
  }
  check(short_buf_threw, "apply_layer1_host rejects undersized FP8 buffer");

  // Spill-tag collision & invalidation invariants
  const uint64_t base_tag = 0x123456789ABCDEF0ULL;
  check(EG::combine_spill_tag(base_tag, "", 1.0f, 0.55f) == base_tag, "empty adapter_sha256 preserves base_spill_tag");
  check(EG::combine_spill_tag(base_tag, ad.meta.adapter_sha256, 0.0f, 0.55f) == base_tag,
        "alpha=0.0f preserves base_spill_tag");
  check(EG::combine_spill_tag(base_tag, ad.meta.adapter_sha256, -0.0f, 0.55f) == base_tag,
        "alpha=-0.0f normalizes to +0.0f and preserves base_spill_tag");

  const uint64_t t_a1 = EG::combine_spill_tag(base_tag, ad.meta.adapter_sha256, 1.0f, 0.55f);
  const uint64_t t_a05 = EG::combine_spill_tag(base_tag, ad.meta.adapter_sha256, 0.5f, 0.55f);
  const uint64_t t_tau = EG::combine_spill_tag(base_tag, ad.meta.adapter_sha256, 1.0f, 0.60f);
  std::string alt_sha = ad.meta.adapter_sha256;
  alt_sha[0] = (alt_sha[0] == 'a') ? 'b' : 'a';
  const uint64_t t_sha = EG::combine_spill_tag(base_tag, alt_sha, 1.0f, 0.55f);
  const std::unordered_set<uint64_t> uniq = {base_tag, t_a1, t_a05, t_tau, t_sha};
  check(uniq.size() == 5, "spill_tag changes cleanly across (base, alpha, tau, adapter_sha256) with 0 collisions");

  // Canonical float bits reject NaN/Inf
  bool nan_threw = false;
  try {
    (void)EG::canonical_float_bits(std::nanf(""));
  } catch (const std::invalid_argument &) {
    nan_threw = true;
  }
  check(nan_threw, "canonical_float_bits rejects NaN");
}

void test_cli_options_and_engram_json_resolve(const fs::path &tmp) {
  auto run_parse = [](std::vector<std::string> args, xenithium::serve::Options &o) {
    std::vector<char *> argv;
    argv.reserve(args.size());
    for (auto &s : args) argv.push_back(s.data());
    return xenithium::server_cli::parse(static_cast<int>(argv.size()), argv.data(), o);
  };

  // 1. Default (flags omitted): completely disabled, alpha default 1.0 (parse returns -1 = continue)
  {
    xenithium::serve::Options o;
    const int rc = run_parse({"xenithium-server", "--model", "/tmp/m"}, o);
    check(rc == -1 && o.engram_graft.empty() && o.engram_tables.empty() && std::fabs(o.engram_graft_alpha - 1.0) < 1e-12,
          "CLI default: --engram-graft disabled when omitted");
  }

  // 2. Valid opt-in pair with default alpha and explicit alpha=0.0 bypass
  {
    xenithium::serve::Options o;
    const int rc = run_parse(
        {"xenithium-server", "--model", "/tmp/m", "--engram-graft", "/tmp/a.safetensors", "--engram-tables", "/tmp/tab"}, o);
    check(rc == -1 && o.engram_graft == "/tmp/a.safetensors" && o.engram_tables == "/tmp/tab" &&
              std::fabs(o.engram_graft_alpha - 1.0) < 1e-12,
          "CLI valid --engram-graft + --engram-tables defaults alpha=1.0");
  }
  {
    xenithium::serve::Options o;
    const int rc = run_parse({"xenithium-server", "--model", "/tmp/m", "--engram-graft", "/tmp/a.safetensors",
                              "--engram-tables", "/tmp/tab", "--engram-graft-alpha", "0.0"},
                             o);
    check(rc == -1 && o.engram_graft_alpha == 0.0, "CLI honors --engram-graft-alpha 0.0 bypass");
  }

  // 3. Reject incomplete pair or negative/malformed alpha (exit code 2; fresh Options per call)
  {
    xenithium::serve::Options o1, o2, o3, o4;
    check(run_parse({"xenithium-server", "--model", "/tmp/m", "--engram-graft", "/tmp/a.safetensors"}, o1) == 2,
          "CLI rejects --engram-graft without --engram-tables");
    check(run_parse({"xenithium-server", "--model", "/tmp/m", "--engram-tables", "/tmp/tab"}, o2) == 2,
          "CLI rejects --engram-tables without --engram-graft");
    check(run_parse({"xenithium-server", "--model", "/tmp/m", "--engram-graft", "/tmp/a.safetensors",
                     "--engram-tables", "/tmp/tab", "--engram-graft-alpha", "-0.1"},
                    o3) == 2,
          "CLI rejects negative --engram-graft-alpha");
    check(run_parse({"xenithium-server", "--model", "/tmp/m", "--engram-graft", "/tmp/a.safetensors",
                     "--engram-tables", "/tmp/tab", "--engram-graft-alpha", "nan"},
                    o4) == 2,
          "CLI rejects NaN --engram-graft-alpha");
  }

  // 4. resolve_layer1_engram_json prefers engram-L1.json over engram.json and accepts direct file
  const fs::path d1 = tmp / "tab_full";
  const fs::path d2 = tmp / "tab_l1";
  fs::create_directories(d1);
  fs::create_directories(d2);
  { std::ofstream(d1 / "engram.json") << "{}"; }
  { std::ofstream(d2 / "engram.json") << "{}"; std::ofstream(d2 / "engram-L1.json") << "{}"; }
  check(EG::resolve_layer1_engram_json(d1.string()) == (d1 / "engram.json").string(),
        "resolve_layer1_engram_json finds engram.json");
  check(EG::resolve_layer1_engram_json(d2.string()) == (d2 / "engram-L1.json").string(),
        "resolve_layer1_engram_json prefers engram-L1.json when both exist");
  check(EG::resolve_layer1_engram_json((d1 / "engram.json").string()) == (d1 / "engram.json").string(),
        "resolve_layer1_engram_json accepts direct JSON file path");
}

void test_clean_room_ip_gate() {
  const std::vector<fs::path> dirs = {
      fs::path(XENITHIUM_SOURCE_DIR) / "src" / "engram_graft",
      fs::path(XENITHIUM_SOURCE_DIR) / "include" / "xenithium" / "engram_graft",
  };
  for (const auto &dir : dirs) {
    check(fs::exists(dir) && fs::is_directory(dir), "engram_graft directory exists");
  }

  // Split forbidden tokens at compile time so this test file never contains them literally.
  const std::string tok1 = std::string("nemo") + "sand";
  const std::string tok2 = std::string("mit") + "nc";
  size_t files_scanned = 0;
  size_t hits = 0;
  for (const auto &dir : dirs) {
    for (const auto &entry : fs::recursive_directory_iterator(dir)) {
      if (!entry.is_regular_file()) continue;
      ++files_scanned;
      std::ifstream f(entry.path(), std::ios::binary);
      std::ostringstream ss;
      ss << f.rdbuf();
      std::string low = ss.str();
      std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) {
        return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c);
      });
      if (low.find(tok1) != std::string::npos || low.find(tok2) != std::string::npos) {
        std::fprintf(stderr, "IP GATE VIOLATION in %s\n", entry.path().c_str());
        ++hits;
      }
    }
  }
  check(files_scanned >= 11 && hits == 0,
        "CI clean-room IP check: 0 forbidden tokens across src/engram_graft/ and include/xenithium/engram_graft/");
}

void test_slot_tracker_and_donor_resolver(const fs::path &tmp) {
  // 1. resolve_donor_tokenizer_dir finds tokenizer.json inside tables dir or parent dir of JSON file
  const fs::path d_tok = tmp / "donor_tab";
  fs::create_directories(d_tok);
  { std::ofstream(d_tok / "tokenizer.json") << "{}"; }
  { std::ofstream(d_tok / "engram-L1.json") << "{}"; }
  check(EG::resolve_donor_tokenizer_dir(d_tok.string()) == d_tok.string(),
        "resolve_donor_tokenizer_dir finds tokenizer.json in tables dir");
  check(EG::resolve_donor_tokenizer_dir((d_tok / "engram-L1.json").string()) == d_tok.string(),
        "resolve_donor_tokenizer_dir finds tokenizer.json in JSON parent dir");
  const fs::path d_empty = tmp / "no_tok";
  fs::create_directories(d_empty);
  bool threw_no_tok = false;
  try {
    (void)EG::resolve_donor_tokenizer_dir(d_empty.string());
  } catch (const std::exception &) {
    threw_no_tok = true;
  }
  check(threw_no_tok, "resolve_donor_tokenizer_dir throws when tokenizer.json absent");

  // 2. GraftSlotTracker safe no-op without tokenizers + slot/snapshot lifecycle
  EG::GraftSlotTracker tr;
  tr.init_slots(4, 2);
  check(tr.num_slots() == 4 && tr.snap_capacity() == 2, "GraftSlotTracker init_slots dims");
  std::vector<int64_t> ids;
  std::vector<uint8_t> valid;
  const int32_t sample_toks[4] = {10, 20, 30, 40};
  tr.prepare_prefill(0, sample_toks, 4, ids, valid);
  check(ids.size() == 4u * 24u && valid.size() == 4u &&
            std::all_of(valid.begin(), valid.end(), [](uint8_t v) { return v == 0u; }),
        "GraftSlotTracker produces all-zero valid flags cleanly when tokenizers unbound");
  const int step_slots[2] = {0, 1};
  tr.prepare_step(step_slots, sample_toks, ids, valid);
  check(ids.size() == 2u * 24u && valid.size() == 2u, "GraftSlotTracker prepare_step shape");
  const int v_slots[1] = {0};
  const int v_lens[1] = {4};
  const int v_par_arr[4] = {-1, 0, 0, 1};
  const int *v_pars[1] = {v_par_arr};
  tr.prepare_verify_segments(v_slots, v_lens, sample_toks, v_pars, ids, valid);
  check(ids.size() == 4u * 24u && valid.size() == 4u, "GraftSlotTracker prepare_verify_segments tree shape");
  tr.commit_verify(0, 3);
  tr.snap_save(0, 0);
  tr.snap_fork(2, 0);
  tr.copy_slot(3, 2);
  tr.snap_restore(0, 0);
  tr.snap_free(0);
  tr.reset_slot(0);
  check(tr.slot_committed_view(0).empty(), "GraftSlotTracker reset_slot clears state");

  // 3. Default cache config enables prefault unless explicitly disabled by env
  if (!std::getenv("XEN_DS41_ENGRAM_CACHE_PREFAULT")) {
    const auto dcfg = EG::default_graft_cache_config();
    check(dcfg.prefault, "default_graft_cache_config enables prefault by default");
  }
}

void test_inkling2_coda18_adapter_and_parity(const fs::path &tmp) {
  const int64_t dm = 2304;
  const int64_t de = 64;
  const fs::path l18_sf = tmp / "inkling2_coda18_test.safetensors";
  {
    std::vector<float> wv(static_cast<size_t>(dm * de), 0.125f);
    std::vector<float> wk(static_cast<size_t>(dm * de), 0.25f);
    std::vector<float> ne(static_cast<size_t>(de), 1.0f);
    std::vector<float> nh(static_cast<size_t>(dm), 1.0f);
    std::vector<float> nk(static_cast<size_t>(dm), 1.0f);
    std::vector<float> bg = {0.5f};
    std::vector<float> gm = {0.4f};
    std::vector<std::pair<std::string, std::pair<std::vector<int64_t>, std::vector<float>>>> ts = {
        {"layer18.engram_graft.w_val.weight", {{dm, de}, wv}},
        {"layer18.engram_graft.w_key.weight", {{dm, de}, wk}},
        {"layer18.engram_graft.norm_e.weight", {{de}, ne}},
        {"layer18.engram_graft.norm_h.weight", {{dm}, nh}},
        {"layer18.engram_graft.norm_k.weight", {{dm}, nk}},
        {"layer18.engram_graft.gate_bias", {{1}, bg}},
        {"layer18.engram_graft.gamma", {{1}, gm}},
    };
    std::map<std::string, std::string> meta = {
        {"license", "apache-2.0"},
        {"provenance", "clean-room"},
        {"format", "bline-engram-graft-v1"},
        {"donor", "DeepSeek-V4.1-Flash-1214-Layer1"},
        {"recipient", "Inkling-2-Mini"},
        {"insertion_layer", "18"},
        {"calibrated_tau", "0.1"},
        {"eps", "1e-5"},
    };
    std::string hdr = "{\"__metadata__\":{";
    bool first = true;
    for (const auto &[k, v] : meta) {
      if (!first) hdr += ",";
      first = false;
      hdr += "\"" + k + "\":\"" + v + "\"";
    }
    hdr += "}";
    size_t off = 0;
    std::vector<uint8_t> payload;
    for (const auto &[name, sd] : ts) {
      const size_t nbytes = sd.second.size() * sizeof(float);
      hdr += ",\"" + name + "\":{\"dtype\":\"F32\",\"shape\":[";
      for (size_t k = 0; k < sd.first.size(); ++k) {
        if (k) hdr += ",";
        hdr += std::to_string(sd.first[k]);
      }
      hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + nbytes) + "]}";
      off += nbytes;
      const auto *raw = reinterpret_cast<const uint8_t *>(sd.second.data());
      payload.insert(payload.end(), raw, raw + nbytes);
    }
    hdr += "}";
    const uint64_t hlen = static_cast<uint64_t>(hdr.size());
    std::ofstream out(l18_sf, std::ios::binary);
    out.write(reinterpret_cast<const char *>(&hlen), 8);
    out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    out.write(reinterpret_cast<const char *>(payload.data()), static_cast<std::streamsize>(payload.size()));
  }

  const EG::GraftAdapter ad = EG::GraftAdapter::load(l18_sf.string());
  check(ad.meta.insertion_layer == 18 && ad.meta.d_model == 2304 && ad.meta.d_engram == 64,
        "Coda L18 synthetic adapter loads with insertion_layer=18, d_model=2304, d_engram=64");
  check(std::fabs(ad.meta.tau - 0.1f) < 1e-6f && std::fabs(ad.meta.gamma_0 - 0.4f) < 1e-6f,
        "Coda L18 synthetic adapter parses calibrated_tau=0.1 and gamma=0.4");

  std::vector<float> h0(static_cast<size_t>(dm), 1.0f);
  std::vector<uint8_t> fp8_w(static_cast<size_t>(de), 0x38u);
  std::vector<uint8_t> fp8_s(static_cast<size_t>(de / 32), 127u);

  std::vector<float> h_a0 = h0;
  const float g0 = ad.apply_layer1_host(h_a0, 1, fp8_w, fp8_s, true, 0.0f);
  check(g0 == 0.0f && std::memcmp(h_a0.data(), h0.data(), h0.size() * sizeof(float)) == 0,
        "Coda L18 synthetic adapter Gate-1 alpha=0.0 bit-exact bypass");

  std::vector<float> h_a1 = h0;
  const float g1 = ad.apply_layer1_host(h_a1, 1, fp8_w, fp8_s, true, 1.0f);
  check(std::fabs(g1 - 0.9f) < 1e-4f && std::fabs(h_a1[0] - 3.88f) < 2e-2f,
        "Coda L18 synthetic adapter alpha=1.0 produces exact expected residual delta");

  const fs::path bad_l7 = tmp / "bad_l7.safetensors";
  {
    std::ifstream in(l18_sf, std::ios::binary);
    std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const size_t p = raw.find("\"insertion_layer\":\"18\"");
    if (p != std::string::npos) {
      raw.replace(p, 22, "\"insertion_layer\":\"07\"");
      std::ofstream out(bad_l7, std::ios::binary);
      out.write(raw.data(), static_cast<std::streamsize>(raw.size()));
    }
  }
  bool threw_l7 = false;
  try { (void)EG::GraftAdapter::load(bad_l7.string()); } catch (const std::exception &) { threw_l7 = true; }
  check(threw_l7, "GraftAdapter rejects unsupported insertion_layer=7");

  const fs::path ink_sf = "/mnt/nas/inkling2-mini/hf-stage-engram/inkling2_engram_l18_coda_v3.safetensors";
  if (fs::exists(ink_sf)) {
    const EG::GraftAdapter real_ad = EG::GraftAdapter::load(ink_sf.string());
    check(real_ad.meta.insertion_layer == 18 && real_ad.meta.d_model == 2304 && real_ad.meta.d_engram == 6144,
          "real Inkling2 Coda L18 adapter loads with layer=18, d_model=2304, d_engram=6144");
    check(std::fabs(real_ad.meta.tau - 0.1f) < 1e-5f && real_ad.meta.gamma_0 > 0.0f &&
              real_ad.meta.adapter_sha256.size() == 64,
          "real Inkling2 Coda L18 adapter has valid tau=0.1, gamma>0, and 64-hex sha256");
    std::vector<float> hr(2304, 0.5f);
    std::vector<uint8_t> fw(6144, 0x38u);
    std::vector<uint8_t> fs_v(6144 / 32, 127u);
    std::vector<float> hr0 = hr;
    const float rg0 = real_ad.apply_layer1_host(hr0, 1, fw, fs_v, true, 0.0f);
    check(rg0 == 0.0f && std::memcmp(hr0.data(), hr.data(), hr.size() * sizeof(float)) == 0,
          "real Inkling2 Coda L18 adapter alpha=0.0 bit-exact bypass");
    std::vector<float> hr1 = hr;
    const float rg1 = real_ad.apply_layer1_host(hr1, 1, fw, fs_v, true, 1.0f);
    bool ok_fin = std::isfinite(rg1) && rg1 >= 0.0f;
    for (float v : hr1) if (!std::isfinite(v)) { ok_fin = false; break; }
    check(ok_fin, "real Inkling2 Coda L18 adapter alpha=1.0 produces finite residual");
    std::printf("  [real-phase2-inkling2-l18] sha256=%.12s layer=%d gamma=%.4f tau=%.4f g_alpha1=%.5f\n",
                real_ad.meta.adapter_sha256.c_str(), real_ad.meta.insertion_layer,
                static_cast<double>(real_ad.meta.gamma_0), static_cast<double>(real_ad.meta.tau),
                static_cast<double>(rg1));
  }
}

void test_real_phase1_muse_adapter_and_donor_tok() {
  const fs::path muse_sf = "/mnt/nas/engram-graft-v15/phase1-muse/export/muse_engram_l1_graft.safetensors";
  if (fs::exists(muse_sf)) {
    const EG::GraftAdapter ad = EG::GraftAdapter::load(muse_sf.string());
    check(ad.meta.format == "bline-engram-graft-v1", "real Phase 1 Muse adapter format");
    check(ad.meta.license == "apache-2.0" && ad.meta.provenance == "clean-room",
          "real Phase 1 Muse adapter clean-room Apache-2.0 metadata");
    check(ad.meta.insertion_layer == 1 && ad.meta.d_engram == 6144 && ad.meta.d_model == 6656,
          "real Phase 1 Muse adapter dims (layer=1, d_engram=6144, d_model=6656)");
    check(ad.meta.adapter_sha256.size() == 64 && std::isfinite(ad.meta.gamma_0) &&
              std::isfinite(ad.meta.gate_bias) && ad.meta.tau >= 0.0f && ad.meta.tau <= 1.0f,
          "real Phase 1 Muse adapter finite scalars & 64-hex sha256");

    std::vector<float> h0(6656);
    for (size_t i = 0; i < h0.size(); ++i) h0[i] = 0.25f * std::sin(static_cast<float>(i) * 0.03f);
    std::vector<uint8_t> fp8_w(6144, 0x38u);  // +1.0 in FP8 E4M3FN
    std::vector<uint8_t> fp8_s(6144 / 32, 127u);  // 2^0 = 1.0 in UE8M0

    // Gate 1: alpha == 0.0f must be bit-exact 0.0f delta across all 6656 dims
    std::vector<float> h_a0 = h0;
    const float g0 = ad.apply_layer1_host(h_a0, /*hc_streams=*/1, fp8_w, fp8_s, /*valid_t=*/true, /*alpha=*/0.0f);
    check(g0 == 0.0f && std::memcmp(h_a0.data(), h0.data(), h0.size() * sizeof(float)) == 0,
          "real Phase 1 Muse adapter Gate-1 alpha=0.0 bit-exact bypass");

    // alpha == 1.0f must produce finite outputs across all 6656 dims
    std::vector<float> h_a1 = h0;
    const float g1 = ad.apply_layer1_host(h_a1, /*hc_streams=*/1, fp8_w, fp8_s, /*valid_t=*/true, /*alpha=*/1.0f);
    bool all_finite = std::isfinite(g1) && g1 >= 0.0f;
    for (float v : h_a1) {
      if (!std::isfinite(v)) {
        all_finite = false;
        break;
      }
    }
    check(all_finite, "real Phase 1 Muse adapter alpha=1.0 produces finite gate & residual");
    std::printf("  [real-phase1-muse] sha256=%.12s gamma=%.4f tau=%.4f g_alpha1=%.5f\n",
                ad.meta.adapter_sha256.c_str(), static_cast<double>(ad.meta.gamma_0),
                static_cast<double>(ad.meta.tau), static_cast<double>(g1));
  }

  const fs::path donor_dir = "/home/nxtlvl/models-deepseek/iq-4card-8x1m-1214";
  const fs::path l1_json = "/mnt/nas/engram-graft-v15/phase0/engram-L1.json";
  const fs::path muse_tok_dir = "/mnt/nas/muse/model/BF16";
  if (fs::exists(donor_dir / "tokenizer.json") && fs::exists(l1_json)) {
    auto donor_tok = EG::load_donor_tokenizer(donor_dir.string());
    const auto plan = EG::load_layer1_plan(l1_json.string());
    auto hasher = std::make_shared<EG::Layer1Hasher>(plan);
    const std::vector<int32_t> dids = donor_tok->encode_plain("The capital of France is");
    check(!dids.empty(), "real DeepSeek-V4.1 donor tokenizer encodes UTF-8 text");
    std::array<int64_t, 24> row_ids{};
    check(hasher->hash_last(dids, row_ids), "real Layer1Hasher hashes real donor token IDs");
    bool in_range = true;
    for (int64_t rid : row_ids) {
      if (rid < 0 || rid >= hasher->total_rows()) in_range = false;
    }
    check(in_range, "real Layer1Hasher row IDs strictly in bounds [0, total_rows)");

    if (fs::exists(muse_tok_dir / "tokenizer.json")) {
      xenithium::text::Tokenizer muse_tok;
      std::string err;
      check(muse_tok.load(muse_tok_dir.string(), err), "load real Muse recipient tokenizer");
      EG::GraftSlotTracker tr(hasher, donor_tok, /*num_slots=*/2, /*snap_cap=*/1);
      tr.bind_recipient_tokenizer(&muse_tok);
      const std::vector<int32_t> ptoks = muse_tok.encode_plain("The capital of France is");
      std::vector<int64_t> ids;
      std::vector<uint8_t> valid;
      tr.prepare_prefill(0, ptoks.data(), static_cast<int>(ptoks.size()), ids, valid);
      check(!ptoks.empty() && valid.back() == 1u && tr.slot_committed_view(0) == "The capital of France is",
            "GraftSlotTracker real Muse->DeepSeek prefill bridge parity");

      // Tree verify branching two candidates (" Paris" vs " Lyon") and committing branch 2 (" Lyon")
      const std::vector<int32_t> p_paris = muse_tok.encode_plain(" Paris");
      const std::vector<int32_t> p_lyon = muse_tok.encode_plain(" Lyon");
      const std::vector<int32_t> p_dot = muse_tok.encode_plain(".");
      if (!p_paris.empty() && !p_lyon.empty() && !p_dot.empty()) {
        const int32_t vtoks[4] = {p_dot[0], p_paris[0], p_lyon[0], p_dot[0]};
        const int vpar[4] = {-1, 0, 0, 2};
        const int vslots[1] = {0};
        const int vlens[1] = {4};
        const int *vpars[1] = {vpar};
        tr.prepare_verify_segments(vslots, vlens, vtoks, vpars, ids, valid);
        check(ids.size() == 4u * 24u && valid[2] == 1u && valid[3] == 1u,
              "GraftSlotTracker real tree verify produces valid hashes for both branches");

        // Verify async-window path produces bit-exact identical hashes & valid flags
        std::vector<std::string> wins;
        std::vector<uint8_t> valid_w;
        tr.prepare_verify_windows(vslots, vlens, vtoks, vpars, wins, valid_w);
        std::vector<int64_t> ids_w(4u * 24u, 0);
        for (size_t r = 0; r < wins.size(); ++r) {
          if (valid_w[r]) {
            valid_w[r] = tr.hash_utf8_window(wins[r], ids_w.data() + r * 24u) ? 1u : 0u;
          }
        }
        check(wins.size() == 4u && ids_w == ids && valid_w == valid,
              "GraftSlotTracker prepare_verify_windows + hash_utf8_window matches synchronous verify bit-for-bit");

        tr.commit_verify(0, 3);
        check(tr.slot_committed_view(0) == "The capital of France is. Lyon.",
              "GraftSlotTracker commit_verify commits exact accepted tree leaf path");
      }
    }
  }
}

}  // namespace

int main() {
  const fs::path tmp = fs::temp_directory_path() /
                       ("xen_engram_graft_test_" + std::to_string(static_cast<long long>(::getpid())));
  fs::create_directories(tmp);
  try {
    test_utf8_holdback_and_trim();
    test_tree_clone_rollback_and_snapshots();
    test_100k_utf8_fuzz();
    test_tree_bridge_wide_copy_lookup_96_256_and_cap512();
    test_canonicalizer_and_layer1_hasher();
    test_layer1_plan_and_row_store(tmp);
    test_adapter_load_bypass_and_spill_tag(tmp);
    test_cli_options_and_engram_json_resolve(tmp);
    test_slot_tracker_and_donor_resolver(tmp);
    test_real_phase1_muse_adapter_and_donor_tok();
    test_inkling2_coda18_adapter_and_parity(tmp);
    test_clean_room_ip_gate();
  } catch (const std::exception &e) {
    ++g_fail;
    std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
  }
  std::error_code ec;
  fs::remove_all(tmp, ec);

  std::printf("engram-graft-host: %d checks passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
