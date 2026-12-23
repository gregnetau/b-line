// SPDX-License-Identifier: Apache-2.0
// B-Line v1.5 Clean-Room Cross-Model Engram Grafting — Deterministic Causal UTF-8 Suffix Bridge.
//
// Translates arbitrary recipient token byte streams into valid UTF-8 left-context suffix windows
// for Layer-1 donor Engram lookup without ever emitting U+FFFD on split multi-byte codepoints:
//   * Explicit incomplete-codepoint holdback (`pending`, 0..3 B) sets `valid_commit = false` (g_t = 0)
//     until the completing UTF-8 continuation byte arrives.
//   * Sliding committed UTF-8 window capped at `max_window_bytes` (default 256 B, >= 64 B), trimmed
//     strictly on a UTF-8 codepoint boundary.
//   * Tree-aware `clone()` / `rollback()` / `TreeBridgeBatch` supporting speculative verify trees
//     where candidate node `r` inherits suffix state from exact `parent[r]`.
//   * Compact binary snapshot serialization for prefix-cache (`snap_fork`) and `--kv-spill-dir` headers.
//   * Exact DeepSeek-V4.1 Layer-1 24-head N-gram hashing via `xenithium::arch::deepseek41::ref::engram_hash_ids`.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "arch/ds41/engram_rows.hpp"

namespace xenithium::engram_graft {

// RFC 3629 helpers (strict validation: rejects overlongs, UTF-16 surrogates U+D800..U+DFFF, >U+10FFFF).
int utf8_expected_len(uint8_t lead) noexcept;
bool utf8_valid_continuation(std::span<const uint8_t> pending, uint8_t byte) noexcept;
bool utf8_is_valid_strict(std::string_view s) noexcept;

// ASCII / Latin-1 / compatibility NFKC-aligned lowercase normalizer used for standalone parity tests
// and canonical byte inspection (matches ds41 token_map ASCII/whitespace normalization semantics).
std::string canonicalize_nfkc_lower_ascii(std::string_view input);

struct BridgeStepResult {
  bool valid_commit = false;
  std::string window;  // populated iff valid_commit == true; guaranteed strict UTF-8 with zero U+FFFD
  uint64_t total_committed_bytes = 0;
};

class CausalUtf8Bridge {
 public:
  static constexpr size_t kMinWindowBytes = 64;
  static constexpr size_t kDefaultWindowBytes = 256;
  static constexpr uint32_t kSnapshotMagic = 0x47455542u;  // "BUEG"
  static constexpr uint16_t kSnapshotVersion = 1;

  explicit CausalUtf8Bridge(size_t max_window_bytes = kDefaultWindowBytes);

  CausalUtf8Bridge clone() const { return *this; }
  void reset() noexcept;

  // Feed one recipient token's raw bytes.
  // Returns valid_commit == true iff:
  //   1. token_bytes is non-empty and <= max_window_bytes_,
  //   2. zero invalid UTF-8 bytes occurred during this token,
  //   3. pending_ is empty after processing (ends strictly on a complete UTF-8 codepoint boundary),
  //   4. at least 1 complete UTF-8 codepoint was committed during this step.
  BridgeStepResult step(std::span<const uint8_t> token_bytes);
  BridgeStepResult step(std::string_view token_bytes) {
    return step(std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(token_bytes.data()), token_bytes.size()));
  }

  // State inspection.
  size_t max_window_bytes() const noexcept { return max_window_bytes_; }
  size_t pending_size() const noexcept { return pending_.size(); }
  size_t committed_size() const noexcept { return committed_.size(); }
  uint64_t total_committed_bytes() const noexcept { return total_committed_bytes_; }
  std::string_view committed_view() const noexcept {
    return std::string_view(reinterpret_cast<const char *>(committed_.data()), committed_.size());
  }
  std::span<const uint8_t> pending_view() const noexcept { return pending_; }

  // Rollback to an earlier cloned checkpoint.
  void rollback(const CausalUtf8Bridge &checkpoint) { *this = checkpoint; }

  // Snapshot persistence for snap_fork prefix cache & --kv-spill-dir headers.
  // `tail_cap_bytes`: if > 0, caps serialized committed suffix on a valid UTF-8 boundary
  // (e.g., 52 B -> total serialized record <= 72 B for compact metadata headers).
  std::vector<uint8_t> serialize_snapshot(size_t tail_cap_bytes = 0) const;
  static CausalUtf8Bridge deserialize_snapshot(std::span<const uint8_t> data);

 private:
  void trim_committed_window();

  size_t max_window_bytes_ = kDefaultWindowBytes;
  std::vector<uint8_t> committed_;
  std::vector<uint8_t> pending_;
  uint64_t total_committed_bytes_ = 0;
};

// Tree-aware speculative verification batch for rows = 1..512 (chain, wide tree, copy-lookup, or multi-slot).
// Each node `r` clones its suffix state from exact `parents[r]` (-1 = base slot state, else 0 <= parent < r).
struct TreeBridgeBatch {
  static constexpr size_t kMaxRows = 512u;

  std::vector<CausalUtf8Bridge> node_states;
  std::vector<BridgeStepResult> results;

  // Evaluate `token_bytes_per_row` against `base_state` using exact tree parent links.
  static TreeBridgeBatch evaluate(const CausalUtf8Bridge &base_state,
                                  std::span<const std::string_view> token_bytes_per_row,
                                  std::span<const int32_t> parents);

  // Commit ONLY the accepted leaf node into `slot_state` (no-op if accepted_node < 0).
  void commit_leaf(CausalUtf8Bridge &slot_state, int32_t accepted_node) const;
};

// Exact Layer-1 24-head DeepSeek-V4.1 N-gram hasher wrapping ds41::engram::Plan + ref::engram_hash_ids.
class Layer1Hasher {
 public:
  static constexpr int kNgram = 4;
  static constexpr int kHeads = 8;
  static constexpr int kHashCols = (kNgram - 1) * kHeads;  // 24

  explicit Layer1Hasher(const ds41::engram::Plan &layer1_plan);

  // Compute exact 24 Layer-1 Engram row IDs for the final token of `donor_token_ids`.
  // Returns false (and zeros `out_ids`) if `donor_token_ids` is empty.
  bool hash_last(std::span<const int32_t> donor_token_ids, std::array<int64_t, kHashCols> &out_ids) const;

  int64_t total_rows() const noexcept { return total_rows_; }
  int64_t pad_id() const noexcept { return pad_; }
  size_t token_map_size() const noexcept { return token_map_.size(); }

 private:
  std::vector<std::vector<int64_t>> primes_;  // [3][8]
  std::vector<int64_t> offsets_;              // [24]
  std::array<int64_t, kNgram> mult_{};
  int64_t pad_ = 2;
  int64_t total_rows_ = 0;
  std::vector<int64_t> token_map_;
};

}  // namespace xenithium::engram_graft
