// SPDX-License-Identifier: Apache-2.0
// B-Line v1.5 Clean-Room Cross-Model Engram Grafting — Slot, Tree & Snapshot Bridge Tracker.
//
// Maintains deterministic per-slot `CausalUtf8Bridge` states across prefill, decode, speculative
// chain/tree verify, accept/rollback, prefix snapshots (`snap_save`/`snap_restore`/`snap_fork`),
// and slot resets, and translates recipient token IDs into Layer-1 24-head Engram row IDs via
// B-Line's native Apache-2.0 `xenithium::text::Tokenizer`.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "engram_graft/utf8_bridge.hpp"
#include "xenithium/text/tokenizer.hpp"

namespace xenithium::engram_graft {

// Resolve the donor tokenizer directory for `--engram-tables`.
// Checks:
//   1. `XEN_ENGRAM_DONOR_TOKENIZER` env var (directory or path to `tokenizer.json`)
//   2. `tables_path` (directory containing `tokenizer.json` or `tokenizer-compat/tokenizer.json`)
//   3. Parent directory if `tables_path` points directly to `engram-L1.json` / `engram.json`
// Throws std::runtime_error with an actionable message if no donor `tokenizer.json` is found.
std::string resolve_donor_tokenizer_dir(const std::string &tables_path);

// Load a donor `text::Tokenizer` from `donor_tok_dir` (throws std::runtime_error on failure).
std::shared_ptr<text::Tokenizer> load_donor_tokenizer(const std::string &donor_tok_dir);

class GraftSlotTracker {
 public:
  GraftSlotTracker() = default;
  GraftSlotTracker(std::shared_ptr<Layer1Hasher> hasher,
                   std::shared_ptr<text::Tokenizer> donor_tok,
                   int num_slots = 1,
                   int snap_capacity = 0);

  void configure(std::shared_ptr<Layer1Hasher> hasher,
                 std::shared_ptr<text::Tokenizer> donor_tok);

  // Resize slot & snapshot bridge tables (preserves existing slot count if called again with same dims).
  void init_slots(int num_slots, int snap_capacity);

  // Bind recipient tokenizer (non-owning; lifetime is Server/Backend lifetime, set in Backend::start).
  void bind_recipient_tokenizer(const text::Tokenizer *recip_tok) noexcept { recip_tok_ = recip_tok; }
  bool has_recipient_tokenizer() const noexcept { return recip_tok_ != nullptr; }
  bool has_donor_tokenizer() const noexcept { return donor_tok_ != nullptr; }

  int num_slots() const noexcept { return static_cast<int>(slot_bridges_.size()); }
  int snap_capacity() const noexcept { return static_cast<int>(snap_bridges_.size()); }

  // Slot & prefix-snapshot lifecycle hooks.
  void reset_slot(int slot);
  void copy_slot(int dst_slot, int src_slot);
  void snap_save(int slot, int snap_id);
  void snap_restore(int slot, int snap_id);
  void snap_fork(int dst_slot, int snap_id);
  void snap_free(int snap_id);

  // Advance slot's bridge sequentially across `tokens[0..n-1]` (prefill chunk) and fill
  // `out_ids` (`n * 24` Layer-1 row IDs) + `out_valid` (`n` flags, 0 or 1).
  // When `skip_hash == true` (e.g. `alpha == 0.0f` bypass), still advances causal UTF-8 state
  // so dynamic `set_alpha` stays exact, while skipping donor BPE tokenization & hashing.
  void prepare_prefill(int slot,
                       const int32_t *tokens,
                       int n,
                       std::vector<int64_t> &out_ids,
                       std::vector<uint8_t> &out_valid,
                       bool skip_hash = false);

  // Advance each active slot by one decode token and fill `out_ids` (`N * 24`) + `out_valid` (`N`).
  void prepare_step(std::span<const int> slots,
                    const int32_t *tokens,
                    std::vector<int64_t> &out_ids,
                    std::vector<uint8_t> &out_valid,
                    bool skip_hash = false);

  // Evaluate speculative verify segments (chain when `seg_parents[s] == nullptr`, else exact tree
  // parent array with `parent[0] == -1`), stash per-slot `TreeBridgeBatch` until `commit_verify`,
  // and fill `out_ids` (`total_rows * 24`) + `out_valid` (`total_rows`).
  void prepare_verify_segments(std::span<const int> seg_slots,
                               std::span<const int> seg_lens,
                               const int32_t *all_tokens,
                               std::span<const int *const> seg_parents,
                               std::vector<int64_t> &out_ids,
                               std::vector<uint8_t> &out_valid,
                               bool skip_hash = false);

  // Fast main-thread window-only variants for async Layer-0 overlap: advance causal UTF-8 bridge
  // states on the caller thread (~10 us) and emit committed UTF-8 windows so the background worker
  // runs `donor_tok_->encode_plain` + `hash_last` + `RowCache::gather_layer1` in parallel with GPU Layer 0.
  void prepare_step_windows(std::span<const int> slots,
                            const int32_t *tokens,
                            std::vector<std::string> &out_windows,
                            std::vector<uint8_t> &out_valid);

  void prepare_verify_windows(std::span<const int> seg_slots,
                              std::span<const int> seg_lens,
                              const int32_t *all_tokens,
                              std::span<const int *const> seg_parents,
                              std::vector<std::string> &out_windows,
                              std::vector<uint8_t> &out_valid);

  // Thread-safe helper (reads immutable `donor_tok_` and `hasher_`) used by the background worker
  // to tokenize and hash a committed UTF-8 window into 24 Layer-1 Engram row IDs.
  bool hash_utf8_window(std::string_view window, int64_t *dst_ids24) const;

  // Commit ONLY the accepted leaf node (`accepted_node = path ? path[n-1] : n-1`) into `slot`'s bridge
  // and clear its pending verify batch. Safe no-op if no pending batch or `accepted_node < 0`.
  void commit_verify(int slot, int32_t accepted_node);

  // Inspect committed suffix for testing/debugging.
  std::string_view slot_committed_view(int slot) const;

 private:
  void extract_piece(int32_t token_id, std::string &piece) const;
  void hash_window(const BridgeStepResult &res, int64_t *dst_ids24, uint8_t &dst_valid) const;

  std::shared_ptr<Layer1Hasher> hasher_;
  std::shared_ptr<text::Tokenizer> donor_tok_;
  const text::Tokenizer *recip_tok_ = nullptr;
  std::vector<CausalUtf8Bridge> slot_bridges_;
  std::vector<CausalUtf8Bridge> snap_bridges_;
  std::vector<TreeBridgeBatch> pending_batches_;
  std::vector<uint8_t> has_pending_;
};

}  // namespace xenithium::engram_graft
