// SPDX-License-Identifier: Apache-2.0
// B-Line v1.5 Clean-Room Cross-Model Engram Grafting — Slot, Tree & Snapshot Bridge Tracker.
#include "engram_graft/slot_tracker.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace xenithium::engram_graft {

namespace {

namespace fs = std::filesystem;

bool dir_has_tokenizer_json(const fs::path &dir) {
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return false;
  return fs::is_regular_file(dir / "tokenizer.json", ec) ||
         fs::is_regular_file(dir / "tokenizer-compat" / "tokenizer.json", ec);
}

}  // namespace

std::string resolve_donor_tokenizer_dir(const std::string &tables_path) {
  std::error_code ec;
  if (const char *env = std::getenv("XEN_ENGRAM_DONOR_TOKENIZER"); env && *env) {
    fs::path ep(env);
    if (fs::is_regular_file(ep, ec)) ep = ep.parent_path();
    if (dir_has_tokenizer_json(ep)) return ep.string();
    throw std::runtime_error("engram_graft: XEN_ENGRAM_DONOR_TOKENIZER='" + std::string(env) +
                             "' does not contain tokenizer.json");
  }
  if (!tables_path.empty()) {
    fs::path tp(tables_path);
    if (fs::is_regular_file(tp, ec)) tp = tp.parent_path();
    if (dir_has_tokenizer_json(tp)) return tp.string();
  }
  throw std::runtime_error(
      "engram_graft: donor tokenizer.json not found in --engram-tables '" + tables_path +
      "' (place donor tokenizer.json in --engram-tables DIR or set XEN_ENGRAM_DONOR_TOKENIZER=DIR)");
}

std::shared_ptr<text::Tokenizer> load_donor_tokenizer(const std::string &donor_tok_dir) {
  auto tok = std::make_shared<text::Tokenizer>();
  std::string err;
  if (!tok->load(donor_tok_dir, err))
    throw std::runtime_error("engram_graft: failed to load donor tokenizer from '" + donor_tok_dir + "': " + err);
  return tok;
}

GraftSlotTracker::GraftSlotTracker(std::shared_ptr<Layer1Hasher> hasher,
                                   std::shared_ptr<text::Tokenizer> donor_tok,
                                   int num_slots,
                                   int snap_capacity)
    : hasher_(std::move(hasher)), donor_tok_(std::move(donor_tok)) {
  init_slots(num_slots, snap_capacity);
}

void GraftSlotTracker::configure(std::shared_ptr<Layer1Hasher> hasher,
                                 std::shared_ptr<text::Tokenizer> donor_tok) {
  hasher_ = std::move(hasher);
  donor_tok_ = std::move(donor_tok);
}

void GraftSlotTracker::init_slots(int num_slots, int snap_capacity) {
  if (num_slots < 1) num_slots = 1;
  if (snap_capacity < 0) snap_capacity = 0;
  slot_bridges_.assign(static_cast<size_t>(num_slots), CausalUtf8Bridge{});
  pending_batches_.assign(static_cast<size_t>(num_slots), TreeBridgeBatch{});
  has_pending_.assign(static_cast<size_t>(num_slots), 0u);
  snap_bridges_.assign(static_cast<size_t>(snap_capacity), CausalUtf8Bridge{});
}

void GraftSlotTracker::reset_slot(int slot) {
  if (slot < 0 || slot >= static_cast<int>(slot_bridges_.size())) return;
  const size_t s = static_cast<size_t>(slot);
  slot_bridges_[s].reset();
  pending_batches_[s] = TreeBridgeBatch{};
  has_pending_[s] = 0u;
}

void GraftSlotTracker::copy_slot(int dst_slot, int src_slot) {
  if (dst_slot < 0 || dst_slot >= static_cast<int>(slot_bridges_.size())) return;
  if (src_slot < 0 || src_slot >= static_cast<int>(slot_bridges_.size())) return;
  if (dst_slot == src_slot) return;
  const size_t d = static_cast<size_t>(dst_slot);
  slot_bridges_[d] = slot_bridges_[static_cast<size_t>(src_slot)].clone();
  pending_batches_[d] = TreeBridgeBatch{};
  has_pending_[d] = 0u;
}

void GraftSlotTracker::snap_save(int slot, int snap_id) {
  if (slot < 0 || slot >= static_cast<int>(slot_bridges_.size())) return;
  if (snap_id < 0 || snap_id >= static_cast<int>(snap_bridges_.size())) return;
  snap_bridges_[static_cast<size_t>(snap_id)] = slot_bridges_[static_cast<size_t>(slot)].clone();
}

void GraftSlotTracker::snap_restore(int slot, int snap_id) {
  if (slot < 0 || slot >= static_cast<int>(slot_bridges_.size())) return;
  if (snap_id < 0 || snap_id >= static_cast<int>(snap_bridges_.size())) return;
  const size_t s = static_cast<size_t>(slot);
  slot_bridges_[s] = snap_bridges_[static_cast<size_t>(snap_id)].clone();
  pending_batches_[s] = TreeBridgeBatch{};
  has_pending_[s] = 0u;
}

void GraftSlotTracker::snap_fork(int dst_slot, int snap_id) {
  snap_restore(dst_slot, snap_id);
}

void GraftSlotTracker::snap_free(int snap_id) {
  if (snap_id < 0 || snap_id >= static_cast<int>(snap_bridges_.size())) return;
  snap_bridges_[static_cast<size_t>(snap_id)].reset();
}

void GraftSlotTracker::extract_piece(int32_t token_id, std::string &piece) const {
  piece.clear();
  if (!recip_tok_) return;
  if (token_id < 0 || token_id >= recip_tok_->vocab_size()) return;
  if (recip_tok_->is_special(token_id)) return;
  recip_tok_->decode_piece(token_id, piece, /*skip_special=*/true);
}

void GraftSlotTracker::hash_window(const BridgeStepResult &res, int64_t *dst_ids24, uint8_t &dst_valid) const {
  std::fill(dst_ids24, dst_ids24 + Layer1Hasher::kHashCols, 0);
  dst_valid = 0u;
  if (!res.valid_commit || !donor_tok_ || !hasher_) return;
  const std::vector<int32_t> donor_ids = donor_tok_->encode_plain(res.window);
  if (donor_ids.empty()) return;
  std::array<int64_t, Layer1Hasher::kHashCols> hids{};
  if (!hasher_->hash_last(donor_ids, hids)) return;
  std::copy(hids.begin(), hids.end(), dst_ids24);
  dst_valid = 1u;
}

void GraftSlotTracker::prepare_prefill(int slot,
                                       const int32_t *tokens,
                                       int n,
                                       std::vector<int64_t> &out_ids,
                                       std::vector<uint8_t> &out_valid,
                                       bool skip_hash) {
  if (n <= 0) {
    out_ids.clear();
    out_valid.clear();
    return;
  }
  const size_t rn = static_cast<size_t>(n);
  out_ids.assign(skip_hash ? 0u : rn * static_cast<size_t>(Layer1Hasher::kHashCols), 0);
  out_valid.assign(rn, 0u);
  if (!tokens || slot < 0 || slot >= static_cast<int>(slot_bridges_.size())) return;

  const size_t s = static_cast<size_t>(slot);
  has_pending_[s] = 0u;
  auto &bridge = slot_bridges_[s];
  std::string piece;
  piece.reserve(64);
  for (int i = 0; i < n; ++i) {
    extract_piece(tokens[i], piece);
    const BridgeStepResult r = bridge.step(piece);
    if (!skip_hash) {
      hash_window(r, out_ids.data() + static_cast<size_t>(i) * static_cast<size_t>(Layer1Hasher::kHashCols),
                  out_valid[static_cast<size_t>(i)]);
    }
  }
}

void GraftSlotTracker::prepare_step(std::span<const int> slots,
                                    const int32_t *tokens,
                                    std::vector<int64_t> &out_ids,
                                    std::vector<uint8_t> &out_valid,
                                    bool skip_hash) {
  const size_t n = slots.size();
  out_ids.assign(skip_hash ? 0u : n * static_cast<size_t>(Layer1Hasher::kHashCols), 0);
  out_valid.assign(n, 0u);
  if (!tokens || n == 0) return;

  std::string piece;
  piece.reserve(64);
  for (size_t i = 0; i < n; ++i) {
    const int slot = slots[i];
    if (slot < 0 || slot >= static_cast<int>(slot_bridges_.size())) continue;
    const size_t s = static_cast<size_t>(slot);
    has_pending_[s] = 0u;
    extract_piece(tokens[i], piece);
    const BridgeStepResult r = slot_bridges_[s].step(piece);
    if (!skip_hash) {
      hash_window(r, out_ids.data() + i * static_cast<size_t>(Layer1Hasher::kHashCols), out_valid[i]);
    }
  }
}

void GraftSlotTracker::prepare_verify_segments(std::span<const int> seg_slots,
                                               std::span<const int> seg_lens,
                                               const int32_t *all_tokens,
                                               std::span<const int *const> seg_parents,
                                               std::vector<int64_t> &out_ids,
                                               std::vector<uint8_t> &out_valid,
                                               bool skip_hash) {
  const size_t n_segs = seg_slots.size();
  if (n_segs != seg_lens.size() || n_segs != seg_parents.size())
    throw std::invalid_argument("engram_graft: prepare_verify_segments size mismatch");

  size_t total_rows = 0;
  for (int len : seg_lens) {
    if (len < 0) throw std::invalid_argument("engram_graft: negative verify segment length");
    total_rows += static_cast<size_t>(len);
  }
  out_ids.assign(skip_hash ? 0u : total_rows * static_cast<size_t>(Layer1Hasher::kHashCols), 0);
  out_valid.assign(total_rows, 0u);
  if (!all_tokens || total_rows == 0) return;

  size_t row_off = 0;
  for (size_t k = 0; k < n_segs; ++k) {
    const int slot = seg_slots[k];
    const int len = seg_lens[k];
    if (len <= 0) continue;
    if (slot < 0 || slot >= static_cast<int>(slot_bridges_.size())) {
      row_off += static_cast<size_t>(len);
      continue;
    }

    std::vector<std::string> owned_pieces(static_cast<size_t>(len));
    std::vector<std::string_view> piece_views(static_cast<size_t>(len));
    std::vector<int32_t> parents_v(static_cast<size_t>(len));
    const int *pptr = seg_parents[k];
    for (int j = 0; j < len; ++j) {
      extract_piece(all_tokens[row_off + static_cast<size_t>(j)], owned_pieces[static_cast<size_t>(j)]);
      piece_views[static_cast<size_t>(j)] = owned_pieces[static_cast<size_t>(j)];
      if (pptr) {
        parents_v[static_cast<size_t>(j)] = (j == 0) ? -1 : static_cast<int32_t>(pptr[j]);
      } else {
        parents_v[static_cast<size_t>(j)] = (j == 0) ? -1 : static_cast<int32_t>(j - 1);
      }
    }

    const size_t s = static_cast<size_t>(slot);
    TreeBridgeBatch batch = TreeBridgeBatch::evaluate(slot_bridges_[s], piece_views, parents_v);
    if (!skip_hash) {
      for (int j = 0; j < len; ++j) {
        const size_t global_r = row_off + static_cast<size_t>(j);
        hash_window(batch.results[static_cast<size_t>(j)],
                    out_ids.data() + global_r * static_cast<size_t>(Layer1Hasher::kHashCols),
                    out_valid[global_r]);
      }
    }
    pending_batches_[s] = std::move(batch);
    has_pending_[s] = 1u;
    row_off += static_cast<size_t>(len);
  }
}

void GraftSlotTracker::prepare_step_windows(std::span<const int> slots,
                                            const int32_t *tokens,
                                            std::vector<std::string> &out_windows,
                                            std::vector<uint8_t> &out_valid) {
  const size_t n = slots.size();
  out_windows.resize(n);
  out_valid.assign(n, 0u);
  for (auto &w : out_windows) w.clear();
  if (!tokens || n == 0) return;

  std::string piece;
  piece.reserve(64);
  for (size_t i = 0; i < n; ++i) {
    const int slot = slots[i];
    if (slot < 0 || slot >= static_cast<int>(slot_bridges_.size())) continue;
    const size_t s = static_cast<size_t>(slot);
    has_pending_[s] = 0u;
    extract_piece(tokens[i], piece);
    BridgeStepResult r = slot_bridges_[s].step(piece);
    if (r.valid_commit) {
      out_windows[i] = std::move(r.window);
      out_valid[i] = 1u;
    }
  }
}

void GraftSlotTracker::prepare_verify_windows(std::span<const int> seg_slots,
                                              std::span<const int> seg_lens,
                                              const int32_t *all_tokens,
                                              std::span<const int *const> seg_parents,
                                              std::vector<std::string> &out_windows,
                                              std::vector<uint8_t> &out_valid) {
  const size_t n_segs = seg_slots.size();
  if (n_segs != seg_lens.size() || n_segs != seg_parents.size())
    throw std::invalid_argument("engram_graft: prepare_verify_windows size mismatch");

  size_t total_rows = 0;
  for (int len : seg_lens) {
    if (len < 0) throw std::invalid_argument("engram_graft: negative verify segment length");
    total_rows += static_cast<size_t>(len);
  }
  out_windows.resize(total_rows);
  out_valid.assign(total_rows, 0u);
  for (auto &w : out_windows) w.clear();
  if (!all_tokens || total_rows == 0) return;

  size_t row_off = 0;
  for (size_t k = 0; k < n_segs; ++k) {
    const int slot = seg_slots[k];
    const int len = seg_lens[k];
    if (len <= 0) continue;
    if (slot < 0 || slot >= static_cast<int>(slot_bridges_.size())) {
      row_off += static_cast<size_t>(len);
      continue;
    }

    std::vector<std::string> owned_pieces(static_cast<size_t>(len));
    std::vector<std::string_view> piece_views(static_cast<size_t>(len));
    std::vector<int32_t> parents_v(static_cast<size_t>(len));
    const int *pptr = seg_parents[k];
    for (int j = 0; j < len; ++j) {
      extract_piece(all_tokens[row_off + static_cast<size_t>(j)], owned_pieces[static_cast<size_t>(j)]);
      piece_views[static_cast<size_t>(j)] = owned_pieces[static_cast<size_t>(j)];
      if (pptr) {
        parents_v[static_cast<size_t>(j)] = (j == 0) ? -1 : static_cast<int32_t>(pptr[j]);
      } else {
        parents_v[static_cast<size_t>(j)] = (j == 0) ? -1 : static_cast<int32_t>(j - 1);
      }
    }

    const size_t s = static_cast<size_t>(slot);
    TreeBridgeBatch batch = TreeBridgeBatch::evaluate(slot_bridges_[s], piece_views, parents_v);
    for (int j = 0; j < len; ++j) {
      const size_t global_r = row_off + static_cast<size_t>(j);
      if (batch.results[static_cast<size_t>(j)].valid_commit) {
        out_windows[global_r] = batch.results[static_cast<size_t>(j)].window;
        out_valid[global_r] = 1u;
      }
    }
    pending_batches_[s] = std::move(batch);
    has_pending_[s] = 1u;
    row_off += static_cast<size_t>(len);
  }
}

bool GraftSlotTracker::hash_utf8_window(std::string_view window, int64_t *dst_ids24) const {
  if (window.empty() || !donor_tok_ || !hasher_) return false;
  const std::vector<int32_t> donor_ids = donor_tok_->encode_plain(window);
  if (donor_ids.empty()) return false;
  std::array<int64_t, Layer1Hasher::kHashCols> hids{};
  if (!hasher_->hash_last(donor_ids, hids)) return false;
  std::copy(hids.begin(), hids.end(), dst_ids24);
  return true;
}

void GraftSlotTracker::commit_verify(int slot, int32_t accepted_node) {
  if (slot < 0 || slot >= static_cast<int>(slot_bridges_.size())) return;
  const size_t s = static_cast<size_t>(slot);
  if (!has_pending_[s]) return;
  if (accepted_node >= 0) pending_batches_[s].commit_leaf(slot_bridges_[s], accepted_node);
  pending_batches_[s] = TreeBridgeBatch{};
  has_pending_[s] = 0u;
}

std::string_view GraftSlotTracker::slot_committed_view(int slot) const {
  if (slot < 0 || slot >= static_cast<int>(slot_bridges_.size())) return {};
  return slot_bridges_[static_cast<size_t>(slot)].committed_view();
}

}  // namespace xenithium::engram_graft
