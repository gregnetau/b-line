// SPDX-License-Identifier: Apache-2.0
// B-Line v1.5 Clean-Room Cross-Model Engram Grafting — Layer-1 Plan & Bounded RowCache Store.
//
// Reuses B-Line's existing Apache-2.0 `xenithium::ds41::engram::{Plan, RowCache, FileRows}`
// strictly for Layer 1 (~101 GiB on disk, O_DIRECT bounded LFU RowCache — never loading Layer 14/15).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "arch/ds41/engram_cache.hpp"
#include "arch/ds41/engram_rows.hpp"

namespace xenithium::engram_graft {

// Resolve Layer-1 engram JSON inside `tables_dir` (accepts a direct .json file path, or a directory
// containing `engram-L1.json` or `engram.json`). Throws std::runtime_error if neither exists.
std::string resolve_layer1_engram_json(const std::string &tables_dir);

// Load and strictly validate ONLY Layer 1 from either a 1-layer `engram-L1.json` or the stock
// 2-layer `engram.json` (never opens or validates Layer 14/15).
ds41::engram::Plan load_layer1_plan(const std::string &engram_json);

// Default bounded LFU RowCache config for `--engram-graft`: honors `XEN_DS41_ENGRAM_CACHE_*` env
// overrides, and when `XEN_DS41_ENGRAM_CACHE_GIB` is unset defaults to up to 8 GiB (bounded safely
// below available host RAM, with lazy prefault=false for instant server startup).
ds41::engram::CacheConfig default_graft_cache_config();

// Thin Layer-1 row store reusing `ds41::engram::RowCache` (when `cache_cfg.on()`) or
// `ds41::engram::FileRows` (when cache budget == 0). Zero code duplication.
class GraftRowStore {
 public:
  static constexpr int kLayerId = 1;
  static constexpr size_t kRowWeightBytes = 256;  // FP8 E4M3FN
  static constexpr size_t kRowScaleBytes = 8;     // UE8M0 per 32-elem block

  GraftRowStore(const ds41::engram::Plan &layer1_plan,
                const ds41::engram::CacheConfig &cache_cfg,
                int file_threads = 8);

  // Gather `n` Layer-1 rows (`ids[0..n-1]`) into `w` (`n * 256` bytes) and `s` (`n * 8` bytes).
  // Thread-safe when backed by `RowCache` or `FileRows`.
  void gather_layer1(const int64_t *ids, size_t n, uint8_t *w, uint8_t *s);

  int64_t layer1_rows() const noexcept;
  bool is_cached() const noexcept { return cache_ != nullptr; }
  ds41::engram::RowCache::Stats cache_stats() const;
  std::string describe() const;

 private:
  ds41::engram::Geometry geom_{};
  std::unique_ptr<ds41::engram::RowCache> cache_;
  std::unique_ptr<ds41::engram::FileRows> files_;
};

}  // namespace xenithium::engram_graft
