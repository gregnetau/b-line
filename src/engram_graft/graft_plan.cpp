// SPDX-License-Identifier: Apache-2.0
// B-Line v1.5 Clean-Room Cross-Model Engram Grafting — Layer-1 Plan & RowCache Store Implementation.
#include "engram_graft/graft_plan.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace xenithium::engram_graft {

std::string resolve_layer1_engram_json(const std::string &tables_dir) {
  namespace fs = std::filesystem;
  if (tables_dir.empty())
    throw std::runtime_error("engram_graft: --engram-tables directory is empty");
  const fs::path p(tables_dir);
  std::error_code ec;
  if (fs::is_regular_file(p, ec)) return p.string();
  const fs::path l1 = p / "engram-L1.json";
  if (fs::is_regular_file(l1, ec)) return l1.string();
  const fs::path full = p / "engram.json";
  if (fs::is_regular_file(full, ec)) return full.string();
  throw std::runtime_error("engram_graft: neither engram-L1.json nor engram.json found in " + tables_dir);
}

ds41::engram::Plan load_layer1_plan(const std::string &engram_json) {
  ds41::engram::Plan plan = ds41::engram::Plan::load(engram_json, /*layer1_only=*/true);
  if (plan.layers.size() != 1 || plan.layers[0] != 1)
    throw std::runtime_error("engram_graft: Plan::load(layer1_only=true) did not produce layer [1]");
  if (plan.rows.size() != 1 || plan.rows[0] <= 0)
    throw std::runtime_error("engram_graft: invalid Layer-1 row count");
  if (plan.primes.size() != 24 || plan.multipliers.size() != 4)
    throw std::runtime_error("engram_graft: Layer-1 plan must have 24 primes and 4 multipliers");
  if (plan.files.size() != 1)
    throw std::runtime_error("engram_graft: Layer-1 plan must have exactly 1 table file entry");
  return plan;
}

ds41::engram::CacheConfig default_graft_cache_config() {
  ds41::engram::CacheConfig cfg = ds41::engram::CacheConfig::from_env();
  if (!std::getenv("XEN_DS41_ENGRAM_CACHE_GIB")) {
    constexpr uint64_t kDefaultGiB = uint64_t{8} << 30;
    uint64_t avail_bytes = 0;
    std::ifstream mi("/proc/meminfo");
    std::string line;
    while (std::getline(mi, line)) {
      if (line.rfind("MemAvailable:", 0) == 0) {
        std::istringstream iss(line.substr(13));
        uint64_t kib = 0;
        if (iss >> kib) avail_bytes = kib * 1024ULL;
        break;
      }
    }
    if (avail_bytes > cfg.reserve_bytes + (uint64_t{1} << 30)) {
      const uint64_t headroom = (avail_bytes - cfg.reserve_bytes) / 2ULL;
      cfg.budget_bytes = std::min(kDefaultGiB, headroom);
    }
  }
  return cfg;
}

GraftRowStore::GraftRowStore(const ds41::engram::Plan &layer1_plan,
                             const ds41::engram::CacheConfig &cache_cfg,
                             int file_threads) {
  if (layer1_plan.layers.size() != 1 || layer1_plan.layers[0] != kLayerId)
    throw std::invalid_argument("engram_graft: GraftRowStore requires a Layer-1-only Plan");
  if (layer1_plan.rows.size() != 1 || layer1_plan.rows[0] <= 0)
    throw std::invalid_argument("engram_graft: GraftRowStore requires positive Layer-1 row count");
  if (layer1_plan.primes.size() != 24 || layer1_plan.multipliers.size() != 4)
    throw std::invalid_argument("engram_graft: GraftRowStore requires 24 primes and 4 multipliers");
  if (layer1_plan.files.empty() || layer1_plan.files[0].path.empty())
    throw std::runtime_error("engram_graft: Layer-1 table path is missing in engram.json");
  geom_.check();
  if (cache_cfg.on()) {
    cache_ = std::make_unique<ds41::engram::RowCache>(layer1_plan, geom_, cache_cfg);
  } else {
    files_ = std::make_unique<ds41::engram::FileRows>(layer1_plan, geom_, file_threads > 0 ? file_threads : 4);
  }
}

void GraftRowStore::gather_layer1(const int64_t *ids, size_t n, uint8_t *w, uint8_t *s) {
  if (n == 0) return;
  if (!ids || !w || !s) throw std::invalid_argument("engram_graft: null buffer passed to gather_layer1");
  if (cache_) {
    cache_->gather(kLayerId, ids, n, w, s);
  } else {
    files_->gather(kLayerId, ids, n, w, s);
  }
}

int64_t GraftRowStore::layer1_rows() const noexcept {
  if (cache_) return cache_->rows(kLayerId);
  return files_ ? files_->rows(kLayerId) : 0;
}

ds41::engram::RowCache::Stats GraftRowStore::cache_stats() const {
  return cache_ ? cache_->stats() : ds41::engram::RowCache::Stats{};
}

std::string GraftRowStore::describe() const {
  std::ostringstream os;
  os << "engram_graft_store(layer=1, rows=" << layer1_rows() << ", ";
  if (cache_) {
    os << "mode=RowCache, " << cache_->config().describe()
       << ", capacity_rows=" << cache_->capacity_rows() << ")";
  } else {
    os << "mode=FileRows)";
  }
  return os.str();
}

}  // namespace xenithium::engram_graft
