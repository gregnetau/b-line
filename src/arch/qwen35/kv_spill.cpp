// Xenithium · qwen35 Tier-2 KV spillover (PR #82): spills evicted snapshots and slot KV page images to disk
// through model::KvSpill + model::KvSpillWriter with CRC32 verification and restores them on cold prefix hit.
// Mirrors src/arch/qwen38/kv_spill.cpp cleanly using qwen35 Model::kv_page_bufs() and Model::snap_copy().
#include "xenithium/arch/qwen35/model.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "xenithium/model/kv_pages.hpp"
#include "xenithium/model/kv_spill.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::arch::qwen35 {

static constexpr int kAuxCards = 2;
namespace k = xenithium::kernels;
using sp = model::KvSpill;

namespace {
constexpr size_t kSpillBounce = model::kKvSpillPageBounce;
using clk = std::chrono::steady_clock;
double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }

bool spill_log() {
  static const bool on = util::env_flag("XEN_SPILL_LOG");
  return on;
}

void *try_alloc_host(Fabric &fab, size_t bytes) {
  try {
    return fab.alloc_host(bytes);
  } catch (...) {
    return nullptr;
  }
}

template <class F>
struct ScopeExit {
  F f;
  ~ScopeExit() { f(); }
};
template <class F>
ScopeExit(F) -> ScopeExit<F>;
}  // namespace

uint64_t Model::spill_model_tag() const {
  uint64_t h = 14695981039346656037ull;
  auto mix = [&](const void *p, size_t n) {
    const auto *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
      h ^= b[i];
      h *= 1099511628211ull;
    }
  };
  auto mix_str = [&](const std::string &s) {
    const uint64_t len = s.size();
    mix(&len, sizeof(len));
    if (!s.empty()) mix(s.data(), s.size());
  };
  const uint16_t spill_ver = model::KvSpill::kVersion;
  const uint32_t layout_ver = model::KvSpill::kLayoutVersion;
  mix(&spill_ver, sizeof(spill_ver));
  mix(&layout_ver, sizeof(layout_ver));
  mix_str(model_dir_);
  if (!model_dir_.empty()) {
    const int cfd = ::open((model_dir_ + "/config.json").c_str(), O_RDONLY);
    if (cfd >= 0) {
      uint8_t buf[8192];
      for (;;) {
        const ssize_t r = ::read(cfd, buf, sizeof(buf));
        if (r <= 0) break;
        mix(buf, static_cast<size_t>(r));
      }
      ::close(cfd);
    }
  }
  mix(&cfg_.vocab, sizeof(cfg_.vocab));
  mix(&cfg_.layers, sizeof(cfg_.layers));
  mix(&cfg_.hidden, sizeof(cfg_.hidden));
  mix(&cfg_.inter, sizeof(cfg_.inter));
  const uint32_t kv = static_cast<uint32_t>(opt_.kv);
  const int32_t page = k::kQsaPage;
  const int32_t nc = cards();
  mix(&kv, sizeof(kv));
  mix(&opt_.kv_vrot, sizeof(opt_.kv_vrot));
  mix(&page, sizeof(page));
  mix(&nc, sizeof(nc));
  mix_str(opt_.dflash_dir);
  mix(&opt_.dflash_dense_bytes, sizeof(opt_.dflash_dense_bytes));
  return h;
}

void Model::spill_clear() {
  for (uint64_t key : spill_.keys()) spill_drop(key, 0);
}

bool Model::spill_init(const std::string &dir, uint64_t cap_bytes, std::string *err) {
  spill_close();
  if (dir.empty()) {
    if (err) *err = "no spill directory given";
    return false;
  }
  if (!spill_.open(dir, cap_bytes, err)) return false;
  const model::KvSpillConfig cfg = model::kv_spill_config_from_env();
  spill_batch_ = cfg.batch;
  size_t need_bounce = cfg.bounce_bytes;
  for (int c = 0; c < cards(); ++c)
    for (const auto &b : kv_page_bufs(c)) need_bounce = std::max(need_bounce, b.page_bytes);
  spill_bounce_bytes_ = need_bounce;
  for (int c = 0; c < cards(); ++c) fab_.compute(static_cast<size_t>(c)).wait_and_throw();
  spill_bounce_ = try_alloc_host(fab_, spill_bounce_bytes_);
  if (cfg.async) {
    const size_t chunk_b = std::max(cfg.chunk_bytes, spill_bounce_bytes_);
    for (size_t i = 0; i < cfg.stage_chunks; ++i) {
      void *p = try_alloc_host(fab_, chunk_b);
      if (!p) break;
      spill_stage_.push_back(p);
    }
    const size_t keep = model::kv_spill_stage_keep(spill_stage_.size(), cfg.stage_chunks);
    while (spill_stage_.size() > keep) {
      fab_.release(spill_stage_.back());
      spill_stage_.pop_back();
    }
    if (keep >= 2 && spill_writer_.start(spill_, spill_stage_, chunk_b)) {
      spill_chunk_bytes_ = chunk_b;
    } else {
      for (void *p : spill_stage_) fab_.release(p);
      spill_stage_.clear();
    }
  }
  if (err) {
    char buf[160];
    std::snprintf(buf, sizeof buf, "cap %.1f GiB, %s", static_cast<double>(cap_bytes) / 1073741824.0,
                  spill_writer_.running() ? "async writer" : "sync writer");
    *err = buf;
  }
  return true;
}

void Model::spill_close() {
  spill_writer_.stop();
  spill_chunk_bytes_ = 0;
  for (void *c : spill_stage_) fab_.release(c);
  spill_stage_.clear();
  if (spill_bounce_) {
    fab_.release(spill_bounce_);
    spill_bounce_ = nullptr;
  }
  spill_.close();
}

void Model::spill_wait(uint64_t key) const {
  if (key == 0 || !spill_writer_.running() || !spill_writer_.pending(key)) return;
  const auto t0 = clk::now();
  spill_writer_.wait(key);
  const double ms = ms_since(t0);
  if (spill_log() || ms > 1000.0)
    std::fprintf(stderr, "qwen35 spill: waited %.0f ms for record %llu\n", ms, static_cast<unsigned long long>(key));
}

void Model::spill_drop(uint64_t kv_key, uint64_t snap_key) {
  for (const uint64_t k_id : {kv_key, snap_key}) {
    if (k_id == 0) continue;
    if (spill_writer_.running()) spill_writer_.drop(k_id);
    else spill_.erase(k_id);
  }
}

bool Model::spill_has(uint64_t key) const {
  if (key == 0 || !spill_.is_open()) return false;
  spill_wait(key);
  return spill_.has(key);
}

uint64_t Model::spill_snapshot(int id) {
  if (!spill_.is_open() || id < 0 || id >= static_cast<int>(snaps_.size()) || !snaps_[static_cast<size_t>(id)].used) return 0;
  SnapRec &r = snaps_[static_cast<size_t>(id)];
  snap_sync();
  const int nc = cards();
  if (static_cast<int>(r.host.size()) < nc) return 0;
  sp::Meta m;
  m.key = spill_.next_key();
  m.kind = sp::kSnapshot;
  m.slot = -1;
  m.pos = r.pos;
  m.aux[0] = static_cast<uint64_t>(r.rope_delta);
  m.aux[1] = static_cast<uint64_t>(r.parity);
  m.aux[kAuxCards] = static_cast<uint64_t>(nc);
  if (spill_writer_.running()) {
    for (int c = 0; c < nc; ++c)
      if (!r.host[static_cast<size_t>(c)]) return 0;
    double back = 0;
    if (!spill_writer_.begin(m)) return 0;
    bool staged = true;
    ScopeExit unstage{[&] {
      if (staged) spill_writer_.abort();
    }};
    for (int c = 0; c < nc; ++c) spill_writer_.put_bytes(r.host[static_cast<size_t>(c)], snap_bytes(c), &back);
    spill_writer_.end();
    staged = false;
    return m.key;
  }
  sp::Out out;
  if (!out.open(spill_, m, nullptr)) return 0;
  for (int c = 0; c < nc; ++c) {
    const size_t n = snap_bytes(c);
    if (!r.host[static_cast<size_t>(c)] || !out.write(r.host[static_cast<size_t>(c)], n)) {
      out.close();
      return 0;
    }
  }
  std::string e;
  if (!out.finish(&e)) {
    std::fprintf(stderr, "qwen35 spill: snapshot commit failed: %s\n", e.c_str());
    return 0;
  }
  return m.key;
}

bool Model::spill_load_snapshot(uint64_t key, int slot) {
  if (!spill_.is_open() || slot < 0 || slot >= slots()) return false;
  if (pf_.active && pf_.slot == slot) return false;
  spill_wait(key);
  sp::Meta m;
  sp::In in;
  std::string e;
  if (!in.open(spill_, key, &m, &e)) return false;
  const int nc = cards();
  if (m.kind != sp::kSnapshot || m.aux[kAuxCards] != static_cast<int64_t>(nc)) {
    in.close();
    return false;
  }
  if (kvp_.held_pages(slot) * static_cast<int64_t>(k::kQsaPage) < m.pos) {
    in.close();
    return false;
  }
  SnapRec r;
  r.pos = m.pos;
  r.rope_delta = static_cast<int64_t>(m.aux[0]);
  r.parity = static_cast<int>(m.aux[1]);
  r.host.assign(static_cast<size_t>(nc), nullptr);
  ScopeExit release_snap{[&] {
    for (sycl::event &ev : r.read) {
      try {
        ev.wait();
      } catch (...) {
      }
    }
    for (void *p : r.host)
      if (p) fab_.release(p);
  }};
  for (int c = 0; c < nc; ++c) fab_.compute(static_cast<size_t>(c)).wait_and_throw();
  for (int c = 0; c < nc; ++c) {
    const size_t n = snap_bytes(c);
    r.host[static_cast<size_t>(c)] = try_alloc_host(fab_, std::max<size_t>(n, 4096));
    if (!r.host[static_cast<size_t>(c)] || in.read(r.host[static_cast<size_t>(c)], n) != n) {
      in.close();
      return false;
    }
  }
  if (!in.finish(&e)) return false;
  save_seq();
  snap_copy(slot, r, false);
  for (sycl::event &ev : r.read) ev.wait_and_throw();
  for (int c = 0; c < nc; ++c) fab_.compute(static_cast<size_t>(c)).wait_and_throw();
  if (trained_qsa3_) qsa_invalidate_snapshots(slot, -1);
  if (mtp_) mtp_->drop(slot);
  Seq &sq = seqs_[static_cast<size_t>(slot)];
  sq = Seq{};
  self_reset(slot);
  sq.pos = r.pos;
  sq.rope_delta = r.rope_delta;
  sq.last_rows = 4;
  sq.parity = r.parity;
  sq.pf_committed = true;
  batch_slots_.erase(std::remove(batch_slots_.begin(), batch_slots_.end(), slot), batch_slots_.end());
  load_seq();
  return true;
}

uint64_t Model::spill_kv(int slot, int64_t tokens, uint64_t snap_key) {
  if (!spill_.is_open() || slot < 0 || slot >= slots() || tokens <= 0) return 0;
  const int n = std::min(model::KvPages::pages_for(tokens), kvp_.held_pages(slot));
  if (n <= 0) return 0;
  const int nc = cards();
  const bool async = spill_writer_.running();
  if (!async && !spill_bounce_) {
    for (int c = 0; c < nc; ++c) fab_.compute(static_cast<size_t>(c)).wait_and_throw();
    if (!(spill_bounce_ = try_alloc_host(fab_, spill_bounce_bytes_ ? spill_bounce_bytes_ : kSpillBounce))) return 0;
  }
  sp::Meta m;
  m.key = spill_.next_key();
  m.kind = sp::kSlotKv;
  m.slot = slot;
  m.pos = tokens;
  m.aux[0] = static_cast<uint64_t>(nc);
  m.aux[kAuxCards] = static_cast<uint64_t>(nc);
  m.companion = snap_key;
  const auto runs = model::kv_spill_runs(n, [&](int i) { return kvp_.page(slot, i); });
  const size_t cap = async ? spill_chunk_bytes_ : (spill_bounce_bytes_ ? spill_bounce_bytes_ : kSpillBounce);
  sp::Out out;
  bool staged = false;
  ScopeExit unstage{[&] {
    if (staged) spill_writer_.abort();
  }};
  if (async) {
    if (!spill_writer_.begin(m)) return 0;
    staged = true;
  } else {
    if (!out.open(spill_, m, nullptr)) return 0;
  }
  bool ok = true;
  double back_ms = 0;
  auto doomed = [&]() -> bool { return async && (spill_writer_.failed(m.key) || (snap_key != 0 && !spill_.has(snap_key) && !spill_writer_.pending(snap_key))); };
  for (int c = 0; c < nc && ok; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    q.wait();
    const auto bufs = kv_page_bufs(c);
    std::vector<size_t> per(bufs.size());
    for (size_t b = 0; b < bufs.size(); ++b) per[b] = bufs[b].base ? bufs[b].page_bytes : 0;
    unsigned char *chunk = nullptr;
    ScopeExit return_chunk{[&] {
      if (!chunk) return;
      try {
        q.wait();
      } catch (...) {
      }
      if (async) spill_writer_.give_back(chunk);
      chunk = nullptr;
    }};
    model::kv_spill_walk(
        per, runs, cap,
        [&](size_t b, size_t src, size_t dst, size_t len) {
          if (!ok) return;
          if (!chunk) chunk = async ? spill_writer_.take(&back_ms) : static_cast<unsigned char *>(spill_bounce_);
          q.memcpy(chunk + dst, static_cast<unsigned char *>(bufs[b].base) + src, len);
        },
        [&](size_t fill) {
          if (!ok || !chunk) return;
          q.wait();
          if (async) {
            spill_writer_.put(chunk, fill);
            chunk = nullptr;
            if (doomed()) ok = false;
          } else {
            ok = out.write(chunk, fill);
            chunk = nullptr;
          }
        });
  }
  if (!ok) {
    if (!async) out.close();
    return 0;
  }
  if (async) {
    spill_writer_.end();
    staged = false;
  } else {
    std::string e;
    if (!out.finish(&e)) {
      std::fprintf(stderr, "qwen35 spill: KV image commit failed: %s\n", e.c_str());
      return 0;
    }
  }
  return m.key;
}

bool Model::spill_load_kv(uint64_t key, int slot, int64_t tokens) {
  if (!spill_.is_open() || slot < 0 || slot >= slots() || tokens <= 0) return false;
  spill_wait(key);
  const int n = model::KvPages::pages_for(tokens);
  if (kvp_.held_pages(slot) < n) return false;
  const int nc = cards();
  sp::Meta m;
  sp::In in;
  std::string e;
  if (!in.open(spill_, key, &m, &e)) return false;
  if (m.kind != sp::kSlotKv || m.aux[kAuxCards] != static_cast<int64_t>(nc) || model::KvPages::pages_for(m.pos) < n) {
    in.close();
    return false;
  }
  if (!spill_bounce_) {
    for (int c = 0; c < nc; ++c) fab_.compute(static_cast<size_t>(c)).wait_and_throw();
    if (!(spill_bounce_ = try_alloc_host(fab_, spill_bounce_bytes_ ? spill_bounce_bytes_ : kSpillBounce))) {
      in.close();
      return false;
    }
  }
  const auto runs = model::kv_spill_runs(n, [&](int i) { return kvp_.page(slot, i); });
  const size_t cap = spill_bounce_bytes_ ? spill_bounce_bytes_ : kSpillBounce;
  auto *bounce = static_cast<unsigned char *>(spill_bounce_);
  bool ok = true;
  for (int c = 0; c < nc && ok; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    q.wait();
    const auto bufs = kv_page_bufs(c);
    std::vector<size_t> per(bufs.size());
    for (size_t b = 0; b < bufs.size(); ++b) per[b] = bufs[b].base ? bufs[b].page_bytes : 0;
    struct CopyOp {
      size_t b, dst, off, len;
    };
    std::vector<CopyOp> ops;
    model::kv_spill_walk(
        per, runs, cap,
        [&](size_t b, size_t dev_off, size_t buf_off, size_t len) {
          if (!ok) return;
          ops.push_back({b, dev_off, buf_off, len});
        },
        [&](size_t fill) {
          if (!ok) return;
          if (in.read(bounce, fill) != fill) {
            ok = false;
            ops.clear();
            return;
          }
          for (const auto &op : ops)
            q.memcpy(static_cast<unsigned char *>(bufs[op.b].base) + op.dst, bounce + op.off, op.len);
          q.wait();
          ops.clear();
        });
  }
  if (!ok) {
    in.close();
    return false;
  }
  if (!in.finish(&e)) return false;
  kv_upload();
  return true;
}

}  // namespace xenithium::arch::qwen35
