// SPDX-License-Identifier: Apache-2.0
// B-Line v1.5 Clean-Room Cross-Model Engram Grafting — SYCL GPU Layer-1 Runtime & Async Prefetch.
#include "xenithium/engram_graft/graft_layer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

#include "xenithium/kernels/pack.hpp"

namespace xenithium::engram_graft {

namespace {

inline float fp8_e4m3_to_f32_dev(uint8_t b) noexcept {
  const uint32_t s = static_cast<uint32_t>(b >> 7);
  const uint32_t e = static_cast<uint32_t>((b >> 3) & 0x0Fu);
  const uint32_t m = static_cast<uint32_t>(b & 0x07u);
  if (e == 15u && m == 7u) return 0.0f;
  float val = 0.0f;
  if (e == 0u) {
    val = static_cast<float>(m) * (1.0f / 512.0f);  // subnormal: m * 2^-9
  } else {
    const int exp_val = static_cast<int>(e) - 7;
    const float mant = 1.0f + static_cast<float>(m) * 0.125f;
    val = sycl::ldexp(mant, exp_val);
  }
  return s ? -val : val;
}

inline float ue8m0_to_f32_dev(uint8_t b) noexcept {
  if (b == 255u) return 0.0f;
  return sycl::ldexp(1.0f, static_cast<int>(b) - 127);
}

template <typename T>
inline float load_h(const T *ptr, size_t idx) noexcept {
  return static_cast<float>(ptr[idx]);
}

template <typename T>
inline void store_h(T *ptr, size_t idx, float v) noexcept {
  ptr[idx] = static_cast<T>(v);
}

struct GraftDequantNormK;
struct GraftDequantNormBf16K;
struct GraftProjKvK;
template <typename T>
struct GraftSparseGateAddK;

}  // namespace

GraftLayer::GraftLayer(const std::vector<sycl::queue *> &queues,
                       const GraftAdapter &adapter,
                       std::shared_ptr<GraftRowStore> row_store,
                       std::shared_ptr<Layer1Hasher> hasher,
                       int max_rows,
                       int hc_streams,
                       float initial_alpha,
                       float tau_override,
                       StreamLayout layout,
                       std::shared_ptr<text::Tokenizer> donor_tok)
    : meta_(adapter.meta),
      row_store_(std::move(row_store)),
      hasher_(std::move(hasher)),
      donor_tok_(std::move(donor_tok)),
      max_rows_(max_rows),
      hc_streams_(hc_streams),
      layout_(layout) {
  if (queues.empty()) throw std::invalid_argument("engram_graft: GraftLayer requires at least 1 SYCL queue");
  for (sycl::queue *qp : queues) {
    if (!qp) throw std::invalid_argument("engram_graft: null SYCL queue in GraftLayer");
  }
  if (max_rows_ < 1 || max_rows_ > 4096)
    throw std::invalid_argument("engram_graft: max_rows must be in [1, 4096]");
  if (hc_streams_ < 1 || hc_streams_ > 16)
    throw std::invalid_argument("engram_graft: hc_streams must be in [1, 16]");
  if (!std::isfinite(initial_alpha) || initial_alpha < 0.0f)
    throw std::invalid_argument("engram_graft: initial_alpha must be finite and >= 0");
  if (meta_.d_engram <= 0 || (meta_.d_engram % 32) != 0 || meta_.d_model <= 0)
    throw std::invalid_argument("engram_graft: invalid adapter dimensions");
  if (adapter.norm_e.size() != static_cast<size_t>(meta_.d_engram) ||
      adapter.norm_h.size() != static_cast<size_t>(meta_.d_model) ||
      adapter.norm_k.size() != static_cast<size_t>(meta_.d_model) ||
      adapter.w_val_bf16.size() != static_cast<size_t>(meta_.d_model) * static_cast<size_t>(meta_.d_engram) ||
      adapter.w_key_bf16.size() != static_cast<size_t>(meta_.d_model) * static_cast<size_t>(meta_.d_engram))
    throw std::invalid_argument("engram_graft: adapter weight vector sizes mismatch metadata");

  target_stream_ = (hc_streams_ == 1) ? 0 : meta_.mhc_target_stream;
  if (target_stream_ < 0 || target_stream_ >= hc_streams_) {
    throw std::invalid_argument("engram_graft: mhc_target_stream " + std::to_string(target_stream_) +
                                " out of range for hc_streams=" + std::to_string(hc_streams_));
  }

  alpha_ = initial_alpha;
  tau_ = (tau_override >= 0.0f) ? tau_override : meta_.tau;
  if (!std::isfinite(tau_) || tau_ < 0.0f || tau_ > 1.0f)
    throw std::invalid_argument("engram_graft: tau must be finite in [0, 1]");

  tracker_.configure(hasher_, donor_tok_);
  tracker_.init_slots(1, 0);

  const size_t de = static_cast<size_t>(meta_.d_engram);
  const size_t dm = static_cast<size_t>(meta_.d_model);
  const size_t sb = de / 32u;
  const size_t mr = static_cast<size_t>(max_rows_);
  const size_t mat_elems = dm * de;

  // Use native ESIMD XMX BF16 DPAS (`kernels::dense_gemm`) whenever dimensions & tile size allow.
  use_xmx_dense_ = ((2u * dm) % 16u == 0u) && (de % 16u == 0u) && (max_rows_ <= kernels::kMaxShape);
  buf_rows_ = use_xmx_dense_ ? ((max_rows_ + 63) / 64) * 64 : max_rows_;
  const size_t br = static_cast<size_t>(buf_rows_);

  std::vector<uint16_t> packed_kv_host;
  if (use_xmx_dense_) {
    std::vector<uint16_t> stacked(2u * mat_elems);
    std::memcpy(stacked.data(), adapter.w_key_bf16.data(), mat_elems * sizeof(uint16_t));
    std::memcpy(stacked.data() + mat_elems, adapter.w_val_bf16.data(), mat_elems * sizeof(uint16_t));
    const size_t packed_elems = kernels::dense_packed_elems(static_cast<int>(2u * dm), static_cast<int>(de));
    packed_kv_host.resize(packed_elems);
    kernels::pack_dense_bf16(stacked.data(), static_cast<int>(2u * dm), static_cast<int>(de), packed_kv_host.data());
  }

  ranks_.resize(queues.size());
  for (size_t r = 0; r < queues.size(); ++r) ranks_[r].q = queues[r];

  try {
    // Shared pinned host staging allocated on rank 0 queue
    sycl::queue &q0 = *ranks_[0].q;
    host_fp8_w_ = sycl::malloc_host<uint8_t>(mr * de, q0);
    host_fp8_s_ = sycl::malloc_host<uint8_t>(mr * sb, q0);
    host_valid_ = sycl::malloc_host<uint8_t>(mr, q0);
    if (!host_fp8_w_ || !host_fp8_s_ || !host_valid_)
      throw std::bad_alloc();
    std::memset(host_fp8_w_, 0, mr * de);
    std::memset(host_fp8_s_, 0, mr * sb);
    std::memset(host_valid_, 0, mr);
    host_pinned_bytes_ = static_cast<uint64_t>(mr * (de + sb + 1u));

    // Per-rank device weights, control scalars, and fixed staging/scratch buffers
    uint64_t total_dev_bytes = 0;
    for (DeviceRank &R : ranks_) {
      sycl::queue &q = *R.q;
      auto alloc_dev = [&]<typename T>(size_t count) -> T * {
        T *p = sycl::malloc_device<T>(count, q);
        if (!p) throw std::bad_alloc();
        total_dev_bytes += static_cast<uint64_t>(count) * sizeof(T);
        return p;
      };
      auto alloc_dev_aligned = [&]<typename T>(size_t align, size_t count) -> T * {
        T *p = sycl::aligned_alloc_device<T>(align, count, q);
        if (!p) throw std::bad_alloc();
        total_dev_bytes += static_cast<uint64_t>(count) * sizeof(T);
        return p;
      };

      R.norm_e_d = alloc_dev.template operator()<float>(de);
      R.norm_h_d = alloc_dev.template operator()<float>(dm);
      R.norm_k_d = alloc_dev.template operator()<float>(dm);
      R.alpha_dev = alloc_dev.template operator()<float>(1);
      R.tau_dev = alloc_dev.template operator()<float>(1);
      R.gamma_dev = alloc_dev.template operator()<float>(1);
      R.bias_dev = alloc_dev.template operator()<float>(1);

      R.dev_fp8_w = alloc_dev.template operator()<uint8_t>(mr * de);
      R.dev_fp8_s = alloc_dev.template operator()<uint8_t>(mr * sb);
      R.dev_valid = alloc_dev.template operator()<uint8_t>(mr);

      if (use_xmx_dense_) {
        R.w_kv_packed_d = alloc_dev_aligned.template operator()<uint16_t>(64, packed_kv_host.size());
        R.w_kv_packed.w = R.w_kv_packed_d;
        R.w_kv_packed.scale = nullptr;
        R.w_kv_packed.kind = kernels::DenseKind::bf16;
        R.w_kv_packed.n = static_cast<int>(2u * dm);
        R.w_kv_packed.k = static_cast<int>(de);
        R.w_kv_packed.l2 = kernels::DenseL2::stream;

        R.dev_e_norm_bf16 = alloc_dev_aligned.template operator()<sycl::ext::oneapi::bfloat16>(64, br * de);
        R.dev_kv = alloc_dev_aligned.template operator()<float>(64, br * 2u * dm);
        q.memcpy(R.w_kv_packed_d, packed_kv_host.data(), packed_kv_host.size() * sizeof(uint16_t));
        q.memset(R.dev_e_norm_bf16, 0, br * de * sizeof(sycl::ext::oneapi::bfloat16));
      } else {
        static_assert(sizeof(sycl::ext::oneapi::bfloat16) == sizeof(uint16_t), "bfloat16 size mismatch");
        R.w_val_d = alloc_dev.template operator()<sycl::ext::oneapi::bfloat16>(mat_elems);
        R.w_key_d = alloc_dev.template operator()<sycl::ext::oneapi::bfloat16>(mat_elems);
        R.dev_e_norm = alloc_dev.template operator()<float>(mr * de);
        R.dev_k = alloc_dev.template operator()<float>(mr * dm);
        R.dev_v = alloc_dev.template operator()<float>(mr * dm);
        q.memcpy(R.w_val_d, adapter.w_val_bf16.data(), mat_elems * sizeof(uint16_t));
        q.memcpy(R.w_key_d, adapter.w_key_bf16.data(), mat_elems * sizeof(uint16_t));
      }

      q.memcpy(R.norm_e_d, adapter.norm_e.data(), de * sizeof(float));
      q.memcpy(R.norm_h_d, adapter.norm_h.data(), dm * sizeof(float));
      q.memcpy(R.norm_k_d, adapter.norm_k.data(), dm * sizeof(float));
      q.memcpy(R.alpha_dev, &alpha_, sizeof(float));
      q.memcpy(R.tau_dev, &tau_, sizeof(float));
      q.memcpy(R.gamma_dev, &meta_.gamma_0, sizeof(float));
      q.memcpy(R.bias_dev, &meta_.gate_bias, sizeof(float));
      q.memset(R.dev_valid, 0, mr);
      q.wait_and_throw();
    }
    device_bytes_ = total_dev_bytes;

    pf_thread_ = std::thread(&GraftLayer::worker_loop, this);
  } catch (...) {
    release_buffers();
    throw;
  }
}

GraftLayer::GraftLayer(sycl::queue &q,
                       const GraftAdapter &adapter,
                       std::shared_ptr<GraftRowStore> row_store,
                       std::shared_ptr<Layer1Hasher> hasher,
                       int max_rows,
                       int hc_streams,
                       float initial_alpha,
                       float tau_override,
                       StreamLayout layout,
                       std::shared_ptr<text::Tokenizer> donor_tok)
    : GraftLayer(std::vector<sycl::queue *>{&q},
                 adapter,
                 std::move(row_store),
                 std::move(hasher),
                 max_rows,
                 hc_streams,
                 initial_alpha,
                 tau_override,
                 layout,
                 std::move(donor_tok)) {}

std::unique_ptr<GraftLayer> GraftLayer::open(const std::vector<sycl::queue *> &queues, const GraftLayerConfig &cfg) {
  const GraftAdapter adapter = GraftAdapter::load(cfg.adapter_path);
  const std::string l1_json = resolve_layer1_engram_json(cfg.tables_dir);
  const ds41::engram::Plan plan = load_layer1_plan(l1_json);
  auto store = std::make_shared<GraftRowStore>(plan, cfg.cache_cfg);
  auto hasher = std::make_shared<Layer1Hasher>(plan);
  const std::string donor_dir = resolve_donor_tokenizer_dir(cfg.tables_dir);
  auto donor_tok = load_donor_tokenizer(donor_dir);
  return std::make_unique<GraftLayer>(queues, adapter, std::move(store), std::move(hasher), cfg.max_rows,
                                      cfg.hc_streams, cfg.alpha, cfg.tau_override, cfg.layout, std::move(donor_tok));
}

std::unique_ptr<GraftLayer> GraftLayer::open(sycl::queue &q, const GraftLayerConfig &cfg) {
  return open(std::vector<sycl::queue *>{&q}, cfg);
}

GraftLayer::~GraftLayer() { release_buffers(); }

void GraftLayer::release_buffers() noexcept {
  {
    std::lock_guard<std::mutex> lk(pf_mu_);
    pf_stop_ = true;
  }
  pf_cv_.notify_all();
  if (pf_thread_.joinable()) pf_thread_.join();

  for (auto &ev : last_upload_events_) {
    try { ev.wait(); } catch (...) {}
  }
  last_upload_events_.clear();

  if (!ranks_.empty() && ranks_[0].q) {
    sycl::queue &q0 = *ranks_[0].q;
    auto free_host = [&](auto *&p) {
      if (p) {
        sycl::free(p, q0);
        p = nullptr;
      }
    };
    free_host(host_fp8_w_);
    free_host(host_fp8_s_);
    free_host(host_valid_);
  }

  for (DeviceRank &R : ranks_) {
    if (!R.q) continue;
    sycl::queue &q = *R.q;
    auto free_dev = [&](auto *&p) {
      if (p) {
        sycl::free(p, q);
        p = nullptr;
      }
    };
    free_dev(R.norm_e_d);
    free_dev(R.w_val_d);
    free_dev(R.w_key_d);
    free_dev(R.w_kv_packed_d);
    free_dev(R.norm_h_d);
    free_dev(R.norm_k_d);
    free_dev(R.alpha_dev);
    free_dev(R.tau_dev);
    free_dev(R.gamma_dev);
    free_dev(R.bias_dev);
    free_dev(R.dev_fp8_w);
    free_dev(R.dev_fp8_s);
    free_dev(R.dev_valid);
    free_dev(R.dev_e_norm);
    free_dev(R.dev_e_norm_bf16);
    free_dev(R.dev_k);
    free_dev(R.dev_v);
    free_dev(R.dev_kv);
  }
}

void GraftLayer::set_alpha(float alpha) {
  if (!std::isfinite(alpha) || alpha < 0.0f)
    throw std::invalid_argument("engram_graft: set_alpha must be finite and >= 0");
  alpha_ = alpha;
  staged_total_rows_ = 0;  // require fresh begin_* before tiled prefill after alpha toggle
  for (DeviceRank &R : ranks_) R.q->memcpy(R.alpha_dev, &alpha_, sizeof(float)).wait_and_throw();
}

void GraftLayer::set_tau(float tau) {
  if (!std::isfinite(tau) || tau < 0.0f || tau > 1.0f)
    throw std::invalid_argument("engram_graft: set_tau must be finite in [0, 1]");
  tau_ = tau;
  for (DeviceRank &R : ranks_) R.q->memcpy(R.tau_dev, &tau_, sizeof(float)).wait_and_throw();
}

void GraftLayer::wait_upload_events() {
  for (auto &ev : last_upload_events_) ev.wait_and_throw();
  last_upload_events_.clear();
}

void GraftLayer::worker_loop() {
  std::vector<int64_t> active_ids;
  std::vector<int> active_rows;
  std::vector<uint8_t> tmp_w;
  std::vector<uint8_t> tmp_s;
  std::array<int64_t, Layer1Hasher::kHashCols> hids{};

  for (;;) {
    int rows = 0;
    bool use_windows = false;
    {
      std::unique_lock<std::mutex> lk(pf_mu_);
      pf_cv_.wait(lk, [&] { return pf_stop_ || pf_has_job_; });
      if (pf_stop_) return;
      rows = pf_rows_;
      use_windows = pf_use_windows_;
      pf_has_job_ = false;
      pf_err_.clear();
    }

    std::string err;
    try {
      const size_t de = static_cast<size_t>(meta_.d_engram);
      const size_t sb = de / 32u;

      active_ids.clear();
      active_rows.clear();
      if (use_windows) {
        for (int r = 0; r < rows; ++r) {
          uint8_t v = 0u;
          if (pf_valid_[static_cast<size_t>(r)] != 0u && donor_tok_ && hasher_) {
            const std::vector<int32_t> dids = donor_tok_->encode_plain(pf_windows_[static_cast<size_t>(r)]);
            if (!dids.empty() && hasher_->hash_last(dids, hids)) {
              active_rows.push_back(r);
              active_ids.insert(active_ids.end(), hids.begin(), hids.end());
              v = 1u;
            }
          }
          host_valid_[static_cast<size_t>(r)] = v;
        }
      } else {
        std::memcpy(host_valid_, pf_valid_.data(), static_cast<size_t>(rows));
        for (int r = 0; r < rows; ++r) {
          if (pf_valid_[static_cast<size_t>(r)] != 0u) {
            active_rows.push_back(r);
            const int64_t *src = pf_ids_.data() + static_cast<size_t>(r) * Layer1Hasher::kHashCols;
            active_ids.insert(active_ids.end(), src, src + Layer1Hasher::kHashCols);
          }
        }
      }

      if (!active_rows.empty()) {
        if (!row_store_) throw std::runtime_error("engram_graft: begin_prefetch called without a GraftRowStore");
        const size_t n_act = active_rows.size();
        tmp_w.resize(n_act * de);
        tmp_s.resize(n_act * sb);
        row_store_->gather_layer1(active_ids.data(), active_ids.size(), tmp_w.data(), tmp_s.data());
        for (size_t idx = 0; idx < n_act; ++idx) {
          const size_t dst_r = static_cast<size_t>(active_rows[idx]);
          std::memcpy(host_fp8_w_ + dst_r * de, tmp_w.data() + idx * de, de);
          std::memcpy(host_fp8_s_ + dst_r * sb, tmp_s.data() + idx * sb, sb);
        }
      }
    } catch (const std::exception &e) {
      err = e.what();
    } catch (...) {
      err = "engram_graft: unknown prefetch worker error";
    }

    {
      std::lock_guard<std::mutex> lk(pf_mu_);
      pf_err_ = std::move(err);
      pf_busy_ = false;
    }
    pf_cv_.notify_all();
  }
}

void GraftLayer::stage_rows_direct(int rows,
                                   std::span<const uint8_t> fp8_w,
                                   std::span<const uint8_t> fp8_s,
                                   std::span<const uint8_t> valid_flags) {
  if (rows <= 0) return;
  if (rows > max_rows_)
    throw std::out_of_range("engram_graft: stage_rows_direct rows exceed max_rows");
  const size_t de = static_cast<size_t>(meta_.d_engram);
  const size_t sb = de / 32u;
  const size_t r_sz = static_cast<size_t>(rows);
  if (fp8_w.size() < r_sz * de || fp8_s.size() < r_sz * sb || valid_flags.size() < r_sz)
    throw std::invalid_argument("engram_graft: stage_rows_direct buffer too small");
  wait_prefetch();
  wait_upload_events();
  std::memcpy(host_fp8_w_, fp8_w.data(), r_sz * de);
  std::memcpy(host_fp8_s_, fp8_s.data(), r_sz * sb);
  std::memcpy(host_valid_, valid_flags.data(), r_sz);
}

void GraftLayer::begin_prefetch_ids(std::span<const int64_t> row_ids,
                                    std::span<const uint8_t> valid_flags,
                                    int rows) {
  if (rows <= 0) return;
  if (rows > max_rows_)
    throw std::out_of_range("engram_graft: begin_prefetch_ids rows exceed max_rows");
  const size_t need_ids = static_cast<size_t>(rows) * static_cast<size_t>(Layer1Hasher::kHashCols);
  if (row_ids.size() < need_ids || valid_flags.size() < static_cast<size_t>(rows))
    throw std::invalid_argument("engram_graft: begin_prefetch_ids span too small");

  wait_prefetch();
  wait_upload_events();
  {
    std::lock_guard<std::mutex> lk(pf_mu_);
    pf_rows_ = rows;
    pf_use_windows_ = false;
    pf_ids_.assign(row_ids.begin(), row_ids.begin() + static_cast<std::ptrdiff_t>(need_ids));
    pf_valid_.assign(valid_flags.begin(), valid_flags.begin() + static_cast<std::ptrdiff_t>(rows));
    pf_has_job_ = true;
    pf_busy_ = true;
    pf_err_.clear();
  }
  pf_cv_.notify_one();
}

void GraftLayer::begin_prefetch_windows(std::vector<std::string> &&windows,
                                        std::vector<uint8_t> &&valid_flags,
                                        int rows) {
  if (rows <= 0) return;
  if (rows > max_rows_)
    throw std::out_of_range("engram_graft: begin_prefetch_windows rows exceed max_rows");
  if (windows.size() < static_cast<size_t>(rows) || valid_flags.size() < static_cast<size_t>(rows))
    throw std::invalid_argument("engram_graft: begin_prefetch_windows buffer too small");

  wait_prefetch();
  wait_upload_events();
  {
    std::lock_guard<std::mutex> lk(pf_mu_);
    pf_rows_ = rows;
    pf_use_windows_ = true;
    pf_windows_ = std::move(windows);
    pf_valid_ = std::move(valid_flags);
    pf_has_job_ = true;
    pf_busy_ = true;
    pf_err_.clear();
  }
  pf_cv_.notify_one();
}

TreeBridgeBatch GraftLayer::begin_prefetch_tree(const CausalUtf8Bridge &base_state,
                                                std::span<const std::string_view> token_bytes_per_row,
                                                std::span<const int32_t> parents,
                                                const DonorEncodeFn &encode_donor) {
  if (!hasher_) throw std::runtime_error("engram_graft: begin_prefetch_tree requires a Layer1Hasher");
  if (!encode_donor) throw std::invalid_argument("engram_graft: null encode_donor callback");
  const int rows = static_cast<int>(token_bytes_per_row.size());
  if (rows > max_rows_)
    throw std::out_of_range("engram_graft: begin_prefetch_tree rows exceed max_rows");

  TreeBridgeBatch batch = TreeBridgeBatch::evaluate(base_state, token_bytes_per_row, parents);
  if (rows <= 0) return batch;

  std::vector<int64_t> all_ids(static_cast<size_t>(rows) * Layer1Hasher::kHashCols, 0);
  std::vector<uint8_t> valid(static_cast<size_t>(rows), 0u);
  std::array<int64_t, Layer1Hasher::kHashCols> hids{};

  for (int r = 0; r < rows; ++r) {
    const auto &res = batch.results[static_cast<size_t>(r)];
    if (!res.valid_commit) continue;
    const std::vector<int32_t> donor_ids = encode_donor(res.window);
    if (donor_ids.empty()) continue;
    if (hasher_->hash_last(donor_ids, hids)) {
      std::memcpy(all_ids.data() + static_cast<size_t>(r) * Layer1Hasher::kHashCols,
                  hids.data(), sizeof(hids));
      valid[static_cast<size_t>(r)] = 1u;
    }
  }
  begin_prefetch_ids(all_ids, valid, rows);
  return batch;
}

void GraftLayer::begin_prefill_chunk(int slot, const int32_t *tokens, int n) {
  staged_total_rows_ = n;
  if (n <= 0) {
    staged_ids_.clear();
    staged_valid_.clear();
    return;
  }
  const bool bypass = (alpha_ == 0.0f);
  tracker_.prepare_prefill(slot, tokens, n, staged_ids_, staged_valid_, bypass);
  if (bypass) return;
  const int tile0 = std::min(max_rows_, n);
  begin_prefetch_ids(
      std::span<const int64_t>(staged_ids_.data(), static_cast<size_t>(tile0) * Layer1Hasher::kHashCols),
      std::span<const uint8_t>(staged_valid_.data(), static_cast<size_t>(tile0)),
      tile0);
}

void GraftLayer::begin_step_batch(std::span<const int> slots, const int32_t *tokens) {
  const int n = static_cast<int>(slots.size());
  staged_total_rows_ = n;
  if (n <= 0) return;
  if (alpha_ == 0.0f) {
    tracker_.prepare_step(slots, tokens, staged_ids_, staged_valid_, /*skip_hash=*/true);
    return;
  }
  if (n <= max_rows_) {
    tracker_.prepare_step_windows(slots, tokens, staged_windows_, staged_valid_);
    begin_prefetch_windows(std::move(staged_windows_), std::move(staged_valid_), n);
    return;
  }
  tracker_.prepare_step(slots, tokens, staged_ids_, staged_valid_, /*skip_hash=*/false);
  begin_prefetch_ids(
      std::span<const int64_t>(staged_ids_.data(), static_cast<size_t>(max_rows_) * Layer1Hasher::kHashCols),
      std::span<const uint8_t>(staged_valid_.data(), static_cast<size_t>(max_rows_)),
      max_rows_);
}

void GraftLayer::begin_verify_segments(std::span<const int> seg_slots,
                                       std::span<const int> seg_lens,
                                       const int32_t *all_tokens,
                                       std::span<const int *const> seg_parents) {
  if (alpha_ == 0.0f) {
    tracker_.prepare_verify_segments(seg_slots, seg_lens, all_tokens, seg_parents,
                                     staged_ids_, staged_valid_, /*skip_hash=*/true);
    staged_total_rows_ = static_cast<int>(staged_valid_.size());
    return;
  }
  int total = 0;
  for (int l : seg_lens) total += l;
  staged_total_rows_ = total;
  if (total <= 0) return;
  if (total <= max_rows_) {
    tracker_.prepare_verify_windows(seg_slots, seg_lens, all_tokens, seg_parents, staged_windows_, staged_valid_);
    begin_prefetch_windows(std::move(staged_windows_), std::move(staged_valid_), total);
    return;
  }
  tracker_.prepare_verify_segments(seg_slots, seg_lens, all_tokens, seg_parents,
                                   staged_ids_, staged_valid_, /*skip_hash=*/false);
  begin_prefetch_ids(
      std::span<const int64_t>(staged_ids_.data(), static_cast<size_t>(max_rows_) * Layer1Hasher::kHashCols),
      std::span<const uint8_t>(staged_valid_.data(), static_cast<size_t>(max_rows_)),
      max_rows_);
}

void GraftLayer::wait_prefetch() {
  std::string err;
  {
    std::unique_lock<std::mutex> lk(pf_mu_);
    pf_cv_.wait(lk, [&] { return !pf_busy_ && !pf_has_job_; });
    err = std::move(pf_err_);
    pf_err_.clear();
  }
  if (!err.empty()) throw std::runtime_error(err);
}

void GraftLayer::upload_staged(int rank, sycl::queue &q, int rows) {
  if (rows <= 0 || alpha_ == 0.0f) return;
  if (rank < 0 || rank >= static_cast<int>(ranks_.size()))
    throw std::out_of_range("engram_graft: upload_staged rank out of range");
  if (rows > max_rows_)
    throw std::out_of_range("engram_graft: upload_staged rows exceed max_rows");
  wait_prefetch();

  const DeviceRank &R = ranks_[static_cast<size_t>(rank)];
  const size_t de = static_cast<size_t>(meta_.d_engram);
  const size_t sb = de / 32u;
  const size_t r_sz = static_cast<size_t>(rows);
  last_upload_events_.push_back(q.memcpy(R.dev_fp8_w, host_fp8_w_, r_sz * de));
  last_upload_events_.push_back(q.memcpy(R.dev_fp8_s, host_fp8_s_, r_sz * sb));
  last_upload_events_.push_back(q.memcpy(R.dev_valid, host_valid_, r_sz));
}

void GraftLayer::upload_staged_all(int rows) {
  if (rows <= 0 || alpha_ == 0.0f) return;
  if (rows > max_rows_)
    throw std::out_of_range("engram_graft: upload_staged_all rows exceed max_rows");
  wait_prefetch();

  const size_t de = static_cast<size_t>(meta_.d_engram);
  const size_t sb = de / 32u;
  const size_t r_sz = static_cast<size_t>(rows);
  for (DeviceRank &R : ranks_) {
    last_upload_events_.push_back(R.q->memcpy(R.dev_fp8_w, host_fp8_w_, r_sz * de));
    last_upload_events_.push_back(R.q->memcpy(R.dev_fp8_s, host_fp8_s_, r_sz * sb));
    last_upload_events_.push_back(R.q->memcpy(R.dev_valid, host_valid_, r_sz));
  }
}

sycl::event GraftLayer::run_dequant_and_proj(const DeviceRank &R, sycl::queue &q, int rows) {
  const size_t de = static_cast<size_t>(meta_.d_engram);
  const size_t dm = static_cast<size_t>(meta_.d_model);
  const size_t sb = de / 32u;
  const size_t r_sz = static_cast<size_t>(rows);
  constexpr size_t kWg = 256;

  if (use_xmx_dense_) {
    // Kernel 1 (XMX path): FP8 E4M3FN x UE8M0 block-32 dequant + RMSNorm(e_t, norm_e) -> BF16 dev_e_norm_bf16.
    // On invalid / alpha=0 rows, zero-writes row so XMX DPAS never reads stale values.
    {
      const uint8_t *fp8_w = R.dev_fp8_w;
      const uint8_t *fp8_s = R.dev_fp8_s;
      const uint8_t *valid = R.dev_valid;
      const float *alpha_p = R.alpha_dev;
      const float *norm_e = R.norm_e_d;
      sycl::ext::oneapi::bfloat16 *e_norm_b = R.dev_e_norm_bf16;
      const float eps = meta_.eps;

      q.submit([&](sycl::handler &cgh) {
        sycl::local_accessor<float, 1> sm(sycl::range<1>(kWg), cgh);
        cgh.parallel_for<GraftDequantNormBf16K>(
            sycl::nd_range<1>(r_sz * kWg, kWg), [=](sycl::nd_item<1> it) {
              const size_t row = it.get_group(0);
              const size_t tid = it.get_local_id(0);
              sycl::ext::oneapi::bfloat16 *dst = e_norm_b + row * de;
              if (*alpha_p == 0.0f || valid[row] == 0u) {
                for (size_t i = tid; i < de; i += kWg) dst[i] = sycl::ext::oneapi::bfloat16(0.0f);
                return;
              }
              const uint8_t *wr = fp8_w + row * de;
              const uint8_t *sr = fp8_s + row * sb;
              float sum_sq = 0.0f;
              for (size_t i = tid; i < de; i += kWg) {
                const float v = fp8_e4m3_to_f32_dev(wr[i]) * ue8m0_to_f32_dev(sr[i >> 5]);
                sum_sq += v * v;
              }
              sm[tid] = sum_sq;
              sycl::group_barrier(it.get_group());
              for (size_t stride = kWg >> 1; stride > 0; stride >>= 1) {
                if (tid < stride) sm[tid] += sm[tid + stride];
                sycl::group_barrier(it.get_group());
              }
              const float rstd = sycl::rsqrt(sm[0] / static_cast<float>(de) + eps);
              for (size_t i = tid; i < de; i += kWg) {
                const float v = fp8_e4m3_to_f32_dev(wr[i]) * ue8m0_to_f32_dev(sr[i >> 5]);
                dst[i] = sycl::ext::oneapi::bfloat16(v * rstd * norm_e[i]);
              }
            });
      });
    }

    // Kernel 2 (XMX path): Native ESIMD BF16 DPAS GEMM [rows, de] @ [2*dm, de]^T -> [rows, 2*dm] FP32.
    // Reads packed [W_key; W_val] ONCE across all verify rows on XMX systolic arrays (~0.35 ms for 16 rows).
    return kernels::dense_gemm(q, rows, R.dev_e_norm_bf16, R.w_kv_packed, R.dev_kv);
  }

  // Fallback path (arbitrary non-multiple-of-16 synthetic dimensions)
  sycl::event ev_k1 = [&]() {
    const uint8_t *fp8_w = R.dev_fp8_w;
    const uint8_t *fp8_s = R.dev_fp8_s;
    const uint8_t *valid = R.dev_valid;
    const float *alpha_p = R.alpha_dev;
    const float *norm_e = R.norm_e_d;
    float *e_norm = R.dev_e_norm;
    const float eps = meta_.eps;

    return q.submit([&](sycl::handler &cgh) {
      sycl::local_accessor<float, 1> sm(sycl::range<1>(kWg), cgh);
      cgh.parallel_for<GraftDequantNormK>(
          sycl::nd_range<1>(r_sz * kWg, kWg), [=](sycl::nd_item<1> it) {
            const size_t row = it.get_group(0);
            const size_t tid = it.get_local_id(0);
            if (*alpha_p == 0.0f || valid[row] == 0u) return;

            const uint8_t *wr = fp8_w + row * de;
            const uint8_t *sr = fp8_s + row * sb;
            float *dst = e_norm + row * de;

            float sum_sq = 0.0f;
            for (size_t i = tid; i < de; i += kWg) {
              const float v = fp8_e4m3_to_f32_dev(wr[i]) * ue8m0_to_f32_dev(sr[i >> 5]);
              dst[i] = v;
              sum_sq += v * v;
            }
            sm[tid] = sum_sq;
            sycl::group_barrier(it.get_group());
            for (size_t stride = kWg >> 1; stride > 0; stride >>= 1) {
              if (tid < stride) sm[tid] += sm[tid + stride];
              sycl::group_barrier(it.get_group());
            }
            const float rstd = sycl::rsqrt(sm[0] / static_cast<float>(de) + eps);
            for (size_t i = tid; i < de; i += kWg) {
              dst[i] = dst[i] * rstd * norm_e[i];
            }
          });
    });
  }();

  static_assert(std::endian::native == std::endian::little,
                "engram_graft: GraftProjKvK dual-BF16 unpack assumes little-endian");
  constexpr size_t kSg = 16;
  constexpr size_t kColsPerWg = kWg / kSg;
  constexpr size_t kRowTile = 16;
  const size_t n_col_groups = (dm + kColsPerWg - 1u) / kColsPerWg;
  const size_t n_row_tiles = (r_sz + kRowTile - 1u) / kRowTile;
  const size_t de_pairs = de >> 1;
  const uint8_t *valid = R.dev_valid;
  const float *alpha_p = R.alpha_dev;
  const float *e_norm = R.dev_e_norm;
  const sycl::ext::oneapi::bfloat16 *wk = R.w_key_d;
  const sycl::ext::oneapi::bfloat16 *wv = R.w_val_d;
  float *k_out = R.dev_k;
  float *v_out = R.dev_v;

  return q.submit([&](sycl::handler &cgh) {
    cgh.depends_on(ev_k1);
    cgh.parallel_for<GraftProjKvK>(
        sycl::nd_range<2>({n_row_tiles, n_col_groups * kWg}, {1, kWg}),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSg)]] {
          if (*alpha_p == 0.0f) return;

          const size_t row0 = it.get_group(0) * kRowTile;
          const size_t rm = (row0 + kRowTile <= r_sz) ? kRowTile : (r_sz - row0);
          uint32_t active_mask = 0u;
          for (size_t t = 0; t < rm; ++t) {
            if (valid[row0 + t] != 0u) active_mask |= (1u << t);
          }
          if (active_mask == 0u) return;

          const auto sg = it.get_sub_group();
          const size_t sg_id = sg.get_group_linear_id();
          const size_t lane = sg.get_local_linear_id();
          const size_t o = it.get_group(1) * kColsPerWg + sg_id;
          if (o >= dm) return;

          const uint32_t *wkr2 = reinterpret_cast<const uint32_t *>(wk + o * de);
          const uint32_t *wvr2 = reinterpret_cast<const uint32_t *>(wv + o * de);
          const sycl::float2 *en2 = reinterpret_cast<const sycl::float2 *>(e_norm + row0 * de);

          float acc_k[kRowTile];
          float acc_v[kRowTile];
          for (size_t t = 0; t < kRowTile; ++t) {
            acc_k[t] = 0.0f;
            acc_v[t] = 0.0f;
          }

          for (size_t idx = lane; idx < de_pairs; idx += kSg) {
            const uint32_t pk = wkr2[idx];
            const uint32_t pv = wvr2[idx];
            const float wk0 = static_cast<float>(sycl::bit_cast<sycl::ext::oneapi::bfloat16>(static_cast<uint16_t>(pk & 0xFFFFu)));
            const float wk1 = static_cast<float>(sycl::bit_cast<sycl::ext::oneapi::bfloat16>(static_cast<uint16_t>(pk >> 16)));
            const float wv0 = static_cast<float>(sycl::bit_cast<sycl::ext::oneapi::bfloat16>(static_cast<uint16_t>(pv & 0xFFFFu)));
            const float wv1 = static_cast<float>(sycl::bit_cast<sycl::ext::oneapi::bfloat16>(static_cast<uint16_t>(pv >> 16)));
            for (size_t t = 0; t < rm; ++t) {
              if ((active_mask & (1u << t)) == 0u) continue;
              const sycl::float2 ev = en2[t * de_pairs + idx];
              acc_k[t] += wk0 * ev.x() + wk1 * ev.y();
              acc_v[t] += wv0 * ev.x() + wv1 * ev.y();
            }
          }

          for (size_t t = 0; t < rm; ++t) {
            if ((active_mask & (1u << t)) == 0u) continue;
            const float sk = sycl::reduce_over_group(sg, acc_k[t], sycl::plus<float>());
            const float sv = sycl::reduce_over_group(sg, acc_v[t], sycl::plus<float>());
            if (lane == 0u) {
              k_out[(row0 + t) * dm + o] = sk;
              v_out[(row0 + t) * dm + o] = sv;
            }
          }
        });
  });
}

template <typename T>
void GraftLayer::apply_layer1_device_impl(int rank, sycl::queue &q, T *h_dev, int rows) {
  if (rows <= 0) return;
  if (rank < 0 || rank >= static_cast<int>(ranks_.size()))
    throw std::out_of_range("engram_graft: apply_layer1_device rank out of range");
  if (rows > max_rows_)
    throw std::out_of_range("engram_graft: apply_layer1_device rows exceed max_rows");
  if (!h_dev) throw std::invalid_argument("engram_graft: null h_dev pointer");

  const DeviceRank &R = ranks_[static_cast<size_t>(rank)];
  const size_t dm = static_cast<size_t>(meta_.d_model);
  const size_t r_sz = static_cast<size_t>(rows);
  sycl::event ev_k2 = run_dequant_and_proj(R, q, rows);

  // Kernel 3: Fused RMSNorm(h_s), RMSNorm(k_t), sparse ReLU+ gate max(0, sigmoid(z) - tau),
  // and residual add h_s += (alpha * gamma_0 * g_tilde) * v_t.
  // Gate 1 exact invariant: when *alpha_dev == 0.0f or valid[row] == 0, NEVER writes to h_dev!
  {
    constexpr size_t kWg = 256;
    const uint8_t *valid = R.dev_valid;
    const float *alpha_p = R.alpha_dev;
    const float *tau_p = R.tau_dev;
    const float *gamma_p = R.gamma_dev;
    const float *bias_p = R.bias_dev;
    const float *norm_h = R.norm_h_d;
    const float *norm_k = R.norm_k_d;
    const float *k_in = use_xmx_dense_ ? R.dev_kv : R.dev_k;
    const float *v_in = use_xmx_dense_ ? (R.dev_kv + dm) : R.dev_v;
    const size_t kv_stride = use_xmx_dense_ ? (2u * dm) : dm;
    const float eps = meta_.eps;
    const int hc = hc_streams_;
    const int sidx = target_stream_;
    const bool interleaved = (layout_ == StreamLayout::Interleaved);

    q.submit([&](sycl::handler &cgh) {
      cgh.depends_on(ev_k2);
      sycl::local_accessor<float, 1> sm_h(sycl::range<1>(kWg), cgh);
      sycl::local_accessor<float, 1> sm_k(sycl::range<1>(kWg), cgh);
      sycl::local_accessor<float, 1> sm_d(sycl::range<1>(kWg), cgh);
      cgh.parallel_for<GraftSparseGateAddK<T>>(
          sycl::nd_range<1>(r_sz * kWg, kWg), [=](sycl::nd_item<1> it) {
            const size_t row = it.get_group(0);
            const size_t tid = it.get_local_id(0);
            const float alpha = *alpha_p;
            if (alpha == 0.0f || valid[row] == 0u) return;

            const size_t hc_sz = static_cast<size_t>(hc);
            const size_t s_sz = static_cast<size_t>(sidx);
            const size_t base = interleaved ? (row * dm * hc_sz + s_sz) : ((row * hc_sz + s_sz) * dm);
            const size_t step = interleaved ? hc_sz : 1u;
            const float *kr = k_in + row * kv_stride;
            const float *vr = v_in + row * kv_stride;

            float hh = 0.0f;
            float kk = 0.0f;
            for (size_t o = tid; o < dm; o += kWg) {
              const float hv = load_h(h_dev, base + o * step);
              const float kv = kr[o];
              hh += hv * hv;
              kk += kv * kv;
            }
            sm_h[tid] = hh;
            sm_k[tid] = kk;
            sycl::group_barrier(it.get_group());
            for (size_t stride = kWg >> 1; stride > 0; stride >>= 1) {
              if (tid < stride) {
                sm_h[tid] += sm_h[tid + stride];
                sm_k[tid] += sm_k[tid + stride];
              }
              sycl::group_barrier(it.get_group());
            }
            const float rstd_h = sycl::rsqrt(sm_h[0] / static_cast<float>(dm) + eps);
            const float rstd_k = sycl::rsqrt(sm_k[0] / static_cast<float>(dm) + eps);

            float dot = 0.0f;
            for (size_t o = tid; o < dm; o += kWg) {
              const float hn = load_h(h_dev, base + o * step) * rstd_h * norm_h[o];
              const float kn = kr[o] * rstd_k * norm_k[o];
              dot += hn * kn;
            }
            sm_d[tid] = dot;
            sycl::group_barrier(it.get_group());
            for (size_t stride = kWg >> 1; stride > 0; stride >>= 1) {
              if (tid < stride) sm_d[tid] += sm_d[tid + stride];
              sycl::group_barrier(it.get_group());
            }

            const float z_t = sm_d[0] * sycl::rsqrt(static_cast<float>(dm)) + (*bias_p);
            const float g_t = 1.0f / (1.0f + sycl::exp(-z_t));
            const float g_tilde = sycl::fmax(0.0f, g_t - (*tau_p));
            const float scale = alpha * (*gamma_p) * g_tilde;
            if (scale == 0.0f) return;

            for (size_t o = tid; o < dm; o += kWg) {
              const float hv = load_h(h_dev, base + o * step);
              store_h(h_dev, base + o * step, hv + scale * vr[o]);
            }
          });
    });
  }
}

void GraftLayer::apply_layer1_device(int rank, sycl::queue &q, float *h_dev, int rows) {
  apply_layer1_device_impl<float>(rank, q, h_dev, rows);
}

void GraftLayer::apply_layer1_device(int rank, sycl::queue &q, sycl::ext::oneapi::bfloat16 *h_dev, int rows) {
  apply_layer1_device_impl<sycl::ext::oneapi::bfloat16>(rank, q, h_dev, rows);
}

void GraftLayer::apply_layer1(sycl::queue &q, float *h_dev, int rows) {
  upload_staged(0, q, rows);
  apply_layer1_device_impl<float>(0, q, h_dev, rows);
}

void GraftLayer::apply_layer1(sycl::queue &q, sycl::ext::oneapi::bfloat16 *h_dev, int rows) {
  upload_staged(0, q, rows);
  apply_layer1_device_impl<sycl::ext::oneapi::bfloat16>(0, q, h_dev, rows);
}

template <typename T>
void GraftLayer::apply_prefill_tiled_impl(std::span<T *const> h_devs, int total_rows) {
  if (total_rows <= 0 || alpha_ == 0.0f) return;
  if (h_devs.size() != ranks_.size())
    throw std::invalid_argument("engram_graft: apply_prefill_tiled h_devs count must match num_ranks");
  if (total_rows != staged_total_rows_ ||
      staged_ids_.size() != static_cast<size_t>(total_rows) * static_cast<size_t>(Layer1Hasher::kHashCols) ||
      staged_valid_.size() != static_cast<size_t>(total_rows))
    throw std::invalid_argument("engram_graft: apply_prefill_tiled staging mismatch vs begin_prefill_chunk");

  const size_t row_stride = static_cast<size_t>(hc_streams_) * static_cast<size_t>(meta_.d_model);
  for (int off = 0; off < total_rows; off += max_rows_) {
    const int tile = std::min(max_rows_, total_rows - off);
    upload_staged_all(tile);
    const int next_off = off + tile;
    if (next_off < total_rows) {
      // Wait for tiny tile H2D copy to complete before overlapping next tile's CPU gather with current tile's GPU kernels.
      wait_upload_events();
      const int next_tile = std::min(max_rows_, total_rows - next_off);
      begin_prefetch_ids(
          std::span<const int64_t>(staged_ids_.data() + static_cast<size_t>(next_off) * Layer1Hasher::kHashCols,
                                   static_cast<size_t>(next_tile) * Layer1Hasher::kHashCols),
          std::span<const uint8_t>(staged_valid_.data() + static_cast<size_t>(next_off),
                                   static_cast<size_t>(next_tile)),
          next_tile);
    }
    for (size_t c = 0; c < ranks_.size(); ++c) {
      T *tile_ptr = h_devs[c] + static_cast<size_t>(off) * row_stride;
      apply_layer1_device_impl<T>(static_cast<int>(c), *ranks_[c].q, tile_ptr, tile);
    }
  }
}

void GraftLayer::apply_prefill_tiled(std::span<float *const> h_devs, int total_rows) {
  apply_prefill_tiled_impl<float>(h_devs, total_rows);
}

void GraftLayer::apply_prefill_tiled(std::span<sycl::ext::oneapi::bfloat16 *const> h_devs, int total_rows) {
  apply_prefill_tiled_impl<sycl::ext::oneapi::bfloat16>(h_devs, total_rows);
}

}  // namespace xenithium::engram_graft
