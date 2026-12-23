// SPDX-License-Identifier: Apache-2.0
// B-Line v1.5 Clean-Room Cross-Model Engram Grafting — SYCL GPU Layer-1 Runtime & Async Prefetch.
//
// Graph-safe Layer-1 Engram graft executor for Intel Arc Pro B70 / B60 (SYCL / Level Zero):
//   * Supports TP1, TP2, and TP4 replicated residual streams via multi-queue rank state while
//     sharing a single host RowCache, donor tokenizer, slot tracker, and pinned staging buffer.
//   * Device-side mutable `alpha_dev_` & `tau_dev_` scalars keep SYCL verify graphs constant when
//     toggling `--engram-graft-alpha` (zero graph re-recording).
//   * Gate 1 exact bypass: when `*alpha_dev_ == 0.0f` or `valid_t == 0`, the kernel writes zero
//     bytes to `h_dev` (bit-exact `max |dlogit| == 0.000000`).
//   * Supports both single-stream models (Muse-Glimmer-1.5-30B, `d_model=6656`, `hc_streams=1`,
//     Planar) and multi-stream mHC models (NemoChonk-Nano-95B-A7B, `d_model=3072`, `hc_streams=3`,
//     Planar in TP / Interleaved in non-TP, mutating ONLY `mhc_target_stream`).
//   * Persistent background prefetch thread overlaps CPU `GraftRowStore::gather_layer1` into
//     pinned host staging with GPU `embed + Layer 0`, plus tiled prefill for arbitrary chunk sizes.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <sycl/sycl.hpp>

#include "engram_graft/graft_adapter.hpp"
#include "engram_graft/graft_plan.hpp"
#include "engram_graft/slot_tracker.hpp"
#include "engram_graft/utf8_bridge.hpp"
#include "xenithium/kernels/gemm/dense.hpp"

namespace xenithium::engram_graft {

enum class StreamLayout : uint8_t {
  Planar = 0,       // [rows, hc_streams, d_model] (Muse hc=1, NemoChonk TP hc=3)
  Interleaved = 1,  // [rows, d_model, hc_streams] (NemoChonk non-TP hc=3)
};

struct GraftLayerConfig {
  std::string adapter_path;
  std::string tables_dir;
  float alpha = 1.0f;
  float tau_override = -1.0f;  // -1.0f = use adapter's calibrated tau
  int max_rows = 64;           // pre-allocated staging tile capacity (>= 16 for verify trees)
  int hc_streams = 1;          // 1 for Muse, 3 for NemoChonk
  StreamLayout layout = StreamLayout::Planar;
  ds41::engram::CacheConfig cache_cfg{};
};

class GraftLayer {
 public:
  using DonorEncodeFn = std::function<std::vector<int32_t>(std::string_view)>;

  // Multi-rank TP constructor (one queue per TP card; shares one host RowCache + staging buffer).
  GraftLayer(const std::vector<sycl::queue *> &queues,
             const GraftAdapter &adapter,
             std::shared_ptr<GraftRowStore> row_store,
             std::shared_ptr<Layer1Hasher> hasher,
             int max_rows,
             int hc_streams,
             float initial_alpha = 1.0f,
             float tau_override = -1.0f,
             StreamLayout layout = StreamLayout::Planar,
             std::shared_ptr<text::Tokenizer> donor_tok = nullptr);

  // Single-card convenience constructor.
  GraftLayer(sycl::queue &q,
             const GraftAdapter &adapter,
             std::shared_ptr<GraftRowStore> row_store,
             std::shared_ptr<Layer1Hasher> hasher,
             int max_rows,
             int hc_streams,
             float initial_alpha = 1.0f,
             float tau_override = -1.0f,
             StreamLayout layout = StreamLayout::Planar,
             std::shared_ptr<text::Tokenizer> donor_tok = nullptr);

  // Convenience factory loading adapter + Layer-1 plan/RowCache + hasher + donor tokenizer.
  static std::unique_ptr<GraftLayer> open(const std::vector<sycl::queue *> &queues, const GraftLayerConfig &cfg);
  static std::unique_ptr<GraftLayer> open(sycl::queue &q, const GraftLayerConfig &cfg);

  ~GraftLayer();
  GraftLayer(const GraftLayer &) = delete;
  GraftLayer &operator=(const GraftLayer &) = delete;

  // Graph-constant control scalar updates (copies 4 bytes to every TP rank).
  void set_alpha(float alpha);
  void set_tau(float tau);

  float alpha() const noexcept { return alpha_; }
  float tau() const noexcept { return tau_; }
  int max_rows() const noexcept { return max_rows_; }
  int hc_streams() const noexcept { return hc_streams_; }
  int num_ranks() const noexcept { return static_cast<int>(ranks_.size()); }
  StreamLayout layout() const noexcept { return layout_; }
  const GraftAdapterMeta &meta() const noexcept { return meta_; }
  uint64_t device_bytes() const noexcept { return device_bytes_; }
  uint64_t host_pinned_bytes() const noexcept { return host_pinned_bytes_; }

  // Slot, snapshot & tokenizer bridge lifecycle (called by Muse / NemoChonk models).
  void init_slots(int num_slots, int snap_capacity) { tracker_.init_slots(num_slots, snap_capacity); }
  void bind_recipient_tokenizer(const text::Tokenizer *recip_tok) noexcept {
    tracker_.bind_recipient_tokenizer(recip_tok);
  }
  void reset_slot(int slot) { tracker_.reset_slot(slot); }
  void copy_slot(int dst_slot, int src_slot) { tracker_.copy_slot(dst_slot, src_slot); }
  void snap_save(int slot, int snap_id) { tracker_.snap_save(slot, snap_id); }
  void snap_restore(int slot, int snap_id) { tracker_.snap_restore(slot, snap_id); }
  void snap_fork(int dst_slot, int snap_id) { tracker_.snap_fork(dst_slot, snap_id); }
  void snap_free(int snap_id) { tracker_.snap_free(snap_id); }
  void commit_verify(int slot, int32_t accepted_node) { tracker_.commit_verify(slot, accepted_node); }

  // High-level forward-pass hooks launched BEFORE Layer 0:
  //   * `begin_prefill_chunk`: advances `slot`'s causal bridge over `tokens[0..n-1]`, saves full
  //     chunk IDs for tiled prefill if `n > max_rows_`, and launches async gather for Tile 0.
  //   * `begin_step_batch`: advances each active slot by 1 token and launches async gather.
  //   * `begin_verify_segments`: evaluates chain/tree verify batches (stashing per-slot trees
  //     until `commit_verify`) and launches async gather.
  void begin_prefill_chunk(int slot, const int32_t *tokens, int n);
  void begin_step_batch(std::span<const int> slots, const int32_t *tokens);
  void begin_verify_segments(std::span<const int> seg_slots,
                             std::span<const int> seg_lens,
                             const int32_t *all_tokens,
                             std::span<const int *const> seg_parents);

  // Direct host staging helper (for unit tests).
  void stage_rows_direct(int rows,
                         std::span<const uint8_t> fp8_w,
                         std::span<const uint8_t> fp8_s,
                         std::span<const uint8_t> valid_flags);

  // Low-level async CPU Layer-1 row gather on persistent background worker.
  void begin_prefetch_ids(std::span<const int64_t> row_ids,
                          std::span<const uint8_t> valid_flags,
                          int rows);

  // Tree-aware async prefetch (standalone helper).
  TreeBridgeBatch begin_prefetch_tree(const CausalUtf8Bridge &base_state,
                                      std::span<const std::string_view> token_bytes_per_row,
                                      std::span<const int32_t> parents,
                                      const DonorEncodeFn &encode_donor);

  // Wait for any in-flight background prefetch to finish populating pinned host staging.
  void wait_prefetch();

  // Wait for background prefetch and copy staged FP8 rows from fixed pinned host staging to
  // rank `rank`'s (or all ranks') fixed device staging buffers. Call BEFORE graph replay in
  // graph mode, or right before `apply_layer1_device` in eager mode.
  void upload_staged(int rank, sycl::queue &q, int rows);
  void upload_staged_all(int rows);

  // Pure device-only Layer-1 graft kernels (100% SYCL command-graph capturable!).
  // Assumes `upload_staged` / `upload_staged_all` has already populated `dev_fp8_*` for `rows`.
  void apply_layer1_device(int rank, sycl::queue &q, float *h_dev, int rows);
  void apply_layer1_device(int rank, sycl::queue &q, sycl::ext::oneapi::bfloat16 *h_dev, int rows);

  // Combined eager upload + device apply on rank 0 (backward-compatible single-card convenience).
  void apply_layer1(sycl::queue &q, float *h_dev, int rows);
  void apply_layer1(sycl::queue &q, sycl::ext::oneapi::bfloat16 *h_dev, int rows);

  // Tiled eager Layer-1 graft across all TP ranks for arbitrary prefill chunk size `total_rows`
  // (using the chunk IDs staged by `begin_prefill_chunk`). Overlaps tile `t+1` CPU gather with
  // tile `t` GPU compute while guaranteeing zero data races on pinned host staging.
  void apply_prefill_tiled(std::span<float *const> h_devs, int total_rows);
  void apply_prefill_tiled(std::span<sycl::ext::oneapi::bfloat16 *const> h_devs, int total_rows);

  const uint8_t *pinned_fp8_w() const noexcept { return host_fp8_w_; }
  const uint8_t *pinned_fp8_s() const noexcept { return host_fp8_s_; }
  const uint8_t *pinned_valid() const noexcept { return host_valid_; }

 private:
  struct DeviceRank {
    sycl::queue *q = nullptr;
    float *norm_e_d = nullptr;
    sycl::ext::oneapi::bfloat16 *w_val_d = nullptr;
    sycl::ext::oneapi::bfloat16 *w_key_d = nullptr;
    uint16_t *w_kv_packed_d = nullptr;
    kernels::DenseWeights w_kv_packed{};
    float *norm_h_d = nullptr;
    float *norm_k_d = nullptr;
    float *alpha_dev = nullptr;
    float *tau_dev = nullptr;
    float *gamma_dev = nullptr;
    float *bias_dev = nullptr;
    uint8_t *dev_fp8_w = nullptr;
    uint8_t *dev_fp8_s = nullptr;
    uint8_t *dev_valid = nullptr;
    float *dev_e_norm = nullptr;
    sycl::ext::oneapi::bfloat16 *dev_e_norm_bf16 = nullptr;
    float *dev_k = nullptr;
    float *dev_v = nullptr;
    float *dev_kv = nullptr;
  };

  sycl::event run_dequant_and_proj(const DeviceRank &R, sycl::queue &q, int rows);
  void begin_prefetch_windows(std::vector<std::string> &&windows,
                              std::vector<uint8_t> &&valid_flags,
                              int rows);
  template <typename T>
  void apply_layer1_device_impl(int rank, sycl::queue &q, T *h_dev, int rows);
  template <typename T>
  void apply_prefill_tiled_impl(std::span<T *const> h_devs, int total_rows);

  void wait_upload_events();
  void worker_loop();
  void release_buffers() noexcept;

  std::vector<DeviceRank> ranks_;
  GraftAdapterMeta meta_{};
  std::shared_ptr<GraftRowStore> row_store_;
  std::shared_ptr<Layer1Hasher> hasher_;
  std::shared_ptr<text::Tokenizer> donor_tok_;
  GraftSlotTracker tracker_;
  bool use_xmx_dense_ = false;
  int max_rows_ = 64;
  int buf_rows_ = 64;  // max_rows_ rounded up to multiple of 64 for XMX dense_gemm row_shape
  int hc_streams_ = 1;
  int target_stream_ = 0;
  StreamLayout layout_ = StreamLayout::Planar;
  float alpha_ = 1.0f;
  float tau_ = 0.5f;
  uint64_t device_bytes_ = 0;
  uint64_t host_pinned_bytes_ = 0;

  // Shared fixed pinned host staging (allocated on rank 0 context, readable by all rank queues)
  uint8_t *host_fp8_w_ = nullptr;
  uint8_t *host_fp8_s_ = nullptr;
  uint8_t *host_valid_ = nullptr;

  // Upload completion events so subsequent `begin_prefetch_ids` never overwrites in-flight host staging
  std::vector<sycl::event> last_upload_events_;

  // Prepared IDs/valid flags for the active forward call (prefill chunks may exceed max_rows_)
  std::vector<int64_t> staged_ids_;
  std::vector<uint8_t> staged_valid_;
  std::vector<std::string> staged_windows_;
  int staged_total_rows_ = 0;

  // Persistent background prefetch worker state (zero per-step thread spawn)
  std::mutex pf_mu_;
  std::condition_variable pf_cv_;
  std::thread pf_thread_;
  bool pf_stop_ = false;
  bool pf_busy_ = false;
  bool pf_has_job_ = false;
  bool pf_use_windows_ = false;
  std::string pf_err_;
  int pf_rows_ = 0;
  std::vector<int64_t> pf_ids_;
  std::vector<std::string> pf_windows_;
  std::vector<uint8_t> pf_valid_;
};

}  // namespace xenithium::engram_graft
