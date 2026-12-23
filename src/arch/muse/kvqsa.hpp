// SPDX-License-Identifier: Apache-2.0
// Clean-room Muse-Glimmer-1.5-30B 13-Global-Layer KVQSA Sparse Attention Indexer.
// Matches B-Line's native `trained_qsa` 4-token-block format (F32 safetensors, NoPE rope_theta=0)
// and produces `kernels::GqaTrainedPrefill` page/mask plans consumed directly by `gqa_attn_fa_muse`.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>

#include "xenithium/arch/muse/config.hpp"
#include "xenithium/kernels/attention/gqa.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::muse {

class MuseKvQsa {
 public:
  static constexpr int kHeads = 4;
  static constexpr int kDim = 128;
  static constexpr int kBlockSize = 4;
  static constexpr int kPageSize = 64;
  static constexpr int kRawRing = 64;
  static constexpr int kMaxDecodeRows = 32;
  static constexpr int kMaxSegments = 16;

  struct CommitItem {
    int32_t slot = 0;
    int32_t row_offset = 0;
    int32_t n_acc = 0;
    int32_t n_closed = 0;
    int64_t p0 = 0;
    int64_t b_first = 0;
    const int32_t *path_d = nullptr;
  };

  MuseKvQsa() = default;
  ~MuseKvQsa();
  MuseKvQsa(const MuseKvQsa &) = delete;
  MuseKvQsa &operator=(const MuseKvQsa &) = delete;

  // Load 13-global-layer F32 safetensors (file or directory containing muse_kvqsa_13global.safetensors),
  // validate all 65 tensors/shapes/finiteness, pack BF16 weights on all cards, and allocate block-key caches.
  static std::unique_ptr<MuseKvQsa> load(const std::string &path, const Config &cfg, Fabric &fab,
                                         int64_t max_ctx, int num_slots, int rows_max,
                                         int top_k_blocks, int64_t min_sparse_pos);

  // Global-layer index (0..n_global-1) for model layer `l`, or -1 if `l` is a sliding-window layer.
  int global_index(int layer) const;
  int n_global() const { return n_global_; }
  int top_k_blocks() const { return top_k_; }
  int64_t min_sparse_pos() const { return min_sparse_pos_; }
  size_t vram_bytes_per_card() const { return vram_bytes_per_card_; }

  // Prefill path (cnt >= 1): project K only ([128, H]), RMSNorm, update seam ring, and pool complete 4-token blocks into k_blk.
  void prefill_keys(int card, sycl::queue &q, int gi, int slot, int64_t pos0, int cnt,
                    const sycl::ext::oneapi::bfloat16 *xn);

  // Decode / verify path (1 <= cnt <= 32, single slot): project [Q0..Q3|K], norm, stage/commit K,
  // score all complete prior blocks, select top-K blocks per row via on-GPU radix histogram, and compact pages/masks.
  // Returns a GqaTrainedPrefill descriptor pointing to device-resident buffers valid until the next decode_plan on this card.
  kernels::GqaTrainedPrefill decode_plan(int card, sycl::queue &q, int gi, int slot,
                                         const int32_t *pos_word_d, int cnt,
                                         const sycl::ext::oneapi::bfloat16 *xn,
                                         bool is_speculative);

  // Multi-slot decode / verify path (1 <= n_segs <= 16, 1 <= seg_m <= 16, cnt = n_segs * seg_m <= 32):
  // Batches Q/K projection, per-slot K staging/flushing, Xe2 FP16 XMX DPAS scoring across each segment's
  // own slot k_blk, 8-way SLM histogram, threshold, mask packing, and page compaction.
  // 100% SYCL step-graph safe: reads per-segment (pos0, slot) from device-resident seg_rec_d.
  kernels::GqaTrainedPrefill decode_plan_multi(int card, sycl::queue &q, int gi,
                                               const int32_t *seg_rec_d, int n_segs, int seg_m,
                                               const sycl::ext::oneapi::bfloat16 *xn,
                                               bool is_speculative);

  // Commit accepted speculative (chain or tree) path `path_d[0..n_acc-1]` from staged K into k_raw_ring and flush
  // any newly completed 4-token blocks into k_blk for ALL global layers on `card`.
  void commit_accepted(int card, sycl::queue &q, int slot, int64_t p0, const int32_t *path_d, int n_acc);

  // Batched commit across 1..kMaxSegments slots and ALL global layers on `card` in 2 kernel launches total.
  void commit_accepted_batch(int card, sycl::queue &q, const CommitItem *items, int n_items);

  // Fork/copy a slot's block-key cache and seam ring (mirrors EngineModel::copy_global_kv).
  void copy_slot(int card, sycl::queue &q, int dst_slot, int src_slot, int64_t pos_limit);

 private:
  struct CardData {
    sycl::queue *q = nullptr;
    std::vector<void *> w_qk_buf;     // [n_global] packed BF16 [640, hidden]
    std::vector<void *> w_k_buf;      // [n_global] packed BF16 [128, hidden]
    std::vector<kernels::DenseWeights> w_qk;
    std::vector<kernels::DenseWeights> w_k;
    std::vector<float *> norms;       // [n_global] [3 * 128] = q_norm, k_norm, k_block_norm
    std::vector<sycl::half *> k_blk;  // [n_global] [slots * max_blocks * 128] FP16
    std::vector<float *> k_raw_ring;  // [n_global] [slots * 64 * 128] FP32
    std::vector<float *> k_stage;     // [n_global] [32 * 128] FP32 (verify staging)

    // Per-card scratch shared across global layers
    float *proj_f = nullptr;          // [rows_max * 640] FP32
    sycl::half *q_h = nullptr;        // [32 * 4 * 128] FP16
    float *scores = nullptr;          // [32 * max_blocks] FP32
    int32_t *plan_pages = nullptr;    // [kMaxSegments * max_pages] int32
    int32_t *plan_counts = nullptr;   // [kMaxSegments] int32
    uint16_t *plan_masks = nullptr;   // [32 * max_pages] uint16
    uint32_t *page_used = nullptr;    // [kMaxSegments * max_pages] uint32
    uint32_t *global_hist = nullptr;  // [32 * 256] uint32 fused score histogram
    uint32_t *thresh_meta = nullptr;  // [32 * 3] uint32 (thresh8, tie_budget, tie_counter)
    // Device pointer tables & commit staging for 2-kernel batched multi-slot commit across all global layers
    float **k_stage_ptrs = nullptr;      // [n_global]
    float **k_ring_ptrs = nullptr;       // [n_global]
    sycl::half **k_blk_ptrs = nullptr;   // [n_global]
    float **norms_ptrs = nullptr;        // [n_global]
    CommitItem *commit_h = nullptr;      // [kMaxSegments] pinned host
    CommitItem *commit_d = nullptr;      // [kMaxSegments] device
  };

  int hidden_ = 0;
  float eps_ = 1e-5f;
  int n_global_ = 0;
  int num_slots_ = 0;
  int rows_max_ = 0;
  int max_blocks_ = 0;
  int max_pages_ = 0;
  int top_k_ = 512;
  int64_t min_sparse_pos_ = 4096;
  size_t vram_bytes_per_card_ = 0;
  std::vector<int> layer_to_global_;
  std::vector<int> global_layers_;
  std::vector<CardData> cards_;
};

}  // namespace xenithium::arch::muse
