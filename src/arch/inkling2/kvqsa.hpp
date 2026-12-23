// SPDX-License-Identifier: Apache-2.0
// Clean-room B-Line Mini (Inkling-2-Mini) 8-Global-Visit KVQSA Sparse Attention Indexer.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>

#include "attn_kernels.hpp"
#include "xenithium/arch/inkling2/config.hpp"
#include "xenithium/kernels/gemm/dense.hpp"

namespace xenithium::arch::inkling2 {

class InklingKvQsa {
 public:
  static constexpr int kNumGlobal = 8;
  static constexpr int kHeads = 4;
  static constexpr int kDim = 128;
  static constexpr int kBlockSize = 4;
  static constexpr int kRawRing = 64;
  static constexpr int kMaxDecodeRows = 32;
  static constexpr int kMaxSelBlocks = 2048;

  struct GlobalSpec {
    int layer;
    int pass;
  };
  static constexpr GlobalSpec kGlobals[kNumGlobal] = {
      {5, 0}, {11, 0}, {17, 0}, {11, 1}, {17, 1}, {11, 2}, {17, 2}, {23, 0},
  };

  static int global_index_of(int layer, int pass) noexcept {
    for (int gi = 0; gi < kNumGlobal; ++gi) {
      if (kGlobals[gi].layer == layer && kGlobals[gi].pass == pass) return gi;
    }
    return -1;
  }

  static std::unique_ptr<InklingKvQsa> load(const std::string &path, const Config &cfg, sycl::queue &q,
                                            int max_ctx, int num_slots, int rows_max, int top_k_blocks,
                                            int min_sparse_pos = 2048);

  ~InklingKvQsa();
  InklingKvQsa(const InklingKvQsa &) = delete;
  InklingKvQsa &operator=(const InklingKvQsa &) = delete;

  int top_k_blocks() const { return top_k_; }
  int min_sparse_pos() const { return min_sparse_pos_; }
  int max_blocks() const { return max_blocks_; }
  size_t vram_bytes() const { return vram_bytes_; }

  // Reset per-slot raw ring (optional; begin() resets slot pos so blocks are overwritten cleanly).
  void reset_slot(int slot);

  // Prefill path (rows > 0): project K from x_k, RMSNorm, pool closed 4-token blocks into k_blk[gi][slot].
  void prefill_keys(int gi, int slot, int pos0, int rows, const bf16 *x_k);

  // Decode / verify path (1 <= rows <= kMaxDecodeRows, SYCL step-graph safe via dynamic pos_word_d):
  //   x_q: [rows, hidden] BF16 (attention query normalized input)
  //   x_k: [rows, hidden] BF16 (attention key normalized input; distinct from x_q on global visits!)
  //   Returns QsaPlan by value for direct capture into k_inkling_attention.
  QsaPlan decode_plan(int gi, int slot, const int32_t *pos_word_d, int rows,
                      const bf16 *x_q, const bf16 *x_k, bool is_speculative);

  // Batched 2-kernel commit across ALL 8 global visits after speculative verification accepts n_acc rows.
  void commit_accepted(int slot, int pos0, int n_acc);

 private:
  InklingKvQsa() = default;

  sycl::queue *q_ = nullptr;
  int hidden_ = 2304;
  int num_slots_ = 1;
  int rows_max_ = 512;
  int max_blocks_ = 0;
  int top_k_ = 512;
  int min_sparse_pos_ = 2048;
  float eps_ = 1e-6f;
  size_t vram_bytes_ = 0;

  // Per-global-visit weights & KV-indexer state (8 global visits)
  uint16_t *w_q_buf_[kNumGlobal] = {};
  uint16_t *w_k_buf_[kNumGlobal] = {};
  kernels::DenseWeights w_q_[kNumGlobal] = {};
  kernels::DenseWeights w_k_[kNumGlobal] = {};
  float *norms_[kNumGlobal] = {};        // [3 * 128] F32: q_norm, k_norm, k_block_norm
  sycl::half *k_blk_[kNumGlobal] = {};   // [num_slots, max_blocks, 128] FP16
  float *k_raw_ring_[kNumGlobal] = {};   // [num_slots, 64, 128] FP32
  float *k_stage_[kNumGlobal] = {};      // [kMaxDecodeRows, 128] FP32

  // Device pointer tables for 2-kernel commit_accepted across all 8 global visits
  float **k_stage_ptrs_ = nullptr;
  float **k_ring_ptrs_ = nullptr;
  sycl::half **k_blk_ptrs_ = nullptr;
  float **norms_ptrs_ = nullptr;

  // Shared scratch buffers
  float *proj_q_ = nullptr;              // [kMaxDecodeRows, 512] F32
  float *proj_k_ = nullptr;              // [rows_max, 128] F32
  sycl::half *q_h_ = nullptr;            // [kMaxDecodeRows, 4, 128] FP16
  float *scores_ = nullptr;              // [kMaxDecodeRows, max_blocks] F32
  uint32_t *global_hist_ = nullptr;      // [kMaxDecodeRows, 256] U32
  uint32_t *thresh_meta_ = nullptr;      // [kMaxDecodeRows, 4] U32: {th, tie_budget, tie_ctr, out_ctr}
  int32_t *sel_blocks_ = nullptr;        // [kMaxDecodeRows, kMaxSelBlocks] I32
  int32_t *sel_counts_ = nullptr;        // [kMaxDecodeRows] I32 (-1 = dense fallback)
};

}  // namespace xenithium::arch::inkling2
