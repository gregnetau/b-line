#pragma once
// Native DFlare / DSpark (mtp/dflare.safetensors) parallel drafter for Inkling-2-Mini.
// 3-layer cross-attn transformer (full-precision sycl::sin/cos NeoX RoPE theta=1e6, QK-Norm)
// + recurrent rank-256 Inkling2MarkovHead folded into target lm_head at load time.

#include <cstdint>
#include <memory>
#include <string>
#include <sycl/sycl.hpp>
#include <vector>

#include "xenithium/arch/inkling2/config.hpp"
#include "xenithium/kernels/gemm/dense.hpp"

namespace xenithium::arch::inkling2 {

using bf16 = sycl::ext::oneapi::bfloat16;

class DFlare {
 public:
  DFlare(sycl::queue &q, const Config &cfg, const std::string &mtp_path,
         const uint8_t *emb_q8_dev, const bf16 *embed_norm_dev,
         const std::vector<uint16_t> &unembed_bf16_host,
         const kernels::DenseWeights &shared_lm_head,
         int slots, int max_ctx, bool int4_weights, bool stream_l2);
  ~DFlare();

  DFlare(const DFlare &) = delete;
  DFlare &operator=(const DFlare &) = delete;

  bool ready() const { return ready_; }
  int max_depth() const { return block_size_ - 1; }  // 7

  void reset_slot(int slot);

  // Store target context features (4 taps * hidden bf16 per token) for positions [pos0, pos0 + n_tok) into draft KV!
  // taps_dev: [n_tok, 4, hidden] bf16 on device.
  void ingest_context(int slot, const bf16 *taps_dev, int pos0, int n_tok);

  // Propose `depth` (<= 7) draft tokens starting from anchor token `anchor_tok` at `anchor_pos`
  // using the last accepted token`s 4-tap target features `last_taps_dev` ([4, hidden] bf16).
  std::vector<int32_t> draft(int slot, int32_t anchor_tok, int anchor_pos, const bf16 *last_taps_dev, int depth);

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
  bool ready_ = false;
  int block_size_ = 8;
};

}  // namespace xenithium::arch::inkling2
