// SPDX-License-Identifier: Apache-2.0
// Clean-room B-Line Mini (Inkling-2-Mini) 30.93M Q8 1-Loop Self-Speculative LoRA Adapter.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include <sycl/sycl.hpp>

#include "xenithium/arch/inkling2/config.hpp"

namespace xenithium::arch::inkling2 {

using bf16 = sycl::ext::oneapi::bfloat16;

class SelfSpecLoRA {
 public:
  static constexpr int kStartLayer = 6;
  static constexpr int kEndLayer = 24;
  static constexpr int kNumLayers = kEndLayer - kStartLayer;  // 18 post-prelude layers
  static constexpr int kMaxRank = 64;
  static constexpr int kGroupA = 32;
  static constexpr int kArgmaxGroups = 128;

  struct Q8MatA {
    int8_t *q = nullptr;       // [rank, in_dim]
    sycl::half *s = nullptr;   // [rank, in_dim / 32]
    int rank = 0;
    int in_dim = 0;
  };
  struct Q8MatB {
    int8_t *q = nullptr;       // [rank, out_dim] transposed for 100% coalesced subgroup reads!
    float *s = nullptr;        // [out_dim] (includes alpha / rank scaling!)
    int out_dim = 0;
    int rank = 0;
  };
  struct Module {
    Q8MatA a;
    Q8MatB b;
  };
  struct LayerMod {
    Module wq_du;
    Module gate_attn;
    Module wk_dv;
    Module wv_dv;
    Module wo_ud;
    Module mlp_gate;
    Module mlp_out;
  };

  static std::unique_ptr<SelfSpecLoRA> load(const std::string &path, const Config &cfg, sycl::queue &q);

  ~SelfSpecLoRA();
  SelfSpecLoRA(const SelfSpecLoRA &) = delete;
  SelfSpecLoRA &operator=(const SelfSpecLoRA &) = delete;

  bool has_layer(int layer) const noexcept { return layer >= kStartLayer && layer < kEndLayer; }
  const LayerMod &layer(int layer) const { return layers_[layer - kStartLayer]; }
  size_t vram_bytes() const noexcept { return vram_bytes_; }
  int default_max_draft() const noexcept { return default_max_draft_; }
  float conf_tau() const noexcept { return conf_tau_; }
  float cum_tau() const noexcept { return cum_tau_; }

  // 1-row LoRA delta kernels (SYCL step-graph safe, power-of-2 WG sizes, coalesced B):
  void add_f32(const bf16 *x_bf16, const Module &m, float *dst_f32, int dst_col_off = 0) const;
  void add_bf16(const bf16 *x_bf16, const Module &m, bf16 *dst_bf16) const;

  // Fused pair LoRA deltas (halves kernel launches for wq+gate and wk+wv):
  void add_pair_f32(const bf16 *x0_bf16, const Module &m0, float *dst0_f32, int off0,
                    const bf16 *x1_bf16, const Module &m1, float *dst1_f32, int off1) const;

  // 2-stage 128-WG online-softmax argmax+confidence (SYCL step-graph safe!):
  void launch_argmax_and_conf(const float *d_logits, int unpadded_vocab) const;
  std::pair<int32_t, float> read_argmax_and_conf() const;
  std::pair<int32_t, float> argmax_and_conf(const float *d_logits, int unpadded_vocab) const;

 private:
  SelfSpecLoRA() = default;

  sycl::queue *q_ = nullptr;
  LayerMod layers_[kNumLayers] = {};
  float *d_mid_ = nullptr;          // [2 * kMaxRank] F32 scratch
  float *d_part_max_ = nullptr;     // [kArgmaxGroups]
  int32_t *d_part_idx_ = nullptr;   // [kArgmaxGroups]
  float *d_part_sum_ = nullptr;     // [kArgmaxGroups]
  int32_t *d_tok_out_ = nullptr;    // [1]
  float *d_conf_out_ = nullptr;     // [1]
  int32_t *h_tok_out_ = nullptr;    // pinned [1]
  float *h_conf_out_ = nullptr;     // pinned [1]
  size_t vram_bytes_ = 0;
  int default_max_draft_ = 8;
  float conf_tau_ = 0.85f;
  float cum_tau_ = 0.60f;
};

// Host-testable Q8 quantization helpers
void quantize_q8_g32_host(const uint16_t *bf16_w, int rows, int cols, int8_t *out_q, float *out_s);
void quantize_q8_per_row_host(const uint16_t *bf16_w, int rows, int cols, float scale_mul, int8_t *out_q, float *out_s);

}  // namespace xenithium::arch::inkling2
