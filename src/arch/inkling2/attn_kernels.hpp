#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace xenithium::arch::inkling2 {

using bf16 = sycl::ext::oneapi::bfloat16;

enum class KvMode : uint8_t { int8 = 0, int4 = 1 };

// Device-resident sparse top-K 4-token block plan for Inkling-2 global visits (value-captured in SYCL graphs).
struct QsaPlan {
  const int32_t *blocks = nullptr;  // [rows, pitch] selected prior 4-token block indices
  const int32_t *counts = nullptr;  // [rows] number of selected blocks (< 0 => dense fallback)
  int pitch = 0;
};

// Write K/V [rows, kv_heads, head_dim] bf16 into KV cache at positions [pos0, pos0 + rows).
// For local visits (ring_cap == 1024): slot index is (pos % ring_cap).
// For global visits (ring_cap == max_seq): slot index is pos.
// KvMode::int8: k_q/v_q are int8_t [cap, kv_heads, 128], k_s/v_s are half [cap, kv_heads].
// KvMode::int4: k_q/v_q are uint8_t [cap, kv_heads, 64] (WHT64 on K, raw on V), k_s/v_s are half [cap, kv_heads, 2].
sycl::event k_kv_write(sycl::queue &q, const bf16 *k_in, const bf16 *v_in,
                       void *k_q, sycl::half *k_s, void *v_q, sycl::half *v_s,
                       int rows, int kv_heads, int head_dim, int pos0, int cap, bool is_local, KvMode kv_mode, const int32_t *pos0_dev = nullptr);

// Exact Inkling-2 FlashAttention (supports both Decode/Verify rows=1..16 with PR #89 Split-K AND Prefill rows>16!):
//   q: [rows, heads, head_dim] bf16 (WHT64-transformed if kv_mode == int4)
//   rel_logits: [rows, heads, rel_extent] bf16 (distance d = q_pos - k_pos for 0 <= d < rel_extent)
//   gate: [rows, heads, head_dim] float32 (pre-sigmoid output gate)
//   sink: [rows, heads] float32 (learned per-head attention sink logit)
//   parent: optional [rows] int32 tree parent indices (nullptr = causal chain pos0..pos0+rows-1)
//   out: [rows, heads, head_dim] bf16 = attn_out * sigmoid(gate) * sigmoid(lse - sink)
//   split_buf: scratch [rows * heads * max_splits * (head_dim + 2)] float32 for Split-K global decode.
sycl::event k_inkling_attention(sycl::queue &q, const bf16 *q_in, const bf16 *rel_logits,
                                const float *gate, const float *sink,
                                const void *k_q, const sycl::half *k_s,
                                const void *v_q, const sycl::half *v_s,
                                const int32_t *parent_dev,
                                bf16 *out, float *split_buf, int max_splits,
                                int rows, int heads, int kv_heads, int head_dim, int rel_extent,
                                int pos0, int cap, bool is_local, KvMode kv_mode, const int32_t *pos0_dev = nullptr, int gate_stride = 0, int gate_col_off = 0, int force_nsplit = 0, const QsaPlan *qsa = nullptr);

}  // namespace xenithium::arch::inkling2
