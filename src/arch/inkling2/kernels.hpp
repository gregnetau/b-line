#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace xenithium::arch::inkling2 {

using bf16 = sycl::ext::oneapi::bfloat16;

// Embed lookup from block-32 Q8_0 (or BF16) table + embed_norm (RMSNorm eps=1e-6) -> out [rows, H] bf16.
sycl::event k_embed_q8_norm(sycl::queue &q, const int32_t *ids, const uint8_t *emb_q8, const bf16 *norm_w,
                            bf16 *out, int rows, int hidden, float eps);

// Standard RMSNorm: out[r, c] = bf16(x[r, c] * rsqrt(mean(x^2) + eps) * w[c]).
sycl::event k_rmsnorm_bf16(sycl::queue &q, const bf16 *x, const bf16 *w, bf16 *out, int rows, int hidden, float eps);

// Exact Inkling-2 FP32 AttnRes normalized-value block-stack mix:
//   sources = [stack[0], ..., stack[n_stack-1], last (+ addend)] (all bf16 [T, H]),
//   queries = [Q, H] fp32 (PRE-SCALED by H^-0.5!).
//   If out_bf16 != nullptr and norm_w != nullptr: applies RMSNorm(mix, norm_w[q], eps) -> out_bf16 [Q, T, H].
//   Else writes raw fp32 mix -> out_f32 [Q, T, H].
sycl::event k_attn_res(sycl::queue &q, const bf16 *stack, int n_stack, int stack_stride_elems,
                       const bf16 *last, const bf16 *addend, const float *queries, int n_q,
                       const bf16 *norm_w, bf16 *out_bf16, float *out_f32,
                       int rows, int hidden, float eps, bool normalize_values);

// Inkling2MessageController step 1: pair_rms_norm([dest, msg]) -> pair_bf16 [S, T, 2*H].
// dest_broadcast=true means dest has shape [1, T, H] broadcast across S streams.
sycl::event k_ctrl_pair_rmsnorm(sycl::queue &q, const float *dest, bool dest_broadcast,
                                const float *msg, bf16 *pair_out, int S, int rows, int hidden, float eps);

// Inkling2MessageController step 2: blend_rms_norm(dest, msg, gain_forget [S, T, 2*H], norm_w [S, H]) -> out [S, T, H] bf16.
// norm_broadcast=true means norm_w has shape [1, H] broadcast across S streams.
sycl::event k_ctrl_blend_rmsnorm(sycl::queue &q, const float *dest, bool dest_broadcast,
                                 const float *msg, const float *gain_forget, const bf16 *norm_w,
                                 bool norm_broadcast, bf16 *out, int S, int rows, int hidden, float eps);

// Causal static short convolution (W=4) with circular history buffer `hist` [4, C] (or batched [slots, 4, C]).
// Reads x [rows, C], computes:
//   y[t, c] = bf16((w[c,0]*x[t-3] + w[c,1]*x[t-2] + w[c,2]*x[t-1] + w[c,3]*x[t] + x[t]) * 5^-0.5)
// If addend != nullptr: out = bf16((res ? res + addend : addend) + y).
// Updates hist_out with the last 4 raw inputs (can alias hist_in when update_hist=true).
// pos0 = position of row 0 in the sequence (taps with pos < 0 are zero).
sycl::event k_sconv_static(sycl::queue &q, const bf16 *x, const bf16 *w, const bf16 *hist_in, bf16 *hist_out,
                           const bf16 *res, const bf16 *addend, bf16 *out,
                           int rows, int C, int pos0, bool update_hist, const int32_t *pos0_dev = nullptr, const float *x_f32 = nullptr);

// Attention prologue K/V:
//   Runs k_sconv and v_sconv (static when dyn_k==nullptr: oldest-tap-first scaled by 5^-0.5;
//   dynamic when dyn_k!=nullptr: newest-tap-first (static_w[l,c] + dyn[t,h,l]) scaled by 9^-0.5),
//   then K per-head L2-clip (threshold=22.627417, eps=1e-6) and V per-head gamma-less RMSNorm (eps=1e-6).
//   Outputs k_out [rows, kv_h*D] bf16 and v_out [rows, kv_h*D] bf16.
sycl::event k_attn_kv_sconv_norm(sycl::queue &q, const bf16 *k_in, const bf16 *v_in,
                                 const bf16 *wk, const bf16 *wv,
                                 const float *dyn_k, const float *dyn_v,
                                 const bf16 *k_hist_in, bf16 *k_hist_out,
                                 const bf16 *v_hist_in, bf16 *v_hist_out,
                                 bf16 *k_out, bf16 *v_out,
                                 int rows, int kv_heads, int head_dim, int pos0,
                                 float qk_clip, float eps, bool update_hist, const int32_t *pos0_dev = nullptr, const float *k_in_f32 = nullptr, const float *v_in_f32 = nullptr, int stride_f32 = 0, int k_col_off = 0, int v_col_off = 0);

// Attention prologue Q/R:
//   Per-head Q * q_scale L2-clip (qk_clip), R * r_scale L2-clip (rel_clip),
//   if global (log_scaling): scales bf16-rounded clipped Q and R by tau = 1 + alpha * log(max((pos+1)/n_floor, 1)),
//   and computes rel_logits [rows, heads, rel_extent] = r_clipped @ rel_proj [d_rel, rel_extent].
//   Note: INT4 WHT64 Q-transform is applied directly inside k_inkling_attention (never double-transformed).
sycl::event k_attn_qr_prologue(sycl::queue &q, const float *q_in, const float *r_in,
                               const bf16 *q_scale, const bf16 *r_scale, const bf16 *rel_proj,
                               bf16 *q_out, bf16 *rel_out,
                               int rows, int heads, int head_dim, int d_rel, int rel_extent,
                               int pos0, float qk_clip, float rel_clip, float eps,
                               bool is_global, int n_floor, float alpha, const int32_t *pos0_dev = nullptr, int q_stride = 0);

// Convert fp32 [N] -> bf16 [N].
sycl::event k_f32_to_bf16(sycl::queue &q, const float *in, bf16 *out, int64_t n);

// In-place final logit softcapping: logits[r, v] = cap * tanh(logits[r, v] / cap) for v < unpadded_vocab,
// and -1e30f for v in [unpadded_vocab, vocab).
sycl::event k_softcap_logits(sycl::queue &q, float *logits, int rows, int vocab, int unpadded_vocab, float cap);

// Small exact BF16 GEMM y[M, N] (fp32) = x[M, K] (bf16) @ W[N, K]^T (bf16). Used for small exact projections
// (routers [128, 2304], attn_sink_proj [24, 2304], dynamic sconv weight_proj [32, 2304], wr_du [384, 2304]).
sycl::event k_bf16_gemm_f32(sycl::queue &q, const bf16 *x, const bf16 *w, float *y, int M, int N, int K);

// Exact block-32 Q8_0 GEMM y[M, N] (fp32) = x[M, K] (bf16) @ W_q8_0[N, K/32*34]^T (optional for ultra-high-SQNR layers).
sycl::event k_q8_0_gemm_f32(sycl::queue &q, const bf16 *x, const uint8_t *w_q8, float *y, int M, int N, int K);

}  // namespace xenithium::arch::inkling2
