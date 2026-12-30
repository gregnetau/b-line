// Xenithium · muse arch: Muse-Glimmer-1.5-30B — config (dense causal transformer, gated GQA attention,
// [Local, Local, Local, Global] x 13, RoPE on the local layers only, SwiGLU FFN).
// Changed in 2026 by nxtlvltech: new arch module for an unofficial B-Line port (not upstream; see NOTICE, CHANGES.md).
//
// M1 scope (host reference forward, the compatibility/CPU preview): text-only. The ViT-G/14 perception
// encoder (50 layers, ~1.8B), the image/video token paths, the DFlash-2 drafter and the trained INT4
// serving recipe (INT8 activations, INT4 group-32 global KV) are not run; the weights are dequantized
// to the trained BF16 values and the arithmetic is full-precision F32 (the "full-precision reference"
// weights, per the model card). See model.hpp for the exact graph.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace xenithium::arch::muse {

struct Config {
  int hidden = 6656;
  int layers = 52;
  int heads = 32;
  int kv_heads = 2;
  int head_dim = 128;
  int intermediate = 19968;
  int vocab = 202048;
  int sliding_window = 2048;
  // One flag per layer: 1 = sliding-window attention (2048) with RoPE; 0 = global causal attention, no RoPE.
  // The checkpoint's `layer_types` / `layer_rope_theta` carry the same pattern ([L,L,L,G] x 13).
  std::vector<uint8_t> local;
  int n_local = 0, n_global = 0;
  float rope_theta = 500000.0f;
  float rms_eps = 1e-5f;       // input_layernorm / pre_feedforward_layernorm / qk_norm / embed_norm / final norm
  float post_norm_eps = 1e-8f; // post_attention_layernorm / post_feedforward_layernorm
  float qk_scale = 3.87f;      // Q <- per-head scaleless RMSNorm(Q) * qk_scale; K <- per-head scaleless RMSNorm(K)
  float logit_softcap = 20.0f; // logits = softcap * tanh(logits * output_multiplier / softcap)
  float output_multiplier = 0.19611613513818404f;
  int32_t bos_token_id = 200000, eos_token_id = 200001, pad_token_id = 200018;
  bool tied_embeddings = false;

  static Config load(const std::string &model_dir);
  static Config parse(const std::string &json_text);
};

// v1.5.2 UX policy helpers (host-testable, shared across serve.cpp, engine_model.cpp, and arch.cpp).
struct Tp2RowPolicy {
  bool row_split = false;
  bool conflict = false;  // true only when user explicitly set XEN_MUSE_TP2_ROW=1 with incompatible features
};

bool muse_kv_host_env_on(const char *env_kv_host);
// XEN_MUSE_PF_KV_STAGE=1: stage the active slot's host-RAM global int8 KV into VRAM for prefill attention.
// Only takes effect with XEN_MUSE_KV_HOST=1 (host-RAM global KV), --kv int8, and the TP weight split.
bool muse_pf_kv_stage_on(const char *env_stage, bool kv_host_global, bool kv_i8, bool row_split);
// Whether rows [.., row_end) of a prompt call of `rows` rows need the last layer past its K / V. Only the row that a prompt's
// last call samples from does (more_follows = the prompt goes on after this call: then no row is read).
constexpr bool muse_prefill_tail_needed(bool more_follows, int row_end, int rows) { return !more_follows && row_end >= rows; }
Tp2RowPolicy resolve_muse_tp2_row_policy(int tp, bool need_col_split, const char *tp2_row_env);

struct QatPolicy {
  std::string qdir;
  bool qat_on = false;
  bool qat_full = false;
  bool qat_onednn = false;
  bool qat_head = false;
  bool auto_discovered_sibling = false;
};

QatPolicy resolve_muse_qat_policy(const std::string &model_dir, bool mix_on,
                                  const char *env_qat_dir, const char *env_qat,
                                  const char *env_qat_full, const char *env_qat_onednn,
                                  const char *env_qat_head);

std::string muse_kv_host_tip(bool kv_host_global, bool has_qsa_model);

}  // namespace xenithium::arch::muse
