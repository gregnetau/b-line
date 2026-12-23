// SPDX-License-Identifier: Apache-2.0
// B-Line v1.5 Clean-Room Cross-Model Engram Grafting — Adapter Loader, Host Oracle & Spill Tagging.
//
// Safely loads `bline-engram-graft-v1` `.safetensors` Layer-1 graft adapters (~100-160 MiB):
//   * Strict bounds/overlap header validation via `xenithium::model::read_safetensors_header`.
//   * Enforces clean-room Apache-2.0 `__metadata__` (`license == "apache-2.0"`, `provenance == "clean-room"`).
//   * Streaming FIPS 180-4 SHA-256 (`adapter_sha256`) via `xenithium::arch::ds41::Sha256`.
//   * Deterministic `combine_spill_tag(base_tag, adapter_sha256, alpha, tau)` so `--kv-spill-dir`
//     and `snap_fork` prefix cache never reload mismatched Engram states.
//   * Exact host reference forward (`apply_layer1_host`) verifying Gate 1 (`alpha == 0.0f` bit-exact
//     zero delta) and multi-stream `mhc_target_stream` masking.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xenithium::engram_graft {

struct GraftAdapterMeta {
  std::string format;            // "bline-engram-graft-v1"
  std::string license;           // must be "apache-2.0"
  std::string provenance;        // must be "clean-room"
  std::string donor;             // e.g. "DeepSeek-V4.1-Flash-1214-Layer1"
  std::string recipient;         // e.g. "Muse-Glimmer-1.5-30B" or "NemoChonk-Nano-95B-A7B"
  int insertion_layer = 1;       // supported: 1 (Muse/NemoChonk) or 18 (Inkling2 Coda)
  int mhc_target_stream = -1;    // -1 for single-stream models (Muse); >= 0 for multi-stream (NemoChonk)
  int64_t d_engram = 0;          // 6144 (24 * 256)
  int64_t d_model = 0;           // e.g. 6656 (Muse) or 3072 (NemoChonk)
  float eps = 1e-5f;             // RMSNorm epsilon
  float gamma_0 = 1.0f;          // learned scalar output gain (from tensor `gamma`)
  float gate_bias = 0.0f;        // learned gate bias `b_g` (from tensor `gate_bias`)
  float tau = 0.5f;              // calibrated hard inference threshold `tau`
  float default_alpha = 1.0f;    // default scaling scalar (overridable at runtime via --engram-graft-alpha)
  std::string adapter_sha256;    // lowercase 64-hex SHA-256 of the entire .safetensors file
  uint64_t file_bytes = 0;
};

struct GraftAdapter {
  GraftAdapterMeta meta;

  // Weights in canonical row-major layout:
  //   norm_e : F32  [d_engram]
  //   w_val  : BF16 [d_model, d_engram]  (or optional alias W_proj / W_val)
  //   w_key  : BF16 [d_model, d_engram]  (or optional alias W_key / W_k)
  //   norm_h : F32  [d_model]            (or optional alias W_q)
  //   norm_k : F32  [d_model]
  std::vector<float> norm_e;
  std::vector<uint16_t> w_val_bf16;
  std::vector<uint16_t> w_key_bf16;
  std::vector<float> norm_h;
  std::vector<float> norm_k;

  // Load, validate clean-room metadata + tensor shapes/dtypes + finite values, and compute adapter_sha256.
  // Throws std::runtime_error on any violation.
  static GraftAdapter load(const std::string &safetensors_path);

  // Host reference forward for a single token's Layer-1 residual `h` (`hc_streams * d_model` floats).
  // * `h`: span of at least `hc_streams * meta.d_model` floats (runtime bounds-checked)
  // * `fp8_w`: span of at least `meta.d_engram` FP8 E4M3FN gathered Layer-1 Engram weights
  // * `fp8_s`: span of at least `meta.d_engram / 32` UE8M0 gathered Layer-1 Engram block scales
  // * `valid_t`: false forces g_tilde = 0 (bit-exact h_out == h_in)
  // * `alpha`: 0.0f guarantees bit-exact h_out == h_in (Gate 1 invariant)
  // * `tau_override`: -1.0f sentinel uses `meta.tau`; otherwise must lie in [0.0f, 1.0f]
  // Returns the computed sparse gate `g_tilde` (0.0f when bypassed or below tau).
  float apply_layer1_host(std::span<float> h,
                          int hc_streams,
                          std::span<const uint8_t> fp8_w,
                          std::span<const uint8_t> fp8_s,
                          bool valid_t,
                          float alpha,
                          float tau_override = -1.0f) const;
};

// Canonicalize IEEE-754 float bits for hashing (-0.0f -> +0.0f; rejects NaN/Inf).
uint32_t canonical_float_bits(float v);

// Mix `(adapter_sha256, alpha, tau)` into a KV-spill / prefix-cache tag so `--kv-spill-dir`
// and `snap_fork` never reload state across mismatched Engram adapter/alpha/tau configurations.
// When `adapter_sha256` is empty or `alpha == 0.0f` (graft disabled/off), returns `base_spill_tag`
// unchanged so non-grafted spill records keep 100% backward compatibility.
uint64_t combine_spill_tag(uint64_t base_spill_tag,
                           std::string_view adapter_sha256,
                           float alpha,
                           float tau);

// Full 64-hex string variant for string-keyed spill tags / manifest records.
std::string combine_spill_tag_hex(std::string_view base_tag,
                                  std::string_view adapter_sha256,
                                  float alpha,
                                  float tau);

}  // namespace xenithium::engram_graft
