// Xenithium · ds41 (c747): production entry points of the DPAS split-K dense-trunk fp8 GEMVs (trunk_dpas_body.hpp). Each family has its own switch,
// c786: default ON since the c781 gate pass (unset / "" = on; "0" / false / no / off = off): XEN_DS41_DPAS_QKV (wq_a, wq_b, wkv), XEN_DS41_DPAS_WOA (wo_a), XEN_DS41_DPAS_WOB (wo_b), XEN_DS41_DPAS_SHARED (shared
// expert gate|up and down). Every function returns false (nothing launched, caller runs today's kernel) when its switch is off or the shape does not
// fit (rows > 8, k % 64, tiles, alignment). Not bit identical to gemv_fp8 (fp32 DPAS order, KS parts), see RESULT.md for the numerics gate.
// Our port on Niluthon's Xenithium (Apache-2.0); structure from B-Line's Qwen W4A8 rows GEMM.
#pragma once

#include <cstdint>
#include <cctype>
#include <cstdlib>
#include <string>

#include <sycl/sycl.hpp>

#include "ds41/moe.hpp"

namespace xenithium::kernels::ds41 {

// switch: "0", "false", "no", "off" (any case) = off; unset, "" and any other string = on (c786)
inline bool dpas_env(const char *name) {
  const char *e = std::getenv(name);
  if (!e || !*e) return true;  // c786: default on
  std::string v(e);
  for (char &ch : v) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return !(v == "0" || v == "false" || v == "no" || v == "off");
}
inline bool dpas_qkv_enabled() { static const bool on = dpas_env("XEN_DS41_DPAS_QKV"); return on; }
inline bool dpas_woa_enabled() { static const bool on = dpas_env("XEN_DS41_DPAS_WOA"); return on; }
inline bool dpas_wob_enabled() { static const bool on = dpas_env("XEN_DS41_DPAS_WOB"); return on; }
inline bool dpas_shared_enabled() { static const bool on = dpas_env("XEN_DS41_DPAS_SHARED"); return on; }
inline bool dpas_stream_enabled(const sycl::queue &q) {
  static const int ov = [] {
    const char *e = std::getenv("XEN_DS41_TRUNK_STREAM");
    if (!e || !*e) return -1;
    std::string v(e);
    for (char &ch : v) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return (v == "0" || v == "false" || v == "no" || v == "off") ? 0 : 1;
  }();
  if (ov >= 0) return ov != 0;
  return !q.get_device().has(sycl::aspect::ext_oneapi_is_integrated_gpu);  // dGPU: L2 uncached; iGPU: keep L2 cached
}

// All entry points assume the checkpoint's 32 x 32 e8m0 block scales (callers check Fp8Mat::block == 32; the grouped wo_a GEMV, like today's, exists for 32 blocks only).
// plain [n][k] fp8 GEMV, bf16 x. Exactly one of out_bf16 / out_f32 must be non-null (else false). out_bf16 != null: bf16 RNE output [rows][n]; else out_f32 with round_out (bf16-rounded floats) or exact. QKV and WOB use this.
// every function: returns false = nothing launched (caller runs today's kernel); true = launched, the launch event is stored in *ev when ev != nullptr
bool dpas_gemv(sycl::queue &q, const uint16_t *x, const uint8_t *w8, const uint8_t *s8, int rows, int n, int k, uint16_t *out_bf16, float *out_f32, bool round_out, sycl::event *ev = nullptr);
// wo_a: x [rows][groups][kg], w [groups * ng][kg]; bf16 out [rows][groups * ng]
bool dpas_gemv_grouped(sycl::queue &q, const uint16_t *x, const uint8_t *w8, const uint8_t *s8, int rows, int groups, int kg, int ng, uint16_t *out, sycl::event *ev = nullptr);
// shared expert slice (columns c0 .. c0 + nc of w1 / w3; rows of w2 read at columns c0 ..): same contracts as shared_gate_up_fp8_v2 / shared_down_fp8_v2
bool dpas_shared_gate_up(sycl::queue &q, const MoeShape &s, int rows, const bf16 *x, const uint8_t *w1, const uint8_t *s1, const uint8_t *w3, const uint8_t *s3, float *sact, sycl::event *ev = nullptr);
bool dpas_shared_down(sycl::queue &q, const MoeShape &s, int rows, const float *sact, const uint8_t *w2, const uint8_t *s2, float *y, sycl::event *ev = nullptr);

}  // namespace xenithium::kernels::ds41
