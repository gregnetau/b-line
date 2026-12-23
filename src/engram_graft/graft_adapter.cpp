// SPDX-License-Identifier: Apache-2.0
// B-Line v1.5 Clean-Room Cross-Model Engram Grafting — Adapter Loader & Spill Tag Implementation.
#include "engram_graft/graft_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "arch/ds41/engram_host.hpp"
#include "xenithium/arch/ds41/loader.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::engram_graft {

namespace {

std::string sha256_file_streaming(const std::string &path, uint64_t *bytes_out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("engram_graft: cannot open adapter file " + path);
  arch::ds41::Sha256 h;
  std::vector<uint8_t> buf(1u << 20);  // 1 MiB streaming buffer
  uint64_t total = 0;
  while (f) {
    f.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
    const std::streamsize got = f.gcount();
    if (got > 0) {
      h.update(buf.data(), static_cast<size_t>(got));
      total += static_cast<uint64_t>(got);
    }
  }
  if (f.bad()) throw std::runtime_error("engram_graft: I/O error while hashing " + path);
  if (bytes_out) *bytes_out = total;
  return h.hex();
}

const model::TensorInfo *find_any(const std::vector<model::TensorInfo> &tensors,
                                  std::initializer_list<std::string_view> names) {
  for (std::string_view nm : names) {
    for (const auto &t : tensors) {
      if (t.name == nm) return &t;
    }
  }
  return nullptr;
}

void read_tensor_bytes(std::ifstream &f, const model::TensorInfo &ti, void *dst, size_t expected_bytes) {
  if (ti.bytes != expected_bytes) {
    throw std::runtime_error("engram_graft: tensor '" + ti.name + "' byte size mismatch (got " +
                             std::to_string(ti.bytes) + ", expected " + std::to_string(expected_bytes) + ")");
  }
  f.seekg(static_cast<std::streamoff>(ti.offset), std::ios::beg);
  f.read(reinterpret_cast<char *>(dst), static_cast<std::streamsize>(expected_bytes));
  if (!f || static_cast<size_t>(f.gcount()) != expected_bytes) {
    throw std::runtime_error("engram_graft: failed reading tensor '" + ti.name + "'");
  }
}

float parse_float_meta(const std::string &s, const char *name) {
  try {
    size_t idx = 0;
    const float v = std::stof(s, &idx);
    if (idx != s.size() || !std::isfinite(v))
      throw std::runtime_error("non-finite");
    return v;
  } catch (...) {
    throw std::runtime_error(std::string("engram_graft: invalid float metadata '") + name + "': " + s);
  }
}

int parse_int_meta(const std::string &s, const char *name) {
  try {
    size_t idx = 0;
    const int v = std::stoi(s, &idx);
    if (idx != s.size()) throw std::runtime_error("trailing chars");
    return v;
  } catch (...) {
    throw std::runtime_error(std::string("engram_graft: invalid int metadata '") + name + "': " + s);
  }
}

void check_all_finite_f32(const std::vector<float> &v, const char *name) {
  for (size_t i = 0; i < v.size(); ++i) {
    if (!std::isfinite(v[i])) {
      throw std::runtime_error(std::string("engram_graft: non-finite F32 value in ") + name +
                               " at index " + std::to_string(i));
    }
  }
}

void check_all_finite_bf16(const std::vector<uint16_t> &v, const char *name) {
  for (size_t i = 0; i < v.size(); ++i) {
    // BF16 Inf/NaN iff exponent bits [14:7] are all 1 (0x7F80).
    if ((v[i] & 0x7F80u) == 0x7F80u) {
      throw std::runtime_error(std::string("engram_graft: non-finite BF16 value in ") + name +
                               " at index " + std::to_string(i));
    }
  }
}

std::vector<float> read_f32_or_bf16_as_f32(std::ifstream &f, const model::TensorInfo &ti, int64_t expected_numel) {
  if (ti.numel() != expected_numel) {
    throw std::runtime_error("engram_graft: tensor '" + ti.name + "' numel mismatch");
  }
  std::vector<float> out(static_cast<size_t>(expected_numel));
  if (ti.dtype == model::DType::f32) {
    read_tensor_bytes(f, ti, out.data(), out.size() * sizeof(float));
  } else if (ti.dtype == model::DType::bf16) {
    std::vector<uint16_t> raw(static_cast<size_t>(expected_numel));
    read_tensor_bytes(f, ti, raw.data(), raw.size() * sizeof(uint16_t));
    for (size_t i = 0; i < raw.size(); ++i) out[i] = arch::ds41::bf16_to_f32(raw[i]);
  } else {
    throw std::runtime_error("engram_graft: tensor '" + ti.name + "' must be F32 or BF16");
  }
  check_all_finite_f32(out, ti.name.c_str());
  return out;
}

std::vector<uint16_t> read_matrix_as_bf16(std::ifstream &f, const model::TensorInfo &ti, int64_t rows, int64_t cols) {
  if (ti.shape.size() != 2 || ti.shape[0] != rows || ti.shape[1] != cols || rows <= 0 || cols <= 0) {
    throw std::runtime_error("engram_graft: matrix '" + ti.name + "' shape mismatch");
  }
  size_t n = 0;
  if (__builtin_mul_overflow(static_cast<size_t>(rows), static_cast<size_t>(cols), &n) ||
      static_cast<int64_t>(n) != ti.numel()) {
    throw std::runtime_error("engram_graft: matrix '" + ti.name + "' numel overflow/mismatch");
  }
  std::vector<uint16_t> out(n);
  if (ti.dtype == model::DType::bf16) {
    read_tensor_bytes(f, ti, out.data(), n * sizeof(uint16_t));
  } else if (ti.dtype == model::DType::f32) {
    std::vector<float> tmp(n);
    read_tensor_bytes(f, ti, tmp.data(), n * sizeof(float));
    check_all_finite_f32(tmp, ti.name.c_str());
    for (size_t i = 0; i < n; ++i) out[i] = arch::deepseek41::host::f32_to_bf16(tmp[i]);
  } else {
    throw std::runtime_error("engram_graft: matrix '" + ti.name + "' must be BF16 or F32");
  }
  check_all_finite_bf16(out, ti.name.c_str());
  return out;
}

}  // namespace

GraftAdapter GraftAdapter::load(const std::string &safetensors_path) {
  model::ShardInfo shard{};
  const std::vector<model::TensorInfo> tensors = model::read_safetensors_header(safetensors_path, &shard);

  std::ifstream f(safetensors_path, std::ios::binary);
  if (!f) throw std::runtime_error("engram_graft: cannot open " + safetensors_path);

  // Parse raw JSON header for `__metadata__` (clean-room license & provenance gate).
  std::string hdr(static_cast<size_t>(shard.header_bytes), '\0');
  f.seekg(8, std::ios::beg);
  f.read(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  if (!f) throw std::runtime_error("engram_graft: failed reading safetensors header");

  json::Value root;
  std::string jerr;
  if (!json::parse(hdr, root, &jerr))
    throw std::runtime_error("engram_graft: safetensors header JSON parse error: " + jerr);

  const json::Value *meta_obj = root.get_object("__metadata__");
  if (!meta_obj)
    throw std::runtime_error("engram_graft: missing __metadata__ header in " + safetensors_path);

  auto req_meta = [&](const char *k) -> std::string {
    const std::string *v = meta_obj->get_string(k);
    if (!v || v->empty())
      throw std::runtime_error(std::string("engram_graft: missing required __metadata__ field '") + k + "'");
    return *v;
  };

  GraftAdapter a;
  a.meta.license = req_meta("license");
  a.meta.provenance = req_meta("provenance");
  a.meta.format = req_meta("format");
  if (a.meta.license != "apache-2.0")
    throw std::runtime_error("engram_graft: refusing adapter with non-Apache-2.0 license: " + a.meta.license);
  if (a.meta.provenance != "clean-room")
    throw std::runtime_error("engram_graft: refusing adapter without clean-room provenance: " + a.meta.provenance);
  if (a.meta.format != "bline-engram-graft-v1")
    throw std::runtime_error("engram_graft: unsupported adapter format: " + a.meta.format);

  if (const std::string *v = meta_obj->get_string("donor")) a.meta.donor = *v;
  if (const std::string *v = meta_obj->get_string("recipient")) a.meta.recipient = *v;
  if (const std::string *v = meta_obj->get_string("insertion_layer")) {
    a.meta.insertion_layer = parse_int_meta(*v, "insertion_layer");
  }
  if (a.meta.insertion_layer != 1 && a.meta.insertion_layer != 18)
    throw std::runtime_error("engram_graft: unsupported insertion_layer (expected 1 or 18)");
  if (const std::string *v = meta_obj->get_string("mhc_target_stream")) {
    a.meta.mhc_target_stream = parse_int_meta(*v, "mhc_target_stream");
    if (a.meta.mhc_target_stream < -1 || a.meta.mhc_target_stream > 16)
      throw std::runtime_error("engram_graft: invalid mhc_target_stream");
  }
  if (const std::string *v = meta_obj->get_string("calibrated_tau")) {
    a.meta.tau = parse_float_meta(*v, "calibrated_tau");
  } else if (const std::string *v = meta_obj->get_string("tau")) {
    a.meta.tau = parse_float_meta(*v, "tau");
  }
  if (a.meta.tau < 0.0f || a.meta.tau > 1.0f)
    throw std::runtime_error("engram_graft: calibrated tau must lie in [0, 1]");
  if (const std::string *v = meta_obj->get_string("alpha")) {
    a.meta.default_alpha = parse_float_meta(*v, "alpha");
  }
  if (const std::string *v = meta_obj->get_string("eps")) {
    a.meta.eps = parse_float_meta(*v, "eps");
    if (a.meta.eps <= 0.0f) throw std::runtime_error("engram_graft: eps must be > 0");
  }

  // Locate required tensors (supporting canonical layer{L}.engram_graft.* names and short aliases).
  const std::string lp = "layer" + std::to_string(a.meta.insertion_layer) + ".engram_graft.";
  const std::string k_val = lp + "w_val.weight";
  const std::string k_key = lp + "w_key.weight";
  const std::string k_ne = lp + "norm_e.weight";
  const std::string k_nh = lp + "norm_h.weight";
  const std::string k_nk = lp + "norm_k.weight";
  const std::string k_bg = lp + "gate_bias";
  const std::string k_gm = lp + "gamma";
  const model::TensorInfo *t_val = find_any(tensors, {k_val, "layer1.engram_graft.w_val.weight", "W_val", "W_proj"});
  const model::TensorInfo *t_key = find_any(tensors, {k_key, "layer1.engram_graft.w_key.weight", "W_key", "W_k"});
  const model::TensorInfo *t_ne = find_any(tensors, {k_ne, "layer1.engram_graft.norm_e.weight", "norm_e"});
  const model::TensorInfo *t_nh = find_any(tensors, {k_nh, "layer1.engram_graft.norm_h.weight", "norm_h", "W_q"});
  const model::TensorInfo *t_nk = find_any(tensors, {k_nk, "layer1.engram_graft.norm_k.weight", "norm_k"});
  const model::TensorInfo *t_bg = find_any(tensors, {k_bg, "layer1.engram_graft.gate_bias", "gate_bias", "b_g"});
  const model::TensorInfo *t_gm = find_any(tensors, {k_gm, "layer1.engram_graft.gamma", "gamma", "gamma_0"});

  if (!t_val || !t_key || !t_ne || !t_nh || !t_nk || !t_bg || !t_gm) {
    throw std::runtime_error("engram_graft: adapter is missing one or more required graft tensors");
  }
  if (t_val->shape.size() != 2) throw std::runtime_error("engram_graft: w_val must be rank-2 [d_model, d_engram]");
  a.meta.d_model = t_val->shape[0];
  a.meta.d_engram = t_val->shape[1];
  if (a.meta.d_model <= 0 || a.meta.d_engram <= 0 || (a.meta.d_engram % 32) != 0)
    throw std::runtime_error("engram_graft: invalid adapter dimensions (d_engram must be positive multiple of 32)");

  a.w_val_bf16 = read_matrix_as_bf16(f, *t_val, a.meta.d_model, a.meta.d_engram);
  a.w_key_bf16 = read_matrix_as_bf16(f, *t_key, a.meta.d_model, a.meta.d_engram);
  a.norm_e = read_f32_or_bf16_as_f32(f, *t_ne, a.meta.d_engram);
  a.norm_h = read_f32_or_bf16_as_f32(f, *t_nh, a.meta.d_model);
  a.norm_k = read_f32_or_bf16_as_f32(f, *t_nk, a.meta.d_model);
  a.meta.gate_bias = read_f32_or_bf16_as_f32(f, *t_bg, 1)[0];
  a.meta.gamma_0 = read_f32_or_bf16_as_f32(f, *t_gm, 1)[0];

  a.meta.adapter_sha256 = sha256_file_streaming(safetensors_path, &a.meta.file_bytes);
  return a;
}

float GraftAdapter::apply_layer1_host(std::span<float> h,
                                      int hc_streams,
                                      std::span<const uint8_t> fp8_w,
                                      std::span<const uint8_t> fp8_s,
                                      bool valid_t,
                                      float alpha,
                                      float tau_override) const {
  if (hc_streams < 1) throw std::invalid_argument("engram_graft: invalid hc_streams");
  if (!std::isfinite(alpha)) throw std::invalid_argument("engram_graft: alpha must be finite");
  if (!std::isfinite(tau_override) || tau_override > 1.0f || (tau_override < 0.0f && tau_override != -1.0f))
    throw std::invalid_argument("engram_graft: tau_override must be -1.0f (default) or in [0.0f, 1.0f]");

  const int64_t de = meta.d_engram;
  const int64_t dm = meta.d_model;
  if (de <= 0 || dm <= 0 || de % 32 != 0) throw std::runtime_error("engram_graft: invalid adapter dimensions");
  const size_t need_h = static_cast<size_t>(hc_streams) * static_cast<size_t>(dm);
  if (h.size() < need_h) throw std::invalid_argument("engram_graft: h buffer smaller than hc_streams * d_model");

  // Gate 1 invariant: alpha == 0.0f OR valid_t == false guarantees bit-exact zero delta.
  if (alpha == 0.0f || !valid_t) return 0.0f;
  if (fp8_w.size() < static_cast<size_t>(de) || fp8_s.size() < static_cast<size_t>(de / 32))
    throw std::invalid_argument("engram_graft: Engram FP8 weight/scale buffer too small for d_engram");

  int stream_idx = 0;
  if (hc_streams > 1) {
    if (meta.mhc_target_stream < 0 || meta.mhc_target_stream >= hc_streams)
      throw std::runtime_error("engram_graft: multi-stream model requires valid mhc_target_stream");
    stream_idx = meta.mhc_target_stream;
  }
  float *h_s = h.data() + static_cast<size_t>(stream_idx) * static_cast<size_t>(dm);

  // 1. Dequantize gathered FP8 E4M3FN + UE8M0 block-32 rows -> float32 e_t[d_engram]
  std::vector<float> e(static_cast<size_t>(de));
  const double *e4m3 = arch::deepseek41::host::e4m3_table();
  const int64_t n_blocks = de / 32;
  double ee = 0.0;
  for (int64_t b = 0; b < n_blocks; ++b) {
    const double sc = arch::deepseek41::host::e8m0_to_f64(fp8_s[static_cast<size_t>(b)]);
    for (int i = 0; i < 32; ++i) {
      const size_t idx = static_cast<size_t>(b) * 32 + static_cast<size_t>(i);
      const float val = static_cast<float>(e4m3[fp8_w[idx]] * sc);
      e[idx] = val;
      ee += static_cast<double>(val) * val;
    }
  }
  const double rstd_e = 1.0 / std::sqrt(ee / static_cast<double>(de) + static_cast<double>(meta.eps));
  for (int64_t i = 0; i < de; ++i) {
    e[static_cast<size_t>(i)] = static_cast<float>(static_cast<double>(e[static_cast<size_t>(i)]) * rstd_e *
                                                   static_cast<double>(norm_e[static_cast<size_t>(i)]));
  }

  // 2. Project k_t = W_key @ e_norm and v_t = gamma * (W_val @ e_norm)
  std::vector<float> k_t(static_cast<size_t>(dm));
  std::vector<float> v_t(static_cast<size_t>(dm));
  double hh = 0.0, kk = 0.0;
  for (int64_t o = 0; o < dm; ++o) {
    const uint16_t *wk_row = w_key_bf16.data() + static_cast<size_t>(o) * static_cast<size_t>(de);
    const uint16_t *wv_row = w_val_bf16.data() + static_cast<size_t>(o) * static_cast<size_t>(de);
    double acc_k = 0.0, acc_v = 0.0;
    for (int64_t i = 0; i < de; ++i) {
      const double ei = static_cast<double>(e[static_cast<size_t>(i)]);
      acc_k += static_cast<double>(arch::ds41::bf16_to_f32(wk_row[static_cast<size_t>(i)])) * ei;
      acc_v += static_cast<double>(arch::ds41::bf16_to_f32(wv_row[static_cast<size_t>(i)])) * ei;
    }
    k_t[static_cast<size_t>(o)] = static_cast<float>(acc_k);
    v_t[static_cast<size_t>(o)] = static_cast<float>(static_cast<double>(meta.gamma_0) * acc_v);
    hh += static_cast<double>(h_s[static_cast<size_t>(o)]) * h_s[static_cast<size_t>(o)];
    kk += acc_k * acc_k;
  }

  // 3. Sparse gate: z_t = <RMSNorm(h_t), RMSNorm(k_t)> / sqrt(d_model) + b_g;
  //    g_t = sigmoid(z_t); g_tilde = max(0, g_t - tau).
  const double rstd_h = 1.0 / std::sqrt(hh / static_cast<double>(dm) + static_cast<double>(meta.eps));
  const double rstd_k = 1.0 / std::sqrt(kk / static_cast<double>(dm) + static_cast<double>(meta.eps));
  double dot = 0.0;
  for (int64_t o = 0; o < dm; ++o) {
    const double hn = static_cast<double>(h_s[static_cast<size_t>(o)]) * rstd_h *
                      static_cast<double>(norm_h[static_cast<size_t>(o)]);
    const double kn = static_cast<double>(k_t[static_cast<size_t>(o)]) * rstd_k *
                      static_cast<double>(norm_k[static_cast<size_t>(o)]);
    dot += hn * kn;
  }
  const double z_t = dot / std::sqrt(static_cast<double>(dm)) + static_cast<double>(meta.gate_bias);
  const double g_t = 1.0 / (1.0 + std::exp(-z_t));
  const double tau = (tau_override >= 0.0f) ? static_cast<double>(tau_override) : static_cast<double>(meta.tau);
  const double g_tilde = std::max(0.0, g_t - tau);

  // 4. Residual add: h_s += alpha * g_tilde * v_t
  const double scale = static_cast<double>(alpha) * g_tilde;
  if (scale != 0.0) {
    for (int64_t o = 0; o < dm; ++o) {
      h_s[static_cast<size_t>(o)] = static_cast<float>(
          static_cast<double>(h_s[static_cast<size_t>(o)]) + scale * static_cast<double>(v_t[static_cast<size_t>(o)]));
    }
  }
  return static_cast<float>(g_tilde);
}

uint32_t canonical_float_bits(float v) {
  if (!std::isfinite(v)) throw std::invalid_argument("engram_graft: non-finite float in spill tag");
  if (v == 0.0f) v = 0.0f;  // normalize -0.0f -> +0.0f
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

std::string combine_spill_tag_hex(std::string_view base_tag,
                                  std::string_view adapter_sha256,
                                  float alpha,
                                  float tau) {
  const uint32_t alpha_bits = canonical_float_bits(alpha);
  const uint32_t tau_bits = canonical_float_bits(tau);
  if (adapter_sha256.empty() || alpha_bits == 0u) {
    return std::string(base_tag);
  }
  arch::ds41::Sha256 h;
  constexpr std::string_view kDomain = "bline-engram-graft-spill-v1|";
  h.update(kDomain.data(), kDomain.size());
  h.update(base_tag.data(), base_tag.size());
  const char sep = '|';
  h.update(&sep, 1);
  h.update(adapter_sha256.data(), adapter_sha256.size());
  h.update(&sep, 1);
  h.update(&alpha_bits, sizeof(alpha_bits));
  h.update(&tau_bits, sizeof(tau_bits));
  return h.hex();
}

uint64_t combine_spill_tag(uint64_t base_spill_tag,
                           std::string_view adapter_sha256,
                           float alpha,
                           float tau) {
  const uint32_t alpha_bits = canonical_float_bits(alpha);
  (void)canonical_float_bits(tau);  // validate tau finiteness even on alpha == 0
  if (adapter_sha256.empty() || alpha_bits == 0u) {
    return base_spill_tag;
  }
  char base_hex[17];
  static constexpr char kHex[] = "0123456789abcdef";
  for (int i = 15; i >= 0; --i) {
    base_hex[i] = kHex[base_spill_tag & 0xFu];
    base_spill_tag >>= 4;
  }
  base_hex[16] = '\0';
  const std::string digest = combine_spill_tag_hex(std::string_view(base_hex, 16), adapter_sha256, alpha, tau);
  uint64_t out = 0;
  for (int i = 0; i < 16; ++i) {
    const char c = digest[static_cast<size_t>(i)];
    const uint64_t nib = (c >= '0' && c <= '9') ? static_cast<uint64_t>(c - '0')
                                                : static_cast<uint64_t>(c - 'a' + 10);
    out = (out << 4) | nib;
  }
  return out;
}

}  // namespace xenithium::engram_graft
