// SPDX-License-Identifier: Apache-2.0
// Clean-room B-Line Mini (Inkling-2-Mini) 30.93M Q8 1-Loop Self-Speculative LoRA Adapter.
#include "selfspec_lora.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "xenithium/model/checkpoint.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::arch::inkling2 {
namespace {

class SelfSpecLoraAK;
class SelfSpecLoraABf16K;
class SelfSpecLoraBF32K;
class SelfSpecLoraBBf16K;
class SelfSpecLoraA2K;
class SelfSpecLoraB2F32K;
class SelfSpecArgmaxStage1K;
class SelfSpecArgmaxStage2K;

inline float bf16_bits_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

std::string resolve_lora_file(const std::string &path, std::string &cfg_path_out) {
  namespace fs = std::filesystem;
  fs::path p(path);
  if (fs::is_regular_file(p)) {
    fs::path cp = p.parent_path() / "adapter_config.json";
    if (fs::is_regular_file(cp)) cfg_path_out = cp.string();
    return p.string();
  }
  if (fs::is_directory(p)) {
    fs::path sf = p / "adapter_model.safetensors";
    fs::path cp = p / "adapter_config.json";
    if (fs::is_regular_file(cp)) cfg_path_out = cp.string();
    if (fs::is_regular_file(sf)) return sf.string();
  }
  throw std::runtime_error("inkling2 selfspec-lora: adapter_model.safetensors not found at " + path);
}

void read_bf16_or_f32_as_bf16(std::ifstream &ifs, const model::TensorInfo &ti, int exp_rows, int exp_cols,
                              std::vector<uint16_t> &out) {
  if (ti.shape.size() != 2 || ti.shape[0] != exp_rows || ti.shape[1] != exp_cols) {
    throw std::runtime_error("inkling2 selfspec-lora: shape mismatch for " + ti.name);
  }
  const size_t n = static_cast<size_t>(exp_rows) * static_cast<size_t>(exp_cols);
  out.resize(n);
  ifs.seekg(static_cast<std::streamoff>(ti.offset), std::ios::beg);
  if (ti.dtype == model::DType::bf16) {
    ifs.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(n * sizeof(uint16_t)));
    if (!ifs) throw std::runtime_error("inkling2 selfspec-lora: read failed for " + ti.name);
  } else if (ti.dtype == model::DType::f32) {
    std::vector<float> tmp(n);
    ifs.read(reinterpret_cast<char *>(tmp.data()), static_cast<std::streamsize>(n * sizeof(float)));
    if (!ifs) throw std::runtime_error("inkling2 selfspec-lora: read failed for " + ti.name);
    for (size_t i = 0; i < n; ++i) {
      uint32_t u = 0;
      std::memcpy(&u, &tmp[i], sizeof(u));
      u += 0x7FFFu + ((u >> 16) & 1u);
      out[i] = static_cast<uint16_t>(u >> 16);
    }
  } else {
    throw std::runtime_error("inkling2 selfspec-lora: unsupported dtype for " + ti.name);
  }
}

template <typename T>
T *dev_alloc(sycl::queue &q, size_t n, size_t &vram) {
  T *p = sycl::malloc_device<T>(n, q);
  if (!p) throw std::runtime_error("inkling2 selfspec-lora: device allocation failed");
  vram += n * sizeof(T);
  return p;
}

}  // namespace

void quantize_q8_g32_host(const uint16_t *bf16_w, int rows, int cols, int8_t *out_q, float *out_s) {
  const int ng = cols / 32;
  for (int r = 0; r < rows; ++r) {
    const uint16_t *row = bf16_w + static_cast<size_t>(r) * cols;
    int8_t *qrow = out_q + static_cast<size_t>(r) * cols;
    float *srow = out_s + static_cast<size_t>(r) * ng;
    for (int g = 0; g < ng; ++g) {
      float amax = 0.0f;
      float vals[32];
      for (int i = 0; i < 32; ++i) {
        vals[i] = bf16_bits_to_f32(row[g * 32 + i]);
        const float a = std::fabs(vals[i]);
        if (a > amax) amax = a;
      }
      const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
      const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      srow[g] = sc;
      for (int i = 0; i < 32; ++i) {
        int qv = static_cast<int>(std::lrint(vals[i] * inv));
        qrow[g * 32 + i] = static_cast<int8_t>(std::clamp(qv, -127, 127));
      }
    }
  }
}

void quantize_q8_per_row_host(const uint16_t *bf16_w, int rows, int cols, float scale_mul, int8_t *out_q, float *out_s) {
  for (int r = 0; r < rows; ++r) {
    const uint16_t *row = bf16_w + static_cast<size_t>(r) * cols;
    int8_t *qrow = out_q + static_cast<size_t>(r) * cols;
    float amax = 0.0f;
    for (int c = 0; c < cols; ++c) {
      const float a = std::fabs(bf16_bits_to_f32(row[c]));
      if (a > amax) amax = a;
    }
    const float sc = (amax > 0.0f) ? ((amax / 127.0f) * scale_mul) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    out_s[r] = sc;
    for (int c = 0; c < cols; ++c) {
      int qv = static_cast<int>(std::lrint(bf16_bits_to_f32(row[c]) * inv));
      qrow[c] = static_cast<int8_t>(std::clamp(qv, -127, 127));
    }
  }
}

SelfSpecLoRA::~SelfSpecLoRA() {
  if (!q_) return;
  try { q_->wait(); } catch (...) {}
  auto free_p = [&](void *p) { if (p) sycl::free(p, *q_); };
  auto free_m = [&](Module &m) {
    free_p(m.a.q);
    free_p(m.a.s);
    free_p(m.b.q);
    free_p(m.b.s);
  };
  for (int i = 0; i < kNumLayers; ++i) {
    free_m(layers_[i].wq_du);
    free_m(layers_[i].gate_attn);
    free_m(layers_[i].wk_dv);
    free_m(layers_[i].wv_dv);
    free_m(layers_[i].wo_ud);
    free_m(layers_[i].mlp_gate);
    free_m(layers_[i].mlp_out);
  }
  free_p(d_mid_);
  free_p(d_part_max_);
  free_p(d_part_idx_);
  free_p(d_part_sum_);
  free_p(d_tok_out_);
  free_p(d_conf_out_);
  free_p(h_tok_out_);
  free_p(h_conf_out_);
}

std::unique_ptr<SelfSpecLoRA> SelfSpecLoRA::load(const std::string &path, const Config &cfg, sycl::queue &q) {
  std::string cfg_path;
  const std::string sf_path = resolve_lora_file(path, cfg_path);

  int r_attn = 64, r_gate = 16, r_mlp = 48;
  float alpha_attn = 128.0f, alpha_gate = 32.0f, alpha_mlp = 96.0f;
  int def_max_draft = 8;

  if (!cfg_path.empty()) {
    std::ifstream cf(cfg_path);
    if (cf) {
      std::string txt((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
      std::string err;
      json::Value root;
      if (json::parse(txt, root, &err) && root.type == json::Type::object) {
        if (const json::Value *rv = root.get("r"); rv && rv->type == json::Type::number)
          r_attn = static_cast<int>(rv->num);
        if (const json::Value *av = root.get("lora_alpha"); av && av->type == json::Type::number)
          alpha_attn = static_cast<float>(av->num);
        if (const json::Value *rp = root.get("rank_pattern"); rp && rp->type == json::Type::object) {
          if (const json::Value *v = rp->get("mlp.gate"); v && v->type == json::Type::number)
            r_gate = static_cast<int>(v->num);
          if (const json::Value *v = rp->get("mlp.selfspec_out_delta"); v && v->type == json::Type::number)
            r_mlp = static_cast<int>(v->num);
        }
        if (const json::Value *ap = root.get("alpha_pattern"); ap && ap->type == json::Type::object) {
          if (const json::Value *v = ap->get("mlp.gate"); v && v->type == json::Type::number)
            alpha_gate = static_cast<float>(v->num);
          if (const json::Value *v = ap->get("mlp.selfspec_out_delta"); v && v->type == json::Type::number)
            alpha_mlp = static_cast<float>(v->num);
        }
        if (const json::Value *sc = root.get("selfspec_config"); sc && sc->type == json::Type::object) {
          if (const json::Value *v = sc->get("default_max_draft_tokens"); v && v->type == json::Type::number)
            def_max_draft = std::clamp(static_cast<int>(v->num), 1, 8);
        }
      }
    }
  }
  if (r_attn <= 0 || r_attn > kMaxRank || r_gate <= 0 || r_gate > kMaxRank || r_mlp <= 0 || r_mlp > kMaxRank) {
    throw std::runtime_error("inkling2 selfspec-lora: rank exceeds kMaxRank (64)");
  }

  std::vector<model::TensorInfo> tlist = model::read_safetensors_header(sf_path, nullptr);
  std::unordered_map<std::string, model::TensorInfo> tmap;
  tmap.reserve(tlist.size());
  for (auto &ti : tlist) tmap.emplace(ti.name, std::move(ti));

  std::ifstream ifs(sf_path, std::ios::binary);
  if (!ifs) throw std::runtime_error("inkling2 selfspec-lora: cannot open " + sf_path);

  auto st = std::unique_ptr<SelfSpecLoRA>(new SelfSpecLoRA());
  st->q_ = &q;
  st->default_max_draft_ = def_max_draft;
  if (const char *e = std::getenv("XEN_SELFSPEC_MAX_DRAFT"); e && e[0] != 0)
    st->default_max_draft_ = std::clamp(std::atoi(e), 1, 15);
  if (const char *e = std::getenv("XEN_SELFSPEC_CONF_TAU"); e && e[0] != 0)
    st->conf_tau_ = std::clamp(std::strtof(e, nullptr), 0.0f, 1.0f);
  if (const char *e = std::getenv("XEN_SELFSPEC_CUM_TAU"); e && e[0] != 0)
    st->cum_tau_ = std::clamp(std::strtof(e, nullptr), 0.0f, 1.0f);

  const int H = cfg.hidden;
  const int QD = cfg.heads * cfg.head_dim;
  const int KVD = cfg.kv_heads * cfg.head_dim;
  const int E = cfg.n_experts;
  size_t vram = 0;

  std::vector<uint16_t> raw_bf16;
  std::vector<int8_t> hq, hq_t;
  std::vector<float> hs_f;
  std::vector<sycl::half> hs_h;

  auto load_mod = [&](int layer, const char *suffix, int in_dim, int out_dim, int rank, float alpha, Module &dst) {
    const std::string pfx = "base_model.model.model.llm.layers." + std::to_string(layer) + "." + suffix;
    auto it_a = tmap.find(pfx + ".lora_A.weight");
    auto it_b = tmap.find(pfx + ".lora_B.weight");
    if (it_a == tmap.end() || it_b == tmap.end()) {
      throw std::runtime_error("inkling2 selfspec-lora: missing tensor for " + pfx);
    }

    // Quantize A [rank, in_dim] Q8 group-32
    read_bf16_or_f32_as_bf16(ifs, it_a->second, rank, in_dim, raw_bf16);
    hq.resize(static_cast<size_t>(rank) * in_dim);
    hs_f.resize(static_cast<size_t>(rank) * (in_dim / kGroupA));
    quantize_q8_g32_host(raw_bf16.data(), rank, in_dim, hq.data(), hs_f.data());
    hs_h.resize(hs_f.size());
    for (size_t i = 0; i < hs_f.size(); ++i) hs_h[i] = static_cast<sycl::half>(hs_f[i]);
    dst.a.rank = rank;
    dst.a.in_dim = in_dim;
    dst.a.q = dev_alloc<int8_t>(q, hq.size(), vram);
    dst.a.s = dev_alloc<sycl::half>(q, hs_h.size(), vram);
    q.memcpy(dst.a.q, hq.data(), hq.size() * sizeof(int8_t));
    q.memcpy(dst.a.s, hs_h.data(), hs_h.size() * sizeof(sycl::half));

    // Quantize B [out_dim, rank] per-row Q8 with (alpha / rank) folded, then transpose to [rank, out_dim]!
    read_bf16_or_f32_as_bf16(ifs, it_b->second, out_dim, rank, raw_bf16);
    hq.resize(static_cast<size_t>(out_dim) * rank);
    hs_f.resize(static_cast<size_t>(out_dim));
    quantize_q8_per_row_host(raw_bf16.data(), out_dim, rank, alpha / static_cast<float>(rank), hq.data(), hs_f.data());
    hq_t.resize(static_cast<size_t>(rank) * out_dim);
    for (int o = 0; o < out_dim; ++o) {
      for (int r = 0; r < rank; ++r) {
        hq_t[static_cast<size_t>(r) * out_dim + o] = hq[static_cast<size_t>(o) * rank + r];
      }
    }
    dst.b.out_dim = out_dim;
    dst.b.rank = rank;
    dst.b.q = dev_alloc<int8_t>(q, hq_t.size(), vram);
    dst.b.s = dev_alloc<float>(q, hs_f.size(), vram);
    q.memcpy(dst.b.q, hq_t.data(), hq_t.size() * sizeof(int8_t));
    q.memcpy(dst.b.s, hs_f.data(), hs_f.size() * sizeof(float));
  };

  for (int l = kStartLayer; l < kEndLayer; ++l) {
    LayerMod &lm = st->layers_[l - kStartLayer];
    load_mod(l, "attn.wq_du", H, QD, r_attn, alpha_attn, lm.wq_du);
    load_mod(l, "attn.gate_attn", H, QD, r_attn, alpha_attn, lm.gate_attn);
    load_mod(l, "attn.wk_dv", H, KVD, r_attn, alpha_attn, lm.wk_dv);
    load_mod(l, "attn.wv_dv", H, KVD, r_attn, alpha_attn, lm.wv_dv);
    load_mod(l, "attn.wo_ud", QD, H, r_attn, alpha_attn, lm.wo_ud);
    load_mod(l, "mlp.gate", H, E, r_gate, alpha_gate, lm.mlp_gate);
    load_mod(l, "mlp.selfspec_out_delta", H, H, r_mlp, alpha_mlp, lm.mlp_out);
  }

  st->d_mid_ = dev_alloc<float>(q, 2 * kMaxRank, vram);
  st->d_part_max_ = dev_alloc<float>(q, kArgmaxGroups, vram);
  st->d_part_idx_ = dev_alloc<int32_t>(q, kArgmaxGroups, vram);
  st->d_part_sum_ = dev_alloc<float>(q, kArgmaxGroups, vram);
  st->d_tok_out_ = dev_alloc<int32_t>(q, 1, vram);
  st->d_conf_out_ = dev_alloc<float>(q, 1, vram);
  st->h_tok_out_ = sycl::malloc_host<int32_t>(1, q);
  st->h_conf_out_ = sycl::malloc_host<float>(1, q);
  if (!st->h_tok_out_ || !st->h_conf_out_) {
    throw std::runtime_error("inkling2 selfspec-lora: pinned host alloc failed");
  }
  q.wait();
  st->vram_bytes_ = vram;
  return st;
}

void SelfSpecLoRA::add_f32(const bf16 *x_bf16, const Module &m, float *dst_f32, int dst_col_off) const {
  sycl::queue &q = *q_;
  const int8_t *aq = m.a.q;
  const sycl::half *as = m.a.s;
  const int rank = m.a.rank;
  const int in_dim = m.a.in_dim;
  const int ng = in_dim / kGroupA;
  float *mid = d_mid_;

  q.parallel_for<SelfSpecLoraAK>(
      sycl::nd_range<1>(static_cast<size_t>(rank) * 32, 32),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int r = static_cast<int>(it.get_group(0));
        const int lane = static_cast<int>(it.get_local_id(0));
        auto sg = it.get_sub_group();
        const int8_t *arow = aq + static_cast<size_t>(r) * in_dim;
        const sycl::half *srow = as + static_cast<size_t>(r) * ng;
        float acc = 0.0f;
        for (int g = 0; g < ng; ++g) {
          const int col = g * 32 + lane;
          acc += static_cast<float>(x_bf16[col]) * (static_cast<float>(arow[col]) * static_cast<float>(srow[g]));
        }
        const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) mid[r] = sum;
      });

  const int8_t *bq = m.b.q;
  const float *bs = m.b.s;
  const int out_dim = m.b.out_dim;
  constexpr int kWg = 128;
  const size_t gsz = static_cast<size_t>((out_dim + kWg - 1) / kWg) * kWg;
  q.parallel_for<SelfSpecLoraBF32K>(
      sycl::nd_range<1>(gsz, kWg),
      [=](sycl::nd_item<1> it) {
        const int o = static_cast<int>(it.get_global_id(0));
        if (o >= out_dim) return;
        float acc = 0.0f;
        for (int r = 0; r < rank; ++r) acc += static_cast<float>(bq[static_cast<size_t>(r) * out_dim + o]) * mid[r];
        dst_f32[dst_col_off + o] += acc * bs[o];
      });
}

void SelfSpecLoRA::add_bf16(const bf16 *x_bf16, const Module &m, bf16 *dst_bf16) const {
  sycl::queue &q = *q_;
  const int8_t *aq = m.a.q;
  const sycl::half *as = m.a.s;
  const int rank = m.a.rank;
  const int in_dim = m.a.in_dim;
  const int ng = in_dim / kGroupA;
  float *mid = d_mid_;

  q.parallel_for<SelfSpecLoraABf16K>(
      sycl::nd_range<1>(static_cast<size_t>(rank) * 32, 32),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int r = static_cast<int>(it.get_group(0));
        const int lane = static_cast<int>(it.get_local_id(0));
        auto sg = it.get_sub_group();
        const int8_t *arow = aq + static_cast<size_t>(r) * in_dim;
        const sycl::half *srow = as + static_cast<size_t>(r) * ng;
        float acc = 0.0f;
        for (int g = 0; g < ng; ++g) {
          const int col = g * 32 + lane;
          acc += static_cast<float>(x_bf16[col]) * (static_cast<float>(arow[col]) * static_cast<float>(srow[g]));
        }
        const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) mid[r] = sum;
      });

  const int8_t *bq = m.b.q;
  const float *bs = m.b.s;
  const int out_dim = m.b.out_dim;
  constexpr int kWg = 128;
  const size_t gsz = static_cast<size_t>((out_dim + kWg - 1) / kWg) * kWg;
  q.parallel_for<SelfSpecLoraBBf16K>(
      sycl::nd_range<1>(gsz, kWg),
      [=](sycl::nd_item<1> it) {
        const int o = static_cast<int>(it.get_global_id(0));
        if (o >= out_dim) return;
        float acc = 0.0f;
        for (int r = 0; r < rank; ++r) acc += static_cast<float>(bq[static_cast<size_t>(r) * out_dim + o]) * mid[r];
        dst_bf16[o] = bf16(static_cast<float>(dst_bf16[o]) + acc * bs[o]);
      });
}

void SelfSpecLoRA::add_pair_f32(const bf16 *x0_bf16, const Module &m0, float *dst0_f32, int off0,
                                const bf16 *x1_bf16, const Module &m1, float *dst1_f32, int off1) const {
  sycl::queue &q = *q_;
  const int r0 = m0.a.rank;
  const int r1 = m1.a.rank;
  const int in_dim = m0.a.in_dim;
  const int ng = in_dim / kGroupA;
  const int8_t *aq0 = m0.a.q, *aq1 = m1.a.q;
  const sycl::half *as0 = m0.a.s, *as1 = m1.a.s;
  float *mid = d_mid_;

  // Fused Stage 1: rank rows [0..r0-1] for m0, [r0..r0+r1-1] for m1 (power-of-2 WG 32)
  q.parallel_for<SelfSpecLoraA2K>(
      sycl::nd_range<1>(static_cast<size_t>(r0 + r1) * 32, 32),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int gidx = static_cast<int>(it.get_group(0));
        const int lane = static_cast<int>(it.get_local_id(0));
        auto sg = it.get_sub_group();
        const bool is1 = (gidx >= r0);
        const int r = is1 ? (gidx - r0) : gidx;
        const bf16 *x = is1 ? x1_bf16 : x0_bf16;
        const int8_t *arow = (is1 ? aq1 : aq0) + static_cast<size_t>(r) * in_dim;
        const sycl::half *srow = (is1 ? as1 : as0) + static_cast<size_t>(r) * ng;
        float acc = 0.0f;
        for (int g = 0; g < ng; ++g) {
          const int col = g * 32 + lane;
          acc += static_cast<float>(x[col]) * (static_cast<float>(arow[col]) * static_cast<float>(srow[g]));
        }
        const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) mid[gidx] = sum;
      });

  // Fused Stage 2: coalesced B for m0 (o < o0) and m1 (o >= o0) (power-of-2 WG 128)
  const int o0 = m0.b.out_dim;
  const int o1 = m1.b.out_dim;
  const int8_t *bq0 = m0.b.q, *bq1 = m1.b.q;
  const float *bs0 = m0.b.s, *bs1 = m1.b.s;
  constexpr int kWg = 128;
  const int tot = o0 + o1;
  const size_t gsz = static_cast<size_t>((tot + kWg - 1) / kWg) * kWg;
  q.parallel_for<SelfSpecLoraB2F32K>(
      sycl::nd_range<1>(gsz, kWg),
      [=](sycl::nd_item<1> it) {
        const int idx = static_cast<int>(it.get_global_id(0));
        if (idx >= tot) return;
        if (idx < o0) {
          float acc = 0.0f;
          for (int r = 0; r < r0; ++r) acc += static_cast<float>(bq0[static_cast<size_t>(r) * o0 + idx]) * mid[r];
          dst0_f32[off0 + idx] += acc * bs0[idx];
        } else {
          const int o = idx - o0;
          float acc = 0.0f;
          for (int r = 0; r < r1; ++r) acc += static_cast<float>(bq1[static_cast<size_t>(r) * o1 + o]) * mid[r0 + r];
          dst1_f32[off1 + o] += acc * bs1[o];
        }
      });
}

void SelfSpecLoRA::launch_argmax_and_conf(const float *d_logits, int unpadded_vocab) const {
  sycl::queue &q = *q_;
  float *pmax = d_part_max_;
  int32_t *pidx = d_part_idx_;
  float *psum = d_part_sum_;
  int32_t *out_tok = d_tok_out_;
  float *out_conf = d_conf_out_;
  constexpr int kWg1 = 256;
  constexpr int kG = kArgmaxGroups;  // 128 (power-of-2)
  constexpr int kTotalT = kG * kWg1;

  // Stage 1: 128 WGs x 256 threads = 32,768 threads, single-pass online softmax (max, argmax, sum_exp)
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smax(kWg1, h);
    sycl::local_accessor<int32_t, 1> sidx(kWg1, h);
    sycl::local_accessor<float, 1> ssum(kWg1, h);
    h.parallel_for<SelfSpecArgmaxStage1K>(
        sycl::nd_range<1>(kTotalT, kWg1),
        [=](sycl::nd_item<1> it) {
          const int gid = static_cast<int>(it.get_global_id(0));
          const int lid = static_cast<int>(it.get_local_id(0));
          const int wg = static_cast<int>(it.get_group(0));
          float mv = -std::numeric_limits<float>::infinity();
          int32_t mi = 0;
          float lv = 0.0f;
          for (int v = gid; v < unpadded_vocab; v += kTotalT) {
            const float x = d_logits[v];
            if (x > mv) {
              lv = (lv > 0.0f) ? (lv * sycl::exp(mv - x) + 1.0f) : 1.0f;
              mv = x;
              mi = v;
            } else {
              lv += sycl::exp(x - mv);
            }
          }
          smax[lid] = mv;
          sidx[lid] = mi;
          ssum[lid] = lv;
          sycl::group_barrier(it.get_group());
          for (int off = kWg1 / 2; off > 0; off >>= 1) {
            if (lid < off) {
              const float m1 = smax[lid], m2 = smax[lid + off];
              const float l1 = ssum[lid], l2 = ssum[lid + off];
              const int32_t i1 = sidx[lid], i2 = sidx[lid + off];
              if (m2 > m1 || (m2 == m1 && i2 < i1)) {
                const float nl = (l1 > 0.0f) ? (l2 + l1 * sycl::exp(m1 - m2)) : l2;
                smax[lid] = m2;
                sidx[lid] = i2;
                ssum[lid] = nl;
              } else if (l2 > 0.0f) {
                ssum[lid] = l1 + l2 * sycl::exp(m2 - m1);
              }
            }
            sycl::group_barrier(it.get_group());
          }
          if (lid == 0) {
            pmax[wg] = smax[0];
            pidx[wg] = sidx[0];
            psum[wg] = ssum[0];
          }
        });
  });

  // Stage 2: 1 WG x 128 threads merges the 128 partials -> (d_tok_out_[0], d_conf_out_[0])
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smax(kG, h);
    sycl::local_accessor<int32_t, 1> sidx(kG, h);
    sycl::local_accessor<float, 1> ssum(kG, h);
    h.parallel_for<SelfSpecArgmaxStage2K>(
        sycl::nd_range<1>(kG, kG),
        [=](sycl::nd_item<1> it) {
          const int lid = static_cast<int>(it.get_local_id(0));
          smax[lid] = pmax[lid];
          sidx[lid] = pidx[lid];
          ssum[lid] = psum[lid];
          sycl::group_barrier(it.get_group());
          for (int off = kG / 2; off > 0; off >>= 1) {
            if (lid < off) {
              const float m1 = smax[lid], m2 = smax[lid + off];
              const float l1 = ssum[lid], l2 = ssum[lid + off];
              const int32_t i1 = sidx[lid], i2 = sidx[lid + off];
              if (m2 > m1 || (m2 == m1 && i2 < i1)) {
                const float nl = (l1 > 0.0f) ? (l2 + l1 * sycl::exp(m1 - m2)) : l2;
                smax[lid] = m2;
                sidx[lid] = i2;
                ssum[lid] = nl;
              } else if (l2 > 0.0f) {
                ssum[lid] = l1 + l2 * sycl::exp(m2 - m1);
              }
            }
            sycl::group_barrier(it.get_group());
          }
          if (lid == 0) {
            out_tok[0] = sidx[0];
            out_conf[0] = (ssum[0] > 0.0f) ? (1.0f / ssum[0]) : 0.0f;
          }
        });
  });
}

std::pair<int32_t, float> SelfSpecLoRA::read_argmax_and_conf() const {
  sycl::queue &q = *q_;
  q.memcpy(h_tok_out_, d_tok_out_, sizeof(int32_t));
  q.memcpy(h_conf_out_, d_conf_out_, sizeof(float));
  q.wait();
  return {*h_tok_out_, *h_conf_out_};
}

std::pair<int32_t, float> SelfSpecLoRA::argmax_and_conf(const float *d_logits, int unpadded_vocab) const {
  launch_argmax_and_conf(d_logits, unpadded_vocab);
  return read_argmax_and_conf();
}

}  // namespace xenithium::arch::inkling2
