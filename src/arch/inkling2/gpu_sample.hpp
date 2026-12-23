#pragma once
// Fast zero-contention multi-WG SYCL GPU sampler for Inkling-2-Mini (vocab=201024, unpadded=200058).
// Strictly FP32 + integer ops (zero FP64 on Arc Pro B70/B60). Supports greedy, top-k, top-p, min-p,
// and coupled Gumbel-max sampling for lossless speculative decoding.

#include "xenithium/core/batch_engine.hpp"
#include "xenithium/util/gumbel.hpp"

#include <sycl/sycl.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace xenithium::arch::inkling2 {

struct GpuSampler {
  static constexpr int kMaxRows = 16;
  static constexpr int kBins = 256;
  static constexpr float kBinScale = 16.0f;  // bins 0..254 cover [0, 15.9375); bin 255 = tail (no atomic storm!)
  static constexpr int kWG = 256;
  static constexpr int kPartWGs = 32;  // 32 WGs per row -> saturates all 32 Xe cores on 1x B70!
  static constexpr int kMaxCands = 2048;

  struct RowParam {
    uint64_t rng_key = 0;
    uint64_t rng_pos = 0;
    float inv_t = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    int32_t top_k = 0;
    int32_t greedy = 0;
    int32_t coupled = 0;
  };
  struct BatchParams {
    RowParam p[kMaxRows];
  };

  int cap_rows = 0;
  int vocab = 0;
  int unpadded_vocab = 0;
  float *part_max = nullptr;
  int32_t *part_arg = nullptr;
  float *row_max = nullptr;
  int32_t *row_argmax = nullptr;
  uint32_t *part_cnt = nullptr;
  float *part_mass = nullptr;
  int32_t *row_bcut = nullptr;
  float *row_z = nullptr;
  float *cand_val = nullptr;
  int32_t *cand_id = nullptr;
  uint32_t *cand_cnt = nullptr;
  int32_t *out_tok = nullptr;

  void init(sycl::queue &q, int max_rows, int v, int uv) {
    destroy(q);
    cap_rows = std::min(max_rows, kMaxRows);
    vocab = v;
    unpadded_vocab = uv;
    part_max = sycl::malloc_device<float>(cap_rows * kPartWGs, q);
    part_arg = sycl::malloc_device<int32_t>(cap_rows * kPartWGs, q);
    row_max = sycl::malloc_device<float>(cap_rows, q);
    row_argmax = sycl::malloc_device<int32_t>(cap_rows, q);
    part_cnt = sycl::malloc_device<uint32_t>(cap_rows * kPartWGs * kBins, q);
    part_mass = sycl::malloc_device<float>(cap_rows * kPartWGs * kBins, q);
    row_bcut = sycl::malloc_device<int32_t>(cap_rows, q);
    row_z = sycl::malloc_device<float>(cap_rows, q);
    cand_val = sycl::malloc_device<float>(cap_rows * kMaxCands, q);
    cand_id = sycl::malloc_device<int32_t>(cap_rows * kMaxCands, q);
    cand_cnt = sycl::malloc_device<uint32_t>(cap_rows, q);
    out_tok = sycl::malloc_device<int32_t>(cap_rows, q);
  }

  void destroy(sycl::queue &q) {
    auto f = [&](auto *&p) {
      if (p) {
        sycl::free(p, q);
        p = nullptr;
      }
    };
    f(part_max); f(part_arg); f(row_max); f(row_argmax);
    f(part_cnt); f(part_mass); f(row_bcut); f(row_z);
    f(cand_val); f(cand_id); f(cand_cnt); f(out_tok);
    cap_rows = 0;
  }

  bool sample(sycl::queue &q, const float *logits, int rows, const core::StepModel::GpuSampleReq *reqs, int32_t *host_out) {
    if (rows <= 0 || rows > cap_rows) return false;
    BatchParams bp{};
    bool all_greedy = true;
    for (int r = 0; r < rows; ++r) {
      const auto &rq = reqs[r];
      bp.p[r].rng_key = rq.rng_key;
      bp.p[r].rng_pos = rq.rng_pos;
      bp.p[r].greedy = (rq.temperature <= 0.0f) ? 1 : 0;
      bp.p[r].inv_t = (rq.temperature > 0.0f) ? (1.0f / rq.temperature) : 0.0f;
      bp.p[r].top_p = (rq.top_p > 0.0f && rq.top_p < 1.0f) ? rq.top_p : 1.0f;
      bp.p[r].min_p = (rq.min_p > 0.0f && rq.min_p < 1.0f) ? rq.min_p : 0.0f;
      bp.p[r].top_k = rq.top_k;
      bp.p[r].coupled = rq.coupled ? 1 : 0;
      if (!bp.p[r].greedy) all_greedy = false;
    }
    const int V = vocab;
    const int UV = unpadded_vocab;
    float *d_pmax = part_max;
    int32_t *d_parg = part_arg;
    float *d_rmax = row_max;
    int32_t *d_argmax = row_argmax;
    int32_t *d_out = out_tok;

    // Pass 1a: 32 WGs per row exact partial max + argmax
    q.submit([&](sycl::handler &h) {
      sycl::local_accessor<float, 1> sm_v(sycl::range<1>(kWG), h);
      sycl::local_accessor<int32_t, 1> sm_i(sycl::range<1>(kWG), h);
      h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows * kPartWGs) * kWG, kWG), [=](sycl::nd_item<1> it) {
        const int g = static_cast<int>(it.get_group(0));
        const int r = g / kPartWGs;
        const int pw = g % kPartWGs;
        const int tid = static_cast<int>(it.get_local_id(0));
        const float *row = logits + static_cast<size_t>(r) * V;
        const int i0 = (UV * pw) / kPartWGs;
        const int i1 = (UV * (pw + 1)) / kPartWGs;
        float best = -std::numeric_limits<float>::infinity();
        int32_t best_id = UV;
        for (int i = i0 + tid; i < i1; i += kWG) {
          const float v = row[i];
          if (v > best || (v == best && i < best_id)) {
            best = v;
            best_id = i;
          }
        }
        sm_v[tid] = best;
        sm_i[tid] = best_id;
        sycl::group_barrier(it.get_group());
        for (int s = kWG / 2; s > 0; s >>= 1) {
          if (tid < s) {
            if (sm_v[tid + s] > sm_v[tid] || (sm_v[tid + s] == sm_v[tid] && sm_i[tid + s] < sm_i[tid])) {
              sm_v[tid] = sm_v[tid + s];
              sm_i[tid] = sm_i[tid + s];
            }
          }
          sycl::group_barrier(it.get_group());
        }
        if (tid == 0) {
          d_pmax[g] = sm_v[0];
          d_parg[g] = sm_i[0];
        }
      });
    });

    // Pass 1b: reduce 32 partials -> row_max / row_argmax
    q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * 32, 32), [=](sycl::nd_item<1> it) {
        if (it.get_local_id(0) != 0) return;
        const int r = static_cast<int>(it.get_group(0));
        float best = -std::numeric_limits<float>::infinity();
        int32_t best_id = 0;
        for (int pw = 0; pw < kPartWGs; ++pw) {
          const float v = d_pmax[r * kPartWGs + pw];
          const int32_t id = d_parg[r * kPartWGs + pw];
          if (v > best || (v == best && id < best_id)) {
            best = v;
            best_id = id;
          }
        }
        d_rmax[r] = best;
        d_argmax[r] = best_id;
        if (bp.p[r].greedy) d_out[r] = best_id;
      });
    });

    if (all_greedy) {
      q.wait();
      q.memcpy(host_out, d_out, static_cast<size_t>(rows) * sizeof(int32_t)).wait();
      return true;
    }

    uint32_t *d_pcnt = part_cnt;
    float *d_pmass = part_mass;
    int32_t *d_bcut = row_bcut;
    float *d_z = row_z;
    float *d_cval = cand_val;
    int32_t *d_cid = cand_id;
    uint32_t *d_ccnt = cand_cnt;

    // Pass 2a: 32 WGs per row histogram; bin 255 (delta >= 15.9375) accumulated in registers -> ZERO atomic storm!
    q.submit([&](sycl::handler &h) {
      sycl::local_accessor<uint32_t, 1> lcnt(sycl::range<1>(kBins), h);
      sycl::local_accessor<float, 1> lmass(sycl::range<1>(kBins), h);
      sycl::local_accessor<uint32_t, 1> t_cnt(sycl::range<1>(kWG), h);
      sycl::local_accessor<float, 1> t_mass(sycl::range<1>(kWG), h);
      h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows * kPartWGs) * kWG, kWG), [=](sycl::nd_item<1> it) {
        const int g = static_cast<int>(it.get_group(0));
        const int r = g / kPartWGs;
        const int pw = g % kPartWGs;
        const int tid = static_cast<int>(it.get_local_id(0));
        if (bp.p[r].greedy) return;
        lcnt[tid] = 0u;
        lmass[tid] = 0.0f;
        sycl::group_barrier(it.get_group());
        const float *row = logits + static_cast<size_t>(r) * V;
        const float rmax = d_rmax[r];
        const float inv_t = bp.p[r].inv_t;
        const float min_p_thr = (bp.p[r].min_p > 0.0f) ? (rmax + sycl::log(bp.p[r].min_p) / inv_t) : -std::numeric_limits<float>::infinity();
        const int i0 = (UV * pw) / kPartWGs;
        const int i1 = (UV * (pw + 1)) / kPartWGs;
        uint32_t tail_c = 0u;
        float tail_m = 0.0f;
        for (int i = i0 + tid; i < i1; i += kWG) {
          const float v = row[i];
          if (v < min_p_thr) continue;
          const float delta = (rmax - v) * inv_t;
          const int b = static_cast<int>(delta * kBinScale);
          if (b >= kBins - 1) {
            ++tail_c;
            if (delta < 40.0f) tail_m += sycl::exp(-delta);
          } else {
            const int bc = b < 0 ? 0 : b;
            const float w = sycl::exp(-delta);
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                             sycl::access::address_space::local_space>(lcnt[bc]).fetch_add(1u);
            sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                             sycl::access::address_space::local_space>(lmass[bc]).fetch_add(w);
          }
        }
        t_cnt[tid] = tail_c;
        t_mass[tid] = tail_m;
        sycl::group_barrier(it.get_group());
        for (int s = kWG / 2; s > 0; s >>= 1) {
          if (tid < s) {
            t_cnt[tid] += t_cnt[tid + s];
            t_mass[tid] += t_mass[tid + s];
          }
          sycl::group_barrier(it.get_group());
        }
        if (tid == 0) {
          lcnt[kBins - 1] = t_cnt[0];
          lmass[kBins - 1] = t_mass[0];
        }
        sycl::group_barrier(it.get_group());
        d_pcnt[static_cast<size_t>(g) * kBins + tid] = lcnt[tid];
        d_pmass[static_cast<size_t>(g) * kBins + tid] = lmass[tid];
      });
    });

    // Pass 2b: merge 32 histograms -> threshold bin cut + Z
    q.submit([&](sycl::handler &h) {
      sycl::local_accessor<uint32_t, 1> mcnt(sycl::range<1>(kBins), h);
      sycl::local_accessor<float, 1> mmass(sycl::range<1>(kBins), h);
      h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kBins, kBins), [=](sycl::nd_item<1> it) {
        const int r = static_cast<int>(it.get_group(0));
        const int b = static_cast<int>(it.get_local_id(0));
        if (bp.p[r].greedy) return;
        uint32_t sc = 0u;
        float sm = 0.0f;
        for (int pw = 0; pw < kPartWGs; ++pw) {
          const size_t idx = (static_cast<size_t>(r) * kPartWGs + pw) * kBins + b;
          sc += d_pcnt[idx];
          sm += d_pmass[idx];
        }
        mcnt[b] = sc;
        mmass[b] = sm;
        sycl::group_barrier(it.get_group());
        if (b == 0) {
          float z = 0.0f;
          for (int k = 0; k < kBins; ++k) z += mmass[k];
          d_z[r] = z;
          const float target = bp.p[r].top_p * z;
          const int tk = bp.p[r].top_k;
          uint32_t cum_c = 0;
          float cum_m = 0.0f;
          int cut = kBins - 1;
          for (int k = 0; k < kBins; ++k) {
            cum_c += mcnt[k];
            cum_m += mmass[k];
            if ((tk > 0 && static_cast<int>(cum_c) >= tk) || (bp.p[r].top_p < 1.0f && cum_m >= target)) {
              cut = k;
              break;
            }
          }
          d_bcut[r] = cut;
          d_ccnt[r] = 0u;
        }
      });
    });

    // Pass 3a: 32 WGs per row collect candidates within cut bin into global cand_val/cand_id
    q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows * kPartWGs) * kWG, kWG), [=](sycl::nd_item<1> it) {
        const int g = static_cast<int>(it.get_group(0));
        const int r = g / kPartWGs;
        const int pw = g % kPartWGs;
        const int tid = static_cast<int>(it.get_local_id(0));
        if (bp.p[r].greedy) return;
        const int cut = d_bcut[r];
        if (cut >= kBins - 1) return;  // wide tail -> handled below
        const float *row = logits + static_cast<size_t>(r) * V;
        const float rmax = d_rmax[r];
        const float inv_t = bp.p[r].inv_t;
        const float max_delta = static_cast<float>(cut + 1) / kBinScale;
        const float min_p_thr = (bp.p[r].min_p > 0.0f) ? (rmax + sycl::log(bp.p[r].min_p) / inv_t) : -std::numeric_limits<float>::infinity();
        const int i0 = (UV * pw) / kPartWGs;
        const int i1 = (UV * (pw + 1)) / kPartWGs;
        float *cv = d_cval + static_cast<size_t>(r) * kMaxCands;
        int32_t *ci = d_cid + static_cast<size_t>(r) * kMaxCands;
        for (int i = i0 + tid; i < i1; i += kWG) {
          const float v = row[i];
          if (v < min_p_thr) continue;
          const float delta = (rmax - v) * inv_t;
          if (delta <= max_delta) {
            const uint32_t pos = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                  sycl::access::address_space::global_space>(d_ccnt[r]).fetch_add(1u);
            if (pos < kMaxCands) {
              cv[pos] = v;
              ci[pos] = i;
            }
          }
        }
      });
    });

    // Pass 3b: sort collected candidates in SLM, apply exact top_k / top_p, and sample!
    q.submit([&](sycl::handler &h) {
      sycl::local_accessor<float, 1> sv(sycl::range<1>(kMaxCands), h);
      sycl::local_accessor<int32_t, 1> si(sycl::range<1>(kMaxCands), h);
      h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWG, kWG), [=](sycl::nd_item<1> it) {
        const int r = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        if (bp.p[r].greedy) return;
        const uint32_t n = d_ccnt[r];
        if (d_bcut[r] >= kBins - 1 || n == 0 || n > kMaxCands) {
          if (tid == 0) d_out[r] = -1;  // exact CPU fallback for ultra-flat distributions
          return;
        }
        const float *cv = d_cval + static_cast<size_t>(r) * kMaxCands;
        const int32_t *ci = d_cid + static_cast<size_t>(r) * kMaxCands;
        uint32_t p2 = 1;
        while (p2 < n) p2 <<= 1;
        for (uint32_t i = tid; i < p2; i += kWG) {
          if (i < n) {
            sv[i] = cv[i];
            si[i] = ci[i];
          } else {
            sv[i] = -std::numeric_limits<float>::infinity();
            si[i] = UV;
          }
        }
        sycl::group_barrier(it.get_group());
        for (uint32_t k = 2; k <= p2; k <<= 1) {
          for (uint32_t j = k >> 1; j > 0; j >>= 1) {
            for (uint32_t i = tid; i < p2; i += kWG) {
              const uint32_t ixj = i ^ j;
              if (ixj > i) {
                const bool asc = ((i & k) == 0);
                const float vi = sv[i], vj = sv[ixj];
                const int32_t ii = si[i], ij = si[ixj];
                const bool i_better = (vi > vj) || (vi == vj && ii < ij);
                if ((asc && !i_better) || (!asc && i_better)) {
                  sv[i] = vj; sv[ixj] = vi;
                  si[i] = ij; si[ixj] = ii;
                }
              }
            }
            sycl::group_barrier(it.get_group());
          }
        }
        if (tid == 0) {
          const float rmax = d_rmax[r];
          const float inv_t = bp.p[r].inv_t;
          uint32_t keep = n;
          if (bp.p[r].top_k > 0 && static_cast<uint32_t>(bp.p[r].top_k) < keep) keep = static_cast<uint32_t>(bp.p[r].top_k);
          const float z_full = d_z[r];
          float acc_p = 0.0f;
          uint32_t final_k = keep;
          if (bp.p[r].top_p < 1.0f) {
            const float thr = bp.p[r].top_p * z_full;
            for (uint32_t i = 0; i < keep; ++i) {
              acc_p += sycl::exp((sv[i] - rmax) * inv_t);
              if (acc_p >= thr) {
                final_k = i + 1;
                break;
              }
            }
          }
          if (bp.p[r].coupled) {
            float best_g = -std::numeric_limits<float>::infinity();
            int32_t pick = si[0];
            for (uint32_t i = 0; i < final_k; ++i) {
              const float lp = (sv[i] - rmax) * inv_t;
              const float g = lp + util::gumbel(bp.p[r].rng_key, bp.p[r].rng_pos, si[i]);
              if (g > best_g || (g == best_g && si[i] < pick)) {
                best_g = g;
                pick = si[i];
              }
            }
            d_out[r] = pick;
          } else {
            float z_keep = 0.0f;
            for (uint32_t i = 0; i < final_k; ++i) z_keep += sycl::exp((sv[i] - rmax) * inv_t);
            const float u = ((static_cast<float>(static_cast<uint32_t>(util::mix64(bp.p[r].rng_key ^ util::mix64(bp.p[r].rng_pos)) >> 40)) + 0.5f) * (1.0f / 16777216.0f)) * z_keep;
            float run = 0.0f;
            int32_t pick = si[final_k - 1];
            for (uint32_t i = 0; i < final_k; ++i) {
              run += sycl::exp((sv[i] - rmax) * inv_t);
              if (run >= u) {
                pick = si[i];
                break;
              }
            }
            d_out[r] = pick;
          }
        }
      });
    });

    q.wait();
      q.memcpy(host_out, d_out, static_cast<size_t>(rows) * sizeof(int32_t)).wait();
    for (int r = 0; r < rows; ++r)
      if (host_out[r] < 0) return false;
    return true;
  }
};

}  // namespace xenithium::arch::inkling2
