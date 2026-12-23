#include "kernels.hpp"

#include <cmath>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::arch::inkling2 {

namespace esimd = sycl::ext::intel::esimd;

namespace {

inline float fp16_bits_to_f32(uint16_t h) {
  sycl::half hf;
  hf = sycl::bit_cast<sycl::half>(h);
  return static_cast<float>(hf);
}

// 64-point orthogonal Walsh-Hadamard transform (exact 1/8 scaling, zero spill in registers).
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline esimd::simd<float, 64> wht64_esimd(esimd::simd<float, 64> v) {
  auto stage = [](esimd::simd<float, 64> x, int stride) {
    esimd::simd<float, 64> y;
    for (int base = 0; base < 64; base += stride * 2) {
      for (int i = 0; i < stride; ++i) {
        const float a = x[base + i];
        const float b = x[base + i + stride];
        y[base + i] = a + b;
        y[base + i + stride] = a - b;
      }
    }
    return y;
  };
  v = stage(v, 1);
  v = stage(v, 2);
  v = stage(v, 4);
  v = stage(v, 8);
  v = stage(v, 16);
  v = stage(v, 32);
  return v * 0.125f;
}

}  // namespace

sycl::event k_embed_q8_norm(sycl::queue &q, const int32_t *ids, const uint8_t *emb_q8, const bf16 *norm_w,
                            bf16 *out, int rows, int hidden, float eps) {
  constexpr int kWG = 128;
  const int nb = hidden / 32;
  const size_t row_bytes = static_cast<size_t>(nb) * 34;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(kWG), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWG, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int r = static_cast<int>(it.get_group(0));
      const int tid = static_cast<int>(it.get_local_id(0));
      const int32_t id = ids[r];
      const uint8_t *src = emb_q8 + static_cast<size_t>(id) * row_bytes;
      float ssq = 0.0f;
      for (int c = tid; c < hidden; c += kWG) {
        const int b = c >> 5;
        const int j = c & 31;
        const uint8_t *bp = src + b * 34;
        const uint16_t d_bits = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
        const float d = fp16_bits_to_f32(d_bits);
        const int8_t qv = static_cast<int8_t>(bp[2 + j]);
        const float x = d * static_cast<float>(qv);
        ssq += x * x;
      }
      {
        auto sg = it.get_sub_group();
        const float sg_sum = sycl::reduce_over_group(sg, ssq, sycl::plus<float>());
        if (sg.get_local_linear_id() == 0) smem[sg.get_group_linear_id()] = sg_sum;
        sycl::group_barrier(it.get_group());
        if (tid == 0) {
          float tot = 0.0f;
          for (int w = 0; w < kWG / 16; ++w) tot += smem[w];
          smem[0] = tot;
        }
        sycl::group_barrier(it.get_group());
      }
      const float rstd = sycl::rsqrt(smem[0] / static_cast<float>(hidden) + eps);
      bf16 *dst = out + static_cast<size_t>(r) * hidden;
      for (int c = tid; c < hidden; c += kWG) {
        const int b = c >> 5;
        const int j = c & 31;
        const uint8_t *bp = src + b * 34;
        const uint16_t d_bits = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
        const float d = fp16_bits_to_f32(d_bits);
        const int8_t qv = static_cast<int8_t>(bp[2 + j]);
        const float x = d * static_cast<float>(qv);
        dst[c] = bf16(x * rstd * static_cast<float>(norm_w[c]));
      }
    });
  });
}

sycl::event k_rmsnorm_bf16(sycl::queue &q, const bf16 *x, const bf16 *w, bf16 *out, int rows, int hidden, float eps) {
  constexpr int kWG = 128;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(kWG), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWG, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int r = static_cast<int>(it.get_group(0));
      const int tid = static_cast<int>(it.get_local_id(0));
      const bf16 *xr = x + static_cast<size_t>(r) * hidden;
      bf16 *yr = out + static_cast<size_t>(r) * hidden;
      float ssq = 0.0f;
      for (int c = tid; c < hidden; c += kWG) {
        const float v = static_cast<float>(xr[c]);
        ssq += v * v;
      }
      {
        auto sg = it.get_sub_group();
        const float sg_sum = sycl::reduce_over_group(sg, ssq, sycl::plus<float>());
        if (sg.get_local_linear_id() == 0) smem[sg.get_group_linear_id()] = sg_sum;
        sycl::group_barrier(it.get_group());
        if (tid == 0) {
          float tot = 0.0f;
          for (int w = 0; w < kWG / 16; ++w) tot += smem[w];
          smem[0] = tot;
        }
        sycl::group_barrier(it.get_group());
      }
      const float rstd = sycl::rsqrt(smem[0] / static_cast<float>(hidden) + eps);
      for (int c = tid; c < hidden; c += kWG) {
        yr[c] = bf16(static_cast<float>(xr[c]) * rstd * static_cast<float>(w[c]));
      }
    });
  });
}

sycl::event k_attn_res(sycl::queue &q, const bf16 *stack, int n_stack, int stack_stride_elems,
                       const bf16 *last, const bf16 *addend, const float *queries, int n_q,
                       const bf16 *norm_w, bf16 *out_bf16, float *out_f32,
                       int rows, int hidden, float eps, bool normalize_values) {
  // Max sources = n_stack + 1 <= 8 (max_blocks = 4 in Inkling-2-Mini).
  constexpr int kWG = 128;
  constexpr int kMaxSrc = 12;
  const int n_src = n_stack + 1;
  const int total_groups = rows * n_q;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(kWG), h);
    sycl::local_accessor<float, 1> s_dot(sycl::range<1>(kMaxSrc), h);
    sycl::local_accessor<float, 1> s_rstd(sycl::range<1>(kMaxSrc), h);
    sycl::local_accessor<float, 1> s_wt(sycl::range<1>(kMaxSrc), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(total_groups) * kWG, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int g = static_cast<int>(it.get_group(0));
      const int qid = g % n_q;
      const int t = g / n_q;
      const int tid = static_cast<int>(it.get_local_id(0));
      const float *qrow = queries + static_cast<size_t>(qid) * hidden;
      const size_t toff = static_cast<size_t>(t) * hidden;

      auto load_src = [&](int s, int c) -> float {
        if (s < n_stack) return static_cast<float>(stack[static_cast<size_t>(s) * stack_stride_elems + toff + c]);
        float v = last ? static_cast<float>(last[toff + c]) : 0.0f;
        if (addend) v += static_cast<float>(addend[toff + c]);
        return v;
      };

      // Pass 1: per-source rstd and dot(q, x)
      for (int s = 0; s < n_src; ++s) {
        float ssq = 0.0f;
        float dp = 0.0f;
        for (int c = tid; c < hidden; c += kWG) {
          const float x = load_src(s, c);
          ssq += x * x;
          dp += qrow[c] * x;
        }
        smem[tid] = ssq;
        sycl::group_barrier(it.get_group());
        for (int k = kWG / 2; k > 0; k >>= 1) {
          if (tid < k) smem[tid] += smem[tid + k];
          sycl::group_barrier(it.get_group());
        }
        const float rstd = sycl::rsqrt(smem[0] / static_cast<float>(hidden) + eps);
        smem[tid] = dp;
        sycl::group_barrier(it.get_group());
        for (int k = kWG / 2; k > 0; k >>= 1) {
          if (tid < k) smem[tid] += smem[tid + k];
          sycl::group_barrier(it.get_group());
        }
        if (tid == 0) {
          s_rstd[s] = rstd;
          s_dot[s] = smem[0] * rstd;
        }
        sycl::group_barrier(it.get_group());
      }

      if (tid == 0) {
        float mx = s_dot[0];
        for (int s = 1; s < n_src; ++s) mx = sycl::fmax(mx, s_dot[s]);
        float sum_p = 0.0f;
        for (int s = 0; s < n_src; ++s) {
          const float p = sycl::exp(s_dot[s] - mx);
          s_wt[s] = p;
          sum_p += p;
        }
        const float inv_sum = 1.0f / sum_p;
        for (int s = 0; s < n_src; ++s) {
          float w = s_wt[s] * inv_sum;
          if (normalize_values) w *= s_rstd[s];
          s_wt[s] = w;
        }
      }
      sycl::group_barrier(it.get_group());

      const bool do_norm = (norm_w != nullptr && out_bf16 != nullptr);
      const size_t out_off = (static_cast<size_t>(qid) * rows + t) * hidden;
      if (!do_norm) {
        for (int c = tid; c < hidden; c += kWG) {
          float acc = 0.0f;
          for (int s = 0; s < n_src; ++s) acc += s_wt[s] * load_src(s, c);
          out_f32[out_off + c] = acc;
        }
      } else {
        float ssq = 0.0f;
        for (int c = tid; c < hidden; c += kWG) {
          float acc = 0.0f;
          for (int s = 0; s < n_src; ++s) acc += s_wt[s] * load_src(s, c);
          ssq += acc * acc;
        }
        smem[tid] = ssq;
        sycl::group_barrier(it.get_group());
        for (int k = kWG / 2; k > 0; k >>= 1) {
          if (tid < k) smem[tid] += smem[tid + k];
          sycl::group_barrier(it.get_group());
        }
        const float out_rstd = sycl::rsqrt(smem[0] / static_cast<float>(hidden) + eps);
        const bf16 *nw = norm_w + static_cast<size_t>(qid) * hidden;
        for (int c = tid; c < hidden; c += kWG) {
          float acc = 0.0f;
          for (int s = 0; s < n_src; ++s) acc += s_wt[s] * load_src(s, c);
          out_bf16[out_off + c] = bf16(acc * out_rstd * static_cast<float>(nw[c]));
        }
      }
    });
  });
}

sycl::event k_ctrl_pair_rmsnorm(sycl::queue &q, const float *dest, bool dest_broadcast,
                                const float *msg, bf16 *pair_out, int S, int rows, int hidden, float eps) {
  constexpr int kWG = 128;
  const int total = S * rows;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(kWG), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(total) * kWG, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int g = static_cast<int>(it.get_group(0));
      const int s = g / rows;
      const int t = g % rows;
      const int tid = static_cast<int>(it.get_local_id(0));
      const float *dptr = dest + (static_cast<size_t>(dest_broadcast ? 0 : s) * rows + t) * hidden;
      const float *mptr = msg + (static_cast<size_t>(s) * rows + t) * hidden;
      bf16 *optr = pair_out + (static_cast<size_t>(s) * rows + t) * (2 * hidden);

      float ssq_d = 0.0f, ssq_m = 0.0f;
      for (int c = tid; c < hidden; c += kWG) {
        const float dv = dptr[c];
        const float mv = mptr[c];
        ssq_d += dv * dv;
        ssq_m += mv * mv;
      }
      {
        auto sg = it.get_sub_group();
        const float sg_sum = sycl::reduce_over_group(sg, ssq_d, sycl::plus<float>());
        if (sg.get_local_linear_id() == 0) smem[sg.get_group_linear_id()] = sg_sum;
        sycl::group_barrier(it.get_group());
        if (tid == 0) {
          float tot = 0.0f;
          for (int w = 0; w < kWG / 16; ++w) tot += smem[w];
          smem[0] = tot;
        }
        sycl::group_barrier(it.get_group());
      }
      const float rd = sycl::rsqrt(smem[0] / static_cast<float>(hidden) + eps);
      {
        auto sg = it.get_sub_group();
        const float sg_sum = sycl::reduce_over_group(sg, ssq_m, sycl::plus<float>());
        if (sg.get_local_linear_id() == 0) smem[sg.get_group_linear_id()] = sg_sum;
        sycl::group_barrier(it.get_group());
        if (tid == 0) {
          float tot = 0.0f;
          for (int w = 0; w < kWG / 16; ++w) tot += smem[w];
          smem[0] = tot;
        }
        sycl::group_barrier(it.get_group());
      }
      const float rm = sycl::rsqrt(smem[0] / static_cast<float>(hidden) + eps);
      for (int c = tid; c < hidden; c += kWG) {
        optr[c] = bf16(dptr[c] * rd);
        optr[hidden + c] = bf16(mptr[c] * rm);
      }
    });
  });
}

sycl::event k_ctrl_blend_rmsnorm(sycl::queue &q, const float *dest, bool dest_broadcast,
                                 const float *msg, const float *gain_forget, const bf16 *norm_w,
                                 bool norm_broadcast, bf16 *out, int S, int rows, int hidden, float eps) {
  constexpr int kWG = 128;
  const int total = S * rows;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(kWG), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(total) * kWG, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int g = static_cast<int>(it.get_group(0));
      const int s = g / rows;
      const int t = g % rows;
      const int tid = static_cast<int>(it.get_local_id(0));
      const float *dptr = dest + (static_cast<size_t>(dest_broadcast ? 0 : s) * rows + t) * hidden;
      const float *mptr = msg + (static_cast<size_t>(s) * rows + t) * hidden;
      const float *gf = gain_forget + (static_cast<size_t>(s) * rows + t) * (2 * hidden);
      const bf16 *nw = norm_w + static_cast<size_t>(norm_broadcast ? 0 : s) * hidden;
      bf16 *optr = out + (static_cast<size_t>(s) * rows + t) * hidden;

      float ssq = 0.0f;
      for (int c = tid; c < hidden; c += kWG) {
        const float gn = sycl::tanh(gf[c]);
        const float fg = sycl::tanh(gf[hidden + c]);
        const float b = (1.0f - fg) * dptr[c] + gn * mptr[c];
        ssq += b * b;
      }
      {
        auto sg = it.get_sub_group();
        const float sg_sum = sycl::reduce_over_group(sg, ssq, sycl::plus<float>());
        if (sg.get_local_linear_id() == 0) smem[sg.get_group_linear_id()] = sg_sum;
        sycl::group_barrier(it.get_group());
        if (tid == 0) {
          float tot = 0.0f;
          for (int w = 0; w < kWG / 16; ++w) tot += smem[w];
          smem[0] = tot;
        }
        sycl::group_barrier(it.get_group());
      }
      const float rstd = sycl::rsqrt(smem[0] / static_cast<float>(hidden) + eps);
      for (int c = tid; c < hidden; c += kWG) {
        const float gn = sycl::tanh(gf[c]);
        const float fg = sycl::tanh(gf[hidden + c]);
        const float b = (1.0f - fg) * dptr[c] + gn * mptr[c];
        optr[c] = bf16(b * rstd * static_cast<float>(nw[c]));
      }
    });
  });
}

sycl::event k_sconv_static(sycl::queue &q, const bf16 *x, const bf16 *w, const bf16 *hist_in, bf16 *hist_out,
                           const bf16 *res, const bf16 *addend, bf16 *out,
                           int rows, int C, int pos0_val, bool update_hist, const int32_t *pos0_dev, const float *x_f32) {
  // Static W=4 conv: oldest tap first (w[c,0]*x[t-3] + w[c,1]*x[t-2] + w[c,2]*x[t-1] + w[c,3]*x[t] + x[t]) * 5^-0.5.
  // hist stores last 3 previous inputs at circular indices (pos & 3): hist[(pos & 3) * C + c].
  constexpr float kScale = 0.44721359549995793f;  // 5^-0.5
  constexpr int kWG = 128;
  const int n_grp = (C + kWG - 1) / kWG;

  if (rows <= 1) {
    return q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_grp) * kWG, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int c = static_cast<int>(it.get_global_id(0));
        if (c >= C || rows <= 0) return;
        const float w0 = static_cast<float>(w[c * 4 + 0]);
        const float w1 = static_cast<float>(w[c * 4 + 1]);
        const float w2 = static_cast<float>(w[c * 4 + 2]);
        const float w3 = static_cast<float>(w[c * 4 + 3]);
        const int pos0 = pos0_dev ? pos0_dev[0] : pos0_val;
        const float h3 = (pos0 >= 3) ? static_cast<float>(hist_in[static_cast<size_t>((pos0 - 3) & 3) * C + c]) : 0.0f;
        const float h2 = (pos0 >= 2) ? static_cast<float>(hist_in[static_cast<size_t>((pos0 - 2) & 3) * C + c]) : 0.0f;
        const float h1 = (pos0 >= 1) ? static_cast<float>(hist_in[static_cast<size_t>((pos0 - 1) & 3) * C + c]) : 0.0f;
        const bf16 cur_b = x_f32 ? bf16(x_f32[c]) : x[c];
        const float cur = static_cast<float>(cur_b);
        const float conv = (w0 * h3 + w1 * h2 + w2 * h1 + w3 * cur + cur) * kScale;
        bf16 y_b = bf16(conv);
        if (addend) {
          float acc = static_cast<float>(addend[c]);
          if (res) acc = static_cast<float>(res[c]) + acc;
          y_b = bf16(acc + static_cast<float>(y_b));
        }
        out[c] = y_b;
        if (update_hist) hist_out[static_cast<size_t>(pos0 & 3) * C + c] = cur_b;
      });
    });
  }

  // Parallel across ALL rows (W=4 FIR has ZERO recurrence!). Separate race-free 4-row hist epilogue.
  auto ev = q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * n_grp * kWG, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int g = static_cast<int>(it.get_group(0));
      const int t = g / n_grp;
      const int cg = g % n_grp;
      const int c = cg * kWG + static_cast<int>(it.get_local_id(0));
      if (c >= C) return;

      const float w0 = static_cast<float>(w[c * 4 + 0]);
      const float w1 = static_cast<float>(w[c * 4 + 1]);
      const float w2 = static_cast<float>(w[c * 4 + 2]);
      const float w3 = static_cast<float>(w[c * 4 + 3]);
      const int pos0 = pos0_dev ? pos0_dev[0] : pos0_val;

      auto load_tap = [&](int lag) -> float {
        const int idx = t - lag;
        if (idx >= 0) {
          const size_t off = static_cast<size_t>(idx) * C + c;
          return static_cast<float>(x_f32 ? bf16(x_f32[off]) : x[off]);
        }
        const int p = pos0 + idx;
        return (p >= 0) ? static_cast<float>(hist_in[static_cast<size_t>(p & 3) * C + c]) : 0.0f;
      };

      const float cur = load_tap(0);
      const float h1 = load_tap(1);
      const float h2 = load_tap(2);
      const float h3 = load_tap(3);
      const float conv = (w0 * h3 + w1 * h2 + w2 * h1 + w3 * cur + cur) * kScale;
      bf16 y_b = bf16(conv);
      const size_t off = static_cast<size_t>(t) * C + c;
      if (addend) {
        float acc = static_cast<float>(addend[off]);
        if (res) acc = static_cast<float>(res[off]) + acc;
        y_b = bf16(acc + static_cast<float>(y_b));
      }
      out[off] = y_b;
    });
  });

  if (update_hist) {
    const int n_tail = (rows < 4) ? rows : 4;
    ev = q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_grp) * kWG, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int c = static_cast<int>(it.get_global_id(0));
        if (c >= C) return;
        const int pos0 = pos0_dev ? pos0_dev[0] : pos0_val;
        for (int k = 0; k < n_tail; ++k) {
          const int t = rows - n_tail + k;
          const size_t off = static_cast<size_t>(t) * C + c;
          hist_out[static_cast<size_t>((pos0 + t) & 3) * C + c] = x_f32 ? bf16(x_f32[off]) : x[off];
        }
      });
    });
  }
  return ev;
}

sycl::event k_attn_kv_sconv_norm(sycl::queue &q, const bf16 *k_in, const bf16 *v_in,
                                 const bf16 *wk, const bf16 *wv,
                                 const float *dyn_k, const float *dyn_v,
                                 const bf16 *k_hist_in, bf16 *k_hist_out,
                                 const bf16 *v_hist_in, bf16 *v_hist_out,
                                 bf16 *k_out, bf16 *v_out,
                                 int rows, int kv_heads, int head_dim, int pos0_val,
                                 float qk_clip, float eps, bool update_hist, const int32_t *pos0_dev, const float *k_in_f32, const float *v_in_f32, int stride_f32, int k_col_off, int v_col_off) {
  // Parallel across ALL (row, is_v, kv_head) using 1 subgroup-16 (8 dims/lane) -> ZERO workgroup barriers!
  // Static: oldest-first scaled by 5^-0.5; Dynamic: newest-first (static_w[l,c] + dyn[t,h,l]) scaled by 9^-0.5 = 1/3.
  const int C = kv_heads * head_dim;
  const bool is_dyn = (dyn_k != nullptr);
  const float scale = is_dyn ? (1.0f / 3.0f) : 0.44721359549995793f;
  const int n_heads2 = 2 * kv_heads;
  const int total_sg = rows * n_heads2;
  constexpr int kSgPerWg = 8;
  const int n_wgs = (total_sg + kSgPerWg - 1) / kSgPerWg;

  auto ev = q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(n_wgs) * (kSgPerWg * 16), kSgPerWg * 16),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
          auto sg = it.get_sub_group();
          const int sg_id = static_cast<int>(it.get_group(0)) * kSgPerWg + static_cast<int>(sg.get_group_linear_id());
          if (sg_id >= total_sg) return;
          const int lane = static_cast<int>(sg.get_local_linear_id());
          const int t = sg_id / n_heads2;
          const int vh = sg_id % n_heads2;
          const bool is_v = (vh >= kv_heads);
          const int head = is_v ? (vh - kv_heads) : vh;

          const bf16 *xin = is_v ? v_in : k_in;
          const bf16 *wp = is_v ? wv : wk;
          const float *dp = is_v ? dyn_v : dyn_k;
          const bf16 *hin = is_v ? v_hist_in : k_hist_in;
          bf16 *yout = is_v ? v_out : k_out;
          const float *fsrc = is_v ? v_in_f32 : k_in_f32;
          const int fcol = is_v ? v_col_off : k_col_off;
          const int fstride = (stride_f32 > 0) ? stride_f32 : C;
          const int pos0 = pos0_dev ? pos0_dev[0] : pos0_val;

          float dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f, dt3 = 0.0f;
          if (is_dyn) {
            const float *dt = dp + (static_cast<size_t>(t) * kv_heads + head) * 4;
            dt0 = dt[0]; dt1 = dt[1]; dt2 = dt[2]; dt3 = dt[3];
          }

          float yv[8];
          float ssq = 0.0f;
          const int d0 = lane * 8;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int c = head * head_dim + d0 + j;
            auto load_tap = [&](int lag) -> float {
              const int idx = t - lag;
              if (idx >= 0) {
                return static_cast<float>(fsrc ? bf16(fsrc[static_cast<size_t>(idx) * fstride + fcol + c])
                                               : xin[static_cast<size_t>(idx) * C + c]);
              }
              const int p = pos0 + idx;
              return (p >= 0) ? static_cast<float>(hin[static_cast<size_t>(p & 3) * C + c]) : 0.0f;
            };
            const float cur = load_tap(0);
            const float h1 = load_tap(1);
            const float h2 = load_tap(2);
            const float h3 = load_tap(3);
            float conv = 0.0f;
            if (is_dyn) {
              const float sw0 = static_cast<float>(wp[0 * C + c]);
              const float sw1 = static_cast<float>(wp[1 * C + c]);
              const float sw2 = static_cast<float>(wp[2 * C + c]);
              const float sw3 = static_cast<float>(wp[3 * C + c]);
              conv = ((sw0 + dt0) * cur + (sw1 + dt1) * h1 + (sw2 + dt2) * h2 + (sw3 + dt3) * h3 + cur) * scale;
            } else {
              const float sw0 = static_cast<float>(wp[c * 4 + 0]);
              const float sw1 = static_cast<float>(wp[c * 4 + 1]);
              const float sw2 = static_cast<float>(wp[c * 4 + 2]);
              const float sw3 = static_cast<float>(wp[c * 4 + 3]);
              conv = (sw0 * h3 + sw1 * h2 + sw2 * h1 + sw3 * cur + cur) * scale;
            }
            // Round conv output to bf16 before K-clip / V-norm (exact match to ops/sconv.py:794!)
            const float y = static_cast<float>(bf16(conv));
            yv[j] = y;
            ssq += y * y;
          }

          const float tot_ssq = sycl::reduce_over_group(sg, ssq, sycl::plus<float>());
          float mult = 1.0f;
          if (is_v) {
            mult = sycl::rsqrt(tot_ssq / static_cast<float>(head_dim) + eps);
          } else {
            const float nrm = (tot_ssq > 0.0f) ? sycl::sqrt(tot_ssq) : 0.0f;
            mult = sycl::fmin(qk_clip / (nrm + eps), 1.0f);
          }

          const size_t out_base = static_cast<size_t>(t) * C + head * head_dim + d0;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            yout[out_base + j] = bf16(yv[j] * mult);
          }
        });
  });

  if (update_hist) {
    const int n_tail = (rows < 4) ? rows : 4;
    const int n_cgrp = (C + 127) / 128;
    ev = q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(2 * n_cgrp) * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int g = static_cast<int>(it.get_group(0));
        const bool is_v = (g >= n_cgrp);
        const int cg = is_v ? (g - n_cgrp) : g;
        const int c = cg * 128 + static_cast<int>(it.get_local_id(0));
        if (c >= C) return;
        const bf16 *xin = is_v ? v_in : k_in;
        bf16 *hout = is_v ? v_hist_out : k_hist_out;
        const float *fsrc = is_v ? v_in_f32 : k_in_f32;
        const int fcol = is_v ? v_col_off : k_col_off;
        const int fstride = (stride_f32 > 0) ? stride_f32 : C;
        const int pos0 = pos0_dev ? pos0_dev[0] : pos0_val;
        for (int k = 0; k < n_tail; ++k) {
          const int t = rows - n_tail + k;
          const bf16 cur_b = fsrc ? bf16(fsrc[static_cast<size_t>(t) * fstride + fcol + c])
                                  : xin[static_cast<size_t>(t) * C + c];
          hout[static_cast<size_t>((pos0 + t) & 3) * C + c] = cur_b;
        }
      });
    });
  }
  return ev;
}

namespace {

// Zero-spill ESIMD XMX dpas<8,8> Q/R prologue for prefill (rows >= 32, rel_extent == 1024, d_rel == 16):
// 1 WG of 16 ESIMD threads per 8 (row, head) pairs:
//   - threads 0..7 clip Q[m, 0..127] and R[m, 0..15] -> store R[8, 16] bf16 into 256 B SLM
//   - all 16 threads compute 4 x 16 = 64 output cols of rel_logits via 4 xmx::dpas<8,8> + coalesced block_store!
sycl::event launch_qr_prologue_xmx(sycl::queue &q, const float *q_in, const float *r_in,
                                   const bf16 *q_scale, const bf16 *r_scale, const bf16 *rel_proj,
                                   bf16 *q_out, bf16 *rel_out,
                                   int rows, int heads, int rel_extent,
                                   int pos0_val, float qk_clip, float rel_clip, float eps,
                                   bool is_global, int n_floor, float alpha, const int32_t *pos0_dev, int q_stride) {
  namespace xmx = sycl::ext::intel::esimd::xmx;
  constexpr int kWG = 16;
  const int total_rh = rows * heads;
  const int n_mblk = (total_rh + 7) / 8;
  const int qst = (q_stride > 0) ? q_stride : (heads * 128);

  return q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(n_mblk) * kWG, kWG),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<256>();
          const int mblk = static_cast<int>(it.get_group(0));
          const int lid = static_cast<int>(it.get_local_id(0));
          const int pos0 = pos0_dev ? pos0_dev[0] : pos0_val;
          const int rh0 = mblk * 8;

          if (lid < 8) {
            const int rh = rh0 + lid;
            if (rh < total_rh) {
              const int t = rh / heads;
              const int hd = rh % heads;
              float tau = 1.0f;
              if (is_global) {
                const float ratio = static_cast<float>(pos0 + t + 1) / static_cast<float>(n_floor);
                if (ratio > 1.0f) tau = 1.0f + alpha * esimd::log(ratio);
              }
              const size_t qin_off = static_cast<size_t>(t) * qst + static_cast<size_t>(hd) * 128;
              const size_t qout_off = static_cast<size_t>(rh) * 128;
              esimd::simd<float, 64> q0 = esimd::block_load<float, 64>(q_in + qin_off) *
                                          esimd::convert<float>(esimd::block_load<bf16, 64>(q_scale + hd * 128));
              esimd::simd<float, 64> q1 = esimd::block_load<float, 64>(q_in + qin_off + 64) *
                                          esimd::convert<float>(esimd::block_load<bf16, 64>(q_scale + hd * 128 + 64));
              const float qssq = esimd::reduce<float>(q0 * q0 + q1 * q1, std::plus<>{});
              const float qn = (qssq > 0.0f) ? esimd::sqrt(qssq) : 0.0f;
              const float qsc_val = qk_clip / (qn + eps);
              const float qsc = (qsc_val < 1.0f) ? qsc_val : 1.0f;
              q0 *= qsc;
              q1 *= qsc;
              if (is_global) {
                q0 = esimd::convert<float>(esimd::convert<bf16>(q0)) * tau;
                q1 = esimd::convert<float>(esimd::convert<bf16>(q1)) * tau;
              }
              esimd::block_store<bf16, 64>(q_out + qout_off, esimd::convert<bf16>(q0));
              esimd::block_store<bf16, 64>(q_out + qout_off + 64, esimd::convert<bf16>(q1));

              esimd::simd<float, 16> rv = esimd::block_load<float, 16>(r_in + static_cast<size_t>(rh) * 16) *
                                          esimd::convert<float>(esimd::block_load<bf16, 16>(r_scale + hd * 16));
              const float rssq = esimd::reduce<float>(rv * rv, std::plus<>{});
              const float rn = (rssq > 0.0f) ? esimd::sqrt(rssq) : 0.0f;
              const float rsc_val = rel_clip / (rn + eps);
              const float rsc = (rsc_val < 1.0f) ? rsc_val : 1.0f;
              rv *= rsc;
              if (is_global) rv = esimd::convert<float>(esimd::convert<bf16>(rv)) * tau;
              esimd::slm_block_store<bf16, 16>(static_cast<uint32_t>(lid * 32), esimd::convert<bf16>(rv));
            } else {
              esimd::slm_block_store<bf16, 16>(static_cast<uint32_t>(lid * 32), esimd::simd<bf16, 16>(bf16(0.0f)));
            }
          }
          esimd::barrier();

          esimd::simd<bf16, 128> A = esimd::slm_block_load<bf16, 128>(0);
          const int e_base = lid * 64;
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int e0 = e_base + c * 16;
            esimd::simd<bf16, 256> B;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              esimd::simd<bf16, 16> r0 = esimd::block_load<bf16, 16>(rel_proj + static_cast<size_t>(2 * k) * rel_extent + e0);
              esimd::simd<bf16, 16> r1 = esimd::block_load<bf16, 16>(rel_proj + static_cast<size_t>(2 * k + 1) * rel_extent + e0);
              B.select<16, 2>(k * 32) = r0;
              B.select<16, 2>(k * 32 + 1) = r1;
            }
            esimd::simd<float, 128> C = xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B, A);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
              const int rh = rh0 + m;
              if (rh < total_rh) {
                esimd::block_store<bf16, 16>(rel_out + static_cast<size_t>(rh) * rel_extent + e0,
                                             esimd::convert<bf16>(C.select<16, 1>(m * 16).read()));
              }
            }
          }
        });
  });
}

}  // namespace

sycl::event k_attn_qr_prologue(sycl::queue &q, const float *q_in, const float *r_in,
                               const bf16 *q_scale, const bf16 *r_scale, const bf16 *rel_proj,
                               bf16 *q_out, bf16 *rel_out,
                               int rows, int heads, int head_dim, int d_rel, int rel_extent,
                               int pos0_val, float qk_clip, float rel_clip, float eps,
                               bool is_global, int n_floor, float alpha, const int32_t *pos0_dev, int q_stride) {
  if (rows <= 0 || rel_extent <= 0) return {};
  if (rows >= 32 && head_dim == 128 && d_rel == 16 && rel_extent == 1024) {
    return launch_qr_prologue_xmx(q, q_in, r_in, q_scale, r_scale, rel_proj, q_out, rel_out,
                                  rows, heads, rel_extent, pos0_val, qk_clip, rel_clip, eps,
                                  is_global, n_floor, alpha, pos0_dev, q_stride);
  }
  const int n_slices = (rel_extent + 127) / 128;
  const int total_wgs = rows * heads * n_slices;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(total_wgs) * 128, 128),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
          auto sg = it.get_sub_group();
          const int g = static_cast<int>(it.get_group(0));
          const int sl = g % n_slices;
          const int rh = g / n_slices;
          const int t = rh / heads;
          const int hd = rh % heads;
          const int d = static_cast<int>(it.get_local_id(0));
          const int lane = static_cast<int>(sg.get_local_linear_id());

          const int pos0 = pos0_dev ? pos0_dev[0] : pos0_val;
          const int qst = (q_stride > 0) ? q_stride : (heads * 128);
          float tau = 1.0f;
          if (is_global) {
            const float ratio = sycl::fmax(static_cast<float>(pos0 + t + 1) / static_cast<float>(n_floor), 1.0f);
            tau = 1.0f + alpha * sycl::log(ratio);
          }

          if (sl == 0 && d < 16) {
            const size_t qin_off = static_cast<size_t>(t) * qst + static_cast<size_t>(hd) * 128 + lane * 8;
            const size_t qoff = (static_cast<size_t>(t) * heads + hd) * 128 + lane * 8;
            float qv[8];
            float ssq = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              qv[j] = q_in[qin_off + j] * static_cast<float>(q_scale[hd * 128 + lane * 8 + j]);
              ssq += qv[j] * qv[j];
            }
            const float tot = sycl::reduce_over_group(sg, ssq, sycl::plus<float>());
            const float qn = (tot > 0.0f) ? sycl::sqrt(tot) : 0.0f;
            const float sc = sycl::fmin(qk_clip / (qn + eps), 1.0f);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              float qc = qv[j] * sc;
              if (is_global) qc = static_cast<float>(bf16(qc)) * tau;
              q_out[qoff + j] = bf16(qc);
            }
          }

          const size_t roff = (static_cast<size_t>(t) * heads + hd) * 16;
          const float rv = r_in[roff + lane] * static_cast<float>(r_scale[hd * 16 + lane]);
          const float r_ssq = sycl::reduce_over_group(sg, rv * rv, sycl::plus<float>());
          const float rn = (r_ssq > 0.0f) ? sycl::sqrt(r_ssq) : 0.0f;
          float rc = rv * sycl::fmin(rel_clip / (rn + eps), 1.0f);
          if (is_global) rc = static_cast<float>(bf16(rc)) * tau;
          const float r_q = static_cast<float>(bf16(rc));

          const int e = sl * 128 + d;
          if (e < rel_extent) {
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              const float ri = sycl::group_broadcast(sg, r_q, static_cast<size_t>(i));
              acc += ri * static_cast<float>(rel_proj[static_cast<size_t>(i) * rel_extent + e]);
            }
            rel_out[(static_cast<size_t>(t) * heads + hd) * rel_extent + e] = bf16(acc);
          }
        });
  });
}

sycl::event k_f32_to_bf16(sycl::queue &q, const float *in, bf16 *out, int64_t n) {
  constexpr int kWG = 256;
  const size_t g = static_cast<size_t>((n + kWG - 1) / kWG) * kWG;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(g, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int64_t i = static_cast<int64_t>(it.get_global_id(0));
      if (i < n) out[i] = bf16(in[i]);
    });
  });
}

sycl::event k_softcap_logits(sycl::queue &q, float *logits, int rows, int vocab, int unpadded_vocab, float cap) {
  constexpr int kWG = 256;
  const int64_t total = static_cast<int64_t>(rows) * vocab;
  const size_t g = static_cast<size_t>((total + kWG - 1) / kWG) * kWG;
  const float inv_cap = 1.0f / cap;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(g, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int64_t idx = static_cast<int64_t>(it.get_global_id(0));
      if (idx >= total) return;
      const int col = static_cast<int>(idx % vocab);
      if (col >= unpadded_vocab) {
        logits[idx] = -1e30f;
      } else {
        logits[idx] = cap * sycl::tanh(logits[idx] * inv_cap);
      }
    });
  });
}

sycl::event k_bf16_gemm_f32(sycl::queue &q, const bf16 *x, const bf16 *w, float *y, int M, int N, int K) {
  // Clean subgroup-16 GEMV/GEMM for small exact BF16 matrices (routers, sinks, dynamic conv proj, wr_du).
  constexpr int kSG = 16;
  const int64_t total = static_cast<int64_t>(M) * N;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(total) * kSG, kSG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int64_t out_idx = static_cast<int64_t>(it.get_group(0));
      const int m = static_cast<int>(out_idx / N);
      const int n = static_cast<int>(out_idx % N);
      const int lane = static_cast<int>(it.get_local_id(0));
      const bf16 *xr = x + static_cast<size_t>(m) * K;
      const bf16 *wr = w + static_cast<size_t>(n) * K;
      float acc = 0.0f;
      for (int k = lane; k < K; k += kSG) {
        acc += static_cast<float>(xr[k]) * static_cast<float>(wr[k]);
      }
      const float sum = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
      if (lane == 0) y[out_idx] = sum;
    });
  });
}

sycl::event k_q8_0_gemm_f32(sycl::queue &q, const bf16 *x, const uint8_t *w_q8, float *y, int M, int N, int K) {
  // Exact block-32 Q8_0 GEMM with subgroup-16 reduction (L2 uncached streaming via plain reads on BMG).
  constexpr int kSG = 16;
  const int nb = K / 32;
  const size_t rb = static_cast<size_t>(nb) * 34;
  const int64_t total = static_cast<int64_t>(M) * N;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(total) * kSG, kSG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int64_t out_idx = static_cast<int64_t>(it.get_group(0));
      const int m = static_cast<int>(out_idx / N);
      const int n = static_cast<int>(out_idx % N);
      const int lane = static_cast<int>(it.get_local_id(0));
      const bf16 *xr = x + static_cast<size_t>(m) * K;
      const uint8_t *wr = w_q8 + static_cast<size_t>(n) * rb;
      float acc = 0.0f;
      for (int b = lane; b < nb; b += kSG) {
        const uint8_t *bp = wr + b * 34;
        const uint16_t d_bits = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
        const float d = fp16_bits_to_f32(d_bits);
        const int base = b * 32;
        float bsum = 0.0f;
        for (int j = 0; j < 32; ++j) {
          bsum += static_cast<float>(xr[base + j]) * static_cast<float>(static_cast<int8_t>(bp[2 + j]));
        }
        acc += d * bsum;
      }
      const float sum = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
      if (lane == 0) y[out_idx] = sum;
    });
  });
}

}  // namespace xenithium::arch::inkling2
