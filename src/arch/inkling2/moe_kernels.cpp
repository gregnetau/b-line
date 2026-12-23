#include "moe_kernels.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::arch::inkling2 {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

namespace {

SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> esimd_ue8m0_16(esimd::simd<uint8_t, 16> e) {
  esimd::simd<uint32_t, 16> u = e;
  esimd::simd<uint32_t, 16> bits = u << 23;
  bits.merge(0x00400000u, u == 0u);
  bits.merge(0u, u == 255u);
  return bits.bit_cast_view<float>();
}

SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> esimd_fp8_e4m3_16(esimd::simd<uint8_t, 16> b) {
  esimd::simd<uint32_t, 16> u = b;
  esimd::simd<uint32_t, 16> sign = (u & 0x80u) << 24;
  esimd::simd<uint32_t, 16> exp = (u >> 3) & 0xFu;
  esimd::simd<uint32_t, 16> mant = u & 0x7u;
  esimd::simd<uint32_t, 16> fbits = sign | ((exp + 120u) << 23) | (mant << 20);
  esimd::simd<float, 16> norm = fbits.bit_cast_view<float>();
  esimd::simd<float, 16> sub = esimd::convert<float>(mant) * (1.0f / 512.0f);
  sub.merge(-sub, (u & 0x80u) != 0u);
  norm.merge(sub, exp == 0u);
  norm.merge(0.0f, (exp == 15u) & (mant == 7u));
  return norm;
}

// 6-instruction exact E2M1 -> BF16 direct 16-bit lane widen (proven PR #79 pattern!):
// Input 128 bytes ALREADY in VNNI-2 order: byte[kp*16 + n] = (nib[n, 2*kp], nib[n, 2*kp+1]).
// Output 256 bf16 ALREADY in exact hardware DPAS VNNI-2 layout [kp*32 + n*2 + 0..1] — ZERO transpose!
SYCL_ESIMD_FUNCTION inline esimd::simd<bf16, 256> widen_e2m1_256(esimd::simd<uint8_t, 128> bytes) {
  esimd::simd<uint16_t, 256> n;
  n.select<128, 2>(0) = esimd::simd<uint16_t, 128>(bytes & uint8_t(15));
  n.select<128, 2>(1) = esimd::simd<uint16_t, 128>(bytes >> 4);
  const esimd::simd<uint16_t, 256> m = n & uint16_t(7);
  esimd::simd<uint16_t, 256> bits = (m << 6) + uint16_t(0x3F00);
  bits.merge(esimd::simd<uint16_t, 256>(uint16_t(0)), m == uint16_t(0));
  bits.merge(esimd::simd<uint16_t, 256>(uint16_t(0x3F00)), m == uint16_t(1));
  bits |= (n & uint16_t(8)) << 12;
  return bits.bit_cast_view<bf16>().read();
}

// Direct 16-bit lane FP8 E4M3FN -> BF16 widen for 128 bytes (exact across all 256 FP8 codes, zero FP32!)
SYCL_ESIMD_FUNCTION inline esimd::simd<bf16, 128> widen_fp8_e4m3_128(esimd::simd<uint8_t, 128> b) {
  esimd::simd<uint16_t, 128> u = b;
  esimd::simd<uint16_t, 128> sign = (u & uint16_t(0x80)) << 8;
  esimd::simd<uint16_t, 128> exp = (u >> 3) & uint16_t(0xF);
  esimd::simd<uint16_t, 128> mant = u & uint16_t(7);
  // Normal: bf16 exp = exp + 120 (bias 127 - 7), mant shifted left 4 bits into bf16 mant[6:4]
  esimd::simd<uint16_t, 128> bits = sign | ((exp + uint16_t(120)) << 7) | (mant << 4);
  // Subnormal (exp == 0): mant in 0..7 -> 0, 2^-9, 2^-8, 3*2^-9, 2^-7, 5*2^-9, 6*2^-9, 7*2^-9
  // Direct exact bf16 bits for subnormal mant 0..7:
  // 0->0x0000, 1->0x3B00, 2->0x3B80, 3->0x3BC0, 4->0x3C00, 5->0x3C20, 6->0x3C40, 7->0x3C60
  esimd::simd<uint16_t, 128> sub = uint16_t(0);
  sub.merge(uint16_t(0x3B00), mant == uint16_t(1));
  sub.merge(uint16_t(0x3B80), mant == uint16_t(2));
  sub.merge(uint16_t(0x3BC0), mant == uint16_t(3));
  sub.merge(uint16_t(0x3C00), mant == uint16_t(4));
  sub.merge(uint16_t(0x3C20), mant == uint16_t(5));
  sub.merge(uint16_t(0x3C40), mant == uint16_t(6));
  sub.merge(uint16_t(0x3C60), mant == uint16_t(7));
  bits.merge(sign | sub, exp == uint16_t(0));
  bits.merge(uint16_t(0), (exp == uint16_t(15)) & (mant == uint16_t(7)));  // NaN -> 0
  return bits.bit_cast_view<bf16>().read();
}

SYCL_ESIMD_FUNCTION inline esimd::simd<bf16, 256> widen_fp8_e4m3_256(const uint8_t *w256) {
  esimd::simd<bf16, 256> out;
  out.select<128, 1>(0) = widen_fp8_e4m3_128(esimd::block_load<uint8_t, 128>(w256));
  out.select<128, 1>(128) = widen_fp8_e4m3_128(esimd::block_load<uint8_t, 128>(w256 + 128));
  return out;
}

template <bool StreamL2>
SYCL_ESIMD_FUNCTION inline esimd::simd<bf16, 256> load_fp8_256(const uint8_t *w256) {
  if constexpr (StreamL2) {
    constexpr auto kS = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                                          esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    esimd::simd<bf16, 256> out;
    out.select<128, 1>(0) = widen_fp8_e4m3_128(esimd::block_load<uint8_t, 128>(w256, kS));
    out.select<128, 1>(128) = widen_fp8_e4m3_128(esimd::block_load<uint8_t, 128>(w256 + 128, kS));
    return out;
  } else {
    return widen_fp8_e4m3_256(w256);
  }
}

template <typename T, int N, bool StreamL2>
SYCL_ESIMD_FUNCTION inline esimd::simd<T, N> wload(const T *ptr) {
  if constexpr (StreamL2) {
    return esimd::block_load<T, N>(ptr, esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                                                          esimd::cache_hint_L2<esimd::cache_hint::uncached>});
  } else {
    return esimd::block_load<T, N>(ptr);
  }
}

SYCL_ESIMD_FUNCTION inline float esimd_tanh(float x) {
  const float ax = x < 0.0f ? -x : x;
  const float e = esimd::exp(-2.0f * (ax > 12.0f ? 12.0f : ax));
  const float t = (1.0f - e) / (1.0f + e);
  return x < 0.0f ? -t : t;
}

SYCL_ESIMD_FUNCTION inline bf16 situ_act(float gate, float up, float gamma, float gate_cap, float up_cap) {
  const float sig = 1.0f / (1.0f + esimd::exp(-gate));
  const float gc = gate_cap * esimd_tanh(gate / gate_cap);
  const float uc = up_cap * esimd_tanh(up / up_cap);
  return bf16(((gc * sig) * uc) * gamma);
}

}  // namespace

void build_expert_bins(sycl::queue &q, const int32_t *topk_ids, int total_rk, int bin_m, MoeScratch &sc) {
  int32_t *bin_rk = sc.bin_rk;
  int32_t *t_e = sc.task_e;
  int32_t *t_beg = sc.task_beg;
  int32_t *t_cnt = sc.task_cnt;
  int32_t *n_tasks = sc.n_tasks;

  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<int32_t, 1> l_cnt(sycl::range<1>(128), h);
    sycl::local_accessor<int32_t, 1> l_cur(sycl::range<1>(128), h);
    h.parallel_for(sycl::nd_range<1>(128, 128), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      l_cnt[tid] = 0;
      sycl::group_barrier(it.get_group());
      for (int i = tid; i < total_rk; i += 128) {
        const int e = topk_ids[i];
        if (e >= 0 && e < 128) {
          sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                           sycl::access::address_space::local_space>(l_cnt[e]).fetch_add(1);
        }
      }
      sycl::group_barrier(it.get_group());
      if (tid == 0) {
        int sum = 0;
        int nt = 0;
        for (int e = 0; e < 128; ++e) {
          l_cur[e] = sum;
          const int c = l_cnt[e];
          for (int p = 0; p < c; p += bin_m) {
            t_e[nt] = e;
            t_beg[nt] = sum + p;
            t_cnt[nt] = (p + bin_m <= c) ? bin_m : (c - p);
            ++nt;
          }
          sum += c;
        }
        n_tasks[0] = nt;
      }
      sycl::group_barrier(it.get_group());
      if (total_rk <= 256) {
        // Deterministic order for verify/small-prefill so cnt==1 vs cnt>1 bin splits are 100% bit-exact across runs.
        if (tid == 0) {
          for (int i = 0; i < total_rk; ++i) {
            const int e = topk_ids[i];
            if (e >= 0 && e < 128) {
              const int pos = l_cur[e]++;
              bin_rk[pos] = i;
            }
          }
        }
      } else {
        for (int i = tid; i < total_rk; i += 128) {
          const int e = topk_ids[i];
          if (e >= 0 && e < 128) {
            const int pos = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>(l_cur[e]).fetch_add(1);
            bin_rk[pos] = i;
          }
        }
      }
    });
  });
}

void build_expert_bins(sycl::queue &q, const int32_t *topk_ids, int total_rk, MoeScratch &sc) {
  build_expert_bins(q, topk_ids, total_rk, 16, sc);
}

sycl::event k_moe_reduce_sum(sycl::queue &q, const bf16 *w2_part, bf16 *out, int rows, int hidden, int topk) {
  constexpr int kWG = 256;
  const size_t total = static_cast<size_t>(rows) * hidden;
  const size_t gsize = ((total + kWG - 1) / kWG) * kWG;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(gsize, kWG), [=](sycl::nd_item<1> it) {
      const size_t idx = it.get_global_id(0);
      if (idx >= total) return;
      const int r = static_cast<int>(idx / hidden);
      const int n = static_cast<int>(idx % hidden);
      float s = 0.0f;
      const size_t base = static_cast<size_t>(r) * topk;
      for (int k = 0; k < topk; ++k) s += static_cast<float>(w2_part[(base + k) * hidden + n]);
      out[idx] = bf16(s);
    });
  });
}


namespace {

// ---- DECODE (rows <= 4): K_SPLIT=4 + ZERO-TRANSPOSE VNNI-2 + POST-DPAS SCALE! ----
// 1 WG of 4 ESIMD threads per (rk, nt) -> 4,608 active threads at rows=1 (100% 32-Xe-core occupancy!).

template <bool StreamL2>
void launch_nvfp4_w13_dec(sycl::queue &q, const bf16 *x, const int32_t *topk_ids, const float *topk_w,
                          const uint8_t *w13_w, const uint8_t *w13_s, const float *w13_amax, float inv_denom,
                          bf16 *act_buf, int rows, int hidden, int inter, int topk, float gate_cap, float up_cap) {
  constexpr int kSplit = 4;
  const int ng = hidden / 16;           // 144 (144 / 4 = 36 groups/thread!)
  const int g_per = ng / kSplit;        // 36
  const int n_tiles = (2 * inter) / 16; // 144
  const size_t tile_wbytes = static_cast<size_t>(ng) * 128;
  const size_t tile_sbytes = static_cast<size_t>(ng) * 16;
  const size_t exp_wstride = static_cast<size_t>(n_tiles) * tile_wbytes;
  const size_t exp_sstride = static_cast<size_t>(n_tiles) * tile_sbytes;
  const int n_wgs = rows * topk * n_tiles;

  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_wgs) * kSplit, kSplit),
                   [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                     esimd::slm_init<kSplit * 16 * sizeof(float)>();
                     const int wg = static_cast<int>(it.get_group(0));
                     const int part = static_cast<int>(it.get_local_id(0));
                     const int nt = wg % n_tiles;
                     const int rk = wg / n_tiles;
                     const int r = rk / topk;
                     const int e = topk_ids[rk];

                     const bf16 *xr = x + static_cast<size_t>(r) * hidden;
                     const uint8_t *wp = w13_w + static_cast<size_t>(e) * exp_wstride + static_cast<size_t>(nt) * tile_wbytes;
                     const uint8_t *sp = w13_s + static_cast<size_t>(e) * exp_sstride + static_cast<size_t>(nt) * tile_sbytes;

                     const int g0 = part * g_per;
                     const int g1 = g0 + g_per;
                     esimd::simd<float, 16> acc = 0.0f;
                     for (int grp = g0; grp < g1; grp += 2) {
                       if (grp + 2 < g1) {
                         if constexpr (StreamL2) {
                           constexpr auto kPF = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                                                                  esimd::cache_hint_L2<esimd::cache_hint::uncached>};
                           esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + (grp + 2) * 128), kPF);
                         } else {
                           constexpr auto kPFC = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>}; esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + (grp + 2) * 128), kPFC);
                         }
                       }
                       esimd::simd<bf16, 32> A2 = esimd::block_load<bf16, 32>(xr + grp * 16);
                       esimd::simd<uint8_t, 256> raw2 = wload<uint8_t, 256, StreamL2>(wp + grp * 128);
                       esimd::simd<uint8_t, 32> sc2 = wload<uint8_t, 32, StreamL2>(sp + grp * 16);
                       esimd::simd<float, 16> s0 = xmx::dpas<8, 1, float, float, bf16, bf16>(
                           esimd::simd<float, 16>(0.0f), widen_e2m1_256(raw2.select<128, 1>(0)), A2.select<16, 1>(0).read());
                       acc += s0 * esimd_fp8_e4m3_16(sc2.select<16, 1>(0));
                       esimd::simd<float, 16> s1 = xmx::dpas<8, 1, float, float, bf16, bf16>(
                           esimd::simd<float, 16>(0.0f), widen_e2m1_256(raw2.select<128, 1>(128)), A2.select<16, 1>(16).read());
                       acc += s1 * esimd_fp8_e4m3_16(sc2.select<16, 1>(16));
                     }
                     esimd::slm_block_store<float, 16>(static_cast<uint32_t>(part * 64), acc);
                     esimd::barrier();
                     if (part == 0) {
                       esimd::simd<float, 16> tot = acc;
#pragma unroll
                       for (int p = 1; p < kSplit; ++p) tot += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(p * 64));
                       const float gscale = w13_amax[e] * inv_denom;
                       const float gamma = topk_w[rk];
                       tot *= gscale;
                       esimd::simd<bf16, 8> out8;
#pragma unroll
                       for (int p = 0; p < 8; ++p) out8[p] = situ_act(tot[2 * p], tot[2 * p + 1], gamma, gate_cap, up_cap);
                       esimd::block_store<bf16, 8>(act_buf + static_cast<size_t>(rk) * inter + nt * 8, out8);
                     }
                   });
  });
}

template <bool StreamL2>
sycl::event launch_nvfp4_w2_dec(sycl::queue &q, const bf16 *act_buf, const int32_t *topk_ids,
                               const uint8_t *w2_w, const uint8_t *w2_s, const float *w2_amax, float inv_denom,
                               bf16 *out, int rows, int hidden, int inter, int topk) {
  // Fused 8-expert x K_split=2 = 16 ESIMD threads per (row, nt): reduces all 8 experts in SLM -> ZERO k_moe_reduce_sum!
  constexpr int kSplit = 2;
  constexpr int kWG = 16;  // 8 experts * 2 K-splits
  const int ng = inter / 16;       // 72 (36 groups/thread!)
  const int g_per = ng / kSplit;   // 36
  const int n_tiles = hidden / 16; // 144
  const size_t tile_wbytes = static_cast<size_t>(ng) * 128;
  const size_t tile_sbytes = static_cast<size_t>(ng) * 16;
  const size_t exp_wstride = static_cast<size_t>(n_tiles) * tile_wbytes;
  const size_t exp_sstride = static_cast<size_t>(n_tiles) * tile_sbytes;
  const int n_wgs = rows * n_tiles;

  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_wgs) * kWG, kWG),
                   [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                     esimd::slm_init<kWG * 16 * sizeof(float)>();
                     const int wg = static_cast<int>(it.get_group(0));
                     const int lid = static_cast<int>(it.get_local_id(0));
                     const int k = lid >> 1;    // 0..7
                     const int part = lid & 1;  // 0..1
                     const int nt = wg % n_tiles;
                     const int r = wg / n_tiles;
                     const int rk = r * topk + k;
                     const int e = topk_ids[rk];

                     const bf16 *ar = act_buf + static_cast<size_t>(rk) * inter;
                     const uint8_t *wp = w2_w + static_cast<size_t>(e) * exp_wstride + static_cast<size_t>(nt) * tile_wbytes;
                     const uint8_t *sp = w2_s + static_cast<size_t>(e) * exp_sstride + static_cast<size_t>(nt) * tile_sbytes;

                     const int g0 = part * g_per;
                     const int g1 = g0 + g_per;
                     esimd::simd<float, 16> acc = 0.0f;
                     for (int grp = g0; grp < g1; grp += 2) {
                       if (grp + 2 < g1) {
                         if constexpr (StreamL2) {
                           constexpr auto kPF = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                                                                  esimd::cache_hint_L2<esimd::cache_hint::uncached>};
                           esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + (grp + 2) * 128), kPF);
                         } else {
                           constexpr auto kPFC = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>,
                                                                   esimd::cache_hint_L2<esimd::cache_hint::cached>};
                           esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + (grp + 2) * 128), kPFC);
                         }
                       }
                       esimd::simd<bf16, 32> A2 = esimd::block_load<bf16, 32>(ar + grp * 16);
                       esimd::simd<uint8_t, 256> raw2 = wload<uint8_t, 256, StreamL2>(wp + grp * 128);
                       esimd::simd<uint8_t, 32> sc2 = wload<uint8_t, 32, StreamL2>(sp + grp * 16);
                       esimd::simd<float, 16> s0 = xmx::dpas<8, 1, float, float, bf16, bf16>(
                           esimd::simd<float, 16>(0.0f), widen_e2m1_256(raw2.select<128, 1>(0)), A2.select<16, 1>(0).read());
                       acc += s0 * esimd_fp8_e4m3_16(sc2.select<16, 1>(0));
                       esimd::simd<float, 16> s1 = xmx::dpas<8, 1, float, float, bf16, bf16>(
                           esimd::simd<float, 16>(0.0f), widen_e2m1_256(raw2.select<128, 1>(128)), A2.select<16, 1>(16).read());
                       acc += s1 * esimd_fp8_e4m3_16(sc2.select<16, 1>(16));
                     }
                     // Scale by expert gscale BEFORE reducing across experts (deterministic k=0..7 order!)
                     esimd::slm_block_store<float, 16>(static_cast<uint32_t>(lid * 64), acc * (w2_amax[e] * inv_denom));
                     esimd::barrier();
                     if (lid == 0) {
                       esimd::simd<float, 16> sum = 0.0f;
#pragma unroll
                       for (int ek = 0; ek < 8; ++ek) {
                         esimd::simd<float, 16> e0 = esimd::slm_block_load<float, 16>(static_cast<uint32_t>((ek * 2) * 64));
                         esimd::simd<float, 16> e1 = esimd::slm_block_load<float, 16>(static_cast<uint32_t>((ek * 2 + 1) * 64));
                         esimd::simd<bf16, 16> eb = e0 + e1;
                         sum += esimd::simd<float, 16>(eb);
                       }
                       esimd::block_store<bf16, 16>(out + static_cast<size_t>(r) * hidden + nt * 16, esimd::simd<bf16, 16>(sum));
                     }
                   });
  });
}

template <bool StreamL2>
void launch_mxfp8_w13_dec(sycl::queue &q, const bf16 *x, const int32_t *topk_ids, const float *topk_w,
                          const uint8_t *w13_w, const uint8_t *w13_s, bf16 *act_buf,
                          int rows, int hidden, int inter, int topk, float gate_cap, float up_cap) {
  constexpr int kSplit = 4;
  const int ng = hidden / 32;           // 72 (18/thread)
  const int g_per = ng / kSplit;
  const int n_tiles = (2 * inter) / 16; // 144
  const size_t tile_wbytes = static_cast<size_t>(ng) * 512;
  const size_t tile_sbytes = static_cast<size_t>(ng) * 16;
  const size_t exp_wstride = static_cast<size_t>(n_tiles) * tile_wbytes;
  const size_t exp_sstride = static_cast<size_t>(n_tiles) * tile_sbytes;
  const int n_wgs = rows * topk * n_tiles;

  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_wgs) * kSplit, kSplit),
                   [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                     esimd::slm_init<kSplit * 16 * sizeof(float)>();
                     const int wg = static_cast<int>(it.get_group(0));
                     const int part = static_cast<int>(it.get_local_id(0));
                     const int nt = wg % n_tiles;
                     const int rk = wg / n_tiles;
                     const int r = rk / topk;
                     const int e = topk_ids[rk];

                     const bf16 *xr = x + static_cast<size_t>(r) * hidden;
                     const uint8_t *wp = w13_w + static_cast<size_t>(e) * exp_wstride + static_cast<size_t>(nt) * tile_wbytes;
                     const uint8_t *sp = w13_s + static_cast<size_t>(e) * exp_sstride + static_cast<size_t>(nt) * tile_sbytes;

                     const int g0 = part * g_per;
                     const int g1 = g0 + g_per;
                     esimd::simd<float, 16> acc = 0.0f;
                     for (int grp = g0; grp < g1; ++grp) {
                       esimd::simd<bf16, 16> A0 = esimd::block_load<bf16, 16>(xr + grp * 32);
                       esimd::simd<float, 16> sub = xmx::dpas<8, 1, float, float, bf16, bf16>(esimd::simd<float, 16>(0.0f), load_fp8_256<StreamL2>(wp + grp * 512), A0);
                       esimd::simd<bf16, 16> A1 = esimd::block_load<bf16, 16>(xr + grp * 32 + 16);
                       sub = xmx::dpas<8, 1, float, float, bf16, bf16>(sub, load_fp8_256<StreamL2>(wp + grp * 512 + 256), A1);
                       esimd::simd<float, 16> sc = esimd_ue8m0_16(wload<uint8_t, 16, StreamL2>(sp + grp * 16));
                       acc += sub * sc;
                     }
                     esimd::slm_block_store<float, 16>(static_cast<uint32_t>(part * 64), acc);
                     esimd::barrier();
                     if (part == 0) {
                       esimd::simd<float, 16> tot = acc;
#pragma unroll
                       for (int p = 1; p < kSplit; ++p) tot += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(p * 64));
                       const float gamma = topk_w[rk];
                       esimd::simd<bf16, 8> out8;
#pragma unroll
                       for (int p = 0; p < 8; ++p) out8[p] = situ_act(tot[2 * p], tot[2 * p + 1], gamma, gate_cap, up_cap);
                       esimd::block_store<bf16, 8>(act_buf + static_cast<size_t>(rk) * inter + nt * 8, out8);
                     }
                   });
  });
}

template <bool StreamL2>
sycl::event launch_mxfp8_w2_dec(sycl::queue &q, const bf16 *act_buf, const int32_t *topk_ids,
                               const uint8_t *w2_w, const uint8_t *w2_s,
                               bf16 *w2_part, bf16 *out, int rows, int hidden, int inter, int topk) {
  constexpr int kSplit = 4;
  const int ng = inter / 32;           // 36 (9/thread)
  const int g_per = ng / kSplit;
  const int n_tiles = hidden / 16;     // 144
  const size_t tile_wbytes = static_cast<size_t>(ng) * 512;
  const size_t tile_sbytes = static_cast<size_t>(ng) * 16;
  const size_t exp_wstride = static_cast<size_t>(n_tiles) * tile_wbytes;
  const size_t exp_sstride = static_cast<size_t>(n_tiles) * tile_sbytes;
  const int n_wgs = rows * topk * n_tiles;

  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_wgs) * kSplit, kSplit),
                   [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                     esimd::slm_init<kSplit * 16 * sizeof(float)>();
                     const int wg = static_cast<int>(it.get_group(0));
                     const int part = static_cast<int>(it.get_local_id(0));
                     const int nt = wg % n_tiles;
                     const int rk = wg / n_tiles;
                     const int e = topk_ids[rk];

                     const bf16 *ar = act_buf + static_cast<size_t>(rk) * inter;
                     const uint8_t *wp = w2_w + static_cast<size_t>(e) * exp_wstride + static_cast<size_t>(nt) * tile_wbytes;
                     const uint8_t *sp = w2_s + static_cast<size_t>(e) * exp_sstride + static_cast<size_t>(nt) * tile_sbytes;

                     const int g0 = part * g_per;
                     const int g1 = g0 + g_per;
                     esimd::simd<float, 16> acc = 0.0f;
                     for (int grp = g0; grp < g1; ++grp) {
                       esimd::simd<bf16, 16> A0 = esimd::block_load<bf16, 16>(ar + grp * 32);
                       esimd::simd<float, 16> sub = xmx::dpas<8, 1, float, float, bf16, bf16>(esimd::simd<float, 16>(0.0f), load_fp8_256<StreamL2>(wp + grp * 512), A0);
                       esimd::simd<bf16, 16> A1 = esimd::block_load<bf16, 16>(ar + grp * 32 + 16);
                       sub = xmx::dpas<8, 1, float, float, bf16, bf16>(sub, load_fp8_256<StreamL2>(wp + grp * 512 + 256), A1);
                       esimd::simd<float, 16> sc = esimd_ue8m0_16(wload<uint8_t, 16, StreamL2>(sp + grp * 16));
                       acc += sub * sc;
                     }
                     esimd::slm_block_store<float, 16>(static_cast<uint32_t>(part * 64), acc);
                     esimd::barrier();
                     if (part == 0) {
                       esimd::simd<float, 16> tot = acc;
#pragma unroll
                       for (int p = 1; p < kSplit; ++p) tot += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(p * 64));
                       esimd::simd<bf16, 16> ob = tot;
                       esimd::block_store<bf16, 16>(w2_part + static_cast<size_t>(rk) * hidden + nt * 16, ob);
                     }
                   });
  });
  return k_moe_reduce_sum(q, w2_part, out, rows, hidden, topk);
}

// ---- SEPARATED REGISTER-LEAN VERIFY (bin_m=8) + COOPERATIVE-SLM PREFILL (bin_m=32) XMX KERNELS ----

template <bool StreamL2>
SYCL_ESIMD_FUNCTION inline void wprefetch256(const uint8_t *ptr) {
  if constexpr (StreamL2) {
    constexpr auto kPF = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                                           esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(ptr), kPF);
  } else {
    constexpr auto kPFC = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>,
                                            esimd::cache_hint_L2<esimd::cache_hint::cached>};
    esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(ptr), kPFC);
  }
}

SYCL_ESIMD_FUNCTION inline void add_scaled_8x16(esimd::simd<float, 128> &C,
                                                esimd::simd<float, 128> d,
                                                const esimd::simd<float, 16> &sc16) {
  auto cv = C.bit_cast_view<float, 8, 16>();
  auto dv = d.bit_cast_view<float, 8, 16>();
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    cv.row(m) += dv.row(m) * sc16;
  }
}

// ===== A. VERIFY KERNELS (rows 5..16, bin_m=8): REGISTER-LEAN + BIT-EXACT 4-QUARTER / 2-HALF K-ORDER =====

template <bool StreamL2>
void launch_nvfp4_w13_verify(sycl::queue &q, const bf16 *x, const float *topk_w,
                             const uint8_t *w13_w, const uint8_t *w13_s, const float *w13_amax, float inv_denom,
                             bf16 *act_buf, const MoeScratch &sc,
                             int max_tasks, int hidden, int inter, int topk, float gate_cap, float up_cap) {
  const int ng = hidden / 16;            // 144
  const int g_per = ng / 4;              // 36 (bit-exact match to w13_dec kSplit=4!)
  const int n_tiles = (2 * inter) / 16;  // 144
  const size_t tile_wbytes = static_cast<size_t>(ng) * 128;
  const size_t tile_sbytes = static_cast<size_t>(ng) * 16;
  const size_t exp_wstride = static_cast<size_t>(n_tiles) * tile_wbytes;
  const size_t exp_sstride = static_cast<size_t>(n_tiles) * tile_sbytes;
  const int32_t *t_e = sc.task_e;
  const int32_t *t_beg = sc.task_beg;
  const int32_t *t_cnt = sc.task_cnt;
  const int32_t *bin_rk = sc.bin_rk;
  const int32_t *n_tasks_ptr = sc.n_tasks;

  constexpr int kWG = 16;
  const int total_items = max_tasks * n_tiles;
  const size_t gsize = static_cast<size_t>((total_items + kWG - 1) / kWG) * kWG;

  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(gsize, kWG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int idx = static_cast<int>(it.get_global_id(0));
      const int nt = idx % n_tiles;
      const int tid = idx / n_tiles;
      if (tid >= n_tasks_ptr[0]) return;

      const int e = t_e[tid];
      const int beg = t_beg[tid];
      const int cnt = t_cnt[tid];
      const float gscale = w13_amax[e] * inv_denom;
      const uint8_t *wp = w13_w + static_cast<size_t>(e) * exp_wstride + static_cast<size_t>(nt) * tile_wbytes;
      const uint8_t *sp = w13_s + static_cast<size_t>(e) * exp_sstride + static_cast<size_t>(nt) * tile_sbytes;

      if (cnt == 1) {
        const int rk0 = bin_rk[beg];
        const bf16 *xr = x + static_cast<size_t>(rk0 / topk) * hidden;
        esimd::simd<float, 16> tot = 0.0f;
        for (int qt = 0; qt < 4; ++qt) {
          const int g0 = qt * g_per;
          const int g1 = g0 + g_per;
          esimd::simd<float, 16> acc = 0.0f;
          for (int grp = g0; grp < g1; grp += 2) {
            esimd::simd<bf16, 32> a = esimd::block_load<bf16, 32>(xr + grp * 16);
            esimd::simd<uint8_t, 256> raw2 = wload<uint8_t, 256, StreamL2>(wp + grp * 128);
            esimd::simd<uint8_t, 32> sc2 = esimd::block_load<uint8_t, 32>(sp + grp * 16);
            acc += xmx::dpas<8, 1, float, float, bf16, bf16>(
                       esimd::simd<float, 16>(0.0f), widen_e2m1_256(raw2.select<128, 1>(0)), a.select<16, 1>(0).read()) *
                   esimd_fp8_e4m3_16(sc2.select<16, 1>(0));
            acc += xmx::dpas<8, 1, float, float, bf16, bf16>(
                       esimd::simd<float, 16>(0.0f), widen_e2m1_256(raw2.select<128, 1>(128)), a.select<16, 1>(16).read()) *
                   esimd_fp8_e4m3_16(sc2.select<16, 1>(16));
          }
          tot += acc;
        }
        tot *= gscale;
        const float gamma = topk_w[rk0];
        esimd::simd<bf16, 8> out8;
#pragma unroll
        for (int p = 0; p < 8; ++p) out8[p] = situ_act(tot[2 * p], tot[2 * p + 1], gamma, gate_cap, up_cap);
        esimd::block_store<bf16, 8>(act_buf + static_cast<size_t>(rk0) * inter + nt * 8, out8);
        return;
      }

      int rks[8], rs[8];
      for (int m = 0; m < 8; ++m) {
        rks[m] = bin_rk[beg + ((m < cnt) ? m : 0)];
        rs[m] = rks[m] / topk;
      }
      esimd::simd<float, 128> Ctot = 0.0f;
      for (int qt = 0; qt < 4; ++qt) {
        const int g0 = qt * g_per;
        const int g1 = g0 + g_per;
        esimd::simd<float, 128> Cq = 0.0f;
        for (int grp = g0; grp < g1; grp += 2) {
          esimd::simd<uint8_t, 256> raw2 = wload<uint8_t, 256, StreamL2>(wp + grp * 128);
          esimd::simd<uint8_t, 32> sc2 = esimd::block_load<uint8_t, 32>(sp + grp * 16);
          esimd::simd<bf16, 128> A0, A1;
          const int koff = grp * 16;
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            esimd::simd<bf16, 32> a = esimd::block_load<bf16, 32>(x + static_cast<size_t>(rs[m]) * hidden + koff);
            A0.select<16, 1>(m * 16) = a.select<16, 1>(0);
            A1.select<16, 1>(m * 16) = a.select<16, 1>(16);
          }
          {
            esimd::simd<bf16, 256> B = widen_e2m1_256(raw2.select<128, 1>(0));
            add_scaled_8x16(Cq, xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B, A0),
                            esimd_fp8_e4m3_16(sc2.select<16, 1>(0)));
          }
          {
            esimd::simd<bf16, 256> B = widen_e2m1_256(raw2.select<128, 1>(128));
            add_scaled_8x16(Cq, xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B, A1),
                            esimd_fp8_e4m3_16(sc2.select<16, 1>(16)));
          }
        }
        Ctot += Cq;
      }
      const int j0 = nt * 8;
      for (int m = 0; m < cnt; ++m) {
        const float gamma = topk_w[rks[m]];
        const int base = m * 16;
        esimd::simd<bf16, 8> out8;
#pragma unroll
        for (int p = 0; p < 8; ++p)
          out8[p] = situ_act(Ctot[base + 2 * p] * gscale, Ctot[base + 2 * p + 1] * gscale, gamma, gate_cap, up_cap);
        esimd::block_store<bf16, 8>(act_buf + static_cast<size_t>(rks[m]) * inter + j0, out8);
      }
    });
  });
}

template <bool StreamL2>
void launch_nvfp4_w2_verify(sycl::queue &q, const bf16 *act_buf,
                            const uint8_t *w2_w, const uint8_t *w2_s, const float *w2_amax, float inv_denom,
                            const MoeScratch &sc, int max_tasks, int hidden, int inter) {
  const int ng = inter / 16;       // 72
  const int g_per = ng / 2;        // 36 (bit-exact match to w2_dec kSplit=2!)
  const int n_tiles = hidden / 16; // 144
  const size_t tile_wbytes = static_cast<size_t>(ng) * 128;
  const size_t tile_sbytes = static_cast<size_t>(ng) * 16;
  const size_t exp_wstride = static_cast<size_t>(n_tiles) * tile_wbytes;
  const size_t exp_sstride = static_cast<size_t>(n_tiles) * tile_sbytes;
  const int32_t *t_e = sc.task_e;
  const int32_t *t_beg = sc.task_beg;
  const int32_t *t_cnt = sc.task_cnt;
  const int32_t *bin_rk = sc.bin_rk;
  const int32_t *n_tasks_ptr = sc.n_tasks;
  bf16 *w2_part = sc.w2_part;

  constexpr int kWG = 16;
  const int total_items = max_tasks * n_tiles;
  const size_t gsize = static_cast<size_t>((total_items + kWG - 1) / kWG) * kWG;

  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(gsize, kWG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int idx = static_cast<int>(it.get_global_id(0));
      const int nt = idx % n_tiles;
      const int tid = idx / n_tiles;
      if (tid >= n_tasks_ptr[0]) return;

      const int e = t_e[tid];
      const int beg = t_beg[tid];
      const int cnt = t_cnt[tid];
      const float gscale = w2_amax[e] * inv_denom;
      const uint8_t *wp = w2_w + static_cast<size_t>(e) * exp_wstride + static_cast<size_t>(nt) * tile_wbytes;
      const uint8_t *sp = w2_s + static_cast<size_t>(e) * exp_sstride + static_cast<size_t>(nt) * tile_sbytes;

      if (cnt == 1) {
        const int rk0 = bin_rk[beg];
        const bf16 *ar = act_buf + static_cast<size_t>(rk0) * inter;
        esimd::simd<float, 16> p0 = 0.0f, p1 = 0.0f;
        for (int hf = 0; hf < 2; ++hf) {
          const int g0 = hf * g_per;
          const int g1 = g0 + g_per;
          esimd::simd<float, 16> acc = 0.0f;
          for (int grp = g0; grp < g1; grp += 2) {
            esimd::simd<bf16, 32> a = esimd::block_load<bf16, 32>(ar + grp * 16);
            esimd::simd<uint8_t, 256> raw2 = wload<uint8_t, 256, StreamL2>(wp + grp * 128);
            esimd::simd<uint8_t, 32> sc2 = esimd::block_load<uint8_t, 32>(sp + grp * 16);
            acc += xmx::dpas<8, 1, float, float, bf16, bf16>(
                       esimd::simd<float, 16>(0.0f), widen_e2m1_256(raw2.select<128, 1>(0)), a.select<16, 1>(0).read()) *
                   esimd_fp8_e4m3_16(sc2.select<16, 1>(0));
            acc += xmx::dpas<8, 1, float, float, bf16, bf16>(
                       esimd::simd<float, 16>(0.0f), widen_e2m1_256(raw2.select<128, 1>(128)), a.select<16, 1>(16).read()) *
                   esimd_fp8_e4m3_16(sc2.select<16, 1>(16));
          }
          if (hf == 0) p0 = acc * gscale;
          else p1 = acc * gscale;
        }
        esimd::simd<float, 16> tot;
        {
#pragma clang fp contract(off)
          tot = p0 + p1;
        }
        esimd::block_store<bf16, 16>(w2_part + static_cast<size_t>(rk0) * hidden + nt * 16, esimd::simd<bf16, 16>(tot));
        return;
      }

      int rks[8];
      for (int m = 0; m < 8; ++m) rks[m] = bin_rk[beg + ((m < cnt) ? m : 0)];
      esimd::simd<float, 128> C0 = 0.0f, C1 = 0.0f;
      for (int hf = 0; hf < 2; ++hf) {
        const int g0 = hf * g_per;
        const int g1 = g0 + g_per;
        esimd::simd<float, 128> Ch = 0.0f;
        for (int grp = g0; grp < g1; grp += 2) {
          esimd::simd<uint8_t, 256> raw2 = wload<uint8_t, 256, StreamL2>(wp + grp * 128);
          esimd::simd<uint8_t, 32> sc2 = esimd::block_load<uint8_t, 32>(sp + grp * 16);
          esimd::simd<bf16, 128> A0, A1;
          const int koff = grp * 16;
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            esimd::simd<bf16, 32> a = esimd::block_load<bf16, 32>(act_buf + static_cast<size_t>(rks[m]) * inter + koff);
            A0.select<16, 1>(m * 16) = a.select<16, 1>(0);
            A1.select<16, 1>(m * 16) = a.select<16, 1>(16);
          }
          {
            esimd::simd<bf16, 256> B = widen_e2m1_256(raw2.select<128, 1>(0));
            add_scaled_8x16(Ch, xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B, A0),
                            esimd_fp8_e4m3_16(sc2.select<16, 1>(0)));
          }
          {
            esimd::simd<bf16, 256> B = widen_e2m1_256(raw2.select<128, 1>(128));
            add_scaled_8x16(Ch, xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B, A1),
                            esimd_fp8_e4m3_16(sc2.select<16, 1>(16)));
          }
        }
        if (hf == 0) C0 = Ch * gscale;
        else C1 = Ch * gscale;
      }
      esimd::simd<float, 128> Ctot;
      {
#pragma clang fp contract(off)
        Ctot = C0 + C1;
      }
      for (int m = 0; m < cnt; ++m) {
        esimd::simd<bf16, 16> ob = Ctot.select<16, 1>(m * 16);
        esimd::block_store<bf16, 16>(w2_part + static_cast<size_t>(rks[m]) * hidden + nt * 16, ob);
      }
    });
  });
}

template <bool StreamL2>
void launch_mxfp8_w13_verify(sycl::queue &q, const bf16 *x, const float *topk_w,
                             const uint8_t *w13_w, const uint8_t *w13_s, bf16 *act_buf,
                             const MoeScratch &sc, int max_tasks, int hidden, int inter, int topk,
                             float gate_cap, float up_cap) {
  const int ng = hidden / 32;            // 72
  const int g_per = ng / 4;              // 18
  const int n_tiles = (2 * inter) / 16;  // 144
  const size_t tile_wbytes = static_cast<size_t>(ng) * 512;
  const size_t tile_sbytes = static_cast<size_t>(ng) * 16;
  const size_t exp_wstride = static_cast<size_t>(n_tiles) * tile_wbytes;
  const size_t exp_sstride = static_cast<size_t>(n_tiles) * tile_sbytes;
  const int32_t *t_e = sc.task_e;
  const int32_t *t_beg = sc.task_beg;
  const int32_t *t_cnt = sc.task_cnt;
  const int32_t *bin_rk = sc.bin_rk;
  const int32_t *n_tasks_ptr = sc.n_tasks;

  constexpr int kWG = 16;
  const int total_items = max_tasks * n_tiles;
  const size_t gsize = static_cast<size_t>((total_items + kWG - 1) / kWG) * kWG;

  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(gsize, kWG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int idx = static_cast<int>(it.get_global_id(0));
      const int nt = idx % n_tiles;
      const int tid = idx / n_tiles;
      if (tid >= n_tasks_ptr[0]) return;

      const int e = t_e[tid];
      const int beg = t_beg[tid];
      const int cnt = t_cnt[tid];
      const uint8_t *wp = w13_w + static_cast<size_t>(e) * exp_wstride + static_cast<size_t>(nt) * tile_wbytes;
      const uint8_t *sp = w13_s + static_cast<size_t>(e) * exp_sstride + static_cast<size_t>(nt) * tile_sbytes;

      if (cnt == 1) {
        const int rk0 = bin_rk[beg];
        const bf16 *xr = x + static_cast<size_t>(rk0 / topk) * hidden;
        esimd::simd<float, 16> tot = 0.0f;
        for (int qt = 0; qt < 4; ++qt) {
          const int g0 = qt * g_per;
          const int g1 = g0 + g_per;
          esimd::simd<float, 16> acc = 0.0f;
          for (int grp = g0; grp < g1; ++grp) {
            if (grp + 1 < ng) wprefetch256<StreamL2>(wp + (grp + 1) * 512);
            esimd::simd<bf16, 32> a = esimd::block_load<bf16, 32>(xr + grp * 32);
            esimd::simd<float, 16> sub = xmx::dpas<8, 1, float, float, bf16, bf16>(
                esimd::simd<float, 16>(0.0f), load_fp8_256<StreamL2>(wp + grp * 512), a.select<16, 1>(0).read());
            sub = xmx::dpas<8, 1, float, float, bf16, bf16>(
                sub, load_fp8_256<StreamL2>(wp + grp * 512 + 256), a.select<16, 1>(16).read());
            acc += sub * esimd_ue8m0_16(esimd::block_load<uint8_t, 16>(sp + grp * 16));
          }
          tot += acc;
        }
        const float gamma = topk_w[rk0];
        esimd::simd<bf16, 8> out8;
#pragma unroll
        for (int p = 0; p < 8; ++p) out8[p] = situ_act(tot[2 * p], tot[2 * p + 1], gamma, gate_cap, up_cap);
        esimd::block_store<bf16, 8>(act_buf + static_cast<size_t>(rk0) * inter + nt * 8, out8);
        return;
      }

      int rks[8], rs[8];
      for (int m = 0; m < 8; ++m) {
        rks[m] = bin_rk[beg + ((m < cnt) ? m : 0)];
        rs[m] = rks[m] / topk;
      }
      esimd::simd<float, 128> Ctot = 0.0f;
      for (int qt = 0; qt < 4; ++qt) {
        const int g0 = qt * g_per;
        const int g1 = g0 + g_per;
        esimd::simd<float, 128> Cq = 0.0f;
        for (int grp = g0; grp < g1; ++grp) {
          esimd::simd<float, 16> sc16 = esimd_ue8m0_16(esimd::block_load<uint8_t, 16>(sp + grp * 16));
          esimd::simd<bf16, 128> A0, A1;
          const int koff = grp * 32;
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            esimd::simd<bf16, 32> a = esimd::block_load<bf16, 32>(x + static_cast<size_t>(rs[m]) * hidden + koff);
            A0.select<16, 1>(m * 16) = a.select<16, 1>(0);
            A1.select<16, 1>(m * 16) = a.select<16, 1>(16);
          }
          esimd::simd<float, 128> sub =
              xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), load_fp8_256<StreamL2>(wp + grp * 512), A0);
          sub = xmx::dpas<8, 8, float, float, bf16, bf16>(sub, load_fp8_256<StreamL2>(wp + grp * 512 + 256), A1);
          add_scaled_8x16(Cq, sub, sc16);
        }
        Ctot += Cq;
      }
      const int j0 = nt * 8;
      for (int m = 0; m < cnt; ++m) {
        const float gamma = topk_w[rks[m]];
        const int base = m * 16;
        esimd::simd<bf16, 8> out8;
#pragma unroll
        for (int p = 0; p < 8; ++p) out8[p] = situ_act(Ctot[base + 2 * p], Ctot[base + 2 * p + 1], gamma, gate_cap, up_cap);
        esimd::block_store<bf16, 8>(act_buf + static_cast<size_t>(rks[m]) * inter + j0, out8);
      }
    });
  });
}

template <bool StreamL2>
void launch_mxfp8_w2_verify(sycl::queue &q, const bf16 *act_buf,
                            const uint8_t *w2_w, const uint8_t *w2_s,
                            const MoeScratch &sc, int max_tasks, int hidden, int inter) {
  const int ng = inter / 32;       // 36
  const int g_per = ng / 4;        // 9 (bit-exact match to launch_mxfp8_w2_dec kSplit=4!)
  const int n_tiles = hidden / 16; // 144
  const size_t tile_wbytes = static_cast<size_t>(ng) * 512;
  const size_t tile_sbytes = static_cast<size_t>(ng) * 16;
  const size_t exp_wstride = static_cast<size_t>(n_tiles) * tile_wbytes;
  const size_t exp_sstride = static_cast<size_t>(n_tiles) * tile_sbytes;
  const int32_t *t_e = sc.task_e;
  const int32_t *t_beg = sc.task_beg;
  const int32_t *t_cnt = sc.task_cnt;
  const int32_t *bin_rk = sc.bin_rk;
  const int32_t *n_tasks_ptr = sc.n_tasks;
  bf16 *w2_part = sc.w2_part;

  constexpr int kWG = 16;
  const int total_items = max_tasks * n_tiles;
  const size_t gsize = static_cast<size_t>((total_items + kWG - 1) / kWG) * kWG;

  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(gsize, kWG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int idx = static_cast<int>(it.get_global_id(0));
      const int nt = idx % n_tiles;
      const int tid = idx / n_tiles;
      if (tid >= n_tasks_ptr[0]) return;

      const int e = t_e[tid];
      const int beg = t_beg[tid];
      const int cnt = t_cnt[tid];
      const uint8_t *wp = w2_w + static_cast<size_t>(e) * exp_wstride + static_cast<size_t>(nt) * tile_wbytes;
      const uint8_t *sp = w2_s + static_cast<size_t>(e) * exp_sstride + static_cast<size_t>(nt) * tile_sbytes;

      if (cnt == 1) {
        const int rk0 = bin_rk[beg];
        const bf16 *ar = act_buf + static_cast<size_t>(rk0) * inter;
        esimd::simd<float, 16> tot = 0.0f;
        for (int hf = 0; hf < 4; ++hf) {
          const int g0 = hf * g_per;
          const int g1 = g0 + g_per;
          esimd::simd<float, 16> acc = 0.0f;
          for (int grp = g0; grp < g1; ++grp) {
            if (grp + 1 < ng) wprefetch256<StreamL2>(wp + (grp + 1) * 512);
            esimd::simd<bf16, 32> a = esimd::block_load<bf16, 32>(ar + grp * 32);
            esimd::simd<float, 16> sub = xmx::dpas<8, 1, float, float, bf16, bf16>(
                esimd::simd<float, 16>(0.0f), load_fp8_256<StreamL2>(wp + grp * 512), a.select<16, 1>(0).read());
            sub = xmx::dpas<8, 1, float, float, bf16, bf16>(
                sub, load_fp8_256<StreamL2>(wp + grp * 512 + 256), a.select<16, 1>(16).read());
            acc += sub * esimd_ue8m0_16(esimd::block_load<uint8_t, 16>(sp + grp * 16));
          }
          tot += acc;
        }
        esimd::block_store<bf16, 16>(w2_part + static_cast<size_t>(rk0) * hidden + nt * 16, esimd::simd<bf16, 16>(tot));
        return;
      }

      int rks[8];
      for (int m = 0; m < 8; ++m) rks[m] = bin_rk[beg + ((m < cnt) ? m : 0)];
      esimd::simd<float, 128> Ctot = 0.0f;
      for (int hf = 0; hf < 4; ++hf) {
        const int g0 = hf * g_per;
        const int g1 = g0 + g_per;
        esimd::simd<float, 128> Ch = 0.0f;
        for (int grp = g0; grp < g1; ++grp) {
          esimd::simd<float, 16> sc16 = esimd_ue8m0_16(esimd::block_load<uint8_t, 16>(sp + grp * 16));
          esimd::simd<bf16, 128> A0, A1;
          const int koff = grp * 32;
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            esimd::simd<bf16, 32> a = esimd::block_load<bf16, 32>(act_buf + static_cast<size_t>(rks[m]) * inter + koff);
            A0.select<16, 1>(m * 16) = a.select<16, 1>(0);
            A1.select<16, 1>(m * 16) = a.select<16, 1>(16);
          }
          esimd::simd<float, 128> sub =
              xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), load_fp8_256<StreamL2>(wp + grp * 512), A0);
          sub = xmx::dpas<8, 8, float, float, bf16, bf16>(sub, load_fp8_256<StreamL2>(wp + grp * 512 + 256), A1);
          add_scaled_8x16(Ch, sub, sc16);
        }
        Ctot += Ch;
      }
      for (int m = 0; m < cnt; ++m) {
        esimd::simd<bf16, 16> ob = Ctot.select<16, 1>(m * 16);
        esimd::block_store<bf16, 16>(w2_part + static_cast<size_t>(rks[m]) * hidden + nt * 16, ob);
      }
    });
  });
}

// ===== B. PREFILL KERNELS (rows >= 17, bin_m=32): COOPERATIVE-SLM A-SHARING ACROSS 16 N-TILES/WG! =====
// 1 WG = 16 ESIMD threads handling 16 adjacent N-tiles of the SAME expert task tid (n_tiles=144 = 9 WGs/task!).
// Each thread loads ONLY 2 token rows (instead of 32!) into 2 KB SLM -> 16x fewer global activation loads!

void launch_nvfp4_w13_prefill_slm(sycl::queue &q, const bf16 *x, const float *topk_w,
                                  const uint8_t *w13_w, const uint8_t *w13_s, const float *w13_amax, float inv_denom,
                                  bf16 *act_buf, const MoeScratch &sc,
                                  int max_tasks, int hidden, int inter, int topk, float gate_cap, float up_cap) {
  const int ng = hidden / 16;            // 144
  const int n_tiles = (2 * inter) / 16;  // 144
  const int n_ntblk = n_tiles / 16;      // 9
  const size_t tile_wbytes = static_cast<size_t>(ng) * 128;
  const size_t tile_sbytes = static_cast<size_t>(ng) * 16;
  const size_t exp_wstride = static_cast<size_t>(n_tiles) * tile_wbytes;
  const size_t exp_sstride = static_cast<size_t>(n_tiles) * tile_sbytes;
  const int32_t *t_e = sc.task_e;
  const int32_t *t_beg = sc.task_beg;
  const int32_t *t_cnt = sc.task_cnt;
  const int32_t *bin_rk = sc.bin_rk;
  const int32_t *n_tasks_ptr = sc.n_tasks;

  constexpr int kWG = 16;
  constexpr uint32_t kOffA0 = 0;
  constexpr uint32_t kOffA1 = 1024;
  constexpr uint32_t kSlmBytes = 2048;

  q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(max_tasks * n_ntblk) * kWG, kWG),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmBytes>();
          const int wg = static_cast<int>(it.get_group(0));
          const int lid = static_cast<int>(it.get_local_id(0));
          const int tid = wg / n_ntblk;
          if (tid >= n_tasks_ptr[0]) return;
          const int nt = (wg % n_ntblk) * 16 + lid;

          const int e = t_e[tid];
          const int beg = t_beg[tid];
          const int cnt = t_cnt[tid];
          const float gscale = w13_amax[e] * inv_denom;
          const uint8_t *wp = w13_w + static_cast<size_t>(e) * exp_wstride + static_cast<size_t>(nt) * tile_wbytes;
          const uint8_t *sp = w13_s + static_cast<size_t>(e) * exp_sstride + static_cast<size_t>(nt) * tile_sbytes;

          const int rk_a = bin_rk[beg + ((lid < cnt) ? lid : 0)];
          const int r_a = rk_a / topk;
          const int rk_b = bin_rk[beg + ((lid + 16 < cnt) ? (lid + 16) : 0)];
          const int r_b = rk_b / topk;
          const bool has1 = (cnt > 8);
          const bool has2 = (cnt > 16);
          const bool has3 = (cnt > 24);

          esimd::simd<float, 128> C0 = 0.0f;
          esimd::simd<float, 128> C1 = 0.0f;
          esimd::simd<float, 128> C2 = 0.0f;
          esimd::simd<float, 128> C3 = 0.0f;

          for (int grp = 0; grp < ng; grp += 2) {
            if (grp + 2 < ng) wprefetch256<false>(wp + (grp + 2) * 128);
            const int koff = grp * 16;
            {
              esimd::simd<bf16, 32> a = esimd::block_load<bf16, 32>(x + static_cast<size_t>(r_a) * hidden + koff);
              esimd::slm_block_store<bf16, 16>(kOffA0 + static_cast<uint32_t>(lid) * 32u, a.select<16, 1>(0).read());
              esimd::slm_block_store<bf16, 16>(kOffA1 + static_cast<uint32_t>(lid) * 32u, a.select<16, 1>(16).read());
            }
            if (has2) {
              esimd::simd<bf16, 32> b = esimd::block_load<bf16, 32>(x + static_cast<size_t>(r_b) * hidden + koff);
              esimd::slm_block_store<bf16, 16>(kOffA0 + static_cast<uint32_t>(lid + 16) * 32u, b.select<16, 1>(0).read());
              esimd::slm_block_store<bf16, 16>(kOffA1 + static_cast<uint32_t>(lid + 16) * 32u, b.select<16, 1>(16).read());
            }
            esimd::barrier();

            esimd::simd<uint8_t, 256> raw2 = esimd::block_load<uint8_t, 256>(wp + grp * 128);
            esimd::simd<uint8_t, 32> sc2 = esimd::block_load<uint8_t, 32>(sp + grp * 16);

            {
              esimd::simd<bf16, 256> B = widen_e2m1_256(raw2.select<128, 1>(0));
              esimd::simd<float, 16> sc16 = esimd_fp8_e4m3_16(sc2.select<16, 1>(0));
              add_scaled_8x16(C0, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                      esimd::simd<float, 128>(0.0f), B, esimd::slm_block_load<bf16, 128>(kOffA0 + 0u)),
                              sc16);
              if (has1)
                add_scaled_8x16(C1, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                        esimd::simd<float, 128>(0.0f), B, esimd::slm_block_load<bf16, 128>(kOffA0 + 256u)),
                                sc16);
              if (has2)
                add_scaled_8x16(C2, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                        esimd::simd<float, 128>(0.0f), B, esimd::slm_block_load<bf16, 128>(kOffA0 + 512u)),
                                sc16);
              if (has3)
                add_scaled_8x16(C3, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                        esimd::simd<float, 128>(0.0f), B, esimd::slm_block_load<bf16, 128>(kOffA0 + 768u)),
                                sc16);
            }
            {
              esimd::simd<bf16, 256> B = widen_e2m1_256(raw2.select<128, 1>(128));
              esimd::simd<float, 16> sc16 = esimd_fp8_e4m3_16(sc2.select<16, 1>(16));
              add_scaled_8x16(C0, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                      esimd::simd<float, 128>(0.0f), B, esimd::slm_block_load<bf16, 128>(kOffA1 + 0u)),
                              sc16);
              if (has1)
                add_scaled_8x16(C1, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                        esimd::simd<float, 128>(0.0f), B, esimd::slm_block_load<bf16, 128>(kOffA1 + 256u)),
                                sc16);
              if (has2)
                add_scaled_8x16(C2, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                        esimd::simd<float, 128>(0.0f), B, esimd::slm_block_load<bf16, 128>(kOffA1 + 512u)),
                                sc16);
              if (has3)
                add_scaled_8x16(C3, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                        esimd::simd<float, 128>(0.0f), B, esimd::slm_block_load<bf16, 128>(kOffA1 + 768u)),
                                sc16);
            }
            esimd::barrier();
          }

          const int j0 = nt * 8;
          auto emit_tile = [&](esimd::simd<float, 128> &C, int m0, int n_m) SYCL_ESIMD_FUNCTION {
            for (int m = 0; m < n_m; ++m) {
              const int rk = bin_rk[beg + m0 + m];
              const float gamma = topk_w[rk];
              const int base = m * 16;
              esimd::simd<bf16, 8> out8;
#pragma unroll
              for (int p = 0; p < 8; ++p)
                out8[p] = situ_act(C[base + 2 * p] * gscale, C[base + 2 * p + 1] * gscale, gamma, gate_cap, up_cap);
              esimd::block_store<bf16, 8>(act_buf + static_cast<size_t>(rk) * inter + j0, out8);
            }
          };
          emit_tile(C0, 0, (cnt < 8) ? cnt : 8);
          if (has1) emit_tile(C1, 8, (cnt < 16) ? (cnt - 8) : 8);
          if (has2) emit_tile(C2, 16, (cnt < 24) ? (cnt - 16) : 8);
          if (has3) emit_tile(C3, 24, cnt - 24);
        });
  });
}

void launch_nvfp4_w2_prefill_slm(sycl::queue &q, const bf16 *act_buf,
                                 const uint8_t *w2_w, const uint8_t *w2_s, const float *w2_amax, float inv_denom,
                                 const MoeScratch &sc, int max_tasks, int hidden, int inter) {
  const int ng = inter / 16;       // 72
  const int n_tiles = hidden / 16; // 144
  const int n_ntblk = n_tiles / 16; // 9
  const size_t tile_wbytes = static_cast<size_t>(ng) * 128;
  const size_t tile_sbytes = static_cast<size_t>(ng) * 16;
  const size_t exp_wstride = static_cast<size_t>(n_tiles) * tile_wbytes;
  const size_t exp_sstride = static_cast<size_t>(n_tiles) * tile_sbytes;
  const int32_t *t_e = sc.task_e;
  const int32_t *t_beg = sc.task_beg;
  const int32_t *t_cnt = sc.task_cnt;
  const int32_t *bin_rk = sc.bin_rk;
  const int32_t *n_tasks_ptr = sc.n_tasks;
  bf16 *w2_part = sc.w2_part;

  constexpr int kWG = 16;
  constexpr uint32_t kOffA0 = 0;
  constexpr uint32_t kOffA1 = 1024;
  constexpr uint32_t kSlmBytes = 2048;

  q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(max_tasks * n_ntblk) * kWG, kWG),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmBytes>();
          const int wg = static_cast<int>(it.get_group(0));
          const int lid = static_cast<int>(it.get_local_id(0));
          const int tid = wg / n_ntblk;
          if (tid >= n_tasks_ptr[0]) return;
          const int nt = (wg % n_ntblk) * 16 + lid;

          const int e = t_e[tid];
          const int beg = t_beg[tid];
          const int cnt = t_cnt[tid];
          const float gscale = w2_amax[e] * inv_denom;
          const uint8_t *wp = w2_w + static_cast<size_t>(e) * exp_wstride + static_cast<size_t>(nt) * tile_wbytes;
          const uint8_t *sp = w2_s + static_cast<size_t>(e) * exp_sstride + static_cast<size_t>(nt) * tile_sbytes;

          const int rk_a = bin_rk[beg + ((lid < cnt) ? lid : 0)];
          const int rk_b = bin_rk[beg + ((lid + 16 < cnt) ? (lid + 16) : 0)];
          const bool has1 = (cnt > 8);
          const bool has2 = (cnt > 16);
          const bool has3 = (cnt > 24);

          esimd::simd<float, 128> C0 = 0.0f;
          esimd::simd<float, 128> C1 = 0.0f;
          esimd::simd<float, 128> C2 = 0.0f;
          esimd::simd<float, 128> C3 = 0.0f;

          for (int grp = 0; grp < ng; grp += 2) {
            if (grp + 2 < ng) wprefetch256<false>(wp + (grp + 2) * 128);
            const int koff = grp * 16;
            {
              esimd::simd<bf16, 32> a = esimd::block_load<bf16, 32>(act_buf + static_cast<size_t>(rk_a) * inter + koff);
              esimd::slm_block_store<bf16, 16>(kOffA0 + static_cast<uint32_t>(lid) * 32u, a.select<16, 1>(0).read());
              esimd::slm_block_store<bf16, 16>(kOffA1 + static_cast<uint32_t>(lid) * 32u, a.select<16, 1>(16).read());
            }
            if (has2) {
              esimd::simd<bf16, 32> b = esimd::block_load<bf16, 32>(act_buf + static_cast<size_t>(rk_b) * inter + koff);
              esimd::slm_block_store<bf16, 16>(kOffA0 + static_cast<uint32_t>(lid + 16) * 32u, b.select<16, 1>(0).read());
              esimd::slm_block_store<bf16, 16>(kOffA1 + static_cast<uint32_t>(lid + 16) * 32u, b.select<16, 1>(16).read());
            }
            esimd::barrier();

            esimd::simd<uint8_t, 256> raw2 = esimd::block_load<uint8_t, 256>(wp + grp * 128);
            esimd::simd<uint8_t, 32> sc2 = esimd::block_load<uint8_t, 32>(sp + grp * 16);

            {
              esimd::simd<bf16, 256> B = widen_e2m1_256(raw2.select<128, 1>(0));
              esimd::simd<float, 16> sc16 = esimd_fp8_e4m3_16(sc2.select<16, 1>(0));
              add_scaled_8x16(C0, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                      esimd::simd<float, 128>(0.0f), B, esimd::slm_block_load<bf16, 128>(kOffA0 + 0u)),
                              sc16);
              if (has1)
                add_scaled_8x16(C1, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                        esimd::simd<float, 128>(0.0f), B, esimd::slm_block_load<bf16, 128>(kOffA0 + 256u)),
                                sc16);
              if (has2)
                add_scaled_8x16(C2, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                        esimd::simd<float, 128>(0.0f), B, esimd::slm_block_load<bf16, 128>(kOffA0 + 512u)),
                                sc16);
              if (has3)
                add_scaled_8x16(C3, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                        esimd::simd<float, 128>(0.0f), B, esimd::slm_block_load<bf16, 128>(kOffA0 + 768u)),
                                sc16);
            }
            {
              esimd::simd<bf16, 256> B = widen_e2m1_256(raw2.select<128, 1>(128));
              esimd::simd<float, 16> sc16 = esimd_fp8_e4m3_16(sc2.select<16, 1>(16));
              add_scaled_8x16(C0, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                      esimd::simd<float, 128>(0.0f), B, esimd::slm_block_load<bf16, 128>(kOffA1 + 0u)),
                              sc16);
              if (has1)
                add_scaled_8x16(C1, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                        esimd::simd<float, 128>(0.0f), B, esimd::slm_block_load<bf16, 128>(kOffA1 + 256u)),
                                sc16);
              if (has2)
                add_scaled_8x16(C2, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                        esimd::simd<float, 128>(0.0f), B, esimd::slm_block_load<bf16, 128>(kOffA1 + 512u)),
                                sc16);
              if (has3)
                add_scaled_8x16(C3, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                        esimd::simd<float, 128>(0.0f), B, esimd::slm_block_load<bf16, 128>(kOffA1 + 768u)),
                                sc16);
            }
            esimd::barrier();
          }

          auto emit_w2 = [&](esimd::simd<float, 128> &C, int m0, int n_m) SYCL_ESIMD_FUNCTION {
            for (int m = 0; m < n_m; ++m) {
              const int rk = bin_rk[beg + m0 + m];
              esimd::simd<bf16, 16> ob = C.select<16, 1>(m * 16) * gscale;
              esimd::block_store<bf16, 16>(w2_part + static_cast<size_t>(rk) * hidden + nt * 16, ob);
            }
          };
          emit_w2(C0, 0, (cnt < 8) ? cnt : 8);
          if (has1) emit_w2(C1, 8, (cnt < 16) ? (cnt - 8) : 8);
          if (has2) emit_w2(C2, 16, (cnt < 24) ? (cnt - 16) : 8);
          if (has3) emit_w2(C3, 24, cnt - 24);
        });
  });
}

void launch_mxfp8_w13_prefill_slm(sycl::queue &q, const bf16 *x, const float *topk_w,
                                  const uint8_t *w13_w, const uint8_t *w13_s, bf16 *act_buf,
                                  const MoeScratch &sc, int max_tasks, int hidden, int inter, int topk,
                                  float gate_cap, float up_cap) {
  const int ng = hidden / 32;            // 72
  const int n_tiles = (2 * inter) / 16;  // 144
  const int n_ntblk = n_tiles / 16;      // 9
  const size_t tile_wbytes = static_cast<size_t>(ng) * 512;
  const size_t tile_sbytes = static_cast<size_t>(ng) * 16;
  const size_t exp_wstride = static_cast<size_t>(n_tiles) * tile_wbytes;
  const size_t exp_sstride = static_cast<size_t>(n_tiles) * tile_sbytes;
  const int32_t *t_e = sc.task_e;
  const int32_t *t_beg = sc.task_beg;
  const int32_t *t_cnt = sc.task_cnt;
  const int32_t *bin_rk = sc.bin_rk;
  const int32_t *n_tasks_ptr = sc.n_tasks;

  constexpr int kWG = 16;
  constexpr uint32_t kOffA0 = 0;
  constexpr uint32_t kOffA1 = 1024;
  constexpr uint32_t kSlmBytes = 2048;

  q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(max_tasks * n_ntblk) * kWG, kWG),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmBytes>();
          const int wg = static_cast<int>(it.get_group(0));
          const int lid = static_cast<int>(it.get_local_id(0));
          const int tid = wg / n_ntblk;
          if (tid >= n_tasks_ptr[0]) return;
          const int nt = (wg % n_ntblk) * 16 + lid;

          const int e = t_e[tid];
          const int beg = t_beg[tid];
          const int cnt = t_cnt[tid];
          const uint8_t *wp = w13_w + static_cast<size_t>(e) * exp_wstride + static_cast<size_t>(nt) * tile_wbytes;
          const uint8_t *sp = w13_s + static_cast<size_t>(e) * exp_sstride + static_cast<size_t>(nt) * tile_sbytes;

          const int rk_a = bin_rk[beg + ((lid < cnt) ? lid : 0)];
          const int r_a = rk_a / topk;
          const int rk_b = bin_rk[beg + ((lid + 16 < cnt) ? (lid + 16) : 0)];
          const int r_b = rk_b / topk;
          const bool has1 = (cnt > 8);
          const bool has2 = (cnt > 16);
          const bool has3 = (cnt > 24);

          esimd::simd<float, 128> C0 = 0.0f;
          esimd::simd<float, 128> C1 = 0.0f;
          esimd::simd<float, 128> C2 = 0.0f;
          esimd::simd<float, 128> C3 = 0.0f;

          for (int grp = 0; grp < ng; ++grp) {
            if (grp + 1 < ng) wprefetch256<false>(wp + (grp + 1) * 512);
            const int koff = grp * 32;
            {
              esimd::simd<bf16, 32> a = esimd::block_load<bf16, 32>(x + static_cast<size_t>(r_a) * hidden + koff);
              esimd::slm_block_store<bf16, 16>(kOffA0 + static_cast<uint32_t>(lid) * 32u, a.select<16, 1>(0).read());
              esimd::slm_block_store<bf16, 16>(kOffA1 + static_cast<uint32_t>(lid) * 32u, a.select<16, 1>(16).read());
            }
            if (has2) {
              esimd::simd<bf16, 32> b = esimd::block_load<bf16, 32>(x + static_cast<size_t>(r_b) * hidden + koff);
              esimd::slm_block_store<bf16, 16>(kOffA0 + static_cast<uint32_t>(lid + 16) * 32u, b.select<16, 1>(0).read());
              esimd::slm_block_store<bf16, 16>(kOffA1 + static_cast<uint32_t>(lid + 16) * 32u, b.select<16, 1>(16).read());
            }
            esimd::barrier();

            esimd::simd<float, 16> sc16 = esimd_ue8m0_16(esimd::block_load<uint8_t, 16>(sp + grp * 16));
            {
              esimd::simd<bf16, 256> B0 = widen_fp8_e4m3_256(wp + grp * 512);
              add_scaled_8x16(C0, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                      esimd::simd<float, 128>(0.0f), B0, esimd::slm_block_load<bf16, 128>(kOffA0 + 0u)),
                              sc16);
              if (has1)
                add_scaled_8x16(C1, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                        esimd::simd<float, 128>(0.0f), B0, esimd::slm_block_load<bf16, 128>(kOffA0 + 256u)),
                                sc16);
              if (has2)
                add_scaled_8x16(C2, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                        esimd::simd<float, 128>(0.0f), B0, esimd::slm_block_load<bf16, 128>(kOffA0 + 512u)),
                                sc16);
              if (has3)
                add_scaled_8x16(C3, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                        esimd::simd<float, 128>(0.0f), B0, esimd::slm_block_load<bf16, 128>(kOffA0 + 768u)),
                                sc16);
            }
            {
              esimd::simd<bf16, 256> B1 = widen_fp8_e4m3_256(wp + grp * 512 + 256);
              add_scaled_8x16(C0, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                      esimd::simd<float, 128>(0.0f), B1, esimd::slm_block_load<bf16, 128>(kOffA1 + 0u)),
                              sc16);
              if (has1)
                add_scaled_8x16(C1, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                        esimd::simd<float, 128>(0.0f), B1, esimd::slm_block_load<bf16, 128>(kOffA1 + 256u)),
                                sc16);
              if (has2)
                add_scaled_8x16(C2, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                        esimd::simd<float, 128>(0.0f), B1, esimd::slm_block_load<bf16, 128>(kOffA1 + 512u)),
                                sc16);
              if (has3)
                add_scaled_8x16(C3, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                        esimd::simd<float, 128>(0.0f), B1, esimd::slm_block_load<bf16, 128>(kOffA1 + 768u)),
                                sc16);
            }
            esimd::barrier();
          }

          const int j0 = nt * 8;
          auto emit_tile = [&](esimd::simd<float, 128> &C, int m0, int n_m) SYCL_ESIMD_FUNCTION {
            for (int m = 0; m < n_m; ++m) {
              const int rk = bin_rk[beg + m0 + m];
              const float gamma = topk_w[rk];
              const int base = m * 16;
              esimd::simd<bf16, 8> out8;
#pragma unroll
              for (int p = 0; p < 8; ++p) out8[p] = situ_act(C[base + 2 * p], C[base + 2 * p + 1], gamma, gate_cap, up_cap);
              esimd::block_store<bf16, 8>(act_buf + static_cast<size_t>(rk) * inter + j0, out8);
            }
          };
          emit_tile(C0, 0, (cnt < 8) ? cnt : 8);
          if (has1) emit_tile(C1, 8, (cnt < 16) ? (cnt - 8) : 8);
          if (has2) emit_tile(C2, 16, (cnt < 24) ? (cnt - 16) : 8);
          if (has3) emit_tile(C3, 24, cnt - 24);
        });
  });
}

void launch_mxfp8_w2_prefill_slm(sycl::queue &q, const bf16 *act_buf,
                                 const uint8_t *w2_w, const uint8_t *w2_s,
                                 const MoeScratch &sc, int max_tasks, int hidden, int inter) {
  const int ng = inter / 32;       // 36
  const int n_tiles = hidden / 16; // 144
  const int n_ntblk = n_tiles / 16; // 9
  const size_t tile_wbytes = static_cast<size_t>(ng) * 512;
  const size_t tile_sbytes = static_cast<size_t>(ng) * 16;
  const size_t exp_wstride = static_cast<size_t>(n_tiles) * tile_wbytes;
  const size_t exp_sstride = static_cast<size_t>(n_tiles) * tile_sbytes;
  const int32_t *t_e = sc.task_e;
  const int32_t *t_beg = sc.task_beg;
  const int32_t *t_cnt = sc.task_cnt;
  const int32_t *bin_rk = sc.bin_rk;
  const int32_t *n_tasks_ptr = sc.n_tasks;
  bf16 *w2_part = sc.w2_part;

  constexpr int kWG = 16;
  constexpr uint32_t kOffA0 = 0;
  constexpr uint32_t kOffA1 = 1024;
  constexpr uint32_t kSlmBytes = 2048;

  q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(max_tasks * n_ntblk) * kWG, kWG),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmBytes>();
          const int wg = static_cast<int>(it.get_group(0));
          const int lid = static_cast<int>(it.get_local_id(0));
          const int tid = wg / n_ntblk;
          if (tid >= n_tasks_ptr[0]) return;
          const int nt = (wg % n_ntblk) * 16 + lid;

          const int e = t_e[tid];
          const int beg = t_beg[tid];
          const int cnt = t_cnt[tid];
          const uint8_t *wp = w2_w + static_cast<size_t>(e) * exp_wstride + static_cast<size_t>(nt) * tile_wbytes;
          const uint8_t *sp = w2_s + static_cast<size_t>(e) * exp_sstride + static_cast<size_t>(nt) * tile_sbytes;

          const int rk_a = bin_rk[beg + ((lid < cnt) ? lid : 0)];
          const int rk_b = bin_rk[beg + ((lid + 16 < cnt) ? (lid + 16) : 0)];
          const bool has1 = (cnt > 8);
          const bool has2 = (cnt > 16);
          const bool has3 = (cnt > 24);

          esimd::simd<float, 128> C0 = 0.0f;
          esimd::simd<float, 128> C1 = 0.0f;
          esimd::simd<float, 128> C2 = 0.0f;
          esimd::simd<float, 128> C3 = 0.0f;

          for (int grp = 0; grp < ng; ++grp) {
            if (grp + 1 < ng) wprefetch256<false>(wp + (grp + 1) * 512);
            const int koff = grp * 32;
            {
              esimd::simd<bf16, 32> a = esimd::block_load<bf16, 32>(act_buf + static_cast<size_t>(rk_a) * inter + koff);
              esimd::slm_block_store<bf16, 16>(kOffA0 + static_cast<uint32_t>(lid) * 32u, a.select<16, 1>(0).read());
              esimd::slm_block_store<bf16, 16>(kOffA1 + static_cast<uint32_t>(lid) * 32u, a.select<16, 1>(16).read());
            }
            if (has2) {
              esimd::simd<bf16, 32> b = esimd::block_load<bf16, 32>(act_buf + static_cast<size_t>(rk_b) * inter + koff);
              esimd::slm_block_store<bf16, 16>(kOffA0 + static_cast<uint32_t>(lid + 16) * 32u, b.select<16, 1>(0).read());
              esimd::slm_block_store<bf16, 16>(kOffA1 + static_cast<uint32_t>(lid + 16) * 32u, b.select<16, 1>(16).read());
            }
            esimd::barrier();

            esimd::simd<float, 16> sc16 = esimd_ue8m0_16(esimd::block_load<uint8_t, 16>(sp + grp * 16));
            {
              esimd::simd<bf16, 256> B0 = widen_fp8_e4m3_256(wp + grp * 512);
              add_scaled_8x16(C0, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                      esimd::simd<float, 128>(0.0f), B0, esimd::slm_block_load<bf16, 128>(kOffA0 + 0u)),
                              sc16);
              if (has1)
                add_scaled_8x16(C1, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                        esimd::simd<float, 128>(0.0f), B0, esimd::slm_block_load<bf16, 128>(kOffA0 + 256u)),
                                sc16);
              if (has2)
                add_scaled_8x16(C2, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                        esimd::simd<float, 128>(0.0f), B0, esimd::slm_block_load<bf16, 128>(kOffA0 + 512u)),
                                sc16);
              if (has3)
                add_scaled_8x16(C3, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                        esimd::simd<float, 128>(0.0f), B0, esimd::slm_block_load<bf16, 128>(kOffA0 + 768u)),
                                sc16);
            }
            {
              esimd::simd<bf16, 256> B1 = widen_fp8_e4m3_256(wp + grp * 512 + 256);
              add_scaled_8x16(C0, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                      esimd::simd<float, 128>(0.0f), B1, esimd::slm_block_load<bf16, 128>(kOffA1 + 0u)),
                              sc16);
              if (has1)
                add_scaled_8x16(C1, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                        esimd::simd<float, 128>(0.0f), B1, esimd::slm_block_load<bf16, 128>(kOffA1 + 256u)),
                                sc16);
              if (has2)
                add_scaled_8x16(C2, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                        esimd::simd<float, 128>(0.0f), B1, esimd::slm_block_load<bf16, 128>(kOffA1 + 512u)),
                                sc16);
              if (has3)
                add_scaled_8x16(C3, xmx::dpas<8, 8, float, float, bf16, bf16>(
                                        esimd::simd<float, 128>(0.0f), B1, esimd::slm_block_load<bf16, 128>(kOffA1 + 768u)),
                                sc16);
            }
            esimd::barrier();
          }

          auto emit_w2 = [&](esimd::simd<float, 128> &C, int m0, int n_m) SYCL_ESIMD_FUNCTION {
            for (int m = 0; m < n_m; ++m) {
              const int rk = bin_rk[beg + m0 + m];
              esimd::simd<bf16, 16> ob = C.select<16, 1>(m * 16);
              esimd::block_store<bf16, 16>(w2_part + static_cast<size_t>(rk) * hidden + nt * 16, ob);
            }
          };
          emit_w2(C0, 0, (cnt < 8) ? cnt : 8);
          if (has1) emit_w2(C1, 8, (cnt < 16) ? (cnt - 8) : 8);
          if (has2) emit_w2(C2, 16, (cnt < 24) ? (cnt - 16) : 8);
          if (has3) emit_w2(C3, 24, cnt - 24);
        });
  });
}

}  // namespace

sycl::event k_inkling_route(sycl::queue &q, const float *logits, const float *bias,
                            int32_t *topk_ids, float *topk_w,
                            int rows, int n_experts, int topk, float route_scale) {
  (void)n_experts;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(rows) * 16, 16),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
          auto sg = it.get_sub_group();
          const int r = static_cast<int>(it.get_group(0));
          const int lane = static_cast<int>(sg.get_local_linear_id());
          const float *lr = logits + static_cast<size_t>(r) * 128;

          float sel[8], raw[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int e = lane * 8 + i;
            const float x = lr[e];
            raw[i] = x;
            sel[i] = 1.0f / (1.0f + sycl::exp(-x)) + bias[e];
          }
          int32_t ids[8];
          float lps[8];
          float max_lp = -std::numeric_limits<float>::infinity();
          for (int k = 0; k < topk; ++k) {
            float lbest = -std::numeric_limits<float>::infinity();
            int lid = 128;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              if (sel[i] > lbest) { lbest = sel[i]; lid = lane * 8 + i; }
            }
            const float gbest = sycl::reduce_over_group(sg, lbest, sycl::maximum<float>());
            const int cand_id = (lbest == gbest) ? lid : 128;
            const int win_e_raw = sycl::reduce_over_group(sg, cand_id, sycl::minimum<int>());
            const int win_e = (win_e_raw >= 0 && win_e_raw < 128) ? win_e_raw : 0;
            const int win_lane = win_e >> 3;
            const int win_i = win_e & 7;
            float win_x = 0.0f;
            if (lane == win_lane) { sel[win_i] = -std::numeric_limits<float>::infinity(); win_x = raw[win_i]; }
            win_x = sycl::group_broadcast(sg, win_x, static_cast<size_t>(win_lane));
            ids[k] = win_e;
            const float lp = sycl::fmin(win_x, 0.0f) - sycl::log1p(sycl::exp(-sycl::fabs(win_x)));
            lps[k] = lp;
            max_lp = sycl::fmax(max_lp, lp);
          }
          if (lane == 0) {
            float sh[8];
            for (int k = 0; k < topk; ++k) sh[k] = sycl::exp(lps[k] - max_lp);
            const float total = ((sh[0] + sh[2]) + (sh[1] + sh[3])) + ((sh[4] + sh[6]) + (sh[5] + sh[7]));
            const float lse = max_lp + sycl::log(total);
            int32_t *id_out = topk_ids + static_cast<size_t>(r) * topk;
            float *w_out = topk_w + static_cast<size_t>(r) * topk;
            for (int k = 0; k < topk; ++k) { id_out[k] = ids[k]; w_out[k] = sycl::exp(lps[k] - lse) * route_scale; }
          }
        });
  });
}

sycl::event k_moe_nvfp4_forward(sycl::queue &q, const bf16 *x, const int32_t *topk_ids, const float *topk_w,
                                const uint8_t *w13_w, const uint8_t *w13_s, const float *w13_amax, float w13_denom,
                                const uint8_t *w2_w, const uint8_t *w2_s, const float *w2_amax, float w2_denom,
                                bf16 *act_buf, bf16 *out, MoeScratch *scratch,
                                int rows, int hidden, int inter, int topk,
                                float gate_cap, float up_cap, bool stream_l2) {
  const float inv_d13 = 1.0f / w13_denom;
  const float inv_d2 = 1.0f / w2_denom;
  if (rows >= 17 && scratch && rows <= scratch->cap_rows && ((2 * inter) / 16) % 16 == 0 && (hidden / 16) % 16 == 0) {
    constexpr int kBinPf = 32;
    const int total_rk = rows * topk;
    const int max_tasks = std::min(total_rk, (total_rk + kBinPf - 1) / kBinPf + 128);
    build_expert_bins(q, topk_ids, total_rk, kBinPf, *scratch);
    launch_nvfp4_w13_prefill_slm(q, x, topk_w, w13_w, w13_s, w13_amax, inv_d13, act_buf, *scratch,
                                 max_tasks, hidden, inter, topk, gate_cap, up_cap);
    launch_nvfp4_w2_prefill_slm(q, act_buf, w2_w, w2_s, w2_amax, inv_d2, *scratch, max_tasks, hidden, inter);
    return k_moe_reduce_sum(q, scratch->w2_part, out, rows, hidden, topk);
  }
  if (rows >= 5 && scratch && rows <= scratch->cap_rows) {
    constexpr int kBinVer = 8;
    const int total_rk = rows * topk;
    const int max_tasks = std::min(total_rk, (total_rk + kBinVer - 1) / kBinVer + 128);
    build_expert_bins(q, topk_ids, total_rk, kBinVer, *scratch);
    if (stream_l2) {
      launch_nvfp4_w13_verify<true>(q, x, topk_w, w13_w, w13_s, w13_amax, inv_d13, act_buf, *scratch,
                                    max_tasks, hidden, inter, topk, gate_cap, up_cap);
      launch_nvfp4_w2_verify<true>(q, act_buf, w2_w, w2_s, w2_amax, inv_d2, *scratch, max_tasks, hidden, inter);
    } else {
      launch_nvfp4_w13_verify<false>(q, x, topk_w, w13_w, w13_s, w13_amax, inv_d13, act_buf, *scratch,
                                     max_tasks, hidden, inter, topk, gate_cap, up_cap);
      launch_nvfp4_w2_verify<false>(q, act_buf, w2_w, w2_s, w2_amax, inv_d2, *scratch, max_tasks, hidden, inter);
    }
    return k_moe_reduce_sum(q, scratch->w2_part, out, rows, hidden, topk);
  }
  if (stream_l2) {
    launch_nvfp4_w13_dec<true>(q, x, topk_ids, topk_w, w13_w, w13_s, w13_amax, inv_d13, act_buf, rows, hidden, inter, topk, gate_cap, up_cap);
    return launch_nvfp4_w2_dec<true>(q, act_buf, topk_ids, w2_w, w2_s, w2_amax, inv_d2, out, rows, hidden, inter, topk);
  } else {
    launch_nvfp4_w13_dec<false>(q, x, topk_ids, topk_w, w13_w, w13_s, w13_amax, inv_d13, act_buf, rows, hidden, inter, topk, gate_cap, up_cap);
    return launch_nvfp4_w2_dec<false>(q, act_buf, topk_ids, w2_w, w2_s, w2_amax, inv_d2, out, rows, hidden, inter, topk);
  }
}

sycl::event k_moe_mxfp8_forward(sycl::queue &q, const bf16 *x, const int32_t *topk_ids, const float *topk_w,
                                const uint8_t *w13_w, const uint8_t *w13_s,
                                const uint8_t *w2_w, const uint8_t *w2_s,
                                bf16 *act_buf, bf16 *out, MoeScratch *scratch,
                                int rows, int hidden, int inter, int topk,
                                float gate_cap, float up_cap, bool stream_l2) {
  if (!scratch || rows > scratch->cap_rows)
    throw std::runtime_error("inkling2: k_moe_mxfp8_forward requires valid MoeScratch");
  if (rows >= 17 && ((2 * inter) / 16) % 16 == 0 && (hidden / 16) % 16 == 0) {
    constexpr int kBinPf = 32;
    const int total_rk = rows * topk;
    const int max_tasks = std::min(total_rk, (total_rk + kBinPf - 1) / kBinPf + 128);
    build_expert_bins(q, topk_ids, total_rk, kBinPf, *scratch);
    launch_mxfp8_w13_prefill_slm(q, x, topk_w, w13_w, w13_s, act_buf, *scratch,
                                 max_tasks, hidden, inter, topk, gate_cap, up_cap);
    launch_mxfp8_w2_prefill_slm(q, act_buf, w2_w, w2_s, *scratch, max_tasks, hidden, inter);
    return k_moe_reduce_sum(q, scratch->w2_part, out, rows, hidden, topk);
  }
  if (rows >= 5) {
    constexpr int kBinVer = 8;
    const int total_rk = rows * topk;
    const int max_tasks = std::min(total_rk, (total_rk + kBinVer - 1) / kBinVer + 128);
    build_expert_bins(q, topk_ids, total_rk, kBinVer, *scratch);
    if (stream_l2) {
      launch_mxfp8_w13_verify<true>(q, x, topk_w, w13_w, w13_s, act_buf, *scratch,
                                    max_tasks, hidden, inter, topk, gate_cap, up_cap);
      launch_mxfp8_w2_verify<true>(q, act_buf, w2_w, w2_s, *scratch, max_tasks, hidden, inter);
    } else {
      launch_mxfp8_w13_verify<false>(q, x, topk_w, w13_w, w13_s, act_buf, *scratch,
                                     max_tasks, hidden, inter, topk, gate_cap, up_cap);
      launch_mxfp8_w2_verify<false>(q, act_buf, w2_w, w2_s, *scratch, max_tasks, hidden, inter);
    }
    return k_moe_reduce_sum(q, scratch->w2_part, out, rows, hidden, topk);
  }
  bf16 *w2p = scratch->w2_part;
  if (stream_l2) {
    launch_mxfp8_w13_dec<true>(q, x, topk_ids, topk_w, w13_w, w13_s, act_buf, rows, hidden, inter, topk, gate_cap, up_cap);
    return launch_mxfp8_w2_dec<true>(q, act_buf, topk_ids, w2_w, w2_s, w2p, out, rows, hidden, inter, topk);
  } else {
    launch_mxfp8_w13_dec<false>(q, x, topk_ids, topk_w, w13_w, w13_s, act_buf, rows, hidden, inter, topk, gate_cap, up_cap);
    return launch_mxfp8_w2_dec<false>(q, act_buf, topk_ids, w2_w, w2_s, w2p, out, rows, hidden, inter, topk);
  }
}

}  // namespace xenithium::arch::inkling2
