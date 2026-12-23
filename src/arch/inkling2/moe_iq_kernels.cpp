#include "moe_iq_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::arch::inkling2 {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

namespace {

constexpr int kBinM = 16;

SYCL_ESIMD_FUNCTION inline float esimd_tanh_s(float x) {
  const float ax = (x >= 0.0f) ? x : -x;
  const float e2 = esimd::exp(-2.0f * (ax > 12.0f ? 12.0f : ax));
  const float t = (1.0f - e2) / (1.0f + e2);
  return (x >= 0.0f) ? t : -t;
}

SYCL_ESIMD_FUNCTION inline bf16 esimd_situ_s(float g, float u, float gamma, float gate_cap, float up_cap) {
  const float g_cap = gate_cap * esimd_tanh_s(g / gate_cap);
  const float sig = 1.0f / (1.0f + esimd::exp(-g));
  const float u_cap = up_cap * esimd_tanh_s(u / up_cap);
  return bf16(gamma * (g_cap * sig) * u_cap);
}

template <typename T, int N, bool StreamL2>
SYCL_ESIMD_FUNCTION inline esimd::simd<T, N> iq_bload(const T *ptr) {
  if constexpr (StreamL2) {
    return esimd::block_load<T, N>(ptr, esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                                                          esimd::cache_hint_L2<esimd::cache_hint::uncached>});
  } else {
    return esimd::block_load<T, N>(ptr);
  }
}

template <bool StreamL2>
SYCL_ESIMD_FUNCTION inline void iq_prefetch_sb(const uint16_t *sb_next) {
  const auto *p32 = reinterpret_cast<const uint32_t *>(sb_next);
  if constexpr (StreamL2) {
    constexpr auto kPF = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                                           esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    esimd::prefetch<uint32_t, 64>(p32, kPF);
    esimd::prefetch<uint32_t, 64>(p32 + 64, kPF);
  } else {
    constexpr auto kPFC = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>,
                                            esimd::cache_hint_L2<esimd::cache_hint::cached>};
    esimd::prefetch<uint32_t, 64>(p32, kPFC);
    esimd::prefetch<uint32_t, 64>(p32 + 64, kPFC);
  }
}

// 6-instruction zero-float VNNI-2 BF16 sign-flip!
// g64 holds 4 positive BF16 values [w0,w1,w2,w3] packed as two VNNI-2 uint32 pairs (lo=[w0,w1], hi=[w2,w3]).
// Flipping BF16 sign bits (bit 15 & bit 31) is a pure bitwise XOR into unit-stride Bu32!
SYCL_ESIMD_FUNCTION inline void pack4_iq_bf16_xor(esimd::simd<uint32_t, 128> &Bu32, int kpair0,
                                                  esimd::simd<uint64_t, 16> g64,
                                                  esimd::simd<uint32_t, 16> sg, int sbit) {
  auto gv = g64.bit_cast_view<uint32_t>();
  const esimd::simd<uint32_t, 16> lo = gv.select<16, 2>(0).read();
  const esimd::simd<uint32_t, 16> hi = gv.select<16, 2>(1).read();
  const esimd::simd<uint32_t, 16> s = (sbit == 0) ? sg : (sg >> 4);
  const esimd::simd<uint32_t, 16> m0 = ((s & 1u) << 15) | ((s & 2u) << 30);
  const esimd::simd<uint32_t, 16> m1 = ((s & 4u) << 13) | ((s & 8u) << 28);
  Bu32.select<16, 1>((kpair0 + 0) * 16) = lo ^ m0;
  Bu32.select<16, 1>((kpair0 + 1) * 16) = hi ^ m1;
}

// Unpack one 16-K half (hh in {0, 1}) of an SOA-16 sub-block into VNNI-2 BF16 B [256] (via Bu32 [128]).
// Zero scattered weight gathers, zero float conversions, zero strided stores!
template <int IqFmt>
SYCL_ESIMD_FUNCTION inline esimd::simd<bf16, 256> decode_iq_half_b(
    int hh,
    const esimd::simd<uint32_t, 16> &qhb,
    esimd::simd<uint16_t, 32> &sg_ib,
    const uint64_t *grid3_bf16, const uint64_t *grid2_bf16,
    esimd::simd<uint16_t, (IqFmt == 4 ? 64 : 32)> &qs_ib) {
  esimd::simd<uint32_t, 128> Bu32;
  const int l0 = 2 * hh;
  const int l1 = 2 * hh + 1;
  const esimd::simd<uint32_t, 16> sgw(sg_ib.select<16, 1>(hh * 16).read());
  const esimd::simd<uint32_t, 16> sg0 = sgw & 0xffu;
  const esimd::simd<uint32_t, 16> sg1 = sgw >> 8;
  if constexpr (IqFmt == 4) {
    const esimd::simd<uint32_t, 16> qw0(qs_ib.template select<16, 1>((hh * 2 + 0) * 16).read());
    const esimd::simd<uint32_t, 16> qw1(qs_ib.template select<16, 1>((hh * 2 + 1) * 16).read());
    const esimd::simd<uint32_t, 16> i0a = (qw0 & 0xffu) | ((qhb << (8 - 2 * l0)) & 256u);
    const esimd::simd<uint32_t, 16> i0b = (qw0 >> 8) | ((qhb << (7 - 2 * l0)) & 256u);
    const esimd::simd<uint32_t, 16> i1a = (qw1 & 0xffu) | ((qhb << (8 - 2 * l1)) & 256u);
    const esimd::simd<uint32_t, 16> i1b = (qw1 >> 8) | ((qhb << (7 - 2 * l1)) & 256u);
    pack4_iq_bf16_xor(Bu32, 0, esimd::gather<uint64_t, 16>(grid3_bf16, i0a * 8u), sg0, 0);
    pack4_iq_bf16_xor(Bu32, 2, esimd::gather<uint64_t, 16>(grid3_bf16, i0b * 8u), sg0, 4);
    pack4_iq_bf16_xor(Bu32, 4, esimd::gather<uint64_t, 16>(grid3_bf16, i1a * 8u), sg1, 0);
    pack4_iq_bf16_xor(Bu32, 6, esimd::gather<uint64_t, 16>(grid3_bf16, i1b * 8u), sg1, 4);
  } else {
    const esimd::simd<uint32_t, 16> qw(qs_ib.template select<16, 1>(hh * 16).read());
    const esimd::simd<uint32_t, 16> i0 = (qw & 0xffu) | ((qhb << (8 - 2 * l0)) & 0x300u);
    const esimd::simd<uint32_t, 16> i1 = (qw >> 8) | ((qhb << (8 - 2 * l1)) & 0x300u);
    const esimd::simd<uint32_t, 16> o0 = i0 * 16u;
    const esimd::simd<uint32_t, 16> o1 = i1 * 16u;
    pack4_iq_bf16_xor(Bu32, 0, esimd::gather<uint64_t, 16>(grid2_bf16, o0), sg0, 0);
    pack4_iq_bf16_xor(Bu32, 2, esimd::gather<uint64_t, 16>(grid2_bf16, o0 + 8u), sg0, 4);
    pack4_iq_bf16_xor(Bu32, 4, esimd::gather<uint64_t, 16>(grid2_bf16, o1), sg1, 0);
    pack4_iq_bf16_xor(Bu32, 6, esimd::gather<uint64_t, 16>(grid2_bf16, o1 + 8u), sg1, 4);
  }
  return Bu32.bit_cast_view<bf16>().read();
}

// Accumulate one SOA-16 super-block (up to ib_lim sub-blocks) for M=1 (dpas<8,1>) into C [16 floats].
template <int IqFmt, bool StreamL2>
SYCL_ESIMD_FUNCTION inline void accum_sb_m1(
    esimd::simd<float, 16> &C, const uint16_t *sb_ptr, int b, int ib_lim,
    const bf16 *a_row, const uint64_t *grid3_bf16, const uint64_t *grid2_bf16) {
  const esimd::simd<float, 16> d_vec =
      esimd::convert<float>(iq_bload<sycl::half, 16, StreamL2>(reinterpret_cast<const sycl::half *>(sb_ptr)));
  esimd::simd<uint16_t, 64> qh_all = iq_bload<uint16_t, 64, StreamL2>(sb_ptr + 33 * 16);
  esimd::simd<uint16_t, (IqFmt == 4 ? 32 : 64)> sc_all =
      iq_bload<uint16_t, (IqFmt == 4 ? 32 : 64), StreamL2>(sb_ptr + (IqFmt == 4 ? 53 : 37) * 16);

  for (int ib = 0; ib < ib_lim; ++ib) {
    const esimd::simd<uint32_t, 16> qh16(qh_all.select<16, 1>((ib >> 1) * 16).read());
    const esimd::simd<uint32_t, 16> qhb = (ib & 1) ? (qh16 >> 8) : (qh16 & 0xffu);
    esimd::simd<float, 16> db0, db1;
    if constexpr (IqFmt == 4) {
      const esimd::simd<uint32_t, 16> sc_w(
          (ib < 4) ? sc_all.template select<16, 1>(0).read() : sc_all.template select<16, 1>(16).read());
      const esimd::simd<uint32_t, 16> sc_n = (sc_w >> (4 * (ib & 3))) & 0xfu;
      db0 = d_vec * (esimd::convert<float>(sc_n) * 2.0f + 1.0f);
      db1 = db0;
    } else {
      const esimd::simd<uint32_t, 16> sc16(sc_all.template select<16, 1>((ib >> 1) * 16).read());
      const esimd::simd<uint32_t, 16> sc = (ib & 1) ? (sc16 >> 8) : (sc16 & 0xffu);
      db0 = d_vec * (esimd::convert<float>(sc & 0xfu) + 0.5f) * 0.25f;
      db1 = d_vec * (esimd::convert<float>(sc >> 4) + 0.5f) * 0.25f;
    }

    esimd::simd<uint16_t, (IqFmt == 4 ? 64 : 32)> qs_ib =
        iq_bload<uint16_t, (IqFmt == 4 ? 64 : 32), StreamL2>(sb_ptr + (1 + ib * (IqFmt == 4 ? 4 : 2)) * 16);
    esimd::simd<uint16_t, 32> sg_ib =
        iq_bload<uint16_t, 32, StreamL2>(sb_ptr + ((IqFmt == 4 ? 37 : 17) + ib * 2) * 16);
    esimd::simd<bf16, 32> a32 = esimd::block_load<bf16, 32>(a_row + b * 256 + ib * 32);

    esimd::simd<bf16, 256> B0 = decode_iq_half_b<IqFmt>(0, qhb, sg_ib, grid3_bf16, grid2_bf16, qs_ib);
    C += xmx::dpas<8, 1, float, float, bf16, bf16>(esimd::simd<float, 16>(0.0f), B0, a32.select<16, 1>(0).read()) * db0;

    esimd::simd<bf16, 256> B1 = decode_iq_half_b<IqFmt>(1, qhb, sg_ib, grid3_bf16, grid2_bf16, qs_ib);
    C += xmx::dpas<8, 1, float, float, bf16, bf16>(esimd::simd<float, 16>(0.0f), B1, a32.select<16, 1>(16).read()) * db1;
  }
}

// ---- FAST ESIMD XMX DECODE KERNELS (rows <= 4, SOA-16 coalesced block_loads + K-split + L2 stream!) ----

template <int IqFmt, bool StreamL2>
sycl::event launch_iq_w13_dec_esimd(sycl::queue &q, const bf16 *x, const int32_t *topk_ids, const float *topk_w,
                                    const uint8_t *w13_iq, const uint64_t *grid3_bf16, const uint64_t *grid2_bf16,
                                    bf16 *act_buf, int rows, int hidden, int inter, int topk,
                                    float gate_cap, float up_cap) {
  static_assert(IqFmt == 3 || IqFmt == 4, "IqFmt must be 3 (IQ2_S) or 4 (IQ3_S)");
  constexpr int kU16 = (IqFmt == 4) ? 55 : 41;
  constexpr size_t kSbStrideU16 = static_cast<size_t>(kU16) * 16;
  constexpr int kSplit = 3;  // hidden=2304 -> nb=9 -> exact 3 super-blocks per thread (3,456 threads @ rows=1!)

  const int nb = (hidden + 255) / 256;
  const int n_sb_valid = hidden / 32;
  const int n_tiles = (2 * inter) / 16;  // 144
  const int b_per = (nb + kSplit - 1) / kSplit;
  const size_t tile_stride_u16 = static_cast<size_t>(nb) * kSbStrideU16;
  const size_t exp_stride_u16 = static_cast<size_t>(n_tiles) * tile_stride_u16;
  const size_t n_wgs = static_cast<size_t>(rows) * topk * n_tiles;
  const auto *w16 = reinterpret_cast<const uint16_t *>(w13_iq);

  return q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(n_wgs * kSplit, kSplit),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init(static_cast<uint32_t>(kSplit * 64));
          const size_t wg = it.get_group(0);
          const int part = static_cast<int>(it.get_local_id(0));
          const int nt = static_cast<int>(wg % n_tiles);
          const int rk = static_cast<int>(wg / n_tiles);
          const int r = rk / topk;
          const int e = topk_ids[rk];

          esimd::simd<float, 16> acc = 0.0f;
          if (e >= 0 && e < 128) {
            const uint16_t *tile_ptr =
                w16 + static_cast<size_t>(e) * exp_stride_u16 + static_cast<size_t>(nt) * tile_stride_u16;
            const bf16 *xr = x + static_cast<size_t>(r) * hidden;
            const int b0 = part * b_per;
            const int b1 = (b0 + b_per < nb) ? (b0 + b_per) : nb;
            for (int b = b0; b < b1; ++b) {
              const int sb0 = b * 8;
              if (sb0 >= n_sb_valid) break;
              if (b + 1 < b1) iq_prefetch_sb<StreamL2>(tile_ptr + static_cast<size_t>(b + 1) * kSbStrideU16);
              const int ib_lim = (sb0 + 8 <= n_sb_valid) ? 8 : (n_sb_valid - sb0);
              accum_sb_m1<IqFmt, StreamL2>(acc, tile_ptr + static_cast<size_t>(b) * kSbStrideU16,
                                           b, ib_lim, xr, grid3_bf16, grid2_bf16);
            }
          }

          esimd::slm_block_store<float, 16>(static_cast<uint32_t>(part * 64), acc);
          esimd::barrier();
          if (part == 0 && e >= 0 && e < 128) {
            esimd::simd<float, 16> tot = acc;
#pragma unroll
            for (int p = 1; p < kSplit; ++p) {
              tot += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(p * 64));
            }
            const float gamma = topk_w[rk];
            esimd::simd<bf16, 8> out8;
#pragma unroll
            for (int p = 0; p < 8; ++p) {
              out8[p] = esimd_situ_s(tot[2 * p], tot[2 * p + 1], gamma, gate_cap, up_cap);
            }
            esimd::block_store<bf16, 8>(act_buf + static_cast<size_t>(rk) * inter + nt * 8, out8);
          }
        });
  });
}

// Fused topk=8 x kSplit=2 ESIMD w2 decode (16 threads/WG, 2,304 ESIMD threads @ rows=1, ZERO w2_part traffic!).
template <int IqFmt, bool StreamL2>
sycl::event launch_iq_w2_dec_esimd(sycl::queue &q, const bf16 *act_buf, const int32_t *topk_ids,
                                   const uint8_t *w2_iq, const uint64_t *grid3_bf16, const uint64_t *grid2_bf16,
                                   bf16 *out, int rows, int hidden, int inter, int topk) {
  static_assert(IqFmt == 3 || IqFmt == 4, "IqFmt must be 3 (IQ2_S) or 4 (IQ3_S)");
  constexpr int kU16 = (IqFmt == 4) ? 55 : 41;
  constexpr size_t kSbStrideU16 = static_cast<size_t>(kU16) * 16;
  constexpr int kWG = 16;  // 8 experts x 2 K-splits

  const int nb = (inter + 255) / 256;    // 5 for inter=1152 (padded to 1280)
  const int n_sb_valid = inter / 32;     // 36 exact valid sub-blocks (skips zero-padded tail!)
  const int n_tiles = hidden / 16;       // 144
  const int b_mid = nb / 2;              // 2 -> part0: b=0,1 (16 sb), part1: b=2,3,4 (20 sb)
  const size_t tile_stride_u16 = static_cast<size_t>(nb) * kSbStrideU16;
  const size_t exp_stride_u16 = static_cast<size_t>(n_tiles) * tile_stride_u16;
  const size_t n_wgs = static_cast<size_t>(rows) * n_tiles;
  const auto *w16 = reinterpret_cast<const uint16_t *>(w2_iq);

  return q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(n_wgs * kWG, kWG),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init(static_cast<uint32_t>(kWG * 64));
          const size_t wg = it.get_group(0);
          const int lid = static_cast<int>(it.get_local_id(0));
          const int r = static_cast<int>(wg / n_tiles);
          const int nt = static_cast<int>(wg % n_tiles);
          const int ek = lid >> 1;
          const int part = lid & 1;

          esimd::simd<float, 16> acc = 0.0f;
          if (ek < topk) {
            const int rk = r * topk + ek;
            const int e = topk_ids[rk];
            if (e >= 0 && e < 128) {
              const uint16_t *tile_ptr =
                  w16 + static_cast<size_t>(e) * exp_stride_u16 + static_cast<size_t>(nt) * tile_stride_u16;
              const bf16 *ar = act_buf + static_cast<size_t>(rk) * inter;
              const int b0 = (part == 0) ? 0 : b_mid;
              const int b1 = (part == 0) ? b_mid : nb;
              for (int b = b0; b < b1; ++b) {
                const int sb0 = b * 8;
                if (sb0 >= n_sb_valid) break;
                if (b + 1 < b1) iq_prefetch_sb<StreamL2>(tile_ptr + static_cast<size_t>(b + 1) * kSbStrideU16);
                const int ib_lim = (sb0 + 8 <= n_sb_valid) ? 8 : (n_sb_valid - sb0);
                accum_sb_m1<IqFmt, StreamL2>(acc, tile_ptr + static_cast<size_t>(b) * kSbStrideU16,
                                             b, ib_lim, ar, grid3_bf16, grid2_bf16);
              }
            }
          }

          esimd::slm_block_store<float, 16>(static_cast<uint32_t>(lid * 64), acc);
          esimd::barrier();
          if (lid == 0) {
            esimd::simd<float, 16> sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              esimd::simd<float, 16> e0 = esimd::slm_block_load<float, 16>(static_cast<uint32_t>((k * 2) * 64));
              esimd::simd<float, 16> e1 = esimd::slm_block_load<float, 16>(static_cast<uint32_t>((k * 2 + 1) * 64));
              sum += e0 + e1;
            }
            esimd::block_store<bf16, 16>(out + static_cast<size_t>(r) * hidden + nt * 16, esimd::convert<bf16>(sum));
          }
        });
  });
}

// ---- PURE DPAS<8,8> PREFILL ESIMD XMX KERNEL (rows > 8: 4K..1M prefill!) ----

template <int IqFmt, bool IsW13>
sycl::event launch_iq_xmx_m8(sycl::queue &q, const bf16 *in_buf, const float *topk_w,
                             const uint8_t *w_iq, const uint64_t *grid3_bf16, const uint64_t *grid2_bf16,
                             bf16 *out_buf, const MoeScratch &sc,
                             int max_tasks, int out_dim, int k_valid, int inter, int topk,
                             float gate_cap, float up_cap) {
  static_assert(IqFmt == 3 || IqFmt == 4, "IqFmt must be 3 (IQ2_S) or 4 (IQ3_S)");
  constexpr int kU16 = (IqFmt == 4) ? 55 : 41;
  constexpr size_t kSbStrideU16 = static_cast<size_t>(kU16) * 16;

  const int nb = (k_valid + 255) / 256;
  const int n_sb_valid = k_valid / 32;
  const int n_tiles = out_dim / 16;
  const size_t tile_stride_u16 = static_cast<size_t>(nb) * kSbStrideU16;
  const size_t exp_stride_u16 = static_cast<size_t>(n_tiles) * tile_stride_u16;
  const auto *w16 = reinterpret_cast<const uint16_t *>(w_iq);

  const int32_t *t_e = sc.task_e;
  const int32_t *t_beg = sc.task_beg;
  const int32_t *t_cnt = sc.task_cnt;
  const int32_t *bin_rk = sc.bin_rk;
  const int32_t *n_tasks_ptr = sc.n_tasks;

  constexpr int kWG = 16;
  const size_t total = static_cast<size_t>(max_tasks) * n_tiles;
  const size_t gsize = ((total + kWG - 1) / kWG) * kWG;

  return q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(gsize, kWG),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const size_t gid = it.get_global_linear_id();
          const int tid = static_cast<int>(gid / n_tiles);
          const int nt = static_cast<int>(gid % n_tiles);
          if (tid >= n_tasks_ptr[0]) return;
          const int e = t_e[tid];
          if (e < 0 || e >= 128) return;
          const int beg = t_beg[tid];
          const int cnt = t_cnt[tid];
          const uint16_t *tile_ptr =
              w16 + static_cast<size_t>(e) * exp_stride_u16 + static_cast<size_t>(nt) * tile_stride_u16;

          int rks[16], r_in[16];
          const int rk0 = bin_rk[beg];
#pragma unroll
          for (int m = 0; m < 16; ++m) {
            const int rk = (m < cnt) ? bin_rk[beg + m] : rk0;
            rks[m] = rk;
            r_in[m] = IsW13 ? (rk / topk) : rk;
          }

          const bool two_chunks = (cnt > 8);
          esimd::simd<float, 128> C0(0.0f), C1(0.0f);

          for (int b = 0; b < nb; ++b) {
            const int sb0 = b * 8;
            if (sb0 >= n_sb_valid) break;
            if (b + 1 < nb) iq_prefetch_sb<false>(tile_ptr + static_cast<size_t>(b + 1) * kSbStrideU16);
            const int ib_lim = (sb0 + 8 <= n_sb_valid) ? 8 : (n_sb_valid - sb0);
            const uint16_t *sb_ptr = tile_ptr + static_cast<size_t>(b) * kSbStrideU16;
            const esimd::simd<float, 16> d_vec = esimd::convert<float>(
                iq_bload<sycl::half, 16, false>(reinterpret_cast<const sycl::half *>(sb_ptr)));
            esimd::simd<uint16_t, 64> qh_all = iq_bload<uint16_t, 64, false>(sb_ptr + 33 * 16);
            esimd::simd<uint16_t, (IqFmt == 4 ? 32 : 64)> sc_all =
                iq_bload<uint16_t, (IqFmt == 4 ? 32 : 64), false>(sb_ptr + (IqFmt == 4 ? 53 : 37) * 16);

            for (int ib = 0; ib < ib_lim; ++ib) {
              const esimd::simd<uint32_t, 16> qh16(qh_all.select<16, 1>((ib >> 1) * 16).read());
              const esimd::simd<uint32_t, 16> qhb = (ib & 1) ? (qh16 >> 8) : (qh16 & 0xffu);
              esimd::simd<float, 16> db0, db1;
              if constexpr (IqFmt == 4) {
                const esimd::simd<uint32_t, 16> sc_w(
                    (ib < 4) ? sc_all.template select<16, 1>(0).read() : sc_all.template select<16, 1>(16).read());
                const esimd::simd<uint32_t, 16> sc_n = (sc_w >> (4 * (ib & 3))) & 0xfu;
                db0 = d_vec * (esimd::convert<float>(sc_n) * 2.0f + 1.0f);
                db1 = db0;
              } else {
                const esimd::simd<uint32_t, 16> sc16(sc_all.template select<16, 1>((ib >> 1) * 16).read());
                const esimd::simd<uint32_t, 16> sc = (ib & 1) ? (sc16 >> 8) : (sc16 & 0xffu);
                db0 = d_vec * (esimd::convert<float>(sc & 0xfu) + 0.5f) * 0.25f;
                db1 = d_vec * (esimd::convert<float>(sc >> 4) + 0.5f) * 0.25f;
              }

              esimd::simd<uint16_t, (IqFmt == 4 ? 64 : 32)> qs_ib =
                  iq_bload<uint16_t, (IqFmt == 4 ? 64 : 32), false>(
                      sb_ptr + (1 + ib * (IqFmt == 4 ? 4 : 2)) * 16);
              esimd::simd<uint16_t, 32> sg_ib =
                  iq_bload<uint16_t, 32, false>(sb_ptr + ((IqFmt == 4 ? 37 : 17) + ib * 2) * 16);

#pragma unroll
              for (int hh = 0; hh < 2; ++hh) {
                esimd::simd<bf16, 256> B = decode_iq_half_b<IqFmt>(hh, qhb, sg_ib, grid3_bf16, grid2_bf16, qs_ib);
                const int k_off = b * 256 + ib * 32 + hh * 16;
                const esimd::simd<float, 128> db_rep = ((hh == 0) ? db0 : db1).replicate_w<8, 16>(0);
                esimd::simd<bf16, 128> A0;
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                  A0.select<16, 1>(m * 16) = esimd::block_load<bf16, 16>(in_buf + static_cast<size_t>(r_in[m]) * k_valid + k_off);
                }
                C0 += xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B, A0) * db_rep;

                if (two_chunks) {
                  esimd::simd<bf16, 128> A1;
#pragma unroll
                  for (int m = 0; m < 8; ++m) {
                    A1.select<16, 1>(m * 16) = esimd::block_load<bf16, 16>(in_buf + static_cast<size_t>(r_in[8 + m]) * k_valid + k_off);
                  }
                  C1 += xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B, A1) * db_rep;
                }
              }
            }
          }

          if constexpr (IsW13) {
            const int lim0 = (cnt < 8) ? cnt : 8;
            for (int m = 0; m < lim0; ++m) {
              const float gamma = topk_w[rks[m]];
              esimd::simd<float, 16> row = C0.select<16, 1>(m * 16);
              esimd::simd<bf16, 8> out8;
#pragma unroll
              for (int p = 0; p < 8; ++p) out8[p] = esimd_situ_s(row[2 * p], row[2 * p + 1], gamma, gate_cap, up_cap);
              esimd::block_store<bf16, 8>(out_buf + static_cast<size_t>(rks[m]) * inter + nt * 8, out8);
            }
            if (two_chunks) {
              for (int m = 8; m < cnt; ++m) {
                const float gamma = topk_w[rks[m]];
                esimd::simd<float, 16> row = C1.select<16, 1>((m - 8) * 16);
                esimd::simd<bf16, 8> out8;
#pragma unroll
                for (int p = 0; p < 8; ++p) out8[p] = esimd_situ_s(row[2 * p], row[2 * p + 1], gamma, gate_cap, up_cap);
                esimd::block_store<bf16, 8>(out_buf + static_cast<size_t>(rks[m]) * inter + nt * 8, out8);
              }
            }
          } else {
            const int lim0 = (cnt < 8) ? cnt : 8;
            for (int m = 0; m < lim0; ++m) {
              esimd::block_store<bf16, 16>(out_buf + static_cast<size_t>(rks[m]) * out_dim + nt * 16,
                                           esimd::convert<bf16>(C0.select<16, 1>(m * 16).read()));
            }
            if (two_chunks) {
              for (int m = 8; m < cnt; ++m) {
                esimd::block_store<bf16, 16>(out_buf + static_cast<size_t>(rks[m]) * out_dim + nt * 16,
                                             esimd::convert<bf16>(C1.select<16, 1>((m - 8) * 16).read()));
              }
            }
          }
        });
  });
}

}  // namespace

sycl::event k_moe_iq_forward(sycl::queue &q, MoeFmt fmt,
                             const bf16 *x, const int32_t *topk_ids, const float *topk_w,
                             const uint8_t *w13_iq, const uint8_t *w2_iq,
                             const uint64_t *iq3s_grid_bf16_d, const uint64_t *iq2s_grid_bf16_d,
                             bf16 *act_buf, bf16 *out, MoeScratch *scratch,
                             int rows, int hidden, int inter, int topk,
                             float gate_cap, float up_cap, bool stream_l2) {
  if (fmt != MoeFmt::iq3s && fmt != MoeFmt::iq2s) {
    throw std::invalid_argument("k_moe_iq_forward: expected iq3s or iq2s");
  }
  const bool is_iq3 = (fmt == MoeFmt::iq3s);

  // Fast ESIMD XMX dpas<8,1> + K-split decode/verify/C=8 path for rows <= 8:
  // - Eliminates 96 extra launches/step (build_expert_bins + k_moe_reduce_sum) & w2_part VRAM traffic on DFlare K=7 & C=8!
  // - Guarantees 100% bit-exact parity between Plain (rows=1) and DFlare verify (rows=2..8)!
  // - Uses L2 streaming at rows==1, and L2 caching at rows=2..8 so shared experts across routes hit L2!
  if (rows <= 8 && topk == 8 && (hidden % 32) == 0 && (inter % 32) == 0) {
    const bool sl2 = stream_l2 && (rows == 1);
    if (is_iq3) {
      if (sl2) {
        launch_iq_w13_dec_esimd<4, true>(q, x, topk_ids, topk_w, w13_iq, iq3s_grid_bf16_d, iq2s_grid_bf16_d,
                                         act_buf, rows, hidden, inter, topk, gate_cap, up_cap);
        return launch_iq_w2_dec_esimd<4, true>(q, act_buf, topk_ids, w2_iq, iq3s_grid_bf16_d, iq2s_grid_bf16_d,
                                               out, rows, hidden, inter, topk);
      } else {
        launch_iq_w13_dec_esimd<4, false>(q, x, topk_ids, topk_w, w13_iq, iq3s_grid_bf16_d, iq2s_grid_bf16_d,
                                          act_buf, rows, hidden, inter, topk, gate_cap, up_cap);
        return launch_iq_w2_dec_esimd<4, false>(q, act_buf, topk_ids, w2_iq, iq3s_grid_bf16_d, iq2s_grid_bf16_d,
                                                out, rows, hidden, inter, topk);
      }
    } else {
      if (sl2) {
        launch_iq_w13_dec_esimd<3, true>(q, x, topk_ids, topk_w, w13_iq, iq3s_grid_bf16_d, iq2s_grid_bf16_d,
                                         act_buf, rows, hidden, inter, topk, gate_cap, up_cap);
        return launch_iq_w2_dec_esimd<3, true>(q, act_buf, topk_ids, w2_iq, iq3s_grid_bf16_d, iq2s_grid_bf16_d,
                                               out, rows, hidden, inter, topk);
      } else {
        launch_iq_w13_dec_esimd<3, false>(q, x, topk_ids, topk_w, w13_iq, iq3s_grid_bf16_d, iq2s_grid_bf16_d,
                                          act_buf, rows, hidden, inter, topk, gate_cap, up_cap);
        return launch_iq_w2_dec_esimd<3, false>(q, act_buf, topk_ids, w2_iq, iq3s_grid_bf16_d, iq2s_grid_bf16_d,
                                                out, rows, hidden, inter, topk);
      }
    }
  }

  // Batched expert-binned ESIMD XMX dpas<8,8> prefill path (rows > 8: 4K..1M prefill!)
  if (!scratch || !scratch->w2_part || rows > scratch->cap_rows) {
    throw std::runtime_error("k_moe_iq_forward: missing or undersized MoeScratch for batched rows");
  }
  const int total_rk = rows * topk;
  const int max_tasks = std::min(total_rk, (total_rk + kBinM - 1) / kBinM + 128);
  build_expert_bins(q, topk_ids, total_rk, *scratch);

  // Pure dpas<8,8> prefill path (rows > 8: 4K..1M prefill!)
  if (is_iq3) {
    launch_iq_xmx_m8<4, true>(q, x, topk_w, w13_iq, iq3s_grid_bf16_d, iq2s_grid_bf16_d, act_buf, *scratch,
                              max_tasks, 2 * inter, hidden, inter, topk, gate_cap, up_cap);
    launch_iq_xmx_m8<4, false>(q, act_buf, topk_w, w2_iq, iq3s_grid_bf16_d, iq2s_grid_bf16_d, scratch->w2_part, *scratch,
                               max_tasks, hidden, inter, inter, topk, gate_cap, up_cap);
  } else {
    launch_iq_xmx_m8<3, true>(q, x, topk_w, w13_iq, iq3s_grid_bf16_d, iq2s_grid_bf16_d, act_buf, *scratch,
                              max_tasks, 2 * inter, hidden, inter, topk, gate_cap, up_cap);
    launch_iq_xmx_m8<3, false>(q, act_buf, topk_w, w2_iq, iq3s_grid_bf16_d, iq2s_grid_bf16_d, scratch->w2_part, *scratch,
                               max_tasks, hidden, inter, inter, topk, gate_cap, up_cap);
  }
  return k_moe_reduce_sum(q, scratch->w2_part, out, rows, hidden, topk);
}

}  // namespace xenithium::arch::inkling2
