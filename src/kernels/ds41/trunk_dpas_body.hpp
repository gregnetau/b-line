// Xenithium · ds41 (c747): the dense-trunk fp8 GEMVs on B-Line's Qwen kernel design (DPAS, k split in a fixed part order). Header-only body so the
// one-card bench (tests/ds41_trunk_dpas_bench.cpp) can instantiate every configuration; the production entry points live in trunk_dpas.cpp.
//
// QWEN-MATCH: built from src/kernels/gemm/w4a8_rows.hpp (c601-rc12-prep): one item per (row tile, k part), per k group a short DPAS chain whose fp32 sum
// is folded into the item's accumulator in k order, the k split's parts summed in part order through SLM, instances over the live rows.
// Differences from Qwen: the weights are the DPAS A operand (8 weight rows x 16 k, the checkpoint's natural row-major fp8 layout: no repack, no extra
// memory) and the activations x^T the B operand (VNNI built in registers; rows >= live are zero), so a row's output never depends on the live rows.
//
// Numerics: w = e4m3(code) * 2^(s - 127) is decoded EXACTLY (fp32 pattern ((c & 0x7f) << 20) = w * 2^-120, times the folded scale 2^(s - 7), then bf16, exact:
// 4 significant bits), x is bf16 (the callers' x is already an fp8 round trip, exact in bf16; fp32 x is rounded to bf16 RNE), DPAS accumulates in fp32.
// Per 32-k scale block 2 DPAS calls (k 16 each) give the block's partial sum, acc += partial (k ascending inside the part), the KS parts are added in
// part order 0 .. KS - 1. Deterministic: same bits for a row whatever the number of live rows R (each x row is its own DPAS column).
// Not handled (never in the real checkpoint, checked by the bench over all weights): NaN codes (0x7f / 0xff) and scale bytes > 134.
// Requirements (trunk_dpas_ok): k % 64 == 0, rows of the matrix tile by NCH * 8, weights 16 B aligned and row stride % 16 == 0, x 4 B aligned.
// Our port on Niluthon's Xenithium (Apache-2.0); the kernel structure follows B-Line's Qwen W4A8 rows GEMM.
#pragma once

#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

namespace xenithium::kernels::ds41::tdp {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

inline float bf16_to_f(uint16_t b) { return __builtin_bit_cast(float, static_cast<uint32_t>(b) << 16); }
inline uint16_t f2bf_rne(float f) {
  uint32_t u = __builtin_bit_cast(uint32_t, f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

// Launch configuration. NCH: 8-row DPAS chunks per item (tile = 8 * NCH rows; MODE 1 = gate | up pair: NCH / 2 chunks from each matrix, tile = 4 * NCH
// columns of both), KS: k parts per tile (work-group = KS items), PD: prefetch distance in 64-k units, RMAX: live rows served (4 or 8).
template <int NCH_, int KS_, int PD_, int RMAX_ = 4, int MODE_ = 0>
struct Cfg {
  static constexpr int NCH = NCH_, KS = KS_, PD = PD_, RMAX = RMAX_, MODE = MODE_;
};

// Matrix description (plain: MODE 0; the pair uses w / s of the gate for chunks [0, NCH / 2) and w2 / s2 of the up for the rest).
//  w: fp8 codes, row j at w + j * ld (k used columns, the first at column wc0); s: e8m0 scales, row block j / 32 at s + (j / 32) * sld, scale of 32-k block b
//  at column sc0 + b. x: element type X (uint16_t bf16 bits or float), row r at x + r * xs; for a grouped matrix (wo_a) rows of group g = j / ng read
//  x + g * xg (ng = 0: no groups).
struct Mat {
  const uint8_t *w = nullptr, *s = nullptr, *w2 = nullptr, *s2 = nullptr;
  int64_t ld = 0, sld = 0;
  int wc0 = 0, sc0 = 0;
  int n = 0, k = 0;    // n = output rows (MODE 1: columns of each matrix)
  int64_t xs = 0, xg = 0;
  int ng = 0;
};

template <class X>
inline esimd::simd<uint32_t, 32> load_x64(const X *p) SYCL_ESIMD_FUNCTION {  // 64 consecutive x elements as 32 dwords of bf16 pairs
  if constexpr (sizeof(X) == 2) {
    return esimd::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t *>(p), esimd::properties{esimd::alignment<4>});
  } else {
    const esimd::simd<float, 64> f = esimd::block_load<float, 64>(p, esimd::properties{esimd::alignment<4>});
    esimd::simd<bf16, 64> b = f;
    return b.template bit_cast_view<uint32_t>().read();
  }
}

// 8 rows x 16 k of weights as bf16 (DPAS A), scaled: raw = the unit's 8 rows x 64 codes, slice j = k 16 j .. 16 j + 15
inline esimd::simd<bf16, 128> cvt_slice(esimd::simd<uint8_t, 512> &raw, int j, float sf) SYCL_ESIMD_FUNCTION {
  const esimd::simd<uint16_t, 128> c = raw.template bit_cast_view<uint8_t, 8, 64>().template select<8, 1, 16, 1>(0, 16 * j).read();
  const esimd::simd<uint16_t, 128> p = ((c & static_cast<uint16_t>(0x7f)) << 4) | ((c & static_cast<uint16_t>(0x80)) << 8);
  esimd::simd<uint32_t, 128> u = esimd::simd<uint32_t, 128>(p) << 16;
  const esimd::simd<float, 128> f = u.template bit_cast_view<float>().read() * sf;
  return esimd::simd<bf16, 128>(f);
}

constexpr auto kPf = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<16>};
constexpr auto kPfStream = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<16>};
constexpr auto kLdStream = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<16>};

// epi(j, r, v): called once per (output row j, live row r) with the reduced fp32 sum; MODE 1: epi(j, r, v_gate, v_up) with j = the column
template <class Name, class C, class X, class Epi>
sycl::event launch(sycl::queue &q, const X *x, const Mat m, int rows, Epi epi) {
  constexpr int NCH = C::NCH, KS = C::KS, PD = C::PD, RMAX = C::RMAX, MODE = C::MODE;
  constexpr int kTile = MODE == 1 ? 4 * NCH : 8 * NCH;  // output rows (MODE 1: columns) per work-group
  static_assert(MODE == 0 || NCH % 2 == 0, "pair mode: NCH even");
  const int tiles = m.n / kTile;
  const bool stream = dpas_stream_enabled(q);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<Name>(sycl::nd_range<1>(static_cast<size_t>(tiles) * KS, KS), [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
      if constexpr (KS > 1) esimd::slm_init<KS * NCH * 128 * sizeof(float)>();
      const int tile = static_cast<int>(it.get_group(0)), part = static_cast<int>(it.get_local_id(0));
      const int k = m.k, nunits = k / 64, u0 = part * nunits / KS, u1 = (part + 1) * nunits / KS;
      // the chunk's first row pointers
      const int row0 = tile * kTile;
      const X *xg = x;
      if (m.ng > 0) xg = x + static_cast<int64_t>(row0 / m.ng) * m.xg;
      const uint8_t *wp[NCH][8];  // weight row pointers at column wc0
      const uint8_t *sp[NCH];     // scale row of the chunk's 32-row block
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        const uint8_t *wb = m.w, *sb = m.s;
        int j0;
        if constexpr (MODE == 1) {
          if (c >= NCH / 2) wb = m.w2, sb = m.s2;
          j0 = row0 + (c % (NCH / 2)) * 8;  // row0 = tile * 4 NCH: the tile's first column
        } else {
          j0 = row0 + c * 8;
        }
        sp[c] = sb + static_cast<int64_t>(j0 >> 5) * m.sld + m.sc0;
#pragma unroll
        for (int i = 0; i < 8; ++i) wp[c][i] = wb + (static_cast<int64_t>(j0) + i) * m.ld + m.wc0;
      }
      esimd::simd<uint32_t, 512> B(0u);  // 4 k-slices of 16: [slice][k pair][live row]
      esimd::simd<float, 128> acc[NCH];
#pragma unroll
      for (int c = 0; c < NCH; ++c) acc[c] = 0.f;
      for (int u = u0; u < u1; ++u) {
        if (u + PD < u1) {
#pragma unroll
          for (int c = 0; c < NCH; ++c)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const auto *pp = reinterpret_cast<const uint32_t *>(wp[c][i] + (u + PD) * 64);
              if (stream) esimd::prefetch<uint32_t, 16>(pp, kPfStream);
              else esimd::prefetch<uint32_t, 16>(pp, kPf);
            }
        }
#pragma unroll
        for (int r = 0; r < RMAX; ++r) {
          if (r < rows) {
            esimd::simd<uint32_t, 32> xr = load_x64<X>(xg + static_cast<int64_t>(r) * m.xs + u * 64);
#pragma unroll
            for (int j = 0; j < 4; ++j) B.template select<8, 16>(j * 128 + r) = xr.template select<8, 1>(j * 8);
          }
        }
        // the unit's 2 scale blocks
        float sf[NCH][2];
#pragma unroll
        for (int c = 0; c < NCH; ++c)
#pragma unroll
          for (int b = 0; b < 2; ++b) sf[c][b] = __builtin_bit_cast(float, ((sp[c][2 * u + b] > 134 ? 134u : static_cast<uint32_t>(sp[c][2 * u + b])) + 120u) << 23);  // s > 134 (scale > 2^7) never occurs in the checkpoint (bench scans every layer); clamped, never a sign-bit overflow
#pragma unroll
        for (int c = 0; c < NCH; ++c) {
          esimd::simd<uint8_t, 512> raw;
#pragma unroll
          for (int i = 0; i < 8; ++i)
            raw.template select<64, 1>(i * 64) = stream ? esimd::block_load<uint8_t, 64>(wp[c][i] + u * 64, kLdStream)
                                                        : esimd::block_load<uint8_t, 64>(wp[c][i] + u * 64, esimd::properties{esimd::alignment<16>});
#pragma unroll
          for (int b = 0; b < 2; ++b) {
            esimd::simd<float, 128> gs(0.f);
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int j = 2 * b + hh;
              const esimd::simd<bf16, 128> a = cvt_slice(raw, j, sf[c][b]);
              esimd::simd<uint32_t, 128> bj = B.template select<128, 1>(j * 128).read();
              gs = xmx::dpas<8, 8, float, float, bf16, bf16>(gs, bj.template bit_cast_view<bf16>().read(), a);
            }
            acc[c] += gs;  // k ascending inside the part
          }
        }
      }
      // reduce the parts in part order, then the epilogue
      if constexpr (KS > 1) {
#pragma unroll
        for (int c = 0; c < NCH; ++c) esimd::slm_block_store<float, 128>(static_cast<uint32_t>((part * NCH + c) * 128 * sizeof(float)), acc[c]);
        esimd::barrier();
      }
      constexpr int kOutRows = MODE == 1 ? NCH * 4 : NCH * 8;
      for (int i = part; i < kOutRows; i += KS) {
        // output row i of the tile: MODE 0: chunk i / 8 row i % 8; MODE 1: column i, gate chunk i / 8 row i % 8, up chunk NCH / 2 + i / 8
        const int cg = i / 8, mm = i % 8;
        esimd::simd<float, 16> v;
        esimd::simd<float, 16> vu;
        if constexpr (KS > 1) {
          v = esimd::slm_block_load<float, 16>(static_cast<uint32_t>((cg * 128 + mm * 16) * sizeof(float)));
          for (int p = 1; p < KS; ++p) v += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(((p * NCH + cg) * 128 + mm * 16) * sizeof(float)));
          if constexpr (MODE == 1) {
            vu = esimd::slm_block_load<float, 16>(static_cast<uint32_t>(((NCH / 2 + cg) * 128 + mm * 16) * sizeof(float)));
            for (int p = 1; p < KS; ++p) vu += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(((p * NCH + NCH / 2 + cg) * 128 + mm * 16) * sizeof(float)));
          }
        } else {
          v = 0.f;
          vu = 0.f;
#pragma unroll
          for (int c = 0; c < NCH; ++c)
            if (c == cg) v = acc[c].template select<16, 1>(mm * 16);
          if constexpr (MODE == 1) {
#pragma unroll
            for (int c = 0; c < NCH; ++c)
              if (c == NCH / 2 + cg) vu = acc[c].template select<16, 1>(mm * 16);
          }
        }
        if constexpr (MODE == 1) {
          const int col = row0 + i;
          for (int r = 0; r < rows; ++r) epi(col, r, static_cast<float>(v[r]), static_cast<float>(vu[r]));
        } else {
          const int j = row0 + i;
          for (int r = 0; r < rows; ++r) epi(j, r, static_cast<float>(v[r]));
        }
      }
    });
  });
}

}  // namespace xenithium::kernels::ds41::tdp
