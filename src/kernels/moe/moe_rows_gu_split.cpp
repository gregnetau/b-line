// Xenithium · the W4A16 block gate_up at one card's 512 columns with the gate and the up tiles on separate threads
// (the 128-GRF library).
//
// moe_rows_gu.cpp's gate_up_blk runs one thread per (gate, up) tile pair: two accumulator sets and two widens per call
// need 256 GRF, so few threads share a vector engine and the load -> widen -> DPAS chain of each call is exposed. Here
// thread t < TI owns gate tile t and thread TI + t up tile t, each with one accumulator set, which fits 128 GRF: twice
// the threads per engine. Each (row, column) keeps gate_up_blk's chain - per group the eight dpas<8, 8> calls in k
// order from zero, w4::apply_scale with the group's fp16 scale, bf16 g and u - and the swiglu runs as w8sw::swiglu
// ((g x u) x sigmoid(g), the int4 instances' order) on the up thread, with g from its gate thread through SLM: the
// same bits. The pair kernel's swiglu source (gb * sigmoid_v(gb) * ub, default fast floating point) compiles to that
// order on its int4 instances (w8_swiglu.hpp); it is left unpinned here, since its 160- and 320-column instances serve
// two and four cards. test-moe's "gate_up split == pair" checks compare the two kernels' bits. Qwen4-35B-A3B at TP1, 4,096 rows: 5.10 -> 4.65 ms per layer on an Arc
// B390, 1.61-1.66 -> 1.58 ms on an Arc Pro B70.
#include <cstdint>
#include <stdexcept>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/moe/moe_rows.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/tile/w4_tile.hpp"
#include "xenithium/kernels/tile/w4_widen.hpp"
#include "moe/w8_swiglu.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = moe_bf16;

constexpr int kW = 16;
constexpr int kGroup = 128;
constexpr int kABytes = kMoeBlkRows * kGroup * 2;  // one group's A tiles of a block

template <int TI, int NRB, int KG>
inline void gu_split_body(int t, int n, int p0, int H, int I, int G, const uint8_t *codes, const sycl::half *scales, const int32_t *row,
                         const bf16 *x, bf16 *hbuf) SYCL_ESIMD_FUNCTION {
  constexpr int R = NRB * 8, T = 2 * TI, kMine = (R + T - 1) / T, kTile = 8 * w4::kKPerCall;
  const int up = t / TI, j = t % TI, col = up * TI + j;  // j: the tile pair; col: the blob's tile (gate tiles, then up tiles)
  int rr[kMine];  // this thread's staged rows r = t, t + T... below R (past n: the last row)
#pragma unroll
  for (int i = 0; i < kMine; ++i) {
    const int r = t + i * T;
    rr[i] = r < R ? row[p0 + (r < n ? r : n - 1)] : -1;
  }
  auto stage = [&](int g, int slot) SYCL_ESIMD_FUNCTION {
#pragma unroll
    for (int i = 0; i < kMine; ++i) {
      const int r = t + i * T;
      if (rr[i] < 0) break;
      esimd::simd<bf16, kGroup> a = esimd::block_load<bf16, kGroup>(x + static_cast<size_t>(rr[i]) * H + g * kGroup);
      const int rb = r / 8, rl = r % 8;
#pragma unroll
      for (int jc = 0; jc < w4::kCalls; ++jc)
        esimd::slm_block_store<bf16, w4::kKPerCall>(static_cast<uint32_t>(slot * kABytes + (((jc * NRB + rb) * 8 + rl) * w4::kKPerCall) * 2),
                                                     a.template select<w4::kKPerCall, 1>(jc * w4::kKPerCall));
    }
  };
  esimd::simd<float, R * kW> acc(0.f);
#pragma unroll
  for (int gi = 0; gi < KG; ++gi) stage(gi, gi);
  esimd::barrier();
  for (int g = 0; g < G; ++g) {
    if (g % KG == 0 && g + KG < G)
#pragma unroll
      for (int gi = 0; gi < KG; ++gi) stage(g + KG + gi, ((g / KG + 1) & 1) * KG + gi);
    auto rc = w4::load_block(codes + (static_cast<size_t>(g) * 2 * TI + col) * kW4BlockBytes);
    const esimd::simd<float, kW> sc = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(g) * 2 * I + col * kW);
    const uint32_t base = static_cast<uint32_t>((((g / KG) & 1) * KG + g % KG) * kABytes);
    esimd::simd<float, R * kW> p(0.f);
#pragma unroll
    for (int jc = 0; jc < w4::kCalls; ++jc) {
      const esimd::simd<bf16, 2 * w4::kCallBytes> b = w4::widen_call<false, w4::CodeOrder::s4>(rc.template select<w4::kCallBytes, 1>(jc * w4::kCallBytes));
      esimd::simd<bf16, NRB * kTile> at = esimd::slm_block_load<bf16, NRB * kTile>(base + static_cast<uint32_t>(jc * NRB * kTile * 2));
#pragma unroll
      for (int rb = 0; rb < NRB; ++rb) {
        esimd::simd<float, 8 * kW> c = p.template select<8 * kW, 1>(rb * 8 * kW);
        c = xmx::dpas<8, 8, float, float, bf16, bf16>(c, b, at.template select<kTile, 1>(rb * kTile).read());
        p.template select<8 * kW, 1>(rb * 8 * kW) = c;
      }
    }
#pragma unroll
    for (int rb = 0; rb < NRB; ++rb) {
      esimd::simd<float, 8 * kW> a = acc.template select<8 * kW, 1>(rb * 8 * kW);
      w4::apply_scale<8>(a, p.template select<8 * kW, 1>(rb * 8 * kW), sc);
      acc.template select<8 * kW, 1>(rb * 8 * kW) = a;
    }
    if ((g + 1) % KG == 0) esimd::barrier();
  }
  // G % KG == 0 (the launcher's KG): the last group ended on a barrier, so the A slots are free for the gate values
  esimd::simd<bf16, R * kW> v = acc;
  if (!up) esimd::slm_block_store<bf16, R * kW>(static_cast<uint32_t>(j * R * kW * 2), v);
  esimd::barrier();
  if (!up) return;
  esimd::simd<bf16, R * kW> gv = esimd::slm_block_load<bf16, R * kW>(static_cast<uint32_t>(j * R * kW * 2));
#pragma unroll
  for (int rb = 0; rb < NRB; ++rb) {
    const esimd::simd<float, 8 * kW> gb = gv.template select<8 * kW, 1>(rb * 8 * kW);
    const esimd::simd<float, 8 * kW> ub = v.template select<8 * kW, 1>(rb * 8 * kW);
    esimd::simd<bf16, 8 * kW> hv = w8sw::swiglu<8 * kW>(gb, ub);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (rb * 8 + r >= n) break;
      const esimd::simd<bf16, kW> o = hv.template select<kW, 1>(r * kW);
      o.copy_to(hbuf + static_cast<size_t>(p0 + rb * 8 + r) * I + j * kW);
    }
  }
}

template <int TI, int KG>
class MrGateUpSplit;
template <int TI, int KG>
sycl::event gu_split(sycl::queue &q, const MoeShape &s, int max_blks, const bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc) {
  static_assert(TI * kMoeBlkRows * kW * 2 <= 2 * KG * kABytes, "the gate values fit the A slots");
  const int H = s.hidden, I = s.inter_local(), G = H / kGroup;
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *blk = sc.blk, *blk_n = sc.blk_n, *row = sc.row;
  bf16 *hbuf = sc.h;
  return q.submit([&](sycl::handler &cgh) {
    cgh.parallel_for<MrGateUpSplit<TI, KG>>(sycl::nd_range<1>(static_cast<size_t>(max_blks) * 2 * TI, 2 * TI), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<2 * KG * kABytes>();
      const int b = static_cast<int>(it.get_group(0)), t = static_cast<int>(it.get_local_id(0));
      if (b >= blk_n[0]) return;  // the whole work-group
      const esimd::simd<int32_t, 4> bp = esimd::block_load<int32_t, 4>(blk + static_cast<size_t>(b) * 4);
      const int e = bp[0], p0 = bp[1], n = bp[2];
      const uint8_t *blob = blobs[e];
      const uint8_t *codes = blob + lay.gu_codes;
      const sycl::half *scales = reinterpret_cast<const sycl::half *>(blob + lay.gu_scales);
      switch ((n + 7) / 8) {  // uniform over the work-group
        case 1: gu_split_body<TI, 1, KG>(t, n, p0, H, I, G, codes, scales, row, x, hbuf); break;
        case 2: gu_split_body<TI, 2, KG>(t, n, p0, H, I, G, codes, scales, row, x, hbuf); break;
        case 3: gu_split_body<TI, 3, KG>(t, n, p0, H, I, G, codes, scales, row, x, hbuf); break;
        default: gu_split_body<TI, 4, KG>(t, n, p0, H, I, G, codes, scales, row, x, hbuf); break;
      }
    });
  });
}

}  // namespace

bool moe_rows_gate_up_split_shape(const MoeShape &s) {
  return !s.w4_bias && s.inter_local() == 32 * kW && (s.hidden / kGroup) % 2 == 0 && s.hidden % kGroup == 0;
}
sycl::event moe_rows_gate_up_blk_split(sycl::queue &q, const MoeShape &s, int max_blks, const moe_bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc) {
  if (!moe_rows_gate_up_split_shape(s)) throw std::invalid_argument("moe_rows_gate_up_blk_split: 512 columns per card, an even group count, no w4_bias");
  return gu_split<32, 2>(q, s, max_blks, x, w, sc);
}

}  // namespace xenithium::kernels
