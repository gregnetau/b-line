#include "attn_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::arch::inkling2 {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

namespace {

SYCL_ESIMD_FUNCTION inline void esimd_wht64_inplace(esimd::simd<float, 64> &v) {
  {
    esimd::simd<float, 32> a = v.select<32, 2>(0);
    esimd::simd<float, 32> b = v.select<32, 2>(1);
    v.select<32, 2>(0) = a + b;
    v.select<32, 2>(1) = a - b;
  }
  {
    auto m = v.bit_cast_view<float, 32, 2>();
    esimd::simd<float, 32> a = m.select<16, 2, 2, 1>(0, 0).read();
    esimd::simd<float, 32> b = m.select<16, 2, 2, 1>(1, 0).read();
    esimd::simd<float, 32> sp = a + b;
    esimd::simd<float, 32> sm = a - b;
    m.select<16, 2, 2, 1>(0, 0) = sp.bit_cast_view<float, 16, 2>();
    m.select<16, 2, 2, 1>(1, 0) = sm.bit_cast_view<float, 16, 2>();
  }
  {
    auto m = v.bit_cast_view<float, 16, 4>();
    esimd::simd<float, 32> a = m.select<8, 2, 4, 1>(0, 0).read();
    esimd::simd<float, 32> b = m.select<8, 2, 4, 1>(1, 0).read();
    esimd::simd<float, 32> sp = a + b;
    esimd::simd<float, 32> sm = a - b;
    m.select<8, 2, 4, 1>(0, 0) = sp.bit_cast_view<float, 8, 4>();
    m.select<8, 2, 4, 1>(1, 0) = sm.bit_cast_view<float, 8, 4>();
  }
  {
    auto m = v.bit_cast_view<float, 8, 8>();
    esimd::simd<float, 32> a = m.select<4, 2, 8, 1>(0, 0).read();
    esimd::simd<float, 32> b = m.select<4, 2, 8, 1>(1, 0).read();
    esimd::simd<float, 32> sp = a + b;
    esimd::simd<float, 32> sm = a - b;
    m.select<4, 2, 8, 1>(0, 0) = sp.bit_cast_view<float, 4, 8>();
    m.select<4, 2, 8, 1>(1, 0) = sm.bit_cast_view<float, 4, 8>();
  }
  {
    auto m = v.bit_cast_view<float, 4, 16>();
    esimd::simd<float, 32> a = m.select<2, 2, 16, 1>(0, 0).read();
    esimd::simd<float, 32> b = m.select<2, 2, 16, 1>(1, 0).read();
    esimd::simd<float, 32> sp = a + b;
    esimd::simd<float, 32> sm = a - b;
    m.select<2, 2, 16, 1>(0, 0) = sp.bit_cast_view<float, 2, 16>();
    m.select<2, 2, 16, 1>(1, 0) = sm.bit_cast_view<float, 2, 16>();
  }
  {
    esimd::simd<float, 32> a = v.select<32, 1>(0);
    esimd::simd<float, 32> b = v.select<32, 1>(32);
    v.select<32, 1>(0) = a + b;
    v.select<32, 1>(32) = a - b;
  }
  v *= 0.125f;
}

template <bool IsI4, bool IsLocal>
sycl::event launch_inkling_attn_prefill_xmx(sycl::queue &q, const bf16 *q_in, const bf16 *rel_logits,
                                            const float *gate, const float *sink,
                                            const void *k_q_v, const sycl::half *k_s,
                                            const void *v_q_v, const sycl::half *v_s,
                                            bf16 *out, int rows, int heads, int kv_heads,
                                            int rel_extent, int pos0_val, int cap,
                                            const int32_t *pos0_dev, int gst, int gate_col_off) {
  // ZERO-SPILL 92-GRF Cooperative-SLM ESIMD XMX dpas<8,8> Tiled FlashAttention:
  //   kWG = 12 threads = 4 adjacent q_blks (32 rows) x 3 GQA heads = 96 query vectors sharing EVERY K/V tile in SLM!
  //   SLM layout (36 KB <= 64 KB):
  //     [0 .. 24 KB)   Q_slm: 12 threads x 8 d_blks x 128 bf16 (2 KB/thread) -> frees 32 GRFs!
  //     [24 .. 28 KB)  K_raw: 16 tokens x 128 bf16 (written cooperatively by threads 0..7 in 1 cache-line burst/tok!)
  //     [28 .. 32 KB)  K_vnni: 8 d_blks x 256 bf16 VNNI-2 (packed cooperatively by threads 0..7 -> 1 slm_block_load/dpas!)
  //     [32 .. 36 KB)  V_vnni: 8 d_blks x 256 bf16 VNNI-2 (written directly by threads 0..7 -> 1 slm_block_load/dpas!)
  constexpr int kWG = 12;
  constexpr uint32_t kOffQ = 0;
  constexpr uint32_t kOffKRaw = 12 * 2048;   // 24576
  constexpr uint32_t kOffKVnni = kOffKRaw + 4096;  // 28672
  constexpr uint32_t kOffVVnni = kOffKVnni + 4096; // 32768
  constexpr uint32_t kSlmBytes = kOffVVnni + 4096; // 36864

  const int n_qblk = (rows + 7) / 8;
  const int n_wg_q = (n_qblk + 3) / 4;
  const int total_wgs = n_wg_q * kv_heads;
  constexpr float sm_scale = 0.08838834764831845f;  // 1 / sqrt(128)
  const int8_t *kq8 = static_cast<const int8_t *>(k_q_v);
  const int8_t *vq8 = static_cast<const int8_t *>(v_q_v);
  const uint8_t *kq4 = static_cast<const uint8_t *>(k_q_v);
  const uint8_t *vq4 = static_cast<const uint8_t *>(v_q_v);

  return q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(total_wgs) * kWG, kWG),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmBytes>();
          const int wg = static_cast<int>(it.get_group(0));
          const int lid = static_cast<int>(it.get_local_id(0));
          const int wg_q = wg / kv_heads;
          const int kh = wg % kv_heads;
          const int q_blk_raw = wg_q * 4 + (lid / 3);
          const bool valid_qblk = (q_blk_raw < n_qblk);
          const int q_blk = valid_qblk ? q_blk_raw : (n_qblk - 1);
          const int g = lid % 3;
          const int r0 = q_blk * 8;
          const int hd = kh * 3 + g;
          const int pos0 = pos0_dev ? pos0_dev[0] : pos0_val;
          const uint32_t my_q_slm = kOffQ + static_cast<uint32_t>(lid) * 2048u;

          // Load Q_tile [8, 128] -> apply WHT64 (if INT4) -> store into my_q_slm as 8 slices of [8, 16] bf16
          for (int m = 0; m < 8; ++m) {
            const int rm = (r0 + m < rows) ? (r0 + m) : (rows - 1);
            const size_t qoff = (static_cast<size_t>(rm) * heads + hd) * 128;
            esimd::simd<float, 64> qlo = esimd::convert<float>(esimd::block_load<bf16, 64>(q_in + qoff)) * sm_scale;
            esimd::simd<float, 64> qhi = esimd::convert<float>(esimd::block_load<bf16, 64>(q_in + qoff + 64)) * sm_scale;
            if constexpr (IsI4) {
              esimd_wht64_inplace(qlo);
              esimd_wht64_inplace(qhi);
            }
            esimd::simd<bf16, 64> blo = esimd::convert<bf16>(qlo);
            esimd::simd<bf16, 64> bhi = esimd::convert<bf16>(qhi);
            esimd::slm_block_store<bf16, 16>(my_q_slm + (0 * 128 + m * 16) * 2, blo.select<16, 1>(0));
            esimd::slm_block_store<bf16, 16>(my_q_slm + (1 * 128 + m * 16) * 2, blo.select<16, 1>(16));
            esimd::slm_block_store<bf16, 16>(my_q_slm + (2 * 128 + m * 16) * 2, blo.select<16, 1>(32));
            esimd::slm_block_store<bf16, 16>(my_q_slm + (3 * 128 + m * 16) * 2, blo.select<16, 1>(48));
            esimd::slm_block_store<bf16, 16>(my_q_slm + (4 * 128 + m * 16) * 2, bhi.select<16, 1>(0));
            esimd::slm_block_store<bf16, 16>(my_q_slm + (5 * 128 + m * 16) * 2, bhi.select<16, 1>(16));
            esimd::slm_block_store<bf16, 16>(my_q_slm + (6 * 128 + m * 16) * 2, bhi.select<16, 1>(32));
            esimd::slm_block_store<bf16, 16>(my_q_slm + (7 * 128 + m * 16) * 2, bhi.select<16, 1>(48));
          }

          esimd::simd<float, 128> O0(0.0f), O1(0.0f), O2(0.0f), O3(0.0f);
          esimd::simd<float, 128> O4(0.0f), O5(0.0f), O6(0.0f), O7(0.0f);
          float m_cur[8], l_cur[8];
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            m_cur[m] = -1e30f;
            l_cur[m] = 0.0f;
          }

          // Uniform WG-wide KV range so ALL 12 threads execute every barrier identically!
          const int wg_r0 = wg_q * 32;
          const int wg_r_last = (wg_r0 + 31 < rows) ? (wg_r0 + 31) : (rows - 1);
          const int wg_k_start = IsLocal ? ((pos0 + wg_r0 - (cap - 1) > 0) ? (pos0 + wg_r0 - (cap - 1)) : 0) : 0;
          const int wg_k_end = pos0 + wg_r_last;
          const int my_r_last = (r0 + 7 < rows) ? (r0 + 7) : (rows - 1);

          auto load_tok128 = [&](const int8_t *q8, const uint8_t *q4, const sycl::half *sc, int kp) SYCL_ESIMD_FUNCTION -> esimd::simd<bf16, 128> {
            const int kpc = (kp <= wg_k_end) ? kp : wg_k_end;
            const int slot = IsLocal ? (kpc % cap) : kpc;
            const size_t hidx = static_cast<size_t>(slot) * kv_heads + kh;
            esimd::simd<bf16, 128> out128;
            if constexpr (!IsI4) {
              const float s = static_cast<float>(sc[hidx]);
              auto raw0 = esimd::block_load<int8_t, 64>(q8 + hidx * 128);
              auto raw1 = esimd::block_load<int8_t, 64>(q8 + hidx * 128 + 64);
              out128.select<64, 1>(0) = esimd::convert<bf16>(esimd::convert<float>(raw0) * s);
              out128.select<64, 1>(64) = esimd::convert<bf16>(esimd::convert<float>(raw1) * s);
            } else {
              const float s0 = static_cast<float>(sc[hidx * 2]);
              const float s1 = static_cast<float>(sc[hidx * 2 + 1]);
              auto raw = esimd::block_load<uint8_t, 64>(q4 + hidx * 64);
              {
                auto r0b = raw.select<32, 1>(0);
                esimd::simd<int16_t, 64> qv;
                qv.select<32, 2>(0) = esimd::simd<int16_t, 32>(r0b & uint8_t(0xF)) - int16_t(8);
                qv.select<32, 2>(1) = esimd::simd<int16_t, 32>(r0b >> 4) - int16_t(8);
                out128.select<64, 1>(0) = esimd::convert<bf16>(esimd::convert<float>(qv) * s0);
              }
              {
                auto r1b = raw.select<32, 1>(32);
                esimd::simd<int16_t, 64> qv;
                qv.select<32, 2>(0) = esimd::simd<int16_t, 32>(r1b & uint8_t(0xF)) - int16_t(8);
                qv.select<32, 2>(1) = esimd::simd<int16_t, 32>(r1b >> 4) - int16_t(8);
                out128.select<64, 1>(64) = esimd::convert<bf16>(esimd::convert<float>(qv) * s1);
              }
            }
            return out128;
          };

          for (int kp0 = wg_k_start; kp0 <= wg_k_end; kp0 += 16) {
            // Stage A: threads 0..7 cooperatively load K (16 tokens -> K_raw) AND V (16 tokens -> V_vnni directly!)
            if (lid < 8) {
              const int t0 = 2 * lid;
              esimd::simd<bf16, 128> k0 = load_tok128(kq8, kq4, k_s, kp0 + t0);
              esimd::simd<bf16, 128> k1 = load_tok128(kq8, kq4, k_s, kp0 + t0 + 1);
              esimd::slm_block_store<bf16, 128>(kOffKRaw + static_cast<uint32_t>(t0) * 256u, k0);
              esimd::slm_block_store<bf16, 128>(kOffKRaw + static_cast<uint32_t>(t0 + 1) * 256u, k1);

              esimd::simd<bf16, 128> v0 = load_tok128(vq8, vq4, v_s, kp0 + t0);
              esimd::simd<bf16, 128> v1 = load_tok128(vq8, vq4, v_s, kp0 + t0 + 1);
#pragma unroll
              for (int d = 0; d < 8; ++d) {
                esimd::simd<bf16, 32> pair32;
                pair32.select<16, 2>(0) = v0.select<16, 1>(d * 16);
                pair32.select<16, 2>(1) = v1.select<16, 1>(d * 16);
                esimd::slm_block_store<bf16, 32>(kOffVVnni + static_cast<uint32_t>(d * 512 + lid * 64), pair32);
              }
            }
            esimd::barrier();

            // Stage B: threads 0..7 pack K_raw -> K_vnni (1 d_blk per thread -> 1 slm_block_load per dpas for all 12 threads!)
            if (lid < 8) {
              esimd::simd<bf16, 256> Bk;
              const uint32_t d_byte = static_cast<uint32_t>(lid) * 32u;
#pragma unroll
              for (int n = 0; n < 16; ++n) {
                esimd::simd<bf16, 16> k16 = esimd::slm_block_load<bf16, 16>(kOffKRaw + static_cast<uint32_t>(n) * 256u + d_byte);
                Bk.select<8, 32>(n * 2) = k16.select<8, 2>(0);
                Bk.select<8, 32>(n * 2 + 1) = k16.select<8, 2>(1);
              }
              esimd::slm_block_store<bf16, 256>(kOffKVnni + static_cast<uint32_t>(lid) * 512u, Bk);
            }
            esimd::barrier();

            // Skip empty causal tiles for this thread's q_blk (after barriers!)
            if (kp0 > pos0 + my_r_last) {
              esimd::barrier();
              continue;
            }

            // 1. S [8, 16] = Q @ K^T via 8 xmx::dpas<8,8> (all from SLM, 92 GRFs total!)
            esimd::simd<float, 128> S(0.0f);
#pragma unroll
            for (int d = 0; d < 8; ++d) {
              esimd::simd<bf16, 128> Qa = esimd::slm_block_load<bf16, 128>(my_q_slm + static_cast<uint32_t>(d) * 256u);
              esimd::simd<bf16, 256> Bk = esimd::slm_block_load<bf16, 256>(kOffKVnni + static_cast<uint32_t>(d) * 512u);
              S = xmx::dpas<8, 8, float, float, bf16, bf16>(S, Bk, Qa);
            }

            // 2. Mask + rel_logits + Online Softmax
            esimd::simd<bf16, 128> P_b;
            const bool any_rel = (pos0 + my_r_last - kp0) < (rel_extent + 16);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
              const int rm = (r0 + m < rows) ? (r0 + m) : (rows - 1);
              const int q_pos = pos0 + r0 + m;
              const int k_lo = IsLocal ? ((q_pos - (cap - 1) > 0) ? (q_pos - (cap - 1)) : 0) : 0;
              esimd::simd<float, 16> sr = S.select<16, 1>(m * 16);
              if (any_rel) {
                const bf16 *rr = rel_logits + (static_cast<size_t>(rm) * heads + hd) * rel_extent;
                const int d_hi = q_pos - kp0;
                const int d_lo = d_hi - 15;
                const int d_base = d_lo & ~15;
                if ((rel_extent & 15) == 0 && kp0 >= k_lo && d_lo >= 0 && d_hi < rel_extent && d_base + 32 <= rel_extent) {
                  // 32-byte aligned 64B coalesced load (never 2-byte unaligned when d_lo is odd!)
                  esimd::simd<bf16, 32> r32 = esimd::block_load<bf16, 32>(rr + d_base);
                  const int off = d_lo & 15;
                  esimd::simd<bf16, 16> rev;
#pragma unroll
                  for (int n = 0; n < 16; ++n) rev[n] = r32[off + (15 - n)];
                  sr += esimd::convert<float>(rev);
                } else {
#pragma unroll
                  for (int n = 0; n < 16; ++n) {
                    const int kp = kp0 + n;
                    if (kp < k_lo || kp > q_pos) {
                      sr[n] = -1e30f;
                    } else {
                      const int dist = q_pos - kp;
                      if (dist < rel_extent) sr[n] = sr[n] + static_cast<float>(rr[dist]);
                    }
                  }
                }
              } else {
                if (kp0 < k_lo || kp0 + 15 > q_pos) {
                  esimd::simd<int, 16> kp_v(kp0, 1);
                  sr.merge(-1e30f, (kp_v < k_lo) | (kp_v > q_pos));
                }
              }

              const float rmax = esimd::hmax<float>(sr);
              if (rmax > -1e29f) {
                constexpr float kLog2E = 1.4426950408889634f;
                const float m_new = (m_cur[m] > rmax) ? m_cur[m] : rmax;
                const float alpha = (m_cur[m] > -1e29f) ? esimd::exp2((m_cur[m] - m_new) * kLog2E) : 0.0f;
                esimd::simd<float, 16> pf = esimd::exp2((sr - m_new) * kLog2E);
                pf.merge(0.0f, sr <= -1e29f);
                esimd::simd<bf16, 16> pb = esimd::convert<bf16>(pf);
                const float psum = esimd::reduce<float>(esimd::convert<float>(pb), std::plus<>{});
                l_cur[m] = l_cur[m] * alpha + psum;
                m_cur[m] = m_new;
                if (alpha != 1.0f) {
                  O0.select<16, 1>(m * 16) *= alpha;
                  O1.select<16, 1>(m * 16) *= alpha;
                  O2.select<16, 1>(m * 16) *= alpha;
                  O3.select<16, 1>(m * 16) *= alpha;
                  O4.select<16, 1>(m * 16) *= alpha;
                  O5.select<16, 1>(m * 16) *= alpha;
                  O6.select<16, 1>(m * 16) *= alpha;
                  O7.select<16, 1>(m * 16) *= alpha;
                }
                P_b.select<16, 1>(m * 16) = pb;
              } else {
                P_b.select<16, 1>(m * 16) = bf16(0.0f);
              }
            }

            // 3. O [8, 128] += P [8, 16] @ V [16, 128] via 8 xmx::dpas<8,8> (1 slm_block_load each!)
            O0 = xmx::dpas<8, 8, float, float, bf16, bf16>(O0, esimd::slm_block_load<bf16, 256>(kOffVVnni + 0 * 512u), P_b);
            O1 = xmx::dpas<8, 8, float, float, bf16, bf16>(O1, esimd::slm_block_load<bf16, 256>(kOffVVnni + 1 * 512u), P_b);
            O2 = xmx::dpas<8, 8, float, float, bf16, bf16>(O2, esimd::slm_block_load<bf16, 256>(kOffVVnni + 2 * 512u), P_b);
            O3 = xmx::dpas<8, 8, float, float, bf16, bf16>(O3, esimd::slm_block_load<bf16, 256>(kOffVVnni + 3 * 512u), P_b);
            O4 = xmx::dpas<8, 8, float, float, bf16, bf16>(O4, esimd::slm_block_load<bf16, 256>(kOffVVnni + 4 * 512u), P_b);
            O5 = xmx::dpas<8, 8, float, float, bf16, bf16>(O5, esimd::slm_block_load<bf16, 256>(kOffVVnni + 5 * 512u), P_b);
            O6 = xmx::dpas<8, 8, float, float, bf16, bf16>(O6, esimd::slm_block_load<bf16, 256>(kOffVVnni + 6 * 512u), P_b);
            O7 = xmx::dpas<8, 8, float, float, bf16, bf16>(O7, esimd::slm_block_load<bf16, 256>(kOffVVnni + 7 * 512u), P_b);

            esimd::barrier();
          }

          if (!valid_qblk) return;

          // Final normalize + sink gate + attention gate + store
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            const int rm = r0 + m;
            if (rm >= rows) break;
            const bool has_mass = (l_cur[m] > 0.0f);
            const float inv_l = has_mass ? (1.0f / l_cur[m]) : 0.0f;
            const float sv = sink[static_cast<size_t>(rm) * heads + hd];
            const float s_gate = has_mass ? (1.0f / (1.0f + esimd::exp(-(m_cur[m] + esimd::log(l_cur[m]) - sv)))) : 0.0f;
            const float sc = inv_l * s_gate;
            const size_t goff = static_cast<size_t>(rm) * gst + gate_col_off + static_cast<size_t>(hd) * 128;
            const size_t ooff = (static_cast<size_t>(rm) * heads + hd) * 128;
            auto store16 = [&](int idx, const esimd::simd<float, 16> &ov) SYCL_ESIMD_FUNCTION {
              esimd::simd<float, 16> gv = esimd::block_load<float, 16>(gate + goff + idx * 16);
              esimd::simd<float, 16> sg = 1.0f / (1.0f + esimd::exp(-gv));
              esimd::block_store<bf16, 16>(out + ooff + idx * 16, esimd::convert<bf16>(ov * sc * sg));
            };
            store16(0, O0.select<16, 1>(m * 16));
            store16(1, O1.select<16, 1>(m * 16));
            store16(2, O2.select<16, 1>(m * 16));
            store16(3, O3.select<16, 1>(m * 16));
            store16(4, O4.select<16, 1>(m * 16));
            store16(5, O5.select<16, 1>(m * 16));
            store16(6, O6.select<16, 1>(m * 16));
            store16(7, O7.select<16, 1>(m * 16));
          }
        });
  });
}

inline float sigmoid_f32(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

inline void sg_wht64_8(sycl::sub_group sg, float v[8], int sub_lane) {
  for (int i = 0; i < 8; i += 2) {
    const float a = v[i], b = v[i + 1];
    v[i] = a + b;
    v[i + 1] = a - b;
  }
  for (int i = 0; i < 8; i += 4) {
    for (int j = 0; j < 2; ++j) {
      const float a = v[i + j], b = v[i + j + 2];
      v[i + j] = a + b;
      v[i + j + 2] = a - b;
    }
  }
  for (int j = 0; j < 4; ++j) {
    const float a = v[j], b = v[j + 4];
    v[j] = a + b;
    v[j + 4] = a - b;
  }
  for (uint32_t mask : {1u, 2u, 4u}) {
    const bool upper = (sub_lane & static_cast<int>(mask)) != 0;
    for (int j = 0; j < 8; ++j) {
      const float peer = sycl::permute_group_by_xor(sg, v[j], mask);
      v[j] = upper ? (peer - v[j]) : (v[j] + peer);
    }
  }
  for (int j = 0; j < 8; ++j) v[j] *= 0.125f;
}

}  // namespace

sycl::event k_kv_write(sycl::queue &q, const bf16 *k_in, const bf16 *v_in,
                       void *k_q, sycl::half *k_s, void *v_q, sycl::half *v_s,
                       int rows, int kv_heads, int head_dim, int pos0_val, int cap, bool is_local, KvMode kv_mode,
                       const int32_t *pos0_dev) {
  (void)head_dim;
  const int total = rows * kv_heads;
  constexpr int kSgPerWg = 8;
  constexpr int kWgThreads = kSgPerWg * 16;
  const int num_wgs = (total + kSgPerWg - 1) / kSgPerWg;

  if (kv_mode == KvMode::int8) {
    int8_t *kq = static_cast<int8_t *>(k_q);
    int8_t *vq = static_cast<int8_t *>(v_q);
    return q.submit([&](sycl::handler &h) {
      h.parallel_for(
          sycl::nd_range<1>(static_cast<size_t>(num_wgs) * kWgThreads, kWgThreads),
          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int g = static_cast<int>(it.get_group(0)) * kSgPerWg + static_cast<int>(sg.get_group_linear_id());
            if (g >= total) return;
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int t = g / kv_heads;
            const int kh = g % kv_heads;
            const size_t src_off = (static_cast<size_t>(t) * kv_heads + kh) * 128 + lane * 8;

            float kv[8], vv[8];
            float mk = 0.0f, mv = 0.0f;
            for (int j = 0; j < 8; ++j) {
              kv[j] = static_cast<float>(k_in[src_off + j]);
              vv[j] = static_cast<float>(v_in[src_off + j]);
              mk = sycl::fmax(mk, sycl::fabs(kv[j]));
              mv = sycl::fmax(mv, sycl::fabs(vv[j]));
            }
            mk = sycl::reduce_over_group(sg, mk, sycl::maximum<float>());
            mv = sycl::reduce_over_group(sg, mv, sycl::maximum<float>());

            const int pos = (pos0_dev ? pos0_dev[0] : pos0_val) + t;
            const int slot = is_local ? (pos % cap) : pos;
            const size_t sc_idx = static_cast<size_t>(slot) * kv_heads + kh;
            const sycl::half sk_h = static_cast<sycl::half>(mk / 127.0f);
            const sycl::half sv_h = static_cast<sycl::half>(mv / 127.0f);
            if (lane == 0) {
              k_s[sc_idx] = sk_h;
              v_s[sc_idx] = sv_h;
            }
            const float inv_k = (static_cast<float>(sk_h) > 0.0f) ? (1.0f / static_cast<float>(sk_h)) : 0.0f;
            const float inv_v = (static_cast<float>(sv_h) > 0.0f) ? (1.0f / static_cast<float>(sv_h)) : 0.0f;
            const size_t dst_off = sc_idx * 128 + lane * 8;
            for (int j = 0; j < 8; ++j) {
              kq[dst_off + j] = static_cast<int8_t>(sycl::clamp(static_cast<int>(sycl::rint(kv[j] * inv_k)), -127, 127));
              vq[dst_off + j] = static_cast<int8_t>(sycl::clamp(static_cast<int>(sycl::rint(vv[j] * inv_v)), -127, 127));
            }
          });
    });
  } else {
    uint8_t *kq = static_cast<uint8_t *>(k_q);
    uint8_t *vq = static_cast<uint8_t *>(v_q);
    return q.submit([&](sycl::handler &h) {
      h.parallel_for(
          sycl::nd_range<1>(static_cast<size_t>(num_wgs) * kWgThreads, kWgThreads),
          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int g = static_cast<int>(it.get_group(0)) * kSgPerWg + static_cast<int>(sg.get_group_linear_id());
            if (g >= total) return;
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int grp = lane >> 3;
            const int sub_lane = lane & 7;
            const int t = g / kv_heads;
            const int kh = g % kv_heads;
            const size_t src_off = (static_cast<size_t>(t) * kv_heads + kh) * 128 + lane * 8;

            float kv[8], vv[8];
            for (int j = 0; j < 8; ++j) {
              kv[j] = static_cast<float>(k_in[src_off + j]);
              vv[j] = static_cast<float>(v_in[src_off + j]);
            }
            sg_wht64_8(sg, kv, sub_lane);

            float mk = 0.0f, mv = 0.0f;
            for (int j = 0; j < 8; ++j) {
              mk = sycl::fmax(mk, sycl::fabs(kv[j]));
              mv = sycl::fmax(mv, sycl::fabs(vv[j]));
            }
            for (uint32_t mask : {1u, 2u, 4u}) {
              mk = sycl::fmax(mk, sycl::permute_group_by_xor(sg, mk, mask));
              mv = sycl::fmax(mv, sycl::permute_group_by_xor(sg, mv, mask));
            }
            const int pos = (pos0_dev ? pos0_dev[0] : pos0_val) + t;
            const int slot = is_local ? (pos % cap) : pos;
            const size_t head_idx = static_cast<size_t>(slot) * kv_heads + kh;
            const sycl::half sk_h = static_cast<sycl::half>(mk / 7.0f);
            const sycl::half sv_h = static_cast<sycl::half>(mv / 7.0f);
            if (sub_lane == 0) {
              k_s[head_idx * 2 + grp] = sk_h;
              v_s[head_idx * 2 + grp] = sv_h;
            }
            const float inv_k = (static_cast<float>(sk_h) > 0.0f) ? (1.0f / static_cast<float>(sk_h)) : 0.0f;
            const float inv_v = (static_cast<float>(sv_h) > 0.0f) ? (1.0f / static_cast<float>(sv_h)) : 0.0f;
            const size_t dst_off = head_idx * 64 + lane * 4;
            for (int j = 0; j < 4; ++j) {
              const int k0 = sycl::clamp(static_cast<int>(sycl::rint(kv[2 * j] * inv_k)), -7, 7) + 8;
              const int k1 = sycl::clamp(static_cast<int>(sycl::rint(kv[2 * j + 1] * inv_k)), -7, 7) + 8;
              const int v0 = sycl::clamp(static_cast<int>(sycl::rint(vv[2 * j] * inv_v)), -7, 7) + 8;
              const int v1 = sycl::clamp(static_cast<int>(sycl::rint(vv[2 * j + 1] * inv_v)), -7, 7) + 8;
              kq[dst_off + j] = static_cast<uint8_t>((k0 & 0xF) | ((k1 & 0xF) << 4));
              vq[dst_off + j] = static_cast<uint8_t>((v0 & 0xF) | ((v1 & 0xF) << 4));
            }
          });
    });
  }
}

sycl::event k_inkling_attention(sycl::queue &q, const bf16 *q_in, const bf16 *rel_logits,
                                const float *gate, const float *sink,
                                const void *k_q, const sycl::half *k_s,
                                const void *v_q, const sycl::half *v_s,
                                const int32_t *parent_dev,
                                bf16 *out, float *split_buf, int max_splits,
                                int rows, int heads, int kv_heads, int head_dim, int rel_extent,
                                int pos0_val, int cap, bool is_local, KvMode kv_mode,
                                const int32_t *pos0_dev, int gate_stride, int gate_col_off, int force_nsplit, const QsaPlan *qsa) {
  (void)head_dim;
  const int gqa = heads / kv_heads;  // 3 for Inkling-2-Mini (24 / 8 = 3)
  const float sm_scale = 1.0f / std::sqrt(128.0f);
  const int max_kv_len = is_local ? std::min(pos0_val + rows, cap) : (pos0_val + rows);
  const int gst = (gate_stride > 0) ? gate_stride : (heads * 128);
  const bool is_i4 = (kv_mode == KvMode::int4);
  const int8_t *kq8 = static_cast<const int8_t *>(k_q);
  const int8_t *vq8 = static_cast<const int8_t *>(v_q);
  const uint8_t *kq4 = static_cast<const uint8_t *>(k_q);
  const uint8_t *vq4 = static_cast<const uint8_t *>(v_q);

  // FAST PATH 1: Single-Pass GQA-3 SLM-Reduced Split-K for Decode/Verify!
  // Eliminates Stage-2 kernel launch & split_buf DRAM round-trip, AND shares each K/V load across all 3 GQA heads!
  // Uses kSp=8 for kv_len<=256, and kSp=16 for rows>=4 && kv_len<=1024 (bit-identical split math to Path 3 nsplit=16!).
  auto launch_fp1 = [&](auto kSp_tag) -> sycl::event {
    constexpr int kSp = decltype(kSp_tag)::value;
    const int total_rkh = rows * kv_heads;
    return q.submit([&](sycl::handler &h) {
      sycl::local_accessor<float, 1> sm_o(sycl::range<1>(kSp * 3 * 128), h);
      sycl::local_accessor<float, 1> sm_m(sycl::range<1>(kSp * 3), h);
      sycl::local_accessor<float, 1> sm_l(sycl::range<1>(kSp * 3), h);
      h.parallel_for(
          sycl::nd_range<1>(static_cast<size_t>(total_rkh) * (kSp * 16), kSp * 16),
          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int rkh = static_cast<int>(it.get_group(0));
            const int sp = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int grp = lane >> 3;
            const int sub_lane = lane & 7;
            const int r = rkh / kv_heads;
            const int kh = rkh % kv_heads;
            const int hd0 = kh * 3;
            const int pos0 = pos0_dev ? pos0_dev[0] : pos0_val;

            uint32_t anc_mask = 0u;
            if (parent_dev) {
              int cur = r;
              for (int step = 0; cur >= 0 && cur < 32 && step < 32; ++step) {
                const uint32_t bit = 1u << cur;
                if (anc_mask & bit) break;
                anc_mask |= bit;
                cur = parent_dev[cur];
              }
            }

            float qv[3][8];
            const bf16 *rel_r[3];
#pragma unroll
            for (int g = 0; g < 3; ++g) {
              const size_t qoff = (static_cast<size_t>(r) * heads + hd0 + g) * 128 + lane * 8;
#pragma unroll
              for (int j = 0; j < 8; ++j) qv[g][j] = static_cast<float>(q_in[qoff + j]) * sm_scale;
              if (is_i4) sg_wht64_8(sg, qv[g], sub_lane);
              rel_r[g] = rel_logits + (static_cast<size_t>(r) * heads + hd0 + g) * rel_extent;
            }

            const int q_pos = parent_dev ? (pos0 + static_cast<int>(sycl::popcount(anc_mask)) - 1) : (pos0 + r);
            const int k_beg = is_local ? sycl::max(0, q_pos - (cap - 1)) : 0;
            const int k_span = (pos0 + r + 1) - k_beg;
            const int k0 = k_beg + (k_span * sp) / kSp;
            const int k1 = k_beg + (k_span * (sp + 1)) / kSp;

            float m_cur[3] = {-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
            float l_cur[3] = {0.0f, 0.0f, 0.0f};
            float acc[3][8] = {};

            for (int kp = k0; kp < k1; ++kp) {
              int dist = q_pos - kp;
              if (parent_dev && kp >= pos0) {
                const int kr = kp - pos0;
                if (((anc_mask >> kr) & 1u) == 0u) continue;
                uint32_t above = anc_mask & (~((1u << (kr + 1)) - 1u));
                dist = static_cast<int>(sycl::popcount(above));
              }
              if (is_local && dist >= cap) continue;
              const int slot = is_local ? (kp % cap) : kp;
              const size_t hidx = static_cast<size_t>(slot) * kv_heads + kh;

              float kf[8], vf[8];
              if (!is_i4) {
                const float ks = static_cast<float>(k_s[hidx]);
                const float vs = static_cast<float>(v_s[hidx]);
                uint64_t kw64 = 0, vw64 = 0;
                std::memcpy(&kw64, kq8 + hidx * 128 + lane * 8, 8);
                std::memcpy(&vw64, vq8 + hidx * 128 + lane * 8, 8);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                  kf[j] = static_cast<float>(static_cast<int8_t>((kw64 >> (j * 8)) & 0xFFu)) * ks;
                  vf[j] = static_cast<float>(static_cast<int8_t>((vw64 >> (j * 8)) & 0xFFu)) * vs;
                }
              } else {
                const float ks = static_cast<float>(k_s[hidx * 2 + grp]);
                const float vs = static_cast<float>(v_s[hidx * 2 + grp]);
                uint32_t kw32 = 0, vw32 = 0;
                std::memcpy(&kw32, kq4 + hidx * 64 + lane * 4, 4);
                std::memcpy(&vw32, vq4 + hidx * 64 + lane * 4, 4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                  const uint32_t bk = (kw32 >> (j * 8)) & 0xFFu;
                  const uint32_t bv = (vw32 >> (j * 8)) & 0xFFu;
                  kf[2 * j] = static_cast<float>(static_cast<int>(bk & 0xFu) - 8) * ks;
                  kf[2 * j + 1] = static_cast<float>(static_cast<int>(bk >> 4) - 8) * ks;
                  vf[2 * j] = static_cast<float>(static_cast<int>(bv & 0xFu) - 8) * vs;
                  vf[2 * j + 1] = static_cast<float>(static_cast<int>(bv >> 4) - 8) * vs;
                }
              }

              constexpr float kLog2E = 1.4426950408889634f;
#pragma unroll
              for (int g = 0; g < 3; ++g) {
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) dot += qv[g][j] * kf[j];
                float score = sycl::reduce_over_group(sg, dot, std::plus<float>());
                if (dist >= 0 && dist < rel_extent) score += static_cast<float>(rel_r[g][dist]);
                const float m_new = sycl::fmax(m_cur[g], score);
                const float alpha = (m_cur[g] > -1e29f) ? sycl::exp2((m_cur[g] - m_new) * kLog2E) : 0.0f;
                const float p = sycl::exp2((score - m_new) * kLog2E);
                l_cur[g] = l_cur[g] * alpha + p;
                m_cur[g] = m_new;
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[g][j] = acc[g][j] * alpha + p * vf[j];
              }
            }

#pragma unroll
            for (int g = 0; g < 3; ++g) {
              const int base = (sp * 3 + g) * 128 + lane * 8;
#pragma unroll
              for (int j = 0; j < 8; ++j) sm_o[base + j] = acc[g][j];
              if (lane == 0) {
                sm_m[sp * 3 + g] = m_cur[g];
                sm_l[sp * 3 + g] = l_cur[g];
              }
            }
            sycl::group_barrier(it.get_group());

            // Subgroups 0, 1, 2 merge the 8 splits for GQA heads 0, 1, 2 in parallel!
            if (sp < 3) {
              const int g = sp;
              float m_all = -std::numeric_limits<float>::infinity();
#pragma unroll
              for (int s = 0; s < kSp; ++s) m_all = sycl::fmax(m_all, sm_m[s * 3 + g]);
              float l_all = 0.0f;
              float o_all[8] = {};
#pragma unroll
              for (int s = 0; s < kSp; ++s) {
                const float ls = sm_l[s * 3 + g];
                if (ls > 0.0f) {
                  constexpr float kLog2E = 1.4426950408889634f;
                  const float w = sycl::exp2((sm_m[s * 3 + g] - m_all) * kLog2E);
                  l_all += ls * w;
                  const int base = (s * 3 + g) * 128 + lane * 8;
#pragma unroll
                  for (int j = 0; j < 8; ++j) o_all[j] += sm_o[base + j] * w;
                }
              }
              const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
              const float lse = (l_all > 0.0f) ? (m_all + sycl::log(l_all)) : -1e30f;
              const int hd = hd0 + g;
              const float s_gate = sigmoid_f32(lse - sink[static_cast<size_t>(r) * heads + hd]);
              const size_t qoff = (static_cast<size_t>(r) * heads + hd) * 128 + lane * 8;
              const size_t goff = static_cast<size_t>(r) * gst + gate_col_off + static_cast<size_t>(hd) * 128 + lane * 8;
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                out[qoff + j] = bf16((o_all[j] * inv_l) * sigmoid_f32(gate[goff + j]) * s_gate);
              }
            }
          });
    });
  };
  const bool use_qsa = (!is_local && qsa && qsa->blocks && qsa->counts && qsa->pitch > 0);
  if (!use_qsa && rows >= 4 && rows <= 16 && gqa == 3 && max_kv_len <= 1024 && (force_nsplit <= 0 || force_nsplit == 16)) {
    return launch_fp1(std::integral_constant<int, 16>{});
  }

  // FAST PATH 2A: ESIMD XMX dpas<8,8> Tiled FlashAttention (rows >= 32, !parent_dev, gqa == 3):
  // 16x-48x less global KV bandwidth & full XMX BF16 tensor cores -> 10x-30x faster 32K..1M prefill!
  static const bool use_xmx_pf = []() {
    const char *v = std::getenv("XEN_INKLING2_ATTN_XMX");
    return !v || std::atoi(v) != 0;
  }();
  if (!use_qsa && use_xmx_pf && rows >= 32 && !parent_dev && gqa == 3 && head_dim == 128) {
    if (is_i4) {
      return is_local
          ? launch_inkling_attn_prefill_xmx<true, true>(q, q_in, rel_logits, gate, sink, k_q, k_s, v_q, v_s, out,
                                                        rows, heads, kv_heads, rel_extent, pos0_val, cap, pos0_dev, gst, gate_col_off)
          : launch_inkling_attn_prefill_xmx<true, false>(q, q_in, rel_logits, gate, sink, k_q, k_s, v_q, v_s, out,
                                                         rows, heads, kv_heads, rel_extent, pos0_val, cap, pos0_dev, gst, gate_col_off);
    } else {
      return is_local
          ? launch_inkling_attn_prefill_xmx<false, true>(q, q_in, rel_logits, gate, sink, k_q, k_s, v_q, v_s, out,
                                                         rows, heads, kv_heads, rel_extent, pos0_val, cap, pos0_dev, gst, gate_col_off)
          : launch_inkling_attn_prefill_xmx<false, false>(q, q_in, rel_logits, gate, sink, k_q, k_s, v_q, v_s, out,
                                                          rows, heads, kv_heads, rel_extent, pos0_val, cap, pos0_dev, gst, gate_col_off);
    }
  }

  // FAST PATH 2B: Scalar Prefill GQA-3 fallback (rows 17..31 or XEN_INKLING2_ATTN_XMX=0)
  if (!use_qsa && rows > 16 && gqa == 3) {
    const int total_rkh = rows * kv_heads;
    constexpr int kSgPerWg = 8;
    constexpr int kWgThreads = kSgPerWg * 16;
    const int num_wgs = (total_rkh + kSgPerWg - 1) / kSgPerWg;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for(
          sycl::nd_range<1>(static_cast<size_t>(num_wgs) * kWgThreads, kWgThreads),
          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int rkh = static_cast<int>(it.get_group(0)) * kSgPerWg + static_cast<int>(sg.get_group_linear_id());
            if (rkh >= total_rkh) return;
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int grp = lane >> 3;
            const int sub_lane = lane & 7;
            const int r = rkh / kv_heads;
            const int kh = rkh % kv_heads;
            const int hd0 = kh * 3;
            const int pos0 = pos0_dev ? pos0_dev[0] : pos0_val;

            float qv[3][8];
            const bf16 *rel_r[3];
#pragma unroll
            for (int g = 0; g < 3; ++g) {
              const size_t qoff = (static_cast<size_t>(r) * heads + hd0 + g) * 128 + lane * 8;
#pragma unroll
              for (int j = 0; j < 8; ++j) qv[g][j] = static_cast<float>(q_in[qoff + j]) * sm_scale;
              if (is_i4) sg_wht64_8(sg, qv[g], sub_lane);
              rel_r[g] = rel_logits + (static_cast<size_t>(r) * heads + hd0 + g) * rel_extent;
            }

            const int q_pos = pos0 + r;
            const int k_start = is_local ? sycl::max(0, q_pos - (cap - 1)) : 0;
            const int k_end = q_pos;

            float m_cur[3] = {-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
            float l_cur[3] = {0.0f, 0.0f, 0.0f};
            float acc[3][8] = {};

            for (int kp = k_start; kp <= k_end; ++kp) {
              const int dist = q_pos - kp;
              const int slot = is_local ? (kp % cap) : kp;
              const size_t hidx = static_cast<size_t>(slot) * kv_heads + kh;

              float kf[8], vf[8];
              if (!is_i4) {
                const float ks = static_cast<float>(k_s[hidx]);
                const float vs = static_cast<float>(v_s[hidx]);
                const int8_t *kp_p = kq8 + hidx * 128 + lane * 8;
                const int8_t *vp_p = vq8 + hidx * 128 + lane * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                  kf[j] = static_cast<float>(kp_p[j]) * ks;
                  vf[j] = static_cast<float>(vp_p[j]) * vs;
                }
              } else {
                const float ks = static_cast<float>(k_s[hidx * 2 + grp]);
                const float vs = static_cast<float>(v_s[hidx * 2 + grp]);
                const uint8_t *kp_p = kq4 + hidx * 64 + lane * 4;
                const uint8_t *vp_p = vq4 + hidx * 64 + lane * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                  const uint8_t bk = kp_p[j];
                  const uint8_t bv = vp_p[j];
                  kf[2 * j] = static_cast<float>(static_cast<int>(bk & 0xFu) - 8) * ks;
                  kf[2 * j + 1] = static_cast<float>(static_cast<int>(bk >> 4) - 8) * ks;
                  vf[2 * j] = static_cast<float>(static_cast<int>(bv & 0xFu) - 8) * vs;
                  vf[2 * j + 1] = static_cast<float>(static_cast<int>(bv >> 4) - 8) * vs;
                }
              }

#pragma unroll
              for (int g = 0; g < 3; ++g) {
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) dot += qv[g][j] * kf[j];
                float score = sycl::reduce_over_group(sg, dot, std::plus<float>());
                if (dist >= 0 && dist < rel_extent) score += static_cast<float>(rel_r[g][dist]);
                const float m_new = sycl::fmax(m_cur[g], score);
                const float alpha = (m_cur[g] > -1e29f) ? sycl::exp(m_cur[g] - m_new) : 0.0f;
                const float p = sycl::exp(score - m_new);
                l_cur[g] = l_cur[g] * alpha + p;
                m_cur[g] = m_new;
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[g][j] = acc[g][j] * alpha + p * vf[j];
              }
            }

#pragma unroll
            for (int g = 0; g < 3; ++g) {
              const float inv_l = (l_cur[g] > 0.0f) ? (1.0f / l_cur[g]) : 0.0f;
              const float lse = (l_cur[g] > 0.0f) ? (m_cur[g] + sycl::log(l_cur[g])) : -1e30f;
              const int hd = hd0 + g;
              const float s_gate = sigmoid_f32(lse - sink[static_cast<size_t>(r) * heads + hd]);
              const size_t qoff = (static_cast<size_t>(r) * heads + hd) * 128 + lane * 8;
              const size_t goff = static_cast<size_t>(r) * gst + gate_col_off + static_cast<size_t>(hd) * 128 + lane * 8;
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                out[qoff + j] = bf16((acc[g][j] * inv_l) * sigmoid_f32(gate[goff + j]) * s_gate);
              }
            }
          });
    });
  }

  // PATH 3: Deep-Context GQA-3 Shared Split-K (256 .. 1M context on local & global visits!)
  // Shares every K/V load across all 3 GQA heads (3x less KV DRAM bandwidth!) with 64-bit/32-bit loads + exp2.
  const int total_rh = rows * heads;
  int nsplit = (force_nsplit > 0 && split_buf != nullptr)
                   ? std::min(max_splits, force_nsplit)
                   : std::min(max_splits, std::max(1, (max_kv_len + 63) / 64));
  const int stride = 128 + 2;
  const QsaPlan qsa_val = use_qsa ? *qsa : QsaPlan{};
  if (gqa == 3) {
    const int sg_per_wg = (rows <= 3) ? 2 : 4;
    const int kWgThreads = sg_per_wg * 16;
    const int kSgPerWg = sg_per_wg;
    const int total_rkhs = rows * kv_heads * nsplit;
    const int num_wgs = (total_rkhs + kSgPerWg - 1) / kSgPerWg;
    q.submit([&](sycl::handler &h) {
      h.parallel_for(
          sycl::nd_range<1>(static_cast<size_t>(num_wgs) * kWgThreads, kWgThreads),
          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int rkhs = static_cast<int>(it.get_group(0)) * kSgPerWg + static_cast<int>(sg.get_group_linear_id());
            if (rkhs >= total_rkhs) return;
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int grp = lane >> 3;
            const int sub_lane = lane & 7;
            const int sp = rkhs % nsplit;
            const int rkh = rkhs / nsplit;
            const int r = rkh / kv_heads;
            const int kh = rkh % kv_heads;
            const int hd0 = kh * 3;
            const int pos0 = pos0_dev ? pos0_dev[0] : pos0_val;

            uint32_t anc_mask = 0u;
            if (parent_dev) {
              int cur = r;
              for (int step = 0; cur >= 0 && cur < 32 && step < 32; ++step) {
                const uint32_t bit = 1u << cur;
                if (anc_mask & bit) break;
                anc_mask |= bit;
                cur = parent_dev[cur];
              }
            }

            float qv[3][8];
            const bf16 *rel_r[3];
#pragma unroll
            for (int g = 0; g < 3; ++g) {
              const size_t qoff = (static_cast<size_t>(r) * heads + hd0 + g) * 128 + lane * 8;
#pragma unroll
              for (int j = 0; j < 8; ++j) qv[g][j] = static_cast<float>(q_in[qoff + j]) * sm_scale;
              if (is_i4) sg_wht64_8(sg, qv[g], sub_lane);
              rel_r[g] = rel_logits + (static_cast<size_t>(r) * heads + hd0 + g) * rel_extent;
            }

            const int q_pos = parent_dev ? (pos0 + static_cast<int>(sycl::popcount(anc_mask)) - 1) : (pos0 + r);
            const int k_beg = is_local ? sycl::max(0, q_pos - (cap - 1)) : 0;
            const int sel_cnt = (use_qsa && qsa_val.counts) ? qsa_val.counts[r] : -1;
            const bool sparse = (sel_cnt >= 0);
            const int seam_base = (pos0 / 4) * 4;
            const int seam_len = (pos0 + r + 1) - seam_base;
            const int tot_toks = sparse ? (sel_cnt * 4 + seam_len) : ((pos0 + r + 1) - k_beg);
            const int i0 = (tot_toks * sp) / nsplit;
            const int i1 = (tot_toks * (sp + 1)) / nsplit;

            float m_cur[3] = {-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                              -std::numeric_limits<float>::infinity()};
            float l_cur[3] = {0.0f, 0.0f, 0.0f};
            float acc[3][8] = {};
            constexpr float kLog2E = 1.4426950408889634f;

            for (int idx = i0; idx < i1; ++idx) {
              const int kp = sparse
                  ? ((idx < sel_cnt * 4)
                         ? (qsa_val.blocks[static_cast<size_t>(r) * qsa_val.pitch + (idx >> 2)] * 4 + (idx & 3))
                         : (seam_base + (idx - sel_cnt * 4)))
                  : (k_beg + idx);
              if (sparse && (kp < 0 || kp > pos0 + r)) continue;
              int dist = q_pos - kp;
              if (parent_dev && kp >= pos0) {
                const int kr = kp - pos0;
                if (((anc_mask >> kr) & 1u) == 0u) continue;
                uint32_t above = anc_mask & (~((1u << (kr + 1)) - 1u));
                dist = static_cast<int>(sycl::popcount(above));
              }
              if (is_local && dist >= cap) continue;
              const int slot = is_local ? (kp % cap) : kp;
              const size_t hidx = static_cast<size_t>(slot) * kv_heads + kh;

              float kf[8], vf[8];
              if (!is_i4) {
                const float ks = static_cast<float>(k_s[hidx]);
                const float vs = static_cast<float>(v_s[hidx]);
                uint64_t kw64 = 0, vw64 = 0;
                std::memcpy(&kw64, kq8 + hidx * 128 + lane * 8, 8);
                std::memcpy(&vw64, vq8 + hidx * 128 + lane * 8, 8);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                  kf[j] = static_cast<float>(static_cast<int8_t>((kw64 >> (j * 8)) & 0xFFu)) * ks;
                  vf[j] = static_cast<float>(static_cast<int8_t>((vw64 >> (j * 8)) & 0xFFu)) * vs;
                }
              } else {
                const float ks = static_cast<float>(k_s[hidx * 2 + grp]);
                const float vs = static_cast<float>(v_s[hidx * 2 + grp]);
                uint32_t kw32 = 0, vw32 = 0;
                std::memcpy(&kw32, kq4 + hidx * 64 + lane * 4, 4);
                std::memcpy(&vw32, vq4 + hidx * 64 + lane * 4, 4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                  const uint32_t bk = (kw32 >> (j * 8)) & 0xFFu;
                  const uint32_t bv = (vw32 >> (j * 8)) & 0xFFu;
                  kf[2 * j] = static_cast<float>(static_cast<int>(bk & 0xFu) - 8) * ks;
                  kf[2 * j + 1] = static_cast<float>(static_cast<int>(bk >> 4) - 8) * ks;
                  vf[2 * j] = static_cast<float>(static_cast<int>(bv & 0xFu) - 8) * vs;
                  vf[2 * j + 1] = static_cast<float>(static_cast<int>(bv >> 4) - 8) * vs;
                }
              }

#pragma unroll
              for (int g = 0; g < 3; ++g) {
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) dot += qv[g][j] * kf[j];
                float score = sycl::reduce_over_group(sg, dot, std::plus<float>());
                if (dist >= 0 && dist < rel_extent) score += static_cast<float>(rel_r[g][dist]);
                const float m_new = sycl::fmax(m_cur[g], score);
                const float alpha = (m_cur[g] > -1e29f) ? sycl::exp2((m_cur[g] - m_new) * kLog2E) : 0.0f;
                const float p = sycl::exp2((score - m_new) * kLog2E);
                l_cur[g] = l_cur[g] * alpha + p;
                m_cur[g] = m_new;
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[g][j] = acc[g][j] * alpha + p * vf[j];
              }
            }

#pragma unroll
            for (int g = 0; g < 3; ++g) {
              const size_t rhs = (static_cast<size_t>(r) * heads + hd0 + g) * nsplit + sp;
              float *dst = split_buf + rhs * stride;
#pragma unroll
              for (int j = 0; j < 8; ++j) dst[lane * 8 + j] = acc[g][j];
              if (lane == 0) {
                dst[128] = m_cur[g];
                dst[129] = l_cur[g];
              }
            }
          });
    });
  } else {
    constexpr int kSgPerWg = 8;
    constexpr int kWgThreads = kSgPerWg * 16;
    const int total_rhs = total_rh * nsplit;
    const int num_wgs = (total_rhs + kSgPerWg - 1) / kSgPerWg;
    q.submit([&](sycl::handler &h) {
      h.parallel_for(
          sycl::nd_range<1>(static_cast<size_t>(num_wgs) * kWgThreads, kWgThreads),
          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int rhs = static_cast<int>(it.get_group(0)) * kSgPerWg + static_cast<int>(sg.get_group_linear_id());
            if (rhs >= total_rhs) return;
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int grp = lane >> 3;
            const int sub_lane = lane & 7;
            const int sp = rhs % nsplit;
            const int rh = rhs / nsplit;
            const int r = rh / heads;
            const int hd = rh % heads;
            const int kh = hd / gqa;
            const int pos0 = pos0_dev ? pos0_dev[0] : pos0_val;

            uint32_t anc_mask = 0u;
            if (parent_dev) {
              int cur = r;
              for (int step = 0; cur >= 0 && cur < 32 && step < 32; ++step) {
                const uint32_t bit = 1u << cur;
                if (anc_mask & bit) break;
                anc_mask |= bit;
                cur = parent_dev[cur];
              }
            }

            const size_t qoff = (static_cast<size_t>(r) * heads + hd) * 128 + lane * 8;
            float qv[8];
            for (int j = 0; j < 8; ++j) qv[j] = static_cast<float>(q_in[qoff + j]) * sm_scale;
            if (is_i4) sg_wht64_8(sg, qv, sub_lane);

            const bf16 *rel_row = rel_logits + (static_cast<size_t>(r) * heads + hd) * rel_extent;
            const int q_pos = parent_dev ? (pos0 + static_cast<int>(sycl::popcount(anc_mask)) - 1) : (pos0 + r);
            const int k_beg = is_local ? sycl::max(0, q_pos - (cap - 1)) : 0;
            const int k_span = (pos0 + r + 1) - k_beg;
            const int k0 = k_beg + (k_span * sp) / nsplit;
            const int k1 = k_beg + (k_span * (sp + 1)) / nsplit;

            float m_cur = -std::numeric_limits<float>::infinity();
            float l_cur = 0.0f;
            float acc[8] = {};

            for (int kp = k0; kp < k1; ++kp) {
              int dist = q_pos - kp;
              if (parent_dev && kp >= pos0) {
                const int kr = kp - pos0;
                if (((anc_mask >> kr) & 1u) == 0u) continue;
                uint32_t above = anc_mask & (~((1u << (kr + 1)) - 1u));
                dist = static_cast<int>(sycl::popcount(above));
              }
              if (is_local && dist >= cap) continue;
              const int slot = is_local ? (kp % cap) : kp;
              const size_t hidx = static_cast<size_t>(slot) * kv_heads + kh;

              float dot = 0.0f;
              if (!is_i4) {
                const float ks = static_cast<float>(k_s[hidx]);
                const int8_t *kp_ptr = kq8 + hidx * 128 + lane * 8;
                for (int j = 0; j < 8; ++j) dot += qv[j] * static_cast<float>(kp_ptr[j]);
                dot *= ks;
              } else {
                const float ks = static_cast<float>(k_s[hidx * 2 + grp]);
                const uint8_t *kp_ptr = kq4 + hidx * 64 + lane * 4;
                for (int j = 0; j < 4; ++j) {
                  const uint8_t b = kp_ptr[j];
                  dot += qv[2 * j] * static_cast<float>(static_cast<int>(b & 0xFu) - 8);
                  dot += qv[2 * j + 1] * static_cast<float>(static_cast<int>(b >> 4) - 8);
                }
                dot *= ks;
              }

              float score = sycl::reduce_over_group(sg, dot, std::plus<float>());
              if (dist >= 0 && dist < rel_extent) score += static_cast<float>(rel_row[dist]);

              const float m_new = sycl::fmax(m_cur, score);
              const float alpha = (m_cur > -1e29f) ? sycl::exp(m_cur - m_new) : 0.0f;
              const float p = sycl::exp(score - m_new);
              l_cur = l_cur * alpha + p;
              m_cur = m_new;

              if (!is_i4) {
                const float pv = p * static_cast<float>(v_s[hidx]);
                const int8_t *vp_ptr = vq8 + hidx * 128 + lane * 8;
                for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + pv * static_cast<float>(vp_ptr[j]);
              } else {
                const float pv = p * static_cast<float>(v_s[hidx * 2 + grp]);
                const uint8_t *vp_ptr = vq4 + hidx * 64 + lane * 4;
                for (int j = 0; j < 4; ++j) {
                  const uint8_t b = vp_ptr[j];
                  acc[2 * j] = acc[2 * j] * alpha + pv * static_cast<float>(static_cast<int>(b & 0xFu) - 8);
                  acc[2 * j + 1] = acc[2 * j + 1] * alpha + pv * static_cast<float>(static_cast<int>(b >> 4) - 8);
                }
              }
            }
            float *dst = split_buf + static_cast<size_t>(rhs) * stride;
            for (int j = 0; j < 8; ++j) dst[lane * 8 + j] = acc[j];
            if (lane == 0) { dst[128] = m_cur; dst[129] = l_cur; }
          });
    });
  }

  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(total_rh) * 128, 128), [=](sycl::nd_item<1> it) {
      const int rh = static_cast<int>(it.get_group(0));
      const int r = rh / heads;
      const int hd = rh % heads;
      const int d = static_cast<int>(it.get_local_id(0));
      const size_t base = static_cast<size_t>(rh) * nsplit;

      float m_all = -std::numeric_limits<float>::infinity();
      for (int sp = 0; sp < nsplit; ++sp) m_all = sycl::fmax(m_all, split_buf[(base + sp) * stride + 128]);
      float l_all = 0.0f, o_all = 0.0f;
      for (int sp = 0; sp < nsplit; ++sp) {
        const float *src = split_buf + (base + sp) * stride;
        const float ms = src[128], ls = src[129];
        if (ls > 0.0f) {
          constexpr float kLog2E = 1.4426950408889634f;
          const float w = sycl::exp2((ms - m_all) * kLog2E);
          l_all += ls * w;
          o_all += src[d] * w;
        }
      }
      const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
      const float o = o_all * inv_l;
      const float lse = (l_all > 0.0f) ? (m_all + sycl::log(l_all)) : -1e30f;
      const size_t qoff = (static_cast<size_t>(r) * heads + hd) * 128;
      const size_t goff = static_cast<size_t>(r) * gst + gate_col_off + static_cast<size_t>(hd) * 128;
      out[qoff + d] = bf16(o * sigmoid_f32(gate[goff + d]) * sigmoid_f32(lse - sink[static_cast<size_t>(r) * heads + hd]));
    });
  });
}

}  // namespace xenithium::arch::inkling2
