// Xenithium · fused Muse sublayer epilogue (ESIMD): see muse_pair_norm.hpp.
#include "xenithium/kernels/residual/muse_pair_norm.hpp"

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>

#include "comm/mailbox_esimd.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kGroupCols = 256;
constexpr int kChunk = 64;
constexpr int kChunksPerGroup = kGroupCols / kChunk;  // 4
constexpr int kI8Group = 32;
constexpr int kI8SubGroups = kGroupCols / kI8Group;   // 8
constexpr int kI8CodeWords = kGroupCols / 4;          // 64 uint32 words (256 B)
constexpr int kMaxGroups = 64;                        // up to n = 16384 (Muse D = 6656 => ng = 26)
constexpr uint32_t kSlmBankBytes = static_cast<uint32_t>(kMaxGroups * sizeof(float));  // 256 B per reduction bank
static_assert(kMaxGroups == 64 && kMaxGroups >= 32, "SLM reduction assumes 32..64 group slots");
static_assert(kI8SubGroups == 8 && (kI8SubGroups & 1) == 0, "packed bf16 scales need even subgroup count");
static_assert(kI8CodeWords + kI8SubGroups / 2 <= kGroupCols, "int8-g32 wire payload must fit inside one 256-word group slot");

// WIRE_MODE: 0 = TP1 (no wire), 1 = fp32 wire, 2 = bf16 wire, 3 = int8-g32 wire; QUAD = false (TP2) / true (TP4 WireQuad)
template <int WIRE_MODE, bool DO_QAT, bool WRITE_XN, bool QUAD>
class MusePairNormQatK;

inline esimd::simd<float, kGroupCols> i8_exchange_256(
    esimd::simd<float, kGroupCols> vals,
    uint32_t *peer_slot,
    uint32_t *slot,
    uint64_t wait_cycles,
    uint32_t *error,
    uint32_t spin_backoff) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, kI8CodeWords> mine_codes;
  esimd::simd<bf16, kI8SubGroups> mine_scales_b;
  esimd::simd<float, kGroupCols> own_q;
#pragma unroll
  for (int b = 0; b < kI8SubGroups; ++b) {
    const esimd::simd<float, kI8Group> v = vals.template select<kI8Group, 1>(b * kI8Group);
    const float amax = esimd::hmax<float>(esimd::abs(v));
    const bf16 sb = static_cast<bf16>(amax * (1.0f / 127.0f));
    const float sc_raw = static_cast<float>(sb);
    const bool is_nan = !(sc_raw == sc_raw);
    const bool is_zero = (!is_nan) && (sc_raw <= 1e-30f);
    const float sc = is_zero ? 1.0f : sc_raw;
    const float inv_s = (is_zero || is_nan) ? 0.0f : (1.0f / sc);
    esimd::simd<float, kI8Group> c(0.0f);
    if (!is_nan && !is_zero) {
      c = esimd::rnde<float, kI8Group>(v * inv_s);
      c = esimd::min<float, kI8Group>(esimd::max<float, kI8Group>(c, esimd::simd<float, kI8Group>(-127.0f)),
                                      esimd::simd<float, kI8Group>(127.0f));
    }
    own_q.template select<kI8Group, 1>(b * kI8Group) = c * sc;  // if is_nan: 0 * NaN = NaN propagates symmetrically
    esimd::simd<uint8_t, kI8Group> cb = esimd::convert<uint8_t>(esimd::convert<int32_t>(c) + 127);
    mine_codes.template select<kI8Group / 4, 1>(b * (kI8Group / 4)) = cb.template bit_cast_view<uint32_t>().read();
    mine_scales_b[b] = static_cast<bf16>(sc);
  }
  const esimd::simd<uint32_t, kI8SubGroups / 2> mine_sw = mail::pack_bf16<kI8SubGroups>(mine_scales_b);
  mail::mail_send<kI8CodeWords>(peer_slot, mine_codes, kPairMailEmpty, mail::kNanWord);
  mail::mail_send<kI8SubGroups / 2>(peer_slot + kI8CodeWords, mine_sw, kPairMailEmpty, mail::kNanPairWord);
  esimd::simd<uint32_t, kI8CodeWords> got_codes =
      mail::mail_take<kI8CodeWords>(slot, kPairMailEmpty, wait_cycles, error, mail::kNanWord, spin_backoff);
  const esimd::simd<uint32_t, kI8SubGroups / 2> got_sw =
      mail::mail_take<kI8SubGroups / 2>(slot + kI8CodeWords, kPairMailEmpty, wait_cycles, error, mail::kNanPairWord, spin_backoff);
  const esimd::simd<bf16, kI8SubGroups> peer_scales_b = mail::unpack_bf16<kI8SubGroups>(got_sw);
  esimd::simd<float, kGroupCols> sum_f;
#pragma unroll
  for (int b = 0; b < kI8SubGroups; ++b) {
    esimd::simd<uint32_t, kI8Group / 4> cw = got_codes.template select<kI8Group / 4, 1>(b * (kI8Group / 4));
    const esimd::simd<uint8_t, kI8Group> cb = cw.template bit_cast_view<uint8_t>().read();
    const esimd::simd<float, kI8Group> c = esimd::convert<float>(esimd::convert<int32_t>(cb) - 127);
    const float sc = static_cast<float>(peer_scales_b[b]);
    sum_f.template select<kI8Group, 1>(b * kI8Group) = esimd::simd<float, kI8Group>(own_q.template select<kI8Group, 1>(b * kI8Group)) + c * sc;
  }
  return sum_f;
}


// ---- lane-exchange helpers (quantise / dequantise one 256-column group; same arithmetic as i8_exchange_256) ----
inline void i8_quant_256(esimd::simd<float, kGroupCols> vals, esimd::simd<uint32_t, kI8CodeWords> &codes,
                         esimd::simd<uint32_t, kI8SubGroups / 2> &sw) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kI8SubGroups> scales_b;
#pragma unroll
  for (int b = 0; b < kI8SubGroups; ++b) {
    const esimd::simd<float, kI8Group> v = vals.template select<kI8Group, 1>(b * kI8Group);
    const float amax = esimd::hmax<float>(esimd::abs(v));
    const bf16 sb = static_cast<bf16>(amax * (1.0f / 127.0f));
    const float sc_raw = static_cast<float>(sb);
    const bool is_nan = !(sc_raw == sc_raw);
    const bool is_zero = (!is_nan) && (sc_raw <= 1e-30f);
    const float sc = is_zero ? 1.0f : sc_raw;
    const float inv_s = (is_zero || is_nan) ? 0.0f : (1.0f / sc);
    esimd::simd<float, kI8Group> c(0.0f);
    if (!is_nan && !is_zero) {
      c = esimd::rnde<float, kI8Group>(v * inv_s);
      c = esimd::min<float, kI8Group>(esimd::max<float, kI8Group>(c, esimd::simd<float, kI8Group>(-127.0f)),
                                      esimd::simd<float, kI8Group>(127.0f));
    }
    esimd::simd<uint8_t, kI8Group> cb = esimd::convert<uint8_t>(esimd::convert<int32_t>(c) + 127);
    codes.template select<kI8Group / 4, 1>(b * (kI8Group / 4)) = cb.template bit_cast_view<uint32_t>().read();
    scales_b[b] = static_cast<bf16>(sc);
  }
  sw = mail::pack_bf16<kI8SubGroups>(scales_b);
}
inline esimd::simd<float, kGroupCols> i8_deq_256(esimd::simd<uint32_t, kI8CodeWords> codes,
                                                esimd::simd<uint32_t, kI8SubGroups / 2> sw) SYCL_ESIMD_FUNCTION {
  const esimd::simd<bf16, kI8SubGroups> scales_b = mail::unpack_bf16<kI8SubGroups>(sw);
  esimd::simd<float, kGroupCols> out;
#pragma unroll
  for (int b = 0; b < kI8SubGroups; ++b) {
    esimd::simd<uint32_t, kI8Group / 4> cw = codes.template select<kI8Group / 4, 1>(b * (kI8Group / 4));
    const esimd::simd<uint8_t, kI8Group> cb = cw.template bit_cast_view<uint8_t>().read();
    const esimd::simd<float, kI8Group> c = esimd::convert<float>(esimd::convert<int32_t>(cb) - 127);
    const float sc = static_cast<float>(scales_b[b]);
    out.template select<kI8Group, 1>(b * kI8Group) = c * sc;
  }
  return out;
}
struct MuseLaneQuantK;
struct MuseLaneRequantK;
struct MuseLaneWaitK;

inline float slm_sum_groups(uint32_t bank_off, int ng) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, 32> s0 = esimd::slm_block_load<float, 32>(bank_off);
  const esimd::simd<int, 32> idx0(0, 1);
  s0.merge(0.0f, idx0 >= ng);
  float total = esimd::reduce<float>(s0, std::plus<>{});
  if (ng > 32) {
    esimd::simd<float, 32> s1 = esimd::slm_block_load<float, 32>(bank_off + 32u * sizeof(float));
    const esimd::simd<int, 32> idx1(32, 1);
    s1.merge(0.0f, idx1 >= ng);
    total += esimd::reduce<float>(s1, std::plus<>{});
  }
  return total;
}

template <int WIRE_MODE, bool DO_QAT, bool WRITE_XN, bool QUAD>
sycl::event launch_fused(
    sycl::queue &q,
    const float *part,
    const PairRowsWire *wire,
    int parity,
    bf16 *res,
    const bf16 *post_gain,
    const bf16 *pre_gain,
    int n,
    float post_eps,
    float pre_eps,
    int rows,
    bool pre_centered,
    bf16 *xn_out,
    int8_t *qat_aq,
    float *qat_sa,
    bf16 *qat_rs,
    int ng_pad,
    const uint8_t *lane_own,
    const uint8_t *lane_peer) {
  constexpr bool kHasWire = (WIRE_MODE != 0 && WIRE_MODE != 4);
  const int ng = n / kGroupCols;
  uint32_t *const wire_inbox = (kHasWire && !QUAD) ? wire->inbox : nullptr;
  uint32_t *const wire_peer = (kHasWire && !QUAD) ? wire->peer_inbox : nullptr;
  const mail::QuadPeers qp = (kHasWire && QUAD) ? mail::quad_peers(wire->quad) : mail::QuadPeers{};
  const size_t hop_words = (kHasWire && QUAD) ? (2ull * static_cast<size_t>(wire->rows_max) * static_cast<size_t>(wire->n_max)) : 0ull;
  uint32_t *const wire_error = kHasWire ? wire->error : nullptr;
  const uint64_t wait_cycles = kHasWire ? wire->wait_cycles : 0ull;
  const uint32_t spin_backoff = kHasWire ? wire->spin_backoff : 0u;
  const size_t at0 = kHasWire ? static_cast<size_t>(parity & 1) * static_cast<size_t>(wire->rows_max) : 0ull;
  const int wire_n_max = kHasWire ? wire->n_max : 0;

  return q.parallel_for<MusePairNormQatK<WIRE_MODE, DO_QAT, WRITE_XN, QUAD>>(
      sycl::nd_range<1>(static_cast<size_t>(rows) * static_cast<size_t>(ng), static_cast<size_t>(ng)),
      [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        // Two disjoint 256-byte SLM banks (bank 0 = ss1, bank 1 = ss2) eliminate any cross-barrier overwrite hazard.
        esimd::slm_init<2u * kSlmBankBytes>();
        const int row = static_cast<int>(it.get_group(0));
        const int g = static_cast<int>(it.get_local_id(0));
        const int c0 = g * kGroupCols;
        const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(n);
        const size_t base = row_off + static_cast<size_t>(c0);

        // Stage 1: Load local partial (+ optional TP2/TP4 mailbox exchange), round to bf16, and accumulate ss1.
        esimd::simd<bf16, kGroupCols> o_bf16;
        esimd::simd<float, kChunk> ss1_v(0.0f);

        if constexpr (WIRE_MODE == 4) {
          // lane exchange: hop-2 blobs already on this card (own = this card's Q(pair), peer = the other pair's)
          const uint8_t *ro = lane_own + static_cast<size_t>(row) * (static_cast<size_t>(n) + static_cast<size_t>(n / 32) * 2);
          const uint8_t *rp = lane_peer + static_cast<size_t>(row) * (static_cast<size_t>(n) + static_cast<size_t>(n / 32) * 2);
          const esimd::simd<uint32_t, kI8CodeWords> co = esimd::block_load<uint32_t, kI8CodeWords>(reinterpret_cast<const uint32_t *>(ro + c0));
          const esimd::simd<uint32_t, kI8SubGroups / 2> so = esimd::block_load<uint32_t, kI8SubGroups / 2>(reinterpret_cast<const uint32_t *>(ro + n + g * 16));
          const esimd::simd<uint32_t, kI8CodeWords> cq = esimd::block_load<uint32_t, kI8CodeWords>(reinterpret_cast<const uint32_t *>(rp + c0));
          const esimd::simd<uint32_t, kI8SubGroups / 2> sq = esimd::block_load<uint32_t, kI8SubGroups / 2>(reinterpret_cast<const uint32_t *>(rp + n + g * 16));
          esimd::simd<float, kGroupCols> sum_f = i8_deq_256(co, so) + i8_deq_256(cq, sq);
#pragma unroll
          for (int ch = 0; ch < kChunksPerGroup; ++ch) {
            const esimd::simd<bf16, kChunk> ob = esimd::simd<float, kChunk>(sum_f.template select<kChunk, 1>(ch * kChunk));
            o_bf16.template select<kChunk, 1>(ch * kChunk) = ob;
            const esimd::simd<float, kChunk> of = ob;
            ss1_v += of * of;
          }
        } else if constexpr (WIRE_MODE == 3 && QUAD) {
          // TP4 two-hop symmetric int8-g32 wire: 64 code words + 4 packed bf16 scale words = 68 words (272 B) per hop.
          // Hop 1 computes pair_f = Q(p_c) + Q(p_{c^1}); Hop 2 computes sum_f = Q(pair_01) + Q(pair_23).
          // Because fp32 addition commutes and both cards in each pair compute identical pair_f, sum_f is bit-identical across all 4 cards.
          const size_t at = (at0 + static_cast<size_t>(row)) * static_cast<size_t>(wire_n_max) + static_cast<size_t>(c0);
          esimd::simd<float, kGroupCols> mine_f;
#pragma unroll
          for (int ch = 0; ch < kChunksPerGroup; ++ch) {
            mine_f.template select<kChunk, 1>(ch * kChunk) = esimd::block_load<float, kChunk>(part + base + ch * kChunk);
          }
          uint32_t *const h1_own = qp.own_hop1 ? qp.own_hop1 : qp.own;
          const uint32_t h1_backoff = qp.own_hop1 ? 0u : spin_backoff;
          const esimd::simd<float, kGroupCols> pair_f =
              i8_exchange_256(mine_f, qp.partner + at, h1_own + at, wait_cycles, wire_error, h1_backoff);
          esimd::simd<float, kGroupCols> sum_f =
              i8_exchange_256(pair_f, qp.other + at + hop_words, qp.own + at + hop_words, wait_cycles, wire_error, spin_backoff);
#pragma unroll
          for (int ch = 0; ch < kChunksPerGroup; ++ch) {
            const esimd::simd<bf16, kChunk> ob = esimd::simd<float, kChunk>(sum_f.template select<kChunk, 1>(ch * kChunk));
            o_bf16.template select<kChunk, 1>(ch * kChunk) = ob;
            const esimd::simd<float, kChunk> of = ob;
            ss1_v += of * of;
          }
        } else if constexpr (WIRE_MODE == 2 && QUAD) {
          // TP4 BF16 quad wire: matches wire.cpp quad_sum_bf16<128> bit-for-bit across both 128-column halves.
          const size_t at = (at0 + static_cast<size_t>(row)) * static_cast<size_t>(wire_n_max) + static_cast<size_t>(c0);
          const esimd::simd<float, 128> m0 = esimd::block_load<float, 128>(part + base);
          const esimd::simd<float, 128> m1 = esimd::block_load<float, 128>(part + base + 128);
          const esimd::simd<float, 128> s0 = mail::quad_sum_bf16<128>(m0, qp, at, hop_words, kPairMailEmpty, wait_cycles, wire_error, spin_backoff);
          const esimd::simd<float, 128> s1 = mail::quad_sum_bf16<128>(m1, qp, at + 128, hop_words, kPairMailEmpty, wait_cycles, wire_error, spin_backoff);
          o_bf16.template select<128, 1>(0) = esimd::simd<bf16, 128>(s0);
          o_bf16.template select<128, 1>(128) = esimd::simd<bf16, 128>(s1);
#pragma unroll
          for (int ch = 0; ch < kChunksPerGroup; ++ch) {
            const esimd::simd<float, kChunk> of = esimd::simd<bf16, kChunk>(o_bf16.template select<kChunk, 1>(ch * kChunk));
            ss1_v += of * of;
          }
        } else if constexpr (WIRE_MODE == 1 && QUAD) {
          // TP4 FP32 quad wire: matches wire.cpp quad_sum<128> bit-for-bit across both 128-column halves.
          const size_t at = (at0 + static_cast<size_t>(row)) * static_cast<size_t>(wire_n_max) + static_cast<size_t>(c0);
          const esimd::simd<float, 128> m0 = esimd::block_load<float, 128>(part + base);
          const esimd::simd<float, 128> m1 = esimd::block_load<float, 128>(part + base + 128);
          const esimd::simd<float, 128> s0 = mail::quad_sum<128>(m0, qp, at, hop_words, kPairMailEmpty, wait_cycles, wire_error, spin_backoff);
          const esimd::simd<float, 128> s1 = mail::quad_sum<128>(m1, qp, at + 128, hop_words, kPairMailEmpty, wait_cycles, wire_error, spin_backoff);
          o_bf16.template select<128, 1>(0) = esimd::simd<bf16, 128>(s0);
          o_bf16.template select<128, 1>(128) = esimd::simd<bf16, 128>(s1);
#pragma unroll
          for (int ch = 0; ch < kChunksPerGroup; ++ch) {
            const esimd::simd<float, kChunk> of = esimd::simd<bf16, kChunk>(o_bf16.template select<kChunk, 1>(ch * kChunk));
            ss1_v += of * of;
          }
        } else if constexpr (WIRE_MODE == 3) {
          // Per-32-group symmetric int8 wire: 64 code words (256 B) + 4 packed bf16 scale words (16 B) = 272 B (-46.9% vs bf16).
          // Codes are biased by +127 (0..254, never 0xFF); c * bf16(scale) is exact in fp32 so both cards compute identical bits.
          const size_t at = (at0 + static_cast<size_t>(row)) * static_cast<size_t>(wire_n_max) + static_cast<size_t>(c0);
          esimd::simd<float, kGroupCols> mine_f;
#pragma unroll
          for (int ch = 0; ch < kChunksPerGroup; ++ch) {
            mine_f.template select<kChunk, 1>(ch * kChunk) = esimd::block_load<float, kChunk>(part + base + ch * kChunk);
          }
          esimd::simd<float, kGroupCols> sum_f =
              i8_exchange_256(mine_f, wire_peer + at, wire_inbox + at, wait_cycles, wire_error, spin_backoff);
#pragma unroll
          for (int ch = 0; ch < kChunksPerGroup; ++ch) {
            const esimd::simd<bf16, kChunk> ob = esimd::simd<float, kChunk>(sum_f.template select<kChunk, 1>(ch * kChunk));
            o_bf16.template select<kChunk, 1>(ch * kChunk) = ob;
            const esimd::simd<float, kChunk> of = ob;
            ss1_v += of * of;
          }
        } else if constexpr (WIRE_MODE == 2) {
          // BF16 wire: single 128-word LSC block send + take (512 B).
          const size_t at = (at0 + static_cast<size_t>(row)) * static_cast<size_t>(wire_n_max) + static_cast<size_t>(c0);
          uint32_t *const peer_slot = wire_peer + at;
          uint32_t *const slot = wire_inbox + at;
          esimd::simd<bf16, kGroupCols> mine_b;
#pragma unroll
          for (int ch = 0; ch < kChunksPerGroup; ++ch) {
            const esimd::simd<float, kChunk> pf = esimd::block_load<float, kChunk>(part + base + ch * kChunk);
            mine_b.template select<kChunk, 1>(ch * kChunk) = esimd::simd<bf16, kChunk>(pf);
          }
          mail::mail_send<128>(peer_slot, mail::pack_bf16<kGroupCols>(mine_b), kPairMailEmpty, mail::kNanPairWord);
          const esimd::simd<uint32_t, 128> got =
              mail::mail_take<128>(slot, kPairMailEmpty, wait_cycles, wire_error, mail::kNanPairWord, spin_backoff);
          esimd::simd<bf16, kGroupCols> peer_b = mail::unpack_bf16<kGroupCols>(got);
#pragma unroll
          for (int ch = 0; ch < kChunksPerGroup; ++ch) {
            const esimd::simd<float, kChunk> mf = esimd::simd<bf16, kChunk>(mine_b.template select<kChunk, 1>(ch * kChunk));
            const esimd::simd<float, kChunk> pf = esimd::simd<bf16, kChunk>(peer_b.template select<kChunk, 1>(ch * kChunk));
            const esimd::simd<bf16, kChunk> ob = mf + pf;
            o_bf16.template select<kChunk, 1>(ch * kChunk) = ob;
            const esimd::simd<float, kChunk> of = ob;
            ss1_v += of * of;
          }
        } else if constexpr (WIRE_MODE == 1) {
          // FP32 wire: two 128-word LSC block sends + two 128-word takes (1024 B).
          const size_t at = (at0 + static_cast<size_t>(row)) * static_cast<size_t>(wire_n_max) + static_cast<size_t>(c0);
          uint32_t *const peer_slot = wire_peer + at;
          uint32_t *const slot = wire_inbox + at;
          esimd::simd<float, 128> m0 = esimd::block_load<float, 128>(part + base);
          esimd::simd<float, 128> m1 = esimd::block_load<float, 128>(part + base + 128);
          mail::mail_send<128>(peer_slot, m0.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, mail::kNanWord);
          mail::mail_send<128>(peer_slot + 128, m1.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, mail::kNanWord);
          esimd::simd<uint32_t, 128> g0 =
              mail::mail_take<128>(slot, kPairMailEmpty, wait_cycles, wire_error, mail::kNanWord, spin_backoff);
          esimd::simd<uint32_t, 128> g1 =
              mail::mail_take<128>(slot + 128, kPairMailEmpty, wait_cycles, wire_error, mail::kNanWord, spin_backoff);
          const esimd::simd<bf16, 128> b0 = m0 + g0.template bit_cast_view<float>().read();
          const esimd::simd<bf16, 128> b1 = m1 + g1.template bit_cast_view<float>().read();
          o_bf16.template select<128, 1>(0) = b0;
          o_bf16.template select<128, 1>(128) = b1;
#pragma unroll
          for (int ch = 0; ch < kChunksPerGroup; ++ch) {
            const esimd::simd<float, kChunk> of = esimd::simd<bf16, kChunk>(o_bf16.template select<kChunk, 1>(ch * kChunk));
            ss1_v += of * of;
          }
        } else {
          // TP1 (no wire): round fp32 partial -> bf16 (matches post_norm_add_rmsnorm bf16_round).
#pragma unroll
          for (int ch = 0; ch < kChunksPerGroup; ++ch) {
            const esimd::simd<float, kChunk> pf = esimd::block_load<float, kChunk>(part + base + ch * kChunk);
            const esimd::simd<bf16, kChunk> ob = pf;
            o_bf16.template select<kChunk, 1>(ch * kChunk) = ob;
            const esimd::simd<float, kChunk> of = ob;
            ss1_v += of * of;
          }
        }

        esimd::slm_block_store<float, 1>(static_cast<uint32_t>(g) * sizeof(float),
                                         esimd::simd<float, 1>(esimd::reduce<float>(ss1_v, std::plus<>{})));

        // Hide post_gain + res load latency behind barrier #1.
        esimd::simd<bf16, kGroupCols> post_g;
        esimd::simd<bf16, kGroupCols> res_b;
#pragma unroll
        for (int ch = 0; ch < kChunksPerGroup; ++ch) {
          post_g.template select<kChunk, 1>(ch * kChunk) = esimd::block_load<bf16, kChunk>(post_gain + c0 + ch * kChunk);
          res_b.template select<kChunk, 1>(ch * kChunk) = esimd::block_load<bf16, kChunk>(res + base + ch * kChunk);
        }

        esimd::barrier();

        const float total_ss1 = slm_sum_groups(0u, ng);
        const float inv1 =
            esimd::div_ieee(esimd::simd<float, 1>(1.0f), esimd::sqrt_ieee(esimd::simd<float, 1>(total_ss1 / static_cast<float>(n) + post_eps)))[0];

        // Stage 2: Centered post-RMSNorm + residual add (in-place bf16 into res), plus partial sum of squares ss2.
        esimd::simd<float, kChunk> ss2_v(0.0f);
#pragma unroll
        for (int ch = 0; ch < kChunksPerGroup; ++ch) {
          const esimd::simd<float, kChunk> ov = esimd::simd<bf16, kChunk>(o_bf16.template select<kChunk, 1>(ch * kChunk));
          const esimd::simd<float, kChunk> g1 = esimd::simd<bf16, kChunk>(post_g.template select<kChunk, 1>(ch * kChunk));
          const esimd::simd<float, kChunk> rv = esimd::simd<bf16, kChunk>(res_b.template select<kChunk, 1>(ch * kChunk));
          const esimd::simd<bf16, kChunk> scaled_b = (ov * inv1) * (1.0f + g1);
          const esimd::simd<bf16, kChunk> rnew_b = rv + esimd::simd<float, kChunk>(scaled_b);
          esimd::block_store<bf16, kChunk>(res + base + ch * kChunk, rnew_b);
          res_b.template select<kChunk, 1>(ch * kChunk) = rnew_b;
          const esimd::simd<float, kChunk> rnew_f = rnew_b;
          ss2_v += rnew_f * rnew_f;
        }

        esimd::slm_block_store<float, 1>(kSlmBankBytes + static_cast<uint32_t>(g) * sizeof(float),
                                         esimd::simd<float, 1>(esimd::reduce<float>(ss2_v, std::plus<>{})));

        // Hide pre_gain load latency behind barrier #2.
        esimd::simd<bf16, kGroupCols> pre_g;
#pragma unroll
        for (int ch = 0; ch < kChunksPerGroup; ++ch) {
          pre_g.template select<kChunk, 1>(ch * kChunk) = esimd::block_load<bf16, kChunk>(pre_gain + c0 + ch * kChunk);
        }

        esimd::barrier();

        const float total_ss2 = slm_sum_groups(kSlmBankBytes, ng);
        const float inv2 =
            esimd::div_ieee(esimd::simd<float, 1>(1.0f), esimd::sqrt_ieee(esimd::simd<float, 1>(total_ss2 / static_cast<float>(n) + pre_eps)))[0];

        // Stage 3 (+ optional Stage 4): Next-sublayer RMSNorm + fused QAT g256 prequant (zero extra barrier!).
        esimd::simd<bf16, kGroupCols> x_buf;
        esimd::simd<float, kChunk> amax_v(0.0f);
        esimd::simd<float, kChunk> rsum_v(0.0f);

#pragma unroll
        for (int ch = 0; ch < kChunksPerGroup; ++ch) {
          const esimd::simd<float, kChunk> rv = esimd::simd<bf16, kChunk>(res_b.template select<kChunk, 1>(ch * kChunk));
          esimd::simd<float, kChunk> g2 = esimd::simd<bf16, kChunk>(pre_g.template select<kChunk, 1>(ch * kChunk));
          if (pre_centered) g2 = 1.0f + g2;
          const esimd::simd<bf16, kChunk> xb = (rv * inv2) * g2;
          if constexpr (WRITE_XN) {
            esimd::block_store<bf16, kChunk>(xn_out + base + ch * kChunk, xb);
          }
          if constexpr (DO_QAT) {
            x_buf.template select<kChunk, 1>(ch * kChunk) = xb;
            const esimd::simd<float, kChunk> xf = xb;
            amax_v = esimd::max<float, kChunk>(amax_v, esimd::abs(xf));
            rsum_v += xf;
          }
        }

        if constexpr (DO_QAT) {
          const float amax = esimd::hmax<float>(amax_v);
          const float rsum = esimd::reduce<float>(rsum_v, std::plus<>{});
          const float s = amax > 1e-30f ? (amax / 127.0f) : 0.0f;
          const float inv_q = amax > 1e-30f ? (127.0f / amax) : 0.0f;
          qat_sa[static_cast<size_t>(row) * static_cast<size_t>(ng) + static_cast<size_t>(g)] = s;
          const size_t rs_row = static_cast<size_t>(row) * static_cast<size_t>(ng_pad);
          qat_rs[rs_row + static_cast<size_t>(g)] = static_cast<bf16>(rsum);
          if (g == 0) {
            for (int gp = ng; gp < ng_pad; ++gp) qat_rs[rs_row + static_cast<size_t>(gp)] = static_cast<bf16>(0.0f);
          }
#pragma unroll
          for (int ch = 0; ch < kChunksPerGroup; ++ch) {
            const esimd::simd<float, kChunk> xf = esimd::simd<bf16, kChunk>(x_buf.template select<kChunk, 1>(ch * kChunk));
            esimd::simd<float, kChunk> qv = esimd::rnde<float, kChunk>(xf * inv_q);
            qv = esimd::min<float, kChunk>(esimd::max<float, kChunk>(qv, esimd::simd<float, kChunk>(-127.0f)),
                                           esimd::simd<float, kChunk>(127.0f));
            esimd::simd<int8_t, kChunk> qb = esimd::convert<int8_t>(esimd::convert<int32_t>(qv));
            esimd::block_store<uint32_t, kChunk / 4>(reinterpret_cast<uint32_t *>(qat_aq + base + ch * kChunk),
                                                     qb.template bit_cast_view<uint32_t>().read());
          }
        }
      });
}

template <int WIRE_MODE, bool QUAD = false>
sycl::event dispatch_out(
    sycl::queue &q,
    const float *part,
    const PairRowsWire *wire,
    int parity,
    bf16 *res,
    const bf16 *post_gain,
    const bf16 *pre_gain,
    int n,
    float post_eps,
    float pre_eps,
    int rows,
    bool pre_centered,
    bf16 *xn_out,
    int8_t *qat_aq,
    float *qat_sa,
    bf16 *qat_rs,
    int ng_pad,
    const uint8_t *lane_own = nullptr,
    const uint8_t *lane_peer = nullptr) {
  const bool do_qat = (qat_aq != nullptr);
  const bool write_xn = (xn_out != nullptr);
  if (do_qat && !write_xn)
    return launch_fused<WIRE_MODE, true, false, QUAD>(q, part, wire, parity, res, post_gain, pre_gain, n, post_eps, pre_eps, rows, pre_centered,
                                                      xn_out, qat_aq, qat_sa, qat_rs, ng_pad, lane_own, lane_peer);
  if (do_qat && write_xn)
    return launch_fused<WIRE_MODE, true, true, QUAD>(q, part, wire, parity, res, post_gain, pre_gain, n, post_eps, pre_eps, rows, pre_centered,
                                                     xn_out, qat_aq, qat_sa, qat_rs, ng_pad, lane_own, lane_peer);
  return launch_fused<WIRE_MODE, false, true, QUAD>(q, part, wire, parity, res, post_gain, pre_gain, n, post_eps, pre_eps, rows, pre_centered,
                                                    xn_out, qat_aq, qat_sa, qat_rs, ng_pad, lane_own, lane_peer);
}

}  // namespace

sycl::event muse_pair_post_norm_rmsnorm_qat(
    sycl::queue &q,
    const float *part,
    const PairRowsWire *wire,
    int parity,
    bf16 *res,
    const bf16 *post_gain,
    const bf16 *pre_gain,
    int n,
    float post_eps,
    float pre_eps,
    int rows,
    bool pre_centered,
    bf16 *xn_out,
    int8_t *qat_aq,
    float *qat_sa,
    bf16 *qat_rs,
    int ng_pad) {
  if (rows < 1 || n < kGroupCols || (n % kGroupCols) != 0 || (n / kGroupCols) > kMaxGroups)
    throw std::invalid_argument("muse_pair_post_norm_rmsnorm_qat: invalid rows=" + std::to_string(rows) + " n=" + std::to_string(n));
  if (!part || !res || !post_gain || !pre_gain)
    throw std::invalid_argument("muse_pair_post_norm_rmsnorm_qat: null required buffer");
  if (!xn_out && !qat_aq)
    throw std::invalid_argument("muse_pair_post_norm_rmsnorm_qat: need at least one of xn_out or qat_aq");
  if (qat_aq && (!qat_sa || !qat_rs || ng_pad < n / kGroupCols || (reinterpret_cast<uintptr_t>(qat_aq) & 3u) != 0))
    throw std::invalid_argument("muse_pair_post_norm_rmsnorm_qat: invalid qat scratch, alignment, or ng_pad");
  if (wire) {
    if (wire->split)
      throw std::invalid_argument("muse_pair_post_norm_rmsnorm_qat: non-split PairRowsWire only");
    if (wire->quad.on()) {
      if (!wire->quad.complete() || !wire->error || rows > wire->rows_max || n > wire->n_max)
        throw std::invalid_argument("muse_pair_post_norm_rmsnorm_qat: incomplete WireQuad or shape mismatch");
      if (wire->i8)
        return dispatch_out<3, true>(q, part, wire, parity, res, post_gain, pre_gain, n, post_eps, pre_eps, rows, pre_centered,
                                     xn_out, qat_aq, qat_sa, qat_rs, ng_pad);
      if (wire->bf16)
        return dispatch_out<2, true>(q, part, wire, parity, res, post_gain, pre_gain, n, post_eps, pre_eps, rows, pre_centered,
                                     xn_out, qat_aq, qat_sa, qat_rs, ng_pad);
      return dispatch_out<1, true>(q, part, wire, parity, res, post_gain, pre_gain, n, post_eps, pre_eps, rows, pre_centered,
                                   xn_out, qat_aq, qat_sa, qat_rs, ng_pad);
    }
    if (!wire->inbox || !wire->peer_inbox || !wire->error || rows > wire->rows_max || n > wire->n_max)
      throw std::invalid_argument("muse_pair_post_norm_rmsnorm_qat: wire shape/buffer mismatch");
    if (wire->i8)
      return dispatch_out<3, false>(q, part, wire, parity, res, post_gain, pre_gain, n, post_eps, pre_eps, rows, pre_centered,
                                    xn_out, qat_aq, qat_sa, qat_rs, ng_pad);
    if (wire->bf16)
      return dispatch_out<2, false>(q, part, wire, parity, res, post_gain, pre_gain, n, post_eps, pre_eps, rows, pre_centered,
                                    xn_out, qat_aq, qat_sa, qat_rs, ng_pad);
    return dispatch_out<1, false>(q, part, wire, parity, res, post_gain, pre_gain, n, post_eps, pre_eps, rows, pre_centered,
                                  xn_out, qat_aq, qat_sa, qat_rs, ng_pad);
  }
  return dispatch_out<0, false>(q, part, nullptr, 0, res, post_gain, pre_gain, n, post_eps, pre_eps, rows, pre_centered,
                                xn_out, qat_aq, qat_sa, qat_rs, ng_pad);
}


sycl::event muse_lane_quant(sycl::queue &q, const float *part, int rows, int n, uint8_t *blob, const sycl::event *dep) {
  if (rows < 1 || n < kGroupCols || (n % kGroupCols) != 0) throw std::invalid_argument("muse_lane_quant: shape");
  const int ng = n / kGroupCols;
  const size_t stride = muse_lane_stride(n);
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(ng);
  return q.submit([&](sycl::handler &h) {
    if (dep) h.depends_on(*dep);
    h.parallel_for<MuseLaneQuantK>(sycl::range<1>(total), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
      const size_t i = id[0];
      const size_t row = i / static_cast<size_t>(ng);
      const int g = static_cast<int>(i % static_cast<size_t>(ng));
      esimd::simd<float, kGroupCols> v;
#pragma unroll
      for (int ch = 0; ch < kChunksPerGroup; ++ch)
        v.template select<kChunk, 1>(ch * kChunk) = esimd::block_load<float, kChunk>(part + row * static_cast<size_t>(n) + static_cast<size_t>(g) * kGroupCols + static_cast<size_t>(ch) * kChunk);
      esimd::simd<uint32_t, kI8CodeWords> codes;
      esimd::simd<uint32_t, kI8SubGroups / 2> sw;
      i8_quant_256(v, codes, sw);
      uint8_t *rb = blob + row * stride;
      esimd::block_store<uint32_t, kI8CodeWords>(reinterpret_cast<uint32_t *>(rb + static_cast<size_t>(g) * kGroupCols), codes);
      esimd::block_store<uint32_t, kI8SubGroups / 2>(reinterpret_cast<uint32_t *>(rb + static_cast<size_t>(n) + static_cast<size_t>(g) * 16), sw);
    });
  });
}

sycl::event muse_lane_pair_requant(sycl::queue &q, int rows, int n, const uint8_t *own, const uint8_t *peer, uint8_t *out, const sycl::event *dep) {
  if (rows < 1 || n < kGroupCols || (n % kGroupCols) != 0) throw std::invalid_argument("muse_lane_pair_requant: shape");
  const int ng = n / kGroupCols;
  const size_t stride = muse_lane_stride(n);
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(ng);
  return q.submit([&](sycl::handler &h) {
    if (dep) h.depends_on(*dep);
    h.parallel_for<MuseLaneRequantK>(sycl::range<1>(total), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
      const size_t i = id[0];
      const size_t row = i / static_cast<size_t>(ng);
      const int g = static_cast<int>(i % static_cast<size_t>(ng));
      const uint8_t *ro = own + row * stride;
      const uint8_t *rp = peer + row * stride;
      const size_t cb = static_cast<size_t>(g) * kGroupCols, sb = static_cast<size_t>(n) + static_cast<size_t>(g) * 16;
      const esimd::simd<uint32_t, kI8CodeWords> co = esimd::block_load<uint32_t, kI8CodeWords>(reinterpret_cast<const uint32_t *>(ro + cb));
      const esimd::simd<uint32_t, kI8SubGroups / 2> so = esimd::block_load<uint32_t, kI8SubGroups / 2>(reinterpret_cast<const uint32_t *>(ro + sb));
      const esimd::simd<uint32_t, kI8CodeWords> cq = esimd::block_load<uint32_t, kI8CodeWords>(reinterpret_cast<const uint32_t *>(rp + cb));
      const esimd::simd<uint32_t, kI8SubGroups / 2> sq = esimd::block_load<uint32_t, kI8SubGroups / 2>(reinterpret_cast<const uint32_t *>(rp + sb));
      const esimd::simd<float, kGroupCols> pair_f = i8_deq_256(co, so) + i8_deq_256(cq, sq);
      esimd::simd<uint32_t, kI8CodeWords> codes;
      esimd::simd<uint32_t, kI8SubGroups / 2> sw;
      i8_quant_256(pair_f, codes, sw);
      uint8_t *ob = out + row * stride;
      esimd::block_store<uint32_t, kI8CodeWords>(reinterpret_cast<uint32_t *>(ob + cb), codes);
      esimd::block_store<uint32_t, kI8SubGroups / 2>(reinterpret_cast<uint32_t *>(ob + sb), sw);
    });
  });
}

sycl::event muse_lane_wait(sycl::queue &q, uint32_t *flag, uint32_t expect, uint32_t *error) {
  if (!flag || !error) throw std::invalid_argument("muse_lane_wait: null flag / error word");
  return q.single_task<MuseLaneWaitK>([=]() {
    if (*error != 0) return;  // an earlier wait of this card timed out: the call fails anyway, do not spin out every later wait too
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system, sycl::access::address_space::global_space> a(
        *flag);
    uint64_t spins = 0;
    while (a.load() != expect) {
      if (++spins > (1ull << 26)) {
        *error = 0x7fff0001u;
        return;
      }
    }
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
  });
}

sycl::event muse_lane_post_norm_rmsnorm_qat(
    sycl::queue &q, const uint8_t *own, const uint8_t *peer, bf16 *res, const bf16 *post_gain, const bf16 *pre_gain, int n,
    float post_eps, float pre_eps, int rows, bool pre_centered, bf16 *xn_out, int8_t *qat_aq, float *qat_sa, bf16 *qat_rs,
    int ng_pad) {
  if (rows < 1 || n < kGroupCols || (n % kGroupCols) != 0 || (n / kGroupCols) > kMaxGroups || !own || !peer || !res || !post_gain || !pre_gain)
    throw std::invalid_argument("muse_lane_post_norm_rmsnorm_qat: invalid args");
  if (!xn_out && !qat_aq) throw std::invalid_argument("muse_lane_post_norm_rmsnorm_qat: need xn_out or qat_aq");
  return dispatch_out<4, false>(q, nullptr, nullptr, 0, res, post_gain, pre_gain, n, post_eps, pre_eps, rows, pre_centered, xn_out, qat_aq,
                                qat_sa, qat_rs, ng_pad, own, peer);
}

}  // namespace xenithium::kernels
