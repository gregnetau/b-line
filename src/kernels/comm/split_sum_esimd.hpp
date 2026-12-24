// Xenithium · device side of the four-card split sum (private to src/kernels): the wait for the other cards' flag
// lines and the owner's per-element sum. pair_split_finish's own kernels and the consumers that take a pending sum into
// their first launch (comm/wire.hpp QuadOwnerSum) share these, so both write the same bits.
#pragma once

#include <cstdint>

#include <sycl/ext/intel/esimd.hpp>

#include "comm/mailbox_esimd.hpp"
#include "xenithium/kernels/comm/wire.hpp"

namespace xenithium::kernels::split {

namespace esimd = sycl::ext::intel::esimd;

inline constexpr int kCols = 64;  // columns per operand load
// the peer-written split buffers: past L1 (incoherent per core), through L2 like every other peer-copied buffer
inline constexpr auto kPeerLd = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::cached>,
                                                  esimd::alignment<128>};
// The same past L2 too: the rows a kernel reads once right after its own wait (wait_flag_line_quad), and any host-staged
// buffer written by another card (Xe2 L2 is not snooped by peer PCIe writes into host RAM).
inline constexpr auto kPeerLdUc = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                                    esimd::alignment<128>};
inline constexpr auto kLineUc = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                                  esimd::alignment<64>};
template <bool L2_UC, class T, int N>
inline esimd::simd<T, N> peer_load(const T *p) SYCL_ESIMD_FUNCTION {
  if constexpr (L2_UC) return esimd::block_load<T, N>(p, kPeerLdUc);
  else return esimd::block_load<T, N>(p, kPeerLd);
}
// Spins until every other card's flag line (peer: base + 4 s; host-staged: base + 16 s, 64 B per sender) holds seq,
// one line after the other; on a timeout sets *error and gives up. One work-item polls; the caller orders the rest of
// its work after it. Returns the entry time (rdtsc) for a diagnostic span.
inline uint64_t wait_flag_lines(const uint32_t *base, int card, int cards, uint32_t seq, uint64_t wait_cycles, uint32_t *error,
                                bool host_staged = false, uint32_t spin_backoff = 0) SYCL_ESIMD_FUNCTION {
  const uint64_t t0 = esimd::rdtsc();
  const int stride = host_staged ? 16 : 4;
  bool timed_out = false;
  for (int s = 0; s < cards; ++s) {
    if (s == card) continue;
    const uint32_t *line = base + stride * s;
    esimd::simd<uint32_t, 4> v = host_staged ? esimd::block_load<uint32_t, 4>(line, kLineUc) : esimd::block_load<uint32_t, 4>(line, mail::kUc);
    uint32_t delay = 0;
    while (v[0] != seq && !timed_out) {
      mail::spin_pause(delay, spin_backoff);
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
      v = host_staged ? esimd::block_load<uint32_t, 4>(line, kLineUc) : esimd::block_load<uint32_t, 4>(line, mail::kUc);
      if (v[0] != seq && esimd::rdtsc() - t0 > wait_cycles) {
        error[0] = 1u;
        timed_out = true;
      }
    }
  }
  if (host_staged) esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
  return t0;
}

// The four cards' flag lines of one use sit in one 64-byte line (peer mode) or four 64-byte cache lines (host-staged mode).
inline constexpr int kQuadFlagWords = 4 * kWireCardsMax;
inline constexpr int kQuadHostFlagWords = 16 * kWireCardsMax;
static_assert(kQuadFlagWords == 16 && kPairSplitRecvWord % kQuadFlagWords == 0, "a use's four flag lines in one 64-byte line");
static_assert(kQuadHostFlagWords == 64 && kPairSplitHostRecvWord % kQuadHostFlagWords == 0 && kPairSplitHostOutWord % kQuadHostFlagWords == 0,
              "a use's four host-staged flag lines in 256 bytes");
// GT cycles a polling item idles between two loads (~0.1 us): many work-groups may poll at once.
inline constexpr uint64_t kQuadPollBackoff = 256;

// wait_flag_lines for four cards in a kernel where every work-group waits for itself (a consumer that takes a pending
// sum into its first launch):
//   peer mode (host_staged == false): one load of the 64-byte line through L2 (a peer's copy into local VRAM lands in L2).
//   host-staged mode (host_staged == true): polls only the 3 peer 64-byte host lines (base + 16 * s, s != card) past
//   L1+L2 (kLineUc) with a system fence and bounded exponential backoff, avoiding a 4-GRF 256-byte live vector inside
//   register-heavy consumers like HcSumNorm and cutting PCIe poll reads by 25%.
inline uint64_t wait_flag_line_quad(const uint32_t *base, int card, uint32_t seq, uint64_t wait_cycles, uint32_t *error,
                                    bool host_staged = false, uint32_t spin_backoff = 0) SYCL_ESIMD_FUNCTION {
  const uint64_t t0 = esimd::rdtsc();
  if (host_staged) {
    auto all_arrived = [&]() SYCL_ESIMD_FUNCTION {
      bool all = true;
#pragma unroll
      for (int s = 0; s < kWireCardsMax; ++s) {
        if (s == card) continue;
        const esimd::simd<uint32_t, 4> v = esimd::block_load<uint32_t, 4>(base + 16 * s, kLineUc);
        all = all && (static_cast<uint32_t>(v[0]) == seq);
      }
      return all;
    };
    const uint32_t backoff = wire_pause(spin_backoff, static_cast<uint32_t>(kQuadPollBackoff));
    bool ok = all_arrived();
    uint32_t delay = 0;
    while (!ok) {
      mail::spin_pause(delay, backoff);
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
      ok = all_arrived();
      if (!ok && esimd::rdtsc() - t0 > wait_cycles) {
        error[0] = 1u;
        break;
      }
    }
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
    return t0;
  }
  auto arrived = [&](esimd::simd<uint32_t, kQuadFlagWords> v) SYCL_ESIMD_FUNCTION {
    bool all = true;
#pragma unroll
    for (int s = 0; s < kWireCardsMax; ++s) all = all && (s == card || static_cast<uint32_t>(v[4 * s]) == seq);
    return all;
  };
  const uint64_t pause = wire_pause(spin_backoff, static_cast<uint32_t>(kQuadPollBackoff));
  esimd::simd<uint32_t, kQuadFlagWords> v = esimd::block_load<uint32_t, kQuadFlagWords>(base, kPeerLd);
  while (!arrived(v)) {
    const uint64_t t1 = esimd::rdtsc();
    while (esimd::rdtsc() - t1 < pause) {
    }
    v = esimd::block_load<uint32_t, kQuadFlagWords>(base, kPeerLd);
    if (!arrived(v) && esimd::rdtsc() - t0 > wait_cycles) {
      error[0] = 1u;
      break;
    }
  }
  return t0;
}

inline void write_span(uint64_t *span, uint64_t t0) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint64_t, 2> sp;
  sp[0] = t0;
  sp[1] = esimd::rdtsc();
  sp.copy_to(span);
}

// One operand of the four-card owner sum: this card's fp32 partial (bf16 wire: rounded to bf16), or a source card's slot
// (peer-copied: past L1; bf16 wire: packed bf16).
template <bool B16, bool L2_UC>
inline esimd::simd<float, kCols> operand(bool own, const float *a, const float *slot, size_t off) SYCL_ESIMD_FUNCTION {
  if (own) {
    const esimd::simd<float, kCols> mine = esimd::block_load<float, kCols>(a + off);
    if constexpr (B16) {
      const esimd::simd<sycl::ext::oneapi::bfloat16, kCols> mb = mine;
      return esimd::simd<float, kCols>(mb);
    } else {
      return mine;
    }
  }
  if constexpr (B16) {
    const esimd::simd<uint32_t, kCols / 2> got =
        peer_load<L2_UC, uint32_t, kCols / 2>(reinterpret_cast<const uint32_t *>(reinterpret_cast<const sycl::ext::oneapi::bfloat16 *>(slot) + off));
    return esimd::simd<float, kCols>(mail::unpack_bf16<kCols>(got));
  } else {
    return peer_load<L2_UC, float, kCols>(slot + off);
  }
}

// The owner's fp32 value of kCols elements at `off` (row r of its own rows): (p0 + p1) + (p2 + p3), then with ADD
// opq(p x scale) + opq(sum). The build's fast floating point reassociates four register operands (a clang fp pragma
// does not stop it), so each pair's sum passes through an XOR with a runtime zero the compiler cannot see through
// (mail::opaque), then the two are added. zero: a kernel argument that is 0.
template <bool ADD, bool B16, bool L2_UC = false>
inline esimd::simd<float, kCols> owner_value(int card, const float *a, const float *const b[kWireCardsMax], const float *ap, float as_r, size_t off,
                                             uint32_t zero) SYCL_ESIMD_FUNCTION {
  static_assert(kWireCardsMax == 4, "the four-card order");
  const esimd::simd<float, kCols> x0 = operand<B16, L2_UC>(card == 0, a, b[0], off), x1 = operand<B16, L2_UC>(card == 1, a, b[1], off),
                                  x2 = operand<B16, L2_UC>(card == 2, a, b[2], off), x3 = operand<B16, L2_UC>(card == 3, a, b[3], off);
  esimd::simd<float, kCols> acc = mail::opaque<kCols>(x0 + x1, zero) + mail::opaque<kCols>(x2 + x3, zero);
  if constexpr (ADD) {  // bf16(opq(p x scale) + opq(sum)): moe_rows' four-card combine writes the same
    const esimd::simd<float, kCols> pv = esimd::block_load<float, kCols>(ap + off);
    acc = mail::opaque<kCols>(pv * as_r, zero) + mail::opaque<kCols>(acc, zero);
  }
  return acc;
}

}  // namespace xenithium::kernels::split
