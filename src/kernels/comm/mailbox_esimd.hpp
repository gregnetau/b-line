// Xenithium · device side of the two-card mailbox (private to src/kernels).
//
// Every 32-bit word of a slot is its own flag: `empty` until the peer's (uncached) store lands. A
// receiver spins on its own inbox until no word is empty (time-bounded: on timeout it sets *error
// and returns NaN words), then empties the slot for the next call on this parity.
//
// The many-row sums use it as a reduce-scatter + all-gather. Per (row, 64-column chunk)
// one card owns the chunk (mail_owner): the other card sends its fp32 partial, the owner adds it to
// its own, finishes the row piece and sends the bf16 result back (32 words of bf16 pairs). fp32 addition
// commutes, so the result does not depend on which card owns a chunk; each card sends 64 + 32 words per 2 chunks.
#pragma once

#include <cstdint>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/comm/wire.hpp"  // WireQuad

namespace xenithium::kernels::mail {

namespace esimd = sycl::ext::intel::esimd;

inline constexpr uint32_t kNanWord = 0x7fc00000u;      // fp32 quiet NaN: never the empty pattern
inline constexpr uint32_t kNanPairWord = 0x7fc07fc0u;  // two bf16 quiet NaNs

inline constexpr auto kUc = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                              esimd::alignment<128>};

// Bounded exponential backoff inside a GPU spin-wait loop (XEN_SPIN_BACKOFF, GT clock cycles).
// max_backoff == 0 (the peer-mode default) is a no-op so peer mode keeps exact prior behaviour.
// When non-zero, ramps 64 -> 128 -> 256 -> ... -> max_backoff GT cycles via rdtsc so polling host-pinned
// memory does not emit continuous zero-backoff PCIe Memory Read traffic while waiting.
inline void spin_pause(uint32_t &delay, uint32_t max_backoff) SYCL_ESIMD_FUNCTION {
  max_backoff &= ~kWireLocalSlots;
  if (max_backoff == 0u) return;
  if (delay == 0u) delay = max_backoff < 64u ? max_backoff : 64u;
  const uint64_t tb = esimd::rdtsc();
  while (esimd::rdtsc() - tb < delay) {
  }
  const uint32_t next = delay << 1;
  delay = (next > delay && next < max_backoff) ? next : max_backoff;
}

// Between two polls of a slot: the system fence, unless the wire says that its slots are in this card's own memory (kWireLocalSlots).
inline void poll_fence(uint32_t spin_backoff) SYCL_ESIMD_FUNCTION {
  if (spin_backoff & kWireLocalSlots) return;
  esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
}

// The card that finishes chunk `chunk` (both cards agree; alternate chunks balance the work).
inline bool mail_owner(int chunk, int card) SYCL_ESIMD_FUNCTION { return (chunk & 1) == (card & 1); }

template <int N>
inline void mail_send(uint32_t *peer_slot, esimd::simd<uint32_t, N> words, uint32_t empty, uint32_t nan_word) SYCL_ESIMD_FUNCTION {
  words.merge(esimd::simd<uint32_t, N>(nan_word), words == empty);
  esimd::block_store<uint32_t, N>(peer_slot, words, kUc);
}

template <int N>
inline esimd::simd<uint32_t, N> mail_take(uint32_t *slot, uint32_t empty, uint64_t wait_cycles, uint32_t *error, uint32_t nan_word,
                                          uint32_t spin_backoff = 0) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, N> got = esimd::block_load<uint32_t, N>(slot, kUc);
  bool ok = !(got == empty).any();
  if (!ok) {
    const uint64_t t0 = esimd::rdtsc();
    uint32_t delay = 0;
    while (!ok) {
      spin_pause(delay, spin_backoff);
      poll_fence(spin_backoff);
      got = esimd::block_load<uint32_t, N>(slot, kUc);
      ok = !(got == empty).any();
      if (!ok && esimd::rdtsc() - t0 > wait_cycles) break;
    }
  }
  if (!ok) {
    error[0] = 1u;
    got = nan_word;
  }
  esimd::block_store<uint32_t, N>(slot, esimd::simd<uint32_t, N>(empty), kUc);
  return got;
}

// bf16 values packed two per word (element 2i in the low half), and back.
template <int N>
inline esimd::simd<uint32_t, N / 2> pack_bf16(esimd::simd<sycl::ext::oneapi::bfloat16, N> v) SYCL_ESIMD_FUNCTION {
  return v.template bit_cast_view<uint32_t>().read();
}
template <int N>
inline esimd::simd<sycl::ext::oneapi::bfloat16, N> unpack_bf16(esimd::simd<uint32_t, N / 2> w) SYCL_ESIMD_FUNCTION {
  return w.template bit_cast_view<sycl::ext::oneapi::bfloat16>().read();
}

// N words of a slot, sent / taken in messages of at most 128 words (the LSC block limit).
inline constexpr int kMailMsgWords = 128;
template <int N>
inline void mail_send_words(uint32_t *peer_slot, esimd::simd<uint32_t, N> words, uint32_t empty, uint32_t nan_word) SYCL_ESIMD_FUNCTION {
  constexpr int P = N < kMailMsgWords ? N : kMailMsgWords;
#pragma unroll
  for (int p = 0; p < N / P; ++p) mail_send<P>(peer_slot + p * P, esimd::simd<uint32_t, P>(words.template select<P, 1>(p * P)), empty, nan_word);
}
template <int N>
inline esimd::simd<uint32_t, N> mail_take_words(uint32_t *slot, uint32_t empty, uint64_t wait_cycles, uint32_t *error, uint32_t nan_word,
                                                uint32_t spin_backoff = 0) SYCL_ESIMD_FUNCTION {
  constexpr int P = N < kMailMsgWords ? N : kMailMsgWords;
  esimd::simd<uint32_t, N> got;
#pragma unroll
  for (int p = 0; p < N / P; ++p) got.template select<P, 1>(p * P) = mail_take<P>(slot + p * P, empty, wait_cycles, error, nan_word, spin_backoff);
  return got;
}

// One hop of the four-card sum (TP4; comm/wire.hpp, WireQuad): this card's fp32 values to the peer's
// slot, the peer's from this card's slot, and their sum. fp32 addition commutes, so both cards of the hop hold the same
// bits; two hops (partner card ^ 1, then the other pair card ^ 2) give (p0 + p1) + (p2 + p3) on every card.
template <int N>
inline esimd::simd<float, N> quad_hop(esimd::simd<float, N> mine, uint32_t *peer_slot, uint32_t *slot, uint32_t empty, uint64_t wait_cycles,
                                      uint32_t *error, uint32_t spin_backoff = 0) SYCL_ESIMD_FUNCTION {
  mail_send_words<N>(peer_slot, mine.template bit_cast_view<uint32_t>().read(), empty, kNanWord);
  esimd::simd<uint32_t, N> got = mail_take_words<N>(slot, empty, wait_cycles, error, kNanWord, spin_backoff);  // (bit_cast_view needs a non-const lvalue)
  return mine + esimd::simd<float, N>(got.template bit_cast_view<float>().read());
}

// The inboxes one card of a four-card wire touches, resolved on the host (a kernel indexes no array by its card).
// When WireQuad::hop1_inbox is set (hybrid intra-RC topo), hop 1 exchanges through local VRAM (own_hop1 / partner)
// with zero backoff while hop 2 stays in host-pinned RAM (own / other + hop_words).
struct QuadPeers {
  uint32_t *own = nullptr, *partner = nullptr, *other = nullptr;  // card (hop 2), card ^ 1 (hop 1), card ^ 2 (hop 2)
  uint32_t *own_hop1 = nullptr;                                   // card's intra-RC hop 1 inbox (local VRAM); null = use own
};
static_assert(sizeof(QuadPeers) <= 64, "QuadPeers stays compact for ESIMD kernel argument payload budget");
inline QuadPeers quad_peers(const WireQuad &qd) {
  const size_t c = static_cast<size_t>(qd.card);
  const bool h1 = qd.hop1_inbox[c] != nullptr && qd.hop1_inbox[c ^ 1] != nullptr;
  return QuadPeers{qd.inbox[c], h1 ? qd.hop1_inbox[c ^ 1] : qd.inbox[c ^ 1], qd.inbox[c ^ 2], h1 ? qd.hop1_inbox[c] : nullptr};
}
// Hop 2 of the fp32 four-card sum: the pair's sum `pair` with the other pair (slot region at + hop_words).
template <int N>
inline esimd::simd<float, N> quad_hop2(esimd::simd<float, N> pair, QuadPeers p, size_t at, size_t hop_words, uint32_t empty, uint64_t wait_cycles,
                                       uint32_t *error, uint32_t spin_backoff = 0) SYCL_ESIMD_FUNCTION {
  return quad_hop<N>(pair, p.other + at + hop_words, p.own + at + hop_words, empty, wait_cycles, error, spin_backoff);
}
// The whole fp32 four-card sum of this card's values v: (p0 + p1) + (p2 + p3).
template <int N>
inline esimd::simd<float, N> quad_sum(esimd::simd<float, N> v, QuadPeers p, size_t at, size_t hop_words, uint32_t empty, uint64_t wait_cycles,
                                      uint32_t *error, uint32_t spin_backoff = 0) SYCL_ESIMD_FUNCTION {
  uint32_t *const h1_own = p.own_hop1 ? p.own_hop1 : p.own;
  const uint32_t h1_backoff = p.own_hop1 ? 0u : spin_backoff;
  const esimd::simd<float, N> pair = quad_hop<N>(v, p.partner + at, h1_own + at, empty, wait_cycles, error, h1_backoff);
  return quad_hop2<N>(pair, p, at, hop_words, empty, wait_cycles, error, spin_backoff);
}
// The bf16-wire four-card sum of this card's values v: (bf16(p0) + bf16(p1)) + (bf16(p2) + bf16(p3)).
// Hop 1 exchanges packed bf16 partials (half the mailbox words, kNanPairWord); hop 2 exchanges the fp32 pair sum so the
// bits match owner_sum<N, true>, owner_reduce_copy<..., true>, and prefill PairSplit bf16 identically.
template <int N>
inline esimd::simd<float, N> quad_sum_bf16(esimd::simd<float, N> v, QuadPeers p, size_t at, size_t hop_words, uint32_t empty, uint64_t wait_cycles,
                                           uint32_t *error, uint32_t spin_backoff = 0) SYCL_ESIMD_FUNCTION {
  uint32_t *const h1_own = p.own_hop1 ? p.own_hop1 : p.own;
  const uint32_t h1_backoff = p.own_hop1 ? 0u : spin_backoff;
  const esimd::simd<sycl::ext::oneapi::bfloat16, N> mb = v;
  mail_send_words<N / 2>(p.partner + at, pack_bf16<N>(mb), empty, kNanPairWord);
  const esimd::simd<uint32_t, N / 2> got = mail_take_words<N / 2>(h1_own + at, empty, wait_cycles, error, kNanPairWord, h1_backoff);
  const esimd::simd<float, N> pair = esimd::simd<float, N>(mb) + esimd::simd<float, N>(unpack_bf16<N>(got));
  return quad_hop2<N>(pair, p, at, hop_words, empty, wait_cycles, error, spin_backoff);
}

// v unchanged, but opaque to the compiler's floating-point rewrites: an XOR of its bits with zero,
// a runtime zero the caller passes in as a kernel argument. The build's fast floating point may reassociate a
// four-operand sum and fold a later add into it; with this the four-card sums keep the mailbox's
// (p0 + p1) + (p2 + p3), then + the shared term, exactly, in every kernel that writes them.
template <int N>
inline esimd::simd<float, N> opaque(esimd::simd<float, N> v, uint32_t zero) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, N> b = v.template bit_cast_view<uint32_t>();
  b ^= zero;
  return b.template bit_cast_view<float>();
}

// ---- a decode step's rows by owner (comm/wire.hpp) --------------------------------------------------------------------
// Every inbox one card of a four-card owner exchange touches, resolved on the host into flat scalar pointers (matching
// QuadPeers: no pointer array inside the kernel argument struct and no runtime array indexing by card or owner on the
// device, avoiding oneAPI 2026.2 IGC/ESIMD dynamic pointer-array miscompilation).
// When OwnerMail::pair_inbox is set (hybrid intra-RC topo), partner points directly to pair_inbox[card ^ 1] and
// own_pair holds pair_inbox[card] (non-null signals compact pair-inbox offsets and 0 backoff for card ^ 1).
struct OwnerBoxes {
  uint32_t *own = nullptr;       // inbox[card]
  uint32_t *partner = nullptr;   // pair_inbox[card ^ 1] when hybrid pair on, else inbox[card ^ 1]
  uint32_t *cross0 = nullptr;    // inbox[card ^ 2]
  uint32_t *cross1 = nullptr;    // inbox[card ^ 3]
  uint32_t *own_pair = nullptr;  // pair_inbox[card] when hybrid pair on; null = off
  int card = 0;
};
static_assert(kWireCardsMax == 4, "OwnerBoxes XOR peer layout assumes four cards");
static_assert(sizeof(OwnerBoxes) <= 48, "OwnerBoxes stays compact for ESIMD kernel argument payload budget");
inline OwnerBoxes owner_boxes(const OwnerMail &m) {
  OwnerBoxes b;
  b.card = m.card;
  if (m.card >= 0 && m.card < kWireCardsMax) {
    const size_t c = static_cast<size_t>(m.card);
    const bool pair = m.pair_inbox[c] != nullptr && m.pair_inbox[c ^ 1] != nullptr;
    b.own = m.inbox[c];
    b.partner = pair ? m.pair_inbox[c ^ 1] : m.inbox[c ^ 1];
    b.cross0 = m.inbox[c ^ 2];
    b.cross1 = m.inbox[c ^ 3];
    b.own_pair = pair ? m.pair_inbox[c] : nullptr;
  }
  return b;
}
// The owner sum's slot of (source card, the owner's row `own_row`) in the owner's inbox; n = the sum's columns.
inline size_t owner_sum_at(int parity, int src, int own_row, int n) SYCL_ESIMD_FUNCTION {
  return ((static_cast<size_t>(parity) * kWireCardsMax + src) * kOwnerRowsMax + own_row) * static_cast<size_t>(n);
}
// Compact slot in the hybrid intra-RC pair inbox (single sender card ^ 1 -> owner card).
inline size_t owner_sum_pair_at(int parity, int own_row, int n) SYCL_ESIMD_FUNCTION {
  return (static_cast<size_t>(parity) * kOwnerRowsMax + own_row) * static_cast<size_t>(n);
}
// One item of an owner sum: this card's fp32 partial `acc` of row r, columns [c0, c0 + N) of n. A card that does not
// own the row sends it to the owner and returns false. B16 = true sends packed bf16 words (half the link bytes, first
// N / 2 words of the fp32 slot) and rounds the owner's own partial to bf16 before summing in fp32:
// (bf16(p0) + bf16(p1)) + (bf16(p2) + bf16(p3)), bit-exact with quad_sum_bf16 and PairSplit bf16.
// The owner takes the three other cards' partials, leaves (p0 + p1) + (p2 + p3) in acc - operands by card index, each
// pair's sum opaque so the build's fast floating point cannot reassociate the four - and returns true.
template <int N, bool B16 = false>
inline bool owner_sum(esimd::simd<float, N> &acc, const OwnerBoxes &b, int r, int rows, int n, int c0, int parity, uint32_t empty, uint64_t wait_cycles,
                      uint32_t *error, uint32_t zero, uint32_t spin_backoff = 0) SYCL_ESIMD_FUNCTION {
  constexpr int W = B16 ? N / 2 : N;
  const uint32_t nan_word = B16 ? kNanPairWord : kNanWord;
  const int owner = row_owner(r, rows), own_row = r - rows * owner / kWireCardsMax;
  const int rel = owner ^ b.card;
  if (rel != 0) {
    const bool to_pair = (rel == 1 && b.own_pair != nullptr);
    uint32_t *dst_base = (rel == 1) ? b.partner : ((rel == 2) ? b.cross0 : b.cross1);
    const size_t off = to_pair ? owner_sum_pair_at(parity, own_row, n) : owner_sum_at(parity, b.card, own_row, n);
    if constexpr (B16) {
      const esimd::simd<sycl::ext::oneapi::bfloat16, N> mb = acc;
      mail_send_words<W>(dst_base + off + c0, pack_bf16<N>(mb), empty, nan_word);
    } else {
      mail_send_words<N>(dst_base + off + c0, acc.template bit_cast_view<uint32_t>().read(), empty, nan_word);
    }
    return false;
  }
  esimd::simd<float, N> p[kWireCardsMax];
#pragma unroll
  for (int s = 0; s < kWireCardsMax; ++s) {
    if (s == b.card) {
      if constexpr (B16) {
        const esimd::simd<sycl::ext::oneapi::bfloat16, N> mb = acc;
        p[s] = esimd::simd<float, N>(mb);
      } else {
        p[s] = acc;
      }
    } else {
      const bool from_pair = ((s ^ b.card) == 1 && b.own_pair != nullptr);
      uint32_t *src = from_pair ? (b.own_pair + owner_sum_pair_at(parity, own_row, n) + c0)
                                : (b.own + owner_sum_at(parity, s, own_row, n) + c0);
      esimd::simd<uint32_t, W> got = mail_take_words<W>(src, empty, wait_cycles, error, nan_word, from_pair ? 0u : spin_backoff);
      if constexpr (B16) p[s] = esimd::simd<float, N>(unpack_bf16<N>(got));
      else p[s] = got.template bit_cast_view<float>().read();
    }
  }
  acc = opaque<N>(p[0] + p[1], zero) + opaque<N>(p[2] + p[3], zero);
  return true;
}


// Symmetric INT8-g32 mailbox exchange (PairWire::i8 & MoeWire::i8).
// Per kI8Group (32) columns: c = rne(p / s) in [-127, 127] with s = bf16(absmax / 127); codes are
// sent as uint8(c + 127) (never kPairMailEmpty) plus fp32 scales. Both cards sum c*s (own) + c*s (peer)
// in fp32 (exact 7+8 mantissa bits -> bit-identical on both cards). 72 B per 64 cols vs 256 B fp32 / 128 B bf16.
inline constexpr int kI8Group = 32;
template <int COLS>
inline esimd::simd<float, COLS> exchange_i8(esimd::simd<float, COLS> acc, uint32_t *peer_slot, uint32_t *slot,
                                            uint32_t empty, uint64_t wait_cycles, uint32_t *error,
                                            uint32_t spin_backoff = 0) SYCL_ESIMD_FUNCTION {
  using bf16 = sycl::ext::oneapi::bfloat16;
  constexpr int G = kI8Group, NG = COLS / G, CW = COLS / 4, P = CW < 128 ? CW : 128;
  esimd::simd<uint32_t, CW> mine;
  esimd::simd<float, NG> scales;
  esimd::simd<float, COLS> own;
#pragma unroll
  for (int b = 0; b < NG; ++b) {
    const esimd::simd<float, G> v = acc.template select<G, 1>(b * G);
    const esimd::simd<float, 8> s8(esimd::hmax<float>(esimd::abs(v)) * (1.f / 127.f));
    const esimd::simd<bf16, 8> sb = s8;
    const esimd::simd<float, 8> sf = sb;
    const float sc = sf[0] > 0.f ? static_cast<float>(sf[0]) : 1.f;
    esimd::simd<float, G> c = esimd::rnde<float, G>(v * (1.f / sc));
    c = esimd::min<float, G>(esimd::max<float, G>(c, esimd::simd<float, G>(-127.f)), esimd::simd<float, G>(127.f));
    own.template select<G, 1>(b * G) = c * sc;
    esimd::simd<uint8_t, G> cb = esimd::convert<uint8_t>(esimd::convert<int>(c) + 127);
    mine.template select<G / 4, 1>(b * (G / 4)) = cb.template bit_cast_view<uint32_t>().read();
    scales[b] = sc;
  }
  esimd::simd<uint32_t, NG> sw = scales.template bit_cast_view<uint32_t>().read();
  esimd::simd<uint32_t, CW> got;
  esimd::simd<uint32_t, NG> gsw;
  if constexpr (COLS == 64) {
    // Pack 16 code words + 2 scale words into ONE 128-byte (32-word) cache-line LSC transaction.
    esimd::simd<uint32_t, 32> pkt(0u);
    pkt.template select<16, 1>(0) = mine;
    pkt.template select<2, 1>(16) = sw;
    mail_send<32>(peer_slot, pkt, empty, kNanWord);
    esimd::simd<uint32_t, 32> gpkt = mail_take<32>(slot, empty, wait_cycles, error, kNanWord, spin_backoff);
    got = gpkt.template select<16, 1>(0);
    gsw = gpkt.template select<2, 1>(16);
  } else {
#pragma unroll
    for (int p = 0; p < CW / P; ++p)
      mail_send<P>(peer_slot + p * P, esimd::simd<uint32_t, P>(mine.template select<P, 1>(p * P)), empty, kNanWord);
    mail_send<NG>(peer_slot + CW, sw, empty, kNanWord);
#pragma unroll
    for (int p = 0; p < CW / P; ++p)
      got.template select<P, 1>(p * P) = mail_take<P>(slot + p * P, empty, wait_cycles, error, kNanWord, spin_backoff);
    gsw = mail_take<NG>(slot + CW, empty, wait_cycles, error, kNanWord, spin_backoff);
  }
  const esimd::simd<float, NG> gs = gsw.template bit_cast_view<float>().read();
  esimd::simd<float, COLS> out;
#pragma unroll
  for (int b = 0; b < NG; ++b) {
    esimd::simd<uint32_t, G / 4> cw = got.template select<G / 4, 1>(b * (G / 4));
    const esimd::simd<uint8_t, G> cb = cw.template bit_cast_view<uint8_t>().read();
    const esimd::simd<float, G> c = esimd::convert<float>(esimd::convert<int>(cb) - 127);
    const float sc = gs[b];
    out.template select<G, 1>(b * G) = esimd::simd<float, G>(own.template select<G, 1>(b * G)) + c * sc;
  }
  return out;
}

template <int COLS>
inline esimd::simd<float, COLS> quad_sum_i8(esimd::simd<float, COLS> acc, const QuadPeers &qp, size_t at,
                                            size_t hop_words, uint32_t empty, uint64_t wait_cycles, uint32_t *error,
                                            uint32_t spin_backoff = 0) SYCL_ESIMD_FUNCTION {
  uint32_t *const h1_own = qp.own_hop1 ? qp.own_hop1 : qp.own;
  const uint32_t h1_backoff = qp.own_hop1 ? 0u : spin_backoff;
  const esimd::simd<float, COLS> pair = exchange_i8<COLS>(acc, qp.partner + at, h1_own + at, empty, wait_cycles, error, h1_backoff);
  return exchange_i8<COLS>(pair, qp.other + at + hop_words, qp.own + at + hop_words, empty, wait_cycles, error, spin_backoff);
}

}  // namespace xenithium::kernels::mail
