// Xenithium · two-card sum of fp32 partials (see wire.hpp).
#include "xenithium/kernels/comm/wire.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <sycl/ext/intel/esimd.hpp>

#include "comm/mailbox_esimd.hpp"
#include "comm/split_sum_esimd.hpp"
#include "xenithium/util/transport.hpp"

namespace xenithium::kernels {

static_assert(util::kMaxSpinBackoff < kWireLocalSlots, "XEN_SPIN_BACKOFF must not reach the wire flag bit");
namespace {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;
constexpr int kM = kPairRows;
constexpr int kCols = 64;  // columns per work-item
static_assert(kCols == split::kCols, "the split sum's operand width");

template <bool WIRE, bool B16, int COLS, bool QUAD>
class PairReduceK;

// An item's slot words go to the peer in messages of at most 128 words (the LSC
// block limit) and come back the same way. The words are their own flags (mail_send / mail_take), so a wider item is
// the same protocol on a longer contiguous run of the slot.
template <bool B16, int COLS>
inline esimd::simd<float, COLS> exchange(esimd::simd<float, COLS> acc, uint32_t *peer_slot, uint32_t *slot, uint64_t wait_cycles, uint32_t *error,
                                         uint32_t spin_backoff = 0) SYCL_ESIMD_FUNCTION {
  constexpr int W = B16 ? COLS / 2 : COLS, P = W < 128 ? W : 128;
  const uint32_t nan_word = B16 ? mail::kNanPairWord : mail::kNanWord;
  esimd::simd<float, COLS> mine_f = acc;
  esimd::simd<uint32_t, W> mine;
  if constexpr (B16) {
    const esimd::simd<bf16, COLS> mb = acc;
    mine_f = mb;
    mine = mail::pack_bf16<COLS>(mb);
  } else {
    mine = acc.template bit_cast_view<uint32_t>();
  }
#pragma unroll
  for (int p = 0; p < W / P; ++p) mail::mail_send<P>(peer_slot + p * P, esimd::simd<uint32_t, P>(mine.template select<P, 1>(p * P)), kPairMailEmpty, nan_word);
  esimd::simd<uint32_t, W> got;
#pragma unroll
  for (int p = 0; p < W / P; ++p) got.template select<P, 1>(p * P) = mail::mail_take<P>(slot + p * P, kPairMailEmpty, wait_cycles, error, nan_word, spin_backoff);
  if constexpr (B16) return mine_f + esimd::simd<float, COLS>(mail::unpack_bf16<COLS>(got));
  else return acc + got.template bit_cast_view<float>();
}

// The four-card exchange (TP4, WireQuad). Hop 1 at `at` with the partner, hop 2 at at + hop_words
// with the other pair. B16: hop 1 sends bf16(own) (the bf16 wire's operand), hop 2 the pair's fp32 sum.
template <bool B16, int COLS>
inline esimd::simd<float, COLS> exchange_quad(esimd::simd<float, COLS> acc, mail::QuadPeers p, size_t at, size_t hop_words, uint64_t wait_cycles,
                                              uint32_t *error, uint32_t spin_backoff = 0) SYCL_ESIMD_FUNCTION {
  if constexpr (B16) return mail::quad_sum_bf16<COLS>(acc, p, at, hop_words, kPairMailEmpty, wait_cycles, error, spin_backoff);
  else return mail::quad_sum<COLS>(acc, p, at, hop_words, kPairMailEmpty, wait_cycles, error, spin_backoff);
}

// One item per work-group (the peer stores want every core); B16 = the bf16
// wire: each card sends bf16(own) and both sum bf16(own) + bf16(peer) in fp32 (an all-reduce of bf16
// partials; half the bytes).
// COLS columns per item by the slot bytes an item sends (pair_cols): 64 columns at 1-2
// rows, 512 B at 3-5, 1 KiB from 6. Every element's sum is the same whatever COLS.
template <bool WIRE, bool B16, int COLS, bool QUAD = false>
sycl::event reduce(sycl::queue &q, int rows, int n, const float *part, PairWire wire, int parity, bf16 *out) {
  const int chunks = n / COLS;
  const mail::QuadPeers qp = QUAD ? mail::quad_peers(wire.quad) : mail::QuadPeers{};
  const size_t hop_words = 2ull * kM * static_cast<size_t>(n);  // (quad) hop 2's slot region after hop 1's
  uint32_t *const wire_inbox = wire.inbox;
  uint32_t *const wire_peer_inbox = wire.peer_inbox;
  uint32_t *const wire_error = wire.error;
  const uint64_t wait_cycles = wire.wait_cycles;
  const uint32_t spin_backoff = wire.spin_backoff;
  return q.parallel_for<PairReduceK<WIRE, B16, COLS, QUAD>>(
      sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(chunks)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        // a (row, chunk) grid: the ids come from the launch, not from a division by the run-time chunk count in every item
        const int r = static_cast<int>(it.get_global_id(0)), c0 = static_cast<int>(it.get_global_id(1)) * COLS;
        esimd::simd<float, COLS> acc = esimd::block_load<float, COLS>(part + static_cast<size_t>(r) * n + c0);
        if constexpr (QUAD) {
          const size_t at = (static_cast<size_t>(parity) * kM + r) * n + c0;
          acc = exchange_quad<B16, COLS>(acc, qp, at, hop_words, wait_cycles, wire_error, spin_backoff);
        } else if constexpr (WIRE) {
          const size_t at = (static_cast<size_t>(parity) * kM + r) * n + c0;  // bf16: the fp32 layout's slot, its first half used
          acc = exchange<B16, COLS>(acc, wire_peer_inbox + at, wire_inbox + at, wait_cycles, wire_error, spin_backoff);
        }
        const esimd::simd<bf16, COLS> o = acc;
        o.copy_to(out + static_cast<size_t>(r) * n + c0);
      });
}

// The int8 wire (PairWire::i8). Per kI8Group columns a card rounds its partial to 8-bit codes
// c = rne(p / s) in [-127, 127] with s = bf16(absmax / 127), sends the codes (as c + 127: no word is the empty pattern)
// and the scales (one fp32 word each), and both cards sum c x s (own) + c x s (peer) in fp32. A code times a bf16 scale
// is exact in fp32 (7 + 8 mantissa bits), so both cards add the same two values: the same bits on both. An item's slot
// (COLS words of the fp32 layout) holds its COLS / 4 code words, then its COLS / kI8Group scale words: 72 bytes per 64
// columns against the bf16 wire's 128. COLS by the rows (pair_cols_i8).
template <int COLS>
inline esimd::simd<float, COLS> exchange_i8(esimd::simd<float, COLS> acc, uint32_t *peer_slot, uint32_t *slot,
                                            uint64_t wait_cycles, uint32_t *error, uint32_t spin_backoff = 0) SYCL_ESIMD_FUNCTION {
  return mail::exchange_i8<COLS>(acc, peer_slot, slot, kPairMailEmpty, wait_cycles, error, spin_backoff);
}

template <int COLS>
class PairReduceI8K;
template <int COLS>
sycl::event reduce_i8(sycl::queue &q, int rows, int n, const float *part, PairWire wire, int parity, bf16 *out) {
  const int chunks = n / COLS;
  uint32_t *const wire_inbox = wire.inbox;
  uint32_t *const wire_peer_inbox = wire.peer_inbox;
  uint32_t *const wire_error = wire.error;
  const uint64_t wait_cycles = wire.wait_cycles;
  const uint32_t spin_backoff = wire.spin_backoff;
  return q.parallel_for<PairReduceI8K<COLS>>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(chunks)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(it.get_global_id(0)), c0 = static_cast<int>(it.get_global_id(1)) * COLS;  // a (row, chunk) grid
    esimd::simd<float, COLS> acc = esimd::block_load<float, COLS>(part + static_cast<size_t>(r) * n + c0);
    const size_t at = (static_cast<size_t>(parity) * kM + r) * n + c0;
    acc = exchange_i8<COLS>(acc, wire_peer_inbox + at, wire_inbox + at, wait_cycles, wire_error, spin_backoff);
    const esimd::simd<bf16, COLS> o = acc;
    o.copy_to(out + static_cast<size_t>(r) * n + c0);
  });
}

// Symmetric 2-hop INT8-g32 four-card mailbox all-reduce (TP4 WireQuad).
// Hop 1 exchanges INT8-g32 partials with intra-RC partner (card ^ 1, using hop1_inbox when set: 72 B vs 128 B bf16);
// hop 2 exchanges INT8-g32 pair sums across RC (card ^ 2: 72 B vs 256 B fp32 -> -72% cross-RC traffic, -62.5% total).
// Both hops add exact bf16-scaled int8 products in fp32, so all 4 cards produce identical bits.
template <int COLS>
class PairReduceI8QuadK;
template <int COLS>
sycl::event reduce_i8_quad(sycl::queue &q, int rows, int n, const float *part, PairWire wire, int parity, bf16 *out) {
  const int chunks = n / COLS;
  const mail::QuadPeers qp = mail::quad_peers(wire.quad);
  const size_t hop_words = 2ull * kM * static_cast<size_t>(n);
  uint32_t *const wire_error = wire.error;
  const uint64_t wait_cycles = wire.wait_cycles;
  const uint32_t spin_backoff = wire.spin_backoff;
  return q.parallel_for<PairReduceI8QuadK<COLS>>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(chunks)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(it.get_global_id(0)), c0 = static_cast<int>(it.get_global_id(1)) * COLS;
    esimd::simd<float, COLS> acc = esimd::block_load<float, COLS>(part + static_cast<size_t>(r) * n + c0);
    const size_t at = (static_cast<size_t>(parity) * kM + r) * n + c0;
    uint32_t *const h1_own = qp.own_hop1 ? qp.own_hop1 : qp.own;
    const uint32_t h1_backoff = qp.own_hop1 ? 0u : spin_backoff;
    const esimd::simd<float, COLS> pair = exchange_i8<COLS>(acc, qp.partner + at, h1_own + at, wait_cycles, wire_error, h1_backoff);
    const esimd::simd<float, COLS> sum = exchange_i8<COLS>(pair, qp.other + at + hop_words, qp.own + at + hop_words, wait_cycles, wire_error, spin_backoff);
    const esimd::simd<bf16, COLS> o = sum;
    o.copy_to(out + static_cast<size_t>(r) * n + c0);
  });
}

template <bool WIRE, bool B16, int COLS, bool QUAD>
class PairRowsK;

// B16 (PairRowsWire::bf16): each card sends bf16(own) packed two per word (half the mailbox words) and both
// sum bf16(own) + bf16(peer) in fp32, as the decode's bf16 wire.
// COLS by the slot bytes per item (pair_cols), one item per work-group.
template <bool WIRE, bool B16, int COLS, bool QUAD = false>
sycl::event reduce_rows(sycl::queue &q, int m, int n, const float *part, PairRowsWire wire, int parity, bf16 *out) {
  const int chunks = n / COLS;
  const size_t wg = COLS == kCols && chunks % 8 == 0 ? 8 : 1;
  const mail::QuadPeers qp = QUAD ? mail::quad_peers(wire.quad) : mail::QuadPeers{};
  const int wire_rows_max = wire.rows_max, wire_n_max = wire.n_max;
  const size_t hop_words = 2ull * wire_rows_max * static_cast<size_t>(wire_n_max);  // (quad) hop 2's slot region
  uint32_t *const wire_inbox = wire.inbox;
  uint32_t *const wire_peer_inbox = wire.peer_inbox;
  uint32_t *const wire_error = wire.error;
  const uint64_t wait_cycles = wire.wait_cycles;
  const uint32_t spin_backoff = wire.spin_backoff;
  return q.parallel_for<PairRowsK<WIRE, B16, COLS, QUAD>>(
      sycl::nd_range<2>({static_cast<size_t>(m), static_cast<size_t>(chunks)}, {1, wg}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(it.get_global_id(0)), c0 = static_cast<int>(it.get_global_id(1)) * COLS;  // a (row, chunk) grid
        esimd::simd<float, COLS> acc = esimd::block_load<float, COLS>(part + static_cast<size_t>(r) * n + c0);
        if constexpr (QUAD) {
          const size_t at = (static_cast<size_t>(parity) * wire_rows_max + r) * wire_n_max + c0;
          acc = exchange_quad<B16, COLS>(acc, qp, at, hop_words, wait_cycles, wire_error, spin_backoff);
        } else if constexpr (WIRE) {
          const size_t at = (static_cast<size_t>(parity) * wire_rows_max + r) * wire_n_max + c0;  // bf16: the fp32 slot, its first half used
          acc = exchange<B16, COLS>(acc, wire_peer_inbox + at, wire_inbox + at, wait_cycles, wire_error, spin_backoff);
        }
        const esimd::simd<bf16, COLS> o = acc;
        o.copy_to(out + static_cast<size_t>(r) * n + c0);
      });
}

// ---- split ----
class PairFlagK;
class PairWaitK;
template <bool ADD, bool B16, int W, bool L2_UC>
class PairSumK;
template <bool ADD, bool B16, int W, bool L2_UC>
class QuadSumK;  // the four-card owner sum
class QuadWaitK;  // the wait for the other cards' flag lines
constexpr int kSumCols = 256;  // the split sum's columns per item
using split::kPeerLd;
using split::kPeerLdUc;
constexpr auto kFlagUc = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                           esimd::alignment<16>};
class PairSendBf16K;
class QuadSendBf16K;
class OwnerSendBf16StageK;

// One word of the peer's (or shared host) flag line = seq, after this queue's earlier copies (in order).
sycl::event flag_store(sycl::queue &q, uint32_t *peer_line, uint32_t seq) {
  return q.parallel_for<PairFlagK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
    esimd::block_store<uint32_t, 4>(peer_line, esimd::simd<uint32_t, 4>(seq), kFlagUc);
  });
}
// One work-item spins until this card's (or partner's host) flag line holds seq (bounded: error + give up), so the
// kernels after it on the in-order queue see the peer's copy (one item polls the line, not every
// item of the sum kernel). span (diagnostic): null, or [entry, exit] rdtsc of this wait.
sycl::event flag_wait(sycl::queue &q, const uint32_t *line, uint32_t seq, uint64_t wait_cycles, uint32_t *error, uint64_t *span = nullptr,
                      bool host_staged = false, uint32_t spin_backoff = 0) {
  return q.parallel_for<PairWaitK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    esimd::simd<uint32_t, 4> v = host_staged ? esimd::block_load<uint32_t, 4>(line, split::kLineUc) : esimd::block_load<uint32_t, 4>(line, mail::kUc);
    const uint64_t t0 = esimd::rdtsc();
    uint32_t delay = 0;
    while (v[0] != seq) {
      mail::spin_pause(delay, spin_backoff);
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
      v = host_staged ? esimd::block_load<uint32_t, 4>(line, split::kLineUc) : esimd::block_load<uint32_t, 4>(line, mail::kUc);
      if (v[0] != seq && esimd::rdtsc() - t0 > wait_cycles) {
        error[0] = 1u;
        break;
      }
    }
    if (host_staged) esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
    if (span) {
      esimd::simd<uint64_t, 2> s;
      s[0] = t0;
      s[1] = esimd::rdtsc();
      s.copy_to(span);
    }
  });
}

// Four cards: spin until every other card's flag line (peer: base + 4 s; host-staged: base + 16 s) holds seq, one line
// after the other (bounded: error + give up); span: [entry, exit] of the whole wait.
sycl::event flag_wait_others(sycl::queue &q, const uint32_t *base, int card, int cards, uint32_t seq, uint64_t wait_cycles, uint32_t *error,
                             uint64_t *span = nullptr, bool host_staged = false, uint32_t spin_backoff = 0) {
  return q.parallel_for<QuadWaitK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    const uint64_t t0 = split::wait_flag_lines(base, card, cards, seq, wait_cycles, error, host_staged, spin_backoff);
    if (span) split::write_span(span, t0);
  });
}

class StampK;
}  // namespace

sycl::event stamp(sycl::queue &q, uint64_t *at) {
  return q.parallel_for<StampK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    esimd::simd<uint64_t, 1> v(esimd::rdtsc());
    v.copy_to(at);
  });
}

namespace {
}  // namespace

size_t pair_split_recv_elems(int rows_max, int n_max, int cards) {
  if (cards <= 2) return static_cast<size_t>((rows_max + 1) / 2) * n_max;
  return static_cast<size_t>(cards) * ((rows_max + cards - 1) / cards) * n_max;  // a slot per source card
}
size_t pair_split_host_part_elems(int rows_max, int n_max, int cards) {
  if (cards <= 2) return static_cast<size_t>((rows_max + 1) / 2) * n_max;  // peer's half
  return static_cast<size_t>(rows_max) * n_max;  // non-own rows staged in place
}
size_t pair_split_stage_elems(int rows_max, int n_max, int cards) {
  return cards <= 2 ? pair_split_recv_elems(rows_max, n_max) : static_cast<size_t>(rows_max) * n_max;  // (four: rows in place)
}

class PairSeqTabK;
sycl::event pair_split_seq_tab_init(sycl::queue &q, uint32_t *tab) {
  return q.parallel_for<PairSeqTabK>(sycl::range<1>(kPairSplitSeqs * 4), [=](sycl::id<1> i) { tab[i[0]] = static_cast<uint32_t>(i[0] / 4); });
}

void pair_split_owner_rows(int card, int m, int *lo, int *hi, int cards) {
  if (cards <= 2) {
    *lo = card == 0 ? 0 : m / 2;
    *hi = card == 0 ? m / 2 : m;
    return;
  }
  *lo = m * card / cards;
  *hi = m * (card + 1) / cards;
}

namespace {
void check_split(int m, int n, const PairSplit &sp) {
  if (m < 1 || n % kCols) throw std::invalid_argument("pair_split_rows: shape");
  if (sp.cards != 2 && sp.cards != kWireCardsMax) throw std::invalid_argument("pair_split_rows: two or four cards");
  if (sp.host) {
    bool ok = sp.card >= 0 && sp.card < sp.cards && sp.flags && sp.error && n <= sp.n_max && m <= sp.rows_max && (!sp.bf16 || (sp.stage && n % kSumCols == 0));
    for (int s = 0; ok && s < SplitHost::kSlots; ++s)
      for (int c = 0; ok && c < sp.cards; ++c) ok = sp.host->part[s][c] != nullptr;
    if (!ok) throw std::invalid_argument("pair_split_rows: host-staged split buffers (flags, error, part staging, card index)");
    return;
  }
  if (sp.cards == kWireCardsMax) {
    bool named = sp.card >= 0 && sp.card < kWireCardsMax;
    for (int c = 0; c < kWireCardsMax; ++c) named = named && sp.recv_of[c] && sp.flags_of[c];
    if (!named || !sp.recv || !sp.flags || !sp.error || n > sp.n_max || m > sp.rows_max || (sp.bf16 && (!sp.stage || n % kSumCols)))
      throw std::invalid_argument("pair_split_rows: four-card split buffers (every card's recv and flags, this card's index)");
    return;
  }
  if (!sp.recv || !sp.flags || !sp.peer_flags || !sp.peer_recv || !sp.error || n > sp.n_max || m > sp.rows_max || (sp.bf16 && (!sp.stage || n % kSumCols)))
    throw std::invalid_argument("pair_split_rows: split buffers");
}
// rows [lo, hi) of part as bf16 into the same rows of st (the bf16 wire's stage; n % 256 == 0)
sycl::event to_bf16(sycl::queue &q, const float *part, bf16 *st, int lo, int hi, int n) {
  const size_t items = static_cast<size_t>(hi - lo) * n / (4 * kCols);
  const float *src = part + static_cast<size_t>(lo) * n;
  bf16 *dst = st + static_cast<size_t>(lo) * n;
  return q.parallel_for<QuadSendBf16K>(sycl::nd_range<1>(items, items % 16 == 0 ? 16 : 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t base = it.get_global_id(0) * (4 * kCols);
    esimd::simd<float, kCols> v[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) v[p] = esimd::block_load<float, kCols>(src + base + p * kCols);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const esimd::simd<bf16, kCols> w = v[p];
      w.copy_to(dst + base + p * kCols);
    }
  });
}
// Generic rows [lo, hi) of part -> bf16 into st for any n % kCols == 0 (peer owner_reduce_copy bf16 staging).
sycl::event to_bf16_rows(sycl::queue &q, const float *part, bf16 *st, int lo, int hi, int n) {
  if (n % (4 * kCols) == 0) return to_bf16(q, part, st, lo, hi, n);
  const size_t items = static_cast<size_t>(hi - lo) * n / kCols;
  const float *src = part + static_cast<size_t>(lo) * n;
  bf16 *dst = st + static_cast<size_t>(lo) * n;
  return q.parallel_for<OwnerSendBf16StageK>(sycl::nd_range<1>(items, items % 16 == 0 ? 16 : 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t base = it.get_global_id(0) * kCols;
    const esimd::simd<float, kCols> v = esimd::block_load<float, kCols>(src + base);
    const esimd::simd<bf16, kCols> w = v;
    w.copy_to(dst + base);
  });
}
// a source card's slot in a four-card recv
size_t quad_slot(const PairSplit &sp, int src) { return static_cast<size_t>(src) * ((sp.rows_max + sp.cards - 1) / sp.cards) * sp.n_max; }
// The flag after a copy: on the side queue a 16-byte copy of the table's line (the copy engine, in
// order after the data's copy); on the compute queue the store kernel.
// after (side only): an event of another queue the copy follows.
sycl::event flag_after(sycl::queue &q, uint32_t *peer_line, uint32_t seq, bool side, const uint32_t *tab, const sycl::event *after = nullptr) {
  if (!side) return flag_store(q, peer_line, seq);
  return after ? q.memcpy(peer_line, tab + static_cast<size_t>(seq) * 4, 16, *after) : q.memcpy(peer_line, tab + static_cast<size_t>(seq) * 4, 16);
}

}  // namespace

sycl::event pair_split_send(sycl::queue &q, sycl::queue *side, int card, int m, int n, const float *part, const PairSplit &sp, uint32_t seq) {
  check_split(m, n, sp);
  if (seq == 0 || seq >= kPairSplitSeqs || (side && !sp.seq_tab)) throw std::invalid_argument("pair_split_send: seq / its table");
  if (sp.cards == kWireCardsMax) {  // every other card's rows into its recv slot `card`, then its flag line
    if (card != sp.card) throw std::invalid_argument("pair_split_send: the card is not the split's");
    int lo = 0, hi = 0;
    pair_split_owner_rows(card, m, &lo, &hi, sp.cards);
    sycl::queue &cq = side ? *side : q;
    if (sp.bf16) {  // the other cards' rows as bf16 into the stage (same rows)
      if (lo > 0) to_bf16(q, part, sp.stage, 0, lo, n);
      if (hi < m) to_bf16(q, part, sp.stage, hi, m, n);
    }
    // The copies follow everything on q so far through the first copy's own wait list, not through a
    // barrier on the side queue: behind such a barrier q's next kernel does not start until the side queue has finished
    // its earlier copies, whatever they are, so a send submitted while the previous lane's copies are on the link
    // would stall the compute queue for their rest.
    sycl::event after;
    bool after_open = side != nullptr;
    if (side) after = q.ext_oneapi_submit_barrier();
    sycl::event e;
    if (sp.host) {
      // Host-staged: copy non-own rows [0, lo) and [hi, m) directly into this card's double-buffered host-pinned
      // partial buffer (1 D2H copy for cards 0 & 3, 2 for cards 1 & 2; 6 total vs 12 peer copies), then raise 1 host flag.
      const int slot = sp.host->part_slot(seq);
      const size_t elem_bytes = sp.bf16 ? 2 : 4;
      const auto *src_base = sp.bf16 ? reinterpret_cast<const std::byte *>(sp.stage) : reinterpret_cast<const std::byte *>(part);
      auto *dst_base = reinterpret_cast<std::byte *>(sp.host->part[slot][card]);
      if (lo > 0) {
        const size_t bytes = static_cast<size_t>(lo) * n * elem_bytes;
        e = after_open ? cq.memcpy(dst_base, src_base, bytes, after) : cq.memcpy(dst_base, src_base, bytes);
        after_open = false;
      }
      if (hi < m) {
        const size_t off = static_cast<size_t>(hi) * n * elem_bytes;
        const size_t bytes = static_cast<size_t>(m - hi) * n * elem_bytes;
        e = after_open ? cq.memcpy(dst_base + off, src_base + off, bytes, after) : cq.memcpy(dst_base + off, src_base + off, bytes);
        after_open = false;
      }
      flag_after(cq, sp.flags + kPairSplitHostRecvWord + 16 * card, seq, side != nullptr, sp.seq_tab, after_open ? &after : nullptr);
      return e;
    }
    // card + 1, + 2, + 3 (pair_split_send_order): no card is every sender's last
    for (int k = 1; k < sp.cards; ++k) {
      const int d = pair_split_send_order(card, k, sp.cards);
      int r0 = 0, r1 = 0;
      pair_split_owner_rows(d, m, &r0, &r1, sp.cards);
      if (r1 > r0) {
        const void *src = sp.bf16 ? static_cast<const void *>(sp.stage + static_cast<size_t>(r0) * n) : static_cast<const void *>(part + static_cast<size_t>(r0) * n);
        void *dst = sp.bf16 ? static_cast<void *>(reinterpret_cast<bf16 *>(sp.recv_of[d]) + quad_slot(sp, card)) : static_cast<void *>(sp.recv_of[d] + quad_slot(sp, card));
        const size_t bytes = static_cast<size_t>(r1 - r0) * n * (sp.bf16 ? 2 : 4);
        e = after_open ? cq.memcpy(dst, src, bytes, after) : cq.memcpy(dst, src, bytes);
        after_open = false;
      }
      flag_after(cq, sp.flags_of[d] + kPairSplitRecvWord + 4 * card, seq, side != nullptr, sp.seq_tab, after_open ? &after : nullptr);
      after_open = false;
    }
    return e;
  }
  if (sp.host && card != sp.card) throw std::invalid_argument("pair_split_send: the card is not the split's");
  int lo = 0, hi = 0;
  pair_split_owner_rows(1 - card, m, &lo, &hi);  // the peer's rows
  sycl::queue &cq = side ? *side : q;
  sycl::event e;
  if (side && !(sp.bf16 && hi > lo)) side->ext_oneapi_submit_barrier({q.ext_oneapi_submit_barrier()});  // after everything on q so far
  if (sp.bf16 && hi > lo) {  // the peer's rows as bf16 into the stage first (on q, after their producer), then half the bytes
    const size_t items = static_cast<size_t>(hi - lo) * n / (4 * kCols);  // 256 columns per item (n % 256 == 0: check_split)
    const float *src = part + static_cast<size_t>(lo) * n;
    bf16 *st = sp.stage;
    const sycl::event cv = q.parallel_for<PairSendBf16K>(sycl::nd_range<1>(items, items % 16 == 0 ? 16 : 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const size_t base = it.get_global_id(0) * (4 * kCols);
      esimd::simd<float, kCols> v[4];
#pragma unroll
      for (int p = 0; p < 4; ++p) v[p] = esimd::block_load<float, kCols>(src + base + p * kCols);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const esimd::simd<bf16, kCols> w = v[p];
        w.copy_to(st + base + p * kCols);
      }
    });
    if (side) side->ext_oneapi_submit_barrier({cv});
  }
  void *dst = sp.host ? static_cast<void *>(sp.host->part[sp.host->part_slot(seq)][card]) : static_cast<void *>(sp.peer_recv);
  if (hi > lo) {
    if (sp.bf16)
      e = cq.memcpy(dst, sp.stage, static_cast<size_t>(hi - lo) * n * 2);
    else
      e = cq.memcpy(dst, part + static_cast<size_t>(lo) * n, static_cast<size_t>(hi - lo) * n * 4);
  }
  uint32_t *flag_line = sp.host ? sp.flags + kPairSplitHostRecvWord + 16 * card : sp.peer_flags + kPairSplitRecvWord;
  flag_after(cq, flag_line, seq, side != nullptr, sp.seq_tab);
  return e;
}

namespace {
// Card sp.card's operands of the four-card owner sum (no checks: the callers make them).
QuadOwnerSum owner_sum_of(int m, int n, const float *part, bf16 *out, const PairSplit &sp, uint32_t seq, const PairSplitAdd *add) {
  int r0 = 0, r1 = 0;
  pair_split_owner_rows(sp.card, m, &r0, &r1, sp.cards);
  QuadOwnerSum os;
  const size_t at = static_cast<size_t>(r0) * n;
  os.own = part + at;
  if (sp.host) {
    const int slot = sp.host->part_slot(seq);
    for (int s = 0; s < sp.cards; ++s)
      os.slot[s] = sp.bf16 ? reinterpret_cast<const float *>(reinterpret_cast<const bf16 *>(sp.host->part[slot][s]) + at)
                           : sp.host->part[slot][s] + at;
    os.recv_flags = sp.flags + kPairSplitHostRecvWord;
    os.host_staged = true;
  } else {
    for (int s = 0; s < sp.cards; ++s)  // (bf16 wire: bf16 slots at the same element offsets, as the sender writes them)
      os.slot[s] = sp.bf16 ? reinterpret_cast<const float *>(reinterpret_cast<const bf16 *>(sp.recv) + quad_slot(sp, s)) : sp.recv + quad_slot(sp, s);
    os.recv_flags = sp.flags + kPairSplitRecvWord;
    os.host_staged = false;
  }
  if (add) os.add_p = add->p + at, os.add_scale = add->scale + r0;
  os.out = out + at;
  os.card = sp.card, os.rows = r1 - r0, os.n = n;
  os.seq = seq;
  os.bf16 = sp.bf16;
  os.wait_cycles = sp.wait_cycles;
  os.error = sp.error;
  os.wait_span = sp.wait_span;
  os.spin_backoff = sp.spin_backoff;
  return os;
}

// pair_split_finish for four cards (PairSplit::cards 4).
PairSplitEvents quad_split_finish(sycl::queue *const q[], sycl::queue *const side[], int m, int n, const float *const part[], bf16 *const out[],
                                  const PairSplit sp[], uint32_t seq, const PairSplitAdd *add, SplitRows rows) {
  constexpr int C = kWireCardsMax;
  const bool host_staged = sp[0].host != nullptr;
  for (int c = 0; c < C; ++c) {
    check_split(m, n, sp[c]);
    if (sp[c].cards != C || sp[c].card != c) throw std::invalid_argument("pair_split_finish: four cards in order");
    if (sp[c].host != sp[0].host) throw std::invalid_argument("pair_split_finish: every card must share the same SplitHost");
    if (host_staged && sp[c].flags != sp[0].flags) throw std::invalid_argument("pair_split_finish: every host-staged card must share the same flag block");
    if (seq == 0 || seq >= kPairSplitSeqs || (side && side[c] && !sp[c].seq_tab)) throw std::invalid_argument("pair_split_finish: seq / its table");
  }
  int share_slot = 0;
  if (host_staged && rows != SplitRows::owner) {
    const size_t row_bytes = static_cast<size_t>(n) * sizeof(bf16);
    const size_t need = static_cast<size_t>(m) * row_bytes;
    if (!sp[0].host->share[0] || !sp[0].host->share[1] || need > sp[0].host->share_bytes)
      throw std::invalid_argument("pair_split_finish: host-staged share buffer too small");
    share_slot = sp[0].host->share_slot(seq);
    SplitHost::PendingShare &ps = sp[0].host->pending[share_slot];
    ps.seq = seq;
    ps.m = m;
    ps.tail = 0;
    ps.n_sets = 1;
    ps.sets[0].row_bytes = row_bytes;
    ps.sets[0].host_off = 0;
    for (int c = 0; c < C; ++c) ps.sets[0].bufs[c] = out[c];
  }
  PairSplitEvents ev;
  for (int c = 0; c < C; ++c) {
    int r0 = 0, r1 = 0;
    pair_split_owner_rows(c, m, &r0, &r1, C);
    const int rn = r1 - r0;
    ev.recv[c] = flag_wait_others(*q[c], sp[c].flags + (host_staged ? kPairSplitHostRecvWord : kPairSplitRecvWord), c, C, seq, sp[c].wait_cycles,
                                  sp[c].error, sp[c].wait_span, host_staged, sp[c].spin_backoff);
    sycl::queue &cq = side && side[c] ? *side[c] : *q[c];
    if (rn > 0) {
      const QuadOwnerSum os = owner_sum_of(m, n, part[c], out[c], sp[c], seq, add ? &add[c] : nullptr);
      const float *a = os.own;
      const float *b0 = os.slot[0], *b1 = os.slot[1], *b2 = os.slot[2], *b3 = os.slot[3];
      bf16 *o = os.out;
      const float *ap = os.add_p, *as = os.add_scale;
      const int own = c;
      const uint32_t opaque0 = static_cast<uint32_t>(m < 0);  // 0 (m >= 1): a kernel argument, unknown to the compiler
      // (p0 + p1) + (p2 + p3) per element, the four-card mailbox's order (bf16 wire: each p bf16, the sums fp32)
      auto body = [&](auto ADD, auto B16, auto WIDE, auto L2UC) {
        constexpr bool kAdd = decltype(ADD)::value, kB16 = decltype(B16)::value, kL2Uc = decltype(L2UC)::value;
        constexpr int kW = decltype(WIDE)::value ? kSumCols : kCols, kP = kW / kCols;
        const int wch = n / kW;
        const size_t items = static_cast<size_t>(rn) * wch;
        const size_t wg = items % 16 == 0 ? 16 : 1;
        ev.sum[c] = q[c]->parallel_for<QuadSumK<kAdd, kB16, kW, kL2Uc>>(sycl::nd_range<1>(items, wg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const size_t id = it.get_global_id(0);
          const int r = static_cast<int>(id / wch);
          const size_t base = static_cast<size_t>(r) * n + (id % wch) * kW;
          const float *const b[kWireCardsMax] = {b0, b1, b2, b3};
#pragma unroll
          for (int p = 0; p < kP; ++p) {
            const size_t off = base + p * kCols;
            const esimd::simd<bf16, kCols> v = split::owner_value<kAdd, kB16, kL2Uc>(own, a, b, ap, kAdd ? as[r] : 0.f, off, opaque0);
            v.copy_to(o + off);
          }
        });
      };
      auto run = [&](auto ADD, auto B16) {
        auto run_w = [&](auto WIDE) { host_staged ? body(ADD, B16, WIDE, std::true_type{}) : body(ADD, B16, WIDE, std::false_type{}); };
        if (n % kSumCols == 0) run_w(std::true_type{});
        else run_w(std::false_type{});
      };
      if (add) {
        sp[c].bf16 ? run(std::true_type{}, std::true_type{}) : run(std::true_type{}, std::false_type{});
      } else {
        sp[c].bf16 ? run(std::false_type{}, std::true_type{}) : run(std::false_type{}, std::false_type{});
      }
      if (rows == SplitRows::owner) continue;  // the sum stays with its owner
      if (&cq != q[c]) cq.ext_oneapi_submit_barrier({ev.sum[c]});
      if (host_staged) {
        // 1 D2H copy of this card's own rows into shared host staging (instead of 3 peer copies)
        bf16 *stage_dst = static_cast<bf16 *>(sp[c].host->share[share_slot]) + static_cast<size_t>(r0) * n;
        ev.back[c] = cq.memcpy(stage_dst, o, static_cast<size_t>(rn) * n * sizeof(bf16));
      } else {
        for (int k = 1; k < C; ++k) {  // (rotated as the sends)
          const int d = pair_split_send_order(c, k, C);
          ev.back[c] = cq.memcpy(out[d] + static_cast<size_t>(r0) * n, o, static_cast<size_t>(rn) * n * 2);
        }
      }
    } else if (rows == SplitRows::owner) {
      continue;
    } else if (&cq != q[c]) {
      cq.ext_oneapi_submit_barrier({q[c]->ext_oneapi_submit_barrier()});
    }
    if (host_staged) {
      flag_after(cq, sp[c].flags + kPairSplitHostOutWord + 16 * c, seq, &cq != q[c], sp[c].seq_tab);
    } else {
      for (int k = 1; k < C; ++k) flag_after(cq, sp[c].flags_of[pair_split_send_order(c, k, C)] + kPairSplitOutWord + 4 * c, seq, &cq != q[c], sp[c].seq_tab);
    }
  }
  if (rows == SplitRows::all)
    for (int c = 0; c < C; ++c) ev.done[c] = pair_split_wait(*q[c], sp[c], seq);
  return ev;
}
}  // namespace

QuadOwnerSum pair_split_owner_sum(int m, int n, const float *part, bf16 *out, const PairSplit &sp, uint32_t seq, const PairSplitAdd *add) {
  check_split(m, n, sp);
  if (sp.cards != kWireCardsMax) throw std::invalid_argument("pair_split_owner_sum: four cards");
  if (seq == 0 || seq >= kPairSplitSeqs) throw std::invalid_argument("pair_split_owner_sum: seq");
  if (!part || !out || (!sp.host && !sp.recv) || !sp.flags || !sp.error || (add && (!add->p || !add->scale)))
    throw std::invalid_argument("pair_split_owner_sum: the partial, out, recv, flags, error word and the add term's buffers");
  const uint32_t *rf = sp.flags + (sp.host ? kPairSplitHostRecvWord : kPairSplitRecvWord);
  if (reinterpret_cast<uintptr_t>(rf) % 64)  // a consumer polls the four lines in one load
    throw std::invalid_argument("pair_split_owner_sum: the recv flag lines must start a 64-byte line");
  return owner_sum_of(m, n, part, out, sp, seq, add);
}

PairSplitEvents pair_split_finish(sycl::queue *const q[2], sycl::queue *const side[2], int m, int n, const float *const part[2], bf16 *const out[2], const PairSplit sp[2],
                                  uint32_t seq, const PairSplitAdd *add, SplitRows rows) {
  if (sp[0].cards == kWireCardsMax) return quad_split_finish(q, side, m, n, part, out, sp, seq, add, rows);
  const bool host_staged = sp[0].host != nullptr;
  for (int c = 0; c < 2; ++c) {
    check_split(m, n, sp[c]);
    if (sp[c].host != sp[0].host) throw std::invalid_argument("pair_split_finish: both cards must share the same SplitHost");
    if (host_staged && sp[c].flags != sp[0].flags) throw std::invalid_argument("pair_split_finish: both host-staged cards must share the same flag block");
    if (host_staged && sp[c].card != c) throw std::invalid_argument("pair_split_finish: two cards in order");
    if (seq == 0 || seq >= kPairSplitSeqs || (side && side[c] && !sp[c].seq_tab)) throw std::invalid_argument("pair_split_finish: seq / its table");
  }
  const int part_slot = host_staged ? sp[0].host->part_slot(seq) : 0;
  int share_slot = 0;
  if (host_staged && rows != SplitRows::owner) {
    const size_t row_bytes = static_cast<size_t>(n) * sizeof(bf16);
    const size_t need = static_cast<size_t>(m) * row_bytes;
    if (!sp[0].host->share[0] || !sp[0].host->share[1] || need > sp[0].host->share_bytes)
      throw std::invalid_argument("pair_split_finish: host-staged share buffer too small");
    share_slot = sp[0].host->share_slot(seq);
    SplitHost::PendingShare &ps = sp[0].host->pending[share_slot];
    ps.seq = seq;
    ps.m = m;
    ps.tail = 0;
    ps.n_sets = 1;
    ps.sets[0].row_bytes = row_bytes;
    ps.sets[0].host_off = 0;
    for (int c = 0; c < 2; ++c) ps.sets[0].bufs[c] = out[c];
  }
  PairSplitEvents ev;
  // each card waits for the peer's rows, finishes its own (bf16(own + peer), then + add), copies them
  // into the peer's out (or host staging) and flags that
  for (int c = 0; c < 2; ++c) {
    int r0 = 0, r1 = 0;
    pair_split_owner_rows(c, m, &r0, &r1);
    const int rn = r1 - r0;
    const uint32_t *wait_line = host_staged ? sp[c].flags + kPairSplitHostRecvWord + 16 * (1 - c) : sp[c].flags + kPairSplitRecvWord;
    ev.recv[c] = flag_wait(*q[c], wait_line, seq, sp[c].wait_cycles, sp[c].error, sp[c].wait_span, host_staged, sp[c].spin_backoff);
    sycl::queue &cq = side && side[c] ? *side[c] : *q[c];
    if (rn > 0) {
      const float *a = part[c] + static_cast<size_t>(r0) * n;
      const float *b = host_staged ? sp[c].host->part[part_slot][1 - c] : sp[c].recv;
      bf16 *o = out[c] + static_cast<size_t>(r0) * n;
      const float *ap = add ? add[c].p + static_cast<size_t>(r0) * n : nullptr;
      const float *as = add ? add[c].scale + r0 : nullptr;
      // 256 columns per item in work-groups of 16; peer mode reads past L1 only, host-staged reads past L1+L2 (kPeerLdUc).
      auto body = [&](auto ADD, auto B16, auto WIDE, auto L2UC) {
        constexpr bool kAdd = decltype(ADD)::value, kB16 = decltype(B16)::value, kL2Uc = decltype(L2UC)::value;
        constexpr int kW = decltype(WIDE)::value ? kSumCols : kCols, kP = kW / kCols;
        const int wch = n / kW;
        const size_t items = static_cast<size_t>(rn) * wch;
        const size_t wg = items % 16 == 0 ? 16 : 1;
        ev.sum[c] = q[c]->parallel_for<PairSumK<kAdd, kB16, kW, kL2Uc>>(sycl::nd_range<1>(items, wg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const size_t id = it.get_global_id(0);
          const int r = static_cast<int>(id / wch);
          const size_t base = static_cast<size_t>(r) * n + (id % wch) * kW;
          esimd::simd<float, kCols> acc[kP];
#pragma unroll
          for (int p = 0; p < kP; ++p) acc[p] = esimd::block_load<float, kCols>(a + base + p * kCols);
#pragma unroll
          for (int p = 0; p < kP; ++p) {
            const size_t off = base + p * kCols;
            if constexpr (kB16) {  // bf16(own) + bf16(peer) in fp32, as the decode's bf16 wire (both rows' halves alike)
              const esimd::simd<bf16, kCols> mine = acc[p];
              const esimd::simd<uint32_t, kCols / 2> got =
                  split::peer_load<kL2Uc, uint32_t, kCols / 2>(reinterpret_cast<const uint32_t *>(b) + off / 2);
              acc[p] = esimd::simd<float, kCols>(mine) + esimd::simd<float, kCols>(mail::unpack_bf16<kCols>(got));
            } else {
              acc[p] = acc[p] + split::peer_load<kL2Uc, float, kCols>(b + off);
            }
            if constexpr (kAdd) {
              const esimd::simd<float, kCols> pv = esimd::block_load<float, kCols>(ap + off);
              acc[p] = pv * as[r] + acc[p];
            }
          }
#pragma unroll
          for (int p = 0; p < kP; ++p) {
            const esimd::simd<bf16, kCols> v = acc[p];
            v.copy_to(o + base + p * kCols);
          }
        });
      };
      auto run = [&](auto ADD, auto B16) {
        auto run_w = [&](auto WIDE) { host_staged ? body(ADD, B16, WIDE, std::true_type{}) : body(ADD, B16, WIDE, std::false_type{}); };
        if (n % kSumCols == 0) run_w(std::true_type{});
        else run_w(std::false_type{});
      };
      if (add) {
        sp[c].bf16 ? run(std::true_type{}, std::true_type{}) : run(std::true_type{}, std::false_type{});
      } else {
        sp[c].bf16 ? run(std::false_type{}, std::true_type{}) : run(std::false_type{}, std::false_type{});
      }
      if (rows == SplitRows::owner) continue;  // the sum stays with its owner
      if (&cq != q[c]) cq.ext_oneapi_submit_barrier({ev.sum[c]});
      if (host_staged) {
        bf16 *stage_dst = static_cast<bf16 *>(sp[c].host->share[share_slot]) + static_cast<size_t>(r0) * n;
        ev.back[c] = cq.memcpy(stage_dst, o, static_cast<size_t>(rn) * n * sizeof(bf16));
      } else {
        ev.back[c] = cq.memcpy(out[1 - c] + static_cast<size_t>(r0) * n, o, static_cast<size_t>(rn) * n * 2);
      }
    } else if (rows == SplitRows::owner) {
      continue;
    } else if (&cq != q[c]) {
      cq.ext_oneapi_submit_barrier({q[c]->ext_oneapi_submit_barrier()});
    }
    uint32_t *out_flag = host_staged ? sp[c].flags + kPairSplitHostOutWord + 16 * c : sp[c].peer_flags + kPairSplitOutWord;
    flag_after(cq, out_flag, seq, &cq != q[c], sp[c].seq_tab);
  }
  // the consumers of out wait for the peer's rows (or later: pair_split_wait)
  if (rows == SplitRows::all)
    for (int c = 0; c < 2; ++c) ev.done[c] = pair_split_wait(*q[c], sp[c], seq);
  return ev;
}

sycl::event pair_split_share(sycl::queue &q, sycl::queue *side, int card, int m, std::span<const SplitShare> sets, const PairSplit &sp, uint32_t seq,
                             const sycl::event *after, int tail) {
  const bool quad = sp.cards == kWireCardsMax;
  if (sp.cards != 2 && !quad) throw std::invalid_argument("pair_split_share: two or four cards");
  if (card < 0 || card >= sp.cards || ((quad || sp.host) && card != sp.card))
    throw std::invalid_argument("pair_split_share: the card is not the split's");
  if (m < 1 || m > sp.rows_max || sets.empty()) throw std::invalid_argument("pair_split_share: rows / buffer sets");
  if (seq == 0 || seq >= kPairSplitSeqs || (side && !sp.seq_tab)) throw std::invalid_argument("pair_split_share: seq / its table");
  for (const SplitShare &set : sets) {
    bool named = set.bufs != nullptr && set.row_bytes > 0;
    for (int c = 0; named && c < sp.cards; ++c) named = set.bufs[c] != nullptr;
    if (!named) throw std::invalid_argument("pair_split_share: every card's buffer and the row size");
  }
  int lo = 0, hi = 0;
  pair_split_owner_rows(card, m, &lo, &hi, sp.cards);
  if (tail > 0) lo = std::max(lo, hi - tail);
  sycl::queue &cq = side ? *side : q;
  // (the first copy's wait list, not a barrier on the side queue: see pair_split_send)
  sycl::event dep;
  bool dep_open = side != nullptr;
  if (side) dep = after ? *after : q.ext_oneapi_submit_barrier();
  sycl::event last;
  if (sp.host) {
    if (!sp.flags || !sp.host->share[0] || !sp.host->share[1] || sets.size() > static_cast<size_t>(SplitHost::kMaxShareSets))
      throw std::invalid_argument("pair_split_share: host-staged buffers / set count");
    const int slot = sp.host->share_slot(seq);
    SplitHost::PendingShare &ps = sp.host->pending[slot];
    size_t off = 0;
    ps.seq = seq;
    ps.m = m;
    ps.tail = tail;
    ps.n_sets = static_cast<int>(sets.size());
    for (size_t i = 0; i < sets.size(); ++i) {
      ps.sets[i].row_bytes = sets[i].row_bytes;
      ps.sets[i].host_off = off;
      for (int c = 0; c < sp.cards; ++c) ps.sets[i].bufs[c] = sets[i].bufs[c];
      const size_t bytes = static_cast<size_t>(m) * sets[i].row_bytes;
      off += (bytes + 63) & ~size_t(63);
    }
    if (off > sp.host->share_bytes) throw std::invalid_argument("pair_split_share: host-staged share buffer too small");
    auto *stage = static_cast<std::byte *>(sp.host->share[slot]);
    if (hi > lo) {
      for (size_t i = 0; i < sets.size(); ++i) {
        const size_t at = static_cast<size_t>(lo) * sets[i].row_bytes;
        const size_t bytes = static_cast<size_t>(hi - lo) * sets[i].row_bytes;
        const auto *src = static_cast<const std::byte *>(sets[i].bufs[card]) + at;
        std::byte *dst = stage + ps.sets[i].host_off + at;
        last = dep_open ? cq.memcpy(dst, src, bytes, dep) : cq.memcpy(dst, src, bytes);
        dep_open = false;
      }
    }
    last = flag_after(cq, sp.flags + kPairSplitHostOutWord + 16 * card, seq, side != nullptr, sp.seq_tab, dep_open ? &dep : nullptr);
    return last;
  }
  for (int k = 1; k < sp.cards; ++k) {
    const int d = pair_split_send_order(card, k, sp.cards);
    for (const SplitShare &set : sets) {
      if (hi <= lo) break;
      const size_t at = static_cast<size_t>(lo) * set.row_bytes, bytes = static_cast<size_t>(hi - lo) * set.row_bytes;
      const std::byte *src = static_cast<const std::byte *>(set.bufs[card]) + at;
      std::byte *dst = static_cast<std::byte *>(set.bufs[d]) + at;
      last = dep_open ? cq.memcpy(dst, src, bytes, dep) : cq.memcpy(dst, src, bytes);
      dep_open = false;
    }
    uint32_t *line = quad ? sp.flags_of[d] + kPairSplitOutWord + 4 * card : sp.peer_flags + kPairSplitOutWord;
    if (!line) throw std::invalid_argument("pair_split_share: the destination card's flag line");
    last = flag_after(cq, line, seq, side != nullptr, sp.seq_tab, dep_open ? &dep : nullptr);
    dep_open = false;
  }
  return last;
}

sycl::event pair_split_wait(sycl::queue &q, const PairSplit &sp, uint32_t seq) {
  if (seq == 0 || seq >= kPairSplitSeqs || !sp.flags || !sp.error) throw std::invalid_argument("pair_split_wait: seq / flags");
  if (sp.host) {
    if (sp.card < 0 || sp.card >= sp.cards) throw std::invalid_argument("pair_split_wait: card index");
    sycl::event last;
    if (sp.cards == kWireCardsMax) {
      last = flag_wait_others(q, sp.flags + kPairSplitHostOutWord, sp.card, sp.cards, seq, sp.wait_cycles, sp.error,
                              sp.wait_span ? sp.wait_span + 2 : nullptr, true, sp.spin_backoff);
    } else {
      last = flag_wait(q, sp.flags + kPairSplitHostOutWord + 16 * (1 - sp.card), seq, sp.wait_cycles, sp.error,
                       sp.wait_span ? sp.wait_span + 2 : nullptr, true, sp.spin_backoff);
    }
    const int slot = sp.host->find_share_slot(seq);
    if (slot < 0 || sp.host->pending[slot].seq != seq || !sp.host->share[slot])
      throw std::logic_error("pair_split_wait: host-staged pending share does not match seq");
    const SplitHost::PendingShare &ps = sp.host->pending[slot];
    const auto *stage = static_cast<const std::byte *>(sp.host->share[slot]);
    int own_lo = 0, own_hi = 0;
    pair_split_owner_rows(sp.card, ps.m, &own_lo, &own_hi, sp.cards);
    for (int i = 0; i < ps.n_sets; ++i) {
      const auto &set = ps.sets[i];
      const std::byte *src_base = stage + set.host_off;
      auto *dst_base = static_cast<std::byte *>(set.bufs[sp.card]);
      if (ps.tail == 0) {
        // Batched contiguous H2D pulls: [0, own_lo) and [own_hi, m) (1 H2D copy for cards 0 & C-1, 2 for middle cards).
        if (own_lo > 0) last = q.memcpy(dst_base, src_base, static_cast<size_t>(own_lo) * set.row_bytes);
        if (own_hi < ps.m) {
          const size_t off = static_cast<size_t>(own_hi) * set.row_bytes;
          last = q.memcpy(dst_base + off, src_base + off, static_cast<size_t>(ps.m - own_hi) * set.row_bytes);
        }
      } else {
        for (int s = 0; s < sp.cards; ++s) {
          if (s == sp.card) continue;
          int s_lo = 0, s_hi = 0;
          pair_split_owner_rows(s, ps.m, &s_lo, &s_hi, sp.cards);
          s_lo = std::max(s_lo, s_hi - ps.tail);
          if (s_hi > s_lo) {
            const size_t off = static_cast<size_t>(s_lo) * set.row_bytes;
            last = q.memcpy(dst_base + off, src_base + off, static_cast<size_t>(s_hi - s_lo) * set.row_bytes);
          }
        }
      }
    }
    return last;
  }
  if (sp.cards == kWireCardsMax)  // every other card's rows
    return flag_wait_others(q, sp.flags + kPairSplitOutWord, sp.card, sp.cards, seq, sp.wait_cycles, sp.error,
                            sp.wait_span ? sp.wait_span + 2 : nullptr, false, sp.spin_backoff);
  return flag_wait(q, sp.flags + kPairSplitOutWord, seq, sp.wait_cycles, sp.error, sp.wait_span ? sp.wait_span + 2 : nullptr, false, sp.spin_backoff);
}

PairSplitEvents pair_split_rows(sycl::queue *const q[2], int m, int n, const float *const part[2], bf16 *const out[2], const PairSplit sp[2], uint32_t seq,
                                const PairSplitAdd *add, sycl::queue *const side[2]) {
  const int C = sp[0].cards == kWireCardsMax ? kWireCardsMax : 2;
  sycl::event copy[kWireCardsMax];
  for (int c = 0; c < C; ++c) copy[c] = pair_split_send(*q[c], side ? side[c] : nullptr, c, m, n, part[c], sp[c], seq);
  PairSplitEvents ev = pair_split_finish(q, side, m, n, part, out, sp, seq, add);
  for (int c = 0; c < C; ++c) ev.copy[c] = copy[c];
  return ev;
}

namespace {

}  // namespace

size_t pair_rows_wire_words(int rows_max, int n_max, int cards) { return 2ull * rows_max * static_cast<size_t>(n_max) * wire_hops(cards); }
sycl::event pair_rows_wire_init(sycl::queue &q, int rows_max, int n_max, uint32_t *inbox, int cards) {
  return q.fill(inbox, kPairMailEmpty, pair_rows_wire_words(rows_max, n_max, cards));
}

namespace {
// The wire's instance by its slot columns (pair_cols): the two-card or the four-card exchange.
template <bool QUAD>
sycl::event reduce_rows_wire(sycl::queue &q, int m, int n, const float *part, const PairRowsWire &w, int p, bf16 *out) {
  const int cols = pair_cols(m, n, w.bf16);
  if (w.bf16) {
    if (cols == 512) return reduce_rows<true, true, 512, QUAD>(q, m, n, part, w, p, out);
    if (cols == 256) return reduce_rows<true, true, 256, QUAD>(q, m, n, part, w, p, out);
    if (cols == 128) return reduce_rows<true, true, 128, QUAD>(q, m, n, part, w, p, out);
    return reduce_rows<true, true, kCols, QUAD>(q, m, n, part, w, p, out);
  }
  if (cols == 256) return reduce_rows<true, false, 256, QUAD>(q, m, n, part, w, p, out);
  if (cols == 128) return reduce_rows<true, false, 128, QUAD>(q, m, n, part, w, p, out);
  return reduce_rows<true, false, kCols, QUAD>(q, m, n, part, w, p, out);
}
template <bool QUAD>
sycl::event reduce_wire(sycl::queue &q, int rows, int n, const float *part, const PairWire &w, int p, bf16 *out) {
  const int cols = pair_cols(rows, n, w.bf16);
  if (w.bf16) {
    if (cols == 512) return reduce<true, true, 512, QUAD>(q, rows, n, part, w, p, out);
    if (cols == 256) return reduce<true, true, 256, QUAD>(q, rows, n, part, w, p, out);
    if (cols == 128) return reduce<true, true, 128, QUAD>(q, rows, n, part, w, p, out);
    return reduce<true, true, kCols, QUAD>(q, rows, n, part, w, p, out);
  }
  if (cols == 256) return reduce<true, false, 256, QUAD>(q, rows, n, part, w, p, out);
  if (cols == 128) return reduce<true, false, 128, QUAD>(q, rows, n, part, w, p, out);
  return reduce<true, false, kCols, QUAD>(q, rows, n, part, w, p, out);
}
// A four-card wire names this card and all four inboxes.
void check_quad(const WireQuad &qd, const char *who) {
  if (!qd.complete())
    throw std::invalid_argument(std::string(who) + ": a four-card wire needs its card in 0..3 (got " + std::to_string(qd.card) + ") and every card's inbox");
}
}  // namespace

sycl::event pair_reduce_rows(sycl::queue &q, int m, int n, const float *part, const PairRowsWire *wire, int parity, bf16 *out) {
  if (m < 1 || n % kCols || (wire && (m > wire->rows_max || n > wire->n_max))) throw std::invalid_argument("pair_reduce_rows: shape");
  if (!wire) return reduce_rows<false, false, kCols>(q, m, n, part, PairRowsWire{}, 0, out);
  const int p = parity & 1;
  if (wire->quad.on()) {
    check_quad(wire->quad, "pair_reduce_rows");
    if (wire->split) throw std::invalid_argument("pair_reduce_rows: the split form is two-card only");
    return reduce_rows_wire<true>(q, m, n, part, *wire, p, out);
  }
  return reduce_rows_wire<false>(q, m, n, part, *wire, p, out);
}

size_t pair_wire_words(int n_max, int cards) { return 2ull * kM * static_cast<size_t>(n_max) * wire_hops(cards); }
sycl::event pair_wire_init(sycl::queue &q, int n_max, uint32_t *inbox, int cards) { return q.fill(inbox, kPairMailEmpty, pair_wire_words(n_max, cards)); }

int pair_cols(int rows, int n, bool bf16) {
  if (rows <= 2) return kCols;  // 64 columns (128 B bf16, 256 B fp32)
  int cols = (rows <= 5 ? 512 : 1024) / (bf16 ? 2 : 4);  // slot bytes per item
  while (cols > kCols && n % cols) cols /= 2;
  return cols;
}

int pair_cols_i8(int rows, int n) {
  int cols = rows <= 3 ? kCols : rows <= 5 ? 256 : rows < 20 ? 512 : 1024;
  while (cols > kCols && n % cols) cols /= 2;
  return cols;
}

// ---- a decode step's rows by owner (wire.hpp) -------------------------------------------------------------------------
namespace {
template <int COLS, bool B16 = false>
class OwnerSumK;
template <int WORDS>
class OwnerShareK;

// The owner sum as pair_reduce's launch: one item per (row, COLS columns), one item per work-group (the peer stores
// want every core, as the two-card sum's). B16 = true sends packed bf16 words (half the link bytes) and computes
// bf16((bf16(p0) + bf16(p1)) + (bf16(p2) + bf16(p3))), bit-exact with WireQuad bf16 and PairSplit bf16.
constexpr int kOwnerSumCols = 128;
template <int COLS, bool B16 = false>
sycl::event owner_reduce(sycl::queue &q, int rows, int n, const float *part, const PairWire &wire, int parity, bf16 *out) {
  const int chunks = n / COLS;
  const mail::OwnerBoxes boxes = mail::owner_boxes(wire.owner);
  const uint64_t wait_cycles = wire.wait_cycles;
  const uint32_t backoff = wire.spin_backoff;
  uint32_t *error = wire.error;
  const uint32_t zero = static_cast<uint32_t>(rows < 0);  // 0 (rows >= 4): a kernel argument, unknown to the compiler
  return q.parallel_for<OwnerSumK<COLS, B16>>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(chunks)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(it.get_global_id(0)), c0 = static_cast<int>(it.get_global_id(1)) * COLS;  // a (row, chunk) grid
    esimd::simd<float, COLS> acc = esimd::block_load<float, COLS>(part + static_cast<size_t>(r) * n + c0);
    if (!mail::owner_sum<COLS, B16>(acc, boxes, r, rows, n, c0, parity, kPairMailEmpty, wait_cycles, error, zero, backoff)) return;
    const esimd::simd<bf16, COLS> o = acc;
    o.copy_to(out + static_cast<size_t>(r) * n + c0);
  });
}

// Shared rows: one item per (row, WORDS 32-bit words of it = 2 WORDS bf16 values), one item per work-group. The owner's
// items store into the three other cards' slots, the others' items take their slot into the buffer.
// The buffer is read and written as bf16 and packed for the mailbox: the same launch on uint32 loads of the buffer
// crashes the device compiler at 128 words per item (ocloc segfault, oneAPI 2026.2).
template <int WORDS>
sycl::event share_rows(sycl::queue &q, int rows, int n, bf16 *buf, const OwnerShare &share, int parity) {
  constexpr int kVals = 2 * WORDS;
  const int row_words = n / 2, chunks = row_words / WORDS;
  const mail::OwnerBoxes boxes = mail::owner_boxes(share.mail);
  const uint64_t wait_cycles = share.wait_cycles;
  const uint32_t backoff = share.spin_backoff;
  uint32_t *error = share.error;
  return q.parallel_for<OwnerShareK<WORDS>>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(chunks)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(it.get_global_id(0)), w0 = static_cast<int>(it.get_global_id(1)) * WORDS;  // a (row, chunk) grid
    bf16 *at = buf + static_cast<size_t>(r) * n + 2 * w0;
    const int owner = row_owner(r, rows);
    const int own_row = r - rows * owner / kWireCardsMax;
    const size_t slot = (static_cast<size_t>(parity) * kM + r) * row_words + w0;
    const size_t pair_slot = (static_cast<size_t>(parity) * kOwnerRowsMax + own_row) * row_words + w0;
    if (owner == boxes.card) {
      esimd::simd<bf16, kVals> mine;
      mine.copy_from(at);
      const esimd::simd<uint32_t, WORDS> words = mail::pack_bf16<kVals>(mine);
      mail::mail_send_words<WORDS>(boxes.partner + (boxes.own_pair ? pair_slot : slot), words, kPairMailEmpty, mail::kNanPairWord);
      mail::mail_send_words<WORDS>(boxes.cross0 + slot, words, kPairMailEmpty, mail::kNanPairWord);
      mail::mail_send_words<WORDS>(boxes.cross1 + slot, words, kPairMailEmpty, mail::kNanPairWord);
      return;
    }
    const bool from_pair = ((owner ^ boxes.card) == 1 && boxes.own_pair != nullptr);
    uint32_t *src = from_pair ? (boxes.own_pair + pair_slot) : (boxes.own + slot);
    const esimd::simd<uint32_t, WORDS> got =
        mail::mail_take_words<WORDS>(src, kPairMailEmpty, wait_cycles, error, mail::kNanPairWord, from_pair ? 0u : backoff);
    const esimd::simd<bf16, kVals> theirs = mail::unpack_bf16<kVals>(got);
    theirs.copy_to(at);
  });
}
constexpr int kOwnerShareWideRows = 17;  // 256 words per item from here

// ---- the copy path (wire.hpp) ----
class OwnerCopyFlagK;
class OwnerCopyFlagHostK;
class OwnerCopyFlagWaitHostK;
class OwnerCopyTakeK;
class OwnerSendBf16HostK;
template <size_t PIECE, bool WAIT = true>
class OwnerCopyTakeHostK;
template <int COLS, bool HOST_STAGED, bool WAIT = true, bool B16 = false>
class OwnerSumCopyK;
using split::kLineUc;
// This card's send count + 1, kept in its count line and stored to its flag line(s). In order
// behind the queue's copies: the count lands after the rows it announces (posted writes of one sender keep their order).
// In host-staged mode all 4 lines[] alias one shared 256 B host block (64 B per sender), so only 1 store is needed.
sycl::event owner_copy_flag(sycl::queue &q, int card, const OwnerFlags &fl) {
  uint32_t *sent = fl.count;
  if (fl.host_staged) {
    uint32_t *line = fl.lines[static_cast<size_t>(card)] + 16 * card;
    return q.parallel_for<OwnerCopyFlagHostK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
      esimd::simd<uint32_t, 16> v = esimd::block_load<uint32_t, 16>(sent);
      v += 1u;
      esimd::block_store<uint32_t, 16>(sent, v);
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
      esimd::block_store<uint32_t, 16>(line, v, kLineUc);
    });
  }
  uint32_t *l0 = fl.lines[static_cast<size_t>((card + 1) % kWireCardsMax)] + 16 * card,
           *l1 = fl.lines[static_cast<size_t>((card + 2) % kWireCardsMax)] + 16 * card,
           *l2 = fl.lines[static_cast<size_t>((card + 3) % kWireCardsMax)] + 16 * card;
  return q.parallel_for<OwnerCopyFlagK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    esimd::simd<uint32_t, 16> v = esimd::block_load<uint32_t, 16>(sent);
    v += 1u;
    esimd::block_store<uint32_t, 16>(sent, v);
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
    esimd::block_store<uint32_t, 16>(l0, v, kLineUc);
    esimd::block_store<uint32_t, 16>(l1, v, kLineUc);
    esimd::block_store<uint32_t, 16>(l2, v, kLineUc);
  });
}
// The copy path's wait, inside the launch that reads the arrived rows (or inside OwnerCopyFlagWaitHostK when
// XEN_HOST_FLAG_WAIT=1): waits until active sender flag lines hold wrap-safe monotonic >= want (OwnerFlags::count
// increments strictly +1 per exchange on every card, including across graph replays). Host-staged polls ONLY active
// sender 16-byte host lines (lines + 16 * s) past L1+L2 with system fence and bounded backoff (cutting PCIe poll reads
// by 4x for single-owner takes and 25% for 3-peer sums); peer mode polls through L2 with kQuadPollBackoff.
template <bool HOST_STAGED>
inline void wait_copy_sources(const uint32_t *lines, unsigned from, uint32_t want, uint64_t wait_cycles, uint32_t *error,
                              uint32_t spin_backoff = 0) SYCL_ESIMD_FUNCTION {
  const uint64_t t0 = esimd::rdtsc();
  constexpr int kWords = static_cast<int>(kOwnerCopyLineBytes / sizeof(uint32_t)), kLineWords = kWords / kWireCardsMax;
  static_assert(kLineWords == 16, "host-staged flag line stride");
  if constexpr (HOST_STAGED) {
    auto all_arrived = [&]() SYCL_ESIMD_FUNCTION {
      bool all = true;
#pragma unroll
      for (int s = 0; s < kWireCardsMax; ++s) {
        if (((from >> s) & 1u) == 0u) continue;
        const esimd::simd<uint32_t, 4> v = esimd::block_load<uint32_t, 4>(lines + kLineWords * s, kLineUc);
        all = all && (static_cast<int32_t>(static_cast<uint32_t>(v[0]) - want) >= 0);
      }
      return all;
    };
    const uint32_t backoff = spin_backoff ? spin_backoff : static_cast<uint32_t>(split::kQuadPollBackoff);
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
    return;
  }
  auto arrived = [&](esimd::simd<uint32_t, kWords> v) SYCL_ESIMD_FUNCTION {
    bool all = true;
#pragma unroll
    for (int s = 0; s < kWireCardsMax; ++s) {
      const uint32_t got = v[kLineWords * s];
      all = all && (((from >> s) & 1u) == 0 || static_cast<int32_t>(got - want) >= 0);
    }
    return all;
  };
  const uint64_t pause = spin_backoff ? static_cast<uint64_t>(spin_backoff) : split::kQuadPollBackoff;
  esimd::simd<uint32_t, kWords> v = esimd::block_load<uint32_t, kWords>(lines, split::kPeerLd);
  while (!arrived(v)) {
    const uint64_t t1 = esimd::rdtsc();
    while (esimd::rdtsc() - t1 < pause) {
    }
    v = esimd::block_load<uint32_t, kWords>(lines, split::kPeerLd);
    if (!arrived(v) && esimd::rdtsc() - t0 > wait_cycles) {
      error[0] = 1u;
      break;
    }
  }
}
// Host-staged fused flag + single-thread peer wait (XEN_HOST_FLAG_WAIT=1): increments this card's device send counter,
// flushes its own 64 B host flag line out to host RAM, and waits in this single work-item until all three peers reach
// the same count. Eliminates per-WG PCIe flag polling in OwnerCopyTakeHostK / OwnerSumCopyK with 0 extra launches.
sycl::event owner_copy_flag_wait(sycl::queue &q, int card, const OwnerFlags &fl, uint32_t *error, uint64_t wait_cycles, uint32_t spin_backoff) {
  if (!q.is_in_order()) throw std::invalid_argument("owner_copy_flag_wait: fused host flag wait requires an in-order queue");
  uint32_t *sent = fl.count;
  uint32_t *lines = fl.lines[static_cast<size_t>(card)];
  uint32_t *own_line = lines + 16 * card;
  const unsigned others = ((1u << kWireCardsMax) - 1u) & ~(1u << card);
  const uint32_t backoff = fl.spin_backoff ? fl.spin_backoff : spin_backoff;
  return q.parallel_for<OwnerCopyFlagWaitHostK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    esimd::simd<uint32_t, 16> v = esimd::block_load<uint32_t, 16>(sent);
    v += 1u;
    const uint32_t want = static_cast<uint32_t>(v[0]);
    esimd::block_store<uint32_t, 16>(sent, v);
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
    esimd::block_store<uint32_t, 16>(own_line, v, kLineUc);
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
    wait_copy_sources<true>(lines, others, want, wait_cycles, error, backoff);
  });
}
void check_flags(const OwnerFlags &fl, const char *who) {
  if (!fl.count) throw std::invalid_argument(std::string(who) + ": the copy path needs this card's send count");
  for (const uint32_t *l : fl.lines)
    if (!l) throw std::invalid_argument(std::string(who) + ": the copy path needs every card's flag lines");
  if (fl.fused_wait && !fl.host_staged)
    throw std::invalid_argument(std::string(who) + ": fused host flag wait requires host_staged");
  if (fl.host_staged) {
    for (const uint32_t *l : fl.lines)
      if (l != fl.lines[0])
        throw std::invalid_argument(std::string(who) + ": host-staged flag lines must alias one shared 256-byte host block");
  }
}
// The share's take (peer mode): each item waits for its row's owner (wait_copy_sources), then reads the row's KiB past L1 and
// stores it back (one item per row and KiB of the other owners' rows), so the rows are this card's own writes for every
// later reader, and warm for the next launch.
sycl::event owner_copy_take(sycl::queue &q, int card, int rows, size_t row_bytes, void *buf, const OwnerFlags &fl, uint32_t *error, uint64_t wait_cycles,
                            uint32_t spin_backoff) {
  constexpr size_t kPiece = 1024;
  const RowRange own = owner_rows(card, rows);
  auto *base = static_cast<uint8_t *>(buf);
  const uint32_t *lines = fl.lines[static_cast<size_t>(card)], *sent = fl.count;
  const uint32_t zero = static_cast<uint32_t>(rows < 0);  // 0: a kernel argument, unknown to the compiler
  const uint32_t backoff = fl.spin_backoff ? fl.spin_backoff : spin_backoff;
  return q.parallel_for<OwnerCopyTakeK>(sycl::nd_range<2>({static_cast<size_t>(rows), row_bytes / kPiece}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(it.get_global_id(0));
    if (r >= own.lo && r < own.hi) return;
    const uint32_t want = esimd::block_load<uint32_t, 16>(sent)[0];
    wait_copy_sources<false>(lines, 1u << row_owner(r, rows), want, wait_cycles, error, backoff);
    uint32_t *at = reinterpret_cast<uint32_t *>(base + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(it.get_global_id(1)) * kPiece);
    esimd::simd<uint32_t, 64> v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = esimd::block_load<uint32_t, 64>(at + i * 64, kPeerLd);
#pragma unroll
    for (int i = 0; i < 4; ++i) esimd::block_store<uint32_t, 64>(at + i * 64, v[i] ^ zero);  // (zero: a runtime 0, so the store stays)
  });
}
// The share's take (host-staged mode): when WAIT == true, waits on the sender's host flag line past L1+L2; when
// WAIT == false (XEN_HOST_FLAG_WAIT=1), OwnerCopyFlagWaitHostK already synced on the same in-order queue. Then reads
// the row's PIECE bytes from the double-buffered host-pinned staging buffer past L1+L2 (kPeerLdUc) into local VRAM.
template <size_t PIECE, bool WAIT = true>
sycl::event owner_copy_take_host(sycl::queue &q, int card, int rows, size_t row_bytes, const void *src_stage, void *buf, const OwnerFlags &fl,
                                 uint32_t *error, uint64_t wait_cycles, uint32_t spin_backoff) {
  static_assert(PIECE % 256 == 0, "256-byte uncached load chunks");
  constexpr int kChunks = static_cast<int>(PIECE / 256);
  const RowRange own = owner_rows(card, rows);
  const auto *src_base = static_cast<const uint8_t *>(src_stage);
  auto *dst_base = static_cast<uint8_t *>(buf);
  if constexpr (!WAIT) {
    return q.parallel_for<OwnerCopyTakeHostK<PIECE, false>>(
        sycl::nd_range<2>({static_cast<size_t>(rows), row_bytes / PIECE}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          const int r = static_cast<int>(it.get_global_id(0));
          if (r >= own.lo && r < own.hi) return;
          const size_t off = static_cast<size_t>(r) * row_bytes + static_cast<size_t>(it.get_global_id(1)) * PIECE;
          const uint32_t *src = reinterpret_cast<const uint32_t *>(src_base + off);
          uint32_t *dst = reinterpret_cast<uint32_t *>(dst_base + off);
          esimd::simd<uint32_t, 64> v[kChunks];
#pragma unroll
          for (int i = 0; i < kChunks; ++i) v[i] = esimd::block_load<uint32_t, 64>(src + i * 64, kPeerLdUc);
#pragma unroll
          for (int i = 0; i < kChunks; ++i) esimd::block_store<uint32_t, 64>(dst + i * 64, v[i]);
        });
  } else {  // (else: a discarded branch is not instantiated, so each kernel name has one definition)
    const uint32_t *lines = fl.lines[static_cast<size_t>(card)], *sent = fl.count;
    const uint32_t backoff = fl.spin_backoff ? fl.spin_backoff : spin_backoff;
    return q.parallel_for<OwnerCopyTakeHostK<PIECE, true>>(
        sycl::nd_range<2>({static_cast<size_t>(rows), row_bytes / PIECE}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          const int r = static_cast<int>(it.get_global_id(0));
          if (r >= own.lo && r < own.hi) return;
          const uint32_t want = esimd::block_load<uint32_t, 16>(sent)[0];
          wait_copy_sources<true>(lines, 1u << row_owner(r, rows), want, wait_cycles, error, backoff);
          const size_t off = static_cast<size_t>(r) * row_bytes + static_cast<size_t>(it.get_global_id(1)) * PIECE;
          const uint32_t *src = reinterpret_cast<const uint32_t *>(src_base + off);
          uint32_t *dst = reinterpret_cast<uint32_t *>(dst_base + off);
          esimd::simd<uint32_t, 64> v[kChunks];
#pragma unroll
          for (int i = 0; i < kChunks; ++i) v[i] = esimd::block_load<uint32_t, 64>(src + i * 64, kPeerLdUc);
#pragma unroll
          for (int i = 0; i < kChunks; ++i) esimd::block_store<uint32_t, 64>(dst + i * 64, v[i]);
        });
  }
}
sycl::event share_copy(sycl::queue &q, int rows, int n, bf16 *buf, const OwnerShare &share) {
  const OwnerCopy &cp = share.copy;
  const int card = share.mail.card;
  check_flags(cp.flags, "owner_share");
  for (const bf16 *b : cp.buf)
    if (!b) throw std::invalid_argument("owner_share: the copy path needs every card's buffer");
  const size_t row_bytes = static_cast<size_t>(n) * sizeof(bf16);
  if (cp.buf[static_cast<size_t>(card)] != buf) throw std::invalid_argument("owner_share: the copy path's buffers name another buffer for this card");
  const RowRange own = owner_rows(card, rows);
  const size_t at = static_cast<size_t>(own.lo) * static_cast<size_t>(n), bytes = static_cast<size_t>(own.rows()) * row_bytes;
  for (int k = 1; k < kWireCardsMax; ++k) q.memcpy(cp.buf[static_cast<size_t>((card + k) % kWireCardsMax)] + at, buf + at, bytes);
  owner_copy_flag(q, card, cp.flags);
  return owner_copy_take(q, card, rows, row_bytes, buf, cp.flags, share.error, share.wait_cycles, share.spin_backoff);
}
sycl::event share_copy_host(sycl::queue &q, int rows, int n, bf16 *buf, const OwnerShare &share, int parity) {
  const OwnerCopy &cp = share.copy;
  const int card = share.mail.card;
  check_flags(cp.flags, "owner_share");
  if (n > cp.host_n_max) throw std::invalid_argument("owner_share: host-staged buffer narrower than n");
  if (cp.buf[static_cast<size_t>(card)] && cp.buf[static_cast<size_t>(card)] != buf)
    throw std::invalid_argument("owner_share: the copy path's buffers name another buffer for this card");
  const size_t row_bytes = static_cast<size_t>(n) * sizeof(bf16);
  const RowRange own = owner_rows(card, rows);
  bf16 *stage = cp.host_stage + static_cast<size_t>(parity) * kM * static_cast<size_t>(cp.host_n_max);
  const size_t at = static_cast<size_t>(own.lo) * static_cast<size_t>(n), bytes = static_cast<size_t>(own.rows()) * row_bytes;
  // 1 D2H copy of this card's own rows into shared double-buffered host staging (instead of 3 peer copies)
  q.memcpy(stage + at, buf + at, bytes);
  if (cp.flags.fused_wait) {
    owner_copy_flag_wait(q, card, cp.flags, share.error, share.wait_cycles, share.spin_backoff);
    if (row_bytes % 1024 == 0)
      return owner_copy_take_host<1024, false>(q, card, rows, row_bytes, stage, buf, cp.flags, share.error, share.wait_cycles, share.spin_backoff);
    return owner_copy_take_host<256, false>(q, card, rows, row_bytes, stage, buf, cp.flags, share.error, share.wait_cycles, share.spin_backoff);
  }
  owner_copy_flag(q, card, cp.flags);
  if (row_bytes % 1024 == 0)
    return owner_copy_take_host<1024, true>(q, card, rows, row_bytes, stage, buf, cp.flags, share.error, share.wait_cycles, share.spin_backoff);
  return owner_copy_take_host<256, true>(q, card, rows, row_bytes, stage, buf, cp.flags, share.error, share.wait_cycles, share.spin_backoff);
}

// The owner sum by copies. Peer: recv[d][parity][src][own_row][n] (bf16 wire: bf16 elements at the same index).
// Host-staged: recv[src][parity][row][n] (plus optional hybrid intra-RC pair_recv[card][parity][own_row][n] for
// src == card ^ 1). When B16 = true, non-own rows cross as bf16 (half the link bytes) and the owner sums
// bf16((bf16(p0) + bf16(p1)) + (bf16(p2) + bf16(p3))), bit-exact with WireQuad bf16 and owner_sum<COLS, true>.
inline size_t sum_copy_at(int parity, int src, int n) { return (static_cast<size_t>(parity) * kWireCardsMax + static_cast<size_t>(src)) * kOwnerRowsMax * static_cast<size_t>(n); }

// Host-staged bf16 owner sum sender: reads non-own fp32 rows from local VRAM, packs bf16, and streams half-size 128 B
// uncached stores into host-pinned recv[card] (and intra-RC pair_recv[card ^ 1] when pair_direct() is set; zero
// cross-RC GPU peer traffic). Explicit scalar captures stay ~44 B (well below 512 B ESIMD payload budget).
sycl::event owner_send_bf16_host(sycl::queue &q, int card, int rows, int n, const float *part, const OwnerSumCopy &cp, int parity) {
  const int partner = card ^ 1;
  const RowRange own = owner_rows(card, rows);
  const RowRange prows = owner_rows(partner, rows);
  uint32_t *host_stage = reinterpret_cast<uint32_t *>(reinterpret_cast<bf16 *>(cp.recv[static_cast<size_t>(card)]) +
                                                      static_cast<size_t>(parity) * kM * static_cast<size_t>(n));
  uint32_t *pair_dst = cp.pair_direct()
                           ? reinterpret_cast<uint32_t *>(reinterpret_cast<bf16 *>(cp.pair_recv[static_cast<size_t>(partner)]) +
                                                          static_cast<size_t>(parity) * kOwnerRowsMax * static_cast<size_t>(n))
                           : nullptr;
  return q.parallel_for<OwnerSendBf16HostK>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(n / kCols)}, {1, 1}),
                                            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                                              const int r = static_cast<int>(it.get_global_id(0));
                                              if (r >= own.lo && r < own.hi) return;
                                              const int c0 = static_cast<int>(it.get_global_id(1)) * kCols;
                                              const esimd::simd<float, kCols> v = esimd::block_load<float, kCols>(part + static_cast<size_t>(r) * n + c0);
                                              const esimd::simd<bf16, kCols> b = v;
                                              const esimd::simd<uint32_t, kCols / 2> w = mail::pack_bf16<kCols>(b);
                                              uint32_t *dst = (pair_dst && r >= prows.lo && r < prows.hi)
                                                                  ? (pair_dst + (static_cast<size_t>(r - prows.lo) * n + c0) / 2)
                                                                  : (host_stage + (static_cast<size_t>(r) * n + c0) / 2);
                                              esimd::block_store<uint32_t, kCols / 2>(dst, w, mail::kUc);
                                            });
}

template <int COLS, bool WAIT, bool B16 = false>
sycl::event owner_sum_copy_host(sycl::queue &q, int card, int own_rows, int n, int chunks, const float *mine, const float *s0, const float *s1,
                                const float *s2, const float *s3, const uint32_t *lines, const uint32_t *sent, unsigned others, uint64_t wait_cycles,
                                uint32_t *error, uint32_t backoff, uint32_t zero, bf16 *o) {
  if constexpr (!WAIT) {
    return q.parallel_for<OwnerSumCopyK<COLS, true, false, B16>>(
        sycl::nd_range<2>({static_cast<size_t>(own_rows), static_cast<size_t>(chunks)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          const size_t at = it.get_global_id(0) * static_cast<size_t>(n) + it.get_global_id(1) * COLS;  // (the owner's row, chunk)
          const float *const src[kWireCardsMax] = {s0, s1, s2, s3};
#pragma unroll
          for (int c = 0; c < COLS / kCols; ++c) {
            esimd::simd<float, kCols> p[kWireCardsMax];
#pragma unroll
            for (int s = 0; s < kWireCardsMax; ++s) {
              if (s == card) {
                const esimd::simd<float, kCols> mv = esimd::block_load<float, kCols>(mine + at + c * kCols);
                if constexpr (B16) {
                  const esimd::simd<bf16, kCols> mb = mv;
                  p[s] = esimd::simd<float, kCols>(mb);
                } else {
                  p[s] = mv;
                }
              } else if constexpr (B16) {
                const esimd::simd<uint32_t, kCols / 2> got = esimd::block_load<uint32_t, kCols / 2>(
                    reinterpret_cast<const uint32_t *>(reinterpret_cast<const bf16 *>(src[s]) + at + c * kCols), kPeerLdUc);
                p[s] = esimd::simd<float, kCols>(mail::unpack_bf16<kCols>(got));
              } else {
                p[s] = esimd::block_load<float, kCols>(src[s] + at + c * kCols, kPeerLdUc);
              }
            }
            // (p0 + p1) + (p2 + p3), operands by card index: the mailbox owner sum's order (mail::owner_sum)
            const esimd::simd<bf16, kCols> v = mail::opaque<kCols>(p[0] + p[1], zero) + mail::opaque<kCols>(p[2] + p[3], zero);
            v.copy_to(o + at + c * kCols);
          }
        });
  } else {  // (else: a discarded branch is not instantiated, so each kernel name has one definition)
    return q.parallel_for<OwnerSumCopyK<COLS, true, true, B16>>(
        sycl::nd_range<2>({static_cast<size_t>(own_rows), static_cast<size_t>(chunks)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          const size_t at = it.get_global_id(0) * static_cast<size_t>(n) + it.get_global_id(1) * COLS;  // (the owner's row, chunk)
          const uint32_t want = esimd::block_load<uint32_t, 16>(sent)[0];
          wait_copy_sources<true>(lines, others, want, wait_cycles, error, backoff);  // every source's rows
          const float *const src[kWireCardsMax] = {s0, s1, s2, s3};
#pragma unroll
          for (int c = 0; c < COLS / kCols; ++c) {
            esimd::simd<float, kCols> p[kWireCardsMax];
#pragma unroll
            for (int s = 0; s < kWireCardsMax; ++s) {
              if (s == card) {
                const esimd::simd<float, kCols> mv = esimd::block_load<float, kCols>(mine + at + c * kCols);
                if constexpr (B16) {
                  const esimd::simd<bf16, kCols> mb = mv;
                  p[s] = esimd::simd<float, kCols>(mb);
                } else {
                  p[s] = mv;
                }
              } else if constexpr (B16) {
                const esimd::simd<uint32_t, kCols / 2> got = esimd::block_load<uint32_t, kCols / 2>(
                    reinterpret_cast<const uint32_t *>(reinterpret_cast<const bf16 *>(src[s]) + at + c * kCols), kPeerLdUc);
                p[s] = esimd::simd<float, kCols>(mail::unpack_bf16<kCols>(got));
              } else {
                p[s] = esimd::block_load<float, kCols>(src[s] + at + c * kCols, kPeerLdUc);
              }
            }
            // (p0 + p1) + (p2 + p3), operands by card index: the mailbox owner sum's order (mail::owner_sum)
            const esimd::simd<bf16, kCols> v = mail::opaque<kCols>(p[0] + p[1], zero) + mail::opaque<kCols>(p[2] + p[3], zero);
            v.copy_to(o + at + c * kCols);
          }
        });
  }
}
template <int COLS, bool HOST_STAGED, bool B16 = false>
sycl::event owner_reduce_copy(sycl::queue &q, int rows, int n, const float *part, const PairWire &wire, int parity, bf16 *out) {
  static_assert(COLS % kCols == 0, "the received partials are read in 64-column messages");
  const OwnerSumCopy &cp = wire.copy;
  const int card = wire.owner.card, chunks = n / COLS;
  check_flags(cp.flags, "pair_reduce");
  for (const float *r : cp.recv)
    if (!r) throw std::invalid_argument("pair_reduce: the copy path needs every card's receive buffer");
  const RowRange own = owner_rows(card, rows);
  if constexpr (HOST_STAGED) {
    if (!cp.staged_in_place) {
      if constexpr (B16) {
        owner_send_bf16_host(q, card, rows, n, part, cp, parity);
      } else {
        float *stage = cp.recv[static_cast<size_t>(card)] + static_cast<size_t>(parity) * kM * n;
        if (cp.pair_direct()) {
          // Hybrid intra-RC topo: 1 direct intra-RC copy for partner (card ^ 1) + 1 contiguous D2H copy for cross-RC half.
          const int partner = card ^ 1;
          const RowRange prows = owner_rows(partner, rows);
          q.memcpy(cp.pair_recv[static_cast<size_t>(partner)] + static_cast<size_t>(parity) * kOwnerRowsMax * n,
                   part + static_cast<size_t>(prows.lo) * n, static_cast<size_t>(prows.rows()) * n * sizeof(float));
          const util::CrossRcRowRange cross = util::quad_cross_rc_rows(card, rows);
          q.memcpy(stage + static_cast<size_t>(cross.lo) * n, part + static_cast<size_t>(cross.lo) * n,
                   static_cast<size_t>(cross.rows()) * n * sizeof(float));
        } else if (cp.batch_copy && util::should_coalesce_host_d2h(own.lo, own.hi, rows, static_cast<size_t>(n) * sizeof(float))) {
          // Coalesce split 2-piece D2H copy on cards 1 & 2 into 1 contiguous DMA when own-row gap <= 64 KiB.
          q.memcpy(stage, part, static_cast<size_t>(rows) * n * sizeof(float));
        } else {
          // 1 D2H copy for cards 0 & 3, 2 for cards 1 & 2 (6 total vs 12 peer copies); zero wasted own-row bytes.
          if (own.lo > 0) q.memcpy(stage, part, static_cast<size_t>(own.lo) * n * sizeof(float));
          if (own.hi < rows)
            q.memcpy(stage + static_cast<size_t>(own.hi) * n, part + static_cast<size_t>(own.hi) * n,
                     static_cast<size_t>(rows - own.hi) * n * sizeof(float));
        }
      }
    }
  } else {
    if constexpr (B16) {
      if (!cp.stage) throw std::invalid_argument("pair_reduce: peer copy-path bf16 owner sum needs OwnerSumCopy::stage");
      if (own.lo > 0) to_bf16_rows(q, part, cp.stage, 0, own.lo, n);
      if (own.hi < rows) to_bf16_rows(q, part, cp.stage, own.hi, rows, n);
    }
    for (int k = 1; k < kWireCardsMax; ++k) {
      const int d = (card + k) % kWireCardsMax;
      const RowRange theirs = owner_rows(d, rows);
      if constexpr (B16) {
        q.memcpy(reinterpret_cast<bf16 *>(cp.recv[static_cast<size_t>(d)]) + sum_copy_at(parity, card, n),
                 cp.stage + static_cast<size_t>(theirs.lo) * n, static_cast<size_t>(theirs.rows()) * n * sizeof(bf16));
      } else {
        q.memcpy(cp.recv[static_cast<size_t>(d)] + sum_copy_at(parity, card, n), part + static_cast<size_t>(theirs.lo) * n,
                 static_cast<size_t>(theirs.rows()) * n * sizeof(float));
      }
    }
  }
  const bool fused_wait = HOST_STAGED && cp.flags.fused_wait;
  if (fused_wait)
    owner_copy_flag_wait(q, card, cp.flags, wire.error, wire.wait_cycles, wire.spin_backoff);
  else
    owner_copy_flag(q, card, cp.flags);
  const float *mine = part + static_cast<size_t>(own.lo) * n;
  bf16 *o = out + static_cast<size_t>(own.lo) * n;
  const uint32_t *lines = cp.flags.lines[static_cast<size_t>(card)], *sent = cp.flags.count;
  const unsigned others = ((1u << kWireCardsMax) - 1u) & ~(1u << card);
  uint32_t *error = wire.error;
  const uint64_t wait_cycles = wire.wait_cycles;
  const uint32_t backoff = cp.flags.spin_backoff ? cp.flags.spin_backoff : wire.spin_backoff;
  const uint32_t zero = static_cast<uint32_t>(rows < 0);  // 0: a kernel argument, unknown to the compiler
  if constexpr (HOST_STAGED) {
    const size_t base_off = static_cast<size_t>(parity) * kM * n + static_cast<size_t>(own.lo) * n;
    const float *sp[kWireCardsMax];
    for (int s = 0; s < kWireCardsMax; ++s)
      sp[s] = B16 ? reinterpret_cast<const float *>(reinterpret_cast<const bf16 *>(cp.recv[static_cast<size_t>(s)]) + base_off)
                  : (cp.recv[static_cast<size_t>(s)] + base_off);
    if (cp.pair_direct()) {
      const size_t poff = static_cast<size_t>(parity) * kOwnerRowsMax * n;
      sp[static_cast<size_t>(card ^ 1)] =
          B16 ? reinterpret_cast<const float *>(reinterpret_cast<const bf16 *>(cp.pair_recv[static_cast<size_t>(card)]) + poff)
              : (cp.pair_recv[static_cast<size_t>(card)] + poff);
    }
    if (fused_wait)
      return owner_sum_copy_host<COLS, false, B16>(q, card, own.rows(), n, chunks, mine, sp[0], sp[1], sp[2], sp[3], lines, sent, others, wait_cycles, error,
                                                   backoff, zero, o);
    return owner_sum_copy_host<COLS, true, B16>(q, card, own.rows(), n, chunks, mine, sp[0], sp[1], sp[2], sp[3], lines, sent, others, wait_cycles, error,
                                                backoff, zero, o);
  } else {
    const float *rv = B16 ? reinterpret_cast<const float *>(reinterpret_cast<const bf16 *>(cp.recv[static_cast<size_t>(card)]) + sum_copy_at(parity, 0, n))
                          : (cp.recv[static_cast<size_t>(card)] + sum_copy_at(parity, 0, n));
    const size_t src_stride = static_cast<size_t>(kOwnerRowsMax) * n;
    return q.parallel_for<OwnerSumCopyK<COLS, false, true, B16>>(
        sycl::nd_range<2>({static_cast<size_t>(own.rows()), static_cast<size_t>(chunks)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          const size_t at = it.get_global_id(0) * static_cast<size_t>(n) + it.get_global_id(1) * COLS;  // (the owner's row, chunk)
          const uint32_t want = esimd::block_load<uint32_t, 16>(sent)[0];
          wait_copy_sources<false>(lines, others, want, wait_cycles, error, backoff);  // every source's rows
#pragma unroll
          for (int c = 0; c < COLS / kCols; ++c) {
            esimd::simd<float, kCols> p[kWireCardsMax];
#pragma unroll
            for (int s = 0; s < kWireCardsMax; ++s) {
              if (s == card) {
                const esimd::simd<float, kCols> mv = esimd::block_load<float, kCols>(mine + at + c * kCols);
                if constexpr (B16) {
                  const esimd::simd<bf16, kCols> mb = mv;
                  p[s] = esimd::simd<float, kCols>(mb);
                } else {
                  p[s] = mv;
                }
              } else if constexpr (B16) {
                const esimd::simd<uint32_t, kCols / 2> got = esimd::block_load<uint32_t, kCols / 2>(
                    reinterpret_cast<const uint32_t *>(reinterpret_cast<const bf16 *>(rv) + static_cast<size_t>(s) * src_stride + at + c * kCols), kPeerLd);
                p[s] = esimd::simd<float, kCols>(mail::unpack_bf16<kCols>(got));
              } else {
                p[s] = esimd::block_load<float, kCols>(rv + static_cast<size_t>(s) * src_stride + at + c * kCols, kPeerLd);
              }
            }
            // (p0 + p1) + (p2 + p3), operands by card index: the mailbox owner sum's order (mail::owner_sum)
            const esimd::simd<bf16, kCols> v = mail::opaque<kCols>(p[0] + p[1], zero) + mail::opaque<kCols>(p[2] + p[3], zero);
            v.copy_to(o + at + c * kCols);
          }
        });
  }
}
}  // namespace

size_t owner_sum_words(int n_max) { return 2ull * kWireCardsMax * kOwnerRowsMax * static_cast<size_t>(n_max); }
size_t owner_share_words(int n_max) { return 2ull * kM * static_cast<size_t>(n_max / 2); }
size_t owner_sum_copy_elems(int n_max) { return 2ull * kWireCardsMax * kOwnerRowsMax * static_cast<size_t>(n_max); }
size_t owner_sum_pair_words(int n_max) { return 2ull * kOwnerRowsMax * static_cast<size_t>(n_max); }
size_t owner_share_pair_words(int n_max) { return 2ull * kOwnerRowsMax * static_cast<size_t>(n_max / 2); }
size_t owner_sum_pair_copy_elems(int n_max) { return 2ull * kOwnerRowsMax * static_cast<size_t>(n_max); }
sycl::event owner_mail_init(sycl::queue &q, uint32_t *inbox, size_t words) { return q.fill(inbox, kPairMailEmpty, words); }

static_assert(util::kHostSmallMailShareMinRows == kOwnerShareCopyMinRows, "small-mail share threshold matches peer");
static_assert(util::kHostSmallMailSumMinRows == kOwnerCopyMinRows, "small-mail sum threshold matches peer");

sycl::event owner_share(sycl::queue &q, int rows, int n, bf16 *buf, const OwnerShare &share, int parity) {
  if (rows < kOwnerMinRows || rows > kM || n < 128 || n % 128)
    throw std::invalid_argument("owner_share: rows 4..kPairRows (" + std::to_string(kM) + "), n % 128 == 0");
  if (!share.mail.complete() || !share.error)
    throw std::invalid_argument("owner_share: the mailbox needs its card in 0..3 (got " + std::to_string(share.mail.card) + "), every card's inbox and an error word");
  const int p = parity & 1;
  if (share.copy.host_staged()) {
    const int host_min = std::max(kOwnerMinRows, share.copy.min_rows);
    if (rows >= host_min) return share_copy_host(q, rows, n, buf, share, p);
  }
  if (share.copy.on() && !share.copy.flags.host_staged && rows >= kOwnerShareCopyMinRows && n % 512 == 0)
    return share_copy(q, rows, n, buf, share);  // (its take: rows of whole KiB)
  if (rows >= kOwnerShareWideRows && n % 512 == 0) return share_rows<256>(q, rows, n, buf, share, p);
  if (n % 256 == 0) return share_rows<128>(q, rows, n, buf, share, p);
  return share_rows<64>(q, rows, n, buf, share, p);
}

sycl::event pair_reduce(sycl::queue &q, int rows, int n, const float *part, const PairWire *wire, int parity, bf16 *out) {
  if (rows < 1 || rows > kM || n % kCols)
    throw std::invalid_argument("pair_reduce: rows 1..kPairRows (" + std::to_string(kM) + "), n % 64 == 0");
  if (!wire) return reduce<false, false, kCols>(q, rows, n, part, PairWire{}, 0, out);
  const int p = parity & 1;
  if (wire->owner.on()) {  // this card's own rows only
    if (!wire->owner.complete() || !wire->error)
      throw std::invalid_argument("pair_reduce: an owner sum needs its card in 0..3 (got " + std::to_string(wire->owner.card) + "), every card's inbox and an error word");
    if (rows < kOwnerMinRows || wire->i8) throw std::invalid_argument("pair_reduce: an owner sum takes 4+ rows of fp32 or bf16 partials (no int8)");
    if (wire->copy.host_staged()) {
      const int host_min = std::max(kOwnerMinRows, wire->copy.min_rows);
      if (rows >= host_min) {
        if (wire->bf16)
          return n % kOwnerSumCols == 0 ? owner_reduce_copy<kOwnerSumCols, true, true>(q, rows, n, part, *wire, p, out)
                                        : owner_reduce_copy<kCols, true, true>(q, rows, n, part, *wire, p, out);
        return n % kOwnerSumCols == 0 ? owner_reduce_copy<kOwnerSumCols, true, false>(q, rows, n, part, *wire, p, out)
                                      : owner_reduce_copy<kCols, true, false>(q, rows, n, part, *wire, p, out);
      }
    }
    if (wire->copy.on() && !wire->copy.flags.host_staged && rows >= kOwnerCopyMinRows && n % kOwnerSumCols == 0) {
      return wire->bf16 ? owner_reduce_copy<kOwnerSumCols, false, true>(q, rows, n, part, *wire, p, out)
                        : owner_reduce_copy<kOwnerSumCols, false, false>(q, rows, n, part, *wire, p, out);
    }
    if (wire->bf16)
      return n % kOwnerSumCols == 0 ? owner_reduce<kOwnerSumCols, true>(q, rows, n, part, *wire, p, out)
                                    : owner_reduce<kCols, true>(q, rows, n, part, *wire, p, out);
    return n % kOwnerSumCols == 0 ? owner_reduce<kOwnerSumCols, false>(q, rows, n, part, *wire, p, out)
                                  : owner_reduce<kCols, false>(q, rows, n, part, *wire, p, out);
  }
  if (wire->quad.on()) {
    check_quad(wire->quad, "pair_reduce");
    if (wire->i8) {
      const int ci = pair_cols_i8(rows, n);
      if (ci == 1024) return reduce_i8_quad<1024>(q, rows, n, part, *wire, p, out);
      if (ci == 512) return reduce_i8_quad<512>(q, rows, n, part, *wire, p, out);
      if (ci == 256) return reduce_i8_quad<256>(q, rows, n, part, *wire, p, out);
      if (ci == 128) return reduce_i8_quad<128>(q, rows, n, part, *wire, p, out);
      return reduce_i8_quad<kCols>(q, rows, n, part, *wire, p, out);
    }
    return reduce_wire<true>(q, rows, n, part, *wire, p, out);
  }
  if (wire->i8) {
    const int ci = pair_cols_i8(rows, n);
    if (ci == 1024) return reduce_i8<1024>(q, rows, n, part, *wire, p, out);
    if (ci == 512) return reduce_i8<512>(q, rows, n, part, *wire, p, out);
    if (ci == 256) return reduce_i8<256>(q, rows, n, part, *wire, p, out);
    if (ci == 128) return reduce_i8<128>(q, rows, n, part, *wire, p, out);
    return reduce_i8<kCols>(q, rows, n, part, *wire, p, out);
  }
  return reduce_wire<false>(q, rows, n, part, *wire, p, out);
}

}  // namespace xenithium::kernels
