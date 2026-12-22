// c721 peer flags for the TP4 exchange (SYCL half; included by tp4_sycl.hpp): the ready flags of a collective live in the RECEIVER's own peer-resident
// mailbox (Fabric::alloc_mailbox); a sender raises them with uncached 64-byte LSC stores behind a system fence, a receiver spins on its own VRAM with
// uncached loads. These are the same cache hints and fence as the Qwen mailbox (src/kernels/comm/mailbox_esimd.hpp); a plain or SYCL-atomic access can
// stay in the GPU cache and the other side never sees it (measured c706). The value is the collective's sequence number, passed by value.
// Our port on Niluthon's Xenithium (Apache-2.0).
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::arch::ds41::px {

namespace dx = sycl::ext::intel::esimd;
inline constexpr auto kUc = dx::properties{dx::cache_hint_L1<dx::cache_hint::uncached>, dx::cache_hint_L2<dx::cache_hint::uncached>, dx::alignment<128>};

template <class T>
struct Ptr4 {
  T *p[4] = {nullptr, nullptr, nullptr, nullptr};
};

// ======================================================================================================================================
// c726: Qwen's mailbox protocol on the DeepSeek TP4 exchange (src/kernels/comm/mailbox_esimd.hpp mail_send / mail_take, ported as is):
// the DATA WORD IS THE FLAG. A mailbox slot is filled with kMailEmpty (0xFFFFFFFF); a sender stores its words with ONE uncached block store per
// 128-byte chunk (a real word equal to empty is stored as a quiet NaN), the receiver spins on its own VRAM with uncached block loads until no word
// of the chunk is empty, uses the words and stores `empty` back (so the slot is ready two collectives later: two parity regions). No separate flag
// kernel, no fence ordering between data and flag (there is no separate flag), nothing to reset from the host.
// Every collective is all-to-all (every rank sends to and takes from every rank; a rank that has nothing to say sends a marker chunk), so no rank can
// run more than one collective ahead of another and two parity regions are enough.
// ======================================================================================================================================
inline constexpr uint32_t kMailEmpty = 0xFFFFFFFFu;
inline constexpr uint32_t kMailNan = 0x7fc00000u;  // fp32 quiet NaN: never the empty pattern
inline constexpr int kChunk = 32;                 // words per message = one 128-byte line
inline constexpr int kMaxEmbedRows = 16;
// c751: a take kernel never has more than kTakeThreads work-items: each loops over its share of the chunks. A take item spins until its chunk arrives; with one item per chunk a big collective
// (e.g. 1512 items for 18 + 3 rows of 576 words) puts more spinning threads on the card than it has slots / memory bandwidth for and starves the incoming peer writes and the card's own send kernel:
// measured c751 probe, rows 3 act gather: device lost (engine reset) on all four cards. The spin loop also backs off (kSpinPause device ticks, like Qwen's spin_pause) so pollers do not saturate the memory path.
inline constexpr size_t kTakeThreads = 128;  // default; Exchange passes XEN_DS41_TP4_TAKE_THREADS (c765: the c751 "spinning threads" reading above was the range rounding below; kept at 128 until measured)
inline constexpr uint64_t kSpinPause = 400;  // device ticks between two polls of a chunk that is not there yet
// c765: EVERY multi-item kernel of the exchange is launched over an nd_range with an explicit work-group size, exactly as Qwen's wire does (src/kernels/comm/wire.cpp:
// sycl::nd_range<1>(items, items % 16 == 0 ? 16 : 1)). A plain sycl::range launch of >= 1024 items that is not a multiple of 16 is RANGE-ROUNDED by the DPC++ runtime
// (include/sycl/detail/range_rounding.hpp getRoundedRange: MinRange 1024, MinFactor 16, GoodFactor 32): it runs the __pf_kernel_wrapper copy of the kernel over the range
// rounded up to 32. For these ESIMD kernels that copy gave WRONG DATA (c751 probe step PB: every word of a prompt-size gather_multi = want + nseg, exactly the 6 of 11 cases
// whose send launch was rounded) and a DEVICE LOSS (c751 probe 1: the rows-3 act take of 1512 items, rounded; 1008 items passed). An nd_range is never rounded.
// The host gate ds41-c765-no-rounded-esimd fails if a multi-item ESIMD kernel under src/arch/ds41 or tools/ds41_serve goes back to a plain sycl::range.
inline sycl::nd_range<1> esimd_items(size_t items) { return sycl::nd_range<1>(sycl::range<1>(items), sycl::range<1>(items % 16 == 0 ? 16 : 1)); }
// c751: every chunk offset and pointer a kernel touches is checked on the device: a chunk outside the mailbox region or a null pointer sets bit 2 of the status word
// (uncached store behind a system fence) and the work-item leaves WITHOUT touching memory; the host throws at the next check_peer. The host checks the same sizes
// before every launch (Exchange::peer_*); this is the second line. kErrWait = a spin timed out.
inline constexpr uint32_t kErrWait = 1, kErrBounds = 2;
inline bool chunk_ok(int64_t at, int64_t region_words) { return at >= 0 && at + kChunk <= region_words; }
struct MailK {};  // (unused tag)
struct SendGK;
struct TakeGK;
struct SendBK;
struct TakeBK;
struct SendEK;
struct TakeEK;
struct ReduceK;
struct RateK;

// ticks of the device clock (esimd::rdtsc) per second: a kernel that spins `ticks` and the wall time around it
inline void spin_ticks(sycl::queue &q, uint64_t ticks) {
  q.parallel_for<RateK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    const uint64_t t0 = dx::rdtsc();
    while (dx::rdtsc() - t0 < ticks) {
    }
  });
}
inline double rdtsc_rate(sycl::queue &q) {
  const uint64_t ticks = 50000000ull;
  spin_ticks(q, ticks);
  q.wait();
  double best = 0;
  for (int rep = 0; rep < 3; ++rep) {
    const auto a = std::chrono::steady_clock::now();
    spin_ticks(q, ticks);
    q.wait();
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
    if (dt > 0) best = std::max(best, static_cast<double>(ticks) / dt);
  }
  return best > 0 ? best : 1.0e8;
}

// the Qwen send: empty-valued words become NaN; one uncached block store
inline void mail_send32(uint32_t *peer_slot, dx::simd<uint32_t, kChunk> w) SYCL_ESIMD_FUNCTION {
  // c757: a payload word equal to the empty pattern is remapped to the canonical NaN. That is exact for the UNBIASED paths (reduce partials, embed rows: an all-ones fp32 / bf16-pair word IS a NaN, so
  // the receiver sees a NaN either way); every integer-capable path (gathers, broadcasts) carries the +1 bias and flags the one colliding word 0xFFFFFFFE before it gets here.
  w.merge(dx::simd<uint32_t, kChunk>(kMailNan), w == kMailEmpty);
  dx::block_store<uint32_t, kChunk>(peer_slot, w, kUc);
}
// the Qwen take (mail_take<32>): uncached block load, spin (bounded by wait_cycles; on timeout *error = 1 and the words are NaN), system fence between
// polls, then empty the slot again. If the error word is already set (an earlier collective timed out) nothing waits: the request is dropped anyway,
// and a dead rank must not cost wait_cycles per collective.
inline void mail_flag(uint32_t *error, uint32_t bit) SYCL_ESIMD_FUNCTION;
inline dx::simd<uint32_t, kChunk> mail_take32(uint32_t *slot, uint64_t wait_cycles, uint32_t *error, bool &ok_out) SYCL_ESIMD_FUNCTION {
  // c757: the error words are read FIRST. After a timeout / bounds failure of an earlier collective a full slot may be a stale one of the dropped request: it must never be accepted as data.
  const dx::simd<uint32_t, 16> e = dx::block_load<uint32_t, 16>(error, kUc);
  const dx::simd<uint32_t, 16> eb = dx::block_load<uint32_t, 16>(error + 32, kUc);
  const bool errset = e[0] != 0 || eb[0] != 0;
  dx::simd<uint32_t, kChunk> got = dx::block_load<uint32_t, kChunk>(slot, kUc);
  bool ok = !errset && !(got == kMailEmpty).any();
  if (!ok) {
    if (!errset) {
      const uint64_t t0 = dx::rdtsc();
      while (!ok) {
        dx::fence<dx::memory_kind::global, dx::fence_flush_op::none, dx::fence_scope::system>();
        got = dx::block_load<uint32_t, kChunk>(slot, kUc);
        ok = !(got == kMailEmpty).any();
        if (!ok) {
          const uint64_t now = dx::rdtsc();
          if (now - t0 > wait_cycles) break;
          while (dx::rdtsc() - now < kSpinPause) {
          }
        }
      }
      if (!ok) {  // uncached store behind a system fence: the host and later takes see it at once (they then skip their waits)
        mail_flag(error, kErrWait);
      }
    }
  }
  ok_out = ok;
  // success or failure, the slot is emptied again: a later collective must never find a stale full slot (a failed request is dropped, its words are not used)
  dx::block_store<uint32_t, kChunk>(slot, dx::simd<uint32_t, kChunk>(kMailEmpty), kUc);
  if (!ok) return dx::simd<uint32_t, kChunk>(kMailNan);
  return got;
}
// c751: a status bit set uncached behind a system fence (never an ordinary store: the takes read the word uncached)
// each kind has its OWN 64-byte line (line A = words 0..15: timeout; line B = words 32..47: bounds / null; words 16..31 and 48..63 are the host snapshot): a later flag of another
// kind can never overwrite an earlier one (the host ORs the lines). Uncached stores behind a system fence.
inline void mail_flag(uint32_t *error, uint32_t bit) SYCL_ESIMD_FUNCTION {
  dx::block_store<uint32_t, 16>(bit == kErrWait ? error : error + 32, dx::simd<uint32_t, 16>(bit), kUc);
  dx::fence<dx::memory_kind::global, dx::fence_flush_op::none, dx::fence_scope::system>();
}
// ---- gather: every rank sends its [rows][slice_words] slice(s) (up to 4 segments in ONE collective; each segment's rows are padded to `pw` words, a multiple
// of 32, and the segments follow each other in the region) to every rank's region of this parity; every rank takes the four senders' slices and (when dst != null)
// assembles [rows][ranks * slice_words] per segment. xm = bias for integer payloads (sent as value + xm, taken as word - xm; 0 for floats / bf16).
inline constexpr int kI8GroupsPerChunk = 3;  // 3 groups of 32 floats = 96 floats per 128-byte (32-word) chunk
inline constexpr int kI8ElemsPerChunk = kI8GroupsPerChunk * 32;
inline int64_t wire_i8_words(int64_t elems) { return ((elems + kI8ElemsPerChunk - 1) / kI8ElemsPerChunk) * kChunk; }
inline size_t bcs_i8_row_bytes(int64_t elems) { return static_cast<size_t>(elems) + static_cast<size_t>(elems / 32) * 2u; }

struct GSeg {
  const uint32_t *src = nullptr;
  uint32_t *dst = nullptr;  // assembled full rows (null: this rank takes but writes nothing)
  int64_t sw = 0, pw = 0, off = 0;  // slice words per row, padded words per row, first word of the segment in a sender's region
  int32_t cpr = 0;                  // chunks per row
  int32_t rows = 0;                 // rows of this segment (segments of one collective may differ)
  int32_t w16 = 0;                  // 0 = raw 32-bit, 1 = bf16 pairs (sw = elems/2), 2 = WIRE_I8 INT8-g32 (96 floats / 32-word chunk)
  int32_t orig_elems = 0;           // for w16 == 2: fp32 elements per slice row (multiple of 32)
};
struct GSegs {
  int n = 0;
  GSeg s[4];
};
inline void send_gather(sycl::queue &q, GSegs g, Ptr4<uint32_t> dst, uint32_t xm, int64_t region_words, uint32_t *error) {
  size_t items = 0;
  for (int i = 0; i < g.n; ++i) items += static_cast<size_t>(g.s[i].rows) * static_cast<size_t>(g.s[i].cpr);
  if (items == 0) return;  // c751: no empty launch
  q.parallel_for<SendGK>(esimd_items(items), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    int i = static_cast<int>(it.get_global_id(0));
    int k = 0;
    while (k < g.n - 1 && i >= g.s[k].rows * g.s[k].cpr) {
      i -= g.s[k].rows * g.s[k].cpr;
      ++k;
    }
    const int cpr = g.s[k].cpr;
    const int row = i / cpr, c = i % cpr;
    const int64_t sw = g.s[k].sw;
    const int64_t at = g.s[k].off + static_cast<int64_t>(row) * g.s[k].pw + c * kChunk;
    if (!g.s[k].src || !chunk_ok(at, region_words)) {  // c751: second line of defence (the host checked the same before the launch)
      mail_flag(error, kErrBounds);
      return;
    }
    dx::simd<uint32_t, kChunk> lane(0, 1);
    dx::simd<int32_t, kChunk> col = dx::simd<int32_t, kChunk>(lane) + c * kChunk;
    dx::simd_mask<kChunk> m = col < static_cast<int32_t>(sw);
    dx::simd<uint32_t, kChunk> off = dx::simd<uint32_t, kChunk>((dx::simd<int64_t, kChunk>(col) + static_cast<int64_t>(row) * sw) * 4);
    dx::simd<uint32_t, kChunk> v = dx::gather<uint32_t, kChunk>(g.s[k].src, off, m);
    v = dx::merge(v + xm, dx::simd<uint32_t, kChunk>(0), m);
    if (xm != 0 && (v == kMailEmpty).any()) mail_flag(error, kErrBounds);  // c757: a real word that lands on the empty pattern after the +xm bias (0xFFFFFFFE) must fail the request, never be remapped silently
    for (int r = 0; r < 4; ++r)
      if (dst.p[r]) mail_send32(dst.p[r] + at, v);
  });
}
inline void take_gather(sycl::queue &q, GSegs g, uint32_t *regions, int64_t stride_words, int ranks, uint32_t xm, uint64_t wait_cycles, uint32_t *error,
                        size_t max_threads = kTakeThreads) {  // region = stride_words
  size_t items = 0;
  for (int i = 0; i < g.n; ++i) items += static_cast<size_t>(g.s[i].rows) * static_cast<size_t>(ranks) * static_cast<size_t>(g.s[i].cpr);
  if (items == 0) return;  // c751: no empty launch
  const size_t nthr = std::min<size_t>(items, std::max<size_t>(1, max_threads));
  q.parallel_for<TakeGK>(esimd_items(nthr), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    for (size_t idx = it.get_global_id(0); idx < items; idx += nthr) {
      int i = static_cast<int>(idx);    int k = 0;
    while (k < g.n - 1 && i >= g.s[k].rows * ranks * g.s[k].cpr) {
      i -= g.s[k].rows * ranks * g.s[k].cpr;
      ++k;
    }
    const int cpr = g.s[k].cpr;
    const int row = i / (ranks * cpr), rem = i % (ranks * cpr), s = rem / cpr, c = rem % cpr;
    const int64_t sw = g.s[k].sw;
    const int64_t inner = g.s[k].off + static_cast<int64_t>(row) * g.s[k].pw + c * kChunk;
    if (s >= ranks || !chunk_ok(inner, stride_words)) {  // c751
      mail_flag(error, kErrBounds);
      continue;
    }
    bool tok = true;
    dx::simd<uint32_t, kChunk> got = mail_take32(regions + static_cast<int64_t>(s) * stride_words + inner, wait_cycles, error, tok);
    if (g.s[k].dst && tok) {  // a failed take writes nothing: the request is dropped by check_peer, ids are never NaN
      dx::simd<uint32_t, kChunk> lane(0, 1);
      dx::simd<int32_t, kChunk> col = dx::simd<int32_t, kChunk>(lane) + c * kChunk;
      dx::simd_mask<kChunk> m = col < static_cast<int32_t>(sw);
      dx::simd<uint32_t, kChunk> off = dx::simd<uint32_t, kChunk>((dx::simd<int64_t, kChunk>(col) + static_cast<int64_t>(row) * sw * ranks + s * sw) * 4);
      dx::scatter<uint32_t, kChunk>(g.s[k].dst, off, got - xm, m);
    }
      }
  });
}

// ======================================================================================================================================
// c787 XEN_DS41_MOE_XCHG: the same gather (same region layout, same words, same +xm bias, same parity regions: the payload bits are identical), but fewer, bigger steps per
// work-item. The 128-byte-chunk gather above does, per chunk, 2 uncached loads of the error words + 1 uncached slot load + 1 uncached store (take) and one 128-byte store
// per peer (send), with 128 take work-items looping over all chunks: at R=1 the MoE act gather has 112 chunks x 4 senders, at R=4 448 x 4, and the measured cost grew 3.5x
// for 4x rows (c782: 48 -> 166 us per layer). Qwen's mailbox_esimd.hpp sends / takes messages of up to kMailMsgWords = 128 words (mail_send_words / mail_take_words):
// here one work-item handles a GROUP of up to 4 chunks (one 128-word uncached message per peer, one slot load, one empty store), reads the error words ONCE per group,
// and the take kernel gets more work-items (XEN_DS41_MOE_XCHG_THREADS, default 512).
// (A fused one-launch send+take was dropped in c787: gathers here are in place (src == dst), so a take's scatter could overwrite rows another item has not sent yet; send and take stay two launches on the in-order queue.)
// QWEN-MATCH: kernels/comm/mailbox_esimd.hpp mail_send_words / mail_take_words (128-word messages).
// ======================================================================================================================================
inline constexpr int kGroupChunks = 4;
inline constexpr int kGroupWords = kGroupChunks * kChunk;
template <int N>
inline void mail_sendN(uint32_t *peer_slot, dx::simd<uint32_t, N> w) SYCL_ESIMD_FUNCTION {
  w.merge(dx::simd<uint32_t, N>(kMailNan), w == kMailEmpty);
  dx::block_store<uint32_t, N>(peer_slot, w, kUc);
}
// N words of one slot: spin until no word is empty (bounded), empty the slot. errset = the error words were already non-zero when the item started (the c757 rule: never accept a stale slot then).
template <int N>
inline dx::simd<uint32_t, N> mail_takeN(uint32_t *slot, bool errset, uint64_t wait_cycles, uint32_t *error, bool &ok_out) SYCL_ESIMD_FUNCTION {
  dx::simd<uint32_t, N> got = dx::block_load<uint32_t, N>(slot, kUc);
  bool ok = !errset && !(got == kMailEmpty).any();
  if (!ok && !errset) {
    const uint64_t t0 = dx::rdtsc();
    while (!ok) {
      dx::fence<dx::memory_kind::global, dx::fence_flush_op::none, dx::fence_scope::system>();
      got = dx::block_load<uint32_t, N>(slot, kUc);
      ok = !(got == kMailEmpty).any();
      if (!ok) {
        const uint64_t now = dx::rdtsc();
        if (now - t0 > wait_cycles) break;
        while (dx::rdtsc() - now < kSpinPause) {
        }
      }
    }
    if (!ok) mail_flag(error, kErrWait);
  }
  ok_out = ok;
  dx::block_store<uint32_t, N>(slot, dx::simd<uint32_t, N>(kMailEmpty), kUc);
  if (!ok) return dx::simd<uint32_t, N>(kMailNan);
  return got;
}
inline bool mail_errset(uint32_t *error) SYCL_ESIMD_FUNCTION {
  const dx::simd<uint32_t, 16> e = dx::block_load<uint32_t, 16>(error, kUc);
  const dx::simd<uint32_t, 16> eb = dx::block_load<uint32_t, 16>(error + 32, kUc);
  return e[0] != 0 || eb[0] != 0;
}
// groups of a segment: ceil(cpr / 4) per row
inline int seg_gpr(const GSeg &s) { return (s.cpr + kGroupChunks - 1) / kGroupChunks; }
// locate item i (0 <= i < sum rows * gpr): segment k, row, first chunk c0 and the number of chunks n (1..4) of the group
struct GItem {
  int k, row, c0, n;
};
inline GItem group_item(const GSegs &g, int i) SYCL_ESIMD_FUNCTION {
  int k = 0;
  while (k < g.n - 1 && i >= g.s[k].rows * seg_gpr(g.s[k])) {
    i -= g.s[k].rows * seg_gpr(g.s[k]);
    ++k;
  }
  const int gpr = seg_gpr(g.s[k]);
  GItem it;
  it.k = k;
  it.row = i / gpr;
  it.c0 = (i % gpr) * kGroupChunks;
  it.n = (g.s[k].cpr - it.c0 < 4) ? (g.s[k].cpr - it.c0) : 4;
  return it;
}
// send `n` consecutive chunks starting at chunk c0 of (segment k, row) to the four ranks
template <int N>
inline void send_group_n(const GSeg &s, int row, int c0, Ptr4<uint32_t> dst, uint32_t xm, int64_t region_words, uint32_t *error) SYCL_ESIMD_FUNCTION {
  constexpr int NC = N / kChunk;
  const int64_t at = s.off + static_cast<int64_t>(row) * s.pw + static_cast<int64_t>(c0) * kChunk;
  if (!s.src || at < 0 || at + N > region_words) {
    mail_flag(error, kErrBounds);
    return;
  }
  dx::simd<uint32_t, N> lane(0, 1);
  dx::simd_mask<N> m = (dx::simd<int32_t, N>(lane) + c0 * kChunk) < static_cast<int32_t>(s.sw);
  dx::simd<uint32_t, N> v(0);
  for (int j = 0; j < NC; ++j) {  // the source gather stays in 32-lane pieces
    dx::simd<int32_t, kChunk> colj = dx::simd<int32_t, kChunk>(dx::simd<uint32_t, kChunk>(lane.template select<kChunk, 1>(0))) + (c0 + j) * kChunk;
    dx::simd_mask<kChunk> mj = colj < static_cast<int32_t>(s.sw);
    if (s.w16 == 2) {  // v1.4.5 Wave-3 WIRE_I8: 3 groups of 32 floats (96 floats) per 32-word chunk (24 u8-code words + 3 fp32 scales + 5 pad)
      dx::simd<uint32_t, kChunk> chunk_w(0u);
      const int64_t chunk_id = static_cast<int64_t>(c0 + j);
      const float *src_row = reinterpret_cast<const float *>(s.src) + static_cast<int64_t>(row) * s.orig_elems;
      const dx::simd<uint32_t, 32> l32(0, 1);
#pragma unroll
      for (int g = 0; g < kI8GroupsPerChunk; ++g) {
        const int64_t e0 = chunk_id * kI8ElemsPerChunk + g * 32;
        if (e0 + 32 <= s.orig_elems) {
          const dx::simd<float, 32> vf = dx::gather<float, 32>(src_row + e0, l32 * 4u);
          const float mx = dx::hmax<float>(dx::abs(vf));
          const float sc = mx > 0.f ? mx * (1.f / 127.f) : 0.f;
          const float inv = mx > 0.f ? (127.f / mx) : 0.f;
          dx::simd<float, 32> qf = dx::rnde<float, 32>(vf * inv);
          qf = dx::min<float, 32>(dx::max<float, 32>(qf, dx::simd<float, 32>(-127.f)), dx::simd<float, 32>(127.f));
          dx::simd<uint8_t, 32> u8 = dx::convert<uint8_t>(dx::convert<int>(qf) + 127);
          chunk_w.template select<8, 1>(g * 8) = u8.template bit_cast_view<uint32_t>().read();
          dx::simd<float, 1> sc1(sc);
          chunk_w[24 + g] = sc1.template bit_cast_view<uint32_t>()[0];
        }
      }
      v.template select<kChunk, 1>(j * kChunk) = chunk_w;
    } else if (s.w16 == 1) {  // c787b: wire word w = (bf16(x[2w]), bf16(x[2w+1])), round to nearest even; an fp32 row has 2 * sw columns
      dx::simd<uint32_t, kChunk> offa = dx::simd<uint32_t, kChunk>((dx::simd<int64_t, kChunk>(colj) * 2 + static_cast<int64_t>(row) * s.sw * 2) * 4);
      dx::simd<uint32_t, kChunk> lo = dx::gather<uint32_t, kChunk>(s.src, offa, mj), hi = dx::gather<uint32_t, kChunk>(s.src, offa + 4, mj);
      const dx::simd_mask<kChunk> nan_lo = (lo & 0x7FFFFFFFu) > 0x7F800000u, nan_hi = (hi & 0x7FFFFFFFu) > 0x7F800000u;  // a NaN must stay a NaN (the rounding add would wrap 0x7FFFFFFF to 0)
      lo = dx::merge(dx::simd<uint32_t, kChunk>(0x7FC0u), (lo + 0x7FFFu + ((lo >> 16) & 1u)) >> 16, nan_lo);
      hi = dx::merge(dx::simd<uint32_t, kChunk>(0x7FC00000u), (hi + 0x7FFFu + ((hi >> 16) & 1u)) & 0xFFFF0000u, nan_hi);
      v.template select<kChunk, 1>(j * kChunk) = lo | hi;
    } else {
      dx::simd<uint32_t, kChunk> off = dx::simd<uint32_t, kChunk>((dx::simd<int64_t, kChunk>(colj) + static_cast<int64_t>(row) * s.sw) * 4);
      v.template select<kChunk, 1>(j * kChunk) = dx::gather<uint32_t, kChunk>(s.src, off, mj);
    }
  }
  v = dx::merge(v + xm, dx::simd<uint32_t, N>(0), m);
  if (xm != 0 && (v == kMailEmpty).any()) mail_flag(error, kErrBounds);
  for (int r = 0; r < 4; ++r)
    if (dst.p[r]) mail_sendN<N>(dst.p[r] + at, v);
}
inline void send_group(const GSegs &g, const GItem &it, Ptr4<uint32_t> dst, uint32_t xm, int64_t region_words, uint32_t *error) SYCL_ESIMD_FUNCTION {
  if (it.n == kGroupChunks) {
    send_group_n<kGroupWords>(g.s[it.k], it.row, it.c0, dst, xm, region_words, error);
  } else {
    for (int j = 0; j < it.n; ++j) send_group_n<kChunk>(g.s[it.k], it.row, it.c0 + j, dst, xm, region_words, error);
  }
}
template <int N>
inline void take_group_n(const GSeg &s, int row, int c0, int sender, const uint32_t *slot_base, int64_t stride_words, int ranks, uint32_t xm, bool errset, uint64_t wait_cycles,
                         uint32_t *error) SYCL_ESIMD_FUNCTION {
  constexpr int NC = N / kChunk;
  const int64_t inner = s.off + static_cast<int64_t>(row) * s.pw + static_cast<int64_t>(c0) * kChunk;
  if (sender >= ranks || inner < 0 || inner + N > stride_words) {
    mail_flag(error, kErrBounds);
    return;
  }
  bool tok = true;
  dx::simd<uint32_t, N> got = mail_takeN<N>(const_cast<uint32_t *>(slot_base) + static_cast<int64_t>(sender) * stride_words + inner, errset, wait_cycles, error, tok);
  if (s.dst && tok) {
    got = got - xm;
    dx::simd<uint32_t, N> lane(0, 1);
    for (int j = 0; j < NC; ++j) {
      dx::simd<int32_t, kChunk> colj = dx::simd<int32_t, kChunk>(dx::simd<uint32_t, kChunk>(lane.template select<kChunk, 1>(0))) + (c0 + j) * kChunk;
      dx::simd_mask<kChunk> mj = colj < static_cast<int32_t>(s.sw);
      dx::simd<uint32_t, kChunk> w = dx::simd<uint32_t, kChunk>(got.template select<kChunk, 1>(j * kChunk));
      if (s.w16 == 2) {  // v1.4.5 Wave-3 WIRE_I8: unpack 3 groups of 32 int8+scale back to fp32
        const int64_t chunk_id = static_cast<int64_t>(c0 + j);
        const int64_t base = static_cast<int64_t>(row) * s.orig_elems * ranks + static_cast<int64_t>(sender) * s.orig_elems;
        float *dst_row = reinterpret_cast<float *>(s.dst) + base;
        const dx::simd<uint32_t, 32> l32(0, 1);
#pragma unroll
        for (int g = 0; g < kI8GroupsPerChunk; ++g) {
          const int64_t e0 = chunk_id * kI8ElemsPerChunk + g * 32;
          if (e0 + 32 <= s.orig_elems) {
            dx::simd<uint32_t, 8> cw = w.template select<8, 1>(g * 8);
            const dx::simd<uint8_t, 32> u8 = cw.template bit_cast_view<uint8_t>().read();
            dx::simd<uint32_t, 1> su(w[24 + g]);
            const float sc = su.template bit_cast_view<float>()[0];
            const dx::simd<float, 32> vf = dx::convert<float>(dx::convert<int>(u8) - 127) * sc;
            dx::scatter<float, 32>(dst_row + e0, l32 * 4u, vf);
          }
        }
      } else if (s.w16 == 1) {  // c787b: widen the bf16 pairs back to two fp32 each (exact)
        const int64_t base = static_cast<int64_t>(row) * s.sw * 2 * ranks + sender * s.sw * 2;
        dx::simd<uint32_t, kChunk> offa = dx::simd<uint32_t, kChunk>((dx::simd<int64_t, kChunk>(colj) * 2 + base) * 4);
        dx::scatter<uint32_t, kChunk>(s.dst, offa, w << 16, mj);
        dx::scatter<uint32_t, kChunk>(s.dst, offa + 4, w & 0xFFFF0000u, mj);
      } else {
        dx::simd<uint32_t, kChunk> off = dx::simd<uint32_t, kChunk>((dx::simd<int64_t, kChunk>(colj) + static_cast<int64_t>(row) * s.sw * ranks + sender * s.sw) * 4);
        dx::scatter<uint32_t, kChunk>(s.dst, off, w, mj);
      }
    }
  }
}
inline void take_group(const GSegs &g, const GItem &it, int sender, const uint32_t *regions, int64_t stride_words, int ranks, uint32_t xm, uint64_t wait_cycles, uint32_t *error)
    SYCL_ESIMD_FUNCTION {
  if (it.n == kGroupChunks) {
    take_group_n<kGroupWords>(g.s[it.k], it.row, it.c0, sender, regions, stride_words, ranks, xm, mail_errset(error), wait_cycles, error);
  } else {
    for (int j = 0; j < it.n; ++j)  // c787 audit: the error words are read again before every chunk of a partial group (a timeout of an earlier chunk must stop the later ones)
      take_group_n<kChunk>(g.s[it.k], it.row, it.c0 + j, sender, regions, stride_words, ranks, xm, mail_errset(error), wait_cycles, error);
  }
}
struct SendGfK;
struct TakeGfK;
inline size_t group_items(const GSegs &g) {
  size_t items = 0;
  for (int i = 0; i < g.n; ++i) items += static_cast<size_t>(g.s[i].rows) * static_cast<size_t>(seg_gpr(g.s[i]));
  return items;
}
inline void send_gather_fast(sycl::queue &q, GSegs g, Ptr4<uint32_t> dst, uint32_t xm, int64_t region_words, uint32_t *error) {
  const size_t items = group_items(g);
  if (items == 0) return;
  q.parallel_for<SendGfK>(esimd_items(items), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const GItem gi = group_item(g, static_cast<int>(it.get_global_id(0)));
    send_group(g, gi, dst, xm, region_words, error);
  });
}
inline void take_gather_fast(sycl::queue &q, GSegs g, uint32_t *regions, int64_t stride_words, int ranks, uint32_t xm, uint64_t wait_cycles, uint32_t *error, size_t max_threads) {
  const size_t items = group_items(g) * static_cast<size_t>(ranks);
  if (items == 0) return;
  const size_t per = group_items(g);
  const size_t nthr = std::min<size_t>(items, std::max<size_t>(1, max_threads));
  q.parallel_for<TakeGfK>(esimd_items(nthr), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    for (size_t idx = it.get_global_id(0); idx < items; idx += nthr) {
      const int sender = static_cast<int>(idx / per);  // sender-major: the groups of one sender are adjacent (they arrive together)
      const GItem gi = group_item(g, static_cast<int>(idx % per));
      take_group(g, gi, sender, regions, stride_words, ranks, xm, wait_cycles, error);
    }
  });
}
// ---- broadcast (region = [marker chunk][payload]): every rank sends a marker chunk; the owner also sends its payload; every rank takes all four markers
// and the owner's payload.
inline void send_bcast(sycl::queue &q, GSegs g, bool owner, Ptr4<uint32_t> dst, uint32_t xm, int64_t region_words, uint32_t *error) {
  int total = 0;
  for (int i = 0; i < g.n; ++i) total += g.s[i].cpr;
  const size_t items = 1 + (owner ? static_cast<size_t>(total) : 0);
  if (items == 0) return;  // c751: no empty launch
  q.parallel_for<SendBK>(esimd_items(items), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    int i = static_cast<int>(it.get_global_id(0));
    dx::simd<uint32_t, kChunk> v(0);
    int64_t at = 0;
    if (i > 0) {
      --i;
      int k = 0;
      while (k < g.n - 1 && i >= g.s[k].cpr) {
        i -= g.s[k].cpr;
        ++k;
      }
      const int c = i;
      dx::simd<uint32_t, kChunk> lane(0, 1);
      dx::simd<int32_t, kChunk> col = dx::simd<int32_t, kChunk>(lane) + c * kChunk;
      dx::simd_mask<kChunk> m = col < static_cast<int32_t>(g.s[k].sw);
      dx::simd<uint32_t, kChunk> off = dx::simd<uint32_t, kChunk>(dx::simd<int64_t, kChunk>(col) * 4);
      at = kChunk + g.s[k].off + static_cast<int64_t>(c) * kChunk;
      if (!g.s[k].src || !chunk_ok(at, region_words)) {  // c751
        mail_flag(error, kErrBounds);
        return;
      }
      v = dx::gather<uint32_t, kChunk>(g.s[k].src, off, m);
      v = dx::merge(v + xm, dx::simd<uint32_t, kChunk>(0), m);
      if (xm != 0 && (v == kMailEmpty).any()) mail_flag(error, kErrBounds);  // c750: a real integer word that lands on the empty pattern after the +xm bias (value 0xFFFFFFFE) would arrive as NaN - xm: fail loudly (the send still goes out so no rank hangs; check_peer reports the error word)
    }
    for (int r = 0; r < 4; ++r)
      if (dst.p[r]) mail_send32(dst.p[r] + at, v);
  });
}
inline void take_bcast(sycl::queue &q, GSegs g, uint32_t *regions, int64_t stride_words, int owner, int ranks, uint32_t xm, uint64_t wait_cycles, uint32_t *error,
                       size_t max_threads = kTakeThreads) {
  int total = 0;
  for (int i = 0; i < g.n; ++i) total += g.s[i].cpr;
  const size_t items = static_cast<size_t>(ranks) + static_cast<size_t>(total);
  if (items == 0) return;  // c751: no empty launch
  const size_t nthr = std::min<size_t>(items, std::max<size_t>(1, max_threads));
  q.parallel_for<TakeBK>(esimd_items(nthr), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    for (size_t idx = it.get_global_id(0); idx < items; idx += nthr) {
      int i = static_cast<int>(idx);    if (i < ranks) {
      { bool ok_; (void)mail_take32(regions + i * stride_words, wait_cycles, error, ok_); }
      continue;
    }
    i -= ranks;
    int k = 0;
    while (k < g.n - 1 && i >= g.s[k].cpr) {
      i -= g.s[k].cpr;
      ++k;
    }
    const int c = i;
    const int64_t inner = kChunk + g.s[k].off + static_cast<int64_t>(c) * kChunk;
    if (owner < 0 || owner >= ranks || !g.s[k].dst || !chunk_ok(inner, stride_words)) {  // c751
      mail_flag(error, kErrBounds);
      continue;
    }
    bool tok = true;
    dx::simd<uint32_t, kChunk> got = mail_take32(regions + static_cast<int64_t>(owner) * stride_words + inner, wait_cycles, error, tok);
    if (!tok) continue;
    dx::simd<uint32_t, kChunk> lane(0, 1);
    dx::simd<int32_t, kChunk> col = dx::simd<int32_t, kChunk>(lane) + c * kChunk;
    dx::simd_mask<kChunk> m = col < static_cast<int32_t>(g.s[k].sw);
    dx::scatter<uint32_t, kChunk>(g.s[k].dst, dx::simd<uint32_t, kChunk>(dx::simd<int64_t, kChunk>(col) * 4), got - xm, m);
      }
  });
}

// ---- embed rows (region = [marker chunk][rows x row_words]): row t is owned by one rank; row_words is a multiple of 32.
struct EmbedRows {
  int32_t n = 0;
  int32_t owner[kMaxEmbedRows] = {};
  int64_t src_word[kMaxEmbedRows] = {};  // word offset of the owned row in this rank's embedding slice (valid where owner == this rank)
};
inline void send_embed(sycl::queue &q, const uint32_t *table, EmbedRows er, int rank, int64_t row_words, Ptr4<uint32_t> dst, int64_t region_words, uint32_t *error) {
  const int cpr = static_cast<int>(row_words / kChunk);
  int owned = 0;
  for (int t = 0; t < er.n; ++t) owned += er.owner[t] == rank;
  const size_t items = 1 + static_cast<size_t>(owned) * cpr;
  if (items == 0) return;  // c751: no empty launch
  q.parallel_for<SendEK>(esimd_items(items), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int i = static_cast<int>(it.get_global_id(0));
    dx::simd<uint32_t, kChunk> v(0);
    int64_t at = 0;
    if (i > 0) {
      const int k = (i - 1) / cpr, c = (i - 1) % cpr;
      int t = 0, seen = 0;
      for (int u = 0; u < er.n; ++u)
        if (er.owner[u] == rank) {
          if (seen == k) t = u;
          ++seen;
        }
      at = (static_cast<int64_t>(t) * row_words + static_cast<int64_t>(c) * kChunk) + kChunk;
      if (!table || t < 0 || t >= er.n || !chunk_ok(at, region_words)) {  // c751
        mail_flag(error, kErrBounds);
        return;
      }
      dx::simd<uint32_t, kChunk> lane(0, 1);
      dx::simd<uint32_t, kChunk> off = dx::simd<uint32_t, kChunk>((dx::simd<int64_t, kChunk>(lane) + (er.src_word[t] + static_cast<int64_t>(c) * kChunk)) * 4);
      v = dx::gather<uint32_t, kChunk>(table, off);
    }
    for (int k2 = 0; k2 < 4; ++k2)
      if (dst.p[k2]) mail_send32(dst.p[k2] + at, v);
  });
}
inline void take_embed(sycl::queue &q, uint32_t *regions, int64_t stride_words, uint32_t *dst, EmbedRows er, int64_t row_words, int ranks, uint64_t wait_cycles,
                       uint32_t *error) {
  const int cpr = static_cast<int>(row_words / kChunk);
  const size_t items = static_cast<size_t>(ranks) + static_cast<size_t>(er.n) * cpr;
  if (items == 0) return;  // c751: no empty launch
  const size_t nthr = std::min<size_t>(items, kTakeThreads);
  q.parallel_for<TakeEK>(esimd_items(nthr), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    for (size_t idx = it.get_global_id(0); idx < items; idx += nthr) {
      const int i = static_cast<int>(idx);    if (i < ranks) {
      { bool ok_; (void)mail_take32(regions + i * stride_words, wait_cycles, error, ok_); }
      continue;
    }
    const int t = (i - ranks) / cpr, c = (i - ranks) % cpr;
    const int64_t inner = kChunk + static_cast<int64_t>(t) * row_words + static_cast<int64_t>(c) * kChunk;
    if (t >= er.n || er.owner[t] < 0 || er.owner[t] >= ranks || !dst || !chunk_ok(inner, stride_words)) {  // c751
      mail_flag(error, kErrBounds);
      continue;
    }
    bool tok = true;
    dx::simd<uint32_t, kChunk> got = mail_take32(regions + static_cast<int64_t>(er.owner[t]) * stride_words + inner, wait_cycles, error, tok);
    if (!tok) continue;
    dx::simd<uint32_t, kChunk> lane(0, 1);
    dx::simd<uint32_t, kChunk> off = dx::simd<uint32_t, kChunk>((dx::simd<int64_t, kChunk>(lane) + (static_cast<int64_t>(t) * row_words + static_cast<int64_t>(c) * kChunk)) * 4);
    dx::scatter<uint32_t, kChunk>(dst, off, got);
      }
  });
}

// ---- c751: uncached init / reset / read of the mailboxes and the status word. The protocol reads and writes these words with uncached accesses; an ordinary q.memset / q.memcpy
// goes through the cache and could leave the receiver an old line (audit of 31886d4). Every host-side touch of them now uses the same uncached accesses behind a system fence.
struct FillK;
struct StatusClrK;
struct StatusRdK;
// every word of [p, p + words) := kMailEmpty (words a multiple of 32, p 128-byte aligned)
inline void fill_empty(sycl::queue &q, uint32_t *p, int64_t words) {
  const size_t items = static_cast<size_t>(words / kChunk);
  if (items == 0) return;
  q.parallel_for<FillK>(esimd_items(items), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    dx::block_store<uint32_t, kChunk>(p + static_cast<int64_t>(it.get_global_id(0)) * kChunk, dx::simd<uint32_t, kChunk>(kMailEmpty), kUc);
    dx::fence<dx::memory_kind::global, dx::fence_flush_op::none, dx::fence_scope::system>();
  });
}
// both status lines (words 0..15 and 32..47) := 0, uncached
inline void clear_status(sycl::queue &q, uint32_t *status) {
  q.parallel_for<StatusClrK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    dx::block_store<uint32_t, 16>(status, dx::simd<uint32_t, 16>(0u), kUc);
    dx::block_store<uint32_t, 16>(status + 32, dx::simd<uint32_t, 16>(0u), kUc);
    dx::fence<dx::memory_kind::global, dx::fence_flush_op::none, dx::fence_scope::system>();
  });
}
// both lines read uncached; the OR of the two goes to word 16 (and a copy of each to 17 / 18) of the same allocation, which the host then reads with a memcpy. REQUIRES an in-order queue
// (the memcpy that follows must not start before this kernel ends; Exchange::enable_peer refuses an out-of-order queue).
inline void snapshot_status(sycl::queue &q, uint32_t *status) {
  q.parallel_for<StatusRdK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    dx::fence<dx::memory_kind::global, dx::fence_flush_op::none, dx::fence_scope::system>();
    const dx::simd<uint32_t, 16> a = dx::block_load<uint32_t, 16>(status, kUc);
    const dx::simd<uint32_t, 16> b = dx::block_load<uint32_t, 16>(status + 32, kUc);
    dx::simd<uint32_t, 16> o(0u);
    o[0] = a[0] | b[0];
    o[1] = a[0];
    o[2] = b[0];
    dx::block_store<uint32_t, 16>(status + 16, o);
  });
}

// ---- Qwen-layout all-reduce (c726 mode): every rank sends its fp32 partial [n] to every rank (region [ranks][padded n]); every rank takes the four partials and writes
// out[i] = (p0 + p1) + (p2 + p3), the same order and bits on every rank (the pair sums are made opaque by the runtime zero so the build cannot reassociate).
inline void take_reduce(sycl::queue &q, uint32_t *regions, int64_t stride_words, float *out, int64_t n, int64_t pw, int ranks, float zero, uint64_t wait_cycles, uint32_t *error,
                        size_t max_threads = kTakeThreads) {
  const int cpr = static_cast<int>(pw / kChunk);
  const size_t items = static_cast<size_t>(cpr);
  if (items == 0) return;  // c751: no empty launch
  const size_t nthr = std::min<size_t>(items, std::max<size_t>(1, max_threads));
  q.parallel_for<ReduceK>(esimd_items(nthr), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    for (size_t idx = it.get_global_id(0); idx < items; idx += nthr) {
      const int c = static_cast<int>(idx);    if (ranks != 4 || !out || !chunk_ok(static_cast<int64_t>(c) * kChunk, stride_words)) {  // c751
      mail_flag(error, kErrBounds);
      continue;
    }
    dx::simd<float, kChunk> p[4];
    bool all_ok = true;
    for (int s = 0; s < 4; ++s) {  // exactly 4 senders (Exchange::reduce_sum refuses other rank counts)
      bool tok = true;
      dx::simd<uint32_t, kChunk> got = mail_take32(regions + s * stride_words + c * kChunk, wait_cycles, error, tok);
      all_ok = all_ok && tok;
      p[s] = got.template bit_cast_view<float>().read();
    }
    if (!all_ok) continue;
    dx::simd<float, kChunk> a = p[0] + p[1], b = p[2] + p[3];
    a = a + zero;
    b = b + zero;
    dx::simd<float, kChunk> r = a + b;
    dx::simd<uint32_t, kChunk> lane(0, 1);
    dx::simd<int32_t, kChunk> col = dx::simd<int32_t, kChunk>(lane) + c * kChunk;
    dx::simd_mask<kChunk> m = col < static_cast<int32_t>(n);
    dx::scatter<float, kChunk>(out, dx::simd<uint32_t, kChunk>(lane) * 4 + static_cast<uint32_t>(c * kChunk * 4), r, m);
      }
  });
}


// ---- v1.4.5 Wave-3: WIRE_I8 all-reduce & Level-Zero BCS prefill ESIMD kernels (all nd_range via esimd_items) ----
struct SendReduceI8K;
struct TakeReduceI8K;
struct BcsQuantI8K;
struct BcsDeqGatherI8K;
struct BcsAssembleRawK;

inline void send_reduce_i8(sycl::queue &q, const float *partial, int64_t n, Ptr4<uint32_t> dst, int64_t region_words, uint32_t *error) {
  const int64_t cpr = (n + kI8ElemsPerChunk - 1) / kI8ElemsPerChunk;
  if (cpr <= 0) return;
  q.parallel_for<SendReduceI8K>(esimd_items(static_cast<size_t>(cpr)), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int64_t c = static_cast<int64_t>(it.get_global_id(0));
    const int64_t at = c * kChunk;
    if (!partial || !chunk_ok(at, region_words)) {
      mail_flag(error, kErrBounds);
      return;
    }
    dx::simd<uint32_t, kChunk> chunk_w(0u);
    const dx::simd<uint32_t, 32> l32(0, 1);
#pragma unroll
    for (int g = 0; g < kI8GroupsPerChunk; ++g) {
      const int64_t e0 = c * kI8ElemsPerChunk + g * 32;
      if (e0 + 32 <= n) {
        const dx::simd<float, 32> vf = dx::gather<float, 32>(partial + e0, l32 * 4u);
        const float mx = dx::hmax<float>(dx::abs(vf));
        const float sc = mx > 0.f ? mx * (1.f / 127.f) : 0.f;
        const float inv = mx > 0.f ? (127.f / mx) : 0.f;
        dx::simd<float, 32> qf = dx::rnde<float, 32>(vf * inv);
        qf = dx::min<float, 32>(dx::max<float, 32>(qf, dx::simd<float, 32>(-127.f)), dx::simd<float, 32>(127.f));
        dx::simd<uint8_t, 32> u8 = dx::convert<uint8_t>(dx::convert<int>(qf) + 127);
        chunk_w.template select<8, 1>(g * 8) = u8.template bit_cast_view<uint32_t>().read();
        dx::simd<float, 1> sc1(sc);
        chunk_w[24 + g] = sc1.template bit_cast_view<uint32_t>()[0];
      }
    }
    for (int r = 0; r < 4; ++r)
      if (dst.p[r]) mail_send32(dst.p[r] + at, chunk_w);
  });
}

inline void take_reduce_i8(sycl::queue &q, uint32_t *regions, int64_t stride_words, float *out, int64_t n, int ranks, float zero,
                           uint64_t wait_cycles, uint32_t *error, size_t max_threads = kTakeThreads) {
  const int64_t cpr = (n + kI8ElemsPerChunk - 1) / kI8ElemsPerChunk;
  if (cpr <= 0) return;
  const size_t items = static_cast<size_t>(cpr);
  const size_t nthr = std::min<size_t>(items, std::max<size_t>(1, max_threads));
  q.parallel_for<TakeReduceI8K>(esimd_items(nthr), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const dx::simd<uint32_t, 32> l32(0, 1);
    for (size_t idx = it.get_global_id(0); idx < items; idx += nthr) {
      const int64_t c = static_cast<int64_t>(idx);
      if (ranks != 4 || !out || !chunk_ok(c * kChunk, stride_words)) {
        mail_flag(error, kErrBounds);
        continue;
      }
      dx::simd<uint32_t, kChunk> w[4];
      bool all_ok = true;
      for (int s = 0; s < 4; ++s) {
        bool tok = true;
        w[s] = mail_take32(regions + static_cast<int64_t>(s) * stride_words + c * kChunk, wait_cycles, error, tok);
        all_ok = all_ok && tok;
      }
      if (!all_ok) continue;
#pragma unroll
      for (int g = 0; g < kI8GroupsPerChunk; ++g) {
        const int64_t e0 = c * kI8ElemsPerChunk + g * 32;
        if (e0 + 32 <= n) {
          dx::simd<float, 32> p[4];
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            dx::simd<uint32_t, 8> cw = w[s].template select<8, 1>(g * 8);
            const dx::simd<uint8_t, 32> u8 = cw.template bit_cast_view<uint8_t>().read();
            dx::simd<uint32_t, 1> su(w[s][24 + g]);
            const float sc = su.template bit_cast_view<float>()[0];
            p[s] = dx::convert<float>(dx::convert<int>(u8) - 127) * sc;
          }
          dx::simd<float, 32> a = (p[0] + p[1]) + zero;
          dx::simd<float, 32> b = (p[2] + p[3]) + zero;
          dx::scatter<float, 32>(out + e0, l32 * 4u, a + b);
        }
      }
    }
  });
}

inline sycl::event bcs_quant_i8(sycl::queue &q, const float *src, int rows, int64_t slice_elems, uint8_t *blob) {
  if (slice_elems % 32 != 0) throw std::invalid_argument("ds41 bcs_quant_i8: slice_elems must be a multiple of 32");
  const int64_t ng = slice_elems / 32;
  const size_t row_b = bcs_i8_row_bytes(slice_elems);
  const size_t items = static_cast<size_t>(rows) * static_cast<size_t>(ng);
  if (items == 0) return sycl::event{};
  return q.parallel_for<BcsQuantI8K>(esimd_items(items), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t idx = it.get_global_id(0);
    const int64_t row = static_cast<int64_t>(idx / static_cast<size_t>(ng));
    const int64_t g = static_cast<int64_t>(idx % static_cast<size_t>(ng));
    const dx::simd<uint32_t, 32> l32(0, 1);
    const dx::simd<float, 32> vf = dx::gather<float, 32>(src + row * slice_elems + g * 32, l32 * 4u);
    const float mx = dx::hmax<float>(dx::abs(vf));
    const sycl::ext::oneapi::bfloat16 sc_b = static_cast<sycl::ext::oneapi::bfloat16>(mx * (1.f / 127.f));
    const float sc = static_cast<float>(sc_b);
    const float inv = sc > 0.f ? (1.f / sc) : 0.f;
    dx::simd<float, 32> qf = dx::rnde<float, 32>(vf * inv);
    qf = dx::min<float, 32>(dx::max<float, 32>(qf, dx::simd<float, 32>(-127.f)), dx::simd<float, 32>(127.f));
    dx::simd<uint8_t, 32> u8 = dx::convert<uint8_t>(dx::convert<int>(qf) + 127);
    uint8_t *rb = blob + static_cast<size_t>(row) * row_b;
    dx::block_store<uint8_t, 32>(rb + static_cast<size_t>(g) * 32u, u8);
    reinterpret_cast<sycl::ext::oneapi::bfloat16 *>(rb + static_cast<size_t>(slice_elems))[g] = sc_b;
  });
}

inline sycl::event bcs_deq_gather_i8(sycl::queue &q, Ptr4<const uint8_t> blobs, int my_rank, int rows, int64_t slice_elems, float *dst) {
  if (slice_elems % 32 != 0) throw std::invalid_argument("ds41 bcs_deq_gather_i8: slice_elems must be a multiple of 32");
  const int64_t ng = slice_elems / 32;
  const size_t row_b = bcs_i8_row_bytes(slice_elems);
  const size_t items = static_cast<size_t>(rows) * 4u * static_cast<size_t>(ng);
  if (items == 0) return sycl::event{};
  constexpr auto kPeerUc = dx::properties{dx::cache_hint_L1<dx::cache_hint::uncached>, dx::cache_hint_L2<dx::cache_hint::uncached>};
  return q.parallel_for<BcsDeqGatherI8K>(esimd_items(items), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t idx = it.get_global_id(0);
    const size_t per_row = 4u * static_cast<size_t>(ng);
    const int64_t row = static_cast<int64_t>(idx / per_row);
    const size_t rem = idx % per_row;
    const int s = static_cast<int>(rem / static_cast<size_t>(ng));
    const int64_t g = static_cast<int64_t>(rem % static_cast<size_t>(ng));
    const uint8_t *rb = blobs.p[s] + static_cast<size_t>(row) * row_b;
    dx::simd<uint8_t, 32> u8;
    float sc = 0.f;
    if (s == my_rank) {
      u8 = dx::block_load<uint8_t, 32>(rb + static_cast<size_t>(g) * 32u);
      sc = static_cast<float>(reinterpret_cast<const sycl::ext::oneapi::bfloat16 *>(rb + static_cast<size_t>(slice_elems))[g]);
    } else {
      u8 = dx::block_load<uint8_t, 32>(rb + static_cast<size_t>(g) * 32u, kPeerUc);
      dx::simd<uint16_t, 1> sb = dx::gather<uint16_t, 1>(reinterpret_cast<const uint16_t *>(rb + static_cast<size_t>(slice_elems)),
                                                               dx::simd<uint32_t, 1>(static_cast<uint32_t>(g * 2)), kPeerUc);
      const sycl::ext::oneapi::bfloat16 sc_bf = sb.template bit_cast_view<sycl::ext::oneapi::bfloat16>().read()[0];
      sc = static_cast<float>(sc_bf);
    }
    const dx::simd<float, 32> vf = dx::convert<float>(dx::convert<int>(u8) - 127) * sc;
    const dx::simd<uint32_t, 32> l32(0, 1);
    dx::scatter<float, 32>(dst + row * 4 * slice_elems + static_cast<int64_t>(s) * slice_elems + g * 32, l32 * 4u, vf);
  });
}

inline sycl::event bcs_assemble_raw(sycl::queue &q, Ptr4<const uint32_t> blobs, int my_rank, int rows, int64_t sw, uint32_t *dst) {
  const int64_t cpr = (sw + kChunk - 1) / kChunk;
  const size_t items = static_cast<size_t>(rows) * 4u * static_cast<size_t>(cpr);
  if (items == 0) return sycl::event{};
  constexpr auto kPeerUc = dx::properties{dx::cache_hint_L1<dx::cache_hint::uncached>, dx::cache_hint_L2<dx::cache_hint::uncached>};
  return q.parallel_for<BcsAssembleRawK>(esimd_items(items), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t idx = it.get_global_id(0);
    const size_t per_row = 4u * static_cast<size_t>(cpr);
    const int64_t row = static_cast<int64_t>(idx / per_row);
    const size_t rem = idx % per_row;
    const int s = static_cast<int>(rem / static_cast<size_t>(cpr));
    const int64_t c = static_cast<int64_t>(rem % static_cast<size_t>(cpr));
    const dx::simd<uint32_t, kChunk> lane(0, 1);
    const dx::simd<int32_t, kChunk> col = dx::simd<int32_t, kChunk>(lane) + static_cast<int32_t>(c * kChunk);
    const dx::simd_mask<kChunk> m = col < static_cast<int32_t>(sw);
    const dx::simd<uint32_t, kChunk> soff = dx::simd<uint32_t, kChunk>((dx::simd<int64_t, kChunk>(col) + row * sw) * 4);
    dx::simd<uint32_t, kChunk> v;
    if (s == my_rank) v = dx::gather<uint32_t, kChunk>(blobs.p[s], soff, m);
    else v = dx::gather<uint32_t, kChunk>(blobs.p[s], soff, m, kPeerUc);
    const dx::simd<uint32_t, kChunk> doff = dx::simd<uint32_t, kChunk>((dx::simd<int64_t, kChunk>(col) + row * sw * 4 + static_cast<int64_t>(s) * sw) * 4);
    dx::scatter<uint32_t, kChunk>(dst, doff, v, m);
  });
}

}  // namespace xenithium::arch::ds41::px
