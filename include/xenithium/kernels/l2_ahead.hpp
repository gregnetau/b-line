#pragma once
// Xenithium · weights brought into L2 ahead of the matmul that reads them, by a kernel that leaves the memory idle (one that waits for the other cards, or
// works from registers). Hints only: no value depends on them. A 64-byte prefetch fills 256 bytes of L2 on Xe2, so one message covers 32 columns x 256 bytes.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <list>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

namespace xenithium::kernels {

struct L2Ahead {
  const void *w = nullptr;  // [n][kb] bytes (s4 weights, tag::ba: a column's k / 2 bytes lie together), 64-byte aligned
  int kb = 0, n = 0;        // kb a multiple of 64
  int off = 0, len = 0;     // the bytes [off, off + len) of every column
  int step = 256;           // 256 of every `step` bytes: a matmul that finds cached and uncached pieces in turn keeps the memory busy while it reads the former
  int pad = 0;
};
static_assert(sizeof(L2Ahead) == 32);
struct L2AheadSet {
  static constexpr int kN = 8;
  L2Ahead a[kN];
  // GPU cycles x 16 per message of all items together, 0: at once. At the memory's full rate every other access queues behind the prefetches: beside a kernel
  // that waits on short messages stay near 300 of a B60's 456 GB/s (8 KB per message).
  uint32_t cyc16 = 0;
  void add(const L2Ahead &x) {
    if (!x.w || x.len <= 0) return;
    for (auto &s : a)
      if (!s.w) {
        s = x;
        return;
      }
  }
};
// Sets in the cards' memory, where the kernels read them: as an argument a set would push them past the 512-byte payload limit (scripts/esimd-payload-check.py).
// Owned by the model or drafter whose kernels read them, and freed with it: destroy the pool after its graphs, with the queues that read it idle.
class L2AheadPool {
 public:
  L2AheadPool() = default;
  L2AheadPool(const L2AheadPool &) = delete;
  L2AheadPool &operator=(const L2AheadPool &) = delete;
  ~L2AheadPool();
  // s on q's card. Equal sets share one copy, and a copy is not changed or freed before the pool is, so a recorded graph may keep the pointer. An empty set
  // gives nullptr: nothing to prefetch. Written through a queue of its own (q may be recording), and in place when the call returns.
  const L2AheadSet *put(sycl::queue &q, const L2AheadSet &s);

 private:
  struct Card {
    sycl::queue q;
    std::vector<char *> chunks;
    size_t used = 0;                                 // sets written, over all chunks
    std::map<std::string, const L2AheadSet *> sets;  // by their bytes
  };
  std::mutex mu_;
  std::list<Card> cards_;
};

// cyc16 for a rate in GB/s, at a B60's 2.4 GHz (a faster or slower clock only shifts the pace)
inline uint32_t l2_ahead_pace(int gb_s) { return static_cast<uint32_t>(16. * 8192 * 2.4 / gb_s); }

// a matrix that lies in one piece, 256 of every `step` bytes
inline L2Ahead l2_ahead_flat(const void *w, size_t bytes, int step = 256) {
  const int kb = static_cast<int>(bytes / (32 * 256) * 256);
  return kb ? L2Ahead{w, kb, 32, 0, kb, step} : L2Ahead{};
}

// a small table (up to 8 KB of it)
inline L2Ahead l2_ahead_table(const void *p, size_t bytes) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~uintptr_t{255}, e = (reinterpret_cast<uintptr_t>(p) + bytes + 255) & ~uintptr_t{255};
  return p && bytes ? L2Ahead{reinterpret_cast<const void *>(a), 256, static_cast<int>(std::min<uintptr_t>((e - a) / 256, 32)), 0, 256} : L2Ahead{};
}

// item i of ni: its share of every entry's messages
SYCL_ESIMD_FUNCTION inline void l2_ahead(const L2AheadSet *s, int i, int ni) {
  namespace esimd = sycl::ext::intel::esimd;
  constexpr auto pp = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::cached>};
  // The messages are numbered through all entries, so no item ends up with more than one above its share (it would hold its work-group's next barrier for a
  // whole turn), and each takes its time by its size.
  constexpr auto lp = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>};
  const uint32_t *sp = reinterpret_cast<const uint32_t *>(s);
  esimd::simd<uint32_t, L2AheadSet::kN * 8> t = esimd::block_load<uint32_t, L2AheadSet::kN * 8>(sp, lp);
  esimd::simd<uint32_t, 1> tc = esimd::block_load<uint32_t, 1>(sp + L2AheadSet::kN * 8, lp);
  const uint32_t cyc16 = tc[0];
  const uint64_t t0 = cyc16 ? esimd::rdtsc() : 0;
  uint32_t next = static_cast<uint32_t>(i), first = 0, when = 0;  // (when: 1 / 16 cycles)
#pragma unroll
  for (int e = 0; e < L2AheadSet::kN; ++e) {
    esimd::simd<uint32_t, 8> f = t.template select<8, 1>(e * 8);
    const uint64_t w = static_cast<uint64_t>(static_cast<uint32_t>(f[1])) << 32 | static_cast<uint32_t>(f[0]);
    if (!w) break;
    const int kb = static_cast<int>(f[2]), n = static_cast<int>(f[3]), off = static_cast<int>(f[4]), len = static_cast<int>(f[5]), step = static_cast<int>(f[6]);
    const uint32_t cols = static_cast<uint32_t>(n + 31) / 32, msgs = cols * (static_cast<uint32_t>(len + step - 1) / static_cast<uint32_t>(step));
    const uint32_t cost = n < 32 ? cyc16 * static_cast<uint32_t>(n) / 32 : cyc16;
#pragma unroll 1
    for (; next < first + msgs; next += static_cast<uint32_t>(ni)) {
      const uint32_t m = next - first;
      if (cyc16) {
        const uint32_t due = (when + m * cost) / 16;
        while (static_cast<uint32_t>(esimd::rdtsc() - t0) < due) {
        }
      }
      esimd::prefetch_2d<uint32_t, 16, 32>(reinterpret_cast<const uint32_t *>(w), static_cast<unsigned>(kb) - 1, static_cast<unsigned>(n) - 1, static_cast<unsigned>(kb) - 1,
                                          (off + static_cast<int>(m / cols) * step) / 4, static_cast<int>(m % cols) * 32, pp);
    }
    first += msgs;
    when += msgs * cost;
  }
}

}  // namespace xenithium::kernels
