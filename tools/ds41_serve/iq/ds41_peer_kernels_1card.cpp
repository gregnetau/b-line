// c765: ONE-card check of the TP4 exchange kernels (src/arch/ds41/peer_flags.hpp) at any row count, no peers, no model.
// The four "receiver" regions a send writes are four regions of ONE buffer on this card, and the take assembles from four "sender" regions that all hold this
// card's own slices, so every assembled row must be [slice][slice][slice][slice] and every region must be empty again afterwards. Same kernels, same launch
// sizes as the 4-card exchange (send items = rows x chunks per row; the take loops over rows x 4 x chunks).
// Plus case "x": a minimal ESIMD kernel over a plain sycl::range (8 words per item: id * 8 + j + bias, with a GSegs-like capture) to show whether DPC++
// range rounding (a sycl::range launch of >= 1024 items that is not a multiple of 16 runs the __pf_kernel_wrapper copy) changes an ESIMD kernel's results.
// That kernel stays on a plain sycl::range ON PURPOSE (it is the diagnostic); the exchange kernels must not (c765 fix: nd_range like Qwen's wire.cpp).
// usage: xenithium-ds41-peer-kernels-1card --pci 0000:83:00.0 [--rows 1,2,...] [--cases gbrx] [--items 1000,1024,1040,1043,...]
//   SYCL_PARALLEL_FOR_RANGE_ROUNDING_TRACE=1 makes the runtime print every rounded launch; SYCL_DISABLE_PARALLEL_FOR_RANGE_ROUNDING=1 turns rounding off.
// Lock the card (/tmp/octo-cardN.lock) before running it. Our port on Niluthon's Xenithium (Apache-2.0).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#include "peer_flags.hpp"
#include "xenithium/rt/device.hpp"
#include "xenithium/rt/l0.hpp"

namespace px = xenithium::arch::ds41::px;
namespace dx = sycl::ext::intel::esimd;

static int g_bad = 0;
static uint32_t pat(uint32_t tag, int64_t i) {
  uint64_t x = (static_cast<uint64_t>(tag) + 7) * 0xC2B2AE3D27D4EB4Full ^ static_cast<uint64_t>(i) * 0x165667B19E3779F9ull;
  x ^= x >> 29;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 32;
  uint32_t v = static_cast<uint32_t>(x);
  if (v == px::kMailEmpty || v == px::kMailEmpty - 1u) v = 0x7FC00001u;  // the protocol's reserved word (and the one that becomes it after the +1 broadcast bias)
  return v;
}
static int64_t pad32(int64_t w) { return (w + px::kChunk - 1) / px::kChunk * px::kChunk; }
// region stride in words: a multiple of 128 words, so the fill of 4 regions is a multiple of 16 chunks (that launch is then never range-rounded, whichever build)
static int64_t stride_of(int64_t words) { return (words + px::kChunk + 127) / 128 * 128; }

template <class T>
static std::vector<T> rd(sycl::queue &q, const T *p, size_t n) {
  std::vector<T> h(n);
  q.wait();
  q.memcpy(h.data(), p, n * sizeof(T)).wait();
  return h;
}
static void report(const char *what, int rows, int nseg, size_t bad, size_t n, size_t first, uint32_t got, uint32_t want) {
  if (!bad) return;
  ++g_bad;
  std::printf("MISMATCH %s rows %d nseg %d: %zu of %zu words differ, first at %zu got %08x want %08x (got - want = %d)\n", what, rows, nseg, bad, n, first, got, want,
              static_cast<int>(got - want));
}
static uint32_t status_of(sycl::queue &q, uint32_t *st) {
  px::snapshot_status(q, st);
  uint32_t v[16] = {};
  q.memcpy(v, st + 16, sizeof(v)).wait();
  if (v[0]) {
    px::clear_status(q, st);
    q.wait();
  }
  return v[0];
}

struct GatherShape {
  const char *name;
  std::vector<int64_t> sw;  // words per row of each segment
  std::vector<int> mult;    // rows of the segment = rows * mult
};

// one gather collective (send + take) of `rows` rows on this card; returns the send items (= the launch size of the send kernel)
static size_t gather_case(sycl::queue &q, uint32_t *st, uint64_t wait_cycles, const GatherShape &S, int rows, uint32_t tag) {
  const int nseg = static_cast<int>(S.sw.size());
  px::GSegs g;
  g.n = nseg;
  int64_t off = 0;
  std::vector<uint32_t *> src(nseg), dst(nseg);
  std::vector<std::vector<uint32_t>> hsrc(nseg);
  for (int k = 0; k < nseg; ++k) {
    px::GSeg &s = g.s[k];
    s.sw = S.sw[k];
    s.pw = pad32(s.sw);
    s.cpr = static_cast<int32_t>(s.pw / px::kChunk);
    s.rows = rows * S.mult[k];
    s.off = off;
    off += static_cast<int64_t>(s.rows) * s.pw;
    const size_t n = static_cast<size_t>(s.rows) * static_cast<size_t>(s.sw);
    hsrc[k].resize(n);
    for (size_t i = 0; i < n; ++i) hsrc[k][i] = pat(tag * 8 + static_cast<uint32_t>(k), static_cast<int64_t>(i));
    src[k] = sycl::malloc_device<uint32_t>(n + 32, q);
    dst[k] = sycl::malloc_device<uint32_t>(4 * n + 32, q);
    if (!src[k] || !dst[k]) throw std::runtime_error("1card: device alloc failed");
    q.memcpy(src[k], hsrc[k].data(), n * 4).wait();
    q.memset(dst[k], 0x5A, (4 * n + 32) * 4).wait();
    s.src = src[k];
    s.dst = dst[k];
  }
  const int64_t stride = stride_of(off);  // words per region (at least one spare chunk)
  uint32_t *regions = sycl::aligned_alloc_device<uint32_t>(128, static_cast<size_t>(4 * stride), q);
  if (!regions) throw std::runtime_error("1card: region alloc failed");
  px::fill_empty(q, regions, 4 * stride);
  q.wait();
  px::Ptr4<uint32_t> to;
  for (int r = 0; r < 4; ++r) to.p[r] = regions + r * stride;
  size_t items = 0;
  for (int k = 0; k < nseg; ++k) items += static_cast<size_t>(g.s[k].rows) * static_cast<size_t>(g.s[k].cpr);
  // 1) the send alone: every chunk of every region = the slice words (0 past sw)
  px::send_gather(q, g, to, 0u, stride, st);
  {
    const auto h = rd(q, regions, static_cast<size_t>(4 * stride));
    size_t bad = 0, first = 0;
    uint32_t gw = 0, ww = 0;
    for (int r = 0; r < 4; ++r)
      for (int k = 0; k < nseg; ++k)
        for (int row = 0; row < g.s[k].rows; ++row)
          for (int64_t w = 0; w < g.s[k].pw; ++w) {
            const size_t at = static_cast<size_t>(r * stride + g.s[k].off + static_cast<int64_t>(row) * g.s[k].pw + w);
            const uint32_t want = w < g.s[k].sw ? hsrc[k][static_cast<size_t>(row * g.s[k].sw + w)] : 0u;
            if (h[at] != want && !bad++) first = at, gw = h[at], ww = want;
          }
    report("send", rows, nseg, bad, static_cast<size_t>(4 * off), first, gw, ww);
  }
  // 2) the take: dst rows = four copies of the slice, regions empty again
  px::take_gather(q, g, regions, stride, 4, 0u, wait_cycles, st);
  for (int k = 0; k < nseg; ++k) {
    const size_t n = static_cast<size_t>(g.s[k].rows) * static_cast<size_t>(g.s[k].sw);
    const auto h = rd(q, dst[k], 4 * n);
    size_t bad = 0, first = 0;
    uint32_t gw = 0, ww = 0;
    for (int row = 0; row < g.s[k].rows; ++row)
      for (int s = 0; s < 4; ++s)
        for (int64_t j = 0; j < g.s[k].sw; ++j) {
          const size_t at = static_cast<size_t>((static_cast<int64_t>(row) * 4 + s) * g.s[k].sw + j);
          const uint32_t want = hsrc[k][static_cast<size_t>(row * g.s[k].sw + j)];
          if (h[at] != want && !bad++) first = at, gw = h[at], ww = want;
        }
    report("take", rows, nseg, bad, 4 * n, first, gw, ww);
  }
  {
    const auto h = rd(q, regions, static_cast<size_t>(4 * stride));
    size_t bad = 0, first = 0;
    for (size_t i = 0; i < h.size(); ++i)
      if (h[i] != px::kMailEmpty && !bad++) first = i;
    report("regions-empty-after-take", rows, nseg, bad, h.size(), first, bad ? h[first] : 0u, px::kMailEmpty);
  }
  if (const uint32_t s = status_of(q, st)) {
    ++g_bad;
    std::printf("STATUS %s rows %d nseg %d: status word %u (1 = spin timeout, 2 = bounds / null)\n", S.name, rows, nseg, s);
  }
  for (int k = 0; k < nseg; ++k) {
    sycl::free(src[k], q);
    sycl::free(dst[k], q);
  }
  sycl::free(regions, q);
  return items;
}

// owner 0 broadcasts ids ([rows][512] int32, incl. -1) and nvalid ([rows]) in ONE collective (xm = +1 bias, as Exchange::peer_broadcast_segs)
static size_t bcast_case(sycl::queue &q, uint32_t *st, uint64_t wait_cycles, int rows, uint32_t tag) {
  const size_t ni = static_cast<size_t>(rows) * 512, nn = static_cast<size_t>(rows);
  std::vector<uint32_t> hi(ni), hn(nn);
  for (size_t i = 0; i < ni; ++i) hi[i] = (i % 7 == 0) ? 0xFFFFFFFFu : pat(tag, static_cast<int64_t>(i)) % 100000u;
  for (size_t i = 0; i < nn; ++i) hn[i] = static_cast<uint32_t>(i % 511);
  uint32_t *si = sycl::malloc_device<uint32_t>(ni + 32, q), *sn = sycl::malloc_device<uint32_t>(nn + 32, q);
  uint32_t *di = sycl::malloc_device<uint32_t>(ni + 32, q), *dn = sycl::malloc_device<uint32_t>(nn + 32, q);
  q.memcpy(si, hi.data(), ni * 4).wait();
  q.memcpy(sn, hn.data(), nn * 4).wait();
  q.memset(di, 0x11, ni * 4).wait();
  q.memset(dn, 0x11, nn * 4).wait();
  px::GSegs g;
  g.n = 2;
  const uint32_t *srcs[2] = {si, sn};
  uint32_t *dsts[2] = {di, dn};
  const size_t ns[2] = {ni, nn};
  int64_t off = 0;
  for (int k = 0; k < 2; ++k) {
    px::GSeg &s = g.s[k];
    s.src = srcs[k];
    s.dst = dsts[k];
    s.sw = static_cast<int64_t>(ns[k]);
    s.pw = pad32(s.sw);
    s.cpr = static_cast<int32_t>(s.pw / px::kChunk);
    s.rows = 1;
    s.off = off;
    off += s.pw;
  }
  const int64_t stride = stride_of(px::kChunk + off);
  uint32_t *regions = sycl::aligned_alloc_device<uint32_t>(128, static_cast<size_t>(4 * stride), q);
  px::fill_empty(q, regions, 4 * stride);
  q.wait();
  px::Ptr4<uint32_t> to;
  for (int r = 0; r < 4; ++r) to.p[r] = regions + r * stride;
  px::send_bcast(q, g, true, to, 1u, stride, st);
  px::take_bcast(q, g, regions, stride, 0, 4, 1u, wait_cycles, st);
  const auto gi = rd(q, di, ni), gn = rd(q, dn, nn);
  size_t bad = 0, first = 0;
  for (size_t i = 0; i < ni; ++i)
    if (gi[i] != hi[i] && !bad++) first = i;
  report("bcast ids", rows, 2, bad, ni, first, bad ? gi[first] : 0u, bad ? hi[first] : 0u);
  bad = 0;
  for (size_t i = 0; i < nn; ++i)
    if (gn[i] != hn[i] && !bad++) first = i;
  report("bcast nvalid", rows, 2, bad, nn, first, bad ? gn[first] : 0u, bad ? hn[first] : 0u);
  if (const uint32_t s = status_of(q, st)) {
    ++g_bad;
    std::printf("STATUS bcast rows %d: status word %u\n", rows, s);
  }
  // the senders other than the owner only sent a marker: their payload chunks are still full of our owner payload in this one-card setup (the owner wrote every
  // region), so the regions are NOT checked empty here (the take empties only the four markers and the owner's payload, as in the 4-card protocol)
  sycl::free(si, q);
  sycl::free(sn, q);
  sycl::free(di, q);
  sycl::free(dn, q);
  sycl::free(regions, q);
  return 1 + static_cast<size_t>(g.s[0].cpr + g.s[1].cpr);
}

// fp32 reduce of [rows * 5120]: the four "partials" are all this card's, so out = (p + p) + (p + p) = 4p exactly
static size_t reduce_case(sycl::queue &q, uint32_t *st, uint64_t wait_cycles, int rows, uint32_t tag) {
  const int64_t n = static_cast<int64_t>(rows) * 5120;
  std::vector<float> hp(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) hp[static_cast<size_t>(i)] = static_cast<float>(static_cast<int32_t>(pat(tag, i) % 2001u) - 1000) * 0.25f;
  float *p = sycl::malloc_device<float>(static_cast<size_t>(n) + 32, q), *out = sycl::malloc_device<float>(static_cast<size_t>(n) + 32, q);
  q.memcpy(p, hp.data(), hp.size() * 4).wait();
  px::GSegs g;
  g.n = 1;
  g.s[0].src = reinterpret_cast<const uint32_t *>(p);
  g.s[0].sw = n;
  g.s[0].pw = pad32(n);
  g.s[0].cpr = static_cast<int32_t>(g.s[0].pw / px::kChunk);
  g.s[0].rows = 1;
  const int64_t stride = stride_of(g.s[0].pw);
  uint32_t *regions = sycl::aligned_alloc_device<uint32_t>(128, static_cast<size_t>(4 * stride), q);
  px::fill_empty(q, regions, 4 * stride);
  q.wait();
  px::Ptr4<uint32_t> to;
  for (int r = 0; r < 4; ++r) to.p[r] = regions + r * stride;
  px::send_gather(q, g, to, 0u, stride, st);
  px::take_reduce(q, regions, stride, out, n, g.s[0].pw, 4, 0.0f, wait_cycles, st);
  const auto h = rd(q, out, static_cast<size_t>(n));
  size_t bad = 0, first = 0;
  uint32_t gw = 0, ww = 0;
  for (int64_t i = 0; i < n; ++i) {
    const float v = hp[static_cast<size_t>(i)], want = (v + v) + (v + v);
    uint32_t a, b;
    std::memcpy(&a, &h[static_cast<size_t>(i)], 4);
    std::memcpy(&b, &want, 4);
    if (a != b && !bad++) first = static_cast<size_t>(i), gw = a, ww = b;
  }
  report("reduce", rows, 1, bad, static_cast<size_t>(n), first, gw, ww);
  if (const uint32_t s = status_of(q, st)) {
    ++g_bad;
    std::printf("STATUS reduce rows %d: status word %u\n", rows, s);
  }
  sycl::free(p, q);
  sycl::free(out, q);
  sycl::free(regions, q);
  return static_cast<size_t>(g.s[0].cpr);
}

// ---- the diagnostic: a minimal ESIMD kernel over a PLAIN sycl::range (deliberately; see the header)
struct RrCapture {
  int n = 0;
  const uint32_t *p[4] = {nullptr, nullptr, nullptr, nullptr};
};
struct RrK;
static void range_case(sycl::queue &q, size_t items) {
  uint32_t *out = sycl::malloc_device<uint32_t>(items * 8 + 64, q);
  q.memset(out, 0, (items * 8 + 64) * 4).wait();
  RrCapture cap;
  cap.n = 3;  // a GSegs-like capture with a small int first, as the exchange kernels have (g.n)
  const uint32_t bias = 0;
  q.parallel_for<RrK>(sycl::range<1>(items), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {  // c765-allow-plain-range (the diagnostic itself)
    const uint32_t base = static_cast<uint32_t>(id[0]) * 8u;
    dx::simd<uint32_t, 8> v(base, 1);
    v += bias;
    if (cap.p[0] != nullptr || cap.n < 0) v = 0xDEADBEEFu;  // never true: keeps the capture alive
    dx::block_store<uint32_t, 8>(out + base, v);
  });
  const auto h = rd(q, out, items * 8 + 64);
  size_t bad = 0, first = 0;
  for (size_t i = 0; i < items * 8 + 64; ++i) {
    const uint32_t want = i < items * 8 ? static_cast<uint32_t>(i) : 0u;
    if (h[i] != want && !bad++) first = i;
  }
  const bool rounded = items >= 1024 && items % 16 != 0;
  std::printf("range %6zu items (runtime rounding rule: %s): %s", items, rounded ? "ROUNDED" : "not rounded", bad ? "WRONG" : "ok");
  if (bad) {
    ++g_bad;
    std::printf(" (%zu of %zu words, first at %zu got %08x want %08x)", bad, items * 8 + 64, first, h[first], first < items * 8 ? static_cast<uint32_t>(first) : 0u);
  }
  std::printf("\n");
  sycl::free(out, q);
}

int main(int argc, char **argv) {
  std::string pci;
  std::vector<int> rows_list = {1, 2, 3, 4, 5, 8, 16, 24, 25, 32, 48, 64, 96, 128, 141, 149, 152, 160, 192, 200, 256, 300, 384, 448, 500, 512};
  std::vector<size_t> items_list = {1000, 1008, 1023, 1024, 1025, 1040, 1043, 1064, 1120, 1512, 1551, 2048, 2115, 4099};
  std::string cases = "gbrx";
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
    auto ints = [&](const std::string &s, auto &out) {
      out.clear();
      std::stringstream ss(s);
      std::string t;
      while (std::getline(ss, t, ',')) out.push_back(static_cast<typename std::decay_t<decltype(out)>::value_type>(std::atoll(t.c_str())));
    };
    if (a == "--pci") pci = next();
    else if (a == "--rows") ints(next(), rows_list);
    else if (a == "--items") ints(next(), items_list);
    else if (a == "--cases") cases = next();
  }
  if (pci.empty()) {
    std::fprintf(stderr, "need --pci <bdf>\n");
    return 2;
  }
  xenithium::l0::Loader loader = xenithium::l0::Loader::open();
  size_t found = loader.size();
  for (size_t k = 0; k < loader.size(); ++k)
    if (loader.info(k).pci_bdf() == pci) found = k;
  if (found == loader.size()) {
    std::fprintf(stderr, "card %s not visible\n", pci.c_str());
    return 2;
  }
  xenithium::Device dev = xenithium::Device::open(loader, found);
  sycl::queue &q = dev.compute();
  uint32_t *st = sycl::aligned_alloc_device<uint32_t>(128, 64, q);
  q.memset(st, 0, 256).wait();
  px::clear_status(q, st);
  q.wait();
  const uint64_t wait_cycles = static_cast<uint64_t>(px::rdtsc_rate(q) * 2.0);
  std::printf("1card: %s, spin limit 2 s = %llu ticks, cases %s\n", pci.c_str(), static_cast<unsigned long long>(wait_cycles), cases.c_str());
  const std::vector<GatherShape> shapes = {
      {"qr+kv", {160, 64}, {1, 1}},
      {"qr+kv+ckv", {160, 64, 128}, {1, 1, 1}},
      {"qr+kv+ckv+csc", {160, 64, 128, 128}, {1, 1, 1, 1}},
      {"act+sact", {576, 576}, {6, 1}},
      {"hcmix", {6}, {1}},
  };
  uint32_t tag = 1;
  if (cases.find('x') != std::string::npos)
    for (size_t n : items_list) range_case(q, n);
  for (int rows : rows_list) {
    std::string line = "rows " + std::to_string(rows) + ":";
    const int before = g_bad;
    if (cases.find('g') != std::string::npos)
      for (const auto &S : shapes) {
        const size_t it = gather_case(q, st, wait_cycles, S, rows, ++tag);
        line += std::string(" ") + S.name + "(send " + std::to_string(it) + (it >= 1024 && it % 16 ? " R" : "") + ")";
      }
    if (cases.find('b') != std::string::npos) {
      const size_t it = bcast_case(q, st, wait_cycles, rows, ++tag);
      line += " bcast(send " + std::to_string(it) + (it >= 1024 && it % 16 ? " R" : "") + ")";
    }
    if (cases.find('r') != std::string::npos && rows <= 64) {
      const size_t it = reduce_case(q, st, wait_cycles, rows, ++tag);
      line += " reduce(send " + std::to_string(it) + (it >= 1024 && it % 16 ? " R" : "") + ")";
    }
    std::printf("%s %s\n", line.c_str(), g_bad == before ? "ok" : "WRONG");
    std::fflush(stdout);
  }
  // v1.4.5 Wave-3: silicon verification of ds41 WIRE_I8 (w16==2, 96 floats/chunk) + send/take_reduce_i8 + BCS INT8-g32 & raw assemble
  {
    const int w_rows = 16;
    const int64_t w_elems = 1792;  // D/4 = 56 * 32 (exact ds41 hidden slice)
    const size_t n_src = static_cast<size_t>(w_rows) * static_cast<size_t>(w_elems);
    std::vector<float> h_src(n_src);
    for (size_t i = 0; i < n_src; ++i)
      h_src[i] = static_cast<float>(static_cast<int>((i * 73u + 19u) % 2001u) - 1000) * 0.003f;
    float *d_src = sycl::malloc_device<float>(n_src, q);
    float *d_dst = sycl::malloc_device<float>(4 * n_src, q);
    q.memcpy(d_src, h_src.data(), n_src * sizeof(float)).wait();
    q.memset(d_dst, 0, 4 * n_src * sizeof(float)).wait();
    px::GSegs wg{};
    wg.n = 1;
    wg.s[0].src = reinterpret_cast<const uint32_t *>(d_src);
    wg.s[0].dst = reinterpret_cast<uint32_t *>(d_dst);
    wg.s[0].w16 = 2;
    wg.s[0].orig_elems = static_cast<int32_t>(w_elems);
    wg.s[0].sw = px::wire_i8_words(w_elems);
    wg.s[0].pw = pad32(wg.s[0].sw);
    wg.s[0].cpr = static_cast<int32_t>(wg.s[0].pw / px::kChunk);
    wg.s[0].rows = w_rows;
    wg.s[0].off = 0;
    const int64_t w_stride = stride_of(static_cast<int64_t>(w_rows) * wg.s[0].pw);
    uint32_t *w_reg = sycl::aligned_alloc_device<uint32_t>(128, static_cast<size_t>(4 * w_stride), q);
    px::fill_empty(q, w_reg, 4 * w_stride);
    px::Ptr4<uint32_t> w_to;
    for (int r = 0; r < 4; ++r) w_to.p[r] = w_reg + r * w_stride;
    px::send_gather_fast(q, wg, w_to, 1u, w_stride, st);
    px::take_gather_fast(q, wg, w_reg, w_stride, 4, 1u, wait_cycles, st, 512);
    const auto h_got = rd(q, d_dst, 4 * n_src);
    const uint32_t st_w = status_of(q, st);
    double max_err = 0.0;
    for (int r = 0; r < w_rows; ++r)
      for (int s2 = 0; s2 < 4; ++s2)
        for (int64_t e = 0; e < w_elems; ++e)
          max_err = std::max(max_err, std::abs(static_cast<double>(h_got[(static_cast<size_t>(r) * 4 + s2) * w_elems + e]) - h_src[static_cast<size_t>(r) * w_elems + e]));
    if (st_w != 0 || max_err > 0.03) {
      ++g_bad;
      std::printf("FAIL WIRE_I8 gather: st=%u max_err=%.6f\n", st_w, max_err);
    } else {
      std::printf("WIRE_I8 gather (rows=%d elems=%lld, 32.1%% fewer chunks vs bf16): PASS (max_err=%.6f, st=0)\n",
                  w_rows, static_cast<long long>(w_elems), max_err);
    }
    const int64_t r_n = 7168;
    float *d_rout = sycl::malloc_device<float>(static_cast<size_t>(r_n), q);
    px::fill_empty(q, w_reg, 4 * w_stride);
    px::send_reduce_i8(q, d_src, r_n, w_to, w_stride, st);
    px::take_reduce_i8(q, w_reg, w_stride, d_rout, r_n, 4, 0.0f, wait_cycles, st, 128);
    const auto h_rout = rd(q, d_rout, static_cast<size_t>(r_n));
    const uint32_t st_r = status_of(q, st);
    double max_rerr = 0.0;
    for (int64_t i = 0; i < r_n; ++i) max_rerr = std::max(max_rerr, std::abs(h_rout[static_cast<size_t>(i)] - 4.0 * h_src[static_cast<size_t>(i)]));
    if (st_r != 0 || max_rerr > 0.12) {
      ++g_bad;
      std::printf("FAIL WIRE_I8 reduce: st=%u max_err=%.6f\n", st_r, max_rerr);
    } else {
      std::printf("WIRE_I8 reduce (n=%lld): PASS (max_err=%.6f, st=0)\n", static_cast<long long>(r_n), max_rerr);
    }
    const size_t blob_b = static_cast<size_t>(w_rows) * px::bcs_i8_row_bytes(w_elems);
    uint8_t *d_blob = sycl::malloc_device<uint8_t>(blob_b, q);
    q.memset(d_dst, 0, 4 * n_src * sizeof(float)).wait();
    px::bcs_quant_i8(q, d_src, w_rows, w_elems, d_blob).wait();
    px::Ptr4<const uint8_t> b_ptrs{{d_blob, d_blob, d_blob, d_blob}};
    px::bcs_deq_gather_i8(q, b_ptrs, 0, w_rows, w_elems, d_dst).wait();
    const auto h_bcs = rd(q, d_dst, 4 * n_src);
    double max_berr = 0.0;
    for (int r = 0; r < w_rows; ++r)
      for (int s2 = 0; s2 < 4; ++s2)
        for (int64_t e = 0; e < w_elems; ++e)
          max_berr = std::max(max_berr, std::abs(static_cast<double>(h_bcs[(static_cast<size_t>(r) * 4 + s2) * w_elems + e]) - h_src[static_cast<size_t>(r) * w_elems + e]));
    if (max_berr > 0.035) {
      ++g_bad;
      std::printf("FAIL BCS INT8-g32 quant+deq_gather: max_err=%.6f\n", max_berr);
    } else {
      std::printf("BCS INT8-g32 quant+deq_gather (rows=%d elems=%lld, 46.9%% less traffic vs bf16): PASS (max_err=%.6f)\n",
                  w_rows, static_cast<long long>(w_elems), max_berr);
    }
    q.memset(d_dst, 0, 4 * n_src * sizeof(float)).wait();
    px::Ptr4<const uint32_t> r_ptrs{{reinterpret_cast<const uint32_t *>(d_src), reinterpret_cast<const uint32_t *>(d_src),
                                     reinterpret_cast<const uint32_t *>(d_src), reinterpret_cast<const uint32_t *>(d_src)}};
    px::bcs_assemble_raw(q, r_ptrs, 0, w_rows, w_elems, reinterpret_cast<uint32_t *>(d_dst)).wait();
    const auto h_raw = rd(q, d_dst, 4 * n_src);
    size_t raw_diff = 0;
    for (int r = 0; r < w_rows; ++r)
      for (int s2 = 0; s2 < 4; ++s2)
        for (int64_t e = 0; e < w_elems; ++e)
          if (h_raw[(static_cast<size_t>(r) * 4 + s2) * w_elems + e] != h_src[static_cast<size_t>(r) * w_elems + e]) ++raw_diff;
    if (raw_diff != 0) {
      ++g_bad;
      std::printf("FAIL BCS raw assemble: %zu diffs\n", raw_diff);
    } else {
      std::printf("BCS raw assemble (rows=%d elems=%lld): PASS (0 bit diffs)\n", w_rows, static_cast<long long>(w_elems));
    }
    sycl::free(d_blob, q);
    sycl::free(d_rout, q);
    sycl::free(w_reg, q);
    sycl::free(d_dst, q);
    sycl::free(d_src, q);
  }
  sycl::free(st, q);
  std::printf("1CARD RESULT: %s (%d failed checks; R = a launch the runtime rounds if it is a plain sycl::range)\n", g_bad ? "FAILED" : "ALL OK", g_bad);
  return g_bad ? 1 : 0;
}
