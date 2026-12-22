// Gate for the MoE decode block (kernels/moe/moe.hpp): router, top-k, routed int4 (or int8-row: test_w8_exact) experts, int8
// shared expert, weighted combine, and the two-card all-reduce through the mailbox.
// Synthetic weights at the model's dims (hidden 2560, inter 640, 512 experts, top-10) and at a
// small shape. Experts alias a few distinct blobs through the pointer table (the kernel reads
// whatever the table names), so the host reference only dequantises those. Not exact: the
// device sums fp32 in its own order where the reference sums in double, and device exp differs
// by an ulp, so outputs get the bound of the other step gates (2 bf16 ulps of max(|ref|, row
// rms), <= 1 % of elements off). Routing must equal the reference exactly; two cards must agree
// bit for bit; repeated steps must be bit-identical.
// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <random>
#include <thread>
#include <type_traits>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/moe/moe_cpu.hpp"
#include "xenithium/kernels/moe/moe_rows.hpp"
#include "route_tol.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/rt/fabric.hpp"

namespace {
namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

struct Cmp {
  double scaled = 0;
  size_t off = 0, n = 0;
};
Cmp compare(const std::vector<uint16_t> &a, const std::vector<float> &ref, size_t row) {
  Cmp c;
  c.n = a.size();
  for (size_t r0 = 0; r0 < a.size(); r0 += row) {
    double ss = 0;
    for (size_t i = r0; i < r0 + row; ++i) ss += static_cast<double>(ref[i]) * ref[i];
    const double rms = std::sqrt(ss / static_cast<double>(row));
    for (size_t i = r0; i < r0 + row; ++i) {
      const double d = std::fabs(k::bf16_value(a[i]) - ref[i]);
      c.off += k::bf16_value(a[i]) != ref[i];
      c.scaled = std::max(c.scaled, d / std::max({static_cast<double>(std::fabs(ref[i])), rms, 1e-30}));
    }
  }
  return c;
}
std::string cmp_text(const Cmp &c) {
  char b[128];
  std::snprintf(b, sizeof b, "worst %.2e of max(|ref|, rms), %zu / %zu differ (%.3f %%)", c.scaled, c.off, c.n, 100.0 * c.off / std::max<size_t>(1, c.n));
  return b;
}
bool cmp_ok(const Cmp &c) { return c.scaled <= 1.0 / 128 && c.off * 100 <= c.n; }

// One synthetic expert: GPTQ tensors + its packed blob + the dequantised reference.
struct Expert {
  std::vector<uint8_t> blob;
  k::MoeRefExpert ref;
};
k::MoeBlobLayout layout_of(int H, int I, size_t *stride) {
  k::MoeBlobLayout l;
  l.gu_codes = 0;
  l.dn_codes = static_cast<size_t>(H) * 2 * I / 2;
  l.gu_scales = l.dn_codes + static_cast<size_t>(I) * H / 2;
  l.dn_scales = l.gu_scales + static_cast<size_t>(H / 128) * 2 * I * 2;
  *stride = (l.dn_scales + static_cast<size_t>(I / 128) * H * 2 + 4095) / 4096 * 4096;
  return l;
}
// qweight [k/8][n] random nibbles, scales fp16 [k/128][n]; dequant w[k][n].
void gptq(std::mt19937 &rng, int n, int kk, float smax, std::vector<uint32_t> &qw, std::vector<sycl::half> &sc, std::vector<float> &deq) {
  qw.resize(static_cast<size_t>(kk / 8) * n);
  sc.resize(static_cast<size_t>(kk / 128) * n);
  deq.resize(static_cast<size_t>(kk) * n);
  for (auto &v : qw) v = static_cast<uint32_t>(rng());
  std::uniform_real_distribution<float> us(0.5f * smax, smax);
  for (auto &v : sc) v = sycl::half(us(rng));
  for (int r = 0; r < kk; ++r)
    for (int c = 0; c < n; ++c) {
      const int q = static_cast<int>((qw[static_cast<size_t>(r / 8) * n + c] >> (4 * (r % 8))) & 15u);
      deq[static_cast<size_t>(r) * n + c] = static_cast<float>(q - 8) * static_cast<float>(sc[static_cast<size_t>(r / 128) * n + c]);
    }
}
Expert make_expert(std::mt19937 &rng, int H, int I, const k::MoeBlobLayout &lay, size_t stride) {
  Expert e;
  std::vector<uint32_t> qg, qu, qd;
  std::vector<sycl::half> sg, su, sd;
  gptq(rng, I, H, 0.02f, qg, sg, e.ref.gate);
  gptq(rng, I, H, 0.02f, qu, su, e.ref.up);
  gptq(rng, H, I, 0.02f, qd, sd, e.ref.down);
  e.blob.assign(stride, 0);
  k::pack_w4_gptq_cat_s4(qg.data(), qu.data(), I, 2 * I, H, e.blob.data() + lay.gu_codes);
  k::pack_w4_gptq(qd.data(), H, I, e.blob.data() + lay.dn_codes);
  auto *gs = reinterpret_cast<sycl::half *>(e.blob.data() + lay.gu_scales);
  for (int g = 0; g < H / 128; ++g)
    for (int c = 0; c < I; ++c) {
      gs[static_cast<size_t>(g) * 2 * I + c] = sg[static_cast<size_t>(g) * I + c];
      gs[static_cast<size_t>(g) * 2 * I + I + c] = su[static_cast<size_t>(g) * I + c];
    }
  std::memcpy(e.blob.data() + lay.dn_scales, sd.data(), sd.size() * 2);
  return e;
}

// int8 dense matrix [n][kk]: codes random, per-row scale; packed + dequantised reference.
void make_i8(std::mt19937 &rng, int n, int kk, float smax, std::vector<int8_t> &packed, std::vector<float> &scale, std::vector<float> &deq) {
  std::vector<int8_t> codes(static_cast<size_t>(n) * kk);
  std::uniform_int_distribution<int> uc(-127, 127);
  for (auto &v : codes) v = static_cast<int8_t>(uc(rng));
  std::uniform_real_distribution<float> us(0.5f * smax, smax);
  scale.resize(n);
  for (auto &v : scale) v = us(rng);
  packed.assign(k::dense_packed_elems(n, kk), 0);
  k::pack_dense_i8(codes.data(), n, kk, packed.data());
  deq.resize(codes.size());
  for (int r = 0; r < n; ++r)
    for (int c = 0; c < kk; ++c) deq[static_cast<size_t>(r) * kk + c] = codes[static_cast<size_t>(r) * kk + c] * scale[r];
}

// One int8-row expert's codes and row scales (MoeWFmt::w8r1): gate / up [inter][hidden], down [hidden][inter].
struct W8Codes {
  std::vector<int8_t> gate, up, down;
  std::vector<float> gs, us, ds;
};

struct Model {
  k::MoeShape s;  // cards / card filled per run
  int distinct = 0;
  size_t stride = 0;
  k::MoeBlobLayout lay;
  std::vector<Expert> ex;  // distinct experts
  std::vector<uint16_t> router_bits;  // [Rn][H] (E rows + shared gate + padding zeros)
  int router_n = 0;
  std::vector<int8_t> sgu_p, sdn_p;
  std::vector<float> sgu_s, sdn_s;
  k::MoeRefWeights ref;
  std::vector<float> sgu_deq;
  std::vector<W8Codes> w8;  // s.wfmt w8r1: the distinct experts' codes (the blobs are moe_w8_pack's)
};
int alias(const Model &m, int e) { return (e * 7 + e / 5) % m.distinct; }  // expert -> distinct blob

Model make_model(int H, int I, int SI, int E, int K, int distinct, uint32_t seed) {
  Model m;
  m.s = k::MoeShape{H, I, E, K, SI, 1, 0};
  m.distinct = distinct;
  m.lay = layout_of(H, I, &m.stride);
  std::mt19937 rng(seed);
  for (int i = 0; i < distinct; ++i) m.ex.push_back(make_expert(rng, H, I, m.lay, m.stride));
  m.router_n = (E + 1 + 15) / 16 * 16;
  m.router_bits.assign(static_cast<size_t>(m.router_n) * H, 0);
  std::normal_distribution<float> nd(0.f, 1.f / std::sqrt(static_cast<float>(H)));
  m.ref.router.resize(static_cast<size_t>(E) * H);
  m.ref.shared_gate.resize(H);
  for (int r = 0; r <= E; ++r)
    for (int c = 0; c < H; ++c) {
      const uint16_t b = k::bf16_bits(nd(rng));
      m.router_bits[static_cast<size_t>(r) * H + c] = b;
      (r < E ? m.ref.router[static_cast<size_t>(r) * H + c] : m.ref.shared_gate[c]) = k::bf16_value(b);
    }
  make_i8(rng, 2 * SI, H, 0.0006f, m.sgu_p, m.sgu_s, m.sgu_deq);
  m.ref.s_gate.assign(m.sgu_deq.begin(), m.sgu_deq.begin() + static_cast<size_t>(SI) * H);
  m.ref.s_up.assign(m.sgu_deq.begin() + static_cast<size_t>(SI) * H, m.sgu_deq.end());
  make_i8(rng, H, SI, 0.0006f, m.sdn_p, m.sdn_s, m.ref.s_down);
  m.ref.experts.resize(E);
  for (int e = 0; e < E; ++e) m.ref.experts[e] = &m.ex[alias(m, e)].ref;
  return m;
}

// The model's buffers on one card.
struct Card {
  sycl::queue *q = nullptr;
  std::vector<void *> mem;
  k::MoeWeights w;
  k::MoeScratch sc;
  k::MoeWire wire;
  bf16 *x = nullptr, *out = nullptr;
};
template <typename T>
T *up(xenithium::Fabric &f, int c, const std::vector<T> &v, std::vector<void *> &mem) {
  auto *p = static_cast<T *>(f.alloc(c, std::max<size_t>(64, v.size() * sizeof(T))));
  f.compute(c).memcpy(p, v.data(), v.size() * sizeof(T)).wait();
  mem.push_back(p);
  return p;
}
Card make_card(xenithium::Fabric &f, int c, const Model &m, int cards) {
  Card d;
  d.q = &f.compute(c);
  const auto &s = m.s;
  std::vector<uint16_t> rp(k::dense_packed_elems(m.router_n, s.hidden));
  k::pack_dense_bf16(m.router_bits.data(), m.router_n, s.hidden, rp.data());
  d.w.router = k::DenseWeights{up(f, c, rp, d.mem), nullptr, k::DenseKind::bf16, m.router_n, s.hidden};
  d.w.shared_gu = k::DenseWeights{up(f, c, m.sgu_p, d.mem), up(f, c, m.sgu_s, d.mem), k::DenseKind::i8, 2 * s.shared_inter, s.hidden};
  d.w.shared_down = k::DenseWeights{up(f, c, m.sdn_p, d.mem), up(f, c, m.sdn_s, d.mem), k::DenseKind::i8, s.hidden, s.shared_inter};
  // Distinct blobs on this card (TP: this card's cut of each), then the table of this card's experts.
  std::vector<uint8_t> all;
  size_t stride = m.stride;
  k::MoeBlobLayout lay = m.lay;
  if (s.tp) {
    lay = k::moe_tp_layout(s.hidden, s.inter, cards, &stride, s.wfmt);
    for (const auto &e : m.ex) {
      std::vector<uint8_t> cut(stride, 0);
      k::moe_split_tp(m.lay, s.hidden, s.inter, cards, c, e.blob.data(), lay, cut.data(), s.wfmt);
      all.insert(all.end(), cut.begin(), cut.end());
    }
  } else {
    for (const auto &e : m.ex) all.insert(all.end(), e.blob.begin(), e.blob.end());
  }
  const uint8_t *blobs = up(f, c, all, d.mem);
  const int per = s.tp ? s.experts : s.experts / cards, first = s.tp ? 0 : c * per;
  std::vector<const uint8_t *> table(per);
  for (int i = 0; i < per; ++i) table[i] = blobs + static_cast<size_t>(alias(m, first + i)) * stride;
  d.w.blobs = up(f, c, table, d.mem);
  d.w.blob = lay;
  k::MoeShape sh = s;
  sh.cards = cards;
  sh.card = c;
  auto dev = [&](size_t bytes) {
    void *p = f.alloc(c, bytes);
    d.mem.push_back(p);
    return p;
  };
  const size_t cap = static_cast<size_t>(sh.rows_cap);
  d.sc.logits = static_cast<float *>(dev(cap * m.router_n * 4));  // the model's largest step (MoeShape:rows_cap)
  d.sc.route = static_cast<k::MoeRoute *>(dev(sizeof(k::MoeRoute)));
  d.sc.h = static_cast<bf16 *>(dev(k::moe_h_elems(sh) * 2));
  d.sc.partial = static_cast<float *>(dev(k::moe_partial_elems(sh) * 4));
  d.sc.xr = static_cast<bf16 *>(dev(cap * s.hidden * 2));  // (rot)
  d.sc.xq = static_cast<int8_t *>(dev(cap * s.hidden));  // (decode a8)
  d.sc.xs = static_cast<float *>(dev(cap * (s.hidden / 128) * 4));
  d.sc.hq = static_cast<int8_t *>(dev(k::moe_h_elems(sh)));
  d.sc.hs = static_cast<float *>(dev(k::moe_hs_elems(sh) * 4));
  d.x = static_cast<bf16 *>(dev(cap * s.hidden * 2));
  d.out = static_cast<bf16 *>(dev(cap * s.hidden * 2));
  return d;
}
void free_card(xenithium::Fabric &f, Card &d) {
  for (void *p : d.mem) f.release(p);
  d.mem.clear();
}

std::vector<float> make_x(int H, uint32_t seed, int rows = k::kStepRows32) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> x(static_cast<size_t>(rows) * H);  // the 32-row shape's rows
  for (auto &v : x) v = k::bf16_value(k::bf16_bits(nd(rng)));
  return x;
}
std::vector<uint16_t> bits_of(const std::vector<float> &x) {
  std::vector<uint16_t> b(x.size());
  for (size_t i = 0; i < x.size(); ++i) b[i] = k::bf16_bits(x[i]);
  return b;
}
std::vector<uint16_t> read16(sycl::queue &q, const bf16 *p, size_t n) {
  std::vector<uint16_t> v(n);
  q.memcpy(v.data(), p, n * 2).wait();
  return v;
}


// The device's h for every (row, expert) of this card and its shared half, as reference keys.
void read_h(sycl::queue &q, const k::MoeShape &s, int rows, const k::MoeScratch &sc, k::MoeRefH &out) {
  k::MoeRoute rt;
  q.memcpy(&rt, sc.route, sizeof rt).wait();
  const int HW = std::max(s.inter, s.shared_inter);
  std::vector<uint16_t> hb(k::moe_h_elems(s));
  q.memcpy(hb.data(), sc.h, hb.size() * 2).wait();
  // Columns [n0, n1) of the key's vector come from h columns [n0 - shift, n1 - shift) (TP: a card
  // stores its slice of an expert's h from column 0); other cards fill the rest of a TP key.
  const int M = k::row_shape(rows);  // h is laid out by the launch's shape: [M x topk + 1][M][HW]
  auto fill = [&](std::vector<float> &v, int slot, int r, int n0, int n1, int n, int shift) {
    if (v.empty()) v.assign(n, 0.f);
    for (int i = n0; i < n1; ++i) v[i] = k::bf16_value(hb[(static_cast<size_t>(slot) * M + r) * HW + i - shift]);
  };
  const int il = s.inter_local(), e0 = s.tp ? s.card * il : 0;
  for (int u = 0; u < rt.count; ++u)
    for (int r = 0; r < rows; ++r)
      if ((rt.mask[u] >> r) & 1u) fill(out[{r, rt.expert[u]}], u, r, e0, e0 + il, s.inter, e0);
  const int i0 = rt.shared_lo * 16, i1 = rt.shared_hi * 16;
  for (int r = 0; r < rows; ++r) fill(out[{r, -1 - s.card}], M * s.topk, r, i0, i1, s.shared_inter, 0);
}
// h vs the reference's h: every element within 1 bf16 ulp, few off at all.
struct HCmp {
  size_t n = 0, off = 0;
  double worst = 0;    // max bf16 ulp distance
  size_t bounded = 0;  // elements past kHUlps inside the fp32 summation bound (HSumsOf, h_in_sum_bound below)
  size_t over = 0;     // elements past kHUlps outside it (or with no HSumsOf)
  bool keys = true;
};
constexpr int kHUlps = 4;
int bf16_lin(float f) {  // bf16 bits on a signed line (-0 == +0): neighbours differ by 1
  const int b = k::bf16_bits(f);
  return (b & 0x8000) ? -(b & 0x7fff) : b;
}
// The reference's g and u of one h element and the sums of their terms' magnitudes, sum_k |x_k w_k|, in double over
// moe_ref's own weights; terms: the products per sum (hidden).
struct HSums {
  double g = 0, u = 0, ag = 0, au = 0;
  int terms = 0;
};
// key = (row, expert) or (row, -1 - card) for the shared expert, col = h column; false: not available (the element is
// then judged by kHUlps alone).
using HSumsOf = std::function<bool(const std::pair<int, int> &key, int col, HSums *s)>;
// Is the device's h inside what fp32 sums of the reference's terms can give (h_ok below)? |g_dev - g| <= (terms + 64)
// 2^-24 ag, u alike; g, u rounded to bf16 (monotone); h = bf16(silu(g') u') with silu's one minimum at g* = -1.27846:
// dev within 1 bf16 ulp (the device's exp / inv) of [min, max] of silu(g') u' over the box.
bool h_in_sum_bound(const HSums &s, float dev) {
  const double e = std::ldexp(1.0, -24) * (s.terms + 64);
  auto bfd = [](double v) { return static_cast<double>(k::bf16_value(k::bf16_bits(static_cast<float>(v)))); };
  const double glo = bfd(s.g - e * s.ag), ghi = bfd(s.g + e * s.ag), ulo = bfd(s.u - e * s.au), uhi = bfd(s.u + e * s.au);
  auto silu = [](double v) { return v / (1.0 + std::exp(-v)); };
  double smin = std::min(silu(glo), silu(ghi));
  const double smax = std::max(silu(glo), silu(ghi)), gstar = -1.2784645427610738;
  if (glo < gstar && gstar < ghi) smin = std::min(smin, silu(gstar));
  const double c[4] = {smin * ulo, smin * uhi, smax * ulo, smax * uhi};
  const double pmin = *std::min_element(c, c + 4), pmax = *std::max_element(c, c + 4);
  const int d = bf16_lin(dev);
  return d >= bf16_lin(static_cast<float>(pmin)) - 1 && d <= bf16_lin(static_cast<float>(pmax)) + 1;
}
HCmp compare_h(const k::MoeRefH &dev, const k::MoeRefH &ref, const HSumsOf *sums = nullptr) {
  HCmp c;
  c.keys = dev.size() == ref.size();
  for (const auto &[key, v] : ref) {
    const auto it = dev.find(key);
    if (it == dev.end()) {
      c.keys = false;
      continue;
    }
    for (size_t i = 0; i < v.size(); ++i) {
      ++c.n;
      if (it->second[i] != v[i]) {
        ++c.off;
        const int d = std::abs(bf16_lin(it->second[i]) - bf16_lin(v[i]));
        c.worst = std::max(c.worst, static_cast<double>(d));
        if (d <= kHUlps) continue;
        HSums hs;
        if (sums && (*sums)(key, static_cast<int>(i), &hs) && h_in_sum_bound(hs, it->second[i])) ++c.bounded;
        else ++c.over;
      }
    }
  }
  return c;
}
// A flip of g or u (fp32 sum order, device exp) can move h by more than its own ulp where
// silu's log-slope exceeds 1 (g < -1.3), so: <= 4 ulps, <= 0.5 % of elements off.
// The int8-row experts (MoeWFmt::w8r1) have the same property (the same epilogue on fp32 sums), in a form no fixed cap
// holds: where g (or u) nearly cancels, |g| far below sum_k |x_k w_k|, every fp32 order of its 2,048 products is off by
// many bf16 ulps of g, and h = silu(g) u (silu(g) ~ g / 2 near 0) by as many ulps of h. W8 sums a k part as one fp32
// chain (dense_gemm's int8 order, pinned by the bit-exact gates), with a larger absolute error than W4's fresh chain per
// 128-k group: W1 (5 Dec) failed the cap at rows 8, k split 1 / 2 / 4 (worst 8 / 12 / 6 ulps, 7 / 9 / 5 of 36,864 h
// differ), and a CPU emulation of the W8 order on this test's data (c232 W1-FIX.md) gives the same worst element:
// g = -3.0e-6 with sum |x w| = 76.8, 10 / 14 / 7 bf16 ulps of g off, h 8 / 12 / 6 ulps; the W4 order on the same weights
// stays at 1 ulp. So a W8 element past 4 ulps is held instead to the forward error bound of floating-point summation
// (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., sec. 4.2): any order of n terms with one rounding
// per add is within (n - 1) 2^-24 sum |terms| of the exact sum. Here n = hidden exact products (bf16 x int8, <= 15
// bits), plus the row scale's rounding and the reference's float weights (q x s rounded to fp32): |g_dev - g| <=
// (hidden + 64) 2^-24 sum_k |x_k w_k|, u alike, and h must lie in what those g, u give (h_in_sum_bound). That bound is
// 0.013 % of sum |x w|, ~0.01 here where |g| is ~3: a wrong layout, column or scale moves g by O(|g|), far outside it.
// The 0.5 % bound on the count stays. int4 models pass no HSumsOf: their gate is the 4-ulp cap as before.
bool h_ok(const HCmp &c) { return c.keys && c.over == 0 && c.off * 200 <= c.n; }
std::string h_text(const HCmp &c) {
  std::string b(160, '\0');
  const int len = std::snprintf(b.data(), b.size(), "%zu / %zu h differ (%.3f %%), worst %.0f ulp", c.off, c.n, 100.0 * c.off / std::max<size_t>(1, c.n), c.worst);
  b.resize(static_cast<size_t>(std::max(0, std::min(len, static_cast<int>(b.size()) - 1))));
  if (c.bounded) b += ", " + std::to_string(c.bounded) + " past 4 ulp within the fp32 sum bound";
  if (c.over) b += ", " + std::to_string(c.over) + " past 4 ulp OUTSIDE it";
  if (!c.keys) b += ", KEYS DIFFER";
  return b;
}
// HSumsOf for a model's reference weights and x rows [rows][hidden] (unrotated experts only: under rot h is mixed after
// the swiglu, so no single g / u stands behind an element).
HSumsOf h_sums_of(const k::MoeShape &s, const k::MoeRefWeights &w, const std::vector<float> &x) {
  return [&s, &w, &x](const std::pair<int, int> &key, int n, HSums *o) {
    if (s.rot) return false;
    const int H = s.hidden, r = key.first, e = key.second;
    const float *xr = x.data() + static_cast<size_t>(r) * H;
    HSums z;
    z.terms = H;
    for (int kk = 0; kk < H; ++kk) {
      const float wg = e >= 0 ? w.experts.at(static_cast<size_t>(e))->gate[static_cast<size_t>(kk) * s.inter + n] : w.s_gate[static_cast<size_t>(n) * H + kk];
      const float wu = e >= 0 ? w.experts.at(static_cast<size_t>(e))->up[static_cast<size_t>(kk) * s.inter + n] : w.s_up[static_cast<size_t>(n) * H + kk];
      const double tg = static_cast<double>(xr[kk]) * wg, tu = static_cast<double>(xr[kk]) * wu;
      z.g += tg, z.u += tu, z.ag += std::fabs(tg), z.au += std::fabs(tu);
    }
    *o = z;
    return true;
  };
}

bool routes_equal(sycl::queue &q, const k::MoeRoute *rt, const k::MoeShape &s, int rows, const k::MoeRefOut &o) {
  k::MoeRoute h;
  q.memcpy(&h, rt, sizeof h).wait();
  bool ok = true;
  for (int r = 0; r < rows; ++r)
    for (int j = 0; j < s.topk; ++j) {
      ok &= h.ids[r][j] == o.ids[static_cast<size_t>(r) * s.topk + j];
      ok &= std::fabs(h.topw[r][j] - o.topw[static_cast<size_t>(r) * s.topk + j]) <= 1e-5f;
    }
  return ok;
}

// The route launch's record, built on the host from the same logits: every row's top-k (exact: the bf16 value, then the
// lower expert id; NaN lowest, -0 == +0), the list of this card's experts in ascending id with their row masks and
// blobs, each row's slots in ascending order, the weight per (row, slot) and the zeros of the unrouted rows of a slot
// (the 64-row shape writes a row's own slots only), byte for byte; topw and the shared gate within 1e-5 (device exp).
// Bytes the launch must not write keep their fill. Shapes 4 / 8 / 16 / 32 / 64, TP and EP, a width that is not a whole
// number of lanes, and 1,024 experts.
uint32_t route_ordered16(uint32_t b) {
  b = b == 0x8000u ? 0u : b;
  const uint32_t o = (b & 0x8000u) ? (~b & 0xffffu) : (b | 0x8000u);
  return (b & 0x7fffu) > 0x7f80u ? 0u : o;
}
void test_route_record(xenithium::Fabric &f) {
  sycl::queue &q = f.compute(0);
  struct Layout {
    int experts, cards, card;
    bool tp;
    const char *name;
  };
  constexpr Layout kLayouts[] = {{512, 4, 0, true, "512 experts, TP"},
                                 {512, 2, 1, false, "512 experts, EP card 1 of 2"},
                                 {392, 1, 0, true, "392 experts (not whole lanes)"},
                                 {1024, 4, 2, true, "1,024 experts, TP"}};
  constexpr int kTopk = 10;
  constexpr uint8_t kFill = 0xA5;
  std::mt19937 rng(337u);
  std::normal_distribution<float> nd(0.f, 2.f);
  k::MoeRoute *drt = sycl::aligned_alloc_device<k::MoeRoute>(4096, 1, q);
  auto want = std::make_unique<k::MoeRoute>(), got = std::make_unique<k::MoeRoute>();
  for (const Layout &ly : kLayouts) {
    k::MoeShape s;
    s.hidden = 256, s.inter = 64, s.experts = ly.experts, s.topk = kTopk, s.shared_inter = 64;
    s.cards = ly.cards, s.card = ly.card, s.tp = ly.tp;
    const int E = ly.experts, ld = E + 1, per = ly.tp ? E : E / ly.cards;
    const int l0 = ly.tp ? 0 : ly.card * per, l1 = l0 + per;
    std::vector<const uint8_t *> hb(static_cast<size_t>(per));
    for (int e = 0; e < per; ++e) hb[static_cast<size_t>(e)] = reinterpret_cast<const uint8_t *>(0x7000000000ull + 0x1000ull * static_cast<uint64_t>(e));
    const uint8_t **blobs = sycl::aligned_alloc_device<const uint8_t *>(4096, hb.size(), q);
    q.memcpy(blobs, hb.data(), hb.size() * sizeof(void *)).wait();
    for (int rows : {1, 3, 4, 7, 8, 13, 16, 29, 32, 40, 64, 65, 96, 128}) {
      const int shape = k::row_shape(rows);
      std::vector<float> lg(static_cast<size_t>(shape) * ld);
      for (size_t j = 0; j < lg.size(); ++j) {
        const float v = nd(rng);
        lg[j] = j % 3 == 0 ? std::round(v * 2.f) / 2.f : v;  // a third on a coarse grid: bf16 ties broken by the id
      }
      lg[5] = std::nanf("");
      lg[7] = -0.f;
      lg[9] = 0.f;
      float *dl = sycl::aligned_alloc_device<float>(4096, lg.size(), q);
      q.memcpy(dl, lg.data(), lg.size() * 4).wait();
      q.memset(drt, kFill, sizeof(k::MoeRoute)).wait();
      k::moe_route(q, s, rows, dl, ld, blobs, drt).wait();
      q.memcpy(got.get(), drt, sizeof(k::MoeRoute)).wait();
      sycl::free(dl, q);
      std::memset(want.get(), kFill, sizeof(k::MoeRoute));
      k::MoeRoute &w = *want;
      std::vector<std::vector<int>> listed_rows(static_cast<size_t>(E));  // expert -> its routed rows
      for (int r = 0; r < shape; ++r) {
        std::vector<std::pair<uint32_t, int>> keys(static_cast<size_t>(E));
        for (int e = 0; e < E; ++e) {
          const uint32_t b = sycl::bit_cast<uint16_t>(bf16(lg[static_cast<size_t>(r) * ld + e]));
          keys[static_cast<size_t>(e)] = {(route_ordered16(b) << 16) | (0xffffu - static_cast<uint32_t>(e)), e};
        }
        std::partial_sort(keys.begin(), keys.begin() + kTopk, keys.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
        auto value = [](uint32_t key) {
          const uint32_t o = key >> 16;
          const uint16_t vb = static_cast<uint16_t>((o & 0x8000u) ? (o ^ 0x8000u) : (~o & 0xffffu));
          return static_cast<float>(sycl::bit_cast<bf16>(vb));
        };
        float z = 0.f, ex[kTopk];
        for (int j = 0; j < kTopk; ++j) z += ex[j] = std::exp(value(keys[static_cast<size_t>(j)].first) - value(keys[0].first));
        int n_in = 0;
        for (int j = 0; j < kTopk; ++j) {
          const int e = keys[static_cast<size_t>(j)].second;
          w.ids[r][j] = e;
          w.topw[r][j] = ex[j] / z;
          if (r < rows && e >= l0 && e < l1) {
            listed_rows[static_cast<size_t>(e)].push_back(r);
            ++n_in;
          }
        }
        w.row_n[r] = n_in;
        w.shared_gate[r] = 1.f / (1.f + std::exp(-static_cast<float>(bf16(lg[static_cast<size_t>(r) * ld + E]))));
      }
      std::vector<int> slot_of(static_cast<size_t>(E), -1);
      int u = 0;
      for (int e = l0; e < l1; ++e) {
        const auto &rs = listed_rows[static_cast<size_t>(e)];
        if (rs.empty()) continue;
        uint32_t mw[4] = {0u, 0u, 0u, 0u};
        for (int r : rs) mw[r >> 5] |= 1u << (r & 31);
        w.expert[u] = e;
        w.blob[u] = hb[static_cast<size_t>(e - l0)];
        w.mask[u] = mw[0];
        if (shape > k::kStepRows32) w.mask_hi[u] = mw[1];
        if (shape > k::kStepRows64) {
          w.mask_hi2[u] = mw[2];
          w.mask_hi3[u] = mw[3];
        }
        if (shape <= k::kStepRows32)
          for (int r = 0; r < shape; ++r) w.weight[r][u] = 0.f;
        slot_of[static_cast<size_t>(e)] = u++;
      }
      w.count = u;
      w.shared_lo = ly.card * (s.shared_inter / 16) / ly.cards;
      w.shared_hi = (ly.card + 1) * (s.shared_inter / 16) / ly.cards;
      for (int r = 0; r < rows; ++r) {
        std::vector<int> slots;
        for (int j = 0; j < kTopk; ++j) {
          const int e = w.ids[r][j];
          if (e < l0 || e >= l1) continue;
          const int sl = slot_of[static_cast<size_t>(e)];
          w.weight[r][sl] = got->topw[r][j];  // a routed pair's weight is its topw, bit for bit
          slots.push_back(sl);
        }
        std::sort(slots.begin(), slots.end());
        for (size_t j = 0; j < slots.size(); ++j) w.row_slot[r][j] = static_cast<int16_t>(slots[j]);
      }
      // topw and the shared gate come from the device's exp: within 1e-5, then the device's bits for the byte check
      bool close = true;
      for (int r = 0; r < shape; ++r) {
        for (int j = 0; j < kTopk; ++j) {
          close &= std::fabs(got->topw[r][j] - w.topw[r][j]) <= 1e-5f;
          w.topw[r][j] = got->topw[r][j];
        }
        close &= std::fabs(got->shared_gate[r] - w.shared_gate[r]) <= 1e-5f;
        w.shared_gate[r] = got->shared_gate[r];
      }
      const bool bytes = std::memcmp(got.get(), want.get(), sizeof(k::MoeRoute)) == 0;
      char what[200];
      std::snprintf(what, sizeof what, "route record, %s, rows %d (shape %d): %d experts listed, record == host %s", ly.name, rows, shape, u,
                    bytes && close ? "byte for byte (topw within 1e-5)" : bytes ? "but topw off" : "DIFFERS");
      expect(bytes && close, what);
    }
    sycl::free(blobs, q);
  }
  sycl::free(drt, q);
}

// One card, cards = 1: every expert lives here.
void test_one(xenithium::Fabric &f, const Model &m, const char *tag) {
  Card d = make_card(f, 0, m, 1);
  k::MoeShape s = m.s;
  s.cards = 1;
  s.card = 0;
  for (int rows : {1, 3, 4, 5, 8}) {
    const auto x = make_x(s.hidden, 500u + rows);
    k::MoeRefOut o;
    k::moe_ref(s, rows, x.data(), m.ref, o);
    const auto xb = bits_of(x);
    d.q->memcpy(d.x, xb.data(), xb.size() * 2).wait();
    std::vector<uint16_t> first;
    for (int ks : {1, 2, 4, 8}) {
      d.q->fill(d.out, bf16(-777.f), 8ull * s.hidden).wait();
      k::moe_decode(*d.q, s, rows, d.x, d.w, d.sc, nullptr, 0, d.out, ks, ks == 8 ? 4 : ks);
      d.q->wait_and_throw();
      const auto got = read16(*d.q, d.out, static_cast<size_t>(rows) * s.hidden);
      char what[200];
      std::snprintf(what, sizeof what, "%s one card rows %d ksplit %d: routing == reference (ids exact, weights 1e-5)", tag, rows, ks);
      if (ks == 1) expect(routes_equal(*d.q, d.sc.route, s, rows, o), what);
      k::MoeRefH dh;
      read_h(*d.q, s, rows, d.sc, dh);
      const HSumsOf sums = h_sums_of(s, m.ref, x);  // W8 only (h_ok)
      const HCmp hc = compare_h(dh, o.h, s.wfmt == k::MoeWFmt::w8r1 ? &sums : nullptr);
      std::snprintf(what, sizeof what, "%s one card rows %d ksplit %d: h vs reference %s", tag, rows, ks, h_text(hc).c_str());
      expect(h_ok(hc), what);
      k::MoeRefOut of;
      k::moe_ref(s, rows, x.data(), m.ref, of, &dh);
      const Cmp c = compare(got, of.out, s.hidden), cf = compare(got, o.out, s.hidden);
      std::snprintf(what, sizeof what, "%s one card rows %d ksplit %d: out vs reference from the device's h %s (free-running: %s)", tag, rows,
                    ks, cmp_text(c).c_str(), cmp_text(cf).c_str());
      expect(cmp_ok(c) && cf.scaled <= 1.0 / 128, what);
      if (ks == 1) {
        first = got;
        k::moe_decode(*d.q, s, rows, d.x, d.w, d.sc, nullptr, 0, d.out, ks, ks == 8 ? 4 : ks);  // the same splits
        const auto again = read16(*d.q, d.out, static_cast<size_t>(rows) * s.hidden);
        std::snprintf(what, sizeof what, "%s one card rows %d: run-to-run bit-identical", tag, rows);
        expect(again == first, what);
        // the ranking's counter (MoeScratch:hits): + 1 per expert the step reads (once, whatever the rows),
        // twice after two steps; the outputs unchanged
        uint32_t *hits = sycl::aligned_alloc_device<uint32_t>(4096, static_cast<size_t>(s.experts), *d.q);
        d.q->memset(hits, 0, static_cast<size_t>(s.experts) * 4).wait();
        k::MoeScratch sh = d.sc;
        sh.hits = hits;
        k::moe_decode(*d.q, s, rows, d.x, d.w, sh, nullptr, 0, d.out, ks, ks == 8 ? 4 : ks);
        const auto counted = read16(*d.q, d.out, static_cast<size_t>(rows) * s.hidden);
        k::moe_decode(*d.q, s, rows, d.x, d.w, sh, nullptr, 0, d.out, ks, ks == 8 ? 4 : ks);
        std::vector<uint32_t> hv(static_cast<size_t>(s.experts));
        d.q->memcpy(hv.data(), hits, hv.size() * 4).wait();
        sycl::free(hits, *d.q);
        std::vector<uint32_t> want(static_cast<size_t>(s.experts), 0u);
        {
          std::vector<bool> any(static_cast<size_t>(s.experts), false);
          for (size_t j = 0; j < static_cast<size_t>(rows) * s.topk; ++j) any[static_cast<size_t>(o.ids[j])] = true;
          for (int e = 0; e < s.experts; ++e) want[static_cast<size_t>(e)] = any[static_cast<size_t>(e)] ? 2u : 0u;
        }
        std::snprintf(what, sizeof what, "%s one card rows %d: route counter = 1 per unique expert per step (2 steps), outputs unchanged", tag, rows);
        expect(hv == want && counted == first, what);
      }
    }
  }
  // A step of 5-8 rows (the 8-row shape) gives every row the bits of the same row run in
  // a step of its own segment's rows (the 4-row shape): rows [0, 4) alone, then rows [4, rows) alone.
  for (int rows : {8, 6}) {
    const auto x = make_x(s.hidden, 700u + rows);
    const auto xb = bits_of(x);
    d.q->memcpy(d.x, xb.data(), xb.size() * 2).wait();
    k::moe_decode(*d.q, s, rows, d.x, d.w, d.sc, nullptr, 0, d.out);
    const auto all = read16(*d.q, d.out, static_cast<size_t>(rows) * s.hidden);
    k::moe_decode(*d.q, s, 4, d.x, d.w, d.sc, nullptr, 0, d.out);
    auto parts = read16(*d.q, d.out, 4ull * s.hidden);
    k::moe_decode(*d.q, s, rows - 4, d.x + 4ull * s.hidden, d.w, d.sc, nullptr, 0, d.out);
    const auto tail = read16(*d.q, d.out, static_cast<size_t>(rows - 4) * s.hidden);
    parts.insert(parts.end(), tail.begin(), tail.end());
    char what[200];
    std::snprintf(what, sizeof what, "%s one card rows %d (8-row shape) == rows 0-3 and 4-%d as their own steps, bit for bit", tag, rows, rows - 1);
    expect(all == parts, what);
  }
  // A step of 9-16 rows (the 16-row shape) == rows 0-7 and rows 8.. as their own steps, bit for bit
  for (int rows : {16, 12, 9}) {
    const auto x = make_x(s.hidden, 900u + rows);
    const auto xb = bits_of(x);
    d.q->memcpy(d.x, xb.data(), xb.size() * 2).wait();
    k::moe_decode(*d.q, s, rows, d.x, d.w, d.sc, nullptr, 0, d.out);
    const auto all = read16(*d.q, d.out, static_cast<size_t>(rows) * s.hidden);
    k::moe_decode(*d.q, s, 8, d.x, d.w, d.sc, nullptr, 0, d.out);
    auto parts = read16(*d.q, d.out, 8ull * s.hidden);
    k::moe_decode(*d.q, s, rows - 8, d.x + 8ull * s.hidden, d.w, d.sc, nullptr, 0, d.out);
    const auto tail = read16(*d.q, d.out, static_cast<size_t>(rows - 8) * s.hidden);
    parts.insert(parts.end(), tail.begin(), tail.end());
    char what[200];
    std::snprintf(what, sizeof what, "%s one card rows %d (16-row shape) == rows 0-7 and 8-%d as their own steps, bit for bit", tag, rows, rows - 1);
    expect(all == parts, what);
  }
  // A step of 17-32 rows (the 32-row shape, four 8-row quarters) == rows 0-15 and rows 16.. as
  // their own steps, bit for bit (every k split: the quarters run the 8-row body on the same split)
  for (int rows : {32, 24, 17})
    for (int ks : {0, 1, 8}) {
      const auto x = make_x(s.hidden, 1100u + rows);
      const auto xb = bits_of(x);
      d.q->memcpy(d.x, xb.data(), xb.size() * 2).wait();
      k::moe_decode(*d.q, s, rows, d.x, d.w, d.sc, nullptr, 0, d.out, ks, ks == 8 ? 4 : ks);
      const auto all = read16(*d.q, d.out, static_cast<size_t>(rows) * s.hidden);
      k::moe_decode(*d.q, s, 16, d.x, d.w, d.sc, nullptr, 0, d.out, ks, ks == 8 ? 4 : ks);
      auto parts = read16(*d.q, d.out, 16ull * s.hidden);
      k::moe_decode(*d.q, s, rows - 16, d.x + 16ull * s.hidden, d.w, d.sc, nullptr, 0, d.out, ks, ks == 8 ? 4 : ks);
      const auto tail = read16(*d.q, d.out, static_cast<size_t>(rows - 16) * s.hidden);
      parts.insert(parts.end(), tail.begin(), tail.end());
      char what[200];
      std::snprintf(what, sizeof what, "%s one card rows %d ks %d (32-row shape) == rows 0-15 and 16-%d as their own steps, bit for bit", tag, rows, ks, rows - 1);
      expect(all == parts, what);
    }
  free_card(f, d);
}

// A step of 33-64 rows (the 64-row shape: two mask words per slot, a slot's packed rows in 32-row
// windows, the router as two launches) == rows 0-31 and rows 32.. as their own steps, bit for bit, at every k split.
// `same` rows of the step are copies of row 0, so their experts hold that many rows: 0 = every slot as the routes fall,
// 12 = slots of two blocks, 40 = slots past one 32-row window.
void test_wide(xenithium::Fabric &f, const Model &m0, const char *tag) {
  Model m = m0;
  m.s.rows_cap = k::kMoeRows;
  Card d = make_card(f, 0, m, 1);
  k::MoeShape s = m.s;
  s.cards = 1;
  s.card = 0;
  const size_t H = static_cast<size_t>(s.hidden);
  constexpr int kHalf = k::kStepRows32;  // the 64-row step's first launch as its own step
  for (int rows : {128, 96, 65, 64, 48, 33})
    for (int same : {0, 12, 40, 80})
      for (int ks : {0, 1, 8}) {
        if (same >= rows || (same && ks == 1) || (rows <= k::kStepRows64 && same > 40)) continue;
        const int split = rows > k::kStepRows64 ? k::kStepRows64 : kHalf;
        auto xb = bits_of(make_x(s.hidden, 1300u + rows, k::kMoeRows));
        for (int r = 1; r < same; ++r) std::copy_n(xb.begin(), H, xb.begin() + static_cast<size_t>(r * (rows / same)) * H);  // over windows
        d.q->memcpy(d.x, xb.data(), xb.size() * 2).wait();
        k::moe_decode(*d.q, s, rows, d.x, d.w, d.sc, nullptr, 0, d.out, ks, ks == 8 ? 4 : ks);
        const auto all = read16(*d.q, d.out, static_cast<size_t>(rows) * H);
        k::moe_decode(*d.q, s, split, d.x, d.w, d.sc, nullptr, 0, d.out, ks, ks == 8 ? 4 : ks);
        auto parts = read16(*d.q, d.out, static_cast<size_t>(split) * H);
        k::moe_decode(*d.q, s, rows - split, d.x + static_cast<size_t>(split) * H, d.w, d.sc, nullptr, 0, d.out, ks, ks == 8 ? 4 : ks);
        const auto tail = read16(*d.q, d.out, static_cast<size_t>(rows - split) * H);
        parts.insert(parts.end(), tail.begin(), tail.end());
        size_t bad = 0;
        for (size_t r = 0; r < static_cast<size_t>(rows); ++r)
          bad += !std::equal(all.begin() + static_cast<std::ptrdiff_t>(r * H), all.begin() + static_cast<std::ptrdiff_t>((r + 1) * H),
                             parts.begin() + static_cast<std::ptrdiff_t>(r * H));
        char what[260];
        std::snprintf(what, sizeof what, "%s one card rows %d ks %d, %d equal rows (%d-row shape) == rows 0-%d and %d-%d as their own steps, bit for bit (%zu rows differ)",
                      tag, rows, ks, same, k::row_shape(rows), split - 1, split, rows - 1, bad);
        expect(bad == 0, what);
      }
  {  // a step past the scratch, and a form the wide shapes do not run, are refused
    auto refused = [&](const k::MoeShape &shape, int rows) {
      try {
        k::moe_decode(*d.q, shape, rows, d.x, d.w, d.sc, nullptr, 0, d.out);
      } catch (const std::invalid_argument &) {
        return true;
      }
      return false;
    };
    k::MoeShape small = s, cap64 = s, rotated = s;
    small.rows_cap = kHalf;
    cap64.rows_cap = k::kStepRows64;
    rotated.rot = true;
    expect(refused(small, kHalf + 1) && refused(cap64, k::kStepRows64 + 1) && refused(rotated, kHalf + 1),
           std::string(tag) + " one card: 33 / 65 rows refused past rows_cap and with rotated experts");
  }
  free_card(f, d);
}

// Decode W4A8 (MoeShape:a8, tp, one card). (1) The x and h quantisers == a CPU reference bit for
// bit (under rot on bf16(H_128 x) / bf16(H_64 h), from the device's own h). (2) The output vs the
// reference fed the device's dequantised int8 h, within the step bound. (3) Within int8 rounding of the
// W4A16 output. (4) Run to run, and the 8-row shape == its two 4-row halves, bit for bit. (5) No rot: on x
// whose groups quantise losslessly, h == the W4A16 h bit for bit (int32 sums are exact).
void test_a8(xenithium::Fabric &f, const Model &m, const char *tag) {
  Card d = make_card(f, 0, m, 1);
  k::MoeShape s = m.s;
  s.cards = 1;
  s.card = 0;
  k::MoeShape s8 = s;  // the separate rot_quant launches (writes sc.hq / sc.hs, read back below)
  s8.a8 = true;
  s8.a8_fuse = false;
  k::MoeShape s8f = s8;  // x in the router's launch, h on its own launch
  s8f.a8_fuse = true;
  s8f.a8_h_in_gate_up = false;
  k::MoeShape s8d = s8f;  // h inside down (a8_h_in_down)
  s8d.a8_h_in_down = true;
  k::MoeShape s8g = s8f;  // the shipped path: h in gate_up's epilogue
  s8g.a8_h_in_gate_up = true;
  const int H = s.hidden, I = s.inter_local(), G = H / 128, NH = I / 64, HW = std::max(s.inter, s.shared_inter);
  auto rot_bf = [](float *p, int n) {  // bf16(H_n p), the device's butterflies and rounding
    for (int hh = 1; hh < n; hh <<= 1)
      for (int i = 0; i < n; i += hh << 1)
        for (int j = i; j < i + hh; ++j) {
          const float u = p[j], w = p[j + hh];
          p[j] = u + w, p[j + hh] = u - w;
        }
    const float sc = n == 64 ? 0.125f : 0.08838834764831845f;
    for (int i = 0; i < n; ++i) p[i] = k::bf16_value(k::bf16_bits(p[i] * sc));
  };
  auto quant = [](const float *v, int n, int8_t *q, float *sv) {  // row_quant.hpp's rule
    float amax = 0.f;
    for (int i = 0; i < n; ++i) amax = std::max(amax, std::fabs(v[i]));
    *sv = amax > 0.f ? static_cast<float>(static_cast<double>(amax) / 127.0) : 0.f;
    const float inv = amax > 0.f ? static_cast<float>(127.0 / static_cast<double>(amax)) : 0.f;
    for (int i = 0; i < n; ++i) q[i] = static_cast<int8_t>(std::clamp(std::nearbyint(v[i] * inv), -127.f, 127.f));
  };
  auto run = [&](const k::MoeShape &sh, int rows, int ks, const bf16 *x) {
    d.q->fill(d.out, bf16(-777.f), 32ull * H).wait();
    k::moe_decode(*d.q, sh, rows, x, d.w, d.sc, nullptr, 0, d.out, ks, ks == 8 ? 4 : ks);
    d.q->wait_and_throw();
    return read16(*d.q, d.out, static_cast<size_t>(rows) * H);
  };
  char what[240];
  for (int rows : {1, 4, 5, 8}) {
    const int M = k::row_shape(rows);
    const auto x = make_x(H, 900u + rows);
    const auto xb = bits_of(x);
    d.q->memcpy(d.x, xb.data(), xb.size() * 2).wait();
    for (int ks : {1, 8}) {
      const auto o16 = run(s, rows, ks, d.x);
      const auto o8g = run(s8g, rows, ks, d.x);
      std::vector<int8_t> hqg(k::moe_h_elems(s));
      std::vector<float> hsg(k::moe_hs_elems(s));
      d.q->memcpy(hqg.data(), d.sc.hq, hqg.size()).wait();
      d.q->memcpy(hsg.data(), d.sc.hs, hsg.size() * 4).wait();
      const auto o8d = run(s8d, rows, ks, d.x);
      const auto o8f = run(s8f, rows, ks, d.x);
      std::vector<int8_t> xqf(static_cast<size_t>(k::row_shape(rows)) * H);
      d.q->memcpy(xqf.data(), d.sc.xq, xqf.size()).wait();
      const auto o8 = run(s8, rows, ks, d.x);
      // (1) quantisers
      std::vector<int8_t> xq(static_cast<size_t>(M) * H), hq(k::moe_h_elems(s));
      std::vector<float> xs(static_cast<size_t>(M) * G), hs(k::moe_hs_elems(s));
      std::vector<uint16_t> hb(k::moe_h_elems(s));
      d.q->memcpy(xq.data(), d.sc.xq, xq.size()).wait();
      d.q->memcpy(xs.data(), d.sc.xs, xs.size() * 4).wait();
      d.q->memcpy(hq.data(), d.sc.hq, hq.size()).wait();
      d.q->memcpy(hs.data(), d.sc.hs, hs.size() * 4).wait();
      d.q->memcpy(hb.data(), d.sc.h, hb.size() * 2).wait();
      k::MoeRoute rt;
      d.q->memcpy(&rt, d.sc.route, sizeof rt).wait();
      size_t qbad = 0, qn = 0;
      for (int r = 0; r < M; ++r)
        for (int g = 0; g < G; ++g) {
          float v[128], sv;
          int8_t q[128];
          for (int i = 0; i < 128; ++i) v[i] = x[static_cast<size_t>(r) * H + g * 128 + i];
          if (s.rot) rot_bf(v, 128);
          quant(v, 128, q, &sv);
          qbad += xs[static_cast<size_t>(r) * G + g] != sv;
          for (int i = 0; i < 128; ++i) qbad += xq[static_cast<size_t>(r) * H + g * 128 + i] != q[i];
          qn += 129;
        }
      k::MoeRefH force;
      read_h(*d.q, s, rows, d.sc, force);  // keys + the shared halves (bf16 h, the device's)
      for (int u = 0; u < rt.count; ++u)
        for (int r = 0; r < M; ++r) {
          const size_t row = static_cast<size_t>(u) * M + r;
          std::vector<float> deq(static_cast<size_t>(I));
          for (int g = 0; g < NH; ++g) {
            float v[64], sv;
            int8_t q[64];
            for (int i = 0; i < 64; ++i) v[i] = k::bf16_value(hb[row * HW + g * 64 + i]);
            if (s.rot) rot_bf(v, 64);
            quant(v, 64, q, &sv);
            const float dsv = hs[row * NH + g];
            qbad += dsv != sv;
            for (int i = 0; i < 64; ++i) {
              qbad += hq[row * HW + g * 64 + i] != q[i];
              deq[static_cast<size_t>(g) * 64 + i] = static_cast<float>(hq[row * HW + g * 64 + i]) * dsv;
            }
            qn += 65;
          }
          if (r < rows && ((rt.mask[u] >> r) & 1u)) force[{r, rt.expert[u]}] = deq;
        }
      std::snprintf(what, sizeof what, "%s a8 rows %d ks %d: x and h int8 quantisers == the CPU reference (%zu of %zu differ)", tag, rows, ks, qbad, qn);
      expect(qbad == 0, what);
      std::snprintf(what, sizeof what, "%s a8 rows %d ks %d: x in the router's launch, and h inside down, == separate launches, out and xq bit for bit", tag, rows, ks);
      expect(o8f == o8 && o8d == o8 && xqf == xq, what);
      bool hsame = true;  // gate_up's epilogue quantiser == the launch's, on every routed slot's routed rows
      for (int u = 0; u < rt.count; ++u)
        for (int r = 0; r < rows; ++r) {  // a slot stores its routed rows only
          if (!((rt.mask[u] >> r) & 1u)) continue;
          const size_t row = static_cast<size_t>(u) * M + r;
          for (int i = 0; i < I; ++i) hsame &= hqg[row * HW + i] == hq[row * HW + i];
          for (int g = 0; g < NH; ++g) hsame &= hsg[row * NH + g] == hs[row * NH + g];
        }
      std::snprintf(what, sizeof what, "%s a8 rows %d ks %d: h quantised in gate_up's epilogue == the launch (hq, hs, out) bit for bit", tag, rows, ks);
      expect(hsame && o8g == o8, what);
      // (2) out vs the reference from the device's dequantised h
      k::MoeRefOut of;
      k::moe_ref(s, rows, x.data(), m.ref, of, &force);
      const Cmp c = compare(o8, of.out, H);
      std::snprintf(what, sizeof what, "%s a8 rows %d ks %d: out vs reference from the device's int8 h %s", tag, rows, ks, cmp_text(c).c_str());
      expect(cmp_ok(c), what);
      // (3) vs W4A16
      double se = 0, sr = 0;
      for (size_t i = 0; i < o8.size(); ++i) {
        const double dv = k::bf16_value(o8[i]) - k::bf16_value(o16[i]);
        se += dv * dv;
        sr += static_cast<double>(k::bf16_value(o16[i])) * k::bf16_value(o16[i]);
      }
      const double rel = std::sqrt(se / std::max(sr, 1e-30));
      std::snprintf(what, sizeof what, "%s a8 rows %d ks %d: out vs W4A16 relative rms %.2e (int8 rounding: < 2e-2)", tag, rows, ks, rel);
      expect(rel < 2e-2, what);
      // (4) run to run
      const auto again = run(s8, rows, ks, d.x);
      std::snprintf(what, sizeof what, "%s a8 rows %d ks %d: run-to-run bit-identical", tag, rows, ks);
      expect(again == o8, what);
    }
  }
  {  // (4) the 8-row shape == rows 0-3 and 4-7 as their own steps
    const auto x = make_x(H, 1700u);
    const auto xb = bits_of(x);
    d.q->memcpy(d.x, xb.data(), xb.size() * 2).wait();
    const auto all = run(s8, 8, 0, d.x);
    auto parts = run(s8, 4, 0, d.x);
    const auto tail = run(s8, 4, 0, d.x + 4ull * H);
    parts.insert(parts.end(), tail.begin(), tail.end());
    std::snprintf(what, sizeof what, "%s a8 rows 8 (8-row shape) == rows 0-3 and 4-7 as their own steps, bit for bit", tag);
    expect(all == parts, what);
  }
  {  // the 32-row shape == rows 0-15 and 16-31 as their own steps, every W4A8 form (the 32-row
     // shape's h quantised by its own launch where the 16-row shape's gate_up epilogue / down quantise it: the same bits)
    const auto x = make_x(H, 1800u);
    const auto xb = bits_of(x);
    d.q->memcpy(d.x, xb.data(), xb.size() * 2).wait();
    bool same = true;
    for (int form = 0; form < 4; ++form) {
      const k::MoeShape &sh = form == 0 ? s8 : form == 1 ? s8f : form == 2 ? s8d : s8g;
      const auto all = run(sh, 32, 0, d.x);
      auto parts = run(sh, 16, 0, d.x);
      const auto tail = run(sh, 16, 0, d.x + 16ull * H);
      parts.insert(parts.end(), tail.begin(), tail.end());
      same &= all == parts;
    }
    std::snprintf(what, sizeof what, "%s a8 rows 32 (32-row shape) == rows 0-15 and 16-31 as their own steps, bit for bit (4 W4A8 forms)", tag);
    expect(same, what);
  }
  if (!s.rot) {  // (5) lossless x: per (row, group) integers in [-127, 127], one at +-127, times 2^e
    std::mt19937 rng(77u);
    std::uniform_int_distribution<int> qi(-127, 127), ei(-9, -5);
    std::vector<float> xl(8ull * H);
    for (int r = 0; r < 8; ++r)
      for (int g = 0; g < G; ++g) {
        const float sc = std::ldexp(1.f, ei(rng));
        for (int i = 0; i < 128; ++i) xl[static_cast<size_t>(r) * H + g * 128 + i] = static_cast<float>(i == 0 ? (qi(rng) < 0 ? -127 : 127) : qi(rng)) * sc;
      }
    const auto xlb = bits_of(xl);
    d.q->memcpy(d.x, xlb.data(), xlb.size() * 2).wait();
    bool same = true;
    for (int rows : {1, 4, 8})
      for (int ks : {1, 8}) {
        run(s, rows, ks, d.x);
        k::MoeRefH h16, h8;
        read_h(*d.q, s, rows, d.sc, h16);
        run(s8, rows, ks, d.x);
        read_h(*d.q, s, rows, d.sc, h8);
        same &= h16 == h8;
      }
    std::snprintf(what, sizeof what, "%s a8 on losslessly quantised x: h == the W4A16 h bit for bit (rows 1 / 4 / 8, ks 1 / 8)", tag);
    expect(same, what);
  }
  free_card(f, d);
}

// Two cards, EP2 + the mailbox all-reduce: steps submitted back to back without a host wait,
// cycling through inputs; parity alternates per call.
// Every card of the fabric (2, or 4: the four-card wire, MoeWire:quad).
void test_cards(xenithium::Fabric &f, const Model &m, const char *tag) {
  const int C = static_cast<int>(f.size());
  const std::string who = std::string(tag) + (C == 2 ? " two cards" : " four cards");
  std::vector<Card> d;
  std::vector<k::MoeShape> s(C, m.s);
  for (int c = 0; c < C; ++c) {
    d.push_back(make_card(f, c, m, C));
    s[c].cards = C;
    s[c].card = c;
    d[c].wire.inbox = static_cast<uint32_t *>(f.alloc_mailbox(c, k::moe_wire_words(s[c]) * 4));
    d[c].wire.error = static_cast<uint32_t *>(f.alloc(c, 4096));
  }
  for (int c = 0; c < C; ++c) {
    if (C == k::kWireCardsMax) {
      d[c].wire.quad.card = c;
      for (int o = 0; o < C; ++o) d[c].wire.quad.inbox[o] = d[o].wire.inbox;
    } else {
      d[c].wire.peer_inbox = d[1 - c].wire.inbox;
    }
    k::moe_wire_init(f.compute(c), s[c], d[c].wire.inbox).wait();
    f.compute(c).memset(d[c].wire.error, 0, 4).wait();
  }
  const int inputs = 3, steps = 24, rows = 4;
  std::vector<std::vector<float>> xs;
  std::vector<k::MoeRefOut> refs(inputs);
  for (int i = 0; i < inputs; ++i) {
    xs.push_back(make_x(m.s.hidden, 900u + i));
    k::moe_ref(s[0], rows, xs[i].data(), m.ref, refs[i]);
  }
  // All inputs resident: x buffers per input on each card, outputs per step.
  std::vector<std::vector<bf16 *>> dx(C), dout(C);
  for (int c = 0; c < C; ++c) {
    for (int i = 0; i < inputs; ++i) {
      dx[c].push_back(static_cast<bf16 *>(f.alloc(c, static_cast<size_t>(k::kMoeRows) * m.s.hidden * 2)));
      const auto b = bits_of(xs[i]);
      f.compute(c).memcpy(dx[c].back(), b.data(), b.size() * 2).wait();
    }
    for (int st = 0; st < steps; ++st) dout[c].push_back(static_cast<bf16 *>(f.alloc(c, static_cast<size_t>(k::kMoeRows) * m.s.hidden * 2)));
  }
  const auto t0 = std::chrono::steady_clock::now();
  for (int st = 0; st < steps; ++st)
    for (int c = 0; c < C; ++c) k::moe_decode(f.compute(c), s[c], rows, dx[c][st % inputs], d[c].w, d[c].sc, &d[c].wire, st, dout[c][st]);
  for (int c = 0; c < C; ++c) f.compute(c).wait_and_throw();
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  bool same = true, det = true, ok = true, hok = true;
  Cmp worst;
  HCmp hworst;
  std::vector<uint16_t> per_input[inputs];
  k::MoeRefH dh_of[inputs];  // each input's device h (the bf16 combine wire's reference below)
  for (int st = 0; st < steps; ++st) {
    const auto a = read16(f.compute(0), dout[0][st], static_cast<size_t>(rows) * m.s.hidden);
    for (int c = 1; c < C; ++c) same &= read16(f.compute(c), dout[c][st], a.size()) == a;
    auto &pi = per_input[st % inputs];
    if (pi.empty()) {
      pi = a;
      // h of this step from every card (the scratch is overwritten by later steps: rerun it).
      k::MoeRefH &dh = dh_of[st % inputs];
      for (int c = 0; c < C; ++c) {
        k::moe_decode(f.compute(c), s[c], rows, dx[c][st % inputs], d[c].w, d[c].sc, &d[c].wire, steps + st, dout[c][st]);
      }
      for (int c = 0; c < C; ++c) f.compute(c).wait_and_throw();
      for (int c = 0; c < C; ++c) read_h(f.compute(c), s[c], rows, d[c].sc, dh);
      const HSumsOf sums = h_sums_of(s[0], m.ref, xs[st % inputs]);  // W8 only (h_ok)
      const HCmp hc = compare_h(dh, refs[st % inputs].h, m.s.wfmt == k::MoeWFmt::w8r1 ? &sums : nullptr);
      hok &= h_ok(hc);
      if (hc.off >= hworst.off) hworst = hc;
      k::MoeRefOut of;
      k::moe_ref(s[0], rows, xs[st % inputs].data(), m.ref, of, &dh);
      const Cmp c = compare(a, of.out, m.s.hidden);
      ok &= cmp_ok(c);
      if (c.scaled >= worst.scaled) worst = c;
    } else {
      det &= pi == a;
    }
  }
  // Steps of both shapes back to back (4, 8, 5, 8...: the mailbox is laid out by the
  // capacity, so a card a step ahead in the other shape never overwrites an unread word); every step's
  // rows 0-3 (input 0) equal the 4-row step's, every card alike. The same with 16-, 32- and 20-row steps.
  bool mixed = true;
  for (int st = 0; st < steps; ++st) {
    const int j = st % 8;
    const int r = j == 3 ? 32 : j == 5 ? 16 : j == 6 ? 20 : j == 2 ? 5 : j % 4 == 0 ? 4 : 8;
    for (int c = 0; c < C; ++c) k::moe_decode(f.compute(c), s[c], r, dx[c][0], d[c].w, d[c].sc, &d[c].wire, 2 * steps + st, dout[c][st]);
  }
  for (int c = 0; c < C; ++c) f.compute(c).wait_and_throw();
  for (int st = 0; st < steps; ++st) {
    for (int c = 0; c < C; ++c) mixed &= read16(f.compute(c), dout[c][st], static_cast<size_t>(rows) * m.s.hidden) == per_input[0];
  }
  std::vector<uint32_t> err(C);
  for (int c = 0; c < C; ++c) f.compute(c).memcpy(&err[c], d[c].wire.error, 4).wait();
  char what[220];
  std::snprintf(what, sizeof what, "%s: steps of 4 / 5 / 8 / 16 / 20 / 32 rows back to back: rows 0-3 == the 4-row step's, every card", who.c_str());
  expect(mixed, what);
  // On a 64-row scratch (MoeShape:rows_cap), steps of 33 / 48 / 64 rows on every card (the cards' wire;
  // four cards: the quarter-piece down in tile pairs) == rows 0-31 and rows 32.. as their own steps, every card alike.
  if (m.s.rows_cap > k::kStepRows32) {
    constexpr int kFirst = k::kStepRows32;
    const size_t H = static_cast<size_t>(m.s.hidden);
    const auto xw = bits_of(make_x(m.s.hidden, 1500u, k::kMoeRows));
    std::vector<bf16 *> wide(C);
    for (int c = 0; c < C; ++c) {
      wide[c] = static_cast<bf16 *>(f.alloc(c, xw.size() * 2));
      f.compute(c).memcpy(wide[c], xw.data(), xw.size() * 2).wait();
    }
    auto step = [&](int r, const size_t row0, int parity) {  // rows [row0, row0 + r) as one step; card 0's output, every card checked equal
      for (int c = 0; c < C; ++c) k::moe_decode(f.compute(c), s[c], r, wide[c] + row0 * H, d[c].w, d[c].sc, &d[c].wire, parity, dout[c][0]);
      for (int c = 0; c < C; ++c) f.compute(c).wait_and_throw();
      auto out = read16(f.compute(0), dout[0][0], static_cast<size_t>(r) * H);
      for (int c = 1; c < C; ++c)
        if (read16(f.compute(c), dout[c][0], out.size()) != out) out.clear();  // a card differs: nothing can match below
      return out;
    };
    bool wide_ok = true;
    int parity = 0;
    for (const int r : {64, 48, 33}) {
      const auto all = step(r, 0, parity++);
      auto parts = step(kFirst, 0, parity++);
      const auto tail = step(r - kFirst, kFirst, parity++);
      parts.insert(parts.end(), tail.begin(), tail.end());
      wide_ok &= !all.empty() && all == parts;
    }
    bool wide128_ok = true;
    if (m.s.rows_cap > k::kStepRows64) {
      constexpr int kFirst64 = k::kStepRows64;
      for (const int r : {128, 96, 65}) {
        const auto all = step(r, 0, parity++);
        auto parts = step(kFirst64, 0, parity++);
        const auto tail = step(r - kFirst64, kFirst64, parity++);
        parts.insert(parts.end(), tail.begin(), tail.end());
        wide128_ok &= !all.empty() && all == parts;
      }
    }
    for (int c = 0; c < C; ++c) f.release(wide[c]);
    std::snprintf(what, sizeof what, "%s: steps of 64 / 48 / 33 rows (64-row shape) == rows 0-31 and 32.. as their own steps, every card", who.c_str());
    expect(wide_ok, what);
    if (m.s.rows_cap > k::kStepRows64) {
      std::snprintf(what, sizeof what, "%s: steps of 128 / 96 / 65 rows (128-row shape) == rows 0-63 and 64.. as their own steps, every card", who.c_str());
      expect(wide128_ok, what);
    }
    if (C == k::kWireCardsMax) {  // the owner sum's mailbox holds kPairRows / 4 rows per card: a longer step is refused
      k::MoeWire w = d[0].wire;
      k::OwnerMail mail;
      for (int c = 0; c < C; ++c) mail.inbox[c] = d[c].wire.inbox;  // never reached: the check comes first
      w.owner = mail, w.owner.card = 0;
      bool refused = false;
      try {
        k::moe_decode(f.compute(0), s[0], k::kPairRows + 1, dx[0][0], d[0].w, d[0].sc, &w, 0, dout[0][0]);
      } catch (const std::invalid_argument &) {
        refused = true;
      }
      expect(refused, who + ": an owner sum of " + std::to_string(k::kPairRows + 1) + " rows is refused (its mailbox holds " + std::to_string(k::kPairRows) + ")");
    }
  }
  std::snprintf(what, sizeof what, "%s: h of every card vs reference, worst input %s", who.c_str(), h_text(hworst).c_str());
  expect(hok, what);
  std::snprintf(what, sizeof what, "%s (EP2 + mailbox all-reduce), %d steps back to back (%.1f ms): out vs reference from the device's h, worst input %s",
                who.c_str(), steps, ms, cmp_text(worst).c_str());
  expect(ok, what);
  std::snprintf(what, sizeof what, "%s: every card bit-identical every step", who.c_str());
  expect(same, what);
  std::snprintf(what, sizeof what, "%s: repeated inputs bit-identical across steps", who.c_str());
  expect(det, what);
  std::snprintf(what, sizeof what, "%s: no mailbox timeout, inboxes empty after the run", who.c_str());
  bool clean = std::all_of(err.begin(), err.end(), [](uint32_t e) { return e == 0; });
  for (int c = 0; c < C; ++c) {
    std::vector<uint32_t> box(k::moe_wire_words(s[c]));
    f.compute(c).memcpy(box.data(), d[c].wire.inbox, box.size() * 4).wait();
    for (uint32_t v : box) clean &= v == k::kMoeMailEmpty;
  }
  expect(clean, what);
  // Two cards == one card's grouping? Not bitwise (EP regroups the sum); the reference with
  // cards = 1 is within the bound of the two-card result.
  {
    k::MoeShape s1 = m.s;
    k::MoeRefOut o1;
    k::moe_ref(s1, rows, xs[0].data(), m.ref, o1);
    const Cmp c = compare(per_input[0], o1.out, m.s.hidden);
    std::snprintf(what, sizeof what, "%s vs the one-card reference (free-running, magnitude bound only): %s", who.c_str(), cmp_text(c).c_str());
    expect(c.scaled <= 1.0 / 128, what);
  }
  // the combine's sum on the bf16 wire (MoeWire::bf16, two cards): steps back to back without a host wait,
  // every card bit-identical, repeated inputs bit-identical, steps of 4 / 5 / 8 / 16 / 20 / 32 rows back to back keep
  // rows 0-3, no mailbox timeout and the inboxes empty after; vs the host reference with the same wire (moe_ref
  // wire_bf16, from the device's h: the main check's bound) and within a bf16 rounding of the fp32 wire's output.
  if (C == 2) {
    for (int c = 0; c < C; ++c) d[c].wire.bf16 = true;
    for (int st = 0; st < steps; ++st)
      for (int c = 0; c < C; ++c) k::moe_decode(f.compute(c), s[c], rows, dx[c][st % inputs], d[c].w, d[c].sc, &d[c].wire, st, dout[c][st]);
    for (int c = 0; c < C; ++c) f.compute(c).wait_and_throw();
    bool b_same = true, b_det = true, b_near = true, b_mixed = true, b_ref = true;
    Cmp b_worst, b_ref_worst;
    std::vector<uint16_t> b_first[inputs];
    size_t b_diff = 0, b_all = 0;  // outputs that differ from the fp32 wire's (0 = the bf16 wire never ran: every check above would pass)
    for (int st = 0; st < steps; ++st) {
      const auto a = read16(f.compute(0), dout[0][st], static_cast<size_t>(rows) * m.s.hidden);
      b_same &= read16(f.compute(1), dout[1][st], a.size()) == a;
      auto &bf = b_first[st % inputs];
      if (bf.empty()) {
        bf = a;
        for (size_t i = 0; i < a.size(); ++i) b_diff += a[i] != per_input[st % inputs][i];
        b_all += a.size();
        std::vector<float> ref32(per_input[st % inputs].size());
        for (size_t i = 0; i < ref32.size(); ++i) ref32[i] = static_cast<float>(k::bf16_value(per_input[st % inputs][i]));
        const Cmp c = compare(a, ref32, m.s.hidden);
        if (c.scaled >= b_worst.scaled) b_worst = c;
        b_near &= c.scaled <= 1.0 / 32;
        k::MoeRefOut of16;
        k::moe_ref(s[0], rows, xs[st % inputs].data(), m.ref, of16, &dh_of[st % inputs], true);
        const Cmp cr = compare(a, of16.out, m.s.hidden);
        if (cr.scaled >= b_ref_worst.scaled) b_ref_worst = cr;
        b_ref &= cmp_ok(cr);
      } else {
        b_det &= bf == a;
      }
    }
    for (int st = 0; st < steps; ++st) {
      const int j = st % 8;
      const int r = j == 3 ? 32 : j == 5 ? 16 : j == 6 ? 20 : j == 2 ? 5 : j % 4 == 0 ? 4 : 8;
      for (int c = 0; c < C; ++c) k::moe_decode(f.compute(c), s[c], r, dx[c][0], d[c].w, d[c].sc, &d[c].wire, 3 * steps + st, dout[c][st]);
    }
    for (int c = 0; c < C; ++c) f.compute(c).wait_and_throw();
    for (int st = 0; st < steps; ++st)
      for (int c = 0; c < C; ++c) b_mixed &= read16(f.compute(c), dout[c][st], static_cast<size_t>(rows) * m.s.hidden) == b_first[0];
    std::vector<uint32_t> b_err(C);
    for (int c = 0; c < C; ++c) f.compute(c).memcpy(&b_err[c], d[c].wire.error, 4).wait();
    bool b_clean = std::all_of(b_err.begin(), b_err.end(), [](uint32_t e) { return e == 0; });
    for (int c = 0; c < C; ++c) {
      std::vector<uint32_t> box(k::moe_wire_words(s[c]));
      f.compute(c).memcpy(box.data(), d[c].wire.inbox, box.size() * 4).wait();
      for (uint32_t v : box) b_clean &= v == k::kMoeMailEmpty;
    }
    for (int c = 0; c < C; ++c) d[c].wire.bf16 = false;
    expect(b_diff > 0, who + ": bf16 combine wire in effect: " + std::to_string(b_diff) + " of " + std::to_string(b_all) +
                           " outputs differ from the fp32 wire's (0 = the pair16 combine did not run)");
    expect(b_same, who + ": bf16 combine wire (MoeWire::bf16): every card bit-identical every step");
    expect(b_det, who + ": bf16 combine wire: repeated inputs bit-identical across steps");
    expect(b_mixed, who + ": bf16 combine wire: steps of 4 / 5 / 8 / 16 / 20 / 32 rows back to back: rows 0-3 == the 4-row step's, every card");
    expect(b_ref, who + ": bf16 combine wire vs the host reference with the same wire (moe_ref wire_bf16, the device's h), " + cmp_text(b_ref_worst));
    expect(b_near, who + ": bf16 combine wire vs the fp32 wire's output (a bf16 rounding of each partial), " + cmp_text(b_worst));
    expect(b_clean, who + ": bf16 combine wire: no mailbox timeout, inboxes empty after the run");
  }
  // A decode step's rows by owner: the combine as an owner sum (MoeWire:owner). A card's own rows of
  // out == the four-card wire's, bit for bit; its other rows are not written (a sentinel stays).
  if (C == k::kWireCardsMax) {
    const size_t sum_words = k::owner_sum_words(m.s.hidden);
    k::OwnerMail mail;
    for (int c = 0; c < C; ++c) {
      mail.inbox[c] = static_cast<uint32_t *>(f.alloc_mailbox(c, sum_words * 4));
      k::owner_mail_init(f.compute(c), mail.inbox[c], sum_words).wait();
    }
    const bf16 sentinel = bf16(-777.f);
    const uint16_t sentinel_bits = bits_of(std::vector<float>{-777.f})[0];
    for (const bool b16 : {false, true}) {
      bool own_ok = true, others_untouched = true;
      int parity = 0;
      for (const int r : {4, 5, 8, 16, 20, 32, 8}) {
        const size_t elems = static_cast<size_t>(r) * m.s.hidden;
        for (int c = 0; c < C; ++c) {
          k::MoeWire wq = d[c].wire;
          wq.bf16 = b16;
          k::moe_decode(f.compute(c), s[c], r, dx[c][0], d[c].w, d[c].sc, &wq, parity, dout[c][0]);
        }
        for (int c = 0; c < C; ++c) f.compute(c).wait_and_throw();
        const auto want = read16(f.compute(0), dout[0][0], elems);
        for (int c = 0; c < C; ++c) {
          k::MoeWire w = d[c].wire;
          w.bf16 = b16;
          w.owner = mail, w.owner.card = c;
          f.compute(c).fill(dout[c][1], sentinel, elems);
          k::moe_decode(f.compute(c), s[c], r, dx[c][0], d[c].w, d[c].sc, &w, parity, dout[c][1]);
        }
        for (int c = 0; c < C; ++c) f.compute(c).wait_and_throw();
        for (int c = 0; c < C; ++c) {
          const auto got = read16(f.compute(c), dout[c][1], elems);
          for (size_t e = 0; e < elems; ++e) {
            if (k::row_owner(static_cast<int>(e / m.s.hidden), r) == c) own_ok &= got[e] == want[e];
            else others_untouched &= got[e] == sentinel_bits;
          }
        }
        parity ^= 1;
      }
      for (int c = 0; c < C; ++c) f.compute(c).memcpy(&err[c], d[c].wire.error, 4).wait();
      bool no_timeout = std::all_of(err.begin(), err.end(), [](uint32_t e) { return e == 0; });
      for (int c = 0; c < C; ++c) {
        std::vector<uint32_t> box(sum_words);
        f.compute(c).memcpy(box.data(), mail.inbox[c], box.size() * 4).wait();
        for (uint32_t v : box) no_timeout &= v == k::kMoeMailEmpty;
      }
      std::snprintf(what, sizeof what, "%s (%s): the combine as an owner sum, 4 / 5 / 8 / 16 / 20 / 32 rows: each card's own rows == the four-card wire's",
                    who.c_str(), b16 ? "bf16" : "fp32");
      expect(own_ok, what);
      std::snprintf(what, sizeof what, "%s (%s): the owner sum writes no other card's rows; no mailbox timeout, inboxes empty after",
                    who.c_str(), b16 ? "bf16" : "fp32");
      expect(others_untouched && no_timeout, what);
    }
    for (int c = 0; c < C; ++c) f.release(mail.inbox[c]);
  }
  for (int c = 0; c < C; ++c) {
    for (auto *p : dx[c]) f.release(p);
    for (auto *p : dout[c]) f.release(p);
    f.release(d[c].wire.inbox);
    f.release(d[c].wire.error);
    free_card(f, d[c]);
  }
}

// The CPU path for cold experts (MoeCpuLink + MoeCpuPool), two cards, expert TP. Every third expert is cold
// (its table entry points at a pinned host copy of the card's blob). Gates: with the path on, both cards bit-identical,
// within 2e-3 (rel L2 per row) of the cards alone (the pool sums in another order), the pool served requests and no wait
// timed out; min_cold past any layer's cold count = no request and the cards-alone bits; a recorded graph replays the
// eager bits; a stalled pool (200 ms, bound 10 ms) leaves outputs within the bound, raises the timeouts words and turns
// the on words off. Half of the cold experts form the pool's set (flag 2); each row of a 4-row step equals the
// row alone bit for bit (path off, min_cold 1, min_cold 2 per row): batch invariance.
void test_cpu(xenithium::Fabric &f, const Model &m0, const char *tag) {
  namespace sx = sycl::ext::oneapi::experimental;
  Model m = m0;
  m.s.tp = true;
  const int H = m.s.hidden, rows = 4, inputs = 3;
  const k::MoeCpuIsa isa = k::moe_cpu_detect("auto");
  if (isa == k::MoeCpuIsa::none) {
    std::printf("[SKIP] %s CPU path: this CPU has neither AVX-512 BF16 nor AVX2 + FMA\n", tag);
    return;
  }
  Card d[2] = {make_card(f, 0, m, 2), make_card(f, 1, m, 2)};
  k::MoeShape s[2] = {m.s, m.s};
  std::vector<void *> hostmem;
  k::MoeCpuLink link[2];
  std::unique_ptr<k::MoeCpuPool> pool[2];
  size_t stride = 0;
  const k::MoeBlobLayout lay = k::moe_tp_layout(H, m.s.inter, 2, &stride);
  for (int c = 0; c < 2; ++c) {
    s[c].cards = 2, s[c].card = c;
    d[c].wire.inbox = static_cast<uint32_t *>(f.alloc_mailbox(c, k::moe_wire_words(s[c]) * 4));
    d[c].wire.error = static_cast<uint32_t *>(f.alloc(c, 4096));
    d[c].mem.push_back(d[c].wire.inbox), d[c].mem.push_back(d[c].wire.error);
    // pinned host copies of this card's distinct blobs; every third expert's entry points there
    auto *host = static_cast<uint8_t *>(f.alloc_host(static_cast<size_t>(m.distinct) * stride));
    hostmem.push_back(host);
    for (int i = 0; i < m.distinct; ++i) k::moe_split_tp(m.lay, H, m.s.inter, 2, c, m.ex[i].blob.data(), lay, host + static_cast<size_t>(i) * stride);
    std::vector<const uint8_t *> table(m.s.experts);
    f.compute(c).memcpy(table.data(), d[c].w.blobs, table.size() * 8).wait();
    std::vector<uint8_t> cold(std::max(m.s.experts, 4096), 0);
    // half of the cold experts (e % 6 == 0) form the pool's set (flag 2), the rest stay cold on the card
    for (int e = 0; e < m.s.experts; e += 3) cold[e] = e % 6 == 0 ? 2 : 1, table[e] = host + static_cast<size_t>(alias(m, e)) * stride;
    f.compute(c).memcpy(const_cast<const uint8_t **>(d[c].w.blobs), table.data(), table.size() * 8).wait();  // the table is ours
    d[c].w.cold = up(f, c, cold, d[c].mem);
    auto *mail = static_cast<k::MoeCpuMail *>(f.alloc_host(std::max<size_t>(4096, sizeof(k::MoeCpuMail))));
    std::memset(mail, 0, 4096);
    auto *xh = static_cast<bf16 *>(f.alloc_host(static_cast<size_t>(k::kMoeRows) * H * 2));
    auto *yh = static_cast<float *>(f.alloc_host(static_cast<size_t>(k::kMoeCpuMax) * k::kMoeRows * H * 4));
    hostmem.push_back(mail), hostmem.push_back(xh), hostmem.push_back(yh);
    auto *state = static_cast<uint32_t *>(f.alloc(c, 4096));
    d[c].mem.push_back(state);
    k::moe_cpu_state_init(f.compute(c), state).wait();
    link[c].mail = mail, link[c].x = xh, link[c].y = yh, link[c].state = state, link[c].min_cold = 1;
  }
  auto start_pools = [&](int stall_us) {
    for (int c = 0; c < 2; ++c) {
      pool[c].reset();
      k::MoeCpuShape cs;
      cs.hidden = H, cs.inter_c = m.s.inter / 2, cs.card = c, cs.cards = 2;
      cs.gu_codes = lay.gu_codes, cs.dn_codes = lay.dn_codes, cs.gu_scales = lay.gu_scales, cs.dn_scales = lay.dn_scales;
      k::MoeCpuOptions o;
      o.isa = isa, o.threads = 4, o.first_core = -1, o.stall_us = stall_us;
      pool[c] = std::make_unique<k::MoeCpuPool>(cs, o, link[c].mail, reinterpret_cast<const uint16_t *>(link[c].x), const_cast<float *>(link[c].y));
    }
  };
  start_pools(0);
  for (int c = 0; c < 2; ++c) {
    d[c].wire.peer_inbox = d[1 - c].wire.inbox;
    k::moe_wire_init(f.compute(c), s[c], d[c].wire.inbox).wait();
    f.compute(c).memset(d[c].wire.error, 0, 4).wait();
  }
  std::vector<bf16 *> dx[2];
  for (int c = 0; c < 2; ++c)
    for (int i = 0; i < inputs; ++i) {
      dx[c].push_back(static_cast<bf16 *>(f.alloc(c, static_cast<size_t>(k::kMoeRows) * H * 2)));
      d[c].mem.push_back(dx[c].back());
      const auto b = bits_of(make_x(H, 1700u + i));
      f.compute(c).memcpy(dx[c].back(), b.data(), b.size() * 2).wait();
    }
  int parity = 0;
  auto run_x = [&](bf16 *const *x, int n, bool cpu) {
    for (int c = 0; c < 2; ++c) k::moe_decode(f.compute(c), s[c], n, x[c], d[c].w, d[c].sc, &d[c].wire, parity, d[c].out, 0, 0, cpu ? &link[c] : nullptr);
    ++parity;
    for (int c = 0; c < 2; ++c) f.compute(c).wait_and_throw();
    return std::make_pair(read16(f.compute(0), d[0].out, static_cast<size_t>(n) * H), read16(f.compute(1), d[1].out, static_cast<size_t>(n) * H));
  };
  auto run = [&](int i, bool cpu) {
    bf16 *x[2] = {dx[0][i], dx[1][i]};
    return run_x(x, rows, cpu);
  };
  auto rel = [&](const std::vector<uint16_t> &a, const std::vector<uint16_t> &b) {
    double worst = 0;
    for (size_t r0 = 0; r0 < a.size(); r0 += H) {
      double num = 0, den = 0;
      for (int c = 0; c < H; ++c) {
        const double va = k::bf16_value(a[r0 + c]), vb = k::bf16_value(b[r0 + c]);
        num += (va - vb) * (va - vb), den += vb * vb;
      }
      worst = std::max(worst, std::sqrt(num / std::max(den, 1e-30)));
    }
    return worst;
  };
  bool both = true, close = true;
  double worst = 0;
  std::vector<std::vector<uint16_t>> alone(inputs), with(inputs);
  for (int i = 0; i < inputs; ++i) {
    alone[i] = run(i, false).first;
    const auto pr = run(i, true);
    with[i] = pr.first;
    both &= pr.first == pr.second;
    const double w = rel(pr.first, alone[i]);
    worst = std::max(worst, w);
    close &= w <= 2e-3;
  }
  const uint64_t served = pool[0]->served() + pool[1]->served();
  char what[260];
  std::snprintf(what, sizeof what, "%s CPU path (%s): both cards bit-identical", tag, k::moe_cpu_isa_name(isa));
  expect(both, what);
  std::snprintf(what, sizeof what, "%s CPU path: within 2e-3 of the cards alone (worst rel L2 per row %.2e); %llu pool requests, timeouts %u / %u", tag, worst,
                static_cast<unsigned long long>(served), link[0].mail->timeouts, link[1].mail->timeouts);
  expect(close && served > 0 && link[0].mail->timeouts == 0 && link[1].mail->timeouts == 0, what);
  // min_cold past any layer's count: no request, the cards-alone bits
  {
    for (auto &l : link) l.min_cold = 1000;
    const uint64_t s0 = pool[0]->served() + pool[1]->served();
    const auto pr = run(0, true);
    std::snprintf(what, sizeof what, "%s CPU path, min_cold past the cold count: no request, == the cards alone bit for bit", tag);
    expect(pr.first == alone[0] && pool[0]->served() + pool[1]->served() == s0, what);
    for (auto &l : link) l.min_cold = 1;
  }
  // Batch invariance: each row of a 4-row step == the same row run alone (1 row), bit for bit, with the path
  // off (control), on with min_cold 1 and on with min_cold 2 (rows below the count keep their set experts on the card)
  {
    bf16 *one[2] = {};
    for (int c = 0; c < 2; ++c) {
      one[c] = static_cast<bf16 *>(f.alloc(c, static_cast<size_t>(k::kMoeRows) * H * 2));
      d[c].mem.push_back(one[c]);
    }
    for (int mc : {0, 1, 2}) {
      for (auto &l : link) l.min_cold = std::max(1, mc);
      const uint64_t s0 = pool[0]->served() + pool[1]->served();
      bool inv = true;
      for (int i = 0; i < inputs; ++i) {
        const auto all = run(i, mc > 0).first;
        for (int r = 0; r < rows; ++r) {
          for (int c = 0; c < 2; ++c) f.compute(c).memcpy(one[c], dx[c][i] + static_cast<size_t>(r) * H, static_cast<size_t>(H) * 2).wait();
          const auto pr = run_x(one, 1, mc > 0);
          inv &= pr.first == pr.second && std::equal(pr.first.begin(), pr.first.end(), all.begin() + static_cast<std::ptrdiff_t>(r) * H);
        }
      }
      std::snprintf(what, sizeof what, "%s CPU path %s: each row of a 4-row step == the row alone, bit for bit (%llu pool requests)", tag,
                    mc == 0 ? "off (control)" : mc == 1 ? "on, min_cold 1" : "on, min_cold 2 per row",
                    static_cast<unsigned long long>(pool[0]->served() + pool[1]->served() - s0));
      expect(inv && (mc == 0 || pool[0]->served() + pool[1]->served() > s0), what);
    }
    // a 16-row step (the 16-row shape, two cards, the pool's experts) likewise,
    // and a 32-row step (the 32-row shape: 320 pool experts at most)
    for (int sr : {16, 32})
    for (int mc : {0, 1}) {
      for (auto &l : link) l.min_cold = 1;
      const uint64_t s0 = pool[0]->served() + pool[1]->served();
      bool inv = true;
      for (int i = 0; i < inputs; ++i) {
        bf16 *x[2] = {dx[0][i], dx[1][i]};
        const auto all = run_x(x, sr, mc > 0);
        inv &= all.first == all.second;
        for (int r = 0; r < sr; ++r) {
          for (int c = 0; c < 2; ++c) f.compute(c).memcpy(one[c], dx[c][i] + static_cast<size_t>(r) * H, static_cast<size_t>(H) * 2).wait();
          const auto pr = run_x(one, 1, mc > 0);
          inv &= pr.first == pr.second && std::equal(pr.first.begin(), pr.first.end(), all.first.begin() + static_cast<std::ptrdiff_t>(r) * H);
        }
      }
      std::snprintf(what, sizeof what, "%s CPU path %s: each row of a %d-row step == the row alone, bit for bit (%llu pool requests)", tag,
                    mc == 0 ? "off (control)" : "on, min_cold 1", sr, static_cast<unsigned long long>(pool[0]->served() + pool[1]->served() - s0));
      expect(inv && (mc == 0 || pool[0]->served() + pool[1]->served() > s0), what);
    }
    for (auto &l : link) l.min_cold = 1;
  }
  // a recorded graph replays the eager bits (the request number differs per replay)
  {
    std::vector<sx::command_graph<sx::graph_state::modifiable>> g;
    for (int c = 0; c < 2; ++c) g.emplace_back(f.compute(c).get_context(), f.compute(c).get_device());
    for (int c = 0; c < 2; ++c) g[c].begin_recording(f.compute(c));
    for (int c = 0; c < 2; ++c) k::moe_decode(f.compute(c), s[c], rows, dx[c][1], d[c].w, d[c].sc, &d[c].wire, parity, d[c].out, 0, 0, &link[c]);
    for (int c = 0; c < 2; ++c) g[c].end_recording();
    ++parity;
    std::vector<sx::command_graph<sx::graph_state::executable>> ex;
    for (int c = 0; c < 2; ++c) ex.push_back(g[c].finalize());
    bool same = true;
    for (int rep = 0; rep < 3; ++rep) {
      for (int c = 0; c < 2; ++c) f.compute(c).ext_oneapi_graph(ex[c]);
      for (int c = 0; c < 2; ++c) f.compute(c).wait_and_throw();
      same &= read16(f.compute(0), d[0].out, static_cast<size_t>(rows) * H) == with[1];
      // the recorded wire parity alternates with nothing else in between: replays reuse the recorded one (two cards, in order)
    }
    std::snprintf(what, sizeof what, "%s CPU path: 3 graph replays == the eager step bit for bit", tag);
    expect(same, what);
  }
  // the timeout fallback
  {
    start_pools(200000);
    for (auto &l : link) l.wait_cycles = 2800000ull * 10;
    const auto pr = run(2, true);
    uint32_t st[2][16];
    for (int c = 0; c < 2; ++c) f.compute(c).memcpy(st[c], link[c].state, sizeof st[c]).wait();
    const double w = rel(pr.first, alone[2]);
    std::snprintf(what, sizeof what, "%s CPU path, pool stalled 200 ms (bound 10 ms): within 2e-3 of the cards alone (%.2e), timeouts %u / %u, on words %u / %u",
                  tag, w, link[0].mail->timeouts, link[1].mail->timeouts, st[0][1], st[1][1]);
    expect(w <= 2e-3 && pr.first == pr.second && link[0].mail->timeouts && link[1].mail->timeouts && st[0][1] == 0 && st[1][1] == 0, what);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));  // the stalled pools answer before they stop
  }
  for (auto &p : pool) p.reset();
  for (void *p : hostmem) f.release(p);
  for (int c = 0; c < 2; ++c) free_card(f, d[c]);
}

// Routing of moe_rows vs the decode path (c593). Both rank the router's fp32 logits after rounding each to bf16, and the two
// router GEMMs sum in different orders, so a logit within a few fp32 ulps of a bf16 rounding midpoint rounds differently in
// the two paths: that expert's weight moves one bf16 step (~1.6 %), or it swaps with / passes a neighbour. route_tol::judge
// (route_tol.hpp) accepts such a row ("boundary") only when every router logit of the row agrees to 2^-12 and each path's ids
// and weights are the bf16-key route of its OWN logits; anything else is a real routing difference. The shared gate: each
// path's sigmoid must be that of its own bf16-rounded gate logit. Every row that is not an exact match is printed, with
// both paths' ids, weights and the largest logit gap (also the weights-only rows the old check failed without a word).
struct RouteCheck {
  bool ok = true;
  int ties = 0;  // rows accepted as boundary flips
};
RouteCheck route_check(const std::vector<int32_t> &rids, const std::vector<float> &rtw, const std::vector<float> &rsg, const std::vector<float> &rlog,
                       const std::vector<int32_t> &dids, const std::vector<float> &dtw, const std::vector<float> &dsg, const std::vector<float> &dlog,
                       int router_n, int E, int K, int M, const char *tag) {
  RouteCheck rc;
  double worst_gap = 0;
  for (int r = 0; r < M; ++r) {
    const size_t ro = static_cast<size_t>(r) * router_n, ko = static_cast<size_t>(r) * K;
    const auto v = route_tol::judge(&rids[ko], &rtw[ko], &rlog[ro], &dids[ko], &dtw[ko], &dlog[ro], E, K);
    worst_gap = std::max(worst_gap, v.max_gap);
    // the gate logit is entry E of the row; router_n (the row stride) is E + 1 padded to 16
    const bool sg_ok = route_tol::gate_ok(rsg[static_cast<size_t>(r)], &rlog[ro], E) && route_tol::gate_ok(dsg[static_cast<size_t>(r)], &dlog[ro], E);
    rc.ok &= v.kind != route_tol::Kind::bad && sg_ok;
    rc.ties += v.kind == route_tol::Kind::boundary;
    if (v.kind == route_tol::Kind::exact && sg_ok) continue;
    std::printf("  [route %s%s] %s row %d (largest logit gap %.2e at expert %d%s%s): moe_rows",
                v.kind == route_tol::Kind::bad || !sg_ok ? "MISMATCH" : v.kind == route_tol::Kind::boundary ? "boundary flip, accepted" : "order only, accepted",
                sg_ok ? "" : ", shared gate", tag, r, v.max_gap, v.worst_expert, v.why.empty() ? "" : ": ", v.why.c_str());
    for (int j = 0; j < K; ++j) std::printf(" %d(%.6g w %.5f)", rids[ko + j], rlog[ro + rids[ko + j]], rtw[ko + j]);
    std::printf(" | decode");
    for (int j = 0; j < K; ++j) std::printf(" %d(%.6g w %.5f)", dids[ko + j], dlog[ro + dids[ko + j]], dtw[ko + j]);
    std::printf("\n");
  }
  std::printf("  [route summary] %s: %d of %d rows boundary flips, largest logit gap %.2e (tolerance %.2e)\n", tag, rc.ties, M, worst_gap, 1.0 / 4096);
  return rc;
}

// moe_rows (prefill, expert TP) against moe_decode on 4-row slices of the same rows (the
// decode block is gated against the reference above). Routing must be equal (ids exact, weights
// 1e-5); outputs differ by fp32 summation order only (the shared term is split by rows, not
// columns), so: within the step bound of the decode-path output. Also: both cards bit-identical,
// run-to-run bit-identical (the expert list order comes from atomics), no mailbox error.
// moe_rows rounds each card's partial y_e to bf16, so the decode path here runs with
// MoeShape:down_bf16 (the same rounding point; the default decode path keeps fp32 y_e).
// moe_rows' scratch on card c for M rows (released with the card's other buffers).
k::MoeRowsScratch rows_scratch(xenithium::Fabric &f, int c, const k::MoeShape &s, int M, int router_n, std::vector<void *> &mem) {
  auto dev = [&](size_t bytes) {
    void *p = f.alloc(c, std::max<size_t>(bytes, 64));
    mem.push_back(p);
    return p;
  };
  const auto z = k::moe_rows_sizes(s, M, router_n);
  k::MoeRowsScratch rs;
  rs.logits = static_cast<float *>(dev(z.logits * 4));
  rs.ids = static_cast<int32_t *>(dev(z.ids * 4));
  rs.topw = static_cast<float *>(dev(z.ids * 4));
  rs.sg = static_cast<float *>(dev(z.sg * 4));
  rs.slot = static_cast<int32_t *>(dev(z.ids * 4));
  rs.row = static_cast<int32_t *>(dev(z.row * 4));
  rs.seg = static_cast<int32_t *>(dev(z.seg * 4));
  rs.seg_n = static_cast<int32_t *>(dev(64));
  rs.h = static_cast<bf16 *>(dev(z.h * 2));
  rs.y = static_cast<k::moe_bf16 *>(dev(z.y * 2));
  rs.sgu = static_cast<float *>(dev(z.sgu * 4));
  rs.sh = static_cast<bf16 *>(dev(z.sh * 2));
  rs.sy = static_cast<float *>(dev(z.sy * 4));
  rs.xq = static_cast<int8_t *>(dev(z.xq));
  rs.xs = static_cast<float *>(dev(z.xs * 4));
  rs.hq = static_cast<int8_t *>(dev(z.hq));
  rs.hs = static_cast<float *>(dev(z.hs * 4));
  rs.xr = static_cast<bf16 *>(dev(z.xr * 2));
  return rs;
}

// The block list that switches moe_rows' W4A16 gate_up / down to the work-group-per-block
// kernels (MoeRowsScratch:blk), on card c.
void rows_blocks(xenithium::Fabric &f, int c, const k::MoeShape &s, int M, int router_n, std::vector<void *> &mem, k::MoeRowsScratch &rs) {
  const auto z = k::moe_rows_sizes(s, M, router_n);
  rs.blk = static_cast<int32_t *>(f.alloc(c, std::max<size_t>(z.blk * 4, 64)));
  mem.push_back(rs.blk);
  rs.blk_n = static_cast<int32_t *>(f.alloc(c, 64));
  mem.push_back(rs.blk_n);
}

// The routing by row owner (moe_rows_route on each card's own rows of a split call, then shared) against what the
// last W4A8 moe_rows call on the whole call left in rs: ids, top-k weights, shared gates, int8 x and its scales, bit for
// bit. The routing steps run on one card here: their bits do not depend on the card.
bool route_by_owner_same(xenithium::Fabric &f, const k::MoeShape &s, int M, const bf16 *x, const k::MoeWeights &w, const k::MoeRowsScratch &rs) {
  auto &q = f.compute(0);
  const auto z = k::moe_rows_sizes(s, M, w.router.n);
  const size_t A = static_cast<size_t>(M) * s.topk, xs_n = static_cast<size_t>(M) * (s.hidden / k::kMoeXGroup);
  auto read = [&](const auto *p, size_t n) {
    std::vector<std::remove_const_t<std::remove_pointer_t<decltype(p)>>> v(n);
    q.memcpy(v.data(), p, n * sizeof(v[0])).wait();
    return v;
  };
  const auto ids = read(rs.ids, A);
  const auto xq = read(rs.xq, static_cast<size_t>(M) * s.hidden);
  const auto topw = read(rs.topw, A), sg = read(rs.sg, static_cast<size_t>(M)), xs = read(rs.xs, xs_n);  // (all float)
  q.memset(rs.ids, 0xff, z.ids * 4);
  q.memset(rs.topw, 0xff, z.ids * 4);
  q.memset(rs.sg, 0xff, z.sg * 4);
  q.memset(rs.xq, 0x55, z.xq);
  q.memset(rs.xs, 0xff, z.xs * 4).wait();
  for (int c = 0; c < k::kWireCardsMax; ++c) {
    int lo = 0, hi = 0;
    k::pair_split_owner_rows(c, M, &lo, &hi, k::kWireCardsMax);
    k::moe_rows_route(q, s, lo, hi, x, w, rs, true);
  }
  q.wait_and_throw();
  return read(rs.ids, A) == ids && read(rs.topw, A) == topw && read(rs.sg, static_cast<size_t>(M)) == sg &&
         read(rs.xq, static_cast<size_t>(M) * s.hidden) == xq && read(rs.xs, xs_n) == xs;
}

// moe_rows on four cards (32-k quarter down pieces, the four-card MoeRowsWire) against
// moe_decode on four cards over 4-row slices of the same rows (the decode's grouping of the sum differs: the bound of
// test_rows), every card's rows identical, a second run identical; W4A8 on the block kernels; W4A8 without the block
// list and rot refused at 160 columns per card.
void test_rows_quad(xenithium::Fabric &f, const Model &m0, const char *tag, int M) {
  Model m = m0;
  m.s.tp = true;
  m.s.down_bf16 = true;
  const int C = k::kWireCardsMax, H = m.s.hidden;
  std::vector<Card> d;
  std::vector<k::MoeShape> s(C, m.s);
  std::vector<k::MoeRowsScratch> rs(C);
  std::vector<k::MoeRowsWire> rw(C);
  std::vector<bf16 *> x(C), orow(C), odec(C);
  std::vector<std::vector<void *>> mem(C);
  std::mt19937 rng(5151u + M);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> xv(static_cast<size_t>(M + 4) * H);
  for (auto &v : xv) v = k::bf16_value(k::bf16_bits(nd(rng)));
  const auto xb = bits_of(xv);
  k::WireQuad dq, rq;
  for (int c = 0; c < C; ++c) {
    d.push_back(make_card(f, c, m, C));
    s[c].cards = C, s[c].card = c;
    auto dev = [&](size_t bytes) {
      void *p = f.alloc(c, std::max<size_t>(bytes, 64));
      mem[c].push_back(p);
      return p;
    };
    dq.inbox[c] = static_cast<uint32_t *>(f.alloc_mailbox(c, k::moe_wire_words(s[c]) * 4));
    mem[c].push_back(dq.inbox[c]);
    k::moe_wire_init(f.compute(c), s[c], dq.inbox[c]).wait();
    d[c].wire.error = static_cast<uint32_t *>(dev(4096));
    f.compute(c).memset(d[c].wire.error, 0, 4).wait();
    rq.inbox[c] = static_cast<uint32_t *>(f.alloc_mailbox(c, k::moe_rows_wire_words(s[c], M) * 4));
    mem[c].push_back(rq.inbox[c]);
    k::moe_rows_wire_init(f.compute(c), s[c], M, rq.inbox[c]).wait();
    rs[c] = rows_scratch(f, c, s[c], M, m.router_n, mem[c]);
    x[c] = static_cast<bf16 *>(dev(xb.size() * 2));
    f.compute(c).memcpy(x[c], xb.data(), xb.size() * 2).wait();
    orow[c] = static_cast<bf16 *>(dev(xb.size() * 2));
    odec[c] = static_cast<bf16 *>(dev(xb.size() * 2));
  }
  for (int c = 0; c < C; ++c) {
    d[c].wire.quad = dq, d[c].wire.quad.card = c;
    rw[c].error = d[c].wire.error, rw[c].rows_max = M, rw[c].quad = rq, rw[c].quad.card = c;
  }
  for (int sl = 0; sl * 4 < M; ++sl) {
    const int rows = std::min(4, M - 4 * sl);
    for (int c = 0; c < C; ++c)
      k::moe_decode(f.compute(c), s[c], rows, x[c] + static_cast<size_t>(sl) * 4 * H, d[c].w, d[c].sc, &d[c].wire, sl, odec[c] + static_cast<size_t>(sl) * 4 * H);
  }
  for (int c = 0; c < C; ++c) f.compute(c).wait_and_throw();
  auto run_rows = [&](int parity) {
    for (int c = 0; c < C; ++c) k::moe_rows(f.compute(c), s[c], M, x[c], d[c].w, rs[c], &rw[c], parity, orow[c]);
    for (int c = 0; c < C; ++c) f.compute(c).wait_and_throw();
    return read16(f.compute(0), orow[0], static_cast<size_t>(M) * H);
  };
  const auto a = run_rows(0);
  // the work-group-per-block gate_up / down give the same bits on every card
  bool blk_same = k::moe_rows_blk_shape(s[0]);
  if (blk_same) {
    for (int c = 0; c < C; ++c) rows_blocks(f, c, s[c], M, m.router_n, mem[c], rs[c]);
    const auto ab = run_rows(1);
    for (int c = 0; c < C; ++c) blk_same &= read16(f.compute(c), orow[c], a.size()) == a;
    blk_same &= ab == a;
    for (int c = 0; c < C; ++c) rs[c].blk = nullptr, rs[c].blk_n = nullptr;
  }
  expect(blk_same, std::string(tag) + ", moe_rows " + std::to_string(M) + " rows: the work-group-per-block gate_up / down == the segment kernels, bit for bit");
  const int next_parity = k::moe_rows_blk_shape(s[0]) ? 0 : 1;  // the wire's parity alternates per call
  bool same = true, dec_same = true;
  for (int c = 1; c < C; ++c) same &= read16(f.compute(c), orow[c], a.size()) == a;
  const auto dec16 = read16(f.compute(0), odec[0], static_cast<size_t>(M) * H);
  for (int c = 1; c < C; ++c) dec_same &= read16(f.compute(c), odec[c], dec16.size()) == dec16;
  std::vector<float> dec(dec16.size());
  for (size_t i = 0; i < dec.size(); ++i) dec[i] = k::bf16_value(dec16[i]);
  const Cmp cmp = compare(a, dec, H);
  const bool again = run_rows(next_parity) == a;
  uint32_t err = 0;
  for (int c = 0; c < C; ++c) {
    uint32_t e = 0;
    f.compute(c).memcpy(&e, d[c].wire.error, 4).wait();
    err |= e;
  }
  // MoeShape:w4_bias (the block gate_up's widen offset outside the DPAS operand, a numerics choice) against the exact
  // blocks: its one-ulp h flips (~0.2 % of h) reach every output column of their row through down and the sums, so the
  // bound is the four-card rows' two ulps with up to 5 % of elements moved; every card the same rows
  bool bias_ok = k::moe_rows_blk_shape(s[0]);
  std::string bias_text = "no block shape";
  if (bias_ok) {
    for (int c = 0; c < C; ++c) rows_blocks(f, c, s[c], M, m.router_n, mem[c], rs[c]), s[c].w4_bias = true;
    const auto aw = run_rows(next_parity ^ 1);
    for (int c = 1; c < C; ++c) bias_ok &= read16(f.compute(c), orow[c], aw.size()) == aw;
    std::vector<float> af(a.size());
    for (size_t i = 0; i < af.size(); ++i) af[i] = k::bf16_value(a[i]);
    const Cmp wc = compare(aw, af, H);
    bias_ok &= wc.scaled <= 2.0 / 128 && wc.off * 20 <= wc.n;
    bias_text = cmp_text(wc);
    for (int c = 0; c < C; ++c) s[c].w4_bias = false, rs[c].blk = nullptr, rs[c].blk_n = nullptr;
  }
  expect(bias_ok, std::string(tag) + " four cards, rows " + std::to_string(M) + ": the block gate_up with w4_bias vs the exact rows (<= 2 ulps, <= 5 %) " + bias_text +
                      "; every card the same rows");
  // W4A8 on the block kernels (int8 x per 128-k group, int8 h per segment of the card's k): within int8 rounding of
  // the W4A16 rows, every card the same rows, a rerun identical
  bool a8_ok = k::moe_rows_blk8_shape(s[0]);
  bool route_ok = !a8_ok;  // (nothing to compare without the W4A8 blocks)
  double a8_rel = -1;
  if (a8_ok) {
    for (int c = 0; c < C; ++c) rows_blocks(f, c, s[c], M, m.router_n, mem[c], rs[c]);
    auto run8 = [&](int parity) {
      for (int c = 0; c < C; ++c) k::moe_rows(f.compute(c), s[c], M, x[c], d[c].w, rs[c], &rw[c], parity, orow[c], true);
      for (int c = 0; c < C; ++c) f.compute(c).wait_and_throw();
      return read16(f.compute(0), orow[0], static_cast<size_t>(M) * H);
    };
    const auto q8 = run8(next_parity);  // (the w4_bias run above took next_parity ^ 1)
    for (int c = 1; c < C; ++c) a8_ok &= read16(f.compute(c), orow[c], q8.size()) == q8;
    a8_ok &= run8(next_parity ^ 1) == q8;
    double se = 0, sr = 0;
    for (size_t i = 0; i < q8.size(); ++i) {
      const double dv = k::bf16_value(q8[i]) - k::bf16_value(a[i]);
      se += dv * dv;
      sr += static_cast<double>(k::bf16_value(a[i])) * k::bf16_value(a[i]);
    }
    a8_rel = std::sqrt(se / std::max(sr, 1e-30));
    a8_ok &= a8_rel < 2e-2;
    route_ok = route_by_owner_same(f, s[0], M, x[0], d[0].w, rs[0]);
    for (int c = 0; c < C; ++c) rs[c].blk = nullptr, rs[c].blk_n = nullptr;
  }
  expect(route_ok, std::string(tag) + " four cards, rows " + std::to_string(M) +
                       ": moe_rows_route over each card's own rows == the whole call's routing and int8 x, bit for bit");
  {
    char w8[220];
    std::snprintf(w8, sizeof w8, "%s four cards, rows %d: W4A8 blocks vs W4A16 relative rms %.2e (int8 rounding: < 2e-2); every card the same rows; a rerun identical", tag,
                  M, a8_rel);
    expect(a8_ok, w8);
  }
  auto refused = [&](bool a8, bool rot) {
    k::MoeShape sr = s[0];
    sr.rot = rot;
    try {
      k::moe_rows(f.compute(0), sr, M, x[0], d[0].w, rs[0], &rw[0], 0, orow[0], a8);
    } catch (const std::invalid_argument &) {
      return true;
    }
    return false;
  };
  // The two paths group a row's sum differently (decode: each card's experts + its shared slice, then the four-card sum;
  // rows: the experts' four-card sum, then the shared term) and each card's y_e is rounded to bf16 (down_bf16) before
  // it: four rounded partials per expert where two cards have two. So four cards get twice the ulps of test_rows' bound
  // (2 bf16 ulps of max(|ref|, rms), <= 1 % of elements); the decode path itself holds the two-ulp bound against the
  // host reference (test_cards).
  const bool close = cmp.scaled <= 2.0 / 128 && cmp.off * 100 <= cmp.n;
  char what[240];
  std::snprintf(what, sizeof what, "%s four cards, rows %d: moe_rows vs moe_decode's 4-row slices (four cards, <= 4 ulps) %s; every card the same rows, decode too; a rerun identical; no timeout",
                tag, M, cmp_text(cmp).c_str());
  expect(close && same && dec_same && again && err == 0, what);
  std::snprintf(what, sizeof what, "%s four cards: moe_rows refuses W4A8 without the block list and rot at 160 columns per card", tag);
  expect(refused(true, false) && refused(false, true), what);
  for (int c = 0; c < C; ++c) {
    for (void *p : mem[c]) f.release(p);
    free_card(f, d[c]);
  }
}

void test_rows(xenithium::Fabric &f, const Model &m0, const char *tag, int M) {
  Model m = m0;
  m.s.tp = true;
  m.s.down_bf16 = true;
  const int C = f.size() > 1 ? 2 : 1, H = m.s.hidden, K = m.s.topk;
  Card d[2];
  k::MoeShape s[2] = {m.s, m.s};
  k::MoeRowsScratch rs[2];
  k::MoeRowsWire rw[2];
  bf16 *x[2] = {}, *orow[2] = {}, *odec[2] = {};
  std::vector<void *> mem[2];
  std::mt19937 rng(4242u + M);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> xv(static_cast<size_t>(M + 4) * H);
  for (auto &v : xv) v = k::bf16_value(k::bf16_bits(nd(rng)));
  const auto xb = bits_of(xv);
  for (int c = 0; c < C; ++c) {
    d[c] = make_card(f, c, m, C);
    s[c].cards = C;
    s[c].card = c;
    auto dev = [&](size_t bytes) {
      void *p = f.alloc(c, std::max<size_t>(bytes, 64));
      mem[c].push_back(p);
      return p;
    };
    if (C > 1) {
      d[c].wire.inbox = static_cast<uint32_t *>(f.alloc_mailbox(c, k::moe_wire_words(s[c]) * 4));
      mem[c].push_back(d[c].wire.inbox);
      d[c].wire.error = static_cast<uint32_t *>(dev(4096));
      k::moe_wire_init(f.compute(c), s[c], d[c].wire.inbox).wait();
      f.compute(c).memset(d[c].wire.error, 0, 4).wait();
      rw[c].rows_max = M;
      rw[c].inbox = static_cast<uint32_t *>(f.alloc_mailbox(c, k::moe_rows_wire_words(s[c], M) * 4));
      mem[c].push_back(rw[c].inbox);
      rw[c].error = d[c].wire.error;
      k::moe_rows_wire_init(f.compute(c), s[c], M, rw[c].inbox).wait();
    }
    rs[c] = rows_scratch(f, c, s[c], M, m.router_n, mem[c]);
    x[c] = static_cast<bf16 *>(dev(xb.size() * 2));
    f.compute(c).memcpy(x[c], xb.data(), xb.size() * 2).wait();
    orow[c] = static_cast<bf16 *>(dev(xb.size() * 2));
    odec[c] = static_cast<bf16 *>(dev(xb.size() * 2));
  }
  for (int c = 0; c < C; ++c) {
    d[c].wire.peer_inbox = C > 1 ? d[1 - c].wire.inbox : nullptr;
    rw[c].peer_inbox = C > 1 ? rw[1 - c].inbox : nullptr;
  }
  // decode slices (waits per slice to read the routing record)
  std::vector<int32_t> dids(static_cast<size_t>(M) * K);
  std::vector<float> dtw(dids.size());
  std::vector<float> dlog(static_cast<size_t>(M) * d[0].w.router.n), dsg(static_cast<size_t>(M));  // the decode router's fp32 logits and shared gates
  for (int sl = 0; sl * 4 < M; ++sl) {
    const int rows = std::min(4, M - 4 * sl);
    for (int c = 0; c < C; ++c)
      k::moe_decode(f.compute(c), s[c], rows, x[c] + static_cast<size_t>(sl) * 4 * H, d[c].w, d[c].sc, C > 1 ? &d[c].wire : nullptr, sl,
                    odec[c] + static_cast<size_t>(sl) * 4 * H);
    for (int c = 0; c < C; ++c) f.compute(c).wait_and_throw();
    k::MoeRoute rt;
    f.compute(0).memcpy(&rt, d[0].sc.route, sizeof rt).wait();
    f.compute(0).memcpy(&dlog[static_cast<size_t>(4 * sl) * d[0].w.router.n], d[0].sc.logits, static_cast<size_t>(rows) * d[0].w.router.n * 4).wait();
    for (int r = 0; r < rows; ++r) dsg[static_cast<size_t>(4 * sl + r)] = rt.shared_gate[r];
    for (int r = 0; r < rows; ++r)
      for (int j = 0; j < K; ++j) {
        dids[static_cast<size_t>(4 * sl + r) * K + j] = rt.ids[r][j];
        dtw[static_cast<size_t>(4 * sl + r) * K + j] = rt.topw[r][j];
      }
  }
  auto run_rows = [&](int parity, int m = 0, int r0 = 0, bool a8 = false, bool fuse = true) {
    if (m == 0) m = M;
    for (int c = 0; c < C; ++c)
      k::moe_rows(f.compute(c), s[c], m, x[c] + static_cast<size_t>(r0) * H, d[c].w, rs[c], C > 1 ? &rw[c] : nullptr, parity, orow[c] + static_cast<size_t>(r0) * H,
                  a8, fuse);
    for (int c = 0; c < C; ++c) f.compute(c).wait_and_throw();
    return read16(f.compute(0), orow[0], static_cast<size_t>(M) * H);
  };
  const auto a = run_rows(0);
  std::vector<int32_t> rids(dids.size());
  std::vector<float> rtw(dids.size());
  f.compute(0).memcpy(rids.data(), rs[0].ids, rids.size() * 4).wait();
  f.compute(0).memcpy(rtw.data(), rs[0].topw, rtw.size() * 4).wait();
  std::vector<float> rlog(static_cast<size_t>(M) * d[0].w.router.n);
  f.compute(0).memcpy(rlog.data(), rs[0].logits, rlog.size() * 4).wait();
  std::vector<float> rsg(static_cast<size_t>(M));
  f.compute(0).memcpy(rsg.data(), rs[0].sg, rsg.size() * 4).wait();
  const RouteCheck rcheck = route_check(rids, rtw, rsg, rlog, dids, dtw, dsg, dlog, d[0].w.router.n, m.s.experts, K, M, tag);
  const bool route = rcheck.ok;
  const auto dec16 = read16(f.compute(0), odec[0], static_cast<size_t>(M) * H);
  std::vector<float> dec(dec16.size());
  for (size_t i = 0; i < dec.size(); ++i) dec[i] = k::bf16_value(dec16[i]);
  const Cmp cmp = compare(a, dec, H);
  bool same = true;
  if (C > 1) same = read16(f.compute(1), orow[1], a.size()) == a;
  const auto again = run_rows(1);
  // the work-group-per-block gate_up / down == the segment kernels, bit for bit (two calls:
  // the wire's parity keeps alternating)
  if (k::moe_rows_blk_shape(s[0])) {
    for (int c = 0; c < C; ++c) rows_blocks(f, c, s[c], M, m.router_n, mem[c], rs[c]);
    bool blk_same = run_rows(0) == a;
    if (C > 1) blk_same &= read16(f.compute(1), orow[1], a.size()) == a;
    blk_same &= run_rows(1) == a;
    for (int c = 0; c < C; ++c) rs[c].blk = nullptr, rs[c].blk_n = nullptr;
    expect(blk_same, std::string(tag) + " (" + std::to_string(M) + " rows): the work-group-per-block gate_up / down == the segment kernels, bit for bit");
  }
  // W4A8 on the block kernels at this card count (320 columns per card at two cards: h scales per segment of the card's
  // k, three segments): within int8 rounding of the W4A16 rows, every card the same rows, a rerun identical
  if (k::moe_rows_blk8_shape(s[0])) {
    for (int c = 0; c < C; ++c) rows_blocks(f, c, s[c], M, m.router_n, mem[c], rs[c]);
    const auto q8 = run_rows(0, 0, 0, true);
    bool ok = run_rows(1, 0, 0, true) == q8;
    if (C > 1) ok &= read16(f.compute(1), orow[1], q8.size()) == q8;
    double se = 0, sr = 0;
    for (size_t i = 0; i < q8.size(); ++i) {
      const double dv = k::bf16_value(q8[i]) - k::bf16_value(a[i]);
      se += dv * dv;
      sr += static_cast<double>(k::bf16_value(a[i])) * k::bf16_value(a[i]);
    }
    const double rel = std::sqrt(se / std::max(sr, 1e-30));
    ok &= rel < 2e-2;
    for (int c = 0; c < C; ++c) rs[c].blk = nullptr, rs[c].blk_n = nullptr;
    char w8[220];
    std::snprintf(w8, sizeof w8, "%s (%d rows, %d card(s)): W4A8 blocks vs W4A16 relative rms %.2e (int8 rounding: < 2e-2); every card the same rows; a rerun identical",
                  tag, M, C, rel);
    expect(ok, w8);
  }
  // The fused launches (x quantiser in the router's launch, swiglu in topk's) == the
  // launches, bit for bit, W4A16 and W4A8 (outputs poisoned before each run).
  bool fuse_same = true;
  auto poison = [&]() {  // outputs and the scratch the fused jobs write (a skipped job must show)
    for (int c = 0; c < C; ++c) {
      const auto z = k::moe_rows_sizes(s[c], M, m.router_n);
      f.compute(c).memset(orow[c], 0xff, static_cast<size_t>(M) * H * 2);
      f.compute(c).memset(rs[c].sh, 0xff, z.sh * 2);
      f.compute(c).memset(rs[c].xq, 0x7f, z.xq);
      f.compute(c).memset(rs[c].xs, 0xff, z.xs * 4).wait();
    }
  };
  for (const bool a8 : {false, true}) {
    poison();
    const auto fu = run_rows(0, 0, 0, a8, true);
    poison();
    const auto nf = run_rows(1, 0, 0, a8, false);
    fuse_same &= fu == nf && (a8 || fu == a);
  }
  {
    char w_[220];
    std::snprintf(w_, sizeof w_, "%s rows %d: fused launches (quantiser + swiglu, round 43) == unfused, bit for bit (W4A16, W4A8)", tag, M);
    expect(fuse_same, w_);
  }
  // The multi-segment cold experts staged in VRAM == read in place, bit for
  // bit (W4A16, W4A8). Every expert flagged cold; the stage poisoned first; the staged count must be
  // the number of experts with >= 2 segments (capped), so a skipped staging cannot pass.
  {
    bool stage_same = true, stage_count = true;
    int staged0 = 0;
    for (const int cap : {3, m.s.experts}) {
      k::MoeRowsScratch st[2] = {rs[0], rs[1]};
      std::vector<void *> smem[2];
      for (int c = 0; c < C; ++c) {
        size_t sstride = 0;
        k::moe_tp_layout(s[c].hidden, s[c].inter, C, &sstride);
        auto sdev = [&](size_t bytes) {
          void *p = f.alloc(c, std::max<size_t>(bytes, 4096));
          smem[c].push_back(p);
          return p;
        };
        st[c].stage_cap = cap;
        st[c].stage_min_rows = 0;
        st[c].stage_stride = sstride;
        st[c].stage = static_cast<uint8_t *>(sdev(sstride * static_cast<size_t>(cap)));
        st[c].tab2 = static_cast<const uint8_t **>(sdev(static_cast<size_t>(s[c].experts) * 8));
        st[c].stage_list = static_cast<int32_t *>(sdev(static_cast<size_t>(cap + 1) * 4));
        f.compute(c).memset(st[c].stage, 0x77, sstride * static_cast<size_t>(cap)).wait();
        auto *cold = static_cast<uint8_t *>(sdev(static_cast<size_t>(s[c].experts)));
        f.compute(c).memset(cold, 1, static_cast<size_t>(s[c].experts)).wait();
        d[c].w.cold = cold;
      }
      for (const bool a8 : {false, true}) {
        poison();
        const auto ref = run_rows(0, 0, 0, a8, true);
        for (int c = 0; c < C; ++c) std::swap(rs[c], st[c]);
        poison();
        const auto got = run_rows(1, 0, 0, a8, true);
        for (int c = 0; c < C; ++c) std::swap(rs[c], st[c]);
        stage_same &= got == ref;
      }
      // expected staged count from the routing
      std::vector<int32_t> ids(static_cast<size_t>(M) * K);
      f.compute(0).memcpy(ids.data(), rs[0].ids, ids.size() * 4).wait();
      std::vector<int> cnt(static_cast<size_t>(m.s.experts), 0);
      for (int32_t e : ids) ++cnt[static_cast<size_t>(e)];
      int want = 0;
      for (int v : cnt) want += (v + k::kMoeSegRows - 1) / k::kMoeSegRows >= 2;
      want = M > k::kMoeSegRows ? std::min(want, cap) : 0;
      int32_t got_n = 0;
      if (M > k::kMoeSegRows) f.compute(0).memcpy(&got_n, st[0].stage_list, 4).wait();
      stage_count &= got_n == want;
      if (cap == m.s.experts) staged0 = got_n;
      for (int c = 0; c < C; ++c) {
        d[c].w.cold = nullptr;
        for (void *p : smem[c]) f.release(p);
      }
    }
    char w_[220];
    std::snprintf(w_, sizeof w_, "%s rows %d: cold experts staged in VRAM == read in place, bit for bit (W4A16, W4A8; %d staged, caps 3 / all)", tag, M, staged0);
    expect(stage_same && stage_count, w_);
  }
  // The same rows in calls of other sizes (M split at a quarter / at 4-row slices) give the
  // same bits: no row's arithmetic depends on m or on its place in the call.
  bool split_same = true;
  for (int cut : {M / 4, 4 * ((M + 7) / 8)}) {
    if (cut <= 0 || cut >= M) continue;
    run_rows(0, cut, 0);
    const auto b = run_rows(1, M - cut, cut);
    split_same &= b == a;
  }
  uint32_t err = 0;
  for (int c = 0; c < C; ++c) {
    uint32_t e = 0;
    if (C > 1) f.compute(c).memcpy(&e, d[c].wire.error, 4).wait();
    err |= e;
  }
  char what[300];
  std::snprintf(what, sizeof what, "%s rows %d (%d card%s): routing == the decode path's (ids exact, weights 1e-5)", tag, M, C, C > 1 ? "s" : "");
  expect(route, what);
  std::snprintf(what, sizeof what, "%s rows %d: out vs the decode path on 4-row slices %s", tag, M, cmp_text(cmp).c_str());
  // A near-tie row takes another expert in one path, so its outputs differ by more than summation order: the bound is
  // then worst <= 1/64 and, for a short call (n <= 4096 elements), up to 5 % of the elements (else the usual 1 %).
  // A short call (n <= 4096 elements: one or a few rows) has too few elements for the 1 % rule: one bf16 flip in one expert's
  // h moves every output element of its row a little, so a single row of 2048 shows 2-3 % differing elements (c593).
  expect(rcheck.ties == 0 ? (cmp.scaled <= 1.0 / 128 && cmp.off * 100 <= cmp.n * (cmp.n <= 4096 ? 5u : 1u))
                          : (cmp.scaled <= 1.0 / 64 && cmp.off * 100 <= cmp.n * (cmp.n <= 4096 ? 5u : 1u)), what);
  std::snprintf(what, sizeof what, "%s rows %d: both cards bit-identical, run-to-run bit-identical, no mailbox error", tag, M);
  expect(same && again == a && err == 0, what);
  std::snprintf(what, sizeof what, "%s rows %d: split into two calls (at M / 4, at about M / 2) == one call, bit for bit", tag, M);
  if (M >= 8) expect(split_same, what);

  // Split mode (combine leaves each card's fp32 sum, pair_split_rows finishes rows over the
  // two cards with the shared term) == the mailbox combine, bit for bit, on both cards; three calls on
  // the same buffers with fresh sequence numbers (a stale line from an earlier call would show).
  if (C > 1) {
    k::PairSplit sp[2];
    for (int c = 0; c < 2; ++c) {
      rs[c].part = static_cast<float *>(f.alloc(c, static_cast<size_t>(M) * H * 4));
      mem[c].push_back(rs[c].part);
      sp[c].rows_max = M;
      sp[c].n_max = H;
      sp[c].recv = static_cast<float *>(f.alloc(c, k::pair_split_recv_elems(M, H) * 4));
      mem[c].push_back(sp[c].recv);
      sp[c].flags = static_cast<uint32_t *>(f.alloc_mailbox(c, k::kPairSplitFlagBytes));
      mem[c].push_back(sp[c].flags);
      f.compute(c).memset(sp[c].flags, 0, k::kPairSplitFlagBytes).wait();
      sp[c].error = d[c].wire.error;
      {
        auto *tab = static_cast<uint32_t *>(f.alloc(c, k::kPairSplitSeqTabBytes));
        mem[c].push_back(tab);
        k::pair_split_seq_tab_init(f.compute(c), tab).wait();
        sp[c].seq_tab = tab;
      }
    }
    for (int c = 0; c < 2; ++c) {
      sp[c].peer_recv = sp[1 - c].recv;
      sp[c].peer_flags = sp[1 - c].flags;
    }
    bool split_ok = true;
    uint32_t seq = 0;
    // Call 1 sends from inside moe_rows on a side queue (the overlap), call 2 the whole split
    // on the side queues, calls 0 / 3 on the compute queues; call 4 as call 1 with the wait for
    // the peer's rows deferred (pair_split_finish without it, then pair_split_wait per card).
    sycl::property_list sprops{sycl::property::queue::in_order()};
    sycl::queue sideq[2] = {sycl::queue(f.card_context(0), f.device(0), sprops), sycl::queue(f.card_context(1), f.device(1), sprops)};
    sycl::queue *side[2] = {&sideq[0], &sideq[1]};
    for (int call = 0; call < 5; ++call) {
      for (int c = 0; c < 2; ++c) f.compute(c).memset(orow[c], 0, static_cast<size_t>(M) * H * 2).wait();
      sycl::queue *qs[2] = {&f.compute(0), &f.compute(1)};
      const float *part[2];
      bf16 *outp[2];
      k::PairSplitAdd ad[2];
      k::PairSplitSend send[2];
      ++seq;
      for (int c = 0; c < 2; ++c) {
        k::MoeRowsWire w = rw[c];
        w.split = true;
        if (call == 1 || call == 4) {
          send[c] = {side[c], &sp[c], seq};
          w.send = &send[c];
        }
        k::moe_rows(f.compute(c), s[c], M, x[c], d[c].w, rs[c], &w, call & 1, orow[c]);
        part[c] = rs[c].part;
        outp[c] = orow[c];
        ad[c] = k::PairSplitAdd{rs[c].sy, rs[c].sg};
      }
      if (call == 1) {
        k::pair_split_finish(qs, side, M, H, part, outp, sp, seq, ad);
      } else if (call == 4) {
        k::pair_split_finish(qs, side, M, H, part, outp, sp, seq, ad, k::SplitRows::deferred);
        for (int c = 0; c < 2; ++c) k::pair_split_wait(*qs[c], sp[c], seq);
      } else {
        k::pair_split_rows(qs, M, H, part, outp, sp, seq, ad, call == 2 ? side : nullptr);
      }
      for (int c = 0; c < 2; ++c) {
        f.compute(c).wait_and_throw();
        sideq[c].wait_and_throw();
      }
      split_ok &= read16(f.compute(0), orow[0], a.size()) == a && read16(f.compute(1), orow[1], a.size()) == a;
    }
    // (qwen38 XEN_PF_ROUTE_OWNER_TP2): W4A16 routed by owner on two cards. Each card routes its own rows
    // (moe_rows_route, a8 false) into a poisoned scratch, the owner's ids / top-k weights go to the other card (the
    // model's pf_lane_share; here through the host), then moe_rows with the split's one part, the shared expert on the own
    // rows and MoeRowsWire::routed (no router, no top-k), and the owner sum (SplitRows::owner). Each card's own rows ==
    // the mailbox combine's, bit for bit; two calls (parities 0 / 1) on fresh sequence numbers.
    bool routed_ok = true;
    {
      const size_t A = static_cast<size_t>(M) * K;
      for (int call = 0; call < 2; ++call) {
        ++seq;
        int lo[2] = {}, hi[2] = {};
        for (int c = 0; c < 2; ++c) {
          k::pair_split_owner_rows(c, M, &lo[c], &hi[c]);
          f.compute(c).memset(rs[c].ids, 0xff, A * 4);
          f.compute(c).memset(rs[c].topw, 0xff, A * 4);
          f.compute(c).memset(rs[c].sg, 0xff, static_cast<size_t>(M) * 4);
          f.compute(c).memset(orow[c], 0, static_cast<size_t>(M) * H * 2).wait();
          k::moe_rows_route(f.compute(c), s[c], lo[c], hi[c], x[c], d[c].w, rs[c], false);
          f.compute(c).wait_and_throw();
        }
        for (int c = 0; c < 2; ++c) {  // the owner's rows of ids / topw into the other card's
          const size_t r0 = static_cast<size_t>(lo[c]) * K, n = static_cast<size_t>(hi[c] - lo[c]) * K;
          if (n == 0) continue;
          std::vector<int32_t> ids(n);
          std::vector<float> tw(n);
          f.compute(c).memcpy(ids.data(), rs[c].ids + r0, n * 4);
          f.compute(c).memcpy(tw.data(), rs[c].topw + r0, n * 4).wait();
          f.compute(1 - c).memcpy(rs[1 - c].ids + r0, ids.data(), n * 4);
          f.compute(1 - c).memcpy(rs[1 - c].topw + r0, tw.data(), n * 4).wait();
        }
        sycl::queue *qs[2] = {&f.compute(0), &f.compute(1)};
        const float *part[2];
        bf16 *outp[2];
        k::PairSplitAdd ad[2];
        k::PairSplitSend send[2];
        k::MoeSplitPart parts[2];
        for (int c = 0; c < 2; ++c) {
          k::MoeRowsWire w = rw[c];
          w.split = true;
          w.shared_own_rows = true;
          w.routed = true;
          send[c] = {side[c], &sp[c], seq};
          parts[c] = {0, M, &send[c]};
          w.parts = std::span<const k::MoeSplitPart>(&parts[c], 1);
          k::moe_rows(f.compute(c), s[c], M, x[c], d[c].w, rs[c], &w, call & 1, orow[c]);
          part[c] = rs[c].part;
          outp[c] = orow[c];
          ad[c] = k::PairSplitAdd{rs[c].sy, rs[c].sg};
        }
        k::pair_split_finish(qs, side, M, H, part, outp, sp, seq, ad, k::SplitRows::owner);
        for (int c = 0; c < 2; ++c) {
          f.compute(c).wait_and_throw();
          sideq[c].wait_and_throw();
        }
        for (int c = 0; c < 2; ++c) {
          const auto got = read16(f.compute(c), orow[c], a.size());
          routed_ok &= std::equal(got.begin() + static_cast<std::ptrdiff_t>(lo[c]) * H, got.begin() + static_cast<std::ptrdiff_t>(hi[c]) * H,
                                  a.begin() + static_cast<std::ptrdiff_t>(lo[c]) * H);
        }
      }
    }
    std::snprintf(what, sizeof what, "%s rows %d: W4A16 routed by owner (moe_rows_route on each card's own rows, ids / topw shared, MoeRowsWire::routed, owner sums) == the mailbox combine on each card's own rows, 2 calls", tag, M);
    expect(routed_ok, what);
    uint32_t e2 = 0;
    for (int c = 0; c < 2; ++c) {
      uint32_t e = 0;
      f.compute(c).memcpy(&e, d[c].wire.error, 4).wait();
      e2 |= e;
    }
    std::snprintf(what, sizeof what, "%s rows %d: split two-card sum (pair_split_rows + shared term) == the mailbox combine on both cards, 5 calls (compute queue, send overlapped on a side queue, side queue, send + deferred wait), no timeout", tag, M);
    expect(split_ok && e2 == 0, what);
    for (int c = 0; c < 2; ++c) rs[c].part = nullptr;
  }

  // W4A8 (a8). (1) The quantiser == a CPU reference, bit for bit. (2) The output within
  // int8 rounding of the W4A16 output. (3) Both cards, run to run and calls of any size bit-identical.
  // (4) On x whose groups quantise losslessly (integers, absmax 127 x 2^e), h == the W4A16 path's h
  // bit for bit (int32 sums are exact, so only the activation rounding separates the two paths).
  {
    const int I = s[0].inter_local(), G = H / 128;
    const auto q8 = run_rows(0, 0, 0, true);
    std::vector<int8_t> xq(static_cast<size_t>(M) * H);
    std::vector<float> xs(static_cast<size_t>(M) * G);
    f.compute(0).memcpy(xq.data(), rs[0].xq, xq.size()).wait();
    f.compute(0).memcpy(xs.data(), rs[0].xs, xs.size() * 4).wait();
    size_t qbad = 0;
    // (rot): the device quantises bf16(H_128 x), the routed experts' input
    std::vector<float> xqin(xv);
    if (s[0].rot)
      for (int r = 0; r < M; ++r)
        for (int g = 0; g < G; ++g) {
          float *p = xqin.data() + static_cast<size_t>(r) * H + g * 128;
          for (int hh = 1; hh < 128; hh <<= 1)
            for (int i = 0; i < 128; i += hh << 1)
              for (int j = i; j < i + hh; ++j) {
                const float u = p[j], w = p[j + hh];
                p[j] = u + w, p[j + hh] = u - w;
              }
          for (int i = 0; i < 128; ++i) p[i] = k::bf16_value(k::bf16_bits(p[i] * 0.08838834764831845f));
        }
    for (int r = 0; r < M; ++r)
      for (int g = 0; g < G; ++g) {
        float amax = 0.f;
        for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(xqin[static_cast<size_t>(r) * H + g * 128 + i]));
        // IEEE quotients via double (exact after rounding to float: 53 >= 2 x 24 + 2); a float division
        // by a constant may be compiled as a reciprocal multiply under the host fp model
        const float sv = amax > 0.f ? static_cast<float>(static_cast<double>(amax) / 127.0) : 0.f;
        const float inv = amax > 0.f ? static_cast<float>(127.0 / static_cast<double>(amax)) : 0.f;
        qbad += xs[static_cast<size_t>(r) * G + g] != sv;
        for (int i = 0; i < 128; ++i) {
          const size_t at = static_cast<size_t>(r) * H + g * 128 + i;
          const float t = std::clamp(std::nearbyint(xqin[at] * inv), -127.f, 127.f);
          qbad += xq[at] != static_cast<int8_t>(t);
        }
      }
    double se = 0, sr = 0;
    for (size_t i = 0; i < q8.size(); ++i) {
      const double dv = k::bf16_value(q8[i]) - k::bf16_value(a[i]);
      se += dv * dv;
      sr += static_cast<double>(k::bf16_value(a[i])) * k::bf16_value(a[i]);
    }
    const double rel = std::sqrt(se / std::max(sr, 1e-30));
    bool same8 = true;
    if (C > 1) same8 = read16(f.compute(1), orow[1], q8.size()) == q8;
    const auto again8 = run_rows(1, 0, 0, true);
    bool split8 = true;
    for (int cut : {M / 4, 4 * ((M + 7) / 8)}) {
      if (cut <= 0 || cut >= M) continue;
      run_rows(0, cut, 0, true);
      split8 &= run_rows(1, M - cut, cut, true) == q8;
    }
    // lossless x: per (row, group) integers in [-127, 127] with one at +-127, times 2^e
    std::vector<float> xl(static_cast<size_t>(M + 4) * H, 0.f);
    std::uniform_int_distribution<int> qi(-127, 127), ei(-9, -5);
    for (int r = 0; r < M; ++r)
      for (int g = 0; g < G; ++g) {
        const float sc = std::ldexp(1.f, ei(rng));
        for (int i = 0; i < 128; ++i) xl[static_cast<size_t>(r) * H + g * 128 + i] = static_cast<float>(i == 0 ? (qi(rng) < 0 ? -127 : 127) : qi(rng)) * sc;
      }
    const auto xlb = bits_of(xl);
    for (int c = 0; c < C; ++c) f.compute(c).memcpy(x[c], xlb.data(), xlb.size() * 2).wait();
    auto h_by_assign = [&]() {  // card 0's h per (row, k) through the slot map (list order is by atomics)
      std::vector<int32_t> sl(static_cast<size_t>(M) * K);
      std::vector<uint16_t> hv(static_cast<size_t>(M) * K * I), out(hv.size());
      f.compute(0).memcpy(sl.data(), rs[0].slot, sl.size() * 4).wait();
      f.compute(0).memcpy(hv.data(), rs[0].h, hv.size() * 2).wait();
      for (size_t a_ = 0; a_ < sl.size(); ++a_)
        std::copy_n(hv.begin() + static_cast<size_t>(sl[a_]) * I, I, out.begin() + a_ * I);
      return out;
    };
    run_rows(0, 0, 0, false);
    const auto h16 = h_by_assign();
    run_rows(1, 0, 0, true);
    const auto h8 = h_by_assign();
    for (int c = 0; c < C; ++c) f.compute(c).memcpy(x[c], xb.data(), xb.size() * 2).wait();
    std::snprintf(what, sizeof what, "%s rows %d, W4A8: the int8 quantiser == the CPU reference (%zu of %zu differ)", tag, M, qbad, xq.size() + xs.size());
    expect(qbad == 0, what);
    std::snprintf(what, sizeof what, "%s rows %d, W4A8: out vs W4A16 relative rms %.2e (int8 rounding: < 2e-2)", tag, M, rel);
    expect(rel < 2e-2, what);
    std::snprintf(what, sizeof what, "%s rows %d, W4A8: both cards, run to run and calls split at M / 4 and M / 2 bit-identical", tag, M);
    expect(same8 && again8 == q8 && (M < 8 || split8), what);
    if (!s[0].rot) {  // rot: the quantiser sees bf16(H x), which no choice of bf16 x makes lossless
      std::snprintf(what, sizeof what, "%s rows %d, W4A8 on losslessly quantised x: h == the W4A16 h bit for bit", tag, M);
      expect(h8 == h16, what);
    }
  }
  for (int c = 0; c < C; ++c) {
    for (void *p : mem[c]) f.release(p);
    free_card(f, d[c]);
  }
}

}  // namespace

// ---- W8: int8-row experts (MoeWFmt::w8r1, W8A16) -----------------------------------------------------------------------
// The model's router, shared expert and routing with int8-row routed experts: per distinct expert random codes in
// [-127, 127] and fp32 row scales, the whole blob of pack.hpp moe_w8_pack, the reference experts dequantised (w = q x s).
// exact: the row scales are powers of two (2^-9 .. 2^-11), so with integer x every gate / up sum is exact in fp32.
Model make_model_w8(int H, int I, int SI, int E, int K, int distinct, uint32_t seed, bool exact) {
  Model m = make_model(H, I, SI, E, K, distinct, seed);
  m.s.wfmt = k::MoeWFmt::w8r1;
  m.lay = k::moe_tp_layout(H, I, 1, &m.stride, k::MoeWFmt::w8r1);  // the whole expert
  std::mt19937 rng(seed * 31u + 5u);
  std::uniform_int_distribution<int> uq(-127, 127), ue(9, 11);
  std::uniform_real_distribution<float> us(0.5f, 1.f);
  const float smax = 0.16f / 127.f;  // weights up to ~0.16, as the int4 synthetic experts
  m.w8.assign(static_cast<size_t>(distinct), W8Codes{});
  for (int i = 0; i < distinct; ++i) {
    W8Codes &w = m.w8[static_cast<size_t>(i)];
    w.gate.resize(static_cast<size_t>(I) * H), w.up.resize(w.gate.size()), w.down.resize(static_cast<size_t>(H) * I);
    for (auto *v : {&w.gate, &w.up, &w.down})
      for (auto &x : *v) x = static_cast<int8_t>(uq(rng));
    w.gs.resize(I), w.us.resize(I), w.ds.resize(H);
    for (auto *v : {&w.gs, &w.us, &w.ds})
      for (auto &x : *v) x = exact ? std::ldexp(1.f, -ue(rng)) : us(rng) * smax;
    Expert &e = m.ex[static_cast<size_t>(i)];
    e.blob.assign(m.stride, 0);
    k::moe_w8_pack(w.gate.data(), w.up.data(), w.gs.data(), w.us.data(), w.down.data(), w.ds.data(), H, I, e.blob.data());
    e.ref.gate.assign(static_cast<size_t>(H) * I, 0.f), e.ref.up.assign(e.ref.gate.size(), 0.f), e.ref.down.assign(static_cast<size_t>(I) * H, 0.f);
    for (int n = 0; n < I; ++n)
      for (int kk = 0; kk < H; ++kk) {
        e.ref.gate[static_cast<size_t>(kk) * I + n] = w.gate[static_cast<size_t>(n) * H + kk] * w.gs[n];
        e.ref.up[static_cast<size_t>(kk) * I + n] = w.up[static_cast<size_t>(n) * H + kk] * w.us[n];
      }
    for (int n = 0; n < H; ++n)
      for (int kk = 0; kk < I; ++kk) e.ref.down[static_cast<size_t>(kk) * H + n] = w.down[static_cast<size_t>(n) * I + kk] * w.ds[n];
  }
  for (int e = 0; e < E; ++e) m.ref.experts[e] = &m.ex[alias(m, e)].ref;
  return m;
}

// The W8 bit-exactness gates on one card (expert TP over 1 card: inter = the card's columns, so inter 256 is a TP2 card's
// slice of Qwen4's experts and inter 512 the whole expert):
//   exact data (exact model, integer x in [-8, 8]): every device h == bf16(bf16(g) x sigmoid(bf16(g)) x bf16(u)) of the
//     double sums g, u (exact in fp32 here), the sigmoid the device's own (moe_swiglu_rows), bit for bit;
//   any data: every routed (row, expert)'s h == dense_gemm int8 on the expert's [gate; up] at the same k split, then the
//     device swiglu; its down partial == dense_gemm int8 of the device's h row on its down matrix at the down split
//     (fp32 bits); the shapes 1-32 rows (row tiers, two- / four-block bodies), gate_up splits 1 / 4 / 8 (the decode
//     default at every shape) / 16, down 1 / 2;
//   prefill (moe_rows' W8 blocks): every list row's h == the decode's h at k split 1, its y == bf16(dense_gemm of that
//     h at down split 1), bit for bit; two calls the same bits.
void test_w8_exact(xenithium::Fabric &f, const Model &m0, const char *tag, bool exact) {
  Model m = m0;
  m.s.tp = true;
  Card d = make_card(f, 0, m, 1);
  k::MoeShape s = m.s;
  s.cards = 1, s.card = 0;
  auto &q = *d.q;
  const int H = s.hidden, I = s.inter, K = s.topk, HW = std::max(I, s.shared_inter);
  // each distinct expert as dense int8 matrices: [gate; up] [2I][H] and down [H][I]
  std::vector<k::DenseWeights> gu(m.w8.size()), dn(m.w8.size());
  for (size_t i = 0; i < m.w8.size(); ++i) {
    const W8Codes &w = m.w8[i];
    std::vector<int8_t> cat(w.gate), pg(static_cast<size_t>(2) * I * H), pd(w.down.size());
    cat.insert(cat.end(), w.up.begin(), w.up.end());
    std::vector<float> sc(w.gs);
    sc.insert(sc.end(), w.us.begin(), w.us.end());
    k::pack_dense_i8(cat.data(), 2 * I, H, pg.data());
    k::pack_dense_i8(w.down.data(), H, I, pd.data());
    gu[i] = k::DenseWeights{up(f, 0, pg, d.mem), up(f, 0, sc, d.mem), k::DenseKind::i8, 2 * I, H};
    dn[i] = k::DenseWeights{up(f, 0, pd, d.mem), up(f, 0, w.ds, d.mem), k::DenseKind::i8, H, I};
  }
  auto dev = [&](size_t bytes) {
    void *p = f.alloc(0, std::max<size_t>(bytes, 64));
    d.mem.push_back(p);
    return p;
  };
  constexpr int kR = k::kStepRows32;
  float *g_all = static_cast<float *>(dev(static_cast<size_t>(kR) * 2 * I * 4));
  float *y_one = static_cast<float *>(dev(static_cast<size_t>(kR) * H * 4));
  bf16 *h_ref = static_cast<bf16 *>(dev(static_cast<size_t>(kR) * I * 2));
  bf16 *h_rows = static_cast<bf16 *>(dev(static_cast<size_t>(kR) * I * 2));
  // x rows: integers in [-8, 8] (exact) or N(0, 1)
  std::vector<float> xv = make_x(H, 4000u + static_cast<uint32_t>(I));
  if (exact) {
    std::mt19937 rng(77u);
    std::uniform_int_distribution<int> ux(-8, 8);
    for (auto &v : xv) v = static_cast<float>(ux(rng));
  }
  const auto xb = bits_of(xv);
  q.memcpy(d.x, xb.data(), xb.size() * 2).wait();
  // the dense_gemm h of distinct expert i for x rows [0, kR) at gate_up split ks: [kR][I] bf16 bits
  auto ref_h = [&](size_t i, int ks) {
    k::dense_gemm(q, kR, d.x, gu[i], g_all, ks);
    q.wait_and_throw();
    // g_all [kR][2I]: gate then up per row -> per row swiglu
    for (int r = 0; r < kR; ++r) k::moe_swiglu_rows(q, static_cast<size_t>(I), g_all + static_cast<size_t>(r) * 2 * I, g_all + static_cast<size_t>(r) * 2 * I + I, h_ref + static_cast<size_t>(r) * I);
    return read16(q, h_ref, static_cast<size_t>(kR) * I);
  };
  // the exact data's h: the double sums (exact in fp32), the device sigmoid
  auto exact_h = [&](size_t i) {
    const W8Codes &w = m.w8[i];
    std::vector<float> g(static_cast<size_t>(kR) * 2 * I);
    for (int r = 0; r < kR; ++r)
      for (int n = 0; n < I; ++n) {
        double a = 0, b = 0;
        for (int kk = 0; kk < H; ++kk) {
          a += static_cast<double>(xv[static_cast<size_t>(r) * H + kk]) * w.gate[static_cast<size_t>(n) * H + kk];
          b += static_cast<double>(xv[static_cast<size_t>(r) * H + kk]) * w.up[static_cast<size_t>(n) * H + kk];
        }
        g[static_cast<size_t>(r) * 2 * I + n] = static_cast<float>(a * w.gs[n]);
        g[static_cast<size_t>(r) * 2 * I + I + n] = static_cast<float>(b * w.us[n]);
      }
    q.memcpy(g_all, g.data(), g.size() * 4).wait();
    for (int r = 0; r < kR; ++r) k::moe_swiglu_rows(q, static_cast<size_t>(I), g_all + static_cast<size_t>(r) * 2 * I, g_all + static_cast<size_t>(r) * 2 * I + I, h_ref + static_cast<size_t>(r) * I);
    return read16(q, h_ref, static_cast<size_t>(kR) * I);
  };
  std::vector<std::vector<uint16_t>> hx(m.w8.size());
  if (exact)
    for (size_t i = 0; i < m.w8.size(); ++i) hx[i] = exact_h(i);
  for (int rows : {1, 2, 3, 5, 8, 12, 16, 17, 32})
    for (int ks : {1, 4, 8, 16})
      for (int dks : {1, 2}) {
        k::moe_decode(q, s, rows, d.x, d.w, d.sc, nullptr, 0, d.out, ks, dks);
        q.wait_and_throw();
        k::MoeRoute rt;
        q.memcpy(&rt, d.sc.route, sizeof rt).wait();
        const int M = k::row_shape(rows);
        const auto hb = read16(q, d.sc.h, k::moe_h_elems(s));
        std::vector<float> part(k::moe_partial_elems(s));
        q.memcpy(part.data(), d.sc.partial, part.size() * 4).wait();
        std::vector<std::vector<uint16_t>> hr(m.w8.size());
        size_t pairs = 0, h_off = 0, hx_off = 0, y_off = 0;
        for (int u = 0; u < rt.count; ++u) {
          const size_t i = static_cast<size_t>(alias(m, rt.expert[u]));
          if (hr[i].empty()) hr[i] = ref_h(i, ks);
          // the slot's device h rows (its routed rows) through dense_gemm on its down matrix
          q.memset(h_rows, 0, static_cast<size_t>(kR) * I * 2);
          for (int r = 0; r < rows; ++r)
            if ((rt.mask[u] >> r) & 1u) q.memcpy(h_rows + static_cast<size_t>(r) * I, d.sc.h + (static_cast<size_t>(u) * M + r) * HW, static_cast<size_t>(I) * 2);
          q.wait();
          k::dense_gemm(q, rows, h_rows, dn[i], y_one, dks);
          std::vector<float> y(static_cast<size_t>(rows) * H);
          q.memcpy(y.data(), y_one, y.size() * 4).wait();
          for (int r = 0; r < rows; ++r) {
            if (!((rt.mask[u] >> r) & 1u)) continue;
            ++pairs;
            const size_t at = (static_cast<size_t>(u) * M + r) * HW;
            for (int n = 0; n < I; ++n) {
              h_off += hb[at + n] != hr[i][static_cast<size_t>(r) * I + n];
              if (exact) hx_off += hb[at + n] != hx[i][static_cast<size_t>(r) * I + n];
            }
            y_off += std::memcmp(&part[(static_cast<size_t>(u) * M + r) * H], &y[static_cast<size_t>(r) * H], static_cast<size_t>(H) * 4) != 0;
          }
        }
        char what[240];
        std::snprintf(what, sizeof what, "%s W8 rows %d ks %d/%d: routed h == dense_gemm int8 + the device swiglu (%zu (row, expert) pairs, %zu h differ)", tag, rows, ks,
                      dks, pairs, h_off);
        expect(pairs > 0 && h_off == 0, what);
        std::snprintf(what, sizeof what, "%s W8 rows %d ks %d/%d: down partials == dense_gemm int8 of the device h (%zu rows differ)", tag, rows, ks, dks, y_off);
        expect(y_off == 0, what);
        if (exact) {
          std::snprintf(what, sizeof what, "%s W8 rows %d ks %d/%d: exact data: h == the exact sums' swiglu, bit for bit (%zu differ)", tag, rows, ks, dks, hx_off);
          expect(hx_off == 0, what);
        }
      }
  // prefill: moe_rows' W8 blocks on M rows against the decode's numerics at k split 1
  for (int M : {1, 37, 300}) {
    std::vector<void *> mem;
    k::MoeRowsScratch rs = rows_scratch(f, 0, s, M, m.router_n, mem);
    rows_blocks(f, 0, s, M, m.router_n, mem, rs);
    std::vector<float> xm(static_cast<size_t>(M) * H);
    std::mt19937 rng(9000u + M);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto &v : xm) v = k::bf16_value(k::bf16_bits(nd(rng)));
    const auto xmb = bits_of(xm);
    bf16 *xd = static_cast<bf16 *>(f.alloc(0, xmb.size() * 2)), *od = static_cast<bf16 *>(f.alloc(0, xmb.size() * 2));
    mem.push_back(xd), mem.push_back(od);
    q.memcpy(xd, xmb.data(), xmb.size() * 2).wait();
    k::moe_rows(q, s, M, xd, d.w, rs, nullptr, 0, od);
    q.wait_and_throw();
    const auto o1 = read16(q, od, xmb.size());
    const auto hp = read16(q, rs.h, static_cast<size_t>(M) * K * I), yp = read16(q, rs.y, static_cast<size_t>(M) * K * H);
    std::vector<int32_t> ids(static_cast<size_t>(M) * K), slot(ids.size());
    q.memcpy(ids.data(), rs.ids, ids.size() * 4).wait();
    q.memcpy(slot.data(), rs.slot, slot.size() * 4).wait();
    // A second call: the same output bits. Its list order may differ: group() numbers an expert's rows by work-group
    // atomics (moe_rows.cpp, group), so a list position can hold another (row, expert) than in the first call; each
    // assignment's h and y must not differ (compared through each call's own slot[]). Everything below checks the FIRST
    // call's h / y through the first call's slot[] only (W1, 5 Dec: the y reference was read from rs.h after this second
    // call, so a reordered expert compared one row's y with another row's h: 26-1,932 rows "wrong" at 37 / 300 rows).
    k::moe_rows(q, s, M, xd, d.w, rs, nullptr, 1, od);
    bool again = read16(q, od, xmb.size()) == o1;
    {
      std::vector<int32_t> slot2(slot.size());
      q.memcpy(slot2.data(), rs.slot, slot2.size() * 4).wait();
      const auto hp2 = read16(q, rs.h, hp.size()), yp2 = read16(q, rs.y, yp.size());
      for (size_t a = 0; a < slot.size(); ++a) {
        const size_t p1 = static_cast<size_t>(slot[a]), p2 = static_cast<size_t>(slot2[a]);
        if (p1 >= slot.size() || p2 >= slot.size()) {  // a list position out of range: a fail, not a read past the copies
          again = false;
          continue;
        }
        again &= std::equal(hp.begin() + static_cast<std::ptrdiff_t>(p1 * I), hp.begin() + static_cast<std::ptrdiff_t>((p1 + 1) * I),
                            hp2.begin() + static_cast<std::ptrdiff_t>(p2 * I));
        again &= std::equal(yp.begin() + static_cast<std::ptrdiff_t>(p1 * H), yp.begin() + static_cast<std::ptrdiff_t>((p1 + 1) * H),
                            yp2.begin() + static_cast<std::ptrdiff_t>(p2 * H));
      }
    }
    size_t h_off = 0, y_off = 0, n = 0;
    for (int r0 = 0; r0 < M; r0 += kR) {  // rows in 32-row slices through the dense reference
      const int rr = std::min(kR, M - r0);
      std::vector<uint16_t> slice(static_cast<size_t>(kR) * H, 0);
      std::copy(xmb.begin() + static_cast<std::ptrdiff_t>(r0) * H, xmb.begin() + static_cast<std::ptrdiff_t>(r0 + rr) * H, slice.begin());
      q.memcpy(d.x, slice.data(), slice.size() * 2).wait();
      for (size_t i = 0; i < m.w8.size(); ++i) {
        std::vector<uint16_t> h1;  // dense h of expert i at split 1 for these rows (made when a row needs it)
        for (int r = 0; r < rr; ++r)
          for (int j = 0; j < K; ++j) {
            const size_t a = static_cast<size_t>(r0 + r) * K + j;
            if (static_cast<size_t>(alias(m, ids[a])) != i) continue;
            if (h1.empty()) h1 = ref_h(i, 1);
            const size_t p = static_cast<size_t>(slot[a]);
            if (p >= slot.size()) continue;  // out of range: n stays short of M x K, the check fails
            ++n;
            h_off += std::memcmp(&hp[p * I], &h1[static_cast<size_t>(r) * I], static_cast<size_t>(I) * 2) != 0;
            // y: the prefill's own h row (the first call's, at its position p) through dense_gemm at down split 1, rounded
            // to bf16
            q.memcpy(h_rows, &hp[p * I], static_cast<size_t>(I) * 2).wait();
            k::dense_gemm(q, 1, h_rows, dn[i], y_one, 1);
            std::vector<float> y(static_cast<size_t>(H));
            q.memcpy(y.data(), y_one, y.size() * 4).wait();
            for (int c = 0; c < H; ++c) y_off += k::bf16_bits(y[static_cast<size_t>(c)]) != yp[p * H + c] ? 1 : 0;
          }
      }
    }
    char what[240];
    std::snprintf(what, sizeof what, "%s W8 prefill %d rows: list h == the decode numerics' h at k split 1 (%zu assignments, %zu differ), a rerun identical (out; h, y per assignment)", tag, M, n, h_off);
    expect(n == static_cast<size_t>(M) * K && h_off == 0 && again, what);
    std::snprintf(what, sizeof what, "%s W8 prefill %d rows: y == bf16(dense_gemm int8 of its h at split 1) (%zu values differ)", tag, M, y_off);
    expect(y_off == 0, what);
    for (void *p : mem) f.release(p);
  }
  // refusals
  bool refused = false;
  try {
    k::MoeShape bad = s;
    bad.a8 = true;
    k::moe_decode(q, bad, 4, d.x, d.w, d.sc, nullptr, 0, d.out);
  } catch (const std::invalid_argument &) {
    refused = true;
  }
  expect(refused, std::string(tag) + " W8: moe_decode refuses a8 with int8 experts");
  free_card(f, d);
}

// W8 row-count invariance of the whole layer (c232 ROWS-FIX.md): a row's output bits must not depend on how many rows share
// its step. Each of kInputs 32-row inputs runs as one 32-row step, as 16-, 8-, 4-, 2- and 1-row steps (the decode's MC = 1
// / 2 bodies, the 4-row shape, the row tiers of the 8- / 16- / 32-row shapes), at the default k splits; every row of the
// 1- and 2-row steps must equal the same row in the 4- and 8-row steps, and the 1-row steps the 16- and 32-row steps',
// bit for bit. The one-row bodies' swiglu product order ((g sigmoid(g)) u against (g u) sigmoid(g) elsewhere) moved a
// bf16 h about once in 10^5: 512 rows x 8 experts x 256+ columns of h see it with high probability, where W1's shape
// checks (a few inputs) did not. cards 1: the TP2 slice model on one card (inter 256 = one card's columns of the TP2
// layout); cards 2: TP2 over the fabric's two cards, on the fp32 and on the bf16 combine wire (the served decode's), every
// card bit-identical, no mailbox timeout.
void test_w8_rows(xenithium::Fabric &f, const Model &m0, const char *tag, int C) {
  Model m = m0;
  m.s.tp = true;
  constexpr int kInputs = 16, kRows = k::kStepRows32;
  const int H = m.s.hidden, rows_all = kInputs * kRows;
  std::vector<Card> d;
  std::vector<k::MoeShape> s(static_cast<size_t>(C), m.s);
  for (int c = 0; c < C; ++c) {
    d.push_back(make_card(f, c, m, C));
    s[c].cards = C;
    s[c].card = c;
    if (C > 1) {
      d[c].wire.inbox = static_cast<uint32_t *>(f.alloc_mailbox(c, k::moe_wire_words(s[c]) * 4));
      d[c].wire.error = static_cast<uint32_t *>(f.alloc(c, 4096));
    }
  }
  if (C > 1)
    for (int c = 0; c < C; ++c) {
      d[c].wire.peer_inbox = d[1 - c].wire.inbox;
      k::moe_wire_init(f.compute(c), s[c], d[c].wire.inbox).wait();
      f.compute(c).memset(d[c].wire.error, 0, 4).wait();
    }
  // every input's rows on every card (+ a step of slack: no launch reads past its rows, but a stray read stays in bounds)
  std::vector<float> xv;
  for (int i = 0; i < kInputs; ++i) {
    const auto x = make_x(H, 6100u + static_cast<uint32_t>(i));
    xv.insert(xv.end(), x.begin(), x.end());
  }
  const auto xb = bits_of(xv);
  constexpr int kSizes[] = {32, 16, 8, 4, 2, 1};  // step rows; outputs [size][input row][H]
  constexpr int kNs = static_cast<int>(sizeof kSizes / sizeof kSizes[0]);
  std::vector<bf16 *> dx(static_cast<size_t>(C)), dout(static_cast<size_t>(C));
  for (int c = 0; c < C; ++c) {
    dx[c] = static_cast<bf16 *>(f.alloc(c, (static_cast<size_t>(rows_all) + kRows) * H * 2));
    f.compute(c).memcpy(dx[c], xb.data(), xb.size() * 2).wait();
    dout[c] = static_cast<bf16 *>(f.alloc(c, static_cast<size_t>(kNs) * rows_all * H * 2));
  }
  auto run = [&](bool wire16, int parity0) {
    int parity = parity0;
    for (int c = 0; c < C; ++c) d[c].wire.bf16 = wire16;
    for (int si = 0; si < kNs; ++si)
      for (int r0 = 0; r0 < rows_all; r0 += kSizes[si], ++parity)
        for (int c = 0; c < C; ++c)
          k::moe_decode(f.compute(c), s[c], kSizes[si], dx[c] + static_cast<size_t>(r0) * H, d[c].w, d[c].sc, C > 1 ? &d[c].wire : nullptr, parity,
                        dout[c] + (static_cast<size_t>(si) * rows_all + r0) * H);
    for (int c = 0; c < C; ++c) f.compute(c).wait_and_throw();
    std::vector<std::vector<uint16_t>> out(static_cast<size_t>(C));
    for (int c = 0; c < C; ++c) out[c] = read16(f.compute(c), dout[c], static_cast<size_t>(kNs) * rows_all * H);
    return out;
  };
  auto rows_differ = [&](const std::vector<uint16_t> &o, int sa, int sb) {  // rows whose bits differ between two step sizes
    size_t n = 0;
    for (int r = 0; r < rows_all; ++r)
      n += !std::equal(o.begin() + (static_cast<std::ptrdiff_t>(sa) * rows_all + r) * H, o.begin() + (static_cast<std::ptrdiff_t>(sa) * rows_all + r + 1) * H,
                       o.begin() + (static_cast<std::ptrdiff_t>(sb) * rows_all + r) * H);
    return n;
  };
  auto check = [&](bool wire16, int parity0) {
    const auto out = run(wire16, parity0);
    const std::string who = std::string(tag) + (C > 1 ? std::string(" two cards, ") + (wire16 ? "bf16" : "fp32") + " combine wire" : " one card") +
                            ": W8 rows, " + std::to_string(rows_all) + " rows: ";
    constexpr int k32 = 0, k16 = 1, k8 = 2, k4 = 3, k2 = 4, k1 = 5;  // kSizes' indices
    struct Pair {
      int a, b;
      const char *what;
    };
    const Pair pairs[] = {{k1, k4, "1-row steps == the same rows in 4-row steps"},
                          {k2, k4, "2-row steps == the same rows in 4-row steps"},
                          {k1, k8, "1-row steps == the same rows in 8-row steps"},
                          {k2, k8, "2-row steps == the same rows in 8-row steps"},
                          {k1, k16, "1-row steps == the same rows in 16-row steps"},
                          {k1, k32, "1-row steps == the same rows in a 32-row step"}};
    for (const Pair &p : pairs) {
      const size_t n = rows_differ(out[0], p.a, p.b);
      char what[260];
      std::snprintf(what, sizeof what, "%s%s, bit for bit (%zu rows differ)", who.c_str(), p.what, n);
      expect(n == 0, what);
    }
    if (C > 1) {
      bool same = true, clean = true;
      for (int c = 1; c < C; ++c) same &= out[c] == out[0];
      for (int c = 0; c < C; ++c) {
        uint32_t err = 0;
        f.compute(c).memcpy(&err, d[c].wire.error, 4).wait();
        clean &= err == 0;
        std::vector<uint32_t> box(k::moe_wire_words(s[c]));
        f.compute(c).memcpy(box.data(), d[c].wire.inbox, box.size() * 4).wait();
        for (uint32_t v : box) clean &= v == k::kMoeMailEmpty;
      }
      expect(same && clean, who + "every card bit-identical at every step size, no mailbox timeout, inboxes empty after");
    }
  };
  check(false, 0);
  if (C > 1) check(true, 0);  // the served decode's wire
  for (int c = 0; c < C; ++c) {
    f.release(dx[c]);
    f.release(dout[c]);
    if (C > 1) {
      f.release(d[c].wire.inbox);
      f.release(d[c].wire.error);
    }
    free_card(f, d[c]);
  }
}

// The int8-row expert sections (W8A16, MoeWFmt::w8r1): inter 256 on one card = a TP2 card's slice of Qwen4's experts.
void test_w8_all(xenithium::Fabric &f, bool two) {
  const Model w8x = make_model_w8(2048, 256, 512, 256, 8, 6, 23u, true);
  test_w8_exact(f, w8x, "qwen4 TP2 slice, exact data", true);
  const Model w8h = make_model_w8(2048, 256, 512, 256, 8, 6, 29u, false);
  test_w8_exact(f, w8h, "qwen4 TP2 slice", false);
  const Model w8 = make_model_w8(2048, 512, 512, 256, 8, 12, 31u, false);
  test_w8_exact(f, w8, "qwen4 whole experts", false);
  Model tp = w8;
  tp.s.tp = true;
  test_one(f, tp, "qwen4 dims, W8, TP");  // the reference bounds and the row-shape invariances
  if (two) test_cards(f, tp, "qwen4 dims, W8, TP");
  // a row's bits whatever its step's rows: 1- / 2-row steps against 4- / 8- / 16- / 32-row ones, many inputs (ROWS-FIX.md)
  test_w8_rows(f, w8h, "qwen4 TP2 slice", 1);
  if (two && f.size() == 2) test_w8_rows(f, w8, "qwen4 dims, W8, TP2", 2);
}

// Peer-vs-host bit-exact gate for MoE decode and prefill (XEN_P2P_MODE=peer vs host), TP2 and TP4 shapes,
// SYCL graphs OFF and ON: compares moe_decode (mailbox + TP4 owner-copy lowered to 4 rows in host mode) and
// moe_rows (mailbox + split with PairSplitAdd) bit for bit across all cards.
void test_moe_peer_vs_host(const xenithium::l0::Loader &loader, const Model &m0, int C, const char *tag) {
  namespace sx = sycl::ext::oneapi::experimental;
  Model m = m0;
  m.s.tp = true;
  m.s.down_bf16 = true;
  const int H = m.s.hidden, M = 64;
  std::vector<size_t> ranks;
  for (int c = 0; c < C; ++c) ranks.push_back(static_cast<size_t>(c));
  xenithium::Fabric fp(loader, ranks, false, xenithium::util::P2pMode::Peer);
  xenithium::Fabric fh(loader, ranks, false, xenithium::util::P2pMode::Host);

  struct Env {
    xenithium::Fabric &f;
    int C = 0, H = 0, M = 0;
    std::vector<Card> d;
    std::vector<k::MoeShape> s;
    std::vector<k::MoeRowsScratch> rs;
    std::vector<k::MoeRowsWire> rw;
    k::PairSplit sp[k::kWireCardsMax];
    k::SplitHost sp_host;
    k::OwnerMail own_mail;
    k::OwnerFlags own_fl[k::kWireCardsMax];
    float *own_recv[k::kWireCardsMax] = {};
    bf16 *own_stage[k::kWireCardsMax] = {};
    std::vector<bf16 *> x_dec, x_pf, out_pf;
    std::vector<void *> mem;

    void *alloc_dev(int c, size_t bytes, bool zero = false) {
      bytes = std::max<size_t>(bytes, 4096);
      void *p = f.alloc(static_cast<size_t>(c), bytes);
      if (zero) f.compute(static_cast<size_t>(c)).memset(p, 0, bytes).wait();
      mem.push_back(p);
      return p;
    }
    void *alloc_host_z(size_t bytes) {
      bytes = std::max<size_t>(bytes, 4096);
      void *p = f.alloc_host(bytes);
      std::memset(p, 0, bytes);
      mem.push_back(p);
      return p;
    }

    Env(xenithium::Fabric &fab, const Model &m, int cards, int pf_rows)
        : f(fab), C(cards), H(m.s.hidden), M(pf_rows), s(static_cast<size_t>(cards), m.s), rs(static_cast<size_t>(cards)),
          rw(static_cast<size_t>(cards)), x_dec(static_cast<size_t>(cards)), x_pf(static_cast<size_t>(cards)), out_pf(static_cast<size_t>(cards)) {
      const bool staged = f.host_staged();
      uint32_t *sp_shared_flags = nullptr;
      if (staged) {
        sp_shared_flags = static_cast<uint32_t *>(alloc_host_z(k::kPairSplitHostFlagBytes));
        const size_t pb = k::pair_split_host_part_elems(M, H, C) * sizeof(float);
        for (int sl = 0; sl < k::SplitHost::kSlots; ++sl)
          for (int c = 0; c < C; ++c) sp_host.part[sl][c] = static_cast<float *>(alloc_host_z(pb));
        sp_host.share_bytes = static_cast<size_t>(M) * static_cast<size_t>(H) * 2 + 256;
        for (int sl = 0; sl < k::SplitHost::kSlots; ++sl) sp_host.share[sl] = alloc_host_z(sp_host.share_bytes);
      }
      for (int c = 0; c < C; ++c) {
        auto &q = f.compute(c);
        d.push_back(make_card(f, c, m, C));
        s[c].cards = C, s[c].card = c;
        d[c].sc.acc = static_cast<float *>(alloc_dev(c, static_cast<size_t>(k::kMoeRows) * H * 4, true));
        d[c].wire.inbox = static_cast<uint32_t *>(f.alloc_mailbox(c, k::moe_wire_words(s[c]) * 4));
        mem.push_back(d[c].wire.inbox);
        k::moe_wire_init(q, s[c], d[c].wire.inbox).wait();
        d[c].wire.error = static_cast<uint32_t *>(alloc_dev(c, 4096, true));
        d[c].wire.spin_backoff = f.spin_backoff();

        rs[c] = rows_scratch(f, c, s[c], M, m.router_n, mem);
        rs[c].part = static_cast<float *>(alloc_dev(c, static_cast<size_t>(M) * H * 4, true));
        rw[c].rows_max = M;
        rw[c].inbox = static_cast<uint32_t *>(f.alloc_mailbox(c, k::moe_rows_wire_words(s[c], M) * 4));
        mem.push_back(rw[c].inbox);
        k::moe_rows_wire_init(q, s[c], M, rw[c].inbox).wait();
        rw[c].error = d[c].wire.error;
        rw[c].spin_backoff = f.spin_backoff();

        sp[c].cards = C, sp[c].card = c, sp[c].rows_max = M, sp[c].n_max = H, sp[c].error = d[c].wire.error, sp[c].spin_backoff = f.spin_backoff();
        if (staged) {
          sp[c].flags = sp_shared_flags;
          sp[c].host = &sp_host;
        } else {
          sp[c].recv = static_cast<float *>(alloc_dev(c, k::pair_split_recv_elems(M, H, C) * 4, true));
          sp[c].flags = static_cast<uint32_t *>(f.alloc_mailbox(c, k::kPairSplitFlagBytes));
          mem.push_back(sp[c].flags);
          q.memset(sp[c].flags, 0, k::kPairSplitFlagBytes).wait();
        }
        auto *tab = static_cast<uint32_t *>(alloc_dev(c, k::kPairSplitSeqTabBytes));
        k::pair_split_seq_tab_init(q, tab).wait();
        sp[c].seq_tab = tab;

        x_dec[c] = static_cast<bf16 *>(alloc_dev(c, static_cast<size_t>(k::kMoeRows) * H * 2));
        x_pf[c] = static_cast<bf16 *>(alloc_dev(c, static_cast<size_t>(M + 4) * H * 2));
        out_pf[c] = static_cast<bf16 *>(alloc_dev(c, static_cast<size_t>(M + 4) * H * 2));
      }
      for (int c = 0; c < C; ++c) {
        if (C == 2) {
          d[c].wire.peer_inbox = d[1 - c].wire.inbox;
          rw[c].peer_inbox = rw[1 - c].inbox;
          if (!staged) sp[c].peer_recv = sp[1 - c].recv, sp[c].peer_flags = sp[1 - c].flags;
        } else {
          d[c].wire.quad.card = c;
          rw[c].quad.card = c;
          for (int o = 0; o < C; ++o) {
            d[c].wire.quad.inbox[o] = d[o].wire.inbox;
            rw[c].quad.inbox[o] = rw[o].inbox;
            if (!staged) sp[c].recv_of[o] = sp[o].recv, sp[c].flags_of[o] = sp[o].flags;
          }
        }
      }
      if (C == k::kWireCardsMax) {
        std::array<uint32_t *, k::kWireCardsMax> lines{};
        if (staged) {
          auto *sh = static_cast<uint32_t *>(alloc_host_z(k::kOwnerCopyLineBytes));
          for (int c = 0; c < C; ++c) lines[static_cast<size_t>(c)] = sh;
        } else {
          for (int c = 0; c < C; ++c) {
            lines[static_cast<size_t>(c)] = static_cast<uint32_t *>(f.alloc_mailbox(c, std::max<size_t>(k::kOwnerCopyLineBytes, 4096)));
            mem.push_back(lines[static_cast<size_t>(c)]);
            f.compute(c).memset(lines[static_cast<size_t>(c)], 0, 4096).wait();
          }
        }
        for (int c = 0; c < C; ++c) {
          auto &q = f.compute(c);
          own_mail.inbox[c] = static_cast<uint32_t *>(f.alloc_mailbox(c, k::owner_sum_words(H) * 4));
          mem.push_back(own_mail.inbox[c]);
          k::owner_mail_init(q, own_mail.inbox[c], k::owner_sum_words(H)).wait();
          own_fl[c].lines = lines;
          own_fl[c].count = static_cast<uint32_t *>(alloc_dev(c, k::kOwnerCopyCountBytes, true));
          own_fl[c].host_staged = staged;
          own_fl[c].spin_backoff = f.spin_backoff();
          own_fl[c].fused_wait = staged && f.host_tuning().flag_wait;
          const size_t rb = k::owner_sum_copy_elems(H) * sizeof(float);
          own_recv[c] = static_cast<float *>(f.alloc_stage(c, rb));
          mem.push_back(own_recv[c]);
          q.memset(own_recv[c], 0, rb).wait();
          if (!staged) own_stage[c] = static_cast<bf16 *>(alloc_dev(c, static_cast<size_t>(k::kMoeRows) * H * sizeof(bf16)));
        }
        for (int c = 0; c < C; ++c) {
          std::vector<void *> targets{d[c].out, out_pf[c]};
          if (own_recv[c]) targets.push_back(own_recv[c]);
          if (sp[c].recv) targets.push_back(sp[c].recv);
          f.ready_for_peer_copies(static_cast<size_t>(c), targets);
        }
      } else {
        for (int c = 0; c < C; ++c) {
          std::vector<void *> targets{out_pf[c]};
          if (sp[c].recv) targets.push_back(sp[c].recv);
          f.ready_for_peer_copies(static_cast<size_t>(c), targets);
        }
      }
    }
    ~Env() {
      for (int c = 0; c < C; ++c) f.compute(c).wait();
      for (Card &cd : d) free_card(f, cd);
      for (void *p : mem) f.release(p);
    }
    uint32_t take_err() {
      uint32_t any = 0;
      for (int c = 0; c < C; ++c) {
        uint32_t x = 0;
        f.compute(c).memcpy(&x, d[c].wire.error, 4).wait();
        f.compute(c).memset(d[c].wire.error, 0, 4).wait();
        any |= x;
      }
      return any;
    }
  };

  if (C == k::kWireCardsMax) m.s.rows_cap = k::kMoeRows;
  Env ep(fp, m, C, M), eh(fh, m, C, M);
  const auto xb_dec = bits_of(make_x(H, 6100u + static_cast<unsigned>(C), C == k::kWireCardsMax ? k::kMoeRows : k::kStepRows32));
  const auto xb_pf = bits_of(make_x(H, 6200u + static_cast<unsigned>(C), M + 4));
  for (Env *pe : {&ep, &eh})
    for (int c = 0; c < C; ++c) {
      pe->f.compute(c).memcpy(pe->x_dec[c], xb_dec.data(), xb_dec.size() * 2).wait();
      pe->f.compute(c).memcpy(pe->x_pf[c], xb_pf.data(), xb_pf.size() * 2).wait();
    }

  auto run_graph = [&](Env &e, int reps, auto &&body) {
    std::vector<sx::command_graph<sx::graph_state::modifiable>> g;
    for (int c = 0; c < C; ++c) g.emplace_back(e.f.compute(c).get_context(), e.f.compute(c).get_device());
    for (int c = 0; c < C; ++c) g[static_cast<size_t>(c)].begin_recording(e.f.compute(c));
    body(e);
    for (int c = 0; c < C; ++c) g[static_cast<size_t>(c)].end_recording();
    std::vector<sx::command_graph<sx::graph_state::executable>> ex;
    for (int c = 0; c < C; ++c) ex.push_back(g[static_cast<size_t>(c)].finalize());
    for (int rep = 0; rep < reps; ++rep) {
      for (int c = 0; c < C; ++c) e.f.compute(c).ext_oneapi_graph(ex[static_cast<size_t>(c)]);
      for (int c = 0; c < C; ++c) e.f.compute(c).wait_and_throw();
    }
  };

  auto err_tag = [](uint32_t erp, uint32_t erh) -> std::string {
    return std::string(erp ? " PEER_TIMEOUT" : "") + (erh ? " HOST_TIMEOUT" : "");
  };

  // 1. Decode moe_decode (TP2 pair / TP4 quad, fp32 and bf16): graphs OFF and ON
  int par = 0;
  for (const bool b16 : {false, true})
  for (const bool graph : {false, true})
    for (const int rows : {1, 4, 8, 16}) {
      const int p0 = par;
      par ^= 1;
      auto step = [&](Env &e) {
        for (int c = 0; c < C; ++c) {
          k::MoeWire w = e.d[c].wire;
          w.bf16 = b16;
          k::moe_decode(e.f.compute(c), e.s[c], rows, e.x_dec[c], e.d[c].w, e.d[c].sc, &w, p0, e.d[c].out);
        }
      };
      if (graph) {
        run_graph(ep, 2, step);
        run_graph(eh, 2, step);
      } else {
        for (Env *pe : {&ep, &eh}) {
          step(*pe);
          for (int c = 0; c < C; ++c) pe->f.compute(c).wait_and_throw();
        }
      }
      bool same = true;
      for (int c = 0; c < C; ++c) same &= read16(ep.f.compute(c), ep.d[c].out, static_cast<size_t>(rows) * H) == read16(eh.f.compute(c), eh.d[c].out, static_cast<size_t>(rows) * H);
      const uint32_t erp = ep.take_err(), erh = eh.take_err(), er = erp | erh;
      expect(same && er == 0, std::string(tag) + " peer-vs-host TP" + std::to_string(C) + " moe_decode (" + (b16 ? "bf16" : "fp32") +
                                  ") rows=" + std::to_string(rows) + " graph=" + (graph ? "on" : "off") + ": bit-identical" + err_tag(erp, erh));
    }

  // 2. Decode TP4 moe_decode owner+copy (fp32 and bf16; host mode lowers copy path to 4 rows): graphs OFF and ON, up to 128 rows
  if (C == k::kWireCardsMax) {
    for (const bool b16 : {false, true})
    for (const bool graph : {false, true})
      for (const int rows : {4, 12, 24, 32, 64, 96, 128}) {
        if (b16 && (rows == 12 || rows == 96)) continue;
        auto step = [&](Env &e) {
          for (int p = 0; p < 2; ++p)
            for (int c = 0; c < C; ++c) {
              k::MoeWire w = e.d[c].wire;
              w.bf16 = b16;
              w.owner = e.own_mail, w.owner.card = c;
              w.copy.flags = e.own_fl[c];
              for (int o = 0; o < C; ++o) w.copy.recv[static_cast<size_t>(o)] = e.own_recv[o];
              if (!e.f.host_staged() && b16) w.copy.stage = e.own_stage[c];
              if (e.f.host_staged()) {
                w.copy.min_rows = xenithium::util::owner_sum_copy_min_rows(true, e.f.host_tuning().small_mail);
                w.copy.batch_copy = e.f.host_tuning().batch_copy;
              }
              k::moe_decode(e.f.compute(c), e.s[c], rows, e.x_dec[c], e.d[c].w, e.d[c].sc, &w, p, e.d[c].out);
            }
        };
        if (graph) {
          run_graph(ep, 2, step);
          run_graph(eh, 2, step);
        } else {
          for (Env *pe : {&ep, &eh}) {
            step(*pe);
            for (int c = 0; c < C; ++c) pe->f.compute(c).wait_and_throw();
          }
        }
        bool same = true;
        for (int c = 0; c < C; ++c) {
          const k::RowRange own = k::owner_rows(c, rows);
          const auto gp = read16(ep.f.compute(c), ep.d[c].out + static_cast<size_t>(own.lo) * H, static_cast<size_t>(own.rows()) * H);
          const auto gh = read16(eh.f.compute(c), eh.d[c].out + static_cast<size_t>(own.lo) * H, static_cast<size_t>(own.rows()) * H);
          same &= gp == gh;
        }
        const uint32_t erp = ep.take_err(), erh = eh.take_err(), er = erp | erh;
        expect(same && er == 0, std::string(tag) + " peer-vs-host TP4 moe_decode owner+copy (" + (b16 ? "bf16" : "fp32") +
                                    ") rows=" + std::to_string(rows) + " graph=" + (graph ? "on" : "off") + ": bit-identical" + err_tag(erp, erh));
      }
  }

  // 3. Prefill moe_rows (mailbox + split with PairSplitAdd): graphs OFF and ON
  uint32_t seq = 0;
  for (const bool split_mode : {false, true})
    for (const bool graph : {false, true}) {
      const int p0 = par;
      par ^= 1;
      const uint32_t s1 = seq = k::pair_split_next_seq(seq);
      const uint32_t s2 = seq = k::pair_split_next_seq(seq);
      auto run_once = [&](Env &e, uint32_t sq) {
        if (!split_mode) {
          for (int c = 0; c < C; ++c) {
            k::MoeRowsWire w = e.rw[c];
            w.split = false;
            k::moe_rows(e.f.compute(c), e.s[c], M, e.x_pf[c], e.d[c].w, e.rs[c], &w, p0, e.out_pf[c]);
          }
        } else {
          sycl::queue *qs[k::kWireCardsMax];
          const float *parts[k::kWireCardsMax];
          bf16 *outs[k::kWireCardsMax];
          k::PairSplitAdd add[k::kWireCardsMax];
          for (int c = 0; c < C; ++c) {
            k::MoeRowsWire w = e.rw[c];
            w.split = true;
            k::moe_rows(e.f.compute(c), e.s[c], M, e.x_pf[c], e.d[c].w, e.rs[c], &w, p0, e.out_pf[c]);
            qs[c] = &e.f.compute(c), parts[c] = e.rs[c].part, outs[c] = e.out_pf[c];
            add[c] = k::PairSplitAdd{e.rs[c].sy, e.rs[c].sg};
          }
          k::pair_split_rows(qs, M, H, parts, outs, e.sp, sq, add);
        }
      };
      if (graph) {
        auto rec = [&](Env &e) {
          run_once(e, s1);
          if (split_mode) run_once(e, s2);
        };
        run_graph(ep, 2, rec);
        run_graph(eh, 2, rec);
      } else {
        for (Env *pe : {&ep, &eh}) {
          run_once(*pe, s1);
          for (int c = 0; c < C; ++c) pe->f.compute(c).wait_and_throw();
        }
      }
      bool same = true;
      for (int c = 0; c < C; ++c) same &= read16(ep.f.compute(c), ep.out_pf[c], static_cast<size_t>(M) * H) == read16(eh.f.compute(c), eh.out_pf[c], static_cast<size_t>(M) * H);
      const uint32_t erp = ep.take_err(), erh = eh.take_err(), er = erp | erh;
      expect(same && er == 0, std::string(tag) + " peer-vs-host TP" + std::to_string(C) + " moe_rows (" +
                                  (split_mode ? "split+add" : "mailbox") + ", M=" + std::to_string(M) + ", graph=" + (graph ? "on" : "off") +
                                  "): bit-identical" + err_tag(erp, erh));
    }
}

// The block gate_up at 512 columns per card: the split kernel (gate and up tiles on separate threads, the default) and
// the pair kernel (MoeRowsScratch:gu_pair) give the same output bits through moe_rows, one card.
void test_gu_split(xenithium::Fabric &f, const Model &m0, int M) {
  Model m = m0;
  m.s.tp = true;
  k::MoeShape s = m.s;
  s.cards = 1;
  s.card = 0;
  char tag[96];
  std::snprintf(tag, sizeof tag, "qwen4 dims, gate_up split == pair, %d rows", M);
  if (!k::moe_rows_gate_up_split_shape(s)) {
    expect(false, std::string(tag) + ": the split shape is not taken at 512 columns");
    return;
  }
  Card d = make_card(f, 0, m, 1);
  std::vector<void *> mem;
  k::MoeRowsScratch rs = rows_scratch(f, 0, s, M, m.router_n, mem);
  rows_blocks(f, 0, s, M, m.router_n, mem, rs);
  std::mt19937 rng(777u + M);
  std::normal_distribution<float> nd(0.f, 1.f);
  const int Mp = (M + 63) / 64 * 64;
  std::vector<float> xv(static_cast<size_t>(Mp) * s.hidden);
  for (auto &v : xv) v = k::bf16_value(k::bf16_bits(nd(rng)));
  const auto xb = bits_of(xv);
  auto &q = f.compute(0);
  auto *x = static_cast<bf16 *>(f.alloc(0, xb.size() * 2));
  auto *out = static_cast<bf16 *>(f.alloc(0, xb.size() * 2));
  q.memcpy(x, xb.data(), xb.size() * 2).wait();
  auto run = [&](bool pair) {
    rs.gu_pair = pair;
    k::moe_rows(q, s, M, x, d.w, rs, nullptr, 0, out, false, true);
    q.wait_and_throw();
    return read16(q, out, static_cast<size_t>(M) * s.hidden);
  };
  const auto a = run(false), b = run(true), c = run(false);
  expect(a == b && a == c, tag);
  f.release(x);
  f.release(out);
  for (void *p : mem) f.release(p);
  free_card(f, d);
}

int main() {
  try {
    const auto loader = xenithium::l0::Loader::open();
    const bool two = loader.size() > 1;
    xenithium::Fabric f(loader, two ? std::vector<size_t>{0, 1} : std::vector<size_t>{0});
    // XEN_TEST_MOE_W8_ONLY=1: the int8-row sections alone (a short card window); unset: every section, as before
    if (const char *w8o = std::getenv("XEN_TEST_MOE_W8_ONLY"); w8o && std::string(w8o) == "1") {
      test_w8_all(f, two);
      std::printf("%s: %d failure(s) (W8 sections only)\n", g_failures ? "FAILED" : "OK", g_failures);
      return g_failures ? 1 : 0;
    }
    test_route_record(f);
    {
      const Model small = make_model(512, 256, 256, 32, 4, 6, 7u);
      test_one(f, small, "small (h 512, inter 256, 32 experts, top-4)");
      test_wide(f, small, "small");
      if (two) test_cards(f, small, "small");
      Model rounded = small;  // the numerics switch: y_e rounded to bf16
      rounded.s.down_bf16 = true;
      test_one(f, rounded, "small, down outputs bf16");
      Model tp = small;  // expert TP (one card = the half-block down path on the whole k)
      tp.s.tp = true;
      test_one(f, tp, "small, TP");
      test_wide(f, tp, "small, TP");
      if (two) test_cards(f, tp, "small, TP");
      if (two) test_moe_peer_vs_host(loader, tp, 2, "small, TP");
      for (int M : {1, 37, 300}) test_rows(f, small, "small, moe_rows", M);
      // the routed experts in a block-Hadamard basis (x: 128-blocks, h: 64-blocks)
      Model rot = small;
      rot.s.rot = true;
      test_one(f, rot, "small, rotated");
      Model rot_tp = tp;
      rot_tp.s.rot = true;
      test_one(f, rot_tp, "small, TP, rotated");
      if (two) test_cards(f, rot_tp, "small, TP, rotated");
      for (int M : {1, 37, 300}) test_rows(f, rot, "small, moe_rows, rotated", M);
      // decode W4A8 (tp), plain and rotated
      test_a8(f, tp, "small, TP");
      test_a8(f, rot_tp, "small, TP, rotated");
    }
    {
      const Model real = make_model(2560, 640, 640, 512, 10, 12, 11u);
      test_one(f, real, "model dims (h 2560, inter 640, 512 experts, top-10)");
      test_wide(f, real, "model dims");
      if (two) test_cards(f, real, "model dims");
      if (two) {
        Model tp = real;
        tp.s.tp = true;
        test_cards(f, tp, "model dims, TP");
        test_cpu(f, real, "model dims, TP");
      }
      test_rows(f, real, "model dims, moe_rows", 64);
      Model rreal = real;
      rreal.s.rot = true;
      if (two) {
        Model rtp = rreal;
        rtp.s.tp = true;
        test_cards(f, rtp, "model dims, TP, rotated");
      }
      test_rows(f, rreal, "model dims, moe_rows, rotated", 64);
      Model a8p = real;  // decode W4A8 at the model's dims (tp, one card)
      a8p.s.tp = true;
      test_a8(f, a8p, "model dims, TP");
      a8p.s.rot = true;
      test_a8(f, a8p, "model dims, TP, rotated");
    }
    {  // Qwen4-35B-A3B (qwen4_moe): h 2048, inter / shared inter 512, 256 experts, top-8 (the route's 32-key, not
       // "full" instance: 256 < 512 experts), expert TP on two cards (256 columns per card) as served
      const Model q4 = make_model(2048, 512, 512, 256, 8, 12, 17u);
      test_one(f, q4, "qwen4 dims (h 2048, inter 512, 256 experts, top-8)");
      test_wide(f, q4, "qwen4 dims");
      Model tp = q4;
      tp.s.tp = true;
      test_one(f, tp, "qwen4 dims, TP");
      if (two) {
        test_cards(f, q4, "qwen4 dims");
        test_cards(f, tp, "qwen4 dims, TP");
      }
      for (int M : {1, 37, 300}) test_rows(f, q4, "qwen4 dims, moe_rows", M);
      for (int M : {1, 37, 300, 2100}) test_gu_split(f, q4, M);
      // c587: the opt-in test-time top-k with token_alpha (moe_topk_norm.hpp): the route's picks and weights against the host
      // reference (moe_route_row_ref, itself checked against Eq. 4 by test-moe-topk-host) in decode, the wide steps, two cards and
      // the prompt path (moe_rows), at 4 / 12 / 16 experts per token (norm_k = k_train 8) and 16 plain.
      const int topk_cases[4][2] = {{4, 8}, {12, 8}, {16, 8}, {16, 0}};  // {experts per token, norm_k (k_train for token_alpha, else 0)}
      for (const auto &tc : topk_cases) {
        const int r = tc[0], nk = tc[1];
        Model v = q4;
        v.s.topk = r;
        v.s.norm_k = nk;
        const std::string tag = "qwen4 dims, top-" + std::to_string(r) + (nk ? " token_alpha" : " plain");
        test_one(f, v, tag.c_str());
        test_wide(f, v, tag.c_str());
        if (two) test_cards(f, v, tag.c_str());
        test_rows(f, v, tag.c_str(), 37);
      }
    }
    test_w8_all(f, two);
    if (loader.size() >= static_cast<size_t>(k::kWireCardsMax)) {  // TP4 (160 columns per card, the four-card wires)
      xenithium::Fabric f4(loader, {0, 1, 2, 3});
      Model tp4 = make_model(2560, 640, 640, 512, 10, 12, 11u);
      tp4.s.tp = true;
      test_cards(f4, tp4, "model dims, TP4");
      Model tp4_wide = tp4;  // the 128-row scratch (tests both 64- and 128-row shapes)
      tp4_wide.s.rows_cap = k::kMoeRows;
      test_cards(f4, tp4_wide, "model dims, TP4, 128-row scratch");
      for (int M : {1, 37, 300}) test_rows_quad(f4, tp4, "model dims, TP4", M);
      test_moe_peer_vs_host(loader, tp4, k::kWireCardsMax, "model dims, TP4");
    } else {
      std::printf("[SKIP] four-card MoE: %zu card(s) visible\n", loader.size());
    }
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}
