// Xenithium · ds41 c707: ONE-CARD gate for the XMX indexer score (idx_xmx.cpp) vs the exact scalar kernel attn_idx_score_fast.
// Random bf16 q / keys / weights at the real shape (32 heads x 128 dims), causal-like visible rows per token, widths that are and are not multiples of 16.
// Checks: invisible rows are -inf in both; score rel L2 <= 2e-3 (c677 rule); tm / bm / bk are exactly the keys of the XMX kernel's own scores (internal consistency)
// and equal the scalar kernel's in the share of tiles reported; times both. GPU label, not a default host gate.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include <sycl/sycl.hpp>

#include "ds41/attn_index_fast.hpp"
#include "ds41/idx_xmx.hpp"

using namespace xenithium::kernels::ds41;
namespace A = xenithium::ds41::attn;

static uint16_t bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return static_cast<uint16_t>(u >> 16); }
static uint32_t skey(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }

int dispatch_check();
int main(int argc, char **argv) {
  const bool bench = argc > 1 && std::strcmp(argv[1], "bench") == 0;  // c840: only the 1M-width cases (A/B bench)
  if (argc > 1 && std::strcmp(argv[1], "dispatch") == 0) { setenv("XEN_DS41_IDX_XMX", "1", 1); return dispatch_check(); }
  setenv("XEN_DS41_IDX_XMX", "0", 1);  // before the first dispatch (parsed once): attn_idx_score_fast is the SCALAR reference here
  if (idx_xmx_enabled()) { std::printf("FAIL: scalar reference would take the XMX path\n"); return 1; }
  sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}}};
  std::mt19937_64 rng(0xc707);
  std::normal_distribution<float> nd(0.f, 1.f);
  int fails = 0;
  struct Case { int tokens, width; int base_vis; bool fp4 = false; };
  // visibility that starts inside a 4-tile work-group (64 rows): 1, 63, 64, 65 rows visible for the first token
  for (const Case c : {Case{40, 300, 1}, Case{40, 300, 63}, Case{40, 300, 64}, Case{40, 300, 65}, Case{37, 100, 40}, Case{64, 4093, 3000}, Case{256, 8192, 6000}, Case{128, 32768, 30000},
                       // c840: the 1M prompt-read indexer shape: XEN_DS41_IDX_TILE=64 tokens per score call, ratio-2 layer width 524288 and ratio-1 layer 20 width 1048576
                       // (matching width / stride; the host fill and comparison dominate the test time, not the kernels)
                       Case{64, 524288, 524288}, Case{64, 1048576, 1048576},
                       // c840: the 1M prompt-read KV format (XEN_DS41_KV_FP4 index keys: 64 code bytes + 4 e8m0 scales per 128-dim row)
                       Case{64, 4096, 3000, true}, Case{64, 524288, 524288, true}, Case{64, 1048576, 1048576, true}}) {
    const bool is_bench = c.width >= 500000;
    if (is_bench != bench) continue;
    const int T = c.tokens, W = c.width, H = 32, D = 128;
    std::vector<uint16_t> hq(static_cast<size_t>(T) * H * D), hk(static_cast<size_t>(W) * D), hw(static_cast<size_t>(T) * H);
    for (auto &x : hq) x = bf(nd(rng) * 0.3f);
    for (auto &x : hk) x = bf(nd(rng) * 0.3f);
    for (auto &x : hw) x = bf(std::fabs(nd(rng)));
    // c840: nvfp4 index keys (fp4_enc_block: e2m1 codes x e8m0 block-32 scale, the same bytes kv_fp4.cpp's encoder writes)
    std::vector<uint8_t> hkq, hks;
    if (c.fp4) {
      hkq.resize(static_cast<size_t>(W) * A::kIdxQBytes); hks.resize(static_cast<size_t>(W) * A::kIdxSBytes);
      for (int r = 0; r < W; ++r) {
        float row[A::kIdxDim];
        for (int d = 0; d < A::kIdxDim; ++d) row[d] = A::bf16f(hk[static_cast<size_t>(r) * A::kIdxDim + d]);
        for (int b = 0; b < A::kIdxDim / 32; ++b)
          A::fp4_enc_block(row + b * 32, 32, false, &hkq[static_cast<size_t>(r) * A::kIdxQBytes + b * 16], &hks[static_cast<size_t>(r) * A::kIdxSBytes + b]);
      }
    }
    std::vector<int32_t> hv(T);
    for (int t = 0; t < T; ++t) hv[t] = std::min(W, c.base_vis + t);
    const int64_t stride = ((W + 127) / 128) * 128;
    const int64_t tmst = (stride + 15) / 16, bkst = (stride + 7) / 8;
    auto dq = sycl::malloc_device<uint16_t>(hq.size(), q); auto dk = sycl::malloc_device<uint16_t>(c.fp4 ? 1 : hk.size(), q); auto dw = sycl::malloc_device<uint16_t>(hw.size(), q);
    auto dkq = c.fp4 ? sycl::malloc_device<uint8_t>(hkq.size(), q) : nullptr, dks = c.fp4 ? sycl::malloc_device<uint8_t>(hks.size(), q) : nullptr;
    auto dv = sycl::malloc_device<int32_t>(T, q);
    auto ds = sycl::malloc_device<float>(static_cast<size_t>(T) * stride, q), ds2 = sycl::malloc_device<float>(static_cast<size_t>(T) * stride, q);
    auto tm1 = sycl::malloc_device<uint32_t>(static_cast<size_t>(T) * tmst, q), tm2 = sycl::malloc_device<uint32_t>(static_cast<size_t>(T) * tmst, q);
    auto bm1 = sycl::malloc_device<uint32_t>(static_cast<size_t>(T) * tmst, q), bm2 = sycl::malloc_device<uint32_t>(static_cast<size_t>(T) * tmst, q);
    auto bk1 = sycl::malloc_device<uint32_t>(static_cast<size_t>(T) * bkst, q), bk2 = sycl::malloc_device<uint32_t>(static_cast<size_t>(T) * bkst, q);
    auto id1 = sycl::malloc_device<int32_t>(static_cast<size_t>(T) * 512, q), id2 = sycl::malloc_device<int32_t>(static_cast<size_t>(T) * 512, q);  // c840: top-512 ids from each score buffer
    auto nv1 = sycl::malloc_device<int32_t>(T, q), nv2 = sycl::malloc_device<int32_t>(T, q);
    q.memcpy(dq, hq.data(), hq.size() * 2); q.memcpy(dw, hw.data(), hw.size() * 2); q.memcpy(dv, hv.data(), T * 4);
    if (c.fp4) { q.memcpy(dkq, hkq.data(), hkq.size()); q.memcpy(dks, hks.data(), hks.size()); } else q.memcpy(dk, hk.data(), hk.size() * 2);
    q.wait();
    A::IdxScoreArgs a;
    a.tokens = T; a.q = dq; a.w = dw; a.wscale = 1.0f / std::sqrt(128.f) / std::sqrt(32.f); a.keys = c.fp4 ? nullptr : dk; a.keysq = dkq; a.keyss = dks;
    a.keys_tok_stride = 0; a.width = W; a.visible = dv; a.score = ds; a.stride = stride;
    attn_idx_score_fast(q, a, tm1, bm1, bk1).wait();  // XEN_DS41_IDX_XMX unset in the test environment: the scalar path
    A::IdxScoreArgs b = a; b.score = ds2;
    attn_idx_score_xmx(q, b, tm2, bm2, bk2).wait();
    std::vector<float> s1(static_cast<size_t>(T) * stride), s2(s1.size());
    std::vector<uint32_t> t1(static_cast<size_t>(T) * tmst), t2(t1.size()), m1(t1.size()), m2(t1.size()), k1(static_cast<size_t>(T) * bkst), k2(k1.size());
    q.memcpy(s1.data(), ds, s1.size() * 4); q.memcpy(s2.data(), ds2, s2.size() * 4); q.memcpy(t1.data(), tm1, t1.size() * 4); q.memcpy(t2.data(), tm2, t2.size() * 4);
    q.memcpy(m1.data(), bm1, m1.size() * 4); q.memcpy(m2.data(), bm2, m2.size() * 4); q.memcpy(k1.data(), bk1, k1.size() * 4); q.memcpy(k2.data(), bk2, k2.size() * 4).wait();
    double ssq = 0, ssd = 0; long inf_bad = 0, nvis = 0;
    for (int t = 0; t < T; ++t)
      for (int r = 0; r < W; ++r) {
        const float x = s1[static_cast<size_t>(t) * stride + r], y = s2[static_cast<size_t>(t) * stride + r];
        if (r >= hv[t]) { if (!(std::isinf(x) && std::isinf(y) && x < 0 && y < 0)) ++inf_bad; continue; }
        ++nvis; ssq += double(x) * x; ssd += (double(x) - y) * (double(x) - y);
      }
    const double rel = std::sqrt(ssd / std::max(ssq, 1e-30));
    // internal consistency of the XMX kernel's tm / bk against its own scores
    long tm_bad = 0, bk_bad = 0, tm_same = 0, tm_tot = 0;
    for (int t = 0; t < T; ++t) {
      const int pin = hv[t] >= 1 ? (hv[t] - 1) / 8 : -1;
      for (int tl = 0; tl < (W + 15) / 16; ++tl) {
        uint32_t mx = skey(-INFINITY);
        for (int r = tl * 16; r < std::min(W, tl * 16 + 16); ++r) mx = std::max(mx, skey(s2[static_cast<size_t>(t) * stride + r]));
        if (t2[static_cast<size_t>(t) * tmst + tl] != mx) ++tm_bad;
        const uint32_t want_bm = (pin >= 0 && tl == pin / 2) ? 0xFFFFFFFFu : mx;
        if (m2[static_cast<size_t>(t) * tmst + tl] != want_bm) ++tm_bad;
        ++tm_tot; tm_same += t1[static_cast<size_t>(t) * tmst + tl] == t2[static_cast<size_t>(t) * tmst + tl];
      }
      for (int b = 0; b * 8 < W; ++b) {
        uint32_t mx = skey(-INFINITY);
        for (int r = b * 8; r < std::min(W, b * 8 + 8); ++r) mx = std::max(mx, skey(s2[static_cast<size_t>(t) * stride + r]));
        if (k2[static_cast<size_t>(t) * bkst + b] != (b == pin ? 0xFFFFFFFFu : mx)) ++bk_bad;
      }
    }
    // the pin (0xFFFFFFFF for the newest visible 8-row block / its 16-row tile) must sit exactly where the SCALAR kernel put it (independent of the formula above)
    long pin_bad = 0;
    for (int t = 0; t < T; ++t) {
      for (int tl = 0; tl < (W + 15) / 16; ++tl) {
        const size_t i = static_cast<size_t>(t) * tmst + tl;
        pin_bad += (m1[i] == 0xFFFFFFFFu) != (m2[i] == 0xFFFFFFFFu);
      }
      for (int b = 0; b * 8 < W; ++b) {
        const size_t i = static_cast<size_t>(t) * bkst + b;
        pin_bad += (k1[i] == 0xFFFFFFFFu) != (k2[i] == 0xFFFFFFFFu);
      }
    }
    // c840: the quality-relevant output: the top-512 ids the fast select returns from each score buffer (each with its own tm), and nvalid
    {
      A::SelectArgs e;
      e.tokens = T; e.stride = stride; e.width = W; e.visible = dv; e.topk = 512;
      e.score = ds; e.ids = id1; e.nvalid = nv1;
      attn_idx_select_fast(q, e, tm1, nullptr).wait();
      e.score = ds2; e.ids = id2; e.nvalid = nv2;
      attn_idx_select_fast(q, e, tm2, nullptr).wait();
    }
    std::vector<int32_t> h1(static_cast<size_t>(T) * 512), h2(h1.size()), n1(T), n2(T);
    q.memcpy(h1.data(), id1, h1.size() * 4); q.memcpy(h2.data(), id2, h2.size() * 4); q.memcpy(n1.data(), nv1, T * 4); q.memcpy(n2.data(), nv2, T * 4).wait();
    long id_diff = 0, nv_diff = 0;
    for (int t = 0; t < T; ++t) {
      nv_diff += n1[t] != n2[t];
      for (int j = 0; j < 512; ++j) id_diff += h1[static_cast<size_t>(t) * 512 + j] != h2[static_cast<size_t>(t) * 512 + j];
    }
    // timing: best of 5 (bench: 7) repetitions each
    auto timeit = [&](bool xmx) {
      double best = 1e9;
      for (int rep = 0; rep < (bench ? 7 : 5); ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        if (xmx) attn_idx_score_xmx(q, b, tm2, bm2, bk2).wait(); else attn_idx_score_fast(q, a, tm1, bm1, bk1).wait();
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      }
      return best;
    };
    const double ms_s = timeit(false), ms_x = timeit(true);
    const bool ok = inf_bad == 0 && rel <= 2e-3 && tm_bad == 0 && bk_bad == 0 && pin_bad == 0 && nv_diff == 0;
    std::printf("[%s] T=%d width=%d vis~%d: score rel_L2 %.3e (%ld visible), -inf mismatches %ld, tm/bm own-consistency bad %ld, bk bad %ld, pin positions differing from scalar %ld, tm equal scalar %ld/%ld, top-512 ids differing %ld (nvalid %ld), scalar %.3f ms vs xmx %.3f ms (%.1fx)\n",
                ok ? "PASS" : "FAIL", T, W, c.base_vis, rel, nvis, inf_bad, tm_bad, bk_bad, pin_bad, tm_same, tm_tot, id_diff, nv_diff, ms_s, ms_x, ms_s / ms_x);
    fails += !ok;
    for (void *p : {(void *)dq, (void *)dk, (void *)dw, (void *)dv, (void *)ds, (void *)ds2, (void *)tm1, (void *)tm2, (void *)bm1, (void *)bm2, (void *)bk1, (void *)bk2, (void *)id1, (void *)id2, (void *)nv1, (void *)nv2}) sycl::free(p, q);
    if (dkq) sycl::free(dkq, q);
    if (dks) sycl::free(dks, q);
  }
  std::printf("ds41_idx_xmx_card: %s\n", fails ? "FAILED" : "all passed");
  if (fails) return 1;
  // c840: the production dispatch. Run again with XEN_DS41_IDX_XMX=1 (parsed once per process): attn_idx_score_fast must take the XMX kernel and
  // write the same score buffer as a direct XMX call. In a child process: an execv of this one replaced its address space under a live
  // SYCL / Level Zero runtime (its queue, context and copy engine still mapped to the old pages), and the copy engine faulted on them
  // (xe "Engine memory CAT error", class=bcs) and hung the new image (Arc B390: the ctest timeout every run).
  setenv("XEN_DS41_IDX_XMX", "1", 1);
  std::fflush(stdout);
  const pid_t pid = fork();
  if (pid == 0) {
    char arg0[] = "dispatch";
    char *av[] = {argv[0], arg0, nullptr};
    execv("/proc/self/exe", av);
    static const char msg[] = "FAIL: exec for the dispatch check failed\n";  // async-signal-safe after fork
    (void)!write(STDOUT_FILENO, msg, sizeof msg - 1);
    _exit(1);
  }
  int status = 0;
  if (pid < 0 || waitpid(pid, &status, 0) != pid) {
    std::printf("FAIL: fork for the dispatch check failed\n");
    return 1;
  }
  return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}

int dispatch_check() {
  sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}}};
  if (!idx_xmx_enabled()) { std::printf("FAIL dispatch: switch not on\n"); return 1; }
  std::mt19937_64 rng(11); std::normal_distribution<float> nd(0.f, 0.3f);
  const int T = 8, W = 100, H = 32, D = 128; const int64_t stride = 128;
  std::vector<uint16_t> hq(static_cast<size_t>(T) * H * D), hk(static_cast<size_t>(W) * D), hw(static_cast<size_t>(T) * H);
  for (auto &x : hq) x = bf(nd(rng)); for (auto &x : hk) x = bf(nd(rng)); for (auto &x : hw) x = bf(std::fabs(nd(rng)));
  std::vector<int32_t> hv(T, W);
  auto dq = sycl::malloc_device<uint16_t>(hq.size(), q), dk = sycl::malloc_device<uint16_t>(hk.size(), q), dw = sycl::malloc_device<uint16_t>(hw.size(), q);
  auto dv = sycl::malloc_device<int32_t>(T, q);
  auto ds1 = sycl::malloc_device<float>(static_cast<size_t>(T) * stride, q), ds2 = sycl::malloc_device<float>(static_cast<size_t>(T) * stride, q);
  q.memcpy(dq, hq.data(), hq.size() * 2); q.memcpy(dk, hk.data(), hk.size() * 2); q.memcpy(dw, hw.data(), hw.size() * 2); q.memcpy(dv, hv.data(), T * 4).wait();
  A::IdxScoreArgs a;
  a.tokens = T; a.q = dq; a.w = dw; a.wscale = 1.0f / std::sqrt(128.f) / std::sqrt(32.f); a.keys = dk; a.keys_tok_stride = 0; a.width = W; a.visible = dv; a.score = ds1; a.stride = stride;
  const uint64_t c0 = idx_xmx_launch_count();
  attn_idx_score_fast(q, a, nullptr, nullptr, nullptr).wait();  // switch on: dispatch -> XMX
  const uint64_t c1 = idx_xmx_launch_count();
  A::IdxScoreArgs b = a; b.score = ds2;
  attn_idx_score_xmx(q, b, nullptr, nullptr, nullptr).wait();
  std::vector<float> s1(static_cast<size_t>(T) * stride), s2(s1.size());
  q.memcpy(s1.data(), ds1, s1.size() * 4); q.memcpy(s2.data(), ds2, s2.size() * 4).wait();
  const bool took = c1 == c0 + 1, same = std::memcmp(s1.data(), s2.data(), s1.size() * 4) == 0;
  std::printf("%s dispatch: attn_idx_score_fast with XEN_DS41_IDX_XMX=1 took the XMX kernel (launch count %llu -> %llu), score buffer identical to a direct XMX call: %s\n",
              took && same ? "PASS" : "FAIL", (unsigned long long)c0, (unsigned long long)c1, same ? "yes" : "no");
  return took && same ? 0 : 1;
}
