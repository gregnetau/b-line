// Xenithium · ds41 c727: ONE-CARD gate for the sparse attention core on XMX (attn_core_xmx.cpp) vs the exact scalar fast core (attn_core_fast.cpp, part_only).
// Random bf16 q / window / pool rows at the real shape (16 heads x 512 dims per group, 4 head groups, linear prefill window, selected compressed rows),
// partials of both kernels merged on the host (log-sum-exp over the splits) and compared: output (o / l) rel L2 <= 2e-3 (c677 rule), l and m relative error,
// then both timed. GPU label, not a default host gate.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include <sycl/sycl.hpp>

#include "ds41/attn_core_xmx.hpp"
#include "ds41/attn.hpp"

using namespace xenithium::kernels::ds41;
namespace A = xenithium::ds41::attn;

static uint16_t bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return static_cast<uint16_t>(u >> 16); }

struct Case { const char *name; int tokens, hgroups, nsplit, pos0, npool, ncid; float sigma; int cid_w = 512; bool fp4 = false; };

int dispatch_check();
int main(int argc, char **argv) {
  if (argc > 1 && std::strcmp(argv[1], "dispatch") == 0) return dispatch_check();
  const bool bench = argc > 1 && std::strcmp(argv[1], "bench") == 0;  // c840: only the 1M prompt-shape cases (A/B bench)
  unsetenv("XEN_DS41_CORE_XMX");  // the reference must be the scalar core even when the shell has the switch on (attn_core_fast parses it once, before its first call)
  if (core_xmx_enabled()) { std::printf("FAIL: scalar reference would take the XMX path\n"); return 1; }
  sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}}};
  std::mt19937_64 rng(0xc727);
  int fails = 0;
  const Case cases[] = {
      {"mid-ctx 4 groups split 5", 256, 4, 5, 4000, 8192, 512, 1.5f},
      {"early tokens (partial window, few ids)", 200, 4, 5, 0, 4096, 37, 1.5f},
      {"window only", 130, 4, 1, 10, 1024, 0, 1.5f},
      {"ids 1 of last tile", 96, 4, 3, 2000, 4096, 449, 2.0f},
      {"sharp softmax", 128, 4, 5, 6000, 8192, 512, 3.0f},
      {"chunk 2048", 2048, 4, 5, 30000, 16384, 512, 1.5f},
      {"chunk 2048 nsplit 1", 2048, 4, 1, 30000, 16384, 512, 1.5f},
      {"cid_w 500 = ncid (gather path)", 128, 4, 3, 3000, 4096, 500, 1.5f, 500},
      {"cid_w 500, ncid 487 (gather, partial)", 128, 4, 3, 3000, 4096, 487, 1.5f, 500},
      {"cid_w 64 = ncid (block path, full group)", 96, 4, 2, 3000, 4096, 64, 1.5f, 64},
      {"cid_w 100 = ncid (gather in 4th group)", 96, 4, 2, 3000, 4096, 100, 1.5f, 100},
      // c840: the 1M prompt-read shape: one 512-row chunk, one head group (16 heads) per card, 128-window + 512 selected = 640 keys per token,
      // nsplit 5 (the forward's core_split). The pool ids are random over 65536 rows (the attention cost does not depend on the context length).
      // split 1 / 2 are the candidate cheaper split counts: with a single split each group loads q once and walks all 10 tiles (the c727 2048-row
      // bench was 3.33x at split 1 vs 2.26x at split 5), so the XMX dispatch may prefer fewer splits than the scalar 5.
      {"BENCH 1M prompt chunk R=512 hg1 split5", 512, 1, 5, 30000, 65536, 512, 1.5f},
      {"BENCH 1M prompt chunk R=512 hg1 split10", 512, 1, 10, 30000, 65536, 512, 1.5f},
      {"BENCH 1M prompt chunk R=512 hg1 split1", 512, 1, 1, 30000, 65536, 512, 1.5f},
      {"BENCH 1M prompt chunk R=512 hg1 split2", 512, 1, 2, 30000, 65536, 512, 1.5f},
      {"BENCH prompt chunk R=512 hg4 split5", 512, 4, 5, 30000, 65536, 512, 1.5f},
      // c840: the 1M prompt-read KV format (XEN_DS41_KV_FP4 = nvfp4 compressed rows): the selected rows are nvfp4 (256 code bytes + 32 e4m3 scales,
      // block 16), the window rows stay bf16. The scalar core decodes the same rows with core_fp4_chunk, so the comparison is the XMX nvfp4 decode.
      {"BENCH nvfp4 pool 1M prompt chunk R=512 hg1 split5", 512, 1, 5, 30000, 65536, 512, 1.5f, 512, true},
      {"BENCH nvfp4 pool 1M prompt chunk R=512 hg1 split1", 512, 1, 1, 30000, 65536, 512, 1.5f, 512, true},
      {"nvfp4 pool mid-ctx 4 groups split 5", 256, 4, 5, 4000, 8192, 512, 1.5f, 512, true},
      {"nvfp4 pool, partial ids (487 of 500)", 128, 4, 3, 3000, 4096, 487, 1.5f, 500, true},
  };
  for (const Case &c : cases) {
    const bool is_bench = std::strncmp(c.name, "BENCH", 5) == 0;
    if (is_bench != bench && !(bench && c.fp4)) continue;  // c840: the bench mode also runs the nvfp4-gate cases
    std::normal_distribution<float> nd(0.f, c.sigma);
    const int T = c.tokens, HG = c.hgroups, NS = c.nsplit, D = A::kD;
    const int rows = c.pos0 + T;  // window buffer rows, token t at position pos0 + t; key j of its window = row (max(0, p - 127)) + j
    std::vector<uint16_t> hq(static_cast<size_t>(T) * HG * 16 * D), hwin(static_cast<size_t>(rows) * D), hpool(static_cast<size_t>(c.npool) * D);
    for (auto &x : hq) x = bf(nd(rng));
    for (auto &x : hwin) x = bf(nd(rng));
    for (auto &x : hpool) x = bf(nd(rng));
    // c840: nvfp4 pool rows (fq_fp4_block arithmetic: e2m1 codes x e4m3 block-16 scale, the same bytes kv_fp4.cpp's encoder writes)
    std::vector<uint8_t> hpoolq, hpools;
    if (c.fp4) {
      const size_t nrow = static_cast<size_t>(c.npool);
      hpoolq.resize(nrow * A::kKvQBytes); hpools.resize(nrow * A::kKvSBytes);
      for (size_t r = 0; r < nrow; ++r) {
        float row[A::kD];
        for (int d = 0; d < A::kD; ++d) row[d] = A::bf16f(hpool[r * A::kD + d]);
        for (int b = 0; b < A::kD / 16; ++b) {
          float amax = 0.f;
          for (int j = 0; j < 16; ++j) amax = std::max(amax, std::fabs(row[b * 16 + j]));
          amax = std::max(amax, 6.f * (1.0f / 512.0f));
          const float s = A::q_e4m3(amax / 6.f);
          hpools[r * A::kKvSBytes + b] = A::e4m3_byte(s);
          for (int j = 0; j < 16; j += 2) {
            uint8_t nb[2];
            for (int h = 0; h < 2; ++h) {
              float t = row[b * 16 + j + h] / s;
              t = t > 6.f ? 6.f : (t < -6.f ? -6.f : t);
              nb[h] = A::e2m1_nib(A::q_e2m1(t));
            }
            hpoolq[r * A::kKvQBytes + (b * 16 + j) / 2] = static_cast<uint8_t>(nb[0] | (nb[1] << 4));
          }
        }
      }
    }
    std::vector<int64_t> hpos(T);
    const int CW = c.cid_w;
    std::vector<int32_t> hcid(static_cast<size_t>(T) * CW, -1), hn(T);
    for (int t = 0; t < T; ++t) {
      hpos[t] = c.pos0 + t;
      const int n = c.ncid == 0 ? 0 : std::min(CW, std::max(1, c.ncid == CW ? CW : c.ncid - (t % 3)));
      std::vector<int32_t> ids(c.npool);
      std::iota(ids.begin(), ids.end(), 0);
      std::shuffle(ids.begin(), ids.end(), rng);
      ids.resize(n);
      std::sort(ids.begin(), ids.end());
      for (int i = 0; i < n; ++i) hcid[static_cast<size_t>(t) * CW + i] = ids[i];
      hn[t] = n;
    }
    auto dq = sycl::malloc_device<uint16_t>(hq.size(), q); auto dwin = sycl::malloc_device<uint16_t>(hwin.size(), q); auto dpool = sycl::malloc_device<uint16_t>(c.fp4 ? 1 : hpool.size(), q);
    auto dpoolq = c.fp4 ? sycl::malloc_device<uint8_t>(hpoolq.size(), q) : nullptr, dpools = c.fp4 ? sycl::malloc_device<uint8_t>(hpools.size(), q) : nullptr;
    auto dpos = sycl::malloc_device<int64_t>(T, q); auto dcid = sycl::malloc_device<int32_t>(hcid.size(), q); auto dn = sycl::malloc_device<int32_t>(T, q);
    const size_t groups = static_cast<size_t>(T) * HG * NS;
    auto po1 = sycl::malloc_device<float>(groups * 16 * D, q), po2 = sycl::malloc_device<float>(groups * 16 * D, q);
    auto pm1 = sycl::malloc_device<float>(groups * 16, q), pm2 = sycl::malloc_device<float>(groups * 16, q), pl1 = sycl::malloc_device<float>(groups * 16, q), pl2 = sycl::malloc_device<float>(groups * 16, q);
    q.memcpy(dq, hq.data(), hq.size() * 2); q.memcpy(dwin, hwin.data(), hwin.size() * 2);
    if (c.fp4) { q.memcpy(dpoolq, hpoolq.data(), hpoolq.size()); q.memcpy(dpools, hpools.data(), hpools.size()); } else q.memcpy(dpool, hpool.data(), hpool.size() * 2);
    q.memcpy(dpos, hpos.data(), T * 8); q.memcpy(dcid, hcid.data(), hcid.size() * 4); q.memcpy(dn, hn.data(), T * 4).wait();
    A::CoreArgs a;
    a.tokens = T; a.hgroups = HG; a.nsplit = NS; a.q = dq; a.pos = dpos; a.win_ring = false; a.win = dwin; a.win_tok_stride = 0; a.lin0 = 0;
    a.pool = c.fp4 ? nullptr : dpool; a.poolq = dpoolq; a.pools = dpools; a.pool_tok_stride = 0; a.cid = c.ncid ? dcid : nullptr; a.cid_w = CW; a.ncid = dn; a.scale = 1.0f / std::sqrt(512.f);
    a.round_p = true; a.part_only = true;
    A::CoreArgs a1 = a, a2 = a;
    a1.part_o = po1; a1.part_m = pm1; a1.part_l = pl1; a2.part_o = po2; a2.part_m = pm2; a2.part_l = pl2;
    if (!core_xmx_supported(a)) { std::printf("FAIL %s: not supported\n", c.name); ++fails; continue; }
    attn_core_fast(q, a1).wait();     // XEN_DS41_CORE_XMX unset: the scalar core
    attn_core_xmx_part(q, a2).wait();
    std::vector<float> o1(groups * 16 * D), o2(o1.size()), m1(groups * 16), m2(m1.size()), l1(m1.size()), l2(m1.size());
    q.memcpy(o1.data(), po1, o1.size() * 4); q.memcpy(o2.data(), po2, o2.size() * 4); q.memcpy(m1.data(), pm1, m1.size() * 4); q.memcpy(m2.data(), pm2, m2.size() * 4);
    q.memcpy(l1.data(), pl1, l1.size() * 4); q.memcpy(l2.data(), pl2, l2.size() * 4).wait();
    // merge over splits per (token, head group, head), normalise
    double num = 0, den = 0, lerr = 0, merr = 0;
    long nonfin = 0, cnt = 0;
    for (size_t tg = 0; tg < static_cast<size_t>(T) * HG; ++tg)
      for (int h = 0; h < 16; ++h) {
        float M1 = -INFINITY, M2 = -INFINITY;
        for (int s = 0; s < NS; ++s) { M1 = std::max(M1, m1[(tg * NS + s) * 16 + h]); M2 = std::max(M2, m2[(tg * NS + s) * 16 + h]); }
        double L1 = 0, L2 = 0;
        std::vector<double> acc1(D, 0.0), acc2(D, 0.0);
        for (int s = 0; s < NS; ++s) {
          const size_t gi = tg * NS + s;
          const double w1 = m1[gi * 16 + h] == -INFINITY ? 0.0 : std::exp((double)m1[gi * 16 + h] - M1), w2 = m2[gi * 16 + h] == -INFINITY ? 0.0 : std::exp((double)m2[gi * 16 + h] - M2);
          L1 += w1 * l1[gi * 16 + h]; L2 += w2 * l2[gi * 16 + h];
          for (int d = 0; d < D; ++d) { acc1[d] += w1 * o1[(gi * 16 + h) * D + d]; acc2[d] += w2 * o2[(gi * 16 + h) * D + d]; }
        }
        if (!(std::isfinite(L2) && L2 > 0) && L1 > 0) ++nonfin;
        if (L1 > 0 && L2 > 0) {
          lerr = std::max(lerr, std::fabs(L1 - L2) / L1);
          merr = std::max(merr, (double)std::fabs(M1 - M2));
          for (int d = 0; d < D; ++d) { const double x1 = acc1[d] / L1, x2 = acc2[d] / L2; num += (x1 - x2) * (x1 - x2); den += x1 * x1; if (!std::isfinite(x2)) ++nonfin; }
        } else if ((L1 > 0) != (L2 > 0)) ++nonfin;
        ++cnt;
      }
    const double rel = den > 0 ? std::sqrt(num / den) : 0.0;
    // timing
    auto timeit = [&](bool xmx) {
      for (int i = 0; i < 2; ++i) (xmx ? attn_core_xmx_part(q, a2) : attn_core_fast(q, a1)).wait();
    const auto t0 = std::chrono::steady_clock::now();
      const int it = bench ? 16 : 8;
      for (int i = 0; i < it; ++i) (xmx ? attn_core_xmx_part(q, a2) : attn_core_fast(q, a1)).wait();
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / it;
    };
    const double ts = timeit(false), tx = timeit(true);
    const bool ok = rel <= 2e-3 && nonfin == 0 && lerr <= 1e-3 && merr <= 1e-3;
    std::printf("%s %-40s rel_L2 %.3e  l_relerr_max %.2e  m_abs_max %.2e  nonfinite/mismatch %ld  scalar %.3f ms  xmx %.3f ms  (%.2fx)\n", ok ? "PASS" : "FAIL", c.name, rel, lerr, merr, nonfin, ts, tx, ts / tx);
    if (!ok) ++fails;
    sycl::free(dq, q); sycl::free(dwin, q); sycl::free(dpool, q); sycl::free(dpos, q); sycl::free(dcid, q); sycl::free(dn, q);
    sycl::free(po1, q); sycl::free(po2, q); sycl::free(pm1, q); sycl::free(pm2, q); sycl::free(pl1, q); sycl::free(pl2, q);
    if (dpoolq) sycl::free(dpoolq, q);
    if (dpools) sycl::free(dpools, q);
  }
  std::printf(fails ? "RESULT FAIL (%d)\n" : "RESULT PASS (%d fails)\n", fails);
  if (fails) return 1;
  // phase 2: the production dispatch. Re-exec this binary with XEN_DS41_CORE_XMX=1 (the switch is parsed once per process) and check that attn_core_fast takes the XMX path.
  // In a child process, as ds41_idx_xmx_card_test: an execv of this one replaces its address space under a live SYCL /
  // Level Zero runtime, which can hang the new image.
  setenv("XEN_DS41_CORE_XMX", "1", 1);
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

// attn_core_fast with XEN_DS41_CORE_XMX=1 must launch the XMX part kernel for a prefill call (round_p, linear window, bf16 pool) and produce partials equal to a direct XMX call
int dispatch_check() {
  sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}}};
  if (!core_xmx_enabled()) { std::printf("FAIL dispatch: switch not on\n"); return 1; }
  std::mt19937_64 rng(7); std::normal_distribution<float> nd(0.f, 1.5f);
  const int T = 64, HG = 2, NS = 3, D = A::kD, CW = 100, rows = 2000 + T, npool = 1024;
  std::vector<uint16_t> hq(static_cast<size_t>(T) * HG * 16 * D), hwin(static_cast<size_t>(rows) * D), hpool(static_cast<size_t>(npool) * D);
  for (auto &x : hq) x = bf(nd(rng));
  for (auto &x : hwin) x = bf(nd(rng));
  for (auto &x : hpool) x = bf(nd(rng));
  std::vector<int64_t> hpos(T); std::vector<int32_t> hcid(static_cast<size_t>(T) * CW), hn(T, CW);
  for (int t = 0; t < T; ++t) { hpos[t] = 2000 + t; for (int i = 0; i < CW; ++i) hcid[static_cast<size_t>(t) * CW + i] = i * 9; }
  auto dq = sycl::malloc_device<uint16_t>(hq.size(), q); auto dwin = sycl::malloc_device<uint16_t>(hwin.size(), q); auto dpool = sycl::malloc_device<uint16_t>(hpool.size(), q);
  auto dpos = sycl::malloc_device<int64_t>(T, q); auto dcid = sycl::malloc_device<int32_t>(hcid.size(), q); auto dn = sycl::malloc_device<int32_t>(T, q);
  const size_t groups = static_cast<size_t>(T) * HG * NS;
  auto po1 = sycl::malloc_device<float>(groups * 16 * D, q), po2 = sycl::malloc_device<float>(groups * 16 * D, q);
  auto pm1 = sycl::malloc_device<float>(groups * 16, q), pm2 = sycl::malloc_device<float>(groups * 16, q), pl1 = sycl::malloc_device<float>(groups * 16, q), pl2 = sycl::malloc_device<float>(groups * 16, q);
  q.memcpy(dq, hq.data(), hq.size() * 2); q.memcpy(dwin, hwin.data(), hwin.size() * 2); q.memcpy(dpool, hpool.data(), hpool.size() * 2);
  q.memcpy(dpos, hpos.data(), T * 8); q.memcpy(dcid, hcid.data(), hcid.size() * 4); q.memcpy(dn, hn.data(), T * 4).wait();
  A::CoreArgs a;
  a.tokens = T; a.hgroups = HG; a.nsplit = NS; a.q = dq; a.pos = dpos; a.win_ring = false; a.win = dwin; a.pool = dpool; a.cid = dcid; a.cid_w = CW; a.ncid = dn;
  a.scale = 1.0f / std::sqrt(512.f); a.round_p = true; a.part_only = true;
  A::CoreArgs a1 = a, a2 = a;
  a1.part_o = po1; a1.part_m = pm1; a1.part_l = pl1; a2.part_o = po2; a2.part_m = pm2; a2.part_l = pl2;
  a2.nsplit = 1;  // c840: attn_core_fast puts the XMX part on one split; the direct reference call uses the same split
  const uint64_t c0 = core_xmx_launch_count();
  attn_core_fast(q, a1).wait();
  const uint64_t c1 = core_xmx_launch_count();
  attn_core_xmx_part(q, a2).wait();
  std::vector<float> o1(groups * 16 * D), o2(o1.size());
  q.memcpy(o1.data(), po1, o1.size() * 4); q.memcpy(o2.data(), po2, o2.size() * 4).wait();
  const size_t used = static_cast<size_t>(T) * HG * 16 * D;  // the one-split partials both calls write (the scratch is sized for NS splits)
  const bool took = c1 == c0 + 1, same = std::memcmp(o1.data(), o2.data(), used * 4) == 0;
  std::printf("%s dispatch: attn_core_fast with XEN_DS41_CORE_XMX=1 took the XMX kernel (launch count %llu -> %llu), partials identical to a direct XMX call: %s\n", took && same ? "PASS" : "FAIL",
              (unsigned long long)c0, (unsigned long long)c1, same ? "yes" : "no");

  // c840: the pool_host guard (the 8x1M preset's nvfp4 + HOST rows). A compressed pool in pinned host memory (poolq/pools from sycl::malloc_host,
  // the engine's XEN_DS41_KV_HOST tier; here encoded from the same random bf16 rows) must be refused by the XMX dispatch even with the switch on:
  // attn_core_fast then runs the SCALAR fast core (launch count unchanged). The fallback output is compared with the XMX path's output on the
  // same inputs (pool_host=false) within the DPAS tolerance. This is the in-engine regression (`c840` 1M read: attention core 1,190 -> 1,687 s
  // ON) reproduced at kernel level: nvfp4 in VRAM 1.32x vs host-pinned 1.00x.
  std::vector<uint8_t> hp_q(static_cast<size_t>(npool) * A::kKvQBytes), hp_s(static_cast<size_t>(npool) * A::kKvSBytes);
  for (int r = 0; r < npool; ++r) {
    float row[A::kD];
    for (int d = 0; d < A::kD; ++d) row[d] = A::bf16f(hpool[static_cast<size_t>(r) * A::kD + d]);
    for (int b = 0; b < A::kD / 16; ++b) {
      float amax = 0.f;
      for (int j = 0; j < 16; ++j) amax = std::max(amax, std::fabs(row[b * 16 + j]));
      amax = std::max(amax, 6.f * (1.0f / 512.0f));
      const float sc = A::q_e4m3(amax / 6.f);
      hp_s[static_cast<size_t>(r) * A::kKvSBytes + b] = A::e4m3_byte(sc);
      for (int j = 0; j < 16; j += 2) {
        uint8_t nb[2];
        for (int h = 0; h < 2; ++h) {
          float t = row[b * 16 + j + h] / sc;
          t = t > 6.f ? 6.f : (t < -6.f ? -6.f : t);
          nb[h] = A::e2m1_nib(A::q_e2m1(t));
        }
        hp_q[static_cast<size_t>(r) * A::kKvQBytes + (b * 16 + j) / 2] = static_cast<uint8_t>(nb[0] | (nb[1] << 4));
      }
    }
  }
  uint8_t *hq_host = sycl::malloc_host<uint8_t>(hp_q.size(), q), *hs_host = sycl::malloc_host<uint8_t>(hp_s.size(), q);
  std::memcpy(hq_host, hp_q.data(), hp_q.size()); std::memcpy(hs_host, hp_s.data(), hp_s.size());
  auto dsink = sycl::malloc_device<float>(16, q), dinv = sycl::malloc_device<float>(32, q);
  auto dout1 = sycl::malloc_device<uint16_t>(static_cast<size_t>(T) * HG * 16 * D, q), dout2 = sycl::malloc_device<uint16_t>(static_cast<size_t>(T) * HG * 16 * D, q);
  { std::vector<float> sk(16, -1.0f), iv(32); for (int i = 0; i < 32; ++i) iv[i] = 0.01f * static_cast<float>(i + 1);
    q.memcpy(dsink, sk.data(), 64); q.memcpy(dinv, iv.data(), 128).wait(); }
  A::CoreArgs ha = a;  // same q / window / cid / ncid; nvfp4 pool in HOST memory, pool_host set
  ha.pool = nullptr; ha.poolq = hq_host; ha.pools = hs_host; ha.pool_host = true;
  ha.part_only = false; ha.sink = dsink; ha.inv = dinv; ha.out = dout1;
  ha.part_o = po1; ha.part_m = pm1; ha.part_l = pl1;
  const bool hsup = core_xmx_supported(ha);
  const uint64_t cc0 = core_xmx_launch_count();
  attn_core_fast(q, ha).wait();  // switch on, but pool_host -> scalar fallback
  const uint64_t cc1 = core_xmx_launch_count();
  A::CoreArgs hax = ha; hax.pool_host = false; hax.out = dout2; hax.part_o = po2; hax.part_m = pm2; hax.part_l = pl2;
  const bool xsup = core_xmx_supported(hax);
  const uint64_t cc2 = core_xmx_launch_count();
  attn_core_fast(q, hax).wait();  // XMX path on the same inputs (host pool read directly: numeric reference)
  const uint64_t cc3 = core_xmx_launch_count();
  const size_t nout = static_cast<size_t>(T) * HG * 16 * D;
  std::vector<uint16_t> ho1(nout), ho2(nout);
  q.memcpy(ho1.data(), dout1, nout * 2); q.memcpy(ho2.data(), dout2, nout * 2).wait();
  double ssq = 0, ssd = 0; long bad = 0;
  for (size_t i = 0; i < nout; ++i) {
    const float x = A::bf16f(ho1[i]), y = A::bf16f(ho2[i]);
    if (!std::isfinite(x) || !std::isfinite(y)) { ++bad; continue; }
    ssq += double(x) * x; ssd += (double(x) - y) * (double(x) - y);
  }
  const double hrel = ssq > 0 ? std::sqrt(ssd / ssq) : 0.0;
  const bool fellback = !hsup && cc1 == cc0, xmxran = xsup && cc3 == cc2 + 1, hnum = hrel <= 2e-3 && bad == 0;
  std::printf("%s fallback: XEN_DS41_CORE_XMX=1 with pool_host (pinned-host nvfp4 pool): XMX refused (supported=%d), attn_core_fast ran the scalar core (launch count %llu -> %llu); XMX on the same inputs (pool_host=0) ran (launch count %llu -> %llu, supported=%d): output rel_L2 %.3e, nonfinite %ld\n",
              fellback && xmxran && hnum ? "PASS" : "FAIL", hsup ? 1 : 0, (unsigned long long)cc0, (unsigned long long)cc1, (unsigned long long)cc2, (unsigned long long)cc3, xsup ? 1 : 0, hrel, bad);
  return took && same && fellback && xmxran && hnum ? 0 : 1;
}
