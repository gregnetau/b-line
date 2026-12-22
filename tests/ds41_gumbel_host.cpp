// c810 host gate (no SYCL): the cards' sampled pick (Gumbel-max, draw of output position q keyed by (key, q)) keeps the target's distribution under speculation.
//  (1) one draw: chi-square of the Gumbel-max pick vs softmax(logits / T) (T = 1.0, 0.7);
//  (2) c673::spec_decode on a stochastic Markov target with a deliberately different drafter, T = 1.0: the joint of the first 3 emitted tokens after the first matches the exact Markov joint
//      (chi-square), for chains k = 1, 3, 8; the SAME key gives the SAME text for every k (the draw depends on (key, position) only);
//  (3) a draft tree walked with the draws (tree_walk): the joint of the first 2 emitted tokens matches the exact joint; a tree built from the WRONG candidates still matches.
// Threshold: chi-square z-score (Wilson-Hilferty) < 4.5 per test (1 in ~300k false alarms), fixed seeds so the run is deterministic.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <vector>

#include "../tools/ds41_serve/ds41_1214_spec.hpp"
#include "tree_plan.hpp"
#include "xenithium/util/gumbel.hpp"

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

constexpr int V = 6;
// Markov target: logits of the next token given the previous token t (position-independent, so the exact joint is a product of rows)
static double LG(int t, int v) { return 1.6 * std::sin(1.0 + 2.3 * t + 1.7 * v) + (v == (t + 1) % V ? 0.8 : 0.0); }
static std::vector<double> prob(int t, double T) {
  std::vector<double> p(V); double z = 0;
  for (int v = 0; v < V; ++v) z += (p[static_cast<size_t>(v)] = std::exp(LG(t, v) / T));
  for (auto &x : p) x /= z;
  return p;
}
static int draw(int t, double T, uint64_t key, int64_t pos) {  // the cards' rule: argmax of logit / T + gumbel(key, pos, token)
  int best = 0; float bs = -INFINITY;
  for (int v = 0; v < V; ++v) {
    const float sc = static_cast<float>(LG(t, v)) * static_cast<float>(1.0 / T) + xenithium::util::gumbel(key, static_cast<uint64_t>(pos), v);
    if (sc > bs) bs = sc, best = v;
  }
  return best;
}
// chi-square z-score of observed counts vs expected probabilities (cells with expectation < 5 are pooled into one)
static double zscore(const std::vector<double> &obs, const std::vector<double> &pr) {
  double n = 0; for (double o : obs) n += o;
  double chi = 0, pool_o = 0, pool_e = 0; int cells = 0;
  for (size_t i = 0; i < obs.size(); ++i) {
    const double e = n * pr[i];
    if (e < 5) { pool_o += obs[i]; pool_e += e; continue; }
    chi += (obs[i] - e) * (obs[i] - e) / e; ++cells;
  }
  if (pool_e >= 5) { chi += (pool_o - pool_e) * (pool_o - pool_e) / pool_e; ++cells; }
  const double df = cells - 1;
  return (std::cbrt(chi / df) - (1 - 2.0 / (9 * df))) / std::sqrt(2.0 / (9 * df));
}

static void test_single() {
  {  // power check: draws at T = 1.0 tested against the T = 0.7 distribution must be rejected hard
    std::vector<double> obs(V, 0);
    for (int i = 0; i < 120000; ++i) obs[static_cast<size_t>(draw(2, 1.0, 0x1234567ull * (i + 1), i % 17))]++;
    const double z = zscore(obs, prob(2, 0.7));
    std::printf("control (wrong T) z=%.1f\n", z);
    CHECK(z > 20);
  }
  for (double T : {1.0, 0.7}) {
    std::vector<double> obs(V, 0);
    for (int i = 0; i < 120000; ++i) obs[static_cast<size_t>(draw(2, T, 0x1234567ull * (i + 1), i % 17))]++;
    const double z = zscore(obs, prob(2, T));
    std::printf("single draw T=%.1f z=%.2f\n", T, z);
    CHECK(z < 4.5);
  }
}

struct Mock {  // spec_decode Ops with the cards' draw: verify_pick returns the draw of every row (position base + j)
  double T = 1.0; uint64_t key = 0; int64_t base = 0, P = 0; int drafter_mode = 0;
  int64_t pos = 0;
  bool pick_on() const { return true; }
  bool gumbel_on() const { return true; }
  bool lookup_on() const { return false; }
  void set_pick_base(int64_t b) { base = b; }
  std::vector<float> verify(const int32_t *, int) { return {}; }
  void verify_pick(const int32_t *t, int n, std::vector<int32_t> &o, std::vector<int> &nf) {
    o.clear(); nf.assign(static_cast<size_t>(n), 0);
    for (int j = 0; j < n; ++j) o.push_back(draw(t[j], T, key, base + j));
  }
  void draft(int64_t, int bonus, int k, int32_t *o) {  // a drafter that is NOT the target: it likes (t + 2) % V half the time, else the target's argmax
    int t = bonus;
    for (int i = 0; i < k; ++i) { int v = (drafter_mode == 0) ? (t * 5 + 3) % V : (t + 2) % V; o[i] = v; t = v; }
  }
  void rollback(int, int64_t np) { P = np; }
  void append(int, int, int64_t) {}
  size_t vocab() { return V; }
};

static void test_chain() {
  const int N = 30000, LEN = 4;  // first token fixed 0, then emitted ids 1..3 are the cells
  for (int k : {1, 3, 8}) {
    std::vector<double> obs(V * V * V, 0);
    for (int i = 0; i < N; ++i) {
      Mock m; m.key = 0xABCDEF1234ull + 0x9E3779B97F4A7C15ull * static_cast<uint64_t>(i + 1) + static_cast<uint64_t>(k); m.P = 10;
      std::mt19937_64 rng(1);
      const auto res = c673::spec_decode(m, 0, 10, LEN, k, 1.0, 1.0, rng, {});
      CHECK(res.ids.size() == static_cast<size_t>(LEN));
      obs[static_cast<size_t>((res.ids[1] * V + res.ids[2]) * V + res.ids[3])]++;
    }
    std::vector<double> pr(V * V * V);
    for (int a = 0; a < V; ++a) for (int b = 0; b < V; ++b) for (int c = 0; c < V; ++c) pr[static_cast<size_t>((a * V + b) * V + c)] = prob(0, 1.0)[static_cast<size_t>(a)] * prob(a, 1.0)[static_cast<size_t>(b)] * prob(b, 1.0)[static_cast<size_t>(c)];
    const double z = zscore(obs, pr);
    std::printf("chain k=%d joint(3) z=%.2f\n", k, z);
    CHECK(z < 4.5);
  }
  // same key, same text for every k (the draw depends on (key, position) only)
  for (int s = 0; s < 200; ++s) {
    std::vector<int32_t> ref;
    for (int k : {0, 1, 2, 3, 5, 8}) {
      Mock m; m.key = 777ull + 31ull * s; m.P = 10; m.drafter_mode = s & 1;
      std::mt19937_64 rng(1);
      const auto res = c673::spec_decode(m, 0, 10, 24, k, 1.0, 1.0, rng, {});
      if (ref.empty()) ref = res.ids; else CHECK(res.ids == ref);
    }
  }
}

static void test_tree() {
  using namespace xenithium::arch::ds41;
  // tree: 0 root; 1,2 children of 0 (two guesses for the next token); 3 child of 1; 4 child of 2; 5 child of 3
  const int par[6] = {-1, 0, 0, 1, 2, 3};
  for (int wrong = 0; wrong < 2; ++wrong) {
    const int N = 60000;
    std::vector<double> obs(V * V, 0);
    const TreeLayout lay = tree_layout(par, 6);
    for (int i = 0; i < N; ++i) {
      const uint64_t key = 0x5151ull + 0x9E3779B97F4A7C15ull * static_cast<uint64_t>(i + 1);
      int32_t tok[6]; tok[0] = 0;
      tok[1] = wrong ? 3 : 1; tok[2] = wrong ? 3 : 4; tok[3] = (tok[1] + 1) % V; tok[4] = (tok[2] + 2) % V; tok[5] = (tok[3] + 5) % V;
      int32_t picks[6];
      int depth[6] = {0, 1, 1, 2, 2, 3};
      for (int r = 0; r < 6; ++r) picks[r] = draw(tok[r], 1.0, key, 100 + depth[r]);
      const std::vector<int> path = tree_walk(lay, tok, picks);
      std::vector<int32_t> em;
      for (int r : path) em.push_back(picks[r]);
      if (em.size() < 2) em.push_back(draw(em.back(), 1.0, key, 101));  // a round that emitted one token: the next round's root draws output position 101
      obs[static_cast<size_t>(em[0] * V + em[1])]++;
    }
    std::vector<double> pr(V * V);
    for (int a = 0; a < V; ++a) for (int b = 0; b < V; ++b) pr[static_cast<size_t>(a * V + b)] = prob(0, 1.0)[static_cast<size_t>(a)] * prob(a, 1.0)[static_cast<size_t>(b)];
    const double z = zscore(obs, pr);
    std::printf("tree%s joint(2) z=%.2f\n", wrong ? " (wrong guesses)" : "", z);
    CHECK(z < 4.5);
  }
}

// The top 24-bit code (h >> 40 == 2^24 - 1) used to round u to exactly 1 (+inf noise): find tokens that draw it, check
// the noise is finite there (and the largest any code gives: -log(-log(1 - 2^-24)) ~ 16.6).
static void test_top_code() {
  int found = 0;
  for (uint32_t t = 0; t < (1u << 28) && found < 3; ++t) {
    const uint64_t h = xenithium::util::mix64(7 ^ xenithium::util::mix64(0 * 0x9e3779b97f4a7c15ull ^ t));
    if ((h >> 40) != 0xFFFFFFu) continue;
    ++found;
    const float g = xenithium::util::gumbel(7, 0, static_cast<int32_t>(t));
    std::printf("top code at token %u: gumbel %.4f\n", t, g);
    CHECK(std::isfinite(g) && g > 16.f && g < 17.f);
  }
  CHECK(found > 0);
}

int main() {
  test_top_code();
  test_single();
  test_chain();
  test_tree();
  std::printf(fails ? "ds41_gumbel_host: %d FAILED\n" : "ds41_gumbel_host: all passed\n", fails);
  return fails ? 1 : 0;
}
