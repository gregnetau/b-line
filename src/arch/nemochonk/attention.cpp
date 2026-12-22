#include "attention.hpp"

#include "../../kernels/attention/topk_wg.hpp"

#include <sycl/ext/intel/math.hpp>
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace xenithium::nemochonk {
namespace {

constexpr int kChannels = 3072;
constexpr int kHeads = 16, kDim = 256; // one shared MQA key/value per token
constexpr int kIndexHeads = 4, kIndexDim = 128;
constexpr int kTop = 2048;
constexpr int kSegment = 128;      // one work group per (head, segment)
constexpr int kPartial = kDim + 2; // unnormalised weighted sum, maximum, denominator
constexpr int kSG = 16;
constexpr int kWG = 256;
constexpr float kInvSqrt128 = 0.08838834764831845f; // 1 / sqrt(128)

// Deterministic +/-1 diagonal sign vector for 128-dim Walsh-Hadamard rotation R = (1/sqrt(128)) * H_128 * diag(s).
inline float sign128(int i) {
  return ((static_cast<uint32_t>(i) * 2654435761u) >> 31) ? -1.f : 1.f;
}

// OCP FP8 E4M3 (S=1, E=4, M=3, bias=7, max finite = 448.0f, 0x7F/0xFF NaN never emitted).
inline uint8_t fp8_e4m3_encode(float x) {
  const uint32_t sign = x < 0.f ? 0x80u : 0u;
  float ax = sycl::fabs(x);
  if (!(ax > 0.f))
    return uint8_t(sign);
  if (ax >= 448.f)
    return uint8_t(sign | 0x7Eu);
  const uint32_t bits = sycl::bit_cast<uint32_t>(ax);
  const int e_unbiased = int((bits >> 23) & 0xFFu) - 127;
  const int e4 = e_unbiased + 7;
  if (e4 <= 0) {
    // Subnormal: step is 2^-9 = 1/512; max subnormal is 7/512, rounding to 8 promotes to (e4=1, m3=0).
    const int m = int(sycl::clamp(sycl::rint(ax * 512.f), 0.f, 8.f));
    if (m >= 8)
      return uint8_t(sign | (1u << 3));
    return uint8_t(sign | uint32_t(m));
  }
  // Normal: round 23-bit mantissa to 3 bits (round-to-nearest-even).
  const uint32_t frac = bits & 0x7FFFFFu;
  const uint32_t m3_raw = frac >> 20;
  const uint32_t rem = frac & 0xFFFFFu;
  uint32_t m3 = m3_raw + ((rem > 0x80000u || (rem == 0x80000u && (m3_raw & 1u))) ? 1u : 0u);
  int e_out = e4;
  if (m3 >= 8u) {
    m3 = 0u;
    ++e_out;
  }
  if (e_out > 15 || (e_out == 15 && m3 > 6u)) {
    e_out = 15;
    m3 = 6u;
  }
  return uint8_t(sign | (uint32_t(e_out) << 3) | m3);
}

inline float fp8_e4m3_decode(uint8_t b) {
  const uint32_t s = (uint32_t(b) >> 7) & 1u;
  const uint32_t e = (uint32_t(b) >> 3) & 15u;
  const uint32_t m = uint32_t(b) & 7u;
  if (e == 0u) {
    const float v = float(m) * (1.f / 512.f);
    return s ? -v : v;
  }
  const uint32_t f32 = (s << 31) | ((e + 120u) << 23) | (m << 20);
  return sycl::bit_cast<float>(f32);
}

// In-place orthogonal rotation (forward: H_128 * diag(s) / sqrt(128); inverse: diag(s) * H_128 / sqrt(128))
// over n_vecs contiguous 256-dim vectors (two 128-dim halves per vector).
template <bool Inverse>
sycl::event rotate_256_inplace(sycl::queue &q, float *vecs, int n_vecs) {
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float> buf(kDim, h);
    h.parallel_for(sycl::nd_range<1>(size_t(n_vecs) * kDim, kDim), [=](sycl::nd_item<1> it) {
      const size_t g = it.get_group_linear_id();
      const int i = it.get_local_linear_id();
      const int half_base = i & 128;
      const int idx = i & 127;
      float val = vecs[g * kDim + i];
      if constexpr (!Inverse)
        val *= sign128(idx);
      buf[i] = val;
      sycl::group_barrier(it.get_group());
      for (int s = 1; s < 128; s <<= 1) {
        const float a = buf[half_base + (idx & ~s)];
        const float b = buf[half_base + (idx | s)];
        const float v = (idx & s) ? (a - b) : (a + b);
        sycl::group_barrier(it.get_group());
        buf[i] = v;
        sycl::group_barrier(it.get_group());
      }
      float out = buf[i] * kInvSqrt128;
      if constexpr (Inverse)
        out *= sign128(idx);
      vecs[g * kDim + i] = out;
    });
  });
}

// Both indexer norms are affine LayerNorm (not the trunk's RMSNorm).
template <int N, class Output>
void layer_norm(sycl::queue &q, const float *x, const float *scale, const float *bias, Output *dst, int rows = 1) {
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * kWG, kWG), [=](sycl::nd_item<1> it) {
    const int i = it.get_local_linear_id();
    const size_t off = size_t(it.get_group_linear_id()) * N;
    const auto group = it.get_group();
    float s = 0;
    for (int j = i; j < N; j += kWG)
      s += x[off + j];
    const float mean = sycl::reduce_over_group(group, s, sycl::plus<float>()) / N;
    float ss = 0;
    for (int j = i; j < N; j += kWG) {
      const float d = x[off + j] - mean;
      ss += d * d;
    }
    const float inv = sycl::rsqrt(sycl::reduce_over_group(group, ss, sycl::plus<float>()) / N + 1e-6f);
    for (int j = i; j < N; j += kWG)
      dst[off + j] = Output((x[off + j] - mean) * inv * scale[j] + bias[j]);
  });
}

// Fused LayerNorm<128> + per-token scaled OCP FP8 E4M3 quantization for sparse indexer keys.
sycl::event layer_norm_fp8_128(sycl::queue &q, const float *x, const float *scale, const float *bias,
                               uint8_t *dst_fp8, float *dst_scale, int rows) {
  return q.parallel_for(sycl::nd_range<1>(size_t(rows) * kIndexDim, kIndexDim), [=](sycl::nd_item<1> it) {
    const int i = it.get_local_linear_id();
    const size_t r = it.get_group_linear_id();
    const size_t off = r * kIndexDim;
    const auto group = it.get_group();
    const float xi = x[off + i];
    const float mean = sycl::reduce_over_group(group, xi, sycl::plus<float>()) / float(kIndexDim);
    const float d = xi - mean;
    const float inv = sycl::rsqrt(sycl::reduce_over_group(group, d * d, sycl::plus<float>()) / float(kIndexDim) + 1e-6f);
    const float y = d * inv * scale[i] + bias[i];
    const float amax = sycl::reduce_over_group(group, sycl::fabs(y), sycl::maximum<float>());
    const float sc = amax > 0.f ? (amax / 448.f) : 0.f;
    const float inv_sc = amax > 0.f ? (448.f / amax) : 0.f;
    if (i == 0)
      dst_scale[r] = sc;
    dst_fp8[off + i] = fp8_e4m3_encode(y * inv_sc);
  });
}

// One sub-group per live key. ReLU precedes the signed per-head weights.
// Sortable uint32 keys allow reuse of B-Line's radix selector for signed scores.
sycl::event index_scores(sycl::queue &q, const float *query, const sycl::half *keys, const float *weights,
                         uint32_t *ranks, int pos, int rows, int stride) {
  constexpr int rows_per_group = kWG / kSG;
  const size_t groups = size_t(pos + rows + rows_per_group - 1) / rows_per_group;
  return q.parallel_for(sycl::nd_range<1>(size_t(rows) * groups * kWG, kWG),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                          const auto sg = it.get_sub_group();
                          const size_t r = it.get_group_linear_id() / groups;
                          const int count = pos + int(r) + 1;
                          const int token =
                              int((it.get_group_linear_id() % groups) * rows_per_group + sg.get_group_linear_id());
                          if (token >= count)
                            return;
                          const int lane = sg.get_local_linear_id();
                          float dots[kIndexHeads] = {};
                          for (int j = lane; j < kIndexDim; j += kSG) {
                            const float k = float(keys[size_t(token) * kIndexDim + j]);
                            for (int h = 0; h < kIndexHeads; ++h)
                              dots[h] += query[(r * kIndexHeads + h) * kIndexDim + j] * k;
                          }
                          float score = 0;
                          for (int h = 0; h < kIndexHeads; ++h) {
                            const float dot = sycl::reduce_over_group(sg, dots[h], sycl::plus<float>());
                            score += sycl::fmax(dot, 0.f) *
                                     (weights[r * kIndexHeads + h] * (1.f / sycl::sqrt(float(kIndexDim * kIndexHeads))));
                          }
                          if (lane == 0) {
                            const auto bits = score == 0.f ? 0u : sycl::bit_cast<uint32_t>(score);
                            ranks[r * size_t(stride) + token] = (bits >> 31) ? ~bits : (bits ^ 0x80000000u);
                          }
                        });
}

// Native scaled FP8 E4M3 sparse indexer scorer (~2x less bandwidth than FP16 at 256K..1M context).
sycl::event index_scores_fp8(sycl::queue &q, const float *query, const uint8_t *keys_fp8, const float *key_scales,
                             const float *weights, uint32_t *ranks, int pos, int rows, int stride) {
  constexpr int rows_per_group = kWG / kSG;
  const size_t groups = size_t(pos + rows + rows_per_group - 1) / rows_per_group;
  return q.parallel_for(sycl::nd_range<1>(size_t(rows) * groups * kWG, kWG),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                          const auto sg = it.get_sub_group();
                          const size_t r = it.get_group_linear_id() / groups;
                          const int count = pos + int(r) + 1;
                          const int token =
                              int((it.get_group_linear_id() % groups) * rows_per_group + sg.get_group_linear_id());
                          if (token >= count)
                            return;
                          const int lane = sg.get_local_linear_id();
                          const float sc = key_scales[size_t(token)];
                          float dots[kIndexHeads] = {};
                          for (int j = lane; j < kIndexDim; j += kSG) {
                            const float k = fp8_e4m3_decode(keys_fp8[size_t(token) * kIndexDim + j]) * sc;
                            for (int h = 0; h < kIndexHeads; ++h)
                              dots[h] += query[(r * kIndexHeads + h) * kIndexDim + j] * k;
                          }
                          float score = 0;
                          for (int h = 0; h < kIndexHeads; ++h) {
                            const float dot = sycl::reduce_over_group(sg, dots[h], sycl::plus<float>());
                            score += sycl::fmax(dot, 0.f) *
                                     (weights[r * kIndexHeads + h] * (1.f / sycl::sqrt(float(kIndexDim * kIndexHeads))));
                          }
                          if (lane == 0) {
                            const auto bits = score == 0.f ? 0u : sycl::bit_cast<uint32_t>(score);
                            ranks[r * size_t(stride) + token] = (bits >> 31) ? ~bits : (bits ^ 0x80000000u);
                          }
                        });
}

sycl::event select_tokens(sycl::queue &q, const uint32_t *ranks, int32_t *selected, int pos, int rows, int stride) {
  namespace tk = xenithium::kernels::topk;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t> hist(512, h);
    sycl::local_accessor<int32_t> scratch(8, h);
    h.parallel_for(sycl::nd_range<1>(size_t(rows) * tk::kSelItems, tk::kSelItems), [=](sycl::nd_item<1> it) {
      const size_t r = it.get_group_linear_id();
      const int count = pos + int(r) + 1;
      auto *dst = selected + r * (kTop + 1);
      // The wide scan handles even >32767 scores tied at the threshold.
      // Exactly kTop valid indices are emitted in ascending position order.
      tk::topk_wg<true>(
          it, {&hist[0], &scratch[0]}, count, [](int) { return true; },
          [=](int i) { return ranks[r * size_t(stride) + i]; }, [](int i) { return i; }, kTop, dst, dst + kTop);
    });
  });
}

// MQA attention with inline KV decoding and FP32 arithmetic. Only selected positions
// participate in either softmax or the value reduction. For Int4KV, Q/K/V/Y live in
// the orthogonal Walsh-Hadamard basis (rotated once on Q, unrotated once on Y).
template <int Heads, class Cache>
void attend_heads(sycl::queue &q, const float *query, Cache cache, const int32_t *selected, int pos, int rows,
                  float *partials, float *result, KernelTimes *events) {
  static_assert(kHeads % Heads == 0);
  const int segments = selected ? kTop / kSegment : pos / kSegment + 1;
  auto att = q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float> scores(Heads * kSegment, h);
    sycl::local_accessor<int32_t> positions(kSegment, h);
    h.parallel_for(sycl::nd_range<1>(size_t(rows) * (kHeads / Heads) * segments * kWG, kWG),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                     const int g = int(it.get_group_linear_id());
                     const int head = (g / segments) * Heads, start = (g % segments) * kSegment;
                     const int row = head / kHeads;
                     const int count = selected ? kTop : pos + row + 1;
                     const int n = sycl::min(count - start, kSegment);
                     const int i = it.get_local_linear_id();
                     const auto group = it.get_group();
                     const auto sg = it.get_sub_group();
                     const int lane = sg.get_local_linear_id();
                     for (int r = sg.get_group_linear_id(); r < n; r += kWG / kSG) {
                       const int p = selected ? selected[row * (kTop + 1) + start + r] : start + r;
                       float dot[Heads]{};
                       for (int j = lane; j < kDim; j += kSG) {
                         const float key = cache.key(p, j);
#pragma unroll
                         for (int h = 0; h < Heads; ++h)
                           dot[h] += query[size_t(head + h) * kDim + j] * key;
                       }
#pragma unroll
                       for (int h = 0; h < Heads; ++h) {
                         const float sum = sycl::reduce_over_group(sg, dot[h], sycl::plus<float>());
                         if (lane == 0)
                           scores[h * kSegment + r] = sum * (1.f / 16.f);
                       }
                       if (lane == 0)
                         positions[r] = p;
                     }
                     sycl::group_barrier(group);
                     float maximum[Heads], denom[Heads], y[Heads]{};
#pragma unroll
                     for (int h = 0; h < Heads; ++h) {
                       const float s = i < n ? scores[h * kSegment + i] : -std::numeric_limits<float>::infinity();
                       maximum[h] = sycl::reduce_over_group(group, s, sycl::maximum<float>());
                       const float a = i < n ? sycl::exp(s - maximum[h]) : 0.f;
                       denom[h] = sycl::reduce_over_group(group, a, sycl::plus<float>());
                       if (i < n)
                         scores[h * kSegment + i] = a;
                     }
                     sycl::group_barrier(group);
                     for (int r = 0; r < n; ++r) {
                       const float value = cache.value(positions[r], i);
#pragma unroll
                       for (int h = 0; h < Heads; ++h)
                         y[h] += scores[h * kSegment + r] * value;
                     }
#pragma unroll
                     for (int h = 0; h < Heads; ++h) {
                       if (segments == 1) {
                         result[size_t(head + h) * kDim + i] = y[h] / denom[h];
                       } else {
                         const size_t slot = size_t(head + h) * segments + g % segments;
                         float *partial = partials + slot * kPartial;
                         partial[i] = y[h];
                         if (i == 0) {
                           partial[kDim] = maximum[h];
                           partial[kDim + 1] = denom[h];
                         }
                       }
                     }
                   });
  });
  if (events)
    events->add(att, "attention");
  if (segments == 1)
    return;
  auto merge = q.parallel_for(sycl::range<1>(size_t(rows) * kHeads * kDim), [=](sycl::id<1> id) {
    const size_t i = id[0];
    const float *p = partials + (i / kDim) * segments * kPartial;
    float maximum = p[kDim];
    for (int s = 1; s < segments; ++s)
      maximum = sycl::fmax(maximum, p[s * kPartial + kDim]);
    float sum = 0, denom = 0;
    for (int s = 0; s < segments; ++s, p += kPartial) {
      const float a = sycl::exp(p[kDim] - maximum);
      sum += a * p[i % kDim];
      denom += a * p[kDim + 1];
    }
    result[i] = sum / denom;
  });
  if (events)
    events->add(merge, "attention_merge");
}

} // namespace

void PackedKV::attend(sycl::queue &q, const float *query, const int32_t *selected, int pos, int rows,
                      float *partials, float *result, KernelTimes *events, HeadMode mode) const {
  if (mode == HeadMode::adaptive && selected && rows >= 3)
    attend_heads<16>(q, query, *this, selected, pos, rows, partials, result, events);
  else if (mode == HeadMode::adaptive && selected)
    attend_heads<4>(q, query, *this, selected, pos, rows, partials, result, events);
  else if (mode != HeadMode::single)
    attend_heads<2>(q, query, *this, selected, pos, rows, partials, result, events);
  else
    attend_heads<1>(q, query, *this, selected, pos, rows, partials, result, events);
}

void PackedKV::allocate(Layer &l, int slots) {
  const size_t total = size_t(slots) * size_t(l.ctx);
  keys = l.alloc<int8_t>(total * kDim);
  values = l.alloc<uint8_t>(total * (kDim / 2));
  ks = l.alloc<float>(total);
  vs = l.alloc<bf16>(total * (kDim / 32));
}

sycl::event PackedKV::append(sycl::queue &q, const float *key, const float *value, int pos, int rows) const {
  const auto out = *this;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float> inv(9, h);
    h.parallel_for(sycl::nd_range<1>(size_t(rows) * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      namespace math = sycl::ext::intel::math;
      const int row = int(it.get_group_linear_id());
      const size_t p = size_t(pos) + row;
      const int i = it.get_local_linear_id();
      const size_t j = size_t(row) * kDim + 2 * i;
      const float a = key[j], b = key[j + 1], c = value[j], d = value[j + 1];
      const float ka =
          sycl::reduce_over_group(it.get_group(), sycl::fmax(sycl::fabs(a), sycl::fabs(b)), sycl::maximum<float>());
      const float va =
          sycl::reduce_over_group(it.get_sub_group(), sycl::fmax(sycl::fabs(c), sycl::fabs(d)), sycl::maximum<float>());
      if (i == 0)
        inv[8] = ka > 0 ? math::fdiv_rn(127.f, ka) : 0.f;
      if (i == 64)
        out.ks[p] = ka > 0 ? math::fdiv_rn(ka, 127.f) : 0.f;
      if (i % 16 == 0) {
        const bf16 scale(va > 0 ? math::fdiv_rn(va, 7.f) : 0.f);
        out.vs[p * 8 + i / 16] = scale;
        inv[i / 16] = float(scale) > 0 ? math::fdiv_rn(1.f, float(scale)) : 0.f;
      }
      sycl::group_barrier(it.get_group());
      const float ki = inv[8], vi = inv[i / 16];
      out.keys[p * kDim + 2 * i] = int8_t(sycl::clamp(sycl::rint(a * ki), -127.f, 127.f));
      out.keys[p * kDim + 2 * i + 1] = int8_t(sycl::clamp(sycl::rint(b * ki), -127.f, 127.f));
      const int lo = int(sycl::clamp(sycl::rint(c * vi), -7.f, 7.f));
      const int hi = int(sycl::clamp(sycl::rint(d * vi), -7.f, 7.f));
      out.values[p * 128 + i] = uint8_t((lo & 15) | ((hi & 15) << 4));
    });
  });
}

void Int4KV::allocate(Layer &l, int slots) {
  const size_t total = size_t(slots) * size_t(l.ctx);
  keys = l.alloc<uint8_t>(total * (kDim / 2));
  values = l.alloc<uint8_t>(total * (kDim / 2));
  ks = l.alloc<bf16>(total * 4);
  vs = l.alloc<bf16>(total * 4);
}

// Rotate K & V in SLM via 2x128 Walsh-Hadamard * diag(sign128), then quantize G64 symmetric [-7..+7]
// with bf16 scales (quantizing with the exact rounded bf16 scale stored in memory).
sycl::event Int4KV::append(sycl::queue &q, const float *key, const float *value, int pos, int rows) const {
  const auto out = *this;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float> sk(kDim, h);
    sycl::local_accessor<float> sv(kDim, h);
    sycl::local_accessor<float> sg_k(16, h);
    sycl::local_accessor<float> sg_v(16, h);
    sycl::local_accessor<float> inv_k(4, h);
    sycl::local_accessor<float> inv_v(4, h);
    h.parallel_for(sycl::nd_range<1>(size_t(rows) * kDim, kDim), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      namespace math = sycl::ext::intel::math;
      const int row = int(it.get_group_linear_id());
      const size_t p = size_t(pos) + row;
      const int i = it.get_local_linear_id();
      const int half_base = i & 128;
      const int idx = i & 127;
      const float sg_sign = sign128(idx);
      sk[i] = key[size_t(row) * kDim + i] * sg_sign;
      sv[i] = value[size_t(row) * kDim + i] * sg_sign;
      sycl::group_barrier(it.get_group());
      for (int s = 1; s < 128; s <<= 1) {
        const int a_idx = half_base + (idx & ~s);
        const int b_idx = half_base + (idx | s);
        const float vk = (idx & s) ? (sk[a_idx] - sk[b_idx]) : (sk[a_idx] + sk[b_idx]);
        const float vv = (idx & s) ? (sv[a_idx] - sv[b_idx]) : (sv[a_idx] + sv[b_idx]);
        sycl::group_barrier(it.get_group());
        sk[i] = vk;
        sv[i] = vv;
        sycl::group_barrier(it.get_group());
      }
      const float rk = sk[i] * kInvSqrt128;
      const float rv = sv[i] * kInvSqrt128;
      sk[i] = rk;
      sv[i] = rv;
      const auto sg = it.get_sub_group();
      const float mk = sycl::reduce_over_group(sg, sycl::fabs(rk), sycl::maximum<float>());
      const float mv = sycl::reduce_over_group(sg, sycl::fabs(rv), sycl::maximum<float>());
      if (sg.get_local_linear_id() == 0) {
        sg_k[sg.get_group_linear_id()] = mk;
        sg_v[sg.get_group_linear_id()] = mv;
      }
      sycl::group_barrier(it.get_group());
      if (i < 4) {
        const float amax_k = sycl::fmax(sycl::fmax(sg_k[i * 4 + 0], sg_k[i * 4 + 1]),
                                        sycl::fmax(sg_k[i * 4 + 2], sg_k[i * 4 + 3]));
        const float amax_v = sycl::fmax(sycl::fmax(sg_v[i * 4 + 0], sg_v[i * 4 + 1]),
                                        sycl::fmax(sg_v[i * 4 + 2], sg_v[i * 4 + 3]));
        const bf16 ksc(amax_k > 0.f ? math::fdiv_rn(amax_k, 7.f) : 0.f);
        const bf16 vsc(amax_v > 0.f ? math::fdiv_rn(amax_v, 7.f) : 0.f);
        out.ks[p * 4 + i] = ksc;
        out.vs[p * 4 + i] = vsc;
        inv_k[i] = float(ksc) > 0.f ? math::fdiv_rn(1.f, float(ksc)) : 0.f;
        inv_v[i] = float(vsc) > 0.f ? math::fdiv_rn(1.f, float(vsc)) : 0.f;
      }
      sycl::group_barrier(it.get_group());
      if (i < 128) {
        const int g4 = i / 32; // both 2*i and 2*i+1 lie in group g4 (0..3)
        const float ik = inv_k[g4], iv = inv_v[g4];
        const int klo = int(sycl::clamp(sycl::rint(sk[2 * i] * ik), -7.f, 7.f));
        const int khi = int(sycl::clamp(sycl::rint(sk[2 * i + 1] * ik), -7.f, 7.f));
        out.keys[p * 128 + i] = uint8_t((klo & 15) | ((khi & 15) << 4));
        const int vlo = int(sycl::clamp(sycl::rint(sv[2 * i] * iv), -7.f, 7.f));
        const int vhi = int(sycl::clamp(sycl::rint(sv[2 * i + 1] * iv), -7.f, 7.f));
        out.values[p * 128 + i] = uint8_t((vlo & 15) | ((vhi & 15) << 4));
      }
    });
  });
}

void Int4KV::attend(sycl::queue &q, const float *query, const int32_t *selected, int pos, int rows,
                    float *partials, float *result, KernelTimes *events, PackedKV::HeadMode mode) const {
  if (mode == PackedKV::HeadMode::adaptive && selected && rows >= 3)
    attend_heads<16>(q, query, *this, selected, pos, rows, partials, result, events);
  else if (mode == PackedKV::HeadMode::adaptive && selected)
    attend_heads<4>(q, query, *this, selected, pos, rows, partials, result, events);
  else if (mode != PackedKV::HeadMode::single)
    attend_heads<2>(q, query, *this, selected, pos, rows, partials, result, events);
  else
    attend_heads<1>(q, query, *this, selected, pos, rows, partials, result, events);
}

Attention::Attention(Layer &l, arch::nemochonk::KvMode kv, int slots)
    : owner_(&l), slots_(slots), kv_mode_(kv), next_(size_t(slots), 0) {
  if (l.ctx < 1 || l.ctx > (1 << 20) || slots < 1 || slots > arch::nemochonk::kMaxSlots || !l.q.is_in_order()) {
    throw std::invalid_argument("invalid NemoChonk attention context, slots, or queue");
  }
  const size_t total = size_t(slots) * size_t(l.ctx);
  if (kv == arch::nemochonk::KvMode::int4) {
    int4_.allocate(l, slots);
    index_fp8_ = l.alloc<uint8_t>(total * kIndexDim);
    index_scale_ = l.alloc<float>(total);
  } else if (kv == arch::nemochonk::KvMode::int8_v4) {
    packed_.allocate(l, slots);
    index_keys_ = l.alloc<sycl::half>(total * kIndexDim);
  } else {
    half_.keys = l.alloc<sycl::half>(total * kDim);
    half_.values = l.alloc<sycl::half>(total * kDim);
    index_keys_ = l.alloc<sycl::half>(total * kIndexDim);
  }
  if (kv != arch::nemochonk::KvMode::fp16) {
    if (const char *flag = std::getenv("XEN_NEMO_ATTN_HEADS")) {
      const std::string_view mode(flag);
      if (mode == "auto")
        head_mode_ = PackedKV::HeadMode::adaptive;
      else if (mode == "2")
        head_mode_ = PackedKV::HeadMode::pair;
      else if (!mode.empty() && mode != "1")
        throw std::invalid_argument("XEN_NEMO_ATTN_HEADS expects 1, 2 or auto");
    }
  }
  query_ = l.work<float>(Slot::att_query, size_t(l.capacity) * kHeads * kDim);
  key_ = l.work<float>(Slot::att_key, size_t(l.capacity) * kDim);
  value_ = l.work<float>(Slot::att_value, size_t(l.capacity) * kDim);
  result_ = l.work<float>(Slot::att_result, size_t(l.capacity) * kHeads * kDim);
  index_tile_ = std::min(l.capacity, l.ctx > 262144 ? 32 : kSegment);
  partials_ = l.work<float>(Slot::partials, size_t(index_tile_) * kHeads * (kTop / kSegment) * kPartial);
  index_key_ = l.work<float>(Slot::att_index_key, size_t(l.capacity) * kIndexDim);
  normal_ = l.work<float>(Slot::att_normal, size_t(l.capacity) * kChannels);
  index_query_ = l.work<float>(Slot::att_index_query, size_t(l.capacity) * kIndexHeads * kIndexDim);
  head_weights_ = l.work<float>(Slot::att_head_weights, size_t(l.capacity) * kIndexHeads);
  ranks_ = l.work<uint32_t>(Slot::ranks, size_t(index_tile_) * size_t(l.ctx));
  selected_ = l.work<int32_t>(Slot::att_selected, size_t(index_tile_) * (kTop + 1));
}

void Attention::reset(Layer &l) {
  if (&l != owner_)
    throw std::invalid_argument("attention layer mismatch");
  std::fill(next_.begin(), next_.end(), 0);
}

void Attention::reset(Layer &l, int slot) {
  if (&l != owner_ || slot < 0 || slot >= slots_)
    throw std::invalid_argument("attention slot mismatch");
  next_[size_t(slot)] = 0;
}

void Attention::rewind(int slot, int pos) {
  if (slot < 0 || slot >= slots_ || pos < 0 || pos > next_[size_t(slot)])
    throw std::logic_error("attention rewind outside live prefix");
  next_[size_t(slot)] = pos;
}

void Attention::set_next(int slot, int pos) {
  if (slot < 0 || slot >= slots_ || pos < 0 || pos > owner_->ctx)
    throw std::logic_error("attention set_next out of range");
  next_[size_t(slot)] = pos;
}

void Attention::append_projected(Layer &l, const float *k_src, const float *v_src, const float *ik_src, int slot,
                                 int pos, int rows) {
  if (kv_mode_ == arch::nemochonk::KvMode::int4) {
    l.record(int4_.slice(slot, l.ctx).append(l.q, k_src, v_src, pos, rows), "kv_store");
    const size_t idx_off = size_t(slot) * size_t(l.ctx) + size_t(pos);
    l.record(layer_norm_fp8_128(l.q, ik_src, l.param("indexer.k_norm.weight"), l.param("indexer.k_norm.bias"),
                                index_fp8_ + idx_off * kIndexDim, index_scale_ + idx_off, rows),
             "index_store");
  } else if (kv_mode_ == arch::nemochonk::KvMode::int8_v4) {
    l.record(packed_.slice(slot, l.ctx).append(l.q, k_src, v_src, pos, rows), "kv_store");
    const size_t idx_off = (size_t(slot) * size_t(l.ctx) + size_t(pos)) * kIndexDim;
    layer_norm<kIndexDim>(l.q, ik_src, l.param("indexer.k_norm.weight"), l.param("indexer.k_norm.bias"),
                          index_keys_ + idx_off, rows);
  } else {
    auto hv = half_.slice(slot, l.ctx);
    auto *keys = hv.keys + size_t(pos) * kDim;
    auto *values = hv.values + size_t(pos) * kDim;
    auto store = l.q.parallel_for(sycl::range<1>(size_t(rows) * kDim), [=](sycl::id<1> i) {
      keys[i] = sycl::half(k_src[i]);
      values[i] = sycl::half(v_src[i]);
    });
    l.record(store, "kv_store");
    const size_t idx_off = (size_t(slot) * size_t(l.ctx) + size_t(pos)) * kIndexDim;
    layer_norm<kIndexDim>(l.q, ik_src, l.param("indexer.k_norm.weight"), l.param("indexer.k_norm.bias"),
                          index_keys_ + idx_off, rows);
  }
  next_[size_t(slot)] = pos + rows;
}

void Attention::append(Layer &l, const float *x, int slot, int pos, int rows) {
  if (&l != owner_ || slot < 0 || slot >= slots_ || pos != next_[size_t(slot)] || rows < 1 || rows > l.capacity ||
      pos > l.ctx - rows)
    throw std::out_of_range("attention position");
  l.mv("attn_k.weight", x, key_, rows);
  l.mv("attn_v.weight", x, value_, rows);
  l.mv("indexer.attn_k.weight", x, index_key_, rows);
  append_projected(l, key_, value_, index_key_, slot, pos, rows);
}

void Attention::step(Layer &l, const float *x, float *out, int slot, int pos, int rows) {
  append(l, x, slot, pos, rows);
  l.mv("attn_q.weight", x, query_, rows);
  if (kv_mode_ == arch::nemochonk::KvMode::int4)
    l.record(rotate_256_inplace<false>(l.q, query_, rows * kHeads), "q_rot");
  if (pos + rows > kTop) {
    layer_norm<kChannels>(l.q, x, l.param("indexer.q_norm.weight"), l.param("indexer.q_norm.bias"), normal_, rows);
    l.mv("indexer.attn_q_b.weight", normal_, index_query_, rows);
    l.mv("indexer.proj.weight", x, head_weights_, rows);
  }
  const size_t slot_base = size_t(slot) * size_t(l.ctx);
  for (int r = 0; r < rows;) {
    const int start = pos + r;
    const bool sparse = start >= kTop;
    const int n = sparse ? std::min(index_tile_, rows - r)
                         : std::min({index_tile_, rows - r, kSegment - start % kSegment});
    if (sparse) {
      if (kv_mode_ == arch::nemochonk::KvMode::int4) {
        auto scores = index_scores_fp8(l.q, index_query_ + size_t(r) * kIndexHeads * kIndexDim,
                                       index_fp8_ + slot_base * kIndexDim, index_scale_ + slot_base,
                                       head_weights_ + size_t(r) * kIndexHeads, ranks_, start, n, l.ctx);
        l.record(scores, "index_scores");
      } else {
        auto scores = index_scores(l.q, index_query_ + size_t(r) * kIndexHeads * kIndexDim,
                                   index_keys_ + slot_base * kIndexDim, head_weights_ + size_t(r) * kIndexHeads,
                                   ranks_, start, n, l.ctx);
        l.record(scores, "index_scores");
      }
      l.record(select_tokens(l.q, ranks_, selected_, start, n, l.ctx), "index_select");
    }
    auto *queries = query_ + size_t(r) * kHeads * kDim;
    auto *result = result_ + size_t(r) * kHeads * kDim;
    auto *selection = sparse ? selected_ : nullptr;
    if (kv_mode_ == arch::nemochonk::KvMode::int4)
      int4_.slice(slot, l.ctx).attend(l.q, queries, selection, start, n, partials_, result, l.events, head_mode_);
    else if (kv_mode_ == arch::nemochonk::KvMode::int8_v4)
      packed_.slice(slot, l.ctx).attend(l.q, queries, selection, start, n, partials_, result, l.events, head_mode_);
    else
      attend_heads<1>(l.q, queries, half_.slice(slot, l.ctx), selection, start, n, partials_, result, l.events);
    r += n;
  }
  if (kv_mode_ == arch::nemochonk::KvMode::int4)
    l.record(rotate_256_inplace<true>(l.q, result_, rows * kHeads), "y_unrot");
  l.mv("attn_output.weight", result_, out, rows);
}

void Attention::step_batch(Layer &l, const float *x, float *out, const int *slots, const int *positions, int n_seqs) {
  if (&l != owner_ || n_seqs < 1 || n_seqs > slots_ || n_seqs > l.capacity)
    throw std::out_of_range("attention batch size");
  bool any_sparse = false;
  uint32_t seen = 0;
  for (int r = 0; r < n_seqs; ++r) {
    const int sl = slots[r], p = positions[r];
    if (sl < 0 || sl >= slots_ || (seen & (1u << sl)) || p != next_[size_t(sl)] || p >= l.ctx)
      throw std::out_of_range("attention batch slot/position");
    seen |= (1u << sl);
    any_sparse = any_sparse || (p >= kTop);
  }
  // Batched dense projections across all active users (shared weights read once).
  l.mv("attn_k.weight", x, key_, n_seqs);
  l.mv("attn_v.weight", x, value_, n_seqs);
  l.mv("indexer.attn_k.weight", x, index_key_, n_seqs);
  l.mv("attn_q.weight", x, query_, n_seqs);
  if (kv_mode_ == arch::nemochonk::KvMode::int4)
    l.record(rotate_256_inplace<false>(l.q, query_, n_seqs * kHeads), "q_rot");
  if (any_sparse) {
    layer_norm<kChannels>(l.q, x, l.param("indexer.q_norm.weight"), l.param("indexer.q_norm.bias"), normal_, n_seqs);
    l.mv("indexer.attn_q_b.weight", normal_, index_query_, n_seqs);
    l.mv("indexer.proj.weight", x, head_weights_, n_seqs);
  }
  // Per-slot append + sparse select + attend (each slot has its own context length).
  for (int r = 0; r < n_seqs; ++r) {
    const int sl = slots[r], p = positions[r];
    append_projected(l, key_ + size_t(r) * kDim, value_ + size_t(r) * kDim, index_key_ + size_t(r) * kIndexDim, sl, p,
                     1);
    const size_t slot_base = size_t(sl) * size_t(l.ctx);
    const bool sparse = p >= kTop;
    if (sparse) {
      if (kv_mode_ == arch::nemochonk::KvMode::int4) {
        auto scores = index_scores_fp8(l.q, index_query_ + size_t(r) * kIndexHeads * kIndexDim,
                                       index_fp8_ + slot_base * kIndexDim, index_scale_ + slot_base,
                                       head_weights_ + size_t(r) * kIndexHeads, ranks_, p, 1, l.ctx);
        l.record(scores, "index_scores");
      } else {
        auto scores = index_scores(l.q, index_query_ + size_t(r) * kIndexHeads * kIndexDim,
                                   index_keys_ + slot_base * kIndexDim, head_weights_ + size_t(r) * kIndexHeads,
                                   ranks_, p, 1, l.ctx);
        l.record(scores, "index_scores");
      }
      l.record(select_tokens(l.q, ranks_, selected_, p, 1, l.ctx), "index_select");
    }
    auto *queries = query_ + size_t(r) * kHeads * kDim;
    auto *result = result_ + size_t(r) * kHeads * kDim;
    auto *selection = sparse ? selected_ : nullptr;
    if (kv_mode_ == arch::nemochonk::KvMode::int4)
      int4_.slice(sl, l.ctx).attend(l.q, queries, selection, p, 1, partials_, result, l.events, head_mode_);
    else if (kv_mode_ == arch::nemochonk::KvMode::int8_v4)
      packed_.slice(sl, l.ctx).attend(l.q, queries, selection, p, 1, partials_, result, l.events, head_mode_);
    else
      attend_heads<1>(l.q, queries, half_.slice(sl, l.ctx), selection, p, 1, partials_, result, l.events);
  }
  if (kv_mode_ == arch::nemochonk::KvMode::int4)
    l.record(rotate_256_inplace<true>(l.q, result_, n_seqs * kHeads), "y_unrot");
  l.mv("attn_output.weight", result_, out, n_seqs);
}

std::vector<std::pair<char *, size_t>> Attention::kv_pieces(int slot, int tokens) const {
  if (slot < 0 || slot >= slots_ || tokens < 0 || tokens > owner_->ctx)
    throw std::out_of_range("attention kv_pieces range");
  std::vector<std::pair<char *, size_t>> out;
  if (tokens == 0)
    return out;
  const size_t n = size_t(tokens);
  const size_t base = size_t(slot) * size_t(owner_->ctx);
  if (kv_mode_ == arch::nemochonk::KvMode::int4) {
    auto s = int4_.slice(slot, owner_->ctx);
    out.push_back({reinterpret_cast<char *>(s.keys), n * 128});
    out.push_back({reinterpret_cast<char *>(s.values), n * 128});
    out.push_back({reinterpret_cast<char *>(s.ks), n * 4 * sizeof(Int4KV::bf16)});
    out.push_back({reinterpret_cast<char *>(s.vs), n * 4 * sizeof(Int4KV::bf16)});
    out.push_back({reinterpret_cast<char *>(index_fp8_ + base * kIndexDim), n * kIndexDim});
    out.push_back({reinterpret_cast<char *>(index_scale_ + base), n * sizeof(float)});
  } else if (kv_mode_ == arch::nemochonk::KvMode::int8_v4) {
    auto s = packed_.slice(slot, owner_->ctx);
    out.push_back({reinterpret_cast<char *>(s.keys), n * kDim});
    out.push_back({reinterpret_cast<char *>(s.values), n * 128});
    out.push_back({reinterpret_cast<char *>(s.ks), n * sizeof(float)});
    out.push_back({reinterpret_cast<char *>(s.vs), n * 8 * sizeof(PackedKV::bf16)});
    out.push_back({reinterpret_cast<char *>(index_keys_ + base * kIndexDim), n * kIndexDim * sizeof(sycl::half)});
  } else {
    auto s = half_.slice(slot, owner_->ctx);
    out.push_back({reinterpret_cast<char *>(s.keys), n * kDim * sizeof(sycl::half)});
    out.push_back({reinterpret_cast<char *>(s.values), n * kDim * sizeof(sycl::half)});
    out.push_back({reinterpret_cast<char *>(index_keys_ + base * kIndexDim), n * kIndexDim * sizeof(sycl::half)});
  }
  return out;
}

void Attention::copy_kv_d2d(int dst_slot, int src_slot, int tokens) {
  if (dst_slot < 0 || dst_slot >= slots_ || src_slot < 0 || src_slot >= slots_ || tokens < 0 || tokens > owner_->ctx)
    throw std::out_of_range("attention copy_kv_d2d range");
  if (dst_slot != src_slot && tokens > 0) {
    const auto sp = kv_pieces(src_slot, tokens);
    const auto dp = kv_pieces(dst_slot, tokens);
    for (size_t i = 0; i < sp.size(); ++i)
      owner_->q.memcpy(dp[i].first, sp[i].first, sp[i].second);
  }
  next_[size_t(dst_slot)] = tokens;
}

} // namespace xenithium::nemochonk
