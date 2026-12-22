#include "prefill_trace.hpp"
#include "experts.hpp"
#include "layer.hpp"

#include <openssl/evp.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "xenithium/kernels/tile/w4_tile.hpp"
#include "xenithium/kernels/tile/dpas_int8.hpp"

namespace xenithium::nemochonk {
namespace {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;
constexpr int kLatent = 768, kHidden = 4096, kRoutes = 10, kExperts = 512;
constexpr int kGroup = kernels::kW4Group, kWidth = kernels::kW4Width;
constexpr size_t kScales = kLatent * kHidden / kGroup; // one expert, one projection
constexpr size_t kCodes = kLatent * kHidden / 2;
constexpr size_t kRecord = 2 + kGroup / 2;
constexpr size_t kExpertBytes = kScales * kRecord;
static_assert(kGroup == 128 && kWidth == 16 && kExpertBytes * kExperts == 792ull * 1024 * 1024);

struct Matrix {
  uint8_t *codes;
  sycl::half *scales;
};

void checked(bool ok, const char *why, const std::string &file) {
  if (!ok)
    throw std::runtime_error("NemoChonk experts: " + std::string(why) + ": " + file);
}

void upload(sycl::queue &q, Matrix dst, int n, int k, const std::string &file, const std::string &hash,
            sycl::queue *other, Matrix peer, bool whole) {
  // A stack contains 512 matrices in expert order. One 66-byte group in
  // each logical row is an FP16 scale followed by 64 signed nibble pairs.
  constexpr int batch = 8;
  static_assert((kExperts / 2) % batch == 0);
  std::ifstream f(file, std::ios::binary);
  checked(bool(f), "open", file);
  checked(hash.size() == 64, "expected SHA-256", file);
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> md(EVP_MD_CTX_new(), EVP_MD_CTX_free);
  checked(md && EVP_DigestInit_ex(md.get(), EVP_sha256(), nullptr) == 1, "SHA-256 init", file);
  std::vector<uint8_t> raw(batch * kExpertBytes), codes(batch * kCodes);
  std::vector<uint16_t> scales(batch * kScales);
  std::vector<uint32_t> words(kCodes / 4);
  const int ranks = other && !whole ? 2 : 1, local_n = n / ranks;
  const size_t local_codes = kCodes / ranks, local_scales = kScales / ranks;
  for (int base = 0; base < kExperts; base += batch) {
    checked(bool(f.read(reinterpret_cast<char *>(raw.data()), raw.size())), "truncated stack", file);
    checked(EVP_DigestUpdate(md.get(), raw.data(), raw.size()) == 1, "SHA-256 update", file);
    for (int i = 0; i < batch; ++i) {
      for (int row = 0; row < n; ++row) {
        for (int g = 0; g < k / kGroup; ++g) {
          const auto *p = raw.data() + i * kExpertBytes + (row * (k / kGroup) + g) * kRecord;
          const size_t rank = row / local_n;
          std::memcpy(&scales[(rank * batch + i) * local_scales + g * local_n + row % local_n], p, 2);
          // Signed two's complement to B-Line's offset-8 nibbles, once.
          for (int j = 0; j < kGroup / 8; ++j) {
            uint32_t v;
            std::memcpy(&v, p + 2 + 4 * j, 4);
            words[row * (k / 8) + g * (kGroup / 8) + j] = v ^ 0x88888888u;
          }
        }
      }
      for (int rank = 0; rank < ranks; ++rank)
        kernels::pack_w4_ct_rows(words.data() + rank * local_codes / 4, local_n, k, 0, local_n,
                                 codes.data() + (rank * batch + i) * local_codes);
    }
    for (int rank = 0; rank < ranks; ++rank) {
      // Whole-expert placement never splits a load batch. Keep reading
      // and hashing the original stack in file order in both layouts.
      const bool remote = whole ? base >= kExperts / 2 : rank != 0;
      const int first = whole ? base % (kExperts / 2) : base;
      auto target = remote ? peer : dst;
      auto &queue = remote ? *other : q;
      queue.memcpy(target.codes + first * local_codes, codes.data() + rank * batch * local_codes,
                   batch * local_codes).wait_and_throw();
      queue.memcpy(target.scales + first * local_scales, scales.data() + rank * batch * local_scales,
                   batch * local_scales * 2).wait_and_throw();
    }
  }
  std::array<uint8_t, 32> digest{};
  unsigned size = 0;
  checked(f.peek() == EOF && !f.bad(), "unexpected end or trailing bytes", file);
  checked(EVP_DigestFinal_ex(md.get(), digest.data(), &size) == 1 && size == digest.size(), "SHA-256 final", file);
  constexpr char hex[] = "0123456789abcdef";
  for (unsigned i = 0; i < size; ++i) {
    checked(hex[digest[i] >> 4] == hash[2 * i] && hex[digest[i] & 15] == hash[2 * i + 1], "SHA-256 mismatch", file);
  }
}

// One dispatch for all ten routes. Each ESIMD group owns one (route,16
// output columns) tile. Match the one-row W4A16 B-Line DPAS body, including
// the deterministic group split and the order of the FP32 partial sums.
// With whole experts the rank check is uniform across the work-group.
// Narrow batches can skip sorting and use one accumulator per route.
template <bool Up, bool Whole = false>
sycl::event project(sycl::queue &q, Matrix w, const int *ids, const float *latent, const bf16 *hidden, float *out,
                    int rows = 1, int side = 0) {
  constexpr int n = Up ? kHidden : kLatent;
  constexpr int k = Up ? kLatent : kHidden;
  constexpr int tiles = n / kWidth, groups = k / kGroup;
  constexpr int split = kernels::w4a16_ksplit_for(n, k, kernels::kW4MinWorkItems);
  return q.parallel_for(
      sycl::nd_range<1>(rows * kRoutes * tiles * split, split), [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
        esimd::slm_init<split * kWidth * sizeof(float)>();
        const int index = static_cast<int>(it.get_group(0));
        const int route = index / tiles, tile = index % tiles;
        const int part = static_cast<int>(it.get_local_id(0));
        const int expert = ids[route];
        // Never index beyond a stack if the upstream router is corrupt.
        const bool valid = static_cast<unsigned>(expert) < kExperts;
        if constexpr (Whole) {
          if (!valid || expert / (kExperts / 2) != side)
            return;
        }
        const size_t e = valid ? (Whole ? expert % (kExperts / 2) : expert) : 0;
        esimd::simd<float, kWidth> acc(0.f);
        for (int g = part * groups / split; g < (part + 1) * groups / split; ++g) {
          const auto raw = kernels::w4::load_block(w.codes + e * kCodes + (g * tiles + tile) * kernels::kW4BlockBytes);
          const esimd::simd<float, kWidth> scale =
              esimd::block_load<sycl::half, kWidth>(w.scales + e * kScales + g * n + tile * kWidth);
          esimd::simd<bf16, kGroup> x;
          if constexpr (Up) {
            const int row = Whole ? route / kRoutes : 0;
            x = esimd::simd<bf16, kGroup>(esimd::block_load<float, kGroup>(latent + row * k + g * kGroup));
          } else {
            x = esimd::block_load<bf16, kGroup>(hidden + route * k + g * kGroup);
          }
          kernels::w4::apply_scale<1>(acc, kernels::w4::group_dot<1>(raw, x), scale);
        }
        esimd::slm_block_store<float, kWidth>(part * kWidth * sizeof(float), acc);
        esimd::barrier();
        if (part == 0) {
          esimd::simd<float, kWidth> total(0.f);
#pragma unroll
          for (int j = 0; j < split; ++j)
            total += esimd::slm_block_load<float, kWidth>(j * kWidth * sizeof(float));
          if (!valid)
            total = std::numeric_limits<float>::quiet_NaN();
          total.copy_to(out + index * kWidth);
        }
      });
}

// A bin contains routes to just one expert. Slot order within
// the bin has no effect on the final sum, which uses original route order.
constexpr int max_bin = 32;

// Parallelize over experts *and* routes for wide prompts. A work-group
// reserves a contiguous interval of bins once. The order of those intervals
// is immaterial because both projections write the original route slots.
sycl::event prompt_bins(sycl::queue &q, const int *ids, int rows, int *bins, unsigned *occupancy, int width, int rank) {
  constexpr int wg = 128;
  const int total = rows * kRoutes;
  q.memset(bins, 0, sizeof(int));
  return q.parallel_for(sycl::nd_range<1>(kExperts * wg, wg), [=](sycl::nd_item<1> it) {
    const int expert = it.get_group(0), lane = it.get_local_id(0);
    if (!occupancy && rank >= 0 && expert / (kExperts / 2) != rank)
      return;
    int matches = 0;
    for (int i = lane; i < total; i += wg)
      matches += ids[i] == expert;
    const auto group = it.get_group();
    const int count = sycl::reduce_over_group(group, matches, sycl::plus<int>());
    if (!count)
      return;
    if (!lane && occupancy) {
      auto *hist = occupancy + (kExperts + expert) * max_bin;
      hist[width - 1] += count / width;
      if (count % width)
        ++hist[count % width - 1];
    }
    if (rank >= 0 && expert / (kExperts / 2) != rank)
      return;
    const int length = (count + width - 1) / width;
    int first = 0;
    if (!lane) {
      sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                       sycl::access::address_space::global_space> cursor(*bins);
      first = cursor.fetch_add(length);
    }
    int *dst = bins + 1 + sycl::group_broadcast(group, first, 0) * width;
    int j = sycl::exclusive_scan_over_group(group, matches, sycl::plus<int>());
    if (matches)
      for (int i = lane; i < total; i += wg)
        if (ids[i] == expert)
          dst[j++] = i;
    if (count + lane < length * width)
      dst[count + lane] = -1;
  });
}

sycl::event make_bins(sycl::queue &q, const int *ids, int rows, int *bins, unsigned *occupancy, int bin_rows, int rank) {
  if (rows > 128)
    return prompt_bins(q, ids, rows, bins, occupancy, bin_rows, rank);
  return q.parallel_for(sycl::nd_range<1>(kExperts, kExperts), [=](sycl::nd_item<1> it) {
    int e = it.get_local_id(0), count = 0;
    for (int i = 0; i < rows * kRoutes; ++i)
      count += ids[i] == e;
    // One writer per expert on an in-order queue. Keep narrow
    // batches (verification or prefill tails) separate from wide prefill.
    if (occupancy && count) {
      auto *hist = occupancy + ((rows > 4 ? kExperts : 0) + e) * max_bin;
      hist[bin_rows - 1] += count / bin_rows;
      if (count % bin_rows)
        ++hist[count % bin_rows - 1];
    }
    if (rank >= 0 && e / (kExperts / 2) != rank)
      count = 0;
    int n = (count + bin_rows - 1) / bin_rows;
    int start = sycl::exclusive_scan_over_group(it.get_group(), n, sycl::plus<int>());
    if (e == kExperts - 1)
      bins[0] = start + n;
    if (!n)
      return;
    auto *slots = bins + 1 + start * bin_rows;
    int j = 0;
    for (int i = 0; i < rows * kRoutes; ++i)
      if (ids[i] == e)
        slots[j++] = i;
    while (j < n * bin_rows)
      slots[j++] = -1;
  });
}

// Reuse each packed 16-column tile across the routes in one bin. The
// single-token kernel and this kernel split K and sum partials identically.
template <int Bin, bool Up, bool Tiered, bool Shard, bool Whole>
sycl::event project_tile(sycl::queue &q, Matrix w, const int *ids, const int *bins, int rows, const float *latent,
                         const bf16 *hidden, float *out) {
  constexpr int ranks = Shard ? 2 : 1;
  constexpr int n = (Up ? kHidden : kLatent) / ranks, k = Up ? kLatent : kHidden;
  constexpr int tiles = n / kWidth, groups = k / kGroup, width = Bin * kWidth;
  constexpr int split = kernels::w4a16_ksplit_for(n * ranks, k, kernels::kW4MinWorkItems);
  // Each expert contributes at most one partial bin. Avoid launching
  // tens of thousands of empty tiles per projection without a readback.
  const int routes = rows * kRoutes, owners = Whole ? kExperts / 2 : kExperts;
  const int limit = std::min(routes, routes / Bin + owners);
  return q.parallel_for(
      sycl::nd_range<1>(limit * tiles * split, split), [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
        esimd::slm_init<split * width * sizeof(float)>();
        const int idx = it.get_group(0), tile = idx % tiles, bin = idx / tiles;
        if (bin >= bins[0])
          return;
        const int part = it.get_local_id(0);
        const int *slots = bins + 1 + bin * Bin;
        static_assert(!(Whole && Shard));
        const size_t e = Whole ? ids[slots[0]] % (kExperts / 2) : ids[slots[0]];
        // The whole work-group agrees on the live slots. Preserve K-splits,
        // the partial sum order and route slot order at every width.
        auto project_rows = [&]<int M>() SYCL_ESIMD_FUNCTION {
          // One packed weight load per group. DPAS consumes up to eight
          // rows at once, so 32 routes can reuse a block in four passes.
          constexpr int R = M > 8 ? 8 : M;
          constexpr int span = M * kWidth, chunk = R * kWidth;
          constexpr int block = M > 4 ? 4 * kWidth : span;
          esimd::simd<float, span> acc(0.f);
          for (int g = part * groups / split; g < (part + 1) * groups / split; ++g) {
            auto raw = kernels::w4::load_block(w.codes + e * (kCodes / ranks) + (g * tiles + tile) * kernels::kW4BlockBytes);
            esimd::simd<float, kWidth> scale =
                esimd::block_load<sycl::half, kWidth>(w.scales + e * (kScales / ranks) + g * n + tile * kWidth);
#pragma unroll
            for (int first = 0; first < M; first += R) {
              esimd::simd<bf16, R * kGroup> x;
#pragma unroll
              for (int r = 0; r < R; ++r) {
                const int slot = slots[first + r];
                const int route = slot < 0 ? slots[0] : slot;
                if constexpr (Up)
                  x.template select<kGroup, 1>(r * kGroup) = esimd::simd<bf16, kGroup>(
                      esimd::block_load<float, kGroup>(latent + (route / kRoutes) * k + g * kGroup));
                else {
                  constexpr int local_k = k / ranks;
                  const int offset = (g * kGroup / local_k * rows * kRoutes + route) * local_k + g * kGroup % local_k;
                  x.template select<kGroup, 1>(r * kGroup) = esimd::block_load<bf16, kGroup>(hidden + offset);
                }
              }
              esimd::simd<float, chunk> a = acc.template select<chunk, 1>(first * kWidth);
              kernels::w4::apply_scale<R>(a, kernels::w4::group_dot<R>(raw, x), scale);
              acc.template select<chunk, 1>(first * kWidth) = a;
            }
          }
#pragma unroll
          for (int off = 0; off < span; off += block)
            esimd::slm_block_store<float, block>((part * span + off) * sizeof(float),
                                                  acc.template select<block, 1>(off).read());
          esimd::barrier();
          if (!part) {
#pragma unroll
            for (int off = 0; off < span; off += block) {
              esimd::simd<float, block> total(0.f);
#pragma unroll
              for (int j = 0; j < split; ++j)
                total += esimd::slm_block_load<float, block>((j * span + off) * sizeof(float));
#pragma unroll
              for (int r = 0; r < block / kWidth; ++r) {
                int slot = slots[off / kWidth + r];
                if (slot >= 0) {
                  esimd::simd<float, kWidth> v = total.template select<kWidth, 1>(kWidth * r);
                  v.copy_to(out + slot * n + tile * kWidth);
                }
              }
            }
          }
        };
        if constexpr (Bin == 32) {
          if (slots[16] >= 0)
            return project_rows.template operator()<32>();
        }
        if constexpr (Bin >= 16) {
          if (slots[8] >= 0)
            return project_rows.template operator()<16>();
        }
        if constexpr (Bin >= 8) {
          if (slots[4] >= 0)
            return project_rows.template operator()<8>();
        }
        if constexpr (Tiered || Bin > 4) {
          if (slots[1] < 0)
            project_rows.template operator()<1>();
          else if (slots[2] < 0)
            project_rows.template operator()<2>();
          else
            project_rows.template operator()<4>();
        } else {
          project_rows.template operator()<4>();
        }
      });
}

// Call-major grouped prefill kernel for 16-row bins: each work item owns a (bin, 16-column
// tile, k part). Every 16-k call widens its INT4 block once and feeds two 8-row DPAS
// chains: the packed weights are widened once per bin instead of once per 8-row chunk,
// and the live rows of the bin pick the chain shape (R = 8 / 10 / 12 / 16) so a 10-route
// bin computes no more rows than its live routes. A rows are gathered by the bin's route
// slots (latent F32 or hidden BF16); results are stored back to the same slots.
template <bool Up>
sycl::event project_call16(sycl::queue &q, Matrix w, const int *ids, const int *bins, int rows, const float *latent,
                           const bf16 *hidden, float *out) {
  constexpr int n = Up ? kHidden : kLatent, k = Up ? kLatent : kHidden;
  constexpr int tiles = n / kWidth, groups = k / kGroup, Bin = 16;
  constexpr int ks0 = kernels::w4a16_ksplit_for(n, k, kernels::kW4MinWorkItems);
  constexpr int split = (ks0 > 0 && groups % ks0 == 0) ? ks0 : ((ks0 > 1 && groups % (ks0 / 2) == 0) ? ks0 / 2 : 1);
  const int routes = rows * kRoutes, owners = kExperts;
  const int limit = std::min(routes, routes / Bin + owners);
  return q.parallel_for(
      sycl::nd_range<1>(static_cast<size_t>(limit) * tiles * split, split),
      [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
        esimd::slm_init<split * Bin * kWidth * sizeof(float)>();
        const int idx = static_cast<int>(it.get_group(0)), tile = idx % tiles, bin = idx / tiles;
        if (bin >= bins[0])
          return;
        const int part = static_cast<int>(it.get_local_id(0));
        const int *slots = bins + 1 + bin * Bin;
        if (slots[0] < 0)
          return;
        const size_t e = ids[slots[0]];
        int live = 0;
        while (live < Bin && slots[live] >= 0)
          ++live;
        auto run = [&]<int R>() SYCL_ESIMD_FUNCTION {
          constexpr int R2 = R - 8;
          esimd::simd<float, R * kWidth> acc(0.f);
          for (int g = part * groups / split; g < (part + 1) * groups / split; ++g) {
            const auto raw = kernels::w4::load_block(w.codes + e * kCodes + (g * tiles + tile) * kernels::kW4BlockBytes);
            const esimd::simd<float, kWidth> scale =
                esimd::block_load<sycl::half, kWidth>(w.scales + e * kScales + g * n + tile * kWidth);
            esimd::simd<float, 8 * kWidth> s0(0.f);
            esimd::simd<float, (R2 > 0 ? R2 : 1) * kWidth> s1(0.f);
            for (int j = 0; j < kernels::w4::kCalls; ++j) {
              const auto b = kernels::w4::call_codes(raw, j);
              const int kk = g * kGroup + j * kernels::w4::kKPerCall;
              esimd::simd<bf16, 8 * kernels::w4::kKPerCall> a0;
#pragma unroll
              for (int r = 0; r < 8; ++r) {
                const int slot = slots[r];
                const int route = slot < 0 ? slots[0] : slot;
                if constexpr (Up)
                  a0.template select<kernels::w4::kKPerCall, 1>(r * kernels::w4::kKPerCall) =
                      esimd::simd<bf16, kernels::w4::kKPerCall>(
                          esimd::block_load<float, kernels::w4::kKPerCall>(latent + (route / kRoutes) * k + kk));
                else
                  a0.template select<kernels::w4::kKPerCall, 1>(r * kernels::w4::kKPerCall) =
                      esimd::block_load<bf16, kernels::w4::kKPerCall>(hidden + route * k + kk);
              }
              s0 = kernels::w4::xmx::dpas<8, 8, float, float, bf16, bf16>(s0, b, a0);
              if constexpr (R2 > 0) {
                esimd::simd<bf16, R2 * kernels::w4::kKPerCall> a1;
#pragma unroll
                for (int r = 0; r < R2; ++r) {
                  const int slot = slots[8 + r];
                  const int route = slot < 0 ? slots[0] : slot;
                  if constexpr (Up)
                    a1.template select<kernels::w4::kKPerCall, 1>(r * kernels::w4::kKPerCall) =
                        esimd::simd<bf16, kernels::w4::kKPerCall>(
                            esimd::block_load<float, kernels::w4::kKPerCall>(latent + (route / kRoutes) * k + kk));
                  else
                    a1.template select<kernels::w4::kKPerCall, 1>(r * kernels::w4::kKPerCall) =
                        esimd::block_load<bf16, kernels::w4::kKPerCall>(hidden + route * k + kk);
                }
                s1 = kernels::w4::xmx::dpas<8, R2, float, float, bf16, bf16>(s1, b, a1);
              }
            }
#pragma unroll
            for (int row = 0; row < 8; ++row)
              acc.template select<kWidth, 1>(row * kWidth) += s0.template select<kWidth, 1>(row * kWidth) * scale;
            if constexpr (R2 > 0) {
#pragma unroll
              for (int row = 0; row < R2; ++row)
                acc.template select<kWidth, 1>((8 + row) * kWidth) += s1.template select<kWidth, 1>(row * kWidth) * scale;
            }
          }
          if constexpr (split == 1) {
            for (int row = 0; row < R; ++row) {
              const int slot = slots[row];
              if (slot >= 0) {
                const esimd::simd<float, kWidth> o = acc.template select<kWidth, 1>(row * kWidth);
                o.copy_to(out + static_cast<size_t>(slot) * n + tile * kWidth);
              }
            }
          } else {
            esimd::slm_block_store<float, R * kWidth>(static_cast<uint32_t>(part * R * kWidth * sizeof(float)), acc);
            esimd::barrier();
            for (int row = part; row < R; row += split) {
              const int slot = slots[row];
              if (slot < 0)
                continue;
              esimd::simd<float, kWidth> sum(0.f);
#pragma unroll
              for (int p = 0; p < split; ++p)
                sum += esimd::slm_block_load<float, kWidth>(
                    static_cast<uint32_t>((p * R * kWidth + row * kWidth) * sizeof(float)));
              sum.copy_to(out + static_cast<size_t>(slot) * n + tile * kWidth);
            }
          }
        };
        if (live <= 8)
          run.template operator()<8>();
        else if (live <= 10)
          run.template operator()<10>();
        else if (live <= 12)
          run.template operator()<12>();
        else
          run.template operator()<16>();
      });
}

template <bool Up, bool Tiered, bool Shard = false, bool Whole = false>
sycl::event project_bins(int width, sycl::queue &q, Matrix w, const int *ids, const int *bins, int rows,
                         const float *latent, const bf16 *hidden, float *out) {
  if constexpr (!Shard && !Whole) {
    if (width == 16)
      return project_call16<Up>(q, w, ids, bins, rows, latent, hidden, out);
  }
  if (width == 32)
    return project_tile<32, Up, true, Shard, Whole>(q, w, ids, bins, rows, latent, hidden, out);
  if (width == 16)
    return project_tile<16, Up, true, Shard, Whole>(q, w, ids, bins, rows, latent, hidden, out);
  if (width == 8)
    return project_tile<8, Up, true, Shard, Whole>(q, w, ids, bins, rows, latent, hidden, out);
  return project_tile<4, Up, Tiered, Shard, Whole>(q, w, ids, bins, rows, latent, hidden, out);
}
// Packed INT4 stays resident. Widen two offset-binary pairs into each
// signed VNNI dword in registers, so no expanded weight cache is needed.
template <int M>
inline esimd::simd<int, M * 16> dot8(esimd::simd<uint8_t, 1024> raw,
                                     esimd::simd<int8_t, M * 128> x) SYCL_ESIMD_FUNCTION {
  esimd::simd<int, M * 16> dot(0);
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    esimd::simd<int8_t, 512> w;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        esimd::simd<uint8_t, 16> b = raw.template select<16, 1>(c * 256 + j * 32 + pair * 16);
        w.template select<16, 4>(64 * j + 2 * pair) = (b & 15) - 8;
        w.template select<16, 4>(64 * j + 2 * pair + 1) = (b >> 4) - 8;
      }
    }
    esimd::simd<int8_t, M * 32> a;
#pragma unroll
    for (int r = 0; r < M; ++r)
      a.template select<32, 1>(r * 32) = x.template select<32, 1>(r * 128 + c * 32);
    dot = dpas::accumulate<M>(dot, w, a);
  }
  return dot;
}

struct ExpertA8 {
  int8_t *codes = nullptr;
  float *scales = nullptr;
  template <bool Up>
  sycl::event project(sycl::queue &q, Matrix w, const int *ids, const int *bins, int rows, int width,
                      const float *latent, const bf16 *hidden, float *out, int ranks, int side, KernelTimes *stats) {
    constexpr int k = Up ? kLatent : kHidden, groups = k / kGroup;
    const int n = (Up ? kHidden : kLatent) / ranks, tiles = n / 16;
    const int count = rows * kRoutes;
    auto *a = codes;
    auto *s = scales;
    // Preserve the two-plane layout of a TP down projection. Skip
    // uninitialised remote hidden slots in whole-expert placement.
    auto quant = q.parallel_for(sycl::nd_range<1>((Up ? rows : count) * k, kGroup), [=](sycl::nd_item<1> it) {
      const int i = it.get_global_linear_id();
      if (!Up && side >= 0 && ids[i / k] / 256 != side)
        return;
      float x = Up ? float(bf16(latent[i])) : float(hidden[i]);
      float peak = sycl::reduce_over_group(it.get_group(), sycl::fabs(x), sycl::maximum<float>());
      float step = peak / 127.f;
      if (!it.get_local_linear_id())
        s[i / kGroup] = step;
      a[i] = step > 0 ? int8_t(sycl::clamp(sycl::rint(x / step), -127.f, 127.f)) : 0;
    });
    if (stats)
      stats->add(quant, "expert_quant");
    return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(count) * tiles, 1),
                          [=](sycl::nd_item<1> item) [[intel::sycl_explicit_simd]] {
      int bin = static_cast<int>(item.get_group(0)) / tiles, tile = static_cast<int>(item.get_group(0)) % tiles;
      if (bin >= bins[0])
        return;
      const int *slots = bins + 1 + bin * width;
      const size_t e = side < 0 ? ids[slots[0]] : ids[slots[0]] % 256;
      auto run = [&]<int M>(int first) SYCL_ESIMD_FUNCTION {
        esimd::simd<float, M * 16> acc(0.f);
        for (int g = 0; g < groups; ++g) {
          esimd::simd<int8_t, M * kGroup> x;
          esimd::simd<float, M> scale;
#pragma unroll
          for (int r = 0; r < M; ++r) {
            int slot = slots[first + r];
            int route = slot < 0 ? slots[0] : slot;
            int plane = groups / ranks;
            int index = Up ? route / kRoutes * groups + g : (g / plane * count + route) * plane + g % plane;
            x.template select<kGroup, 1>(r * kGroup) = esimd::block_load<int8_t, kGroup>(a + index * kGroup);
            scale[r] = s[index];
          }
          auto raw = kernels::w4::load_block(w.codes + e * (kCodes / ranks) + (g * tiles + tile) * 1024);
          auto dot = dot8<M>(raw, x);
          esimd::simd<float, 16> ws =
              esimd::block_load<sycl::half, 16>(w.scales + e * (kScales / ranks) + g * n + tile * 16);
#pragma unroll
          for (int r = 0; r < M; ++r) {
            esimd::simd<float, 16> v = dot.template select<16, 1>(r * 16).read();
            // Fix the contraction order across singleton and full DPAS
            // tiles. Changing a later row must not perturb an earlier one.
            const esimd::simd<float, 16> scaled = v * float(scale[r]);
            auto sum = acc.template select<16, 1>(r * 16);
            sum = esimd::simd<float, 16>(__builtin_elementwise_fma(scaled.data(), ws.data(), sum.read().data()));
          }
        }
#pragma unroll
        for (int r = 0; r < M; ++r) {
          int slot = slots[first + r];
          if (slot >= 0)
            acc.template select<16, 1>(r * 16).read().copy_to(out + slot * n + tile * 16);
        }
      };
      for (int first = 0; first < width && slots[first] >= 0; first += 8) {
        if (width > 4 && slots[first + 4] >= 0)
          run.template operator()<8>(first);
        else if (slots[first + 2] >= 0)
          run.template operator()<4>(first);
        else if (slots[first + 1] >= 0)
          run.template operator()<2>(first);
        else
          run.template operator()<1>(first);
      }
    });
  }
};
} // namespace

struct Experts::Impl {
  sycl::queue q;
  std::array<void *, 13> allocations{};
  ExpertA8 a8;
  size_t count = 0;
  Matrix up{}, down{};
  int *bins = nullptr;
  unsigned *occupancy = nullptr;
  static constexpr size_t counters = 2 * kExperts * max_bin;
  const int bin_rows = configured_bin_rows();
  const bool direct_ep = std::getenv("XEN_NEMO_DIRECT_EP") &&
                         std::string_view(std::getenv("XEN_NEMO_DIRECT_EP")) == "1";
  const bool bin_stats = std::getenv("XEN_NEMO_BIN_STATS") &&
                         std::string_view(std::getenv("XEN_NEMO_BIN_STATS")) == "1";
  const bool tiered = [] {
    const char *v = std::getenv("XEN_NEMO_TIERS");
    return v && std::string_view(v) == "1";
  }();
  int *ids = nullptr;
  float *input = nullptr;
  float *pre = nullptr;
  bf16 *hidden = nullptr;
  float *values = nullptr;

  explicit Impl(sycl::queue &queue) : q(queue) {
    if (!q.is_in_order())
      throw std::invalid_argument("Experts requires an in-order queue");
  }
  ~Impl() {
    q.wait();
    if (occupancy) {
      try {
        std::array<unsigned, counters> hist{};
        q.memcpy(hist.data(), occupancy, sizeof(hist)).wait_and_throw();
        for (int i = 0; i < 2; ++i) {
          std::array<size_t, max_bin> counts{};
          for (int j = 0; j < kExperts * max_bin; ++j)
            counts[j % max_bin] += hist[i * kExperts * max_bin + j];
          const int limit = i ? bin_rows : 4;
          std::string line;
          for (int j = 0; j < limit; ++j) {
            if (j)
              line += ',';
            line += std::to_string(counts[j]);
          }
          std::fprintf(stderr, "NemoChonk bins rows=%s live_1_to_%d=%s\n", i ? ">4" : "1-4", limit, line.c_str());
        }
      } catch (...) {
        std::fprintf(stderr, "NemoChonk incomplete bin profile\n");
      }
    }
    for (size_t i = 0; i < count; ++i)
      sycl::free(allocations[i], q);
  }
  template <class T> T *allocate(size_t size) {
    auto *ptr = sycl::aligned_alloc_device<T>(4096, size, q);
    if (!ptr)
      throw std::bad_alloc();
    allocations[count++] = ptr;
    return ptr;
  }
  int capacity = kRows;
  void init(int ranks, bool remote, bool whole, StageScratch *pool, bool borrowed = false) {
    if (borrowed)
      capacity = 4;
    if (pool)
      capacity = pool->rows;
    auto work = [&]<class T>(T *&dst, Slot slot, size_t count) {
      dst = pool ? pool->get<T>(q, slot, count) : allocate<T>(count);
    };
    auto matrix = [&] {
      return Matrix{allocate<uint8_t>(kExperts * kCodes / ranks), allocate<sycl::half>(kExperts * kScales / ranks)};
    };
    if (!borrowed) {
      up = matrix();
      down = matrix();
    }
    if (prefill_option("XEN_NEMO_EXPERT_A8")) {
      work(a8.codes, Slot::expert_a8, capacity * kRoutes * kHidden);
      work(a8.scales, Slot::expert_scales, capacity * kRoutes * kHidden / kGroup);
    }
    work(bins, Slot::bins, 1 + capacity * kRoutes * bin_rows);
    work(pre, Slot::pre, capacity * kRoutes * kHidden / (whole ? 1 : ranks));
    work(hidden, Slot::hidden, capacity * kRoutes * kHidden);
    work(values, Slot::values, capacity * kRoutes * kLatent / (remote && !whole ? ranks : 1));
    if (remote) {
      work(ids, Slot::ids, capacity * kRoutes);
      work(input, Slot::input, capacity * kLatent);
    }
  }
};

Experts::Experts(sycl::queue &q, const std::string &up_path, const std::string &down_path, const std::string &up_sha256,
                 const std::string &down_sha256, sycl::queue *peer, bool whole, StageScratch *pool, StageScratch *peer_pool,
                 bool switch_ep)
    : impl_(std::make_unique<Impl>(q)), whole_(peer && whole), switch_ep_(switch_ep) {
  if (switch_ep && !whole_)
    throw std::invalid_argument("expert exchange needs whole-expert placement");
  auto &s = *impl_;
  if (peer) {
    if (peer->get_context() != q.get_context())
      throw std::invalid_argument("TP experts require a shared context");
    peer_ = std::make_unique<Impl>(*peer);
    peer_->init(2, true, whole_, switch_ep ? nullptr : peer_pool, switch_ep);
  }
  if (switch_ep) {
    s.init(1, false, false, pool);
    upload(q, s.up, kHidden, kLatent, up_path, up_sha256, nullptr, {}, false);
    upload(q, s.down, kLatent, kHidden, down_path, down_sha256, nullptr, {}, false);
    return;
  }
  s.init(peer ? 2 : 1, false, whole_, pool);
  upload(q, s.up, kHidden, kLatent, up_path, up_sha256, peer, peer ? peer_->up : Matrix{}, whole_);
  upload(q, s.down, kLatent, kHidden, down_path, down_sha256, peer, peer ? peer_->down : Matrix{}, whole_);
}

void Experts::exchange(Experts &other, sycl::queue &left, sycl::queue &right, uint8_t *tmp_left, uint8_t *tmp_right) {
  if (!switch_ep_ || !other.switch_ep_ || !left.is_in_order() || !right.is_in_order() ||
      left.get_device() != impl_->q.get_device() || right.get_device() != other.impl_->q.get_device() ||
      left.get_device() != other.peer_->q.get_device() || right.get_device() != peer_->q.get_device())
    throw std::logic_error("invalid paired expert owners");
  auto swap = [&](void *a, void *b, size_t bytes) {
    auto *x = static_cast<uint8_t *>(a);
    auto *y = static_cast<uint8_t *>(b);
    for (size_t i = 0; i < bytes; i += exchange_tile) {
      const size_t size = std::min(exchange_tile, bytes - i);
      // Both reads must finish before either source is overwritten. Each
      // in-order queue owns its scratch through the following local copy.
      auto read_y = left.memcpy(tmp_left, y + i, size);
      auto read_x = right.memcpy(tmp_right, x + i, size);
      left.memcpy(x + i, tmp_left, size, read_x);
      right.memcpy(y + i, tmp_right, size, read_y);
    }
  };
  auto upper = [](Matrix m) {
    return Matrix{m.codes + kCodes * 256, m.scales + kScales * 256};
  };
  for (auto field : {&Impl::up, &Impl::down}) {
    auto a = upper((*impl_).*field), b = upper((*other.impl_).*field);
    swap(a.codes, b.codes, kCodes * 256);
    swap(a.scales, b.scales, kScales * 256 * sizeof(sycl::half));
    (*peer_).*field = b;
    (*other.peer_).*field = a;
  }
}

Experts::~Experts() {
  if (peer_) {
    impl_->q.wait();
    peer_->q.wait();
  }
}

void Experts::step(const float *latent, const int *ids, const float *weights, float *out, int rows,
                   KernelTimes *events, KernelTimes *peer_events, bool prefill) {
  const bool distributed = peer_ && !(switch_ep_ && prefill);
  const bool whole = whole_ && distributed;
  if (switch_ep_ && distributed && !peer_->up.codes)
    throw std::logic_error("expert exchange not initialized");
  if (rows < 1 || rows > impl_->capacity || (distributed && rows > peer_->capacity))
    throw std::invalid_argument("bad expert row count");
  auto &s = *impl_;
  auto *pre = s.pre;
  auto *hidden = s.hidden;
  auto *values = s.values;
  const int bin_rows = rows > 4 ? s.bin_rows : 4;
  // Retain the original path for prompt tails and occupancy diagnostics.
  const bool direct = whole && s.direct_ep && !prefill && rows <= 4 && !s.bin_stats && !events && !peer_events;
  if (!direct && (rows > 1 || distributed)) {
    if ((events || s.bin_stats) && !s.occupancy) {
      s.occupancy = s.allocate<unsigned>(Impl::counters);
      s.q.memset(s.occupancy, 0, Impl::counters * sizeof(unsigned));
    }
    auto ev_bins = make_bins(s.q, ids, rows, s.bins, s.occupancy, bin_rows, whole ? 0 : -1);
    if (events)
      events->add(ev_bins, "expert_bins");
  }
  const bool sharded = distributed && !whole;
  if (distributed) {
    auto &p = *peer_;
    const int count = rows * kRoutes;

    if (events) {
      profile_transfer(s.q, ids, p.q, p.ids, count * sizeof(int));
      profile_transfer(s.q, latent, p.q, p.input, rows * kLatent * sizeof(float));
    } else {
      auto ready = s.q.ext_oneapi_submit_barrier();
      peer_copy(PrefillTrace::experts, p.q, p.ids, ids, count * sizeof(int), ready);
      peer_copy(PrefillTrace::experts, p.q, p.input, latent, rows * kLatent * sizeof(float));
    }
    if (!direct) {
      auto peer_bins = make_bins(p.q, p.ids, rows, p.bins, nullptr, bin_rows, whole ? 1 : -1);
      if (peer_events)
        peer_events->add(peer_bins, "expert_bins");
    }
  }
  const bool a8 = prefill && rows > 4 && s.a8.codes;
  auto prompt = [&]<bool Up>(Impl &t, const int *route_ids, const float *input, int side, KernelTimes *stats) {
    return t.a8.project<Up>(t.q, Up ? t.up : t.down, route_ids, t.bins, rows, bin_rows, input, t.hidden,
                            Up ? t.pre : t.values, sharded ? 2 : 1, side, stats);
  };
  if (whole) {
    // Each rank holds both projections of its 256 experts. Bins retain
    // original route slots so no host routing or partial sum is needed.
    auto run = [&](Impl &rank, int side, const int *route_ids, const float *input, KernelTimes *stats) {
      auto up = direct ? project<true, true>(rank.q, rank.up, route_ids, input, nullptr, rank.pre, rows, side)
                : a8 ? prompt.template operator()<true>(rank, route_ids, input, side, stats)
                   : project_bins<true, true, false, true>(bin_rows, rank.q, rank.up, route_ids, rank.bins, rows, input, nullptr,
                                                      rank.pre);
      auto *src = rank.pre;
      auto *dst = rank.hidden;
      auto act = rank.q.parallel_for(sycl::range<1>(rows * kRoutes * kHidden), [=](sycl::id<1> j) {
        if (route_ids[j[0] / kHidden] / (kExperts / 2) == side) {
          float z = 16.0f * sycl::tanh(src[j] * 0.0625f);
          if (z < 0.f)
            z = 0.f;
          dst[j] = bf16(z * z);
        }
      });
      auto down = direct ? project<false, true>(rank.q, rank.down, route_ids, nullptr, rank.hidden, rank.values, rows, side)
                  : a8 ? prompt.template operator()<false>(rank, route_ids, nullptr, side, stats)
                     : project_bins<false, true, false, true>(bin_rows, rank.q, rank.down, route_ids, rank.bins, rows, nullptr,
                                                         rank.hidden, rank.values);
      if (stats) {
        stats->add(up, "expert_up");
        stats->add(act, "expert_act");
        stats->add(down, "expert_down");
      }
      return down;
    };
    auto &p = *peer_;
    run(s, 0, ids, latent, events);
    auto done = run(p, 1, p.ids, p.input, peer_events);
    // The owner has finished using pre by the time this in-order copy
    // executes. Only remote slots are consumed in the ordered sum below.
    const size_t bytes = size_t(rows) * kRoutes * kLatent * sizeof(float);
    if (events)
      profile_transfer(p.q, p.values, s.q, pre, bytes);
    else
      peer_copy(PrefillTrace::experts, s.q, pre, p.values, bytes, done);
  } else if (sharded) {
    // Shard both projections on output channels. Exchange hidden halves
    // before down so every dot product keeps its original K-split and sum.
    auto &p = *peer_;
    const int count = rows * kRoutes;
    const int plane = count * (kHidden / 2);
    auto activate = [&](Impl &t, const int *route_ids, const float *input, bf16 *dst, KernelTimes *stats) {
      auto up = a8 ? prompt.template operator()<true>(t, route_ids, input, -1, stats)
                   : project_bins<true, true, true>(bin_rows, t.q, t.up, route_ids, t.bins, rows, input, nullptr, t.pre);
      if (stats)
        stats->add(up, "expert_up");
      auto *src = t.pre;
      return t.q.parallel_for(sycl::range<1>(plane), [=](sycl::id<1> j) {
        float z = 16.0f * sycl::tanh(src[j] * 0.0625f);
        if (z < 0.f)
          z = 0.f;
        dst[j] = bf16(z * z);
      });
    };
    auto lo = activate(s, ids, latent, s.hidden, events);
    auto hi = activate(p, p.ids, p.input, p.hidden + plane, peer_events);
    if (events) {
      profile_transfer(p.q, p.hidden + plane, s.q, s.hidden + plane, plane * sizeof(bf16));
      profile_transfer(s.q, s.hidden, p.q, p.hidden, plane * sizeof(bf16));
    } else {
      peer_copy(PrefillTrace::experts, s.q, s.hidden + plane, p.hidden + plane, plane * sizeof(bf16), hi);
      peer_copy(PrefillTrace::experts, p.q, p.hidden, s.hidden, plane * sizeof(bf16), lo);
    }
    auto down = a8 ? prompt.template operator()<false>(s, ids, nullptr, -1, events)
                   : project_bins<false, true, true>(bin_rows, s.q, s.down, ids, s.bins, rows, nullptr, s.hidden, s.values);
    auto other = a8 ? prompt.template operator()<false>(p, p.ids, nullptr, -1, peer_events)
                    : project_bins<false, true, true>(bin_rows, p.q, p.down, p.ids, p.bins, rows, nullptr, p.hidden, p.values);
    if (events) {
      events->add(lo, "expert_act");
      events->add(down, "expert_down");
    }
    if (peer_events) {
      peer_events->add(hi, "expert_act");
      peer_events->add(other, "expert_down");
    }
    const int half = count * (kLatent / 2);
    if (events) {
      profile_transfer(p.q, p.values, s.q, s.values + half, half * sizeof(float));
    } else {
      peer_copy(PrefillTrace::experts, s.q, s.values + half, p.values, half * sizeof(float), other);
    }
  } else {
    auto ev_up = a8 ? prompt.template operator()<true>(s, ids, latent, -1, events)
                    : rows == 1 ? project<true>(s.q, s.up, ids, latent, nullptr, pre)
                           : s.tiered ? project_bins<true, true>(bin_rows, s.q, s.up, ids, s.bins, rows, latent, nullptr, pre)
                           : project_bins<true, false>(bin_rows, s.q, s.up, ids, s.bins, rows, latent, nullptr, pre);
    if (events)
      events->add(ev_up, "expert_up");
    // NemoChonk's activation first soft-caps the projection, then applies
    // squared ReLU in FP32. Round only the next projection's input to BF16.
    auto ev_act = s.q.parallel_for(sycl::range<1>(rows * kRoutes * kHidden), [=](sycl::id<1> j) {
      float z = 16.0f * sycl::tanh(pre[j] * 0.0625f);
      if (z < 0.f)
        z = 0.f;
      hidden[j] = bf16(z * z);
    });
    if (events)
      events->add(ev_act, "expert_act");
    auto ev_down = a8 ? prompt.template operator()<false>(s, ids, nullptr, -1, events)
                      : rows == 1 ? project<false>(s.q, s.down, ids, nullptr, hidden, values)
                             : s.tiered ? project_bins<false, true>(bin_rows, s.q, s.down, ids, s.bins, rows, nullptr, hidden, values)
                             : project_bins<false, false>(bin_rows, s.q, s.down, ids, s.bins, rows, nullptr, hidden, values);
    if (events)
      events->add(ev_down, "expert_down");
  }
  auto ev_reduce = s.q.parallel_for(sycl::range<1>(rows * kLatent), [=](sycl::id<1> j) {
    float y = 0;
    const int base = (j[0] / kLatent) * kRoutes;
    // Keep the original multiply-add chain. A predicate on the product
    // changes contraction and can eventually change the greedy trajectory.
    bool valid = true;
    for (int r = 0; r < kRoutes; ++r) {
      const int i = base + r;
      valid = valid && unsigned(ids[i]) < kExperts;
      const int col = j[0] % kLatent;
      const int offset = sharded ? (col / (kLatent / 2) * rows * kRoutes + i) * (kLatent / 2) + col % (kLatent / 2)
                                 : i * kLatent + col;
      const auto *result = whole && ids[i] >= kExperts / 2 ? pre : values;
      y += weights[i] * result[offset];
    }
    out[j] = valid ? y : std::numeric_limits<float>::quiet_NaN();
  });
  if (events)
    events->add(ev_reduce, "expert_reduce");
}

} // namespace xenithium::nemochonk
