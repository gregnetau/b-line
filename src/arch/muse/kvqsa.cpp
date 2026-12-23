// SPDX-License-Identifier: Apache-2.0
// Clean-room Muse-Glimmer-1.5-30B 13-Global-Layer KVQSA Sparse Attention Indexer.
#include "kvqsa.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/gemm/pf_dense.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace xenithium::arch::muse {
namespace {

using bf16 = sycl::ext::oneapi::bfloat16;
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;

class MuseQsaPrefillNormK;
class MuseQsaPrefillPoolK;
class MuseQsaPrefillTailK;
class MuseQsaDecodePrepK;
class MuseQsaDecodeFlushK;
class MuseQsaCommitAcceptedK;
class MuseQsaCommitPoolK;
class MuseQsaScoreBlocks1K;
class MuseQsaScoreXmxK;
class MuseQsaHistNK;
class MuseQsaFindThreshK;
class MuseQsaPackMasksK;
class MuseQsaCompactPagesK;
class MuseQsaMultiPrepK;
class MuseQsaMultiFlushK;
class MuseQsaMultiScoreXmxK;
class MuseQsaMultiHistNK;
class MuseQsaMultiFindThreshK;
class MuseQsaMultiPackMasksK;
class MuseQsaMultiCompactPagesK;
class MuseQsaCommitBatchCopyK;
class MuseQsaCommitBatchPoolK;

// Monotone IEEE-754 non-negative float -> 8-bit bucket [0..255]:
//   sv <= 0.03125 (0x3D000000) -> 0
//   0.03125 .. 1984.0          -> 16 mantissa sub-bins per octave (6.25% width)
//   sv >= 1984.0               -> 255
inline uint32_t score_bin8(float sv) {
  const float s = sycl::fmax(0.0f, sv);
  const uint32_t u = sycl::bit_cast<uint32_t>(s);
  if (u <= 0x3D000000u) return 0u;
  const uint32_t d = (u - 0x3D000000u) >> 19;
  return (d > 255u) ? 255u : d;
}

std::string resolve_qsa_file(const std::string &path) {
  namespace fs = std::filesystem;
  fs::path p(path);
  if (fs::is_regular_file(p)) return p.string();
  if (fs::is_directory(p)) {
    fs::path cand = p / "muse_kvqsa_13global.safetensors";
    if (fs::is_regular_file(cand)) return cand.string();
    for (const auto &ent : fs::directory_iterator(p)) {
      if (ent.is_regular_file() && ent.path().extension() == ".safetensors") return ent.path().string();
    }
  }
  throw std::runtime_error("muse kvqsa: safetensors file not found at '" + path + "'");
}

void read_f32_tensor(std::ifstream &ifs, const model::TensorInfo &ti, const std::vector<int64_t> &expected_shape,
                     std::vector<float> &out) {
  if (ti.dtype != model::DType::f32 || ti.shape != expected_shape) {
    throw std::runtime_error("muse kvqsa: tensor '" + ti.name + "' expected F32 with matching shape");
  }
  const int64_t n = ti.numel();
  if (static_cast<uint64_t>(n) * sizeof(float) != ti.bytes) {
    throw std::runtime_error("muse kvqsa: tensor '" + ti.name + "' byte size mismatch");
  }
  out.resize(static_cast<size_t>(n));
  ifs.seekg(static_cast<std::streamoff>(ti.offset), std::ios::beg);
  ifs.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(ti.bytes));
  if (!ifs) throw std::runtime_error("muse kvqsa: failed reading tensor '" + ti.name + "'");
  for (float v : out) {
    if (!std::isfinite(v)) throw std::runtime_error("muse kvqsa: non-finite F32 value in '" + ti.name + "'");
  }
}

template <typename T>
T *alloc_dev(sycl::queue &q, size_t n, size_t &vram_acc) {
  const size_t bytes = std::max<size_t>(64, n * sizeof(T));
  T *p = sycl::malloc_device<T>(std::max<size_t>(1, n), q);
  if (!p) throw std::runtime_error("muse kvqsa: device allocation failed (" + std::to_string(bytes) + " bytes)");
  vram_acc += bytes;
  return p;
}

}  // namespace

MuseKvQsa::~MuseKvQsa() {
  for (auto &cd : cards_) {
    if (!cd.q) continue;
    sycl::queue &q = *cd.q;
    q.wait();
    for (void *p : cd.w_qk_buf) if (p) sycl::free(p, q);
    for (void *p : cd.w_k_buf) if (p) sycl::free(p, q);
    for (float *p : cd.norms) if (p) sycl::free(p, q);
    for (sycl::half *p : cd.k_blk) if (p) sycl::free(p, q);
    for (float *p : cd.k_raw_ring) if (p) sycl::free(p, q);
    for (float *p : cd.k_stage) if (p) sycl::free(p, q);
    if (cd.proj_f) sycl::free(cd.proj_f, q);
    if (cd.q_h) sycl::free(cd.q_h, q);
    if (cd.scores) sycl::free(cd.scores, q);
    if (cd.plan_pages) sycl::free(cd.plan_pages, q);
    if (cd.plan_counts) sycl::free(cd.plan_counts, q);
    if (cd.plan_masks) sycl::free(cd.plan_masks, q);
    if (cd.page_used) sycl::free(cd.page_used, q);
    if (cd.global_hist) sycl::free(cd.global_hist, q);
    if (cd.thresh_meta) sycl::free(cd.thresh_meta, q);
    if (cd.k_stage_ptrs) sycl::free(cd.k_stage_ptrs, q);
    if (cd.k_ring_ptrs) sycl::free(cd.k_ring_ptrs, q);
    if (cd.k_blk_ptrs) sycl::free(cd.k_blk_ptrs, q);
    if (cd.norms_ptrs) sycl::free(cd.norms_ptrs, q);
    if (cd.commit_h) sycl::free(cd.commit_h, q);
    if (cd.commit_d) sycl::free(cd.commit_d, q);
  }
}

int MuseKvQsa::global_index(int layer) const {
  if (layer < 0 || static_cast<size_t>(layer) >= layer_to_global_.size()) return -1;
  return layer_to_global_[static_cast<size_t>(layer)];
}

std::unique_ptr<MuseKvQsa> MuseKvQsa::load(const std::string &path, const Config &cfg, Fabric &fab,
                                           int64_t max_ctx, int num_slots, int rows_max,
                                           int top_k_blocks, int64_t min_sparse_pos) {
  auto st = std::make_unique<MuseKvQsa>();
  st->hidden_ = cfg.hidden;
  st->eps_ = cfg.rms_eps;
  st->num_slots_ = num_slots;
  st->rows_max_ = std::max(rows_max, kMaxDecodeRows);
  st->max_blocks_ = (static_cast<int>((max_ctx + kBlockSize - 1) / kBlockSize) + 2 + 15) & ~15;
  st->max_pages_ = (static_cast<int>((max_ctx + kPageSize - 1) / kPageSize) + 2 + 15) & ~15;
  st->top_k_ = std::clamp(top_k_blocks, 64, 2048);
  st->min_sparse_pos_ = std::max<int64_t>(min_sparse_pos, static_cast<int64_t>(st->top_k_ + 1) * kBlockSize);

  st->layer_to_global_.assign(static_cast<size_t>(cfg.layers), -1);
  for (int l = 0; l < cfg.layers; ++l) {
    if (cfg.local[static_cast<size_t>(l)] == 0) {
      st->layer_to_global_[static_cast<size_t>(l)] = static_cast<int>(st->global_layers_.size());
      st->global_layers_.push_back(l);
    }
  }
  st->n_global_ = static_cast<int>(st->global_layers_.size());
  if (st->n_global_ <= 0) throw std::runtime_error("muse kvqsa: model has zero global layers");
  if ((st->hidden_ % 16) != 0) throw std::runtime_error("muse kvqsa: hidden_size must be a multiple of 16");

  const std::string file = resolve_qsa_file(path);
  model::ShardInfo si;
  const auto infos = model::read_safetensors_header(file, &si);
  std::unordered_map<std::string, model::TensorInfo> tmap;
  tmap.reserve(infos.size());
  for (const auto &ti : infos) tmap.emplace(ti.name, ti);

  std::ifstream ifs(file, std::ios::binary);
  if (!ifs) throw std::runtime_error("muse kvqsa: cannot open '" + file + "'");

  constexpr int kQRows = kHeads * kDim;        // 512
  constexpr int kKRows = kDim;                 // 128
  constexpr int kQkRows = kQRows + kKRows;     // 640
  const size_t packed_qk_elems = kernels::dense_packed_elems(kQkRows, st->hidden_);
  const size_t packed_k_elems = kernels::dense_packed_elems(kKRows, st->hidden_);

  // Load, validate, and pack all global layers on host once, then upload to each card.
  std::vector<std::vector<uint16_t>> host_w_qk(static_cast<size_t>(st->n_global_));
  std::vector<std::vector<uint16_t>> host_w_k(static_cast<size_t>(st->n_global_));
  std::vector<std::vector<float>> host_norms(static_cast<size_t>(st->n_global_));

  std::vector<float> qw, kw, qn, kn, bn;
  std::vector<uint16_t> bf_qk(static_cast<size_t>(kQkRows) * st->hidden_);
  std::vector<uint16_t> bf_k(static_cast<size_t>(kKRows) * st->hidden_);

  for (int gi = 0; gi < st->n_global_; ++gi) {
    const int l = st->global_layers_[static_cast<size_t>(gi)];
    const std::string pfx = "model.language_model.layers." + std::to_string(l) + ".self_attn._qsa_indexer.";
    auto get_ti = [&](const char *suffix) -> const model::TensorInfo & {
      const std::string full = pfx + suffix;
      auto it = tmap.find(full);
      if (it == tmap.end()) throw std::runtime_error("muse kvqsa: missing tensor '" + full + "' in " + file);
      return it->second;
    };
    read_f32_tensor(ifs, get_ti("q_proj.weight"), {kQRows, st->hidden_}, qw);
    read_f32_tensor(ifs, get_ti("k_proj.weight"), {kKRows, st->hidden_}, kw);
    read_f32_tensor(ifs, get_ti("q_norm"), {kDim}, qn);
    read_f32_tensor(ifs, get_ti("k_norm"), {kDim}, kn);
    read_f32_tensor(ifs, get_ti("k_block_norm"), {kDim}, bn);

    const size_t q_n = static_cast<size_t>(kQRows) * st->hidden_;
    const size_t k_n = static_cast<size_t>(kKRows) * st->hidden_;
    for (size_t i = 0; i < q_n; ++i) bf_qk[i] = kernels::bf16_bits(qw[i]);
    for (size_t i = 0; i < k_n; ++i) {
      const uint16_t b = kernels::bf16_bits(kw[i]);
      bf_qk[q_n + i] = b;
      bf_k[i] = b;
    }

    host_w_qk[static_cast<size_t>(gi)].resize(packed_qk_elems);
    host_w_k[static_cast<size_t>(gi)].resize(packed_k_elems);
    kernels::pack_dense_bf16(bf_qk.data(), kQkRows, st->hidden_, host_w_qk[static_cast<size_t>(gi)].data());
    kernels::pack_dense_bf16(bf_k.data(), kKRows, st->hidden_, host_w_k[static_cast<size_t>(gi)].data());

    auto &nm = host_norms[static_cast<size_t>(gi)];
    nm.resize(3 * kDim);
    std::memcpy(nm.data(), qn.data(), kDim * sizeof(float));
    std::memcpy(nm.data() + kDim, kn.data(), kDim * sizeof(float));
    std::memcpy(nm.data() + 2 * kDim, bn.data(), kDim * sizeof(float));
  }

  const int C = static_cast<int>(fab.size());
  st->cards_.resize(static_cast<size_t>(C));
  size_t vram0 = 0;
  for (int c = 0; c < C; ++c) {
    sycl::queue &q = fab.compute(static_cast<size_t>(c));
    CardData &cd = st->cards_[static_cast<size_t>(c)];
    cd.q = &q;
    size_t vram_c = 0;
    cd.w_qk_buf.resize(static_cast<size_t>(st->n_global_), nullptr);
    cd.w_k_buf.resize(static_cast<size_t>(st->n_global_), nullptr);
    cd.w_qk.resize(static_cast<size_t>(st->n_global_));
    cd.w_k.resize(static_cast<size_t>(st->n_global_));
    cd.norms.resize(static_cast<size_t>(st->n_global_), nullptr);
    cd.k_blk.resize(static_cast<size_t>(st->n_global_), nullptr);
    cd.k_raw_ring.resize(static_cast<size_t>(st->n_global_), nullptr);
    cd.k_stage.resize(static_cast<size_t>(st->n_global_), nullptr);

    for (int gi = 0; gi < st->n_global_; ++gi) {
      uint16_t *dqk = alloc_dev<uint16_t>(q, packed_qk_elems, vram_c);
      uint16_t *dk = alloc_dev<uint16_t>(q, packed_k_elems, vram_c);
      q.memcpy(dqk, host_w_qk[static_cast<size_t>(gi)].data(), packed_qk_elems * sizeof(uint16_t));
      q.memcpy(dk, host_w_k[static_cast<size_t>(gi)].data(), packed_k_elems * sizeof(uint16_t));
      cd.w_qk_buf[static_cast<size_t>(gi)] = dqk;
      cd.w_k_buf[static_cast<size_t>(gi)] = dk;
      cd.w_qk[static_cast<size_t>(gi)] = kernels::DenseWeights{dqk, nullptr, kernels::DenseKind::bf16, kQkRows, st->hidden_, kernels::DenseL2::keep};
      cd.w_k[static_cast<size_t>(gi)] = kernels::DenseWeights{dk, nullptr, kernels::DenseKind::bf16, kKRows, st->hidden_, kernels::DenseL2::keep};

      cd.norms[static_cast<size_t>(gi)] = alloc_dev<float>(q, 3 * kDim, vram_c);
      q.memcpy(cd.norms[static_cast<size_t>(gi)], host_norms[static_cast<size_t>(gi)].data(), 3 * kDim * sizeof(float));

      const size_t blk_elems = static_cast<size_t>(num_slots) * static_cast<size_t>(st->max_blocks_) * kDim;
      cd.k_blk[static_cast<size_t>(gi)] = alloc_dev<sycl::half>(q, blk_elems, vram_c);
      const size_t ring_elems = static_cast<size_t>(num_slots) * kRawRing * kDim;
      cd.k_raw_ring[static_cast<size_t>(gi)] = alloc_dev<float>(q, ring_elems, vram_c);
      q.memset(cd.k_raw_ring[static_cast<size_t>(gi)], 0, ring_elems * sizeof(float));
      cd.k_stage[static_cast<size_t>(gi)] = alloc_dev<float>(q, static_cast<size_t>(kMaxDecodeRows) * kDim, vram_c);
    }

    cd.proj_f = alloc_dev<float>(q, static_cast<size_t>(st->rows_max_) * kQkRows, vram_c);
    cd.q_h = alloc_dev<sycl::half>(q, static_cast<size_t>(kMaxDecodeRows) * kHeads * kDim, vram_c);
    cd.scores = alloc_dev<float>(q, static_cast<size_t>(kMaxDecodeRows) * static_cast<size_t>(st->max_blocks_), vram_c);
    cd.plan_pages = alloc_dev<int32_t>(q, static_cast<size_t>(kMaxSegments) * static_cast<size_t>(st->max_pages_), vram_c);
    cd.plan_counts = alloc_dev<int32_t>(q, static_cast<size_t>(kMaxSegments), vram_c);
    cd.plan_masks = alloc_dev<uint16_t>(q, static_cast<size_t>(kMaxDecodeRows) * static_cast<size_t>(st->max_pages_), vram_c);
    cd.page_used = alloc_dev<uint32_t>(q, static_cast<size_t>(kMaxSegments) * static_cast<size_t>(st->max_pages_), vram_c);
    cd.global_hist = alloc_dev<uint32_t>(q, static_cast<size_t>(kMaxDecodeRows) * 256ull, vram_c);
    cd.thresh_meta = alloc_dev<uint32_t>(q, static_cast<size_t>(kMaxDecodeRows) * 3ull, vram_c);
    cd.k_stage_ptrs = alloc_dev<float *>(q, static_cast<size_t>(st->n_global_), vram_c);
    cd.k_ring_ptrs = alloc_dev<float *>(q, static_cast<size_t>(st->n_global_), vram_c);
    cd.k_blk_ptrs = alloc_dev<sycl::half *>(q, static_cast<size_t>(st->n_global_), vram_c);
    cd.norms_ptrs = alloc_dev<float *>(q, static_cast<size_t>(st->n_global_), vram_c);
    q.memcpy(cd.k_stage_ptrs, cd.k_stage.data(), static_cast<size_t>(st->n_global_) * sizeof(float *));
    q.memcpy(cd.k_ring_ptrs, cd.k_raw_ring.data(), static_cast<size_t>(st->n_global_) * sizeof(float *));
    q.memcpy(cd.k_blk_ptrs, cd.k_blk.data(), static_cast<size_t>(st->n_global_) * sizeof(sycl::half *));
    q.memcpy(cd.norms_ptrs, cd.norms.data(), static_cast<size_t>(st->n_global_) * sizeof(float *));
    cd.commit_h = sycl::malloc_host<CommitItem>(static_cast<size_t>(kMaxSegments), q);
    if (!cd.commit_h) throw std::runtime_error("muse kvqsa: host commit_h allocation failed");
    cd.commit_d = alloc_dev<CommitItem>(q, static_cast<size_t>(kMaxSegments), vram_c);
    q.wait();
    if (c == 0) vram0 = vram_c;
  }
  st->vram_bytes_per_card_ = vram0;
  return st;
}

void MuseKvQsa::prefill_keys(int card, sycl::queue &q, int gi, int slot, int64_t pos0, int cnt,
                             const bf16 *xn) {
  if (gi < 0 || gi >= n_global_ || cnt <= 0) return;
  CardData &cd = cards_[static_cast<size_t>(card)];
  const auto &wk = cd.w_k[static_cast<size_t>(gi)];
  float *proj_k = cd.proj_f;
  const float *k_norm = cd.norms[static_cast<size_t>(gi)] + kDim;
  const float *b_norm = cd.norms[static_cast<size_t>(gi)] + 2 * kDim;
  sycl::half *k_blk_slot = cd.k_blk[static_cast<size_t>(gi)] + static_cast<size_t>(slot) * static_cast<size_t>(max_blocks_) * kDim;
  float *k_ring_slot = cd.k_raw_ring[static_cast<size_t>(gi)] + static_cast<size_t>(slot) * kRawRing * kDim;
  const float eps = eps_;
  const int max_b = max_blocks_;

  // 1. Project K [cnt, 128]
  if (cnt <= 32) {
    kernels::dense_gemm(q, cnt, xn, wk, proj_k);
  } else {
    kernels::PfOut po;
    po.f32 = proj_k;
    po.ld = kDim;
    kernels::pf_dense(q, cnt, wk, xn, hidden_, po);
  }

  // 2. RMSNorm K in-place inside proj_k [cnt, 128]
  q.parallel_for<MuseQsaPrefillNormK>(
      sycl::nd_range<1>(static_cast<size_t>(cnt) * 32, 32),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int r = static_cast<int>(it.get_group(0));
        const int lane = static_cast<int>(it.get_local_id(0));
        auto sg = it.get_sub_group();
        float *row = proj_k + static_cast<size_t>(r) * kDim;
        float v[4], ss = 0.0f;
        for (int i = 0; i < 4; ++i) {
          v[i] = row[lane + i * 32];
          ss += v[i] * v[i];
        }
        const float inv = sycl::rsqrt(sycl::reduce_over_group(sg, ss, sycl::plus<float>()) / float(kDim) + eps);
        for (int i = 0; i < 4; ++i) {
          const int d = lane + i * 32;
          row[d] = (v[i] * inv) * k_norm[d];
        }
      });

  // 3. Pool every 4-token block whose closing token (4*b + 3) lies in [pos0, pos0 + cnt - 1]
  const int64_t b_first = pos0 / kBlockSize;
  const int64_t b_last = (pos0 + cnt) / kBlockSize;  // exclusive upper bound of closed blocks
  const int n_closed = static_cast<int>(std::max<int64_t>(0, b_last - b_first));
  if (n_closed > 0) {
    q.parallel_for<MuseQsaPrefillPoolK>(
        sycl::nd_range<1>(static_cast<size_t>(n_closed) * 32, 32),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
          const int bi = static_cast<int>(it.get_group(0));
          const int lane = static_cast<int>(it.get_local_id(0));
          auto sg = it.get_sub_group();
          const int64_t b = b_first + bi;
          if (b < 0 || b >= max_b) return;
          float m[4] = {0.f, 0.f, 0.f, 0.f};
          for (int o = 0; o < kBlockSize; ++o) {
            const int64_t t = b * kBlockSize + o;
            const float *src = (t >= pos0) ? (proj_k + static_cast<size_t>(t - pos0) * kDim)
                                           : (k_ring_slot + static_cast<size_t>(t & (kRawRing - 1)) * kDim);
            for (int i = 0; i < 4; ++i) m[i] += src[lane + i * 32];
          }
          float ss = 0.0f;
          for (int i = 0; i < 4; ++i) {
            m[i] *= 0.25f;
            ss += m[i] * m[i];
          }
          const float inv = sycl::rsqrt(sycl::reduce_over_group(sg, ss, sycl::plus<float>()) / float(kDim) + eps);
          sycl::half *dst = k_blk_slot + static_cast<size_t>(b) * kDim;
          for (int i = 0; i < 4; ++i) {
            const int d = lane + i * 32;
            dst[d] = static_cast<sycl::half>((m[i] * inv) * b_norm[d]);
          }
        });
  }

  // 4. Save the last min(cnt, 4) normalized keys into k_raw_ring for the next chunk/decode seam (zero aliasing with step 3)
  const int n_tail = std::min(cnt, kBlockSize);
  const int r_start = cnt - n_tail;
  q.parallel_for<MuseQsaPrefillTailK>(
      sycl::nd_range<1>(static_cast<size_t>(n_tail) * 32, 32),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int ti = static_cast<int>(it.get_group(0));
        const int lane = static_cast<int>(it.get_local_id(0));
        const int r = r_start + ti;
        const int64_t t = pos0 + r;
        const float *src = proj_k + static_cast<size_t>(r) * kDim;
        float *dst = k_ring_slot + static_cast<size_t>(t & (kRawRing - 1)) * kDim;
        for (int i = 0; i < 4; ++i) dst[lane + i * 32] = src[lane + i * 32];
      });
}

kernels::GqaTrainedPrefill MuseKvQsa::decode_plan(int card, sycl::queue &q, int gi, int slot,
                                                  const int32_t *pos_word_d, int cnt,
                                                  const bf16 *xn, bool is_speculative) {
  if (gi < 0 || gi >= n_global_ || cnt < 1 || cnt > kMaxDecodeRows) {
    throw std::invalid_argument("muse kvqsa: invalid decode_plan arguments");
  }
  CardData &cd = cards_[static_cast<size_t>(card)];
  const auto &wqk = cd.w_qk[static_cast<size_t>(gi)];
  float *proj_f = cd.proj_f;
  sycl::half *q_h = cd.q_h;
  const float *q_norm = cd.norms[static_cast<size_t>(gi)];
  const float *k_norm = cd.norms[static_cast<size_t>(gi)] + kDim;
  const float *b_norm = cd.norms[static_cast<size_t>(gi)] + 2 * kDim;
  sycl::half *k_blk_slot = cd.k_blk[static_cast<size_t>(gi)] + static_cast<size_t>(slot) * static_cast<size_t>(max_blocks_) * kDim;
  float *k_ring_slot = cd.k_raw_ring[static_cast<size_t>(gi)] + static_cast<size_t>(slot) * kRawRing * kDim;
  float *k_stage = cd.k_stage[static_cast<size_t>(gi)];
  float *scores = cd.scores;
  int32_t *plan_pages = cd.plan_pages;
  int32_t *plan_counts = cd.plan_counts;
  uint16_t *plan_masks = cd.plan_masks;
  uint32_t *page_used = cd.page_used;
  uint32_t *global_hist = cd.global_hist;
  uint32_t *thresh_meta = cd.thresh_meta;
  const float eps = eps_;
  const int max_b = max_blocks_;
  const int max_p = max_pages_;
  const int top_k = top_k_;
  const int min_sp = static_cast<int>(min_sparse_pos_);
  const int n_blks_wg = (cnt + 15) / 16;

  // 1. Project [Q0..Q3 | K] via native XMX BF16 dense_gemm (n=640, k=6656)
  kernels::dense_gemm(q, cnt, xn, wqk, proj_f);

  // 2. RMSNorm Q -> FP16 q_h and K -> FP32 k_stage (+ k_raw_ring when non-speculative),
  //    and zero global_hist + page_used for sparse steps in the same launch.
  constexpr int kQkWidth = (kHeads + 1) * kDim;  // 640
  const int prep_tot = cnt * (kHeads + 1) * 32;
  q.parallel_for<MuseQsaDecodePrepK>(
      sycl::nd_range<1>(static_cast<size_t>(prep_tot), 32),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int wg = static_cast<int>(it.get_group(0));
        const int r = wg / (kHeads + 1);
        const int h = wg % (kHeads + 1);
        const int lane = static_cast<int>(it.get_local_id(0));
        const int gid = static_cast<int>(it.get_global_id(0));
        auto sg = it.get_sub_group();
        const float *src = proj_f + static_cast<size_t>(r) * kQkWidth + static_cast<size_t>(h) * kDim;
        float v[4], ss = 0.0f;
        for (int i = 0; i < 4; ++i) {
          v[i] = src[lane + i * 32];
          ss += v[i] * v[i];
        }
        const float inv = sycl::rsqrt(sycl::reduce_over_group(sg, ss, sycl::plus<float>()) / float(kDim) + eps);
        const int pos0 = pos_word_d[0];
        if (h < kHeads) {
          sycl::half *dst = q_h + (static_cast<size_t>(r) * kHeads + h) * kDim;
          for (int i = 0; i < 4; ++i) {
            const int d = lane + i * 32;
            dst[d] = static_cast<sycl::half>((v[i] * inv) * q_norm[d]);
          }
        } else {
          float *st_dst = k_stage + static_cast<size_t>(r) * kDim;
          float *ring_dst = k_ring_slot + static_cast<size_t>((pos0 + r) & (kRawRing - 1)) * kDim;
          for (int i = 0; i < 4; ++i) {
            const int d = lane + i * 32;
            const float val = (v[i] * inv) * k_norm[d];
            st_dst[d] = val;
            if (!is_speculative) ring_dst[d] = val;
          }
        }
        const int seam_page = sycl::min(pos0 / kPageSize, max_p);
        const int n_prior = sycl::min(seam_page * (kPageSize / kBlockSize), max_b);
        if (pos0 >= min_sp && n_prior > top_k) {
          for (int i = gid; i < cnt * 256; i += prep_tot) global_hist[i] = 0u;
          const int n_total_pages = sycl::min((pos0 + cnt + kPageSize - 1) / kPageSize, max_p);
          for (int p = gid; p < n_blks_wg * n_total_pages; p += prep_tot) {
            const int blk = p / n_total_pages;
            const int pg = p % n_total_pages;
            page_used[static_cast<size_t>(blk) * max_p + pg] = 0u;
          }
        }
      });

  // 2b. For non-speculative step(), immediately flush any newly closed 4-token block to k_blk
  if (!is_speculative) {
    const int max_closed = (cnt + kBlockSize) / kBlockSize;
    q.parallel_for<MuseQsaDecodeFlushK>(
        sycl::nd_range<1>(static_cast<size_t>(max_closed) * 32, 32),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
          const int bi = static_cast<int>(it.get_group(0));
          const int lane = static_cast<int>(it.get_local_id(0));
          auto sg = it.get_sub_group();
          const int pos0 = pos_word_d[0];
          const int b_first = pos0 / kBlockSize;
          const int b_last = (pos0 + cnt) / kBlockSize;
          const int b = b_first + bi;
          if (b >= b_last || b < 0 || b >= max_b) return;
          float m[4] = {0.f, 0.f, 0.f, 0.f};
          for (int o = 0; o < kBlockSize; ++o) {
            const int t = b * kBlockSize + o;
            const float *src = k_ring_slot + static_cast<size_t>(t & (kRawRing - 1)) * kDim;
            for (int i = 0; i < 4; ++i) m[i] += src[lane + i * 32];
          }
          float ss = 0.0f;
          for (int i = 0; i < 4; ++i) {
            m[i] *= 0.25f;
            ss += m[i] * m[i];
          }
          const float inv = sycl::rsqrt(sycl::reduce_over_group(sg, ss, sycl::plus<float>()) / float(kDim) + eps);
          sycl::half *dst = k_blk_slot + static_cast<size_t>(b) * kDim;
          for (int i = 0; i < 4; ++i) {
            const int d = lane + i * 32;
            dst[d] = static_cast<sycl::half>((m[i] * inv) * b_norm[d]);
          }
        });
  }

  // 3. Score all committed prior blocks across all 32 Xe cores + fuse 256-bin score histogram into SLM
  //    (only 4 sub-group leaders per WG touch SLM -> zero 256-way atomic bank contention!)
  constexpr int kScoreWgs = 256;
  constexpr int kScoreWgThreads = 128;  // 4 sub-groups of 32 lanes per WG -> 1024 sub-groups total
  constexpr int kTotalSgs = kScoreWgs * (kScoreWgThreads / 32);
  if (cnt == 1) {
    q.submit([&](sycl::handler &h) {
      sycl::local_accessor<uint32_t, 1> wg_hist(256, h);
      h.parallel_for<MuseQsaScoreBlocks1K>(
          sycl::nd_range<1>(kScoreWgs * kScoreWgThreads, kScoreWgThreads),
          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int pos0 = pos_word_d[0];
            const int seam_page = sycl::min(pos0 / kPageSize, max_p);
            const int n_prior = sycl::min(seam_page * (kPageSize / kBlockSize), max_b);
            if (pos0 < min_sp || n_prior <= top_k) return;

            const int lid = static_cast<int>(it.get_local_id(0));
            wg_hist[lid] = 0u;
            wg_hist[lid + 128] = 0u;
            sycl::group_barrier(it.get_group());

            const int sg_id = static_cast<int>(it.get_group(0)) * 4 + (lid >> 5);
            const int lane = lid & 31;
            auto sg = it.get_sub_group();

            // Hoist all 4 query heads (16 floats/lane) into registers once outside the block loop
            float q00, q01, q02, q03, q10, q11, q12, q13, q20, q21, q22, q23, q30, q31, q32, q33;
            const sycl::half *qp0 = q_h + 0 * kDim + lane * 4;
            const sycl::half *qp1 = q_h + 1 * kDim + lane * 4;
            const sycl::half *qp2 = q_h + 2 * kDim + lane * 4;
            const sycl::half *qp3 = q_h + 3 * kDim + lane * 4;
            q00 = static_cast<float>(qp0[0]); q01 = static_cast<float>(qp0[1]); q02 = static_cast<float>(qp0[2]); q03 = static_cast<float>(qp0[3]);
            q10 = static_cast<float>(qp1[0]); q11 = static_cast<float>(qp1[1]); q12 = static_cast<float>(qp1[2]); q13 = static_cast<float>(qp1[3]);
            q20 = static_cast<float>(qp2[0]); q21 = static_cast<float>(qp2[1]); q22 = static_cast<float>(qp2[2]); q23 = static_cast<float>(qp2[3]);
            q30 = static_cast<float>(qp3[0]); q31 = static_cast<float>(qp3[1]); q32 = static_cast<float>(qp3[2]); q33 = static_cast<float>(qp3[3]);

            for (int b = sg_id; b < n_prior; b += kTotalSgs) {
              const sycl::half *kb = k_blk_slot + static_cast<size_t>(b) * kDim + lane * 4;
              const float k0 = static_cast<float>(kb[0]);
              const float k1 = static_cast<float>(kb[1]);
              const float k2 = static_cast<float>(kb[2]);
              const float k3 = static_cast<float>(kb[3]);
              const float d0 = sycl::reduce_over_group(sg, q00 * k0 + q01 * k1 + q02 * k2 + q03 * k3, sycl::plus<float>());
              const float d1 = sycl::reduce_over_group(sg, q10 * k0 + q11 * k1 + q12 * k2 + q13 * k3, sycl::plus<float>());
              const float d2 = sycl::reduce_over_group(sg, q20 * k0 + q21 * k1 + q22 * k2 + q23 * k3, sycl::plus<float>());
              const float d3 = sycl::reduce_over_group(sg, q30 * k0 + q31 * k1 + q32 * k2 + q33 * k3, sycl::plus<float>());
              if (lane == 0) {
                const float sc = sycl::fmax(0.0f, d0) + sycl::fmax(0.0f, d1) + sycl::fmax(0.0f, d2) + sycl::fmax(0.0f, d3);
                scores[b] = sc;
                const uint32_t bin = score_bin8(sc);
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>(wg_hist[bin])
                    .fetch_add(1u);
              }
            }
            sycl::group_barrier(it.get_group());
            for (int idx = lid; idx < 256; idx += kScoreWgThreads) {
              const uint32_t c = wg_hist[idx];
              if (c != 0u) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(global_hist[idx])
                    .fetch_add(c);
              }
            }
          });
    });
  } else {
    // 3a. Multi-row (cnt=2..32, DBlaze speculative verify): native Xe2 FP16 XMX DPAS scorer
    //     (16 blocks x 8 head-rows per DPAS instruction, hardware 2D transposed load of k_blk).
    constexpr int H = kHeads;
    constexpr int D = kDim;
    constexpr int T = 8;
    constexpr int NB = 16;
    constexpr int KS = 16;
    constexpr int MT = 8;
    constexpr int kTileH = 8 * KS;                                    // 128 halfs per A operand
    constexpr uint32_t kSlm = uint32_t(D / KS) * MT * kTileH * 2u;    // 16 KiB SLM
    constexpr int kXmxWgs = 256;                                      // 2,048 ESIMD threads across 32 Xe cores
    constexpr int kBStride = kXmxWgs * T * NB;                        // 32,768 blocks per wave
    const int n_rchunks = (cnt + 15) / 16;
    q.parallel_for<MuseQsaScoreXmxK>(
        sycl::nd_range<2>({static_cast<size_t>(n_rchunks), static_cast<size_t>(kXmxWgs) * T}, {1, T}),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlm>();
          const int pos0 = pos_word_d[0];
          const int sp_raw = pos0 / kPageSize;
          const int seam_page = sp_raw < max_p ? sp_raw : max_p;
          const int np_raw = seam_page * (kPageSize / kBlockSize);
          const int n_prior = np_raw < max_b ? np_raw : max_b;
          if (pos0 < min_sp || n_prior <= top_k) return;

          const int r_base = static_cast<int>(it.get_group(0)) * 16;
          const int rem_r = cnt - r_base;
          const int n = rem_r < 16 ? rem_r : 16;
          const int mt = (n * H + 7) / 8;
          const int tid = static_cast<int>(it.get_local_id(1));

          // Stage up to 16 rows x 4 heads x 128 FP16 into 16 KiB SLM
          if (tid < mt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const int row = 2 * tid + i / 4;
              const int head = i % 4;
              esimd::simd<sycl::half, D> qv(sycl::half(0.0f));
              if (row < n) qv = esimd::block_load<sycl::half, D>(q_h + (static_cast<size_t>(r_base + row) * H + head) * D);
#pragma unroll
              for (int kk = 0; kk < D / KS; ++kk) {
                const uint32_t off = static_cast<uint32_t>((kk * MT + tid) * kTileH + i * KS) * 2u;
                esimd::slm_block_store<sycl::half, KS>(off, qv.template select<KS, 1>(kk * KS));
              }
            }
          }
          esimd::barrier();

          const uint32_t *kbase = reinterpret_cast<const uint32_t *>(k_blk_slot);
          const esimd::simd<uint32_t, NB> idx(0, 1);
          const int b_start = (static_cast<int>(it.get_group(1)) * T + tid) * NB;
          for (int b0 = b_start; b0 < n_prior; b0 += kBStride) {
            esimd::simd<uint32_t, (D / 2) * NB> bk;
#pragma unroll
            for (int kk = 0; kk < D / KS; ++kk) {
              bk.template select<8 * NB, 1>(kk * 8 * NB) =
                  esimd::load_2d<uint32_t, 8, NB, 1, true, false>(kbase, D * 2 - 1, max_b - 1, D * 2 - 1, kk * 8, b0);
            }
            const int rem = (n_prior - b0) < NB ? (n_prior - b0) : NB;
            for (int t = 0; t < mt; ++t) {
              esimd::simd<float, 8 * NB> acc(0.0f);
#pragma unroll
              for (int kk = 0; kk < D / KS; ++kk) {
                const uint32_t ab = static_cast<uint32_t>((kk * MT + t) * kTileH) * 2u;
                const esimd::simd<sycl::half, kTileH> a = esimd::slm_block_load<sycl::half, kTileH>(ab);
                const esimd::simd<sycl::half, 2 * 8 * NB> bh =
                    bk.template select<8 * NB, 1>(kk * 8 * NB).template bit_cast_view<sycl::half>();
                acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(acc, bh, a);
              }
#pragma unroll
              for (int ri = 0; ri < 2; ++ri) {
                const int row = 2 * t + ri;
                if (row >= n) break;
                esimd::simd<float, NB> sc =
                    esimd::max(esimd::simd<float, NB>(acc.template select<NB, 1>((ri * 4 + 0) * NB)), esimd::simd<float, NB>(0.0f)) +
                    esimd::max(esimd::simd<float, NB>(acc.template select<NB, 1>((ri * 4 + 1) * NB)), esimd::simd<float, NB>(0.0f)) +
                    esimd::max(esimd::simd<float, NB>(acc.template select<NB, 1>((ri * 4 + 2) * NB)), esimd::simd<float, NB>(0.0f)) +
                    esimd::max(esimd::simd<float, NB>(acc.template select<NB, 1>((ri * 4 + 3) * NB)), esimd::simd<float, NB>(0.0f));
                float *dst = scores + static_cast<size_t>(r_base + row) * max_b + b0;
                if (rem == NB) {
                  esimd::block_store<float, NB>(dst, sc);
                } else {
                  esimd::scatter<float, NB>(dst, idx * 4u, sc, idx < static_cast<uint32_t>(rem));
                }
              }
            }
          }
        });

    // 3b. Parallel 8-way-padded SLM histogram over scores[cnt, n_prior] across all 32 Xe cores
    constexpr int kHistWgsPerRow = 16;
    constexpr int kHistThreads = 256;
    constexpr int kHistStride = kHistWgsPerRow * kHistThreads;
    constexpr int kWays = 8;
    q.submit([&](sycl::handler &h) {
      sycl::local_accessor<uint32_t, 1> wg_hist(256 * kWays, h);  // 8 KiB SLM
      h.parallel_for<MuseQsaHistNK>(
          sycl::nd_range<1>(static_cast<size_t>(cnt) * kHistStride, kHistThreads),
          [=](sycl::nd_item<1> it) {
            const int pos0 = pos_word_d[0];
            const int seam_page = sycl::min(pos0 / kPageSize, max_p);
            const int n_prior = sycl::min(seam_page * (kPageSize / kBlockSize), max_b);
            if (pos0 < min_sp || n_prior <= top_k) return;

            const int wg = static_cast<int>(it.get_group(0));
            const int r = wg / kHistWgsPerRow;
            const int lid = static_cast<int>(it.get_local_id(0));
            const int tid = (wg % kHistWgsPerRow) * kHistThreads + lid;
            const int way = lid & (kWays - 1);

            for (int i = lid; i < 256 * kWays; i += kHistThreads) wg_hist[i] = 0u;
            sycl::group_barrier(it.get_group());

            const float *rsc = scores + static_cast<size_t>(r) * max_b;
            for (int b = tid; b < n_prior; b += kHistStride) {
              const uint32_t bin = score_bin8(rsc[b]);
              sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                               sycl::access::address_space::local_space>(wg_hist[static_cast<int>(bin) * kWays + way])
                  .fetch_add(1u);
            }
            sycl::group_barrier(it.get_group());

            uint32_t sum = 0u;
            for (int w = 0; w < kWays; ++w) sum += wg_hist[lid * kWays + w];
            if (sum != 0u) {
              sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                               sycl::access::address_space::global_space>(global_hist[static_cast<size_t>(r) * 256ull + lid])
                  .fetch_add(sum);
            }
          });
    });
  }

  // 4. Tiny O(256) threshold finder per row (1 WG per row, single thread scan over global_hist[r*256])
  q.parallel_for<MuseQsaFindThreshK>(
      sycl::nd_range<1>(static_cast<size_t>(cnt) * 32, 32),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        if (it.get_local_id(0) != 0) return;
        const int r = static_cast<int>(it.get_group(0));
        const int pos0 = pos_word_d[0];
        const int seam_page = sycl::min(pos0 / kPageSize, max_p);
        const int n_prior = sycl::min(seam_page * (kPageSize / kBlockSize), max_b);
        if (pos0 < min_sp || n_prior <= top_k) return;
        const uint32_t *rh = global_hist + static_cast<size_t>(r) * 256ull;
        uint32_t cum = 0u;
        uint32_t th = 0u;
        uint32_t tie_budget = 0u;
        for (int bin = 255; bin >= 0; --bin) {
          const uint32_t c = rh[bin];
          if (cum + c >= static_cast<uint32_t>(top_k)) {
            th = static_cast<uint32_t>(bin);
            tie_budget = static_cast<uint32_t>(top_k) - cum;
            break;
          }
          cum += c;
        }
        thresh_meta[r * 3 + 0] = th;
        thresh_meta[r * 3 + 1] = tie_budget;
        thresh_meta[r * 3 + 2] = 0u;
      });

  // 5. Fully parallel 32-Xe-core page bitmask packing (32 WGs x 256 threads = 8,192 threads per row)
  constexpr int kPackWgsPerRow = 32;
  constexpr int kPackThreads = 256;
  constexpr int kPackStride = kPackWgsPerRow * kPackThreads;
  q.parallel_for<MuseQsaPackMasksK>(
      sycl::nd_range<1>(static_cast<size_t>(cnt) * kPackStride, kPackThreads),
      [=](sycl::nd_item<1> it) {
        const int wg = static_cast<int>(it.get_group(0));
        const int r = wg / kPackWgsPerRow;
        const int tid = (wg % kPackWgsPerRow) * kPackThreads + static_cast<int>(it.get_local_id(0));
        const int pos0 = pos_word_d[0];
        const int seam_page = sycl::min(pos0 / kPageSize, max_p);
        const int n_prior = sycl::min(seam_page * (kPageSize / kBlockSize), max_b);
        const int n_total_pages = sycl::min((pos0 + cnt + kPageSize - 1) / kPageSize, max_p);
        const int blk = r / 16;
        uint16_t *rmask = plan_masks + static_cast<size_t>(r) * max_p;

        if (pos0 < min_sp || n_prior <= top_k) {
          for (int p = tid; p < n_total_pages; p += kPackStride) rmask[p] = 0xFFFFu;
          return;
        }

        const float *rsc = scores + static_cast<size_t>(r) * max_b;
        const uint32_t th = thresh_meta[r * 3 + 0];
        const uint32_t tie_budget = thresh_meta[r * 3 + 1];
        uint32_t *tie_ctr = thresh_meta + r * 3 + 2;

        for (int p = tid; p < seam_page; p += kPackStride) {
          uint16_t m = 0u;
          const int b0 = p * 16;
          for (int o = 0; o < 16; ++o) {
            const uint32_t b8 = score_bin8(rsc[b0 + o]);
            bool keep = (b8 > th);
            if (!keep && b8 == th) {
              const uint32_t tk = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                   sycl::access::address_space::global_space>(*tie_ctr)
                                      .fetch_add(1u);
              keep = (tk < tie_budget);
            }
            if (keep) m |= static_cast<uint16_t>(1u << o);
          }
          rmask[p] = m;
          if (m != 0u) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(page_used[static_cast<size_t>(blk) * max_p + p])
                .store(1u);
          }
        }
        // Mandatory seam & active step pages [pos0/64 .. n_total_pages-1]
        for (int p = seam_page + tid; p < n_total_pages; p += kPackStride) {
          rmask[p] = 0xFFFFu;
          sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                           sycl::access::address_space::global_space>(page_used[static_cast<size_t>(blk) * max_p + p])
              .store(1u);
        }
      });

  // 5. Compact ascending union page list per QB=16 row-block into plan_pages / plan_counts
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t, 1> scan(256, h);
    sycl::local_accessor<uint32_t, 1> base_out(1, h);
    h.parallel_for<MuseQsaCompactPagesK>(
        sycl::nd_range<1>(static_cast<size_t>(n_blks_wg) * 256, 256),
        [=](sycl::nd_item<1> it) {
          const int blk = static_cast<int>(it.get_group(0));
          const int lid = static_cast<int>(it.get_local_id(0));
          const int pos0 = pos_word_d[0];
          const int seam_page = sycl::min(pos0 / kPageSize, max_p);
          const int n_prior = sycl::min(seam_page * (kPageSize / kBlockSize), max_b);
          const int n_total_pages = sycl::min((pos0 + cnt + kPageSize - 1) / kPageSize, max_p);
          int32_t *dst_pages = plan_pages + static_cast<size_t>(blk) * max_p;

          if (pos0 < min_sp || n_prior <= top_k) {
            for (int p = lid; p < n_total_pages; p += 256) dst_pages[p] = p;
            if (lid == 0) plan_counts[blk] = n_total_pages;
            return;
          }

          const uint32_t *used = page_used + static_cast<size_t>(blk) * max_p;
          if (lid == 0) base_out[0] = 0u;
          sycl::group_barrier(it.get_group());

          for (int p0 = 0; p0 < n_total_pages; p0 += 256) {
            const int p = p0 + lid;
            const uint32_t flag = (p < n_total_pages && used[p] != 0u) ? 1u : 0u;
            scan[lid] = flag;
            sycl::group_barrier(it.get_group());
            // Hillis-Steele inclusive scan in SLM (8 steps for 256 items)
            for (int off = 1; off < 256; off <<= 1) {
              const uint32_t val = (lid >= off) ? (scan[lid] + scan[lid - off]) : scan[lid];
              sycl::group_barrier(it.get_group());
              scan[lid] = val;
              sycl::group_barrier(it.get_group());
            }
            const uint32_t chunk_base = base_out[0];
            if (flag) dst_pages[chunk_base + scan[lid] - 1u] = p;
            sycl::group_barrier(it.get_group());
            if (lid == 0) base_out[0] = chunk_base + scan[255];
            sycl::group_barrier(it.get_group());
          }
          if (lid == 0) plan_counts[blk] = static_cast<int32_t>(base_out[0]);
        });
  });

  kernels::GqaTrainedPrefill plan;
  plan.pages = plan_pages;
  plan.counts = plan_counts;
  plan.masks = plan_masks;
  plan.pitch = max_p;
  plan.rows_per_group = 16;
  return plan;
}

kernels::GqaTrainedPrefill MuseKvQsa::decode_plan_multi(int card, sycl::queue &q, int gi,
                                                        const int32_t *seg_rec_d, int n_segs, int seg_m,
                                                        const bf16 *xn, bool is_speculative) {
  const int cnt = n_segs * seg_m;
  if (gi < 0 || gi >= n_global_ || !seg_rec_d || n_segs < 1 || n_segs > kMaxSegments ||
      seg_m < 1 || seg_m > 16 || cnt < 1 || cnt > kMaxDecodeRows) {
    throw std::invalid_argument("muse kvqsa: invalid decode_plan_multi arguments");
  }
  CardData &cd = cards_[static_cast<size_t>(card)];
  const auto &wqk = cd.w_qk[static_cast<size_t>(gi)];
  float *proj_f = cd.proj_f;
  sycl::half *q_h = cd.q_h;
  const float *q_norm = cd.norms[static_cast<size_t>(gi)];
  const float *k_norm = cd.norms[static_cast<size_t>(gi)] + kDim;
  const float *b_norm = cd.norms[static_cast<size_t>(gi)] + 2 * kDim;
  sycl::half *k_blk_all = cd.k_blk[static_cast<size_t>(gi)];
  float *k_ring_all = cd.k_raw_ring[static_cast<size_t>(gi)];
  float *k_stage = cd.k_stage[static_cast<size_t>(gi)];
  float *scores = cd.scores;
  int32_t *plan_pages = cd.plan_pages;
  int32_t *plan_counts = cd.plan_counts;
  uint16_t *plan_masks = cd.plan_masks;
  uint32_t *page_used = cd.page_used;
  uint32_t *global_hist = cd.global_hist;
  uint32_t *thresh_meta = cd.thresh_meta;
  const float eps = eps_;
  const int num_slots = num_slots_;
  const int max_b = max_blocks_;
  const int max_p = max_pages_;
  const int top_k = top_k_;
  const int min_sp = static_cast<int>(min_sparse_pos_);

  // 1. Batched [Q0..Q3 | K] projection across all n_segs * seg_m rows in one XMX BF16 GEMM
  kernels::dense_gemm(q, cnt, xn, wqk, proj_f);

  // 2a. Per-row RMSNorm Q -> FP16 q_h, K -> FP32 k_stage (+ per-slot k_raw_ring when non-speculative),
  //     and zero global_hist + per-segment page_used for sparse segments in the same launch.
  //     Use 32-thread (1 sub-group) WGs matching MuseQsaDecodePrepK (power-of-2 local size on Xe2).
  constexpr int kQkWidth = (kHeads + 1) * kDim;  // 640
  constexpr int kRowThreads = (kHeads + 1) * 32; // 160 threads (5 WGs of 32) per row
  const int prep_tot = cnt * kRowThreads;
  q.parallel_for<MuseQsaMultiPrepK>(
      sycl::nd_range<1>(static_cast<size_t>(prep_tot), 32),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int wg = static_cast<int>(it.get_group(0));
        const int r = wg / (kHeads + 1);
        const int h = wg % (kHeads + 1);
        const int lane = static_cast<int>(it.get_local_id(0));
        const int row_tid = h * 32 + lane;
        auto sg = it.get_sub_group();
        const int s = r / seg_m;
        const int j = r - s * seg_m;
        const int32_t *srec = seg_rec_d + static_cast<size_t>(s) * kernels::kSegRec;
        const int pos0 = srec[kernels::kSegPos];
        const int slot = srec[kernels::kSegSlot];
        if (slot < 0 || slot >= num_slots) return;

        const float *src = proj_f + static_cast<size_t>(r) * kQkWidth + static_cast<size_t>(h) * kDim;
        float v[4], ss = 0.0f;
        for (int i = 0; i < 4; ++i) {
          v[i] = src[lane + i * 32];
          ss += v[i] * v[i];
        }
        const float inv = sycl::rsqrt(sycl::reduce_over_group(sg, ss, sycl::plus<float>()) / float(kDim) + eps);
        if (h < kHeads) {
          sycl::half *dst = q_h + (static_cast<size_t>(r) * kHeads + h) * kDim;
          for (int i = 0; i < 4; ++i) {
            const int d = lane + i * 32;
            dst[d] = static_cast<sycl::half>((v[i] * inv) * q_norm[d]);
          }
        } else {
          float *st_dst = k_stage + static_cast<size_t>(r) * kDim;
          float *ring_dst = k_ring_all +
                            (static_cast<size_t>(slot) * kRawRing + static_cast<size_t>((pos0 + j) & (kRawRing - 1))) * kDim;
          for (int i = 0; i < 4; ++i) {
            const int d = lane + i * 32;
            const float val = (v[i] * inv) * k_norm[d];
            st_dst[d] = val;
            if (!is_speculative) ring_dst[d] = val;
          }
        }
        const int seam_page = sycl::min(pos0 / kPageSize, max_p);
        const int n_prior = sycl::min(seam_page * (kPageSize / kBlockSize), max_b);
        if (pos0 >= min_sp && n_prior > top_k) {
          for (int idx = row_tid; idx < 256; idx += kRowThreads) global_hist[static_cast<size_t>(r) * 256ull + idx] = 0u;
          const int n_total_pages = sycl::min((pos0 + seg_m + kPageSize - 1) / kPageSize, max_p);
          const int seg_tid = j * kRowThreads + row_tid;
          const int seg_tot = seg_m * kRowThreads;
          for (int p = seg_tid; p < n_total_pages; p += seg_tot) {
            page_used[static_cast<size_t>(s) * max_p + p] = 0u;
          }
        }
      });

  // 2b. Non-speculative multi-slot step(): immediately flush newly closed 4-token blocks per segment
  if (!is_speculative) {
    const int max_closed = (seg_m + kBlockSize) / kBlockSize;
    q.parallel_for<MuseQsaMultiFlushK>(
        sycl::nd_range<1>(static_cast<size_t>(n_segs * max_closed) * 32, 32),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
          const int g = static_cast<int>(it.get_group(0));
          const int s = g / max_closed;
          const int bi = g - s * max_closed;
          const int lane = static_cast<int>(it.get_local_id(0));
          auto sg = it.get_sub_group();
          const int32_t *srec = seg_rec_d + static_cast<size_t>(s) * kernels::kSegRec;
          const int pos0 = srec[kernels::kSegPos];
          const int slot = srec[kernels::kSegSlot];
          if (slot < 0 || slot >= num_slots) return;
          const int b_first = pos0 / kBlockSize;
          const int b_last = (pos0 + seg_m) / kBlockSize;
          const int b = b_first + bi;
          if (b >= b_last || b < 0 || b >= max_b) return;
          const float *k_ring_slot = k_ring_all + static_cast<size_t>(slot) * kRawRing * kDim;
          sycl::half *k_blk_slot = k_blk_all + static_cast<size_t>(slot) * static_cast<size_t>(max_b) * kDim;
          float m[4] = {0.f, 0.f, 0.f, 0.f};
          for (int o = 0; o < kBlockSize; ++o) {
            const int t = b * kBlockSize + o;
            const float *src = k_ring_slot + static_cast<size_t>(t & (kRawRing - 1)) * kDim;
            for (int i = 0; i < 4; ++i) m[i] += src[lane + i * 32];
          }
          float ss = 0.0f;
          for (int i = 0; i < 4; ++i) {
            m[i] *= 0.25f;
            ss += m[i] * m[i];
          }
          const float inv = sycl::rsqrt(sycl::reduce_over_group(sg, ss, sycl::plus<float>()) / float(kDim) + eps);
          sycl::half *dst = k_blk_slot + static_cast<size_t>(b) * kDim;
          for (int i = 0; i < 4; ++i) {
            const int d = lane + i * 32;
            dst[d] = static_cast<sycl::half>((m[i] * inv) * b_norm[d]);
          }
        });
  }

  // 3a. Multi-slot native Xe2 FP16 XMX DPAS scorer:
  //     each segment s (seg_m <= 16 rows) fits in one 16 KiB SLM tile and scores against its own slot's k_blk!
  {
    constexpr int H = kHeads;
    constexpr int D = kDim;
    constexpr int T = 8;
    constexpr int NB = 16;
    constexpr int KS = 16;
    constexpr int MT = 8;
    constexpr int kTileH = 8 * KS;
    constexpr uint32_t kSlm = uint32_t(D / KS) * MT * kTileH * 2u;  // 16 KiB SLM
    const int wgs_per_seg = std::max(16, 256 / n_segs);             // ~256 WGs = 2,048 ESIMD threads across 32 Xe cores
    const int b_stride = wgs_per_seg * T * NB;
    q.parallel_for<MuseQsaMultiScoreXmxK>(
        sycl::nd_range<2>({static_cast<size_t>(n_segs), static_cast<size_t>(wgs_per_seg) * T}, {1, T}),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlm>();
          const int s = static_cast<int>(it.get_group(0));
          const int32_t *srec = seg_rec_d + static_cast<size_t>(s) * kernels::kSegRec;
          const int pos0 = srec[kernels::kSegPos];
          const int slot = srec[kernels::kSegSlot];
          if (slot < 0 || slot >= num_slots) return;
          const int sp_raw = pos0 / kPageSize;
          const int seam_page = sp_raw < max_p ? sp_raw : max_p;
          const int np_raw = seam_page * (kPageSize / kBlockSize);
          const int n_prior = np_raw < max_b ? np_raw : max_b;
          if (pos0 < min_sp || n_prior <= top_k) return;

          const int r_base = s * seg_m;
          const int n = seg_m;
          const int mt = (n * H + 7) / 8;
          const int tid = static_cast<int>(it.get_local_id(1));

          if (tid < mt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const int row = 2 * tid + i / 4;
              const int head = i % 4;
              esimd::simd<sycl::half, D> qv(sycl::half(0.0f));
              if (row < n) qv = esimd::block_load<sycl::half, D>(q_h + (static_cast<size_t>(r_base + row) * H + head) * D);
#pragma unroll
              for (int kk = 0; kk < D / KS; ++kk) {
                const uint32_t off = static_cast<uint32_t>((kk * MT + tid) * kTileH + i * KS) * 2u;
                esimd::slm_block_store<sycl::half, KS>(off, qv.template select<KS, 1>(kk * KS));
              }
            }
          }
          esimd::barrier();

          const uint32_t *kbase = reinterpret_cast<const uint32_t *>(
              k_blk_all + static_cast<size_t>(slot) * static_cast<size_t>(max_b) * D);
          const esimd::simd<uint32_t, NB> idx(0, 1);
          const int b_start = (static_cast<int>(it.get_group(1)) * T + tid) * NB;
          for (int b0 = b_start; b0 < n_prior; b0 += b_stride) {
            esimd::simd<uint32_t, (D / 2) * NB> bk;
#pragma unroll
            for (int kk = 0; kk < D / KS; ++kk) {
              bk.template select<8 * NB, 1>(kk * 8 * NB) =
                  esimd::load_2d<uint32_t, 8, NB, 1, true, false>(kbase, D * 2 - 1, max_b - 1, D * 2 - 1, kk * 8, b0);
            }
            const int rem = (n_prior - b0) < NB ? (n_prior - b0) : NB;
            for (int t = 0; t < mt; ++t) {
              esimd::simd<float, 8 * NB> acc(0.0f);
#pragma unroll
              for (int kk = 0; kk < D / KS; ++kk) {
                const uint32_t ab = static_cast<uint32_t>((kk * MT + t) * kTileH) * 2u;
                const esimd::simd<sycl::half, kTileH> a = esimd::slm_block_load<sycl::half, kTileH>(ab);
                const esimd::simd<sycl::half, 2 * 8 * NB> bh =
                    bk.template select<8 * NB, 1>(kk * 8 * NB).template bit_cast_view<sycl::half>();
                acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(acc, bh, a);
              }
#pragma unroll
              for (int ri = 0; ri < 2; ++ri) {
                const int row = 2 * t + ri;
                if (row >= n) break;
                esimd::simd<float, NB> sc =
                    esimd::max(esimd::simd<float, NB>(acc.template select<NB, 1>((ri * 4 + 0) * NB)), esimd::simd<float, NB>(0.0f)) +
                    esimd::max(esimd::simd<float, NB>(acc.template select<NB, 1>((ri * 4 + 1) * NB)), esimd::simd<float, NB>(0.0f)) +
                    esimd::max(esimd::simd<float, NB>(acc.template select<NB, 1>((ri * 4 + 2) * NB)), esimd::simd<float, NB>(0.0f)) +
                    esimd::max(esimd::simd<float, NB>(acc.template select<NB, 1>((ri * 4 + 3) * NB)), esimd::simd<float, NB>(0.0f));
                float *dst = scores + static_cast<size_t>(r_base + row) * max_b + b0;
                if (rem == NB) {
                  esimd::block_store<float, NB>(dst, sc);
                } else {
                  esimd::scatter<float, NB>(dst, idx * 4u, sc, idx < static_cast<uint32_t>(rem));
                }
              }
            }
          }
        });
  }

  // 3b. Parallel 8-way-padded SLM histogram over scores[r, n_prior(s)]
  {
    const int hist_wgs_per_row = std::min(16, std::max(4, 256 / cnt));
    constexpr int kHistThreads = 256;
    const int hist_stride = hist_wgs_per_row * kHistThreads;
    constexpr int kWays = 8;
    q.submit([&](sycl::handler &h) {
      sycl::local_accessor<uint32_t, 1> wg_hist(256 * kWays, h);
      h.parallel_for<MuseQsaMultiHistNK>(
          sycl::nd_range<1>(static_cast<size_t>(cnt) * hist_stride, kHistThreads),
          [=](sycl::nd_item<1> it) {
            const int wg = static_cast<int>(it.get_group(0));
            const int r = wg / hist_wgs_per_row;
            const int s = r / seg_m;
            const int32_t *srec = seg_rec_d + static_cast<size_t>(s) * kernels::kSegRec;
            const int pos0 = srec[kernels::kSegPos];
            const int slot = srec[kernels::kSegSlot];
            const int seam_page = sycl::min(pos0 / kPageSize, max_p);
            const int n_prior = sycl::min(seam_page * (kPageSize / kBlockSize), max_b);
            if (slot < 0 || slot >= num_slots || pos0 < min_sp || n_prior <= top_k) return;

            const int lid = static_cast<int>(it.get_local_id(0));
            const int tid = (wg % hist_wgs_per_row) * kHistThreads + lid;
            const int way = lid & (kWays - 1);

            for (int i = lid; i < 256 * kWays; i += kHistThreads) wg_hist[i] = 0u;
            sycl::group_barrier(it.get_group());

            const float *rsc = scores + static_cast<size_t>(r) * max_b;
            for (int b = tid; b < n_prior; b += hist_stride) {
              const uint32_t bin = score_bin8(rsc[b]);
              sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                               sycl::access::address_space::local_space>(wg_hist[static_cast<int>(bin) * kWays + way])
                  .fetch_add(1u);
            }
            sycl::group_barrier(it.get_group());

            uint32_t sum = 0u;
            for (int w = 0; w < kWays; ++w) sum += wg_hist[lid * kWays + w];
            if (sum != 0u) {
              sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                               sycl::access::address_space::global_space>(global_hist[static_cast<size_t>(r) * 256ull + lid])
                  .fetch_add(sum);
            }
          });
    });
  }

  // 4. O(256) threshold finder per row
  q.parallel_for<MuseQsaMultiFindThreshK>(
      sycl::nd_range<1>(static_cast<size_t>(cnt) * 32, 32),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        if (it.get_local_id(0) != 0) return;
        const int r = static_cast<int>(it.get_group(0));
        const int s = r / seg_m;
        const int32_t *srec = seg_rec_d + static_cast<size_t>(s) * kernels::kSegRec;
        const int pos0 = srec[kernels::kSegPos];
        const int slot = srec[kernels::kSegSlot];
        const int seam_page = sycl::min(pos0 / kPageSize, max_p);
        const int n_prior = sycl::min(seam_page * (kPageSize / kBlockSize), max_b);
        if (slot < 0 || slot >= num_slots || pos0 < min_sp || n_prior <= top_k) return;
        const uint32_t *rh = global_hist + static_cast<size_t>(r) * 256ull;
        uint32_t cum = 0u;
        uint32_t th = 0u;
        uint32_t tie_budget = 0u;
        for (int bin = 255; bin >= 0; --bin) {
          const uint32_t c = rh[bin];
          if (cum + c >= static_cast<uint32_t>(top_k)) {
            th = static_cast<uint32_t>(bin);
            tie_budget = static_cast<uint32_t>(top_k) - cum;
            break;
          }
          cum += c;
        }
        thresh_meta[r * 3 + 0] = th;
        thresh_meta[r * 3 + 1] = tie_budget;
        thresh_meta[r * 3 + 2] = 0u;
      });

  // 5. Parallel page bitmask packing per row + per-segment union page_used
  {
    const int pack_wgs_per_row = std::min(32, std::max(8, 256 / cnt));
    constexpr int kPackThreads = 256;
    const int pack_stride = pack_wgs_per_row * kPackThreads;
    q.parallel_for<MuseQsaMultiPackMasksK>(
        sycl::nd_range<1>(static_cast<size_t>(cnt) * pack_stride, kPackThreads),
        [=](sycl::nd_item<1> it) {
          const int wg = static_cast<int>(it.get_group(0));
          const int r = wg / pack_wgs_per_row;
          const int s = r / seg_m;
          const int tid = (wg % pack_wgs_per_row) * kPackThreads + static_cast<int>(it.get_local_id(0));
          const int32_t *srec = seg_rec_d + static_cast<size_t>(s) * kernels::kSegRec;
          const int pos0 = srec[kernels::kSegPos];
          const int slot = srec[kernels::kSegSlot];
          if (slot < 0 || slot >= num_slots) return;
          const int seam_page = sycl::min(pos0 / kPageSize, max_p);
          const int n_prior = sycl::min(seam_page * (kPageSize / kBlockSize), max_b);
          const int n_total_pages = sycl::min((pos0 + seg_m + kPageSize - 1) / kPageSize, max_p);
          uint16_t *rmask = plan_masks + static_cast<size_t>(r) * max_p;

          if (pos0 < min_sp || n_prior <= top_k) {
            for (int p = tid; p < n_total_pages; p += pack_stride) rmask[p] = 0xFFFFu;
            return;
          }

          const float *rsc = scores + static_cast<size_t>(r) * max_b;
          const uint32_t th = thresh_meta[r * 3 + 0];
          const uint32_t tie_budget = thresh_meta[r * 3 + 1];
          uint32_t *tie_ctr = thresh_meta + r * 3 + 2;

          for (int p = tid; p < seam_page; p += pack_stride) {
            uint16_t m = 0u;
            const int b0 = p * 16;
            for (int o = 0; o < 16; ++o) {
              const uint32_t b8 = score_bin8(rsc[b0 + o]);
              bool keep = (b8 > th);
              if (!keep && b8 == th) {
                const uint32_t tk = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                     sycl::access::address_space::global_space>(*tie_ctr)
                                        .fetch_add(1u);
                keep = (tk < tie_budget);
              }
              if (keep) m |= static_cast<uint16_t>(1u << o);
            }
            rmask[p] = m;
            if (m != 0u) {
              sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                               sycl::access::address_space::global_space>(page_used[static_cast<size_t>(s) * max_p + p])
                  .store(1u);
            }
          }
          for (int p = seam_page + tid; p < n_total_pages; p += pack_stride) {
            rmask[p] = 0xFFFFu;
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(page_used[static_cast<size_t>(s) * max_p + p])
                .store(1u);
          }
        });
  }

  // 6. Compact ascending union page list per segment s into plan_pages[s * max_p] / plan_counts[s]
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t, 1> scan(256, h);
    sycl::local_accessor<uint32_t, 1> base_out(1, h);
    h.parallel_for<MuseQsaMultiCompactPagesK>(
        sycl::nd_range<1>(static_cast<size_t>(n_segs) * 256, 256),
        [=](sycl::nd_item<1> it) {
          const int s = static_cast<int>(it.get_group(0));
          const int lid = static_cast<int>(it.get_local_id(0));
          const int32_t *srec = seg_rec_d + static_cast<size_t>(s) * kernels::kSegRec;
          const int pos0 = srec[kernels::kSegPos];
          const int slot = srec[kernels::kSegSlot];
          int32_t *dst_pages = plan_pages + static_cast<size_t>(s) * max_p;
          if (slot < 0 || slot >= num_slots) {
            if (lid == 0) plan_counts[s] = 0;
            return;
          }
          const int seam_page = sycl::min(pos0 / kPageSize, max_p);
          const int n_prior = sycl::min(seam_page * (kPageSize / kBlockSize), max_b);
          const int n_total_pages = sycl::min((pos0 + seg_m + kPageSize - 1) / kPageSize, max_p);

          if (pos0 < min_sp || n_prior <= top_k) {
            for (int p = lid; p < n_total_pages; p += 256) dst_pages[p] = p;
            if (lid == 0) plan_counts[s] = n_total_pages;
            return;
          }

          const uint32_t *used = page_used + static_cast<size_t>(s) * max_p;
          if (lid == 0) base_out[0] = 0u;
          sycl::group_barrier(it.get_group());

          for (int p0 = 0; p0 < n_total_pages; p0 += 256) {
            const int p = p0 + lid;
            const uint32_t flag = (p < n_total_pages && used[p] != 0u) ? 1u : 0u;
            scan[lid] = flag;
            sycl::group_barrier(it.get_group());
            for (int off = 1; off < 256; off <<= 1) {
              const uint32_t val = (lid >= off) ? (scan[lid] + scan[lid - off]) : scan[lid];
              sycl::group_barrier(it.get_group());
              scan[lid] = val;
              sycl::group_barrier(it.get_group());
            }
            const uint32_t chunk_base = base_out[0];
            if (flag) dst_pages[chunk_base + scan[lid] - 1u] = p;
            sycl::group_barrier(it.get_group());
            if (lid == 0) base_out[0] = chunk_base + scan[255];
            sycl::group_barrier(it.get_group());
          }
          if (lid == 0) plan_counts[s] = static_cast<int32_t>(base_out[0]);
        });
  });

  kernels::GqaTrainedPrefill plan;
  plan.pages = plan_pages;
  plan.counts = plan_counts;
  plan.masks = plan_masks;
  plan.pitch = max_p;
  plan.rows_per_group = seg_m;
  return plan;
}

void MuseKvQsa::commit_accepted_batch(int card, sycl::queue &q, const CommitItem *items, int n_items) {
  if (!items || n_items <= 0) return;
  if (n_items > kMaxSegments) throw std::invalid_argument("muse kvqsa: commit_accepted_batch exceeds kMaxSegments");
  CardData &cd = cards_[static_cast<size_t>(card)];
  int max_n_acc = 0;
  int max_closed = 0;
  for (int i = 0; i < n_items; ++i) {
    CommitItem it = items[i];
    if (it.n_acc < 0 || it.n_acc > kMaxDecodeRows) it.n_acc = 0;
    it.b_first = it.p0 / kBlockSize;
    const int64_t b_last = (it.p0 + it.n_acc) / kBlockSize;
    it.n_closed = static_cast<int32_t>(std::max<int64_t>(0, b_last - it.b_first));
    cd.commit_h[i] = it;
    if (it.n_acc > max_n_acc) max_n_acc = it.n_acc;
    if (it.n_closed > max_closed) max_closed = it.n_closed;
  }
  if (max_n_acc <= 0) return;

  q.memcpy(cd.commit_d, cd.commit_h, static_cast<size_t>(n_items) * sizeof(CommitItem));

  const CommitItem *commit_d = cd.commit_d;
  float *const *k_stage_ptrs = cd.k_stage_ptrs;
  float *const *k_ring_ptrs = cd.k_ring_ptrs;
  sycl::half *const *k_blk_ptrs = cd.k_blk_ptrs;
  float *const *norms_ptrs = cd.norms_ptrs;
  const int n_global = n_global_;
  const int num_slots = num_slots_;
  const int max_b = max_blocks_;
  const float eps = eps_;

  // 1. Batched copy of accepted staged rows into per-slot k_raw_ring across ALL global layers (1 launch total)
  q.parallel_for<MuseQsaCommitBatchCopyK>(
      sycl::nd_range<1>(static_cast<size_t>(n_items * n_global * max_n_acc) * 32, 32),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int wg = static_cast<int>(it.get_group(0));
        const int r = wg % max_n_acc;
        const int t = wg / max_n_acc;
        const int gi = t % n_global;
        const int idx = t / n_global;
        const int lane = static_cast<int>(it.get_local_id(0));
        const CommitItem ci = commit_d[idx];
        if (r >= ci.n_acc || ci.slot < 0 || ci.slot >= num_slots) return;
        const int local_r = ci.path_d ? ci.path_d[r] : r;
        const int src_r = ci.row_offset + local_r;
        if (src_r < 0 || src_r >= kMaxDecodeRows) return;
        const float *src = k_stage_ptrs[gi] + static_cast<size_t>(src_r) * kDim;
        float *dst = k_ring_ptrs[gi] +
                     (static_cast<size_t>(ci.slot) * kRawRing + static_cast<size_t>((ci.p0 + r) & (kRawRing - 1))) * kDim;
        for (int i = 0; i < 4; ++i) dst[lane + i * 32] = src[lane + i * 32];
      });

  // 2. Batched pooling of newly closed 4-token blocks into per-slot k_blk across ALL global layers (1 launch total)
  if (max_closed > 0) {
    q.parallel_for<MuseQsaCommitBatchPoolK>(
        sycl::nd_range<1>(static_cast<size_t>(n_items * n_global * max_closed) * 32, 32),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
          const int wg = static_cast<int>(it.get_group(0));
          const int bi = wg % max_closed;
          const int t = wg / max_closed;
          const int gi = t % n_global;
          const int idx = t / n_global;
          const int lane = static_cast<int>(it.get_local_id(0));
          auto sg = it.get_sub_group();
          const CommitItem ci = commit_d[idx];
          if (bi >= ci.n_closed || ci.slot < 0 || ci.slot >= num_slots) return;
          const int64_t b = ci.b_first + bi;
          if (b < 0 || b >= max_b) return;
          const float *k_ring_slot = k_ring_ptrs[gi] + static_cast<size_t>(ci.slot) * kRawRing * kDim;
          sycl::half *k_blk_slot = k_blk_ptrs[gi] + static_cast<size_t>(ci.slot) * static_cast<size_t>(max_b) * kDim;
          const float *b_norm = norms_ptrs[gi] + 2 * kDim;
          float m[4] = {0.f, 0.f, 0.f, 0.f};
          for (int o = 0; o < kBlockSize; ++o) {
            const int64_t pos = b * kBlockSize + o;
            const float *src = k_ring_slot + static_cast<size_t>(pos & (kRawRing - 1)) * kDim;
            for (int i = 0; i < 4; ++i) m[i] += src[lane + i * 32];
          }
          float ss = 0.0f;
          for (int i = 0; i < 4; ++i) {
            m[i] *= 0.25f;
            ss += m[i] * m[i];
          }
          const float inv = sycl::rsqrt(sycl::reduce_over_group(sg, ss, sycl::plus<float>()) / float(kDim) + eps);
          sycl::half *dst = k_blk_slot + static_cast<size_t>(b) * kDim;
          for (int i = 0; i < 4; ++i) {
            const int d = lane + i * 32;
            dst[d] = static_cast<sycl::half>((m[i] * inv) * b_norm[d]);
          }
        });
  }
}

void MuseKvQsa::commit_accepted(int card, sycl::queue &q, int slot, int64_t p0, const int32_t *path_d, int n_acc) {
  if (n_acc <= 0 || n_acc > kMaxDecodeRows) return;
  CommitItem item{};
  item.slot = slot;
  item.row_offset = 0;
  item.n_acc = n_acc;
  item.p0 = p0;
  item.path_d = path_d;
  commit_accepted_batch(card, q, &item, 1);
}

void MuseKvQsa::copy_slot(int card, sycl::queue &q, int dst_slot, int src_slot, int64_t pos_limit) {
  if (dst_slot == src_slot || pos_limit <= 0) return;
  CardData &cd = cards_[static_cast<size_t>(card)];
  const int n_blks = static_cast<int>(std::min<int64_t>(max_blocks_, (pos_limit + kBlockSize - 1) / kBlockSize));
  for (int gi = 0; gi < n_global_; ++gi) {
    if (n_blks > 0) {
      q.memcpy(cd.k_blk[static_cast<size_t>(gi)] + static_cast<size_t>(dst_slot) * static_cast<size_t>(max_blocks_) * kDim,
               cd.k_blk[static_cast<size_t>(gi)] + static_cast<size_t>(src_slot) * static_cast<size_t>(max_blocks_) * kDim,
               static_cast<size_t>(n_blks) * kDim * sizeof(sycl::half));
    }
    q.memcpy(cd.k_raw_ring[static_cast<size_t>(gi)] + static_cast<size_t>(dst_slot) * kRawRing * kDim,
             cd.k_raw_ring[static_cast<size_t>(gi)] + static_cast<size_t>(src_slot) * kRawRing * kDim,
             static_cast<size_t>(kRawRing) * kDim * sizeof(float));
  }
}

}  // namespace xenithium::arch::muse
