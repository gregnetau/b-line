// SPDX-License-Identifier: Apache-2.0
// Clean-room B-Line Mini (Inkling-2-Mini) 8-Global-Visit KVQSA Sparse Attention Indexer.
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

namespace xenithium::arch::inkling2 {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;

class InkQsaPrefillNormK;
class InkQsaPrefillPoolK;
class InkQsaPrefillTailK;
class InkQsaDecodePrepK;
class InkQsaDecodeFlushK;
class InkQsaScoreXmxK;
class InkQsaHistK;
class InkQsaFindThreshK;
class InkQsaSelectBlocksK;
class InkQsaFinalizeCountK;
class InkQsaCommitCopyK;
class InkQsaCommitPoolK;

// Monotone IEEE-754 non-negative float -> 8-bit bucket [0..255]:
//   sv <= 0.03125 (0x3D000000) -> 0
//   0.03125 .. 1984.0          -> 16 mantissa sub-bins per octave (6.25% width)
//   sv >= 1984.0               -> 255
inline uint32_t ink_score_bin8(float sv) {
  const float s = sycl::fmax(0.0f, sv);
  const uint32_t u = sycl::bit_cast<uint32_t>(s);
  if (u <= 0x3D000000u) return 0u;
  const uint32_t d = (u - 0x3D000000u) >> 19;
  return (d > 255u) ? 255u : d;
}

std::string resolve_inkling_qsa_file(const std::string &path) {
  namespace fs = std::filesystem;
  fs::path p(path);
  if (fs::is_regular_file(p)) return p.string();
  if (fs::is_directory(p)) {
    fs::path cand = p / "inkling2_kvqsa_global.safetensors";
    if (fs::is_regular_file(cand)) return cand.string();
    for (const auto &ent : fs::directory_iterator(p)) {
      if (ent.is_regular_file() && ent.path().extension() == ".safetensors") return ent.path().string();
    }
  }
  throw std::runtime_error("inkling2 kvqsa: safetensors file not found at  + path + ");
}

void read_f32_tensor(std::ifstream &ifs, const model::TensorInfo &ti, const std::vector<int64_t> &expected_shape,
                     std::vector<float> &out) {
  if (ti.dtype != model::DType::f32 || ti.shape != expected_shape) {
    throw std::runtime_error("inkling2 kvqsa: tensor  + ti.name +  expected F32 with matching shape");
  }
  const int64_t n = ti.numel();
  if (static_cast<uint64_t>(n) * sizeof(float) != ti.bytes) {
    throw std::runtime_error("inkling2 kvqsa: tensor  + ti.name +  byte size mismatch");
  }
  out.resize(static_cast<size_t>(n));
  ifs.seekg(static_cast<std::streamoff>(ti.offset), std::ios::beg);
  ifs.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(ti.bytes));
  if (!ifs) throw std::runtime_error("inkling2 kvqsa: failed reading tensor  + ti.name + ");
  for (float v : out) {
    if (!std::isfinite(v)) throw std::runtime_error("inkling2 kvqsa: non-finite F32 value in  + ti.name + ");
  }
}

inline uint16_t f32_to_bf16_bits(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

template <typename T>
T *alloc_dev(sycl::queue &q, size_t n, size_t &vram_bytes) {
  if (n == 0) return nullptr;
  T *p = sycl::malloc_device<T>(n, q);
  if (!p) throw std::runtime_error("inkling2 kvqsa: device allocation failed");
  vram_bytes += n * sizeof(T);
  return p;
}

}  // namespace

InklingKvQsa::~InklingKvQsa() {
  if (!q_) return;
  try { q_->wait(); } catch (...) {}
  auto free_p = [&](void *p) { if (p) sycl::free(p, *q_); };
  for (int gi = 0; gi < kNumGlobal; ++gi) {
    free_p(w_q_buf_[gi]);
    free_p(w_k_buf_[gi]);
    free_p(norms_[gi]);
    free_p(k_blk_[gi]);
    free_p(k_raw_ring_[gi]);
    free_p(k_stage_[gi]);
  }
  free_p(k_stage_ptrs_);
  free_p(k_ring_ptrs_);
  free_p(k_blk_ptrs_);
  free_p(norms_ptrs_);
  free_p(proj_q_);
  free_p(proj_k_);
  free_p(q_h_);
  free_p(scores_);
  free_p(global_hist_);
  free_p(thresh_meta_);
  free_p(sel_blocks_);
  free_p(sel_counts_);
}

std::unique_ptr<InklingKvQsa> InklingKvQsa::load(const std::string &path, const Config &cfg, sycl::queue &q,
                                                 int max_ctx, int num_slots, int rows_max, int top_k_blocks,
                                                 int min_sparse_pos) {
  const std::string file_path = resolve_inkling_qsa_file(path);
  std::vector<model::TensorInfo> tlist = model::read_safetensors_header(file_path, nullptr);
  std::unordered_map<std::string, model::TensorInfo> tmap;
  tmap.reserve(tlist.size());
  for (auto &ti : tlist) tmap.emplace(ti.name, std::move(ti));

  std::ifstream ifs(file_path, std::ios::binary);
  if (!ifs) throw std::runtime_error("inkling2 kvqsa: cannot open  + file_path + ");

  auto st = std::unique_ptr<InklingKvQsa>(new InklingKvQsa());
  st->q_ = &q;
  st->hidden_ = cfg.hidden;
  st->num_slots_ = std::max(1, num_slots);
  st->rows_max_ = std::max(kMaxDecodeRows, rows_max);
  const int raw_blocks = (std::max(1, max_ctx) + kBlockSize - 1) / kBlockSize + 16;
  st->max_blocks_ = ((raw_blocks + 15) / 16) * 16;
  st->top_k_ = std::clamp(top_k_blocks, 64, kMaxSelBlocks);
  st->min_sparse_pos_ = std::max(512, min_sparse_pos);
  st->eps_ = 1e-6f;

  constexpr int kQRows = kHeads * kDim;  // 512
  constexpr int kKRows = kDim;           // 128
  const size_t packed_q_elems = kernels::dense_packed_elems(kQRows, st->hidden_);
  const size_t packed_k_elems = kernels::dense_packed_elems(kKRows, st->hidden_);

  size_t vram = 0;
  std::vector<float> f_q, f_k, f_qn, f_kn, f_bn;
  std::vector<uint16_t> bf_q(static_cast<size_t>(kQRows) * st->hidden_);
  std::vector<uint16_t> bf_k(static_cast<size_t>(kKRows) * st->hidden_);
  std::vector<uint16_t> pk_q(packed_q_elems);
  std::vector<uint16_t> pk_k(packed_k_elems);
  std::vector<float> norms3(3 * kDim);

  for (int gi = 0; gi < kNumGlobal; ++gi) {
    const std::string pfx = "model.llm.layers." + std::to_string(kGlobals[gi].layer) +
                            ".pass_" + std::to_string(kGlobals[gi].pass) + ".attn._qsa_indexer.";
    auto get_ti = [&](const std::string &sfx) -> const model::TensorInfo & {
      auto it = tmap.find(pfx + sfx);
      if (it == tmap.end()) throw std::runtime_error("inkling2 kvqsa: missing tensor  + pfx + sfx + ");
      return it->second;
    };

    read_f32_tensor(ifs, get_ti("q_proj.weight"), {kQRows, st->hidden_}, f_q);
    read_f32_tensor(ifs, get_ti("k_proj.weight"), {kKRows, st->hidden_}, f_k);
    read_f32_tensor(ifs, get_ti("q_norm"), {kDim}, f_qn);
    read_f32_tensor(ifs, get_ti("k_norm"), {kDim}, f_kn);
    read_f32_tensor(ifs, get_ti("k_block_norm"), {kDim}, f_bn);

    for (size_t i = 0; i < bf_q.size(); ++i) bf_q[i] = f32_to_bf16_bits(f_q[i]);
    for (size_t i = 0; i < bf_k.size(); ++i) bf_k[i] = f32_to_bf16_bits(f_k[i]);
    kernels::pack_dense_bf16(bf_q.data(), kQRows, st->hidden_, pk_q.data());
    kernels::pack_dense_bf16(bf_k.data(), kKRows, st->hidden_, pk_k.data());

    std::memcpy(norms3.data(), f_qn.data(), kDim * sizeof(float));
    std::memcpy(norms3.data() + kDim, f_kn.data(), kDim * sizeof(float));
    std::memcpy(norms3.data() + 2 * kDim, f_bn.data(), kDim * sizeof(float));

    st->w_q_buf_[gi] = alloc_dev<uint16_t>(q, packed_q_elems, vram);
    st->w_k_buf_[gi] = alloc_dev<uint16_t>(q, packed_k_elems, vram);
    q.memcpy(st->w_q_buf_[gi], pk_q.data(), packed_q_elems * sizeof(uint16_t));
    q.memcpy(st->w_k_buf_[gi], pk_k.data(), packed_k_elems * sizeof(uint16_t));
    st->w_q_[gi] = kernels::DenseWeights{st->w_q_buf_[gi], nullptr, kernels::DenseKind::bf16, kQRows, st->hidden_, kernels::DenseL2::keep};
    st->w_k_[gi] = kernels::DenseWeights{st->w_k_buf_[gi], nullptr, kernels::DenseKind::bf16, kKRows, st->hidden_, kernels::DenseL2::keep};

    st->norms_[gi] = alloc_dev<float>(q, 3 * kDim, vram);
    q.memcpy(st->norms_[gi], norms3.data(), 3 * kDim * sizeof(float));

    const size_t blk_elems = static_cast<size_t>(st->num_slots_) * static_cast<size_t>(st->max_blocks_) * kDim;
    st->k_blk_[gi] = alloc_dev<sycl::half>(q, blk_elems, vram);
    const size_t ring_elems = static_cast<size_t>(st->num_slots_) * kRawRing * kDim;
    st->k_raw_ring_[gi] = alloc_dev<float>(q, ring_elems, vram);
    q.memset(st->k_raw_ring_[gi], 0, ring_elems * sizeof(float));
    st->k_stage_[gi] = alloc_dev<float>(q, static_cast<size_t>(kMaxDecodeRows) * kDim, vram);
  }

  st->k_stage_ptrs_ = alloc_dev<float *>(q, kNumGlobal, vram);
  st->k_ring_ptrs_ = alloc_dev<float *>(q, kNumGlobal, vram);
  st->k_blk_ptrs_ = alloc_dev<sycl::half *>(q, kNumGlobal, vram);
  st->norms_ptrs_ = alloc_dev<float *>(q, kNumGlobal, vram);
  q.memcpy(st->k_stage_ptrs_, st->k_stage_, kNumGlobal * sizeof(float *));
  q.memcpy(st->k_ring_ptrs_, st->k_raw_ring_, kNumGlobal * sizeof(float *));
  q.memcpy(st->k_blk_ptrs_, st->k_blk_, kNumGlobal * sizeof(sycl::half *));
  q.memcpy(st->norms_ptrs_, st->norms_, kNumGlobal * sizeof(float *));

  st->proj_q_ = alloc_dev<float>(q, static_cast<size_t>(kMaxDecodeRows) * kQRows, vram);
  st->proj_k_ = alloc_dev<float>(q, static_cast<size_t>(st->rows_max_) * kKRows, vram);
  st->q_h_ = alloc_dev<sycl::half>(q, static_cast<size_t>(kMaxDecodeRows) * kHeads * kDim, vram);
  st->scores_ = alloc_dev<float>(q, static_cast<size_t>(kMaxDecodeRows) * static_cast<size_t>(st->max_blocks_), vram);
  st->global_hist_ = alloc_dev<uint32_t>(q, static_cast<size_t>(kMaxDecodeRows) * 256ull, vram);
  st->thresh_meta_ = alloc_dev<uint32_t>(q, static_cast<size_t>(kMaxDecodeRows) * 4ull, vram);
  st->sel_blocks_ = alloc_dev<int32_t>(q, static_cast<size_t>(kMaxDecodeRows) * kMaxSelBlocks, vram);
  st->sel_counts_ = alloc_dev<int32_t>(q, static_cast<size_t>(kMaxDecodeRows), vram);
  q.wait();

  st->vram_bytes_ = vram;
  return st;
}

void InklingKvQsa::reset_slot(int slot) {
  if (!q_ || slot < 0 || slot >= num_slots_) return;
  for (int gi = 0; gi < kNumGlobal; ++gi) {
    float *ring = k_raw_ring_[gi] + static_cast<size_t>(slot) * kRawRing * kDim;
    q_->memset(ring, 0, static_cast<size_t>(kRawRing) * kDim * sizeof(float));
  }
}

void InklingKvQsa::prefill_keys(int gi, int slot, int pos0, int rows, const bf16 *x_k) {
  if (gi < 0 || gi >= kNumGlobal || rows <= 0 || slot < 0 || slot >= num_slots_) return;
  sycl::queue &q = *q_;
  float *proj_k = proj_k_;
  const float *k_norm = norms_[gi] + kDim;
  const float *b_norm = norms_[gi] + 2 * kDim;
  sycl::half *k_blk_slot = k_blk_[gi] + static_cast<size_t>(slot) * static_cast<size_t>(max_blocks_) * kDim;
  float *k_ring_slot = k_raw_ring_[gi] + static_cast<size_t>(slot) * kRawRing * kDim;
  const float eps = eps_;
  const int max_b = max_blocks_;

  // 1. Project K [rows, 128]
  if (rows <= 32) {
    kernels::dense_gemm(q, rows, x_k, w_k_[gi], proj_k);
  } else {
    kernels::PfOut po;
    po.f32 = proj_k;
    po.ld = kDim;
    kernels::pf_dense(q, rows, w_k_[gi], x_k, hidden_, po);
  }

  // 2. RMSNorm K in-place inside proj_k [rows, 128] (power-of-2 WG 32)
  q.parallel_for<InkQsaPrefillNormK>(
      sycl::nd_range<1>(static_cast<size_t>(rows) * 32, 32),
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

  // 3. Pool every 4-token block closing in [pos0, pos0 + rows - 1]
  const int b_first = pos0 / kBlockSize;
  const int b_last = (pos0 + rows) / kBlockSize;
  const int n_closed = std::max(0, b_last - b_first);
  if (n_closed > 0) {
    q.parallel_for<InkQsaPrefillPoolK>(
        sycl::nd_range<1>(static_cast<size_t>(n_closed) * 32, 32),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
          const int bi = static_cast<int>(it.get_group(0));
          const int lane = static_cast<int>(it.get_local_id(0));
          auto sg = it.get_sub_group();
          const int b = b_first + bi;
          if (b < 0 || b >= max_b) return;
          float m[4] = {0.f, 0.f, 0.f, 0.f};
          for (int o = 0; o < kBlockSize; ++o) {
            const int t = b * kBlockSize + o;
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

  // 4. Save the last min(rows, 4) normalized keys into k_raw_ring for the next chunk/decode seam
  const int n_tail = std::min(rows, kBlockSize);
  const int r_start = rows - n_tail;
  q.parallel_for<InkQsaPrefillTailK>(
      sycl::nd_range<1>(static_cast<size_t>(n_tail) * 32, 32),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int ti = static_cast<int>(it.get_group(0));
        const int lane = static_cast<int>(it.get_local_id(0));
        const int r = r_start + ti;
        const int t = pos0 + r;
        const float *src = proj_k + static_cast<size_t>(r) * kDim;
        float *dst = k_ring_slot + static_cast<size_t>(t & (kRawRing - 1)) * kDim;
        for (int i = 0; i < 4; ++i) dst[lane + i * 32] = src[lane + i * 32];
      });
}

QsaPlan InklingKvQsa::decode_plan(int gi, int slot, const int32_t *pos_word_d, int rows,
                                  const bf16 *x_q, const bf16 *x_k, bool is_speculative) {
  if (gi < 0 || gi >= kNumGlobal || slot < 0 || slot >= num_slots_ || rows < 1 || rows > kMaxDecodeRows || !pos_word_d) {
    throw std::invalid_argument("inkling2 kvqsa: invalid decode_plan arguments");
  }
  sycl::queue &q = *q_;
  float *proj_q = proj_q_;
  float *proj_k = proj_k_;
  sycl::half *q_h = q_h_;
  const float *q_norm = norms_[gi];
  const float *k_norm = norms_[gi] + kDim;
  const float *b_norm = norms_[gi] + 2 * kDim;
  sycl::half *k_blk_slot = k_blk_[gi] + static_cast<size_t>(slot) * static_cast<size_t>(max_blocks_) * kDim;
  float *k_ring_slot = k_raw_ring_[gi] + static_cast<size_t>(slot) * kRawRing * kDim;
  float *k_stage = k_stage_[gi];
  float *scores = scores_;
  uint32_t *global_hist = global_hist_;
  uint32_t *thresh_meta = thresh_meta_;
  int32_t *sel_blocks = sel_blocks_;
  int32_t *sel_counts = sel_counts_;
  const float eps = eps_;
  const int max_b = max_blocks_;
  const int top_k = top_k_;
  const int min_sp = min_sparse_pos_;

  // 1. Separate Q (from x_q) and K (from x_k) projections via native Xe2 BF16 dense_gemm
  kernels::dense_gemm(q, rows, x_q, w_q_[gi], proj_q);
  kernels::dense_gemm(q, rows, x_k, w_k_[gi], proj_k);

  // 2a. RMSNorm Q -> FP16 q_h, K -> FP32 k_stage (+ k_raw_ring if non-speculative), and zero global_hist.
  //     Strictly power-of-2 32-thread (1 sub-group) WGs on Xe2!
  constexpr int kRowThreads = (kHeads + 1) * 32;  // 160 threads (5 WGs of 32) per row
  q.parallel_for<InkQsaDecodePrepK>(
      sycl::nd_range<1>(static_cast<size_t>(rows) * kRowThreads, 32),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int wg = static_cast<int>(it.get_group(0));
        const int r = wg / (kHeads + 1);
        const int h = wg % (kHeads + 1);
        const int lane = static_cast<int>(it.get_local_id(0));
        const int row_tid = h * 32 + lane;
        auto sg = it.get_sub_group();
        const int pos0 = pos_word_d[0];

        const float *src = (h < kHeads) ? (proj_q + (static_cast<size_t>(r) * kHeads + h) * kDim)
                                        : (proj_k + static_cast<size_t>(r) * kDim);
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
          float *ring_dst = k_ring_slot + static_cast<size_t>((pos0 + r) & (kRawRing - 1)) * kDim;
          for (int i = 0; i < 4; ++i) {
            const int d = lane + i * 32;
            const float val = (v[i] * inv) * k_norm[d];
            st_dst[d] = val;
            if (!is_speculative) ring_dst[d] = val;
          }
        }
        // Unconditionally zero all 256 histogram bins for row r (0..95, 96..159, 160..255)
        for (int idx = row_tid; idx < 256; idx += kRowThreads) {
          global_hist[static_cast<size_t>(r) * 256ull + idx] = 0u;
        }
      });

  // 2b. Non-speculative step(): flush newly closed 4-token blocks into k_blk_slot
  if (!is_speculative) {
    const int max_closed = (rows + kBlockSize) / kBlockSize;
    q.parallel_for<InkQsaDecodeFlushK>(
        sycl::nd_range<1>(static_cast<size_t>(max_closed) * 32, 32),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
          const int bi = static_cast<int>(it.get_group(0));
          const int lane = static_cast<int>(it.get_local_id(0));
          auto sg = it.get_sub_group();
          const int pos0 = pos_word_d[0];
          const int b_first = pos0 / kBlockSize;
          const int b_last = (pos0 + rows) / kBlockSize;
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

  // 3a. Native Xe2 FP16 XMX DPAS block scorer over all n_prior = pos0 / 4 blocks
  {
    constexpr int H = kHeads;
    constexpr int D = kDim;
    constexpr int T = 8;
    constexpr int NB = 16;
    constexpr int KS = 16;
    constexpr int MT = 8;
    constexpr int kTileH = 8 * KS;
    constexpr uint32_t kSlm = uint32_t(D / KS) * MT * kTileH * 2u;  // 16 KiB SLM
    const int n_rchunks = (rows + 15) / 16;
    constexpr int kXmxWgs = 64;  // 512 ESIMD HW threads across 32 Xe cores
    constexpr int kBStride = kXmxWgs * T * NB;
    q.parallel_for<InkQsaScoreXmxK>(
        sycl::nd_range<2>({static_cast<size_t>(n_rchunks), static_cast<size_t>(kXmxWgs) * T}, {1, T}),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlm>();
          const int pos0 = pos_word_d[0];
          const int np_raw = pos0 / kBlockSize;
          const int n_prior = np_raw < max_b ? np_raw : max_b;
          if (pos0 < min_sp || n_prior <= top_k) return;

          const int r_base = static_cast<int>(it.get_group(0)) * 16;
          const int n = (rows - r_base) < 16 ? (rows - r_base) : 16;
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
  }

  // 3b. Parallel 8-way-padded SLM histogram over scores[rows, n_prior]
  {
    const int hist_wgs = std::min(16, std::max(4, 128 / rows));
    constexpr int kHistThreads = 256;
    const int hist_stride = hist_wgs * kHistThreads;
    constexpr int kWays = 8;
    q.submit([&](sycl::handler &h) {
      sycl::local_accessor<uint32_t, 1> wg_hist(256 * kWays, h);
      h.parallel_for<InkQsaHistK>(
          sycl::nd_range<1>(static_cast<size_t>(rows) * hist_stride, kHistThreads),
          [=](sycl::nd_item<1> it) {
            const int pos0 = pos_word_d[0];
            const int n_prior = sycl::min(pos0 / kBlockSize, max_b);
            if (pos0 < min_sp || n_prior <= top_k) return;

            const int wg = static_cast<int>(it.get_group(0));
            const int r = wg / hist_wgs;
            const int lid = static_cast<int>(it.get_local_id(0));
            const int tid = (wg % hist_wgs) * kHistThreads + lid;
            const int way = lid & (kWays - 1);

            for (int i = lid; i < 256 * kWays; i += kHistThreads) wg_hist[i] = 0u;
            sycl::group_barrier(it.get_group());

            const float *rsc = scores + static_cast<size_t>(r) * max_b;
            for (int b = tid; b < n_prior; b += hist_stride) {
              const uint32_t bin = ink_score_bin8(rsc[b]);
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

  // 4. O(256) threshold finder per row (sets sel_counts[r] = -1 for dense fallback)
  q.parallel_for<InkQsaFindThreshK>(
      sycl::nd_range<1>(static_cast<size_t>(rows) * 32, 32),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        if (it.get_local_id(0) != 0) return;
        const int r = static_cast<int>(it.get_group(0));
        const int pos0 = pos_word_d[0];
        const int n_prior = sycl::min(pos0 / kBlockSize, max_b);
        if (pos0 < min_sp || n_prior <= top_k) {
          sel_counts[r] = -1;
          return;
        }
        const uint32_t *rh = global_hist + static_cast<size_t>(r) * 256ull;
        uint32_t cum = 0u, th = 0u, tie_budget = 0u;
        for (int bin = 255; bin >= 0; --bin) {
          const uint32_t c = rh[bin];
          if (cum + c >= static_cast<uint32_t>(top_k)) {
            th = static_cast<uint32_t>(bin);
            tie_budget = static_cast<uint32_t>(top_k) - cum;
            break;
          }
          cum += c;
        }
        thresh_meta[r * 4 + 0] = th;
        thresh_meta[r * 4 + 1] = tie_budget;
        thresh_meta[r * 4 + 2] = 0u;  // tie_ctr
        thresh_meta[r * 4 + 3] = 0u;  // out_ctr
        sel_counts[r] = 0;
      });

  // 5. Parallel top-K block compaction into sel_blocks[r * kMaxSelBlocks + 0..sel_cnt)
  {
    const int sel_wgs = std::min(16, std::max(4, 128 / rows));
    constexpr int kSelThreads = 256;
    const int sel_stride = sel_wgs * kSelThreads;
    constexpr int kPitch = kMaxSelBlocks;
    q.parallel_for<InkQsaSelectBlocksK>(
        sycl::nd_range<1>(static_cast<size_t>(rows) * sel_stride, kSelThreads),
        [=](sycl::nd_item<1> it) {
          const int pos0 = pos_word_d[0];
          const int n_prior = sycl::min(pos0 / kBlockSize, max_b);
          if (pos0 < min_sp || n_prior <= top_k) return;

          const int wg = static_cast<int>(it.get_group(0));
          const int r = wg / sel_wgs;
          const int tid = (wg % sel_wgs) * kSelThreads + static_cast<int>(it.get_local_id(0));
          const float *rsc = scores + static_cast<size_t>(r) * max_b;
          const uint32_t th = thresh_meta[r * 4 + 0];
          const uint32_t tie_budget = thresh_meta[r * 4 + 1];
          uint32_t *tie_ctr = thresh_meta + r * 4 + 2;
          uint32_t *out_ctr = thresh_meta + r * 4 + 3;
          int32_t *dst = sel_blocks + static_cast<size_t>(r) * kPitch;

          for (int b = tid; b < n_prior; b += sel_stride) {
            const uint32_t b8 = ink_score_bin8(rsc[b]);
            bool keep = (b8 > th);
            if (!keep && b8 == th) {
              const uint32_t tk = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                   sycl::access::address_space::global_space>(*tie_ctr)
                                      .fetch_add(1u);
              keep = (tk < tie_budget);
            }
            if (keep) {
              const uint32_t idx = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                    sycl::access::address_space::global_space>(*out_ctr)
                                       .fetch_add(1u);
              if (idx < static_cast<uint32_t>(kPitch)) dst[idx] = b;
            }
          }
        });
  }

  // 6. Finalize clamped sel_counts[r]
  {
    constexpr int kPitch = kMaxSelBlocks;
    q.parallel_for<InkQsaFinalizeCountK>(
        sycl::nd_range<1>(static_cast<size_t>(rows) * 32, 32),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
          if (it.get_local_id(0) != 0) return;
          const int r = static_cast<int>(it.get_group(0));
          if (sel_counts[r] < 0) return;
          const uint32_t n = thresh_meta[r * 4 + 3];
          sel_counts[r] = static_cast<int32_t>(n < static_cast<uint32_t>(kPitch) ? n : static_cast<uint32_t>(kPitch));
        });
  }

  QsaPlan plan;
  plan.blocks = sel_blocks;
  plan.counts = sel_counts;
  plan.pitch = kMaxSelBlocks;
  return plan;
}

void InklingKvQsa::commit_accepted(int slot, int pos0, int n_acc) {
  if (!q_ || slot < 0 || slot >= num_slots_ || n_acc <= 0 || n_acc > kMaxDecodeRows) return;
  sycl::queue &q = *q_;
  float *const *k_stage_ptrs = k_stage_ptrs_;
  float *const *k_ring_ptrs = k_ring_ptrs_;
  sycl::half *const *k_blk_ptrs = k_blk_ptrs_;
  float *const *norms_ptrs = norms_ptrs_;
  const int max_b = max_blocks_;
  const float eps = eps_;

  // 1. Copy accepted staged keys into per-slot k_raw_ring across all 8 global visits (1 launch)
  q.parallel_for<InkQsaCommitCopyK>(
      sycl::nd_range<1>(static_cast<size_t>(kNumGlobal * n_acc) * 32, 32),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int wg = static_cast<int>(it.get_group(0));
        const int gi = wg / n_acc;
        const int r = wg % n_acc;
        const int lane = static_cast<int>(it.get_local_id(0));
        const float *src = k_stage_ptrs[gi] + static_cast<size_t>(r) * kDim;
        float *dst = k_ring_ptrs[gi] +
                     (static_cast<size_t>(slot) * kRawRing + static_cast<size_t>((pos0 + r) & (kRawRing - 1))) * kDim;
        for (int i = 0; i < 4; ++i) dst[lane + i * 32] = src[lane + i * 32];
      });

  // 2. Pool newly closed 4-token blocks into k_blk across all 8 global visits (1 launch)
  const int b_first = pos0 / kBlockSize;
  const int b_last = (pos0 + n_acc) / kBlockSize;
  const int n_closed = std::max(0, b_last - b_first);
  if (n_closed > 0) {
    q.parallel_for<InkQsaCommitPoolK>(
        sycl::nd_range<1>(static_cast<size_t>(kNumGlobal * n_closed) * 32, 32),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
          const int wg = static_cast<int>(it.get_group(0));
          const int gi = wg / n_closed;
          const int bi = wg % n_closed;
          const int lane = static_cast<int>(it.get_local_id(0));
          auto sg = it.get_sub_group();
          const int b = b_first + bi;
          if (b < 0 || b >= max_b) return;
          const float *k_ring_slot = k_ring_ptrs[gi] + static_cast<size_t>(slot) * kRawRing * kDim;
          sycl::half *k_blk_slot = k_blk_ptrs[gi] + static_cast<size_t>(slot) * static_cast<size_t>(max_b) * kDim;
          const float *b_norm = norms_ptrs[gi] + 2 * kDim;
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
}

}  // namespace xenithium::arch::inkling2
