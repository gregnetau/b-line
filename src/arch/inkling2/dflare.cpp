#include "dflare.hpp"
#include "kernels.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>

#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/gemm/w4a16_gemm.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::arch::inkling2 {

namespace {

struct MappedSt {
  int fd = -1;
  uint8_t *base = nullptr;
  size_t size = 0;
  struct Ten {
    std::string dtype;
    std::vector<int64_t> shape;
    const uint8_t *ptr = nullptr;
    size_t nbytes = 0;
  };
  std::unordered_map<std::string, Ten> map;

  explicit MappedSt(const std::string &path) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("dflare: cannot open " + path);
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 8) {
      ::close(fd);
      throw std::runtime_error("dflare: bad file " + path);
    }
    size = static_cast<size_t>(st.st_size);
    void *m = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) {
      ::close(fd);
      throw std::runtime_error("dflare: mmap failed " + path);
    }
    base = static_cast<uint8_t *>(m);
    uint64_t hlen = 0;
    std::memcpy(&hlen, base, 8);
    std::string hstr(reinterpret_cast<const char *>(base + 8), static_cast<size_t>(hlen));
    json::Value root;
    std::string err;
    if (!json::parse(hstr, root, &err) || !root.is_object()) {
      ::munmap(base, size);
      ::close(fd);
      throw std::runtime_error("dflare: json " + err);
    }
    const size_t data_off = static_cast<size_t>(8 + hlen);
    for (const auto &kv : root.obj) {
      if (kv.first == "__metadata__" || !kv.second.is_object()) continue;
      const std::string *dt = kv.second.get_string("dtype");
      const json::Value *sh = kv.second.get_array("shape");
      const json::Value *offs = kv.second.get_array("data_offsets");
      if (!dt || !sh || !offs || offs->arr.size() != 2) continue;
      const uint64_t s = static_cast<uint64_t>(offs->arr[0].num);
      const uint64_t e = static_cast<uint64_t>(offs->arr[1].num);
      Ten t;
      t.dtype = *dt;
      for (const auto &d : sh->arr) t.shape.push_back(static_cast<int64_t>(d.num));
      t.ptr = base + data_off + s;
      t.nbytes = static_cast<size_t>(e - s);
      map.emplace(kv.first, std::move(t));
    }
  }
  ~MappedSt() {
    if (base) ::munmap(base, size);
    if (fd >= 0) ::close(fd);
  }
  const Ten &at(const std::string &k) const {
    auto it = map.find(k);
    if (it == map.end()) throw std::runtime_error("dflare: missing tensor " + k);
    return it->second;
  }
};

// Full-precision NeoX RoPE (strictly sycl::sin/cos, ZERO native::sin/cos per Cookbook Rule C14!).
sycl::event k_dflare_qk_norm_rope(sycl::queue &q, const float *qkv_in, bf16 *q_out, bf16 *k_out, bf16 *v_out,
                                  const bf16 *qn_w, const bf16 *kn_w,
                                  int rows, int heads, int kv_heads, int head_dim, int pos0,
                                  float theta, float eps, bool has_q) {
  const int n_h = (has_q ? heads : 0) + kv_heads;
  const int total = rows * n_h;
  const int q_dim = heads * head_dim;
  const int kv_dim = kv_heads * head_dim;
  const int stride = has_q ? (q_dim + 2 * kv_dim) : (2 * kv_dim);
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sm(sycl::range<1>(128), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(total) * 128, 128), [=](sycl::nd_item<1> it) {
      const int g = static_cast<int>(it.get_group(0));
      const int t = g / n_h;
      const int hh = g % n_h;
      const int d = static_cast<int>(it.get_local_id(0));
      const bool is_q = has_q && (hh < heads);
      const int hd = is_q ? hh : (has_q ? (hh - heads) : hh);
      const float *src = qkv_in + static_cast<size_t>(t) * stride + (is_q ? (hd * head_dim) : ((has_q ? q_dim : 0) + hd * head_dim));
      const float v = src[d];
      sm[d] = v * v;
      sycl::group_barrier(it.get_group());
      for (int s = 64; s > 0; s >>= 1) {
        if (d < s) sm[d] += sm[d + s];
        sycl::group_barrier(it.get_group());
      }
      const float inv = sycl::rsqrt(sm[0] / static_cast<float>(head_dim) + eps);
      const bf16 *nw = is_q ? qn_w : kn_w;
      const float xn = static_cast<float>(bf16(v * inv * static_cast<float>(nw[d])));
      sm[d] = xn;
      sycl::group_barrier(it.get_group());

      const int half = head_dim / 2;
      const int pair = d % half;
      const float inv_freq = sycl::pow(theta, -2.0f * static_cast<float>(pair) / static_cast<float>(head_dim));
      const float ang = static_cast<float>(pos0 + t) * inv_freq;
      const float cs = sycl::cos(ang);
      const float sn = sycl::sin(ang);
      const float x1 = sm[pair];
      const float x2 = sm[pair + half];
      const float rot = (d < half) ? (x1 * cs - x2 * sn) : (x2 * cs + x1 * sn);
      if (is_q) {
        q_out[(static_cast<size_t>(t) * heads + hd) * head_dim + d] = bf16(rot);
      } else {
        k_out[(static_cast<size_t>(t) * kv_heads + hd) * head_dim + d] = bf16(rot);
        if (v_out) {
          const float *vsrc = qkv_in + static_cast<size_t>(t) * stride + (has_q ? (q_dim + kv_dim) : kv_dim) + hd * head_dim;
          v_out[(static_cast<size_t>(t) * kv_heads + hd) * head_dim + d] = bf16(vsrc[d]);
        }
      }
    });
  });
}

sycl::event k_mix_rmsnorm(sycl::queue &q, const bf16 *taps, const float *alpha, const bf16 *norm_w,
                          bf16 *out, int rows, int hidden, float eps) {
  constexpr int kWG = 128;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sm(sycl::range<1>(kWG), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWG, kWG), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group(0));
      const int tid = static_cast<int>(it.get_local_id(0));
      const float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2], a3 = alpha[3];
      const bf16 *tr = taps + static_cast<size_t>(r) * 4 * hidden;
      float ssq = 0.0f;
      for (int c = tid; c < hidden; c += kWG) {
        const float m = a0 * static_cast<float>(tr[0 * hidden + c]) + a1 * static_cast<float>(tr[1 * hidden + c]) +
                        a2 * static_cast<float>(tr[2 * hidden + c]) + a3 * static_cast<float>(tr[3 * hidden + c]);
        ssq += m * m;
      }
      sm[tid] = ssq;
      sycl::group_barrier(it.get_group());
      for (int s = kWG / 2; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        sycl::group_barrier(it.get_group());
      }
      const float inv = sycl::rsqrt(sm[0] / static_cast<float>(hidden) + eps);
      bf16 *dst = out + static_cast<size_t>(r) * hidden;
      for (int c = tid; c < hidden; c += kWG) {
        const float m = a0 * static_cast<float>(tr[0 * hidden + c]) + a1 * static_cast<float>(tr[1 * hidden + c]) +
                        a2 * static_cast<float>(tr[2 * hidden + c]) + a3 * static_cast<float>(tr[3 * hidden + c]);
        dst[c] = bf16(m * inv * static_cast<float>(norm_w[c]));
      }
    });
  });
}

sycl::event k_silu_mul_f32_to_bf16(sycl::queue &q, const float *gu, bf16 *out, int rows, int inter) {
  const int64_t total = static_cast<int64_t>(rows) * inter;
  constexpr int kWG = 256;
  const size_t g = static_cast<size_t>((total + kWG - 1) / kWG) * kWG;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(g, kWG), [=](sycl::nd_item<1> it) {
      const int64_t idx = static_cast<int64_t>(it.get_global_id(0));
      if (idx >= total) return;
      const int r = static_cast<int>(idx / inter);
      const int c = static_cast<int>(idx % inter);
      const float gv = gu[static_cast<size_t>(r) * (2 * inter) + c];
      const float uv = gu[static_cast<size_t>(r) * (2 * inter) + inter + c];
      const float silu = gv / (1.0f + sycl::exp(-gv));
      out[idx] = bf16(silu * uv);
    });
  });
}

sycl::event k_add_rmsnorm_f32_bf16(sycl::queue &q, const float *delta, bf16 *res, const bf16 *norm_w,
                                   bf16 *out, int rows, int hidden, float eps) {
  constexpr int kWG = 128;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sm(sycl::range<1>(kWG), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWG, kWG), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group(0));
      const int tid = static_cast<int>(it.get_local_id(0));
      const size_t base = static_cast<size_t>(r) * hidden;
      float ssq = 0.0f;
      for (int c = tid; c < hidden; c += kWG) {
        const float v = static_cast<float>(res[base + c]) + delta[base + c];
        const bf16 vb = bf16(v);
        res[base + c] = vb;
        const float vf = static_cast<float>(vb);
        ssq += vf * vf;
      }
      sm[tid] = ssq;
      sycl::group_barrier(it.get_group());
      for (int s = kWG / 2; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        sycl::group_barrier(it.get_group());
      }
      const float inv = sycl::rsqrt(sm[0] / static_cast<float>(hidden) + eps);
      for (int c = tid; c < hidden; c += kWG) {
        out[base + c] = bf16(static_cast<float>(res[base + c]) * inv * static_cast<float>(norm_w[c]));
      }
    });
  });
}

// Fill rows 1..block-1 of d_res with mask_embed in 1 launch (replaces 7 separate device memcpys!).
sycl::event k_dflare_init_block(sycl::queue &q, const bf16 *mask_embed, bf16 *d_res, int block, int hidden) {
  const int n_rows = block - 1;
  if (n_rows <= 0) return {};
  constexpr int kWG = 256;
  const int64_t total = static_cast<int64_t>(n_rows) * hidden;
  const size_t gsize = static_cast<size_t>((total + kWG - 1) / kWG) * kWG;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(gsize, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int64_t idx = static_cast<int64_t>(it.get_global_id(0));
      if (idx >= total) return;
      const int r = 1 + static_cast<int>(idx / hidden);
      const int c = static_cast<int>(idx % hidden);
      d_res[static_cast<size_t>(r) * hidden + c] = mask_embed[c];
    });
  });
}

// Fast subgroup-16 Split-K bidirectional block attention over context KV [0..ctx_len) + block KV [0..block).
// ZERO workgroup barriers inside the context KV loop (replaces 8 barriers/token SLM tree reduction!).
sycl::event k_dflare_block_attn(sycl::queue &q, const bf16 *q_blk, const bf16 *k_blk, const bf16 *v_blk,
                                const bf16 *k_ctx, const bf16 *v_ctx, bf16 *out,
                                int block, int ctx_len, int ctx_cap, bool is_local, int win,
                                int heads, int kv_heads, int head_dim) {
  const int gqa = heads / kv_heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const int total = block * heads;

  if (head_dim == 128) {
    constexpr int kSp = 8;  // 8 splits/WG = 128 threads = 8 subgroups per (row, head)
    return q.submit([&](sycl::handler &h) {
      sycl::local_accessor<float, 1> sm_o(sycl::range<1>(kSp * 128), h);
      sycl::local_accessor<float, 1> sm_m(sycl::range<1>(kSp), h);
      sycl::local_accessor<float, 1> sm_l(sycl::range<1>(kSp), h);
      h.parallel_for(
          sycl::nd_range<1>(static_cast<size_t>(total) * (kSp * 16), kSp * 16),
          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int g = static_cast<int>(it.get_group(0));
            const int sp = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int r = g / heads;
            const int hd = g % heads;
            const int kh = hd / gqa;
            const int d0 = lane * 8;
            constexpr float kLog2E = 1.4426950408889634f;

            const size_t qoff = (static_cast<size_t>(r) * heads + hd) * 128 + d0;
            float qv[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) qv[j] = static_cast<float>(q_blk[qoff + j]) * scale;

            const int k_start = is_local ? sycl::max(0, ctx_len - win) : 0;
            const int k_span = sycl::max(0, ctx_len - k_start);
            const int k0 = k_start + (k_span * sp) / kSp;
            const int k1 = k_start + (k_span * (sp + 1)) / kSp;

            float m_cur = -std::numeric_limits<float>::infinity();
            float l_cur = 0.0f;
            float acc[8] = {};

            for (int kp = k0; kp < k1; ++kp) {
              const int slot = is_local ? (kp % ctx_cap) : kp;
              const size_t koff = (static_cast<size_t>(slot) * kv_heads + kh) * 128 + d0;
              float dot = 0.0f;
#pragma unroll
              for (int j = 0; j < 8; ++j) dot += qv[j] * static_cast<float>(k_ctx[koff + j]);
              const float sc = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
              const float m_new = sycl::fmax(m_cur, sc);
              const float a = (m_cur > -1e29f) ? sycl::exp2((m_cur - m_new) * kLog2E) : 0.0f;
              const float p = sycl::exp2((sc - m_new) * kLog2E);
              l_cur = l_cur * a + p;
              m_cur = m_new;
#pragma unroll
              for (int j = 0; j < 8; ++j) acc[j] = acc[j] * a + p * static_cast<float>(v_ctx[koff + j]);
            }

            // Subgroup 0 also covers the bidirectional block KV [0..block) (8 tokens)
            if (sp == 0) {
              for (int br = 0; br < block; ++br) {
                const size_t koff = (static_cast<size_t>(br) * kv_heads + kh) * 128 + d0;
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) dot += qv[j] * static_cast<float>(k_blk[koff + j]);
                const float sc = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                const float m_new = sycl::fmax(m_cur, sc);
                const float a = (m_cur > -1e29f) ? sycl::exp2((m_cur - m_new) * kLog2E) : 0.0f;
                const float p = sycl::exp2((sc - m_new) * kLog2E);
                l_cur = l_cur * a + p;
                m_cur = m_new;
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] = acc[j] * a + p * static_cast<float>(v_blk[koff + j]);
              }
            }

            const int base = sp * 128 + d0;
#pragma unroll
            for (int j = 0; j < 8; ++j) sm_o[base + j] = acc[j];
            if (lane == 0) {
              sm_m[sp] = m_cur;
              sm_l[sp] = l_cur;
            }
            sycl::group_barrier(it.get_group());

            if (sp == 0) {
              float m_all = -std::numeric_limits<float>::infinity();
#pragma unroll
              for (int s = 0; s < kSp; ++s) m_all = sycl::fmax(m_all, sm_m[s]);
              float l_all = 0.0f;
              float o_all[8] = {};
#pragma unroll
              for (int s = 0; s < kSp; ++s) {
                const float ls = sm_l[s];
                if (ls > 0.0f) {
                  const float w = sycl::exp2((sm_m[s] - m_all) * kLog2E);
                  l_all += ls * w;
                  const int sb = s * 128 + d0;
#pragma unroll
                  for (int j = 0; j < 8; ++j) o_all[j] += sm_o[sb + j] * w;
                }
              }
              const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
              const size_t ooff = (static_cast<size_t>(r) * heads + hd) * 128 + d0;
#pragma unroll
              for (int j = 0; j < 8; ++j) out[ooff + j] = bf16(o_all[j] * inv_l);
            }
          });
    });
  }

  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sm(sycl::range<1>(head_dim), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(total) * head_dim, head_dim), [=](sycl::nd_item<1> it) {
      const int g = static_cast<int>(it.get_group(0));
      const int r = g / heads;
      const int hd = g % heads;
      const int kh = hd / gqa;
      const int d = static_cast<int>(it.get_local_id(0));
      const float qv = static_cast<float>(q_blk[(static_cast<size_t>(r) * heads + hd) * head_dim + d]) * scale;
      const int k_start = is_local ? sycl::max(0, ctx_len - win) : 0;
      float m_cur = -std::numeric_limits<float>::infinity();
      float l_cur = 0.0f;
      float acc = 0.0f;
      for (int kp = k_start; kp < ctx_len; ++kp) {
        const int slot = is_local ? (kp % ctx_cap) : kp;
        const size_t koff = (static_cast<size_t>(slot) * kv_heads + kh) * head_dim + d;
        sm[d] = qv * static_cast<float>(k_ctx[koff]);
        sycl::group_barrier(it.get_group());
        for (int s = head_dim / 2; s > 0; s >>= 1) {
          if (d < s) sm[d] += sm[d + s];
          sycl::group_barrier(it.get_group());
        }
        const float sc = sm[0];
        const float m_new = sycl::fmax(m_cur, sc);
        const float a = (m_cur > -1e29f) ? sycl::exp(m_cur - m_new) : 0.0f;
        const float p = sycl::exp(sc - m_new);
        l_cur = l_cur * a + p;
        m_cur = m_new;
        acc = acc * a + p * static_cast<float>(v_ctx[koff]);
      }
      for (int br = 0; br < block; ++br) {
        const size_t koff = (static_cast<size_t>(br) * kv_heads + kh) * head_dim + d;
        sm[d] = qv * static_cast<float>(k_blk[koff]);
        sycl::group_barrier(it.get_group());
        for (int s = head_dim / 2; s > 0; s >>= 1) {
          if (d < s) sm[d] += sm[d + s];
          sycl::group_barrier(it.get_group());
        }
        const float sc = sm[0];
        const float m_new = sycl::fmax(m_cur, sc);
        const float a = (m_cur > -1e29f) ? sycl::exp(m_cur - m_new) : 0.0f;
        const float p = sycl::exp(sc - m_new);
        l_cur = l_cur * a + p;
        m_cur = m_new;
        acc = acc * a + p * static_cast<float>(v_blk[koff]);
      }
      out[(static_cast<size_t>(r) * heads + hd) * head_dim + d] = bf16((l_cur > 0.0f) ? (acc / l_cur) : 0.0f);
    });
  });
}

}  // namespace

struct DFlare::Impl {
  sycl::queue &q;
  Config cfg;
  int slots = 1;
  int max_ctx = 32768;
  bool stream_l2 = true;
  bool use_w4 = false;
  const uint8_t *emb_q8_dev = nullptr;
  const bf16 *embed_norm_dev = nullptr;
  std::vector<void *> allocs;

  template <typename T>
  T *dev_alloc(size_t n) {
    T *p = sycl::malloc_device<T>(n, q);
    if (!p) throw std::runtime_error("dflare: device malloc failed");
    allocs.push_back(p);
    return p;
  }

  kernels::DenseWeights pack_i8(const uint16_t *bf16_w, int n, int k, bool stream) {
    std::vector<int8_t> codes(static_cast<size_t>(n) * k);
    std::vector<float> scale(static_cast<size_t>(n));
    kernels::quantize_i8_rows(bf16_w, n, k, codes.data(), scale.data(), 1);
    std::vector<int8_t> packed(kernels::dense_packed_elems(n, k));
    kernels::pack_dense_i8(codes.data(), n, k, packed.data());
    int8_t *dw = dev_alloc<int8_t>(packed.size());
    float *ds = dev_alloc<float>(scale.size());
    q.memcpy(dw, packed.data(), packed.size()).wait();
    q.memcpy(ds, scale.data(), scale.size() * sizeof(float)).wait();
    kernels::DenseWeights w;
    w.w = dw;
    w.scale = ds;
    w.kind = kernels::DenseKind::i8;
    w.n = n;
    w.k = k;
    w.l2 = stream ? kernels::DenseL2::stream : kernels::DenseL2::keep;
    return w;
  }

  struct LinearMat {
    bool is_w4 = false;
    kernels::DenseWeights i8;
    kernels::W4Mat w4;
  };

  // Symmetric g128 RTN INT4 quantization into W4Mat (n % 16 == 0, k % 128 == 0).
  // Uses xenithium::kernels::pack_w4_ct_rows + ct_to_gptq_scales -> consumed directly by w4a16_gemm_rows!
  kernels::W4Mat pack_w4(const uint16_t *bf16_w, int n, int k) {
    if ((n % 16) != 0 || (k % kernels::kW4Group) != 0) {
      throw std::invalid_argument("dflare::pack_w4: n%16!=0 or k%128!=0");
    }
    const int n_groups = k / kernels::kW4Group;
    const int words_per_row = k / 8;
    std::vector<uint32_t> ct_words(static_cast<size_t>(n) * words_per_row, 0u);
    std::vector<uint16_t> ct_scales(static_cast<size_t>(n) * n_groups, 0u);

#pragma omp parallel for schedule(static)
    for (int r = 0; r < n; ++r) {
      const uint16_t *row = bf16_w + static_cast<size_t>(r) * k;
      uint32_t *wout = ct_words.data() + static_cast<size_t>(r) * words_per_row;
      uint16_t *sout = ct_scales.data() + static_cast<size_t>(r) * n_groups;
      for (int g = 0; g < n_groups; ++g) {
        const uint16_t *grp = row + g * kernels::kW4Group;
        float amax = 0.0f;
        for (int j = 0; j < kernels::kW4Group; ++j) {
          const float v = std::fabs(kernels::bf16_value(grp[j]));
          if (v > amax) amax = v;
        }
        const sycl::half sh(amax > 0.0f ? (amax / 7.0f) : 1.0f);
        const float sf = static_cast<float>(sh);
        const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
        uint16_t sh_bits = 0;
        std::memcpy(&sh_bits, &sh, sizeof(sh_bits));
        sout[g] = sh_bits;
        for (int wj = 0; wj < 16; ++wj) {
          uint32_t word = 0;
          for (int b = 0; b < 8; ++b) {
            const float v = kernels::bf16_value(grp[wj * 8 + b]);
            int qi = static_cast<int>(std::nearbyint(v * inv));
            qi = std::max(-7, std::min(7, qi));
            const uint32_t code = static_cast<uint32_t>(qi + kernels::kW4Zero);  // 1..15 (zero=8)
            word |= (code & 0xfu) << (4 * b);
          }
          wout[g * 16 + wj] = word;
        }
      }
    }

    std::vector<uint8_t> packed(static_cast<size_t>(n) * k / 2);
    std::vector<uint16_t> gptq_scales(static_cast<size_t>(n_groups) * n);
    kernels::pack_w4_ct_rows(ct_words.data(), n, k, 0, n, packed.data());
    kernels::ct_to_gptq_scales(ct_scales.data(), n, k, gptq_scales.data());

    uint8_t *dw = dev_alloc<uint8_t>(packed.size());
    sycl::half *ds = dev_alloc<sycl::half>(gptq_scales.size());
    q.memcpy(dw, packed.data(), packed.size()).wait();
    q.memcpy(ds, gptq_scales.data(), gptq_scales.size() * sizeof(uint16_t)).wait();
    kernels::W4Mat m;
    m.w = dw;
    m.scales = ds;
    m.n = n;
    m.k = k;
    return m;
  }

  LinearMat pack_lin(const uint16_t *bf16_w, int n, int k, bool stream) {
    LinearMat m;
    if (use_w4 && (n % 16) == 0 && (k % kernels::kW4Group) == 0) {
      m.is_w4 = true;
      m.w4 = pack_w4(bf16_w, n, k);
    } else {
      m.is_w4 = false;
      m.i8 = pack_i8(bf16_w, n, k, stream);
    }
    return m;
  }

  void run_lin(int rows, const bf16 *a, const LinearMat &m, float *c) {
    if (m.is_w4) {
      kernels::w4a16_gemm_rows(q, rows, a, m.w4.w, m.w4.scales, c, m.w4.n, m.w4.k);
    } else {
      kernels::dense_gemm(q, rows, a, m.i8, c);
    }
  }

  struct DraftLayer {
    bool is_local = false;
    bf16 *input_norm = nullptr;
    bf16 *post_norm = nullptr;
    bf16 *dflare_norm = nullptr;
    bf16 *q_norm = nullptr;
    bf16 *k_norm = nullptr;
    bf16 *k_norm_ctx = nullptr;
    LinearMat qkv;                  // [5120, 2304]
    kernels::DenseWeights kv_ctx;   // [2048, 2304] (13.5 MiB total; stays i8 for 512-row ingest)
    LinearMat o_proj;               // [2304, 3072]
    LinearMat gate_up;              // [18432, 2304]
    LinearMat down;                 // [2304, 9216]
    // Per-slot context KV cache (bf16: local cap=1024, global cap=min(max_ctx, 32768))
    int kv_cap = 1024;
    std::vector<bf16 *> k_cache;
    std::vector<bf16 *> v_cache;
  };

  std::vector<DraftLayer> layers;
  float *fuse_alpha = nullptr;  // [4, 4] softmaxed fp32
  bf16 *mask_embed = nullptr;   // [2304]
  bf16 *final_norm = nullptr;   // [2304]
  bf16 *markov_norm = nullptr;  // [2304]
  // MarkovHead weights (kept on device; fold_weight packed as DenseKind::i8 L2::keep for fast vocab matvec!)
  bf16 *markov_w1 = nullptr;    // [201024, 256]
  bf16 *rnn_proj_w = nullptr;   // [768, 5120]
  float *rnn_proj_b = nullptr;  // [768]
  LinearMat fold_w;             // [201024, 256] (unembed @ hidden_out; W4 when --drafter-int4 1)
  float *fold_b = nullptr;      // [201024]
  kernels::DenseWeights lm_head_ref; // [201024, 2304] (unembed packed i8 for base logits)

  // Scratch
  int32_t *d_tok = nullptr;
  bf16 *d_x = nullptr;          // [8, 2304]
  bf16 *d_res = nullptr;        // [8, 2304]
  bf16 *d_ctx_mix = nullptr;    // [512, 2304]
  float *d_qkv_f = nullptr;     // [512, 5120]
  bf16 *d_q_blk = nullptr;      // [8, 3072]
  bf16 *d_k_blk = nullptr;      // [8, 1024]
  bf16 *d_v_blk = nullptr;      // [8, 1024]
  bf16 *d_attn_o = nullptr;     // [8, 3072]
  float *d_proj_f = nullptr;    // [8, 18432]
  bf16 *d_mlp_act = nullptr;    // [8, 9216]
  float *d_base_logits = nullptr; // [8, 201024]
  float *d_bias_logits = nullptr; // [201024]
  bf16 *d_f_rnn = nullptr;      // [2304]
  float *d_rnn_ctx = nullptr;   // [7, 768]
  bf16 *d_state = nullptr;      // [256]
  bf16 *d_latent = nullptr;     // [256]
  int32_t *d_prev_tok = nullptr;   // [1]
  int32_t *d_draft_out = nullptr;  // [8]
  float *d_rnn_raw = nullptr;      // [3 * R]
  float *d_am_val = nullptr;       // [256]
  int32_t *d_am_idx = nullptr;     // [256]
  bool prof_on = false;
  int prof_printed = 0;

  std::vector<int> ctx_len;

  Impl(sycl::queue &qq, const Config &c, const std::string &mtp_path,
       const uint8_t *emb_q8, const bf16 *emb_norm,
       const std::vector<uint16_t> &unembed_bf16,
       const kernels::DenseWeights &shared_lm_head,
       int n_slots, int m_ctx, bool int4_w, bool sl2)
      : q(qq), cfg(c), slots(n_slots), max_ctx(m_ctx), stream_l2(sl2), use_w4(int4_w),
        emb_q8_dev(emb_q8), embed_norm_dev(emb_norm), lm_head_ref(shared_lm_head) {
    MappedSt st(mtp_path);
    const auto &mc = cfg.mtp;
    const int H = mc.hidden;
    const int I = mc.intermediate;
    const int QD = mc.heads * mc.head_dim;
    const int KVD = mc.kv_heads * mc.head_dim;
    const int R = mc.markov_rank;

    auto up_bf16 = [&](const std::string &k) -> bf16 * {
      const auto &t = st.at(k);
      bf16 *p = dev_alloc<bf16>(t.nbytes / 2);
      q.memcpy(p, t.ptr, t.nbytes).wait();
      return p;
    };

    // fuse_weight [4, 4] -> row softmax fp32
    {
      const auto &fw = st.at("fuse_weight");
      const uint16_t *src = reinterpret_cast<const uint16_t *>(fw.ptr);
      float fa[16];
      for (int r = 0; r < 4; ++r) {
        float mx = -1e30f;
        float vals[4];
        for (int j = 0; j < 4; ++j) {
          vals[j] = kernels::bf16_value(src[r * 4 + j]);
          mx = std::max(mx, vals[j]);
        }
        float sum = 0.0f;
        for (int j = 0; j < 4; ++j) {
          vals[j] = std::exp(vals[j] - mx);
          sum += vals[j];
        }
        for (int j = 0; j < 4; ++j) fa[r * 4 + j] = vals[j] / sum;
      }
      fuse_alpha = dev_alloc<float>(16);
      q.memcpy(fuse_alpha, fa, sizeof(fa)).wait();
    }

    mask_embed = up_bf16("mask_embed");
    final_norm = up_bf16("norm.weight");
    markov_norm = up_bf16("markov_head.dflare_norm.weight");
    markov_w1 = up_bf16("markov_head.markov_w1.weight");
    rnn_proj_w = up_bf16("markov_head.rnn_proj.weight");
    {
      const auto &rb = st.at("markov_head.rnn_proj.bias");
      const uint16_t *src = reinterpret_cast<const uint16_t *>(rb.ptr);
      std::vector<float> tmp(3 * R);
      for (int i = 0; i < 3 * R; ++i) tmp[i] = kernels::bf16_value(src[i]);
      rnn_proj_b = dev_alloc<float>(3 * R);
      q.memcpy(rnn_proj_b, tmp.data(), tmp.size() * sizeof(float)).wait();
    }

    // Fold markov_head.hidden_out [H, R] + bias [H] into unembed [V, H] in fp64 on host!
    {
      const int V = cfg.vocab;
      const auto &ho_w = st.at("markov_head.hidden_out.weight");
      const auto &ho_b = st.at("markov_head.hidden_out.bias");
      const uint16_t *hw = reinterpret_cast<const uint16_t *>(ho_w.ptr);
      const uint16_t *hb = reinterpret_cast<const uint16_t *>(ho_b.ptr);
      std::vector<double> P(static_cast<size_t>(H) * R);
      std::vector<double> B(H);
      for (int h = 0; h < H; ++h) {
        B[h] = static_cast<double>(kernels::bf16_value(hb[h]));
        for (int r = 0; r < R; ++r) P[static_cast<size_t>(h) * R + r] = static_cast<double>(kernels::bf16_value(hw[static_cast<size_t>(h) * R + r]));
      }
      std::vector<uint16_t> fw_bf16(static_cast<size_t>(V) * R);
      std::vector<float> fb_f32(V);
      #pragma omp parallel for schedule(static)
      for (int v = 0; v < V; ++v) {
        const uint16_t *urow = unembed_bf16.data() + static_cast<size_t>(v) * H;
        double bs = 0.0;
        double acc[256] = {};
        for (int h = 0; h < H; ++h) {
          const double uv = static_cast<double>(kernels::bf16_value(urow[h]));
          bs += uv * B[h];
          const double *pr = P.data() + static_cast<size_t>(h) * R;
          for (int r = 0; r < R; ++r) acc[r] += uv * pr[r];
        }
        fb_f32[v] = static_cast<float>(bs);
        for (int r = 0; r < R; ++r) fw_bf16[static_cast<size_t>(v) * R + r] = kernels::bf16_bits(static_cast<float>(acc[r]));
      }
      fold_w.is_w4 = false;
      fold_w.i8 = pack_i8(fw_bf16.data(), V, R, false);  // K=256 called 7x/step: stay i8 L2::keep!
      fold_b = dev_alloc<float>(V);
      q.memcpy(fold_b, fb_f32.data(), static_cast<size_t>(V) * sizeof(float)).wait();
      // Share target Model::Impl::lm_head directly (zero extra VRAM: saves ~463 MiB with 0.0000 loss!).
    }

    layers.resize(mc.layers);
    const int global_cap = std::min(max_ctx, 32768);
    for (int l = 0; l < mc.layers; ++l) {
      auto &dl = layers[l];
      dl.is_local = mc.is_local(l);
      const std::string p = "layers." + std::to_string(l) + ".";
      dl.input_norm = up_bf16(p + "input_layernorm.weight");
      dl.post_norm = up_bf16(p + "post_attention_layernorm.weight");
      dl.dflare_norm = up_bf16(p + "dflare_norm.weight");
      dl.q_norm = up_bf16(p + "self_attn.q_norm.weight");
      dl.k_norm = up_bf16(p + "self_attn.k_norm.weight");
      dl.k_norm_ctx = up_bf16(p + "self_attn.k_norm_ctx.weight");

      // Concatenate q_proj + k_proj + v_proj -> [QD + 2*KVD, H]
      {
        const auto &qp = st.at(p + "self_attn.q_proj.weight");
        const auto &kp = st.at(p + "self_attn.k_proj.weight");
        const auto &vp = st.at(p + "self_attn.v_proj.weight");
        std::vector<uint16_t> cat(static_cast<size_t>(QD + 2 * KVD) * H);
        std::memcpy(cat.data(), qp.ptr, qp.nbytes);
        std::memcpy(cat.data() + static_cast<size_t>(QD) * H, kp.ptr, kp.nbytes);
        std::memcpy(cat.data() + static_cast<size_t>(QD + KVD) * H, vp.ptr, vp.nbytes);
        dl.qkv = pack_lin(cat.data(), QD + 2 * KVD, H, stream_l2);
      }
      // Concatenate k_proj_ctx + v_proj_ctx -> [2*KVD, H]
      {
        const auto &kp = st.at(p + "self_attn.k_proj_ctx.weight");
        const auto &vp = st.at(p + "self_attn.v_proj_ctx.weight");
        std::vector<uint16_t> cat(static_cast<size_t>(2 * KVD) * H);
        std::memcpy(cat.data(), kp.ptr, kp.nbytes);
        std::memcpy(cat.data() + static_cast<size_t>(KVD) * H, vp.ptr, vp.nbytes);
        dl.kv_ctx = pack_i8(cat.data(), 2 * KVD, H, stream_l2);
      }
      dl.o_proj = pack_lin(reinterpret_cast<const uint16_t *>(st.at(p + "self_attn.o_proj.weight").ptr), H, QD, stream_l2);
      {
        const auto &gp = st.at(p + "mlp.gate_proj.weight");
        const auto &up = st.at(p + "mlp.up_proj.weight");
        std::vector<uint16_t> cat(static_cast<size_t>(2 * I) * H);
        std::memcpy(cat.data(), gp.ptr, gp.nbytes);
        std::memcpy(cat.data() + static_cast<size_t>(I) * H, up.ptr, up.nbytes);
        dl.gate_up = pack_lin(cat.data(), 2 * I, H, stream_l2);
      }
      dl.down = pack_lin(reinterpret_cast<const uint16_t *>(st.at(p + "mlp.down_proj.weight").ptr), H, I, stream_l2);

      dl.kv_cap = dl.is_local ? mc.sliding_window : global_cap;
      dl.k_cache.resize(slots);
      dl.v_cache.resize(slots);
      for (int s = 0; s < slots; ++s) {
        dl.k_cache[s] = dev_alloc<bf16>(static_cast<size_t>(dl.kv_cap) * KVD);
        dl.v_cache[s] = dev_alloc<bf16>(static_cast<size_t>(dl.kv_cap) * KVD);
      }
    }

    ctx_len.assign(slots, 0);
    d_tok = dev_alloc<int32_t>(8);
    d_x = dev_alloc<bf16>(8 * H);
    d_res = dev_alloc<bf16>(8 * H);
    d_ctx_mix = dev_alloc<bf16>(512 * H);
    d_qkv_f = dev_alloc<float>(512 * (QD + 2 * KVD));
    d_q_blk = dev_alloc<bf16>(8 * QD);
    d_k_blk = dev_alloc<bf16>(8 * KVD);
    d_v_blk = dev_alloc<bf16>(8 * KVD);
    d_attn_o = dev_alloc<bf16>(8 * QD);
    d_proj_f = dev_alloc<float>(8 * 2 * I);
    d_mlp_act = dev_alloc<bf16>(8 * I);
    d_base_logits = dev_alloc<float>(8 * cfg.vocab);
    d_bias_logits = dev_alloc<float>(cfg.vocab);
    d_f_rnn = dev_alloc<bf16>(H);
    d_rnn_ctx = dev_alloc<float>(7 * 3 * R);
    d_state = dev_alloc<bf16>(R);
    d_latent = dev_alloc<bf16>(R);
    d_prev_tok = dev_alloc<int32_t>(1);
    d_draft_out = dev_alloc<int32_t>(8);
    d_rnn_raw = dev_alloc<float>(3 * R);
    d_am_val = dev_alloc<float>(256);
    d_am_idx = dev_alloc<int32_t>(256);
    const char *pv = std::getenv("XEN_DFLARE_PROF");
    prof_on = (pv && std::atoi(pv) != 0);
  }

  ~Impl() {
    q.wait();
    for (void *p : allocs) sycl::free(p, q);
  }
};

DFlare::DFlare(sycl::queue &q, const Config &cfg, const std::string &mtp_path,
               const uint8_t *emb_q8_dev, const bf16 *embed_norm_dev,
               const std::vector<uint16_t> &unembed_bf16_host,
               const kernels::DenseWeights &shared_lm_head,
               int slots, int max_ctx, bool int4_weights, bool stream_l2)
    : p_(std::make_unique<Impl>(q, cfg, mtp_path, emb_q8_dev, embed_norm_dev, unembed_bf16_host, shared_lm_head, slots, max_ctx, int4_weights, stream_l2)),
      ready_(true),
      block_size_(cfg.mtp.block_size) {}

DFlare::~DFlare() = default;

void DFlare::reset_slot(int slot) {
  if (p_ && slot >= 0 && slot < p_->slots) p_->ctx_len[slot] = 0;
}

void DFlare::ingest_context(int slot, const bf16 *taps_dev, int pos0, int n_tok) {
  if (!ready_ || n_tok <= 0) return;
  auto &d = *p_;
  const auto &mc = d.cfg.mtp;
  const int H = mc.hidden;
  const int KVD = mc.kv_heads * mc.head_dim;

  // Process in chunks of up to 512 tokens
  for (int off = 0; off < n_tok; off += 512) {
    const int n = std::min(512, n_tok - off);
    const int p0 = pos0 + off;
    const bf16 *tp = taps_dev + static_cast<size_t>(off) * 4 * H;
    for (int l = 0; l < mc.layers; ++l) {
      auto &dl = d.layers[l];
      if (!dl.is_local && p0 >= dl.kv_cap) continue;
      const int n_store = dl.is_local ? n : std::min(n, dl.kv_cap - p0);
      k_mix_rmsnorm(d.q, tp, d.fuse_alpha + l * 4, dl.dflare_norm, d.d_ctx_mix, n_store, H, mc.rms_eps);
      if (n_store <= 64) {
        kernels::dense_gemm(d.q, n_store, d.d_ctx_mix, dl.kv_ctx, d.d_qkv_f);
      } else {
        kernels::dense_prompt_gemm(d.q, n_store, d.d_ctx_mix, dl.kv_ctx, d.d_qkv_f);
      }
      // Apply k_norm_ctx + NeoX RoPE -> write into dl.k_cache[slot] and dl.v_cache[slot]
      // For local ring wrap, split at cap boundary if needed
      int rem = n_store;
      int cur = 0;
      while (rem > 0) {
        const int pos = p0 + cur;
        const int dst_pos = dl.is_local ? (pos % dl.kv_cap) : pos;
        const int run = dl.is_local ? std::min(rem, dl.kv_cap - dst_pos) : rem;
        k_dflare_qk_norm_rope(d.q, d.d_qkv_f + static_cast<size_t>(cur) * (2 * KVD), nullptr,
                              dl.k_cache[slot] + static_cast<size_t>(dst_pos) * KVD,
                              dl.v_cache[slot] + static_cast<size_t>(dst_pos) * KVD,
                              nullptr, dl.k_norm_ctx, run, mc.heads, mc.kv_heads, mc.head_dim,
                              pos, mc.rope_theta, mc.rms_eps, false);
        cur += run;
        rem -= run;
      }
    }
  }
  d.ctx_len[slot] = std::max(d.ctx_len[slot], pos0 + n_tok);
}

std::vector<int32_t> DFlare::draft(int slot, int32_t anchor_tok, int anchor_pos, const bf16 *last_taps_dev, int depth) {
  std::vector<int32_t> out;
  if (!ready_ || depth <= 0) return out;
  auto &d = *p_;
  const auto &mc = d.cfg.mtp;
  const int B = mc.block_size;  // 8
  const int D_steps = std::min(depth, B - 1);
  const int H = mc.hidden;
  const int I = mc.intermediate;
  const int R = mc.markov_rank;
  const int V = d.cfg.vocab;
  const int UV = d.cfg.unpadded_vocab;
  const bool do_prof = d.prof_on && d.prof_printed < 4;
  double t_layers = 0, t_lm = 0, t_rnn_pre = 0, t_loop = 0;
  auto mark = [&](double &acc, auto &&fn) {
    if (!do_prof) { fn(); return; }
    d.q.wait();
    auto a = std::chrono::steady_clock::now();
    fn();
    d.q.wait();
    acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
  };

  // 1. Embed anchor row 0 + fill mask_embed into rows 1..B-1 + seed device d_prev_tok
  mark(t_layers, [&] {
    d.q.fill<int32_t>(d.d_tok, anchor_tok, 1);
    d.q.fill<int32_t>(d.d_prev_tok, anchor_tok, 1);
    k_embed_q8_norm(d.q, d.d_tok, d.emb_q8_dev, d.embed_norm_dev, d.d_res, 1, H, d.cfg.rms_eps);
    k_dflare_init_block(d.q, d.mask_embed, d.d_res, B, H);

    // 2. Run 3 draft transformer layers (supports both int8 and --drafter-int4 1 via run_lin)
    k_rmsnorm_bf16(d.q, d.d_res, d.layers[0].input_norm, d.d_x, B, H, mc.rms_eps);
    const int c_len = d.ctx_len[slot];
    for (int l = 0; l < mc.layers; ++l) {
      auto &dl = d.layers[l];
      d.run_lin(B, d.d_x, dl.qkv, d.d_qkv_f);
      k_dflare_qk_norm_rope(d.q, d.d_qkv_f, d.d_q_blk, d.d_k_blk, d.d_v_blk,
                            dl.q_norm, dl.k_norm, B, mc.heads, mc.kv_heads, mc.head_dim,
                            anchor_pos, mc.rope_theta, mc.rms_eps, true);
      const int eff_ctx = dl.is_local ? c_len : std::min(c_len, dl.kv_cap);
      k_dflare_block_attn(d.q, d.d_q_blk, d.d_k_blk, d.d_v_blk, dl.k_cache[slot], dl.v_cache[slot], d.d_attn_o,
                          B, eff_ctx, dl.kv_cap, dl.is_local, mc.sliding_window, mc.heads, mc.kv_heads, mc.head_dim);
      d.run_lin(B, d.d_attn_o, dl.o_proj, d.d_proj_f);
      k_add_rmsnorm_f32_bf16(d.q, d.d_proj_f, d.d_res, dl.post_norm, d.d_x, B, H, mc.rms_eps);
      d.run_lin(B, d.d_x, dl.gate_up, d.d_proj_f);
      k_silu_mul_f32_to_bf16(d.q, d.d_proj_f, d.d_mlp_act, B, I);
      d.run_lin(B, d.d_mlp_act, dl.down, d.d_proj_f);
      const bf16 *next_nw = (l + 1 < mc.layers) ? d.layers[l + 1].input_norm : d.final_norm;
      k_add_rmsnorm_f32_bf16(d.q, d.d_proj_f, d.d_res, next_nw, d.d_x, B, H, mc.rms_eps);
    }
  });

  // Base logits for draft positions 1..D_steps using shared Model::lm_head
  mark(t_lm, [&] {
    kernels::dense_gemm(d.q, D_steps, d.d_x + H, d.lm_head_ref, d.d_base_logits);
  });

  // 3. MarkovHead: f_rnn = mix_rmsnorm(last_taps, fuse_alpha[3], markov_norm) + precompute static RNN ctx
  const int W_in = 2 * R + 2 * H;
  mark(t_rnn_pre, [&] {
    k_mix_rmsnorm(d.q, last_taps_dev, d.fuse_alpha + 3 * 4, d.markov_norm, d.d_f_rnn, 1, H, mc.rms_eps);
    const bf16 *h_in = d.d_x + H;
    const bf16 *f_in = d.d_f_rnn;
    const bf16 *rw = d.rnn_proj_w;
    const float *rb = d.rnn_proj_b;
    float *rctx = d.d_rnn_ctx;
    d.q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(D_steps * 3 * R) * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int g = static_cast<int>(it.get_group(0));
        const int st = g / (3 * R);
        const int o = g % (3 * R);
        const int lane = static_cast<int>(it.get_local_id(0));
        const bf16 *wrow = rw + static_cast<size_t>(o) * W_in + 2 * R;
        const bf16 *hs = h_in + static_cast<size_t>(st) * H;
        float acc = 0.0f;
        for (int k = lane; k < H; k += 16) {
          acc += static_cast<float>(hs[k]) * static_cast<float>(wrow[k]) +
                 static_cast<float>(f_in[k]) * static_cast<float>(wrow[H + k]);
        }
        const float sum = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
        if (lane == 0) rctx[g] = rb[o] + sum;
      });
    });
    d.q.memset(d.d_state, 0, static_cast<size_t>(R) * sizeof(bf16));
  });

  // 4. Fully GPU-resident Markov recurrence + multi-WG argmax loop: ZERO host syncs inside loop!
  mark(t_loop, [&] {
    for (int st = 0; st < D_steps; ++st) {
      const bf16 *mw1_tbl = d.markov_w1;
      const int32_t *prev_p = d.d_prev_tok;
      const bf16 *rw = d.rnn_proj_w;
      const float *rctx = d.d_rnn_ctx + static_cast<size_t>(st) * (3 * R);
      bf16 *state = d.d_state;
      bf16 *latent = d.d_latent;
      float *rraw = d.d_rnn_raw;

      // Parallel subgroup-16 RNN projection (3*R subgroups -> ~0.005ms)
      d.q.submit([&](sycl::handler &h) {
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(3 * R) * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
          const int o = static_cast<int>(it.get_group(0));
          const int lane = static_cast<int>(it.get_local_id(0));
          const int32_t ptok = prev_p[0];
          const bf16 *mw1 = mw1_tbl + static_cast<size_t>(ptok) * R;
          const bf16 *wrow = rw + static_cast<size_t>(o) * W_in;
          float acc = 0.0f;
          for (int k = lane; k < R; k += 16) {
            acc += static_cast<float>(state[k]) * static_cast<float>(wrow[k]) +
                   static_cast<float>(mw1[k]) * static_cast<float>(wrow[R + k]);
          }
          const float sum = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
          if (lane == 0) rraw[o] = static_cast<float>(bf16(rctx[o] + sum));
        });
      });

      // State + latent gate update (1 WG of R threads)
      d.q.submit([&](sycl::handler &h) {
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(R), static_cast<size_t>(R)), [=](sycl::nd_item<1> it) {
          const int o = static_cast<int>(it.get_local_id(0));
          const float g = static_cast<float>(bf16(1.0f / (1.0f + sycl::exp(-rraw[o]))));
          const float c = static_cast<float>(bf16(sycl::tanh(rraw[R + o])));
          const float s_old = static_cast<float>(state[o]);
          const float keep = static_cast<float>(bf16(g * s_old));
          const float upd = static_cast<float>(bf16(static_cast<float>(bf16(1.0f - g)) * c));
          state[o] = bf16(keep + upd);
          latent[o] = bf16(sycl::tanh(rraw[2 * R + o]));
        });
      });

      // Vocab bias = latent @ fold_w^T
      d.run_lin(1, d.d_latent, d.fold_w, d.d_bias_logits);

      // 2-stage multi-WG argmax of (base_logits[st] + bias + fold_b) over [0..UV)
      const float *bl = d.d_base_logits + static_cast<size_t>(st) * V;
      const float *dl = d.d_bias_logits;
      const float *fb = d.fold_b;
      float *amv = d.d_am_val;
      int32_t *ami = d.d_am_idx;
      int32_t *prev_dst = d.d_prev_tok;
      int32_t *out_dst = d.d_draft_out + st;

      constexpr int kWGs = 256;
      constexpr int kWG = 256;
      d.q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> sv(sycl::range<1>(kWG), h);
        sycl::local_accessor<int32_t, 1> si(sycl::range<1>(kWG), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(kWGs) * kWG, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
          const int wg = static_cast<int>(it.get_group(0));
          const int tid = static_cast<int>(it.get_local_id(0));
          const int stride = kWGs * kWG;
          float best = -std::numeric_limits<float>::infinity();
          int32_t bid = 0;
          for (int i = wg * kWG + tid; i < UV; i += stride) {
            const float v = bl[i] + dl[i] + fb[i];
            if (v > best || (v == best && i < bid)) {
              best = v;
              bid = i;
            }
          }
          sv[tid] = best;
          si[tid] = bid;
          sycl::group_barrier(it.get_group());
          for (int s = kWG / 2; s > 0; s >>= 1) {
            if (tid < s) {
              if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
              }
            }
            sycl::group_barrier(it.get_group());
          }
          if (tid == 0) {
            amv[wg] = sv[0];
            ami[wg] = si[0];
          }
        });
      });

      d.q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> sv(sycl::range<1>(kWGs), h);
        sycl::local_accessor<int32_t, 1> si(sycl::range<1>(kWGs), h);
        h.parallel_for(sycl::nd_range<1>(kWGs, kWGs), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
          const int tid = static_cast<int>(it.get_local_id(0));
          sv[tid] = amv[tid];
          si[tid] = ami[tid];
          sycl::group_barrier(it.get_group());
          for (int s = kWGs / 2; s > 0; s >>= 1) {
            if (tid < s) {
              if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
              }
            }
            sycl::group_barrier(it.get_group());
          }
          if (tid == 0) {
            prev_dst[0] = si[0];
            out_dst[0] = si[0];
          }
        });
      });
    }
  });

  // Single 28-byte D2H copy for all D_steps proposed tokens!
  out.resize(static_cast<size_t>(D_steps));
  d.q.memcpy(out.data(), d.d_draft_out, static_cast<size_t>(D_steps) * sizeof(int32_t)).wait();

  if (do_prof) {
    ++d.prof_printed;
    std::fprintf(stderr, "DFLARE_PROF[ctx=%d depth=%d]: sum=%.2fms | layers=%.2f lm=%.2f rnn_pre=%.2f markov_loop=%.2f\n",
                 d.ctx_len[slot], D_steps, t_layers + t_lm + t_rnn_pre + t_loop, t_layers, t_lm, t_rnn_pre, t_loop);
  }
  return out;
}

}  // namespace xenithium::arch::inkling2
