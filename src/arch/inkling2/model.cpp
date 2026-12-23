#include "xenithium/arch/inkling2/model.hpp"
#include "xenithium/engram_graft/graft_layer.hpp"

#include "attn_kernels.hpp"
#include "dflare.hpp"
#include "gpu_sample.hpp"
#include "kvqsa.hpp"
#include "selfspec_lora.hpp"
#include "kernels.hpp"
#include "moe_iq_kernels.hpp"
#include "moe_kernels.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <tuple>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/cards.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::arch::inkling2 {

namespace {

struct SafeFile {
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

  explicit SafeFile(const std::string &path) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("inkling2: cannot open " + path);
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 8) {
      ::close(fd);
      throw std::runtime_error("inkling2: bad file " + path);
    }
    size = static_cast<size_t>(st.st_size);
    void *m = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) {
      ::close(fd);
      throw std::runtime_error("inkling2: mmap failed " + path);
    }
    base = static_cast<uint8_t *>(m);
    uint64_t hlen = 0;
    std::memcpy(&hlen, base, 8);
    if (hlen == 0 || 8 + hlen > size) {
      ::munmap(base, size);
      ::close(fd);
      throw std::runtime_error("inkling2: bad header in " + path);
    }
    const std::string hstr(reinterpret_cast<const char *>(base + 8), static_cast<size_t>(hlen));
    json::Value root;
    std::string err;
    if (!json::parse(hstr, root, &err) || !root.is_object()) {
      ::munmap(base, size);
      ::close(fd);
      throw std::runtime_error("inkling2: json parse " + path + ": " + err);
    }
    const size_t data_off = static_cast<size_t>(8 + hlen);
    for (const auto &kv : root.obj) {
      if (kv.first == "__metadata__" || !kv.second.is_object()) continue;
      const std::string *dt = kv.second.get_string("dtype");
      const json::Value *sh = kv.second.get_array("shape");
      const json::Value *offs = kv.second.get_array("data_offsets");
      if (!dt || !sh || !offs || offs->arr.size() != 2) continue;
      if (offs->arr[0].num < 0.0 || offs->arr[1].num < 0.0 || data_off > size)
        throw std::runtime_error("inkling2: negative tensor offset: " + kv.first);
      const uint64_t s = static_cast<uint64_t>(offs->arr[0].num);
      const uint64_t e = static_cast<uint64_t>(offs->arr[1].num);
      if (e < s || e > static_cast<uint64_t>(size - data_off))
        throw std::runtime_error("inkling2: tensor offset out of bounds: " + kv.first);
      Ten t;
      t.dtype = *dt;
      for (const auto &d : sh->arr) t.shape.push_back(static_cast<int64_t>(d.num));
      t.ptr = base + data_off + s;
      t.nbytes = static_cast<size_t>(e - s);
      map.emplace(kv.first, std::move(t));
    }
  }
  ~SafeFile() {
    if (base) ::munmap(base, size);
    if (fd >= 0) ::close(fd);
  }
  bool has(const std::string &k) const { return map.find(k) != map.end(); }
  const Ten &at(const std::string &k) const {
    auto it = map.find(k);
    if (it == map.end()) throw std::runtime_error("inkling2: missing tensor " + k);
    return it->second;
  }
};

inline float fp16_host(uint16_t h) {
  const uint32_t sign = uint32_t(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) out = sign;
    else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400u) == 0) { m <<= 1; --e; }
      m &= 0x03FFu;
      out = sign | (uint32_t(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, 4);
  return f;
}

void decode_q8_0_to_bf16(const uint8_t *raw, int rows, int cols, std::vector<uint16_t> &out) {
  const int nb = cols / 32;
  const size_t rb = static_cast<size_t>(nb) * 34;
  out.resize(static_cast<size_t>(rows) * cols);
  #pragma omp parallel for schedule(static)
  for (int r = 0; r < rows; ++r) {
    const uint8_t *rp = raw + static_cast<size_t>(r) * rb;
    uint16_t *dp = out.data() + static_cast<size_t>(r) * cols;
    for (int b = 0; b < nb; ++b) {
      const uint8_t *bp = rp + b * 34;
      const uint16_t db = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
      const float d = fp16_host(db);
      const int8_t *qs = reinterpret_cast<const int8_t *>(bp + 2);
      for (int j = 0; j < 32; ++j) dp[b * 32 + j] = kernels::bf16_bits(d * static_cast<float>(qs[j]));
    }
  }
}

void encode_bf16_to_q8_0(const uint16_t *bf, int rows, int cols, std::vector<uint8_t> &out) {
  const int nb = cols / 32;
  const size_t rb = static_cast<size_t>(nb) * 34;
  out.resize(static_cast<size_t>(rows) * rb);
  #pragma omp parallel for schedule(static)
  for (int r = 0; r < rows; ++r) {
    const uint16_t *sp = bf + static_cast<size_t>(r) * cols;
    uint8_t *dp = out.data() + static_cast<size_t>(r) * rb;
    for (int b = 0; b < nb; ++b) {
      float vals[32];
      float amax = 0.0f;
      for (int j = 0; j < 32; ++j) {
        vals[j] = kernels::bf16_value(sp[b * 32 + j]);
        amax = std::max(amax, std::fabs(vals[j]));
      }
      _Float16 dh = static_cast<_Float16>(amax / 127.0f);
      uint16_t db = 0;
      std::memcpy(&db, &dh, 2);
      const float df = static_cast<float>(dh);
      const float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
      uint8_t *bp = dp + b * 34;
      bp[0] = static_cast<uint8_t>(db & 0xFFu);
      bp[1] = static_cast<uint8_t>(db >> 8);
      int8_t *qs = reinterpret_cast<int8_t *>(bp + 2);
      for (int j = 0; j < 32; ++j) {
        qs[j] = static_cast<int8_t>(std::clamp(static_cast<int>(std::rint(vals[j] * inv)), -127, 127));
      }
    }
  }
}

bool env_flag(const char *name, bool def) {
  const char *e = std::getenv(name);
  if (!e || !*e) return def;
  return std::strcmp(e, "0") != 0 && std::strcmp(e, "off") != 0 && std::strcmp(e, "false") != 0;
}

}  // namespace

struct Model::Impl {
  ModelOptions opt;
  Config cfg;
  sycl::device dev;
  sycl::context ctx;
  sycl::queue q;
  server::Device dev_info;
  bool is_igpu = false;
  bool stream_l2 = true;
  bool dense_bf16 = false;
  KvMode kv_mode = KvMode::int8;
  int max_rows_cap = 16;  // raised in ctor to max(16, opt.slots)

  std::vector<void *> allocs;
  template <typename T>
  T *dev_alloc(size_t n) {
    T *p = sycl::malloc_device<T>(n, q);
    if (!p) throw std::runtime_error("inkling2: device malloc failed (" + std::to_string(n * sizeof(T)) + " B)");
    allocs.push_back(p);
    return p;
  }

  // Global weights
  uint8_t *emb_q8 = nullptr;      // [201024, 2448] Q8_0
  bf16 *embed_norm = nullptr;     // [2304]
  bf16 *final_norm = nullptr;     // [2304]
  kernels::DenseWeights lm_head;  // [201024, 2304] L2::keep!
  float *attn_res_attn_q[23] = {};  // [1 or 3, 2304] pre-scaled by 1/48
  float *attn_res_mlp_q[24] = {};   // [1, 2304] pre-scaled by 1/48
  float *attn_res_out_q = nullptr;  // [1, 2304] pre-scaled by 1/48
  float *msg_queries[12] = {};      // [4, 2304] pre-scaled by 1/48 (attn, k, v, mlp)

  uint64_t *d_iq3s_grid = nullptr;  // [512] allocated once if any IQ3_S layer is loaded
  uint64_t *d_iq2s_grid = nullptr;  // [1024] allocated once if any IQ2_S layer is loaded

  struct LayerW {
    bool is_local = true;
    bool is_nvfp4 = true;
    MoeFmt moe_fmt = MoeFmt::nvfp4;
    // Norms (bf16): local uses attn_norm [2304]; global uses qkv_norms [3, 2304] (q, k, v stacked!)
    bf16 *attn_norm = nullptr;
    bf16 *mlp_norm = nullptr;
    // Dense attention projections
    kernels::DenseWeights w_qg;  // fused [wq (3072); wgate (3072)] = [6144, 2304]
    kernels::DenseWeights wk;    // [1024, 2304]
    kernels::DenseWeights wv;    // [1024, 2304]
    kernels::DenseWeights wr;    // [384, 2304] (BF16 to preserve 32 dB outlier rows!)
    kernels::DenseWeights wo;    // [2304, 3072]
    bf16 *sink_w = nullptr;      // [24, 2304] exact BF16
    bf16 *q_scale = nullptr;     // [24, 128]
    bf16 *r_scale = nullptr;     // [24, 16]
    bf16 *rel_proj = nullptr;    // [16, 1024]
    // SConv weights
    bf16 *k_sconv_w = nullptr;   // static [1024, 4] or dynamic static_w [4, 1024]
    bf16 *v_sconv_w = nullptr;   // static [1024, 4] or dynamic static_w [4, 1024]
    bf16 *k_sconv_proj = nullptr; // dynamic only: [32, 2304]
    bf16 *v_sconv_proj = nullptr; // dynamic only: [32, 2304]
    bf16 *attn_sconv_w = nullptr; // [2304, 4]
    bf16 *mlp_sconv_w = nullptr;  // [2304, 4]
    // Loop controllers (core layers 6..17 only): 4 streams (attn, k, v, mlp)
    kernels::DenseWeights ctrl_down[4];  // [64, 4608]
    kernels::DenseWeights ctrl_gf[4];    // [4608, 64] ([gain; forget])
    // Router
    kernels::DenseWeights router_w;    // [128, 2304] exact BF16
    float *router_b = nullptr;   // [128] exact F32
    // Experts (L0..19 NVFP4, L20..23 MXFP8)
    uint8_t *w13_w = nullptr;
    uint8_t *w13_s = nullptr;
    float *w13_amax = nullptr;
    float w13_denom = 2688.0f;
    uint8_t *w2_w = nullptr;
    uint8_t *w2_s = nullptr;
    float *w2_amax = nullptr;
    float w2_denom = 2688.0f;
  };
  std::vector<LayerW> layers;

  // Execution schedule: 48 visits [(layer_id, pass_idx)]
  struct Visit {
    int layer = 0;
    int pass = 0;
    bool is_local = true;
  };
  std::vector<Visit> visits;

  // Per-slot, per-visit KV cache + SConv 4-token circular histories
  struct VisitState {
    int cap = 1024;
    bool is_local = true;
    void *k_q = nullptr;
    sycl::half *k_s = nullptr;
    void *v_q = nullptr;
    sycl::half *v_s = nullptr;
    bf16 *k_hist = nullptr;     // [4, 1024]
    bf16 *v_hist = nullptr;     // [4, 1024]
    bf16 *attn_hist = nullptr;  // [4, 2304]
    bf16 *mlp_hist = nullptr;   // [4, 2304]
    // Snapshot for speculative verify rollback (exact O(1) restore on accept!)
    bf16 *k_snap = nullptr;
    bf16 *v_snap = nullptr;
    bf16 *attn_snap = nullptr;
    bf16 *mlp_snap = nullptr;
    // Saved raw inputs during verify (rows <= 16) for exact replay of accepted prefix
    bf16 *k_ver = nullptr;
    bf16 *v_ver = nullptr;
    bf16 *attn_ver = nullptr;
    bf16 *mlp_ver = nullptr;
  };
  struct SlotState {
    int pos = 0;
    int verify_rows = 0;
    int verify_pos0 = 0;
    bf16 *sconv_hist_slab = nullptr;  // [visits * 4 * (2*KVD + 2*H)]
    bf16 *sconv_snap_slab = nullptr;  // [visits * 4 * (2*KVD + 2*H)]
    bf16 *sconv_ver_slab = nullptr;   // [visits * max_rows_cap * (2*KVD + 2*H)]
    size_t sconv_hist_elems = 0;
    std::vector<VisitState> vs;  // 48 visits
    // Self-Speculative LoRA local-KV ring snapshot (20 draft-touched local visits x 16 tokens = ~0.68 MiB)
    uint8_t *ss_kq_snap = nullptr;
    uint8_t *ss_vq_snap = nullptr;
    sycl::half *ss_ks_snap = nullptr;
    sycl::half *ss_vs_snap = nullptr;
    void **ss_kq_ptrs = nullptr;
    void **ss_vq_ptrs = nullptr;
    sycl::half **ss_ks_ptrs = nullptr;
    sycl::half **ss_vs_ptrs = nullptr;
    int ss_snap_pos0 = 0;
    int ss_snap_n = 0;
    // Prelude L0..5 cache for 42-visit verify reuse
    bool prelude_valid = false;
    bool verify_used_prelude = false;
    int prelude_pos0 = 0;
    std::vector<int32_t> prelude_tokens;
  };
  std::vector<SlotState> slot_st;

  // Device scratch buffers (sized for max_batch = max(prefill_chunk, max_rows_cap))
  int max_b = 512;
  int max_splits = 64;
  int32_t *d_ids = nullptr;          // [max_b]
  int32_t *d_pos0 = nullptr;         // [1] dynamic pos0 for SYCL graph replay!
  int32_t *d_slot_pos = nullptr;     // [max_rows_cap] dynamic per-slot pos for graphed forward_multi_slot!
  std::vector<int32_t> h_slot_pos;
  std::unordered_map<uint64_t, sycl::ext::oneapi::experimental::command_graph<
      sycl::ext::oneapi::experimental::graph_state::executable>> ms_graphs;
  int32_t *d_parent = nullptr;       // [max_rows_cap]
  bf16 *d_stack = nullptr;           // [5, max_b, 2304] (max_blocks+1 = 5)
  bf16 *d_prelude_partial = nullptr; // [max_b, 2304]
  float *d_prelude_dests = nullptr;  // [max_b, 2304]
  bf16 *d_bank = nullptr;            // [2, max_b, 2304]
  bf16 *d_in_bf16 = nullptr;         // [3, max_b, 2304]
  float *d_in_f32 = nullptr;         // [3, max_b, 2304]
  float *d_msg_f32 = nullptr;        // [4, max_b, 2304]
  bf16 *d_ctrl_pair = nullptr;       // [3, max_b, 4608]
  float *d_ctrl_h = nullptr;         // [3, max_b, 64]
  bf16 *d_ctrl_hb = nullptr;         // [3, max_b, 64]
  float *d_ctrl_gf = nullptr;        // [3, max_b, 4608]
  float *d_qg_f = nullptr;           // [max_b, 6144] ([q(3072), gate(3072)] per row!)
  float *d_r_f = nullptr;            // [max_b, 384]
  float *d_sink_f = nullptr;         // [max_b, 24]
  float *d_k_f = nullptr;            // [max_b, 1024]
  float *d_v_f = nullptr;            // [max_b, 1024]
  bf16 *d_k_b = nullptr;             // [max_b, 1024]
  bf16 *d_v_b = nullptr;             // [max_b, 1024]
  float *d_dyn_k = nullptr;          // [max_b, 32]
  float *d_dyn_v = nullptr;          // [max_b, 32]
  bf16 *d_k_norm = nullptr;          // [max_b, 1024]
  bf16 *d_v_norm = nullptr;          // [max_b, 1024]
  bf16 *d_q_ready = nullptr;         // [max_b, 3072]
  bf16 *d_rel_logits = nullptr;      // [max_b, 24 * 1024]
  bf16 *d_attn_ctx = nullptr;        // [max_b, 3072]
  float *d_attn_split = nullptr;     // [max_rows_cap * 24 * max_splits * 130]
  float *d_wo_f = nullptr;           // [max_b, 2304]
  bf16 *d_wo_b = nullptr;            // [max_b, 2304]
  bf16 *d_attn_out = nullptr;        // [max_b, 2304]
  bf16 *d_mlp_in_b = nullptr;        // [max_b, 2304]
  float *d_mlp_in_f = nullptr;       // [max_b, 2304]
  float *d_router_f = nullptr;       // [max_b, 128]
  int32_t *d_topk_ids = nullptr;     // [max_b, 8]
  float *d_topk_w = nullptr;         // [max_b, 8]
  bf16 *d_moe_act = nullptr;         // [max_b * 8 * 1152]
  bf16 *d_moe_out = nullptr;         // [max_b, 2304]
  bf16 *d_final_h = nullptr;         // [max_b, 2304]
  float *d_logits = nullptr;         // [max_rows_cap, 201024]
  bf16 *d_taps = nullptr;            // [max_b, 4, 2304] (for DFlare)
  bf16 *d_last_taps = nullptr;       // [slots, 4, 2304]

  GpuSampler sampler;
  MoeScratch moe_sc;
  std::vector<int32_t> h_ids;
  bool prof_on = false;
  int prof_printed_dec = 0;
  int prof_printed_pf = 0;
  bool graphs_on = true;
  using ExecGraph = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
  struct GraftPair {
    ExecGraph pre_l18;
    ExecGraph post_l18;
  };
  using GKey = std::tuple<int, int, int, int, int, int, int, int>;
  std::map<GKey, ExecGraph> graphs;
  std::map<GKey, GraftPair> graft_graphs;
  std::map<uint64_t, GraftPair> ms_graft_graphs;
  engram_graft::GraftLayer *graft = nullptr;
  int coda_visit_idx = 42;
  int coda_num_blocks = 3;
  std::unique_ptr<DFlare> dflare;
  std::unique_ptr<InklingKvQsa> kvqsa;
  std::unique_ptr<SelfSpecLoRA> selfspec_lora;
  bool selfspec_prelude_reuse = true;
  bf16 *d_pre_stack0 = nullptr;  // [max_rows_cap, H] cached Prelude d_stack[0]
  bf16 *d_pre_stack1 = nullptr;  // [max_rows_cap, H] cached Prelude d_stack[1]
  bf16 *d_ss_pre_k = nullptr;    // [6, KVD] 1-row staging for Prelude sconv_ver
  bf16 *d_ss_pre_v = nullptr;    // [6, KVD]
  bf16 *d_ss_pre_attn = nullptr; // [6, H]
  bf16 *d_ss_pre_mlp = nullptr;  // [6, H]
  int32_t *d_pre_row = nullptr;  // [1] >=0 saves Prelude row in-graph, <0 skips
  // Draft 1-loop graphs (key: slot, loc_sp, glob_sp) and 42-visit verify graphs (key: slot, rows, loc_sp, glob_sp)
  using DraftGKey = std::tuple<int, int, int>;
  std::map<DraftGKey, ExecGraph> draft_graphs;
  using CoreGKey = std::tuple<int, int, int, int>;
  std::map<CoreGKey, ExecGraph> core_verify_graphs;
  // Indices of the 20 local visits touched during 1-loop drafting (v=0..4, 6..10, 12..16, 42..46)
  static constexpr int kDraftLocalVisits = 20;
  inline static constexpr int kDraftLocalIdx[kDraftLocalVisits] = {
      0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 42, 43, 44, 45, 46};
  static constexpr int kPreludeLocalCount = 5;  // v = 0..4
  int last_rows = 0;
  std::vector<int> last_slots;
  std::vector<int> last_seg_rows;

  kernels::DenseWeights pack_dense(const uint16_t *bf16_w, int n, int k, bool force_bf16, bool l2_stream) {
    kernels::DenseWeights w;
    w.n = n;
    w.k = k;
    w.l2 = l2_stream ? kernels::DenseL2::stream : kernels::DenseL2::keep;
    if (force_bf16 || dense_bf16) {
      std::vector<uint16_t> packed(kernels::dense_packed_elems(n, k));
      kernels::pack_dense_bf16(bf16_w, n, k, packed.data());
      uint16_t *dw = dev_alloc<uint16_t>(packed.size());
      q.memcpy(dw, packed.data(), packed.size() * sizeof(uint16_t)).wait();
      w.w = dw;
      w.kind = kernels::DenseKind::bf16;
    } else {
      std::vector<int8_t> codes(static_cast<size_t>(n) * k);
      std::vector<float> scale(static_cast<size_t>(n));
      kernels::quantize_i8_rows(bf16_w, n, k, codes.data(), scale.data(), 1);
      std::vector<int8_t> packed(kernels::dense_packed_elems(n, k));
      kernels::pack_dense_i8(codes.data(), n, k, packed.data());
      int8_t *dw = dev_alloc<int8_t>(packed.size());
      float *ds = dev_alloc<float>(scale.size());
      q.memcpy(dw, packed.data(), packed.size()).wait();
      q.memcpy(ds, scale.data(), scale.size() * sizeof(float)).wait();
      w.w = dw;
      w.scale = ds;
      w.kind = kernels::DenseKind::i8;
    }
    return w;
  }

  void run_dense(const bf16 *x, const kernels::DenseWeights &w, float *y, int rows) {
    if (rows <= 64) {
      kernels::dense_gemm(q, rows, x, w, y);
    } else {
      kernels::dense_prompt_gemm(q, rows, x, w, y);
    }
  }

  explicit Impl(const ModelOptions &o) : opt(o) {
    const auto mc = model::ModelConfig::load(opt.model_dir);
    cfg = Config::parse(mc);
    kv_mode = (opt.kv_mode == 1) ? KvMode::int4 : KvMode::int8;
    dense_bf16 = env_flag("XEN_INKLING2_DENSE_BF16", false);

    // Pick SYCL GPU device
    auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
    std::vector<sycl::device> l0_gpus;
    for (const auto &d : gpus) {
      if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) l0_gpus.push_back(d);
    }
    if (l0_gpus.empty()) l0_gpus = gpus;
    if (opt.card < 0 || opt.card >= static_cast<int>(l0_gpus.size()))
      throw std::runtime_error("inkling2: GPU card " + std::to_string(opt.card) + " not found");
    dev = l0_gpus[static_cast<size_t>(opt.card)];
    ctx = sycl::context(dev);
    q = sycl::queue(ctx, dev, sycl::property::queue::in_order{});

    const std::string dname = dev.get_info<sycl::info::device::name>();
    const uint64_t gmem = dev.get_info<sycl::info::device::global_mem_size>();
    const int cus = static_cast<int>(dev.get_info<sycl::info::device::max_compute_units>());
    is_igpu = dev.has(sycl::aspect::ext_oneapi_is_integrated_gpu);
    // Cookbook Rule C03: L2 streaming on discrete GPU trunk, disabled on iGPU!
    stream_l2 = !is_igpu && env_flag("XEN_INKLING2_DENSE_STREAM", true);
    dev_info.name = dname;
    dev_info.memory_gb = static_cast<int>(std::lround(static_cast<double>(gmem) / 1073741824.0));
    max_rows_cap = std::max(16, opt.slots);
    const int auto_chunk = (gmem >= (20ull << 30)) ? 1024 : 512;
    const int req_chunk = (opt.prefill_chunk > 0) ? opt.prefill_chunk : auto_chunk;
    max_b = std::max(std::min(req_chunk, 1024), max_rows_cap);

    std::fprintf(stderr, "inkling2: loading %s on %s (%.2f GiB, %d EUs, kv=%s, l2_stream=%d, dense=%s)\n",
                 opt.model_dir.c_str(), dname.c_str(), double(gmem) / 1073741824.0, cus,
                 kv_mode == KvMode::int4 ? "int4-wht64" : "int8", stream_l2 ? 1 : 0,
                 dense_bf16 ? "bf16" : "i8+wr_bf16");

    // Open trunk.safetensors (SOTA pack) or fallback model-00001-of-00001.safetensors (HF)
    const std::string trunk_p = opt.model_dir + "/trunk.safetensors";
    const std::string hf_p = opt.model_dir + "/model-00001-of-00001.safetensors";
    const bool is_pack = std::filesystem::exists(trunk_p);
    SafeFile trunk(is_pack ? trunk_p : hf_p);

    auto load_mat_bf16 = [&](const std::string &k, int rows, int cols, std::vector<uint16_t> &buf) {
      if (trunk.has(k + ".q8_0")) {
        const auto &t = trunk.at(k + ".q8_0");
        if (cols % 32 != 0 || t.nbytes != static_cast<size_t>(rows) * (cols / 32) * 34)
          throw std::runtime_error("inkling2: bad Q8_0 tensor size " + k);
        decode_q8_0_to_bf16(t.ptr, rows, cols, buf);
      } else {
        const auto &t = trunk.at(k);
        if (t.dtype != "BF16" || t.nbytes != static_cast<size_t>(rows) * cols * 2)
          throw std::runtime_error("inkling2: bad BF16 tensor " + k);
        buf.resize(static_cast<size_t>(rows) * cols);
        std::memcpy(buf.data(), t.ptr, t.nbytes);
      }
    };
    auto up_bf16 = [&](const std::string &k) -> bf16 * {
      const auto &t = trunk.at(k);
      bf16 *p = dev_alloc<bf16>(t.nbytes / 2);
      q.memcpy(p, t.ptr, t.nbytes).wait();
      return p;
    };
    auto up_f32_scaled = [&](const std::string &k, float scale) -> float * {
      const auto &t = trunk.at(k);
      const size_t n = t.nbytes / 4;
      std::vector<float> tmp(n);
      std::memcpy(tmp.data(), t.ptr, t.nbytes);
      for (float &v : tmp) v *= scale;
      float *p = dev_alloc<float>(n);
      q.memcpy(p, tmp.data(), t.nbytes).wait();
      return p;
    };

    const int H = cfg.hidden;
    const int V = cfg.vocab;
    const int QD = cfg.heads * cfg.head_dim;
    const int KVD = cfg.kv_heads * cfg.head_dim;
    const int RD = cfg.heads * cfg.d_rel;
    const float qscale = 1.0f / std::sqrt(static_cast<float>(H));

    // 1. Embed (Q8_0 on GPU) + embed_norm + final_norm + unembed (L2::keep!)
    if (trunk.has("model.llm.embed.weight.q8_0")) {
      const auto &t = trunk.at("model.llm.embed.weight.q8_0");
      emb_q8 = dev_alloc<uint8_t>(t.nbytes);
      q.memcpy(emb_q8, t.ptr, t.nbytes).wait();
    } else {
      const auto &t = trunk.at("model.llm.embed.weight");
      std::vector<uint8_t> q8;
      encode_bf16_to_q8_0(reinterpret_cast<const uint16_t *>(t.ptr), V, H, q8);
      emb_q8 = dev_alloc<uint8_t>(q8.size());
      q.memcpy(emb_q8, q8.data(), q8.size()).wait();
    }
    embed_norm = up_bf16("model.llm.embed_norm.weight");
    final_norm = up_bf16("model.llm.norm.weight");

    std::vector<uint16_t> unembed_bf16;
    load_mat_bf16("model.llm.unembed.weight", V, H, unembed_bf16);
    // Cookbook Rule C03: LM head stays L2-cached (DenseL2::keep)!
    lm_head = pack_dense(unembed_bf16.data(), V, H, false, false);

    // 2. AttnRes queries (pre-scaled by H^-0.5)
    for (int i = 0; i < cfg.layers - 1; ++i)
      attn_res_attn_q[i] = up_f32_scaled("model.llm.attn_res.attn_queries." + std::to_string(i), qscale);
    for (int i = 0; i < cfg.layers; ++i)
      attn_res_mlp_q[i] = up_f32_scaled("model.llm.attn_res.mlp_queries." + std::to_string(i), qscale);
    attn_res_out_q = up_f32_scaled("model.llm.attn_res.output_query", qscale);

    // Cross-pass message queries [12][4][2304] = (attn, k, v, mlp) pre-scaled by H^-0.5
    {
      const auto &mq = trunk.at("model.llm.middle_cycle_cross_pass_queries");
      const auto &mk = trunk.at("model.llm.middle_cycle_cross_pass_kv_queries");
      const float *qp = reinterpret_cast<const float *>(mq.ptr);
      const float *kp = reinterpret_cast<const float *>(mk.ptr);
      std::vector<float> tmp(4 * H);
      for (int c = 0; c < (cfg.core_end - cfg.core_start); ++c) {
        const float *q0 = qp + static_cast<size_t>(2 * c + 0) * H;
        const float *q1 = qp + static_cast<size_t>(2 * c + 1) * H;
        const float *k0 = kp + static_cast<size_t>(2 * c + 0) * H;
        const float *k1 = kp + static_cast<size_t>(2 * c + 1) * H;
        for (int j = 0; j < H; ++j) {
          tmp[0 * H + j] = q0[j] * qscale;  // attn
          tmp[1 * H + j] = k0[j] * qscale;  // k
          tmp[2 * H + j] = k1[j] * qscale;  // v
          tmp[3 * H + j] = q1[j] * qscale;  // mlp
        }
        msg_queries[c] = dev_alloc<float>(4 * H);
        q.memcpy(msg_queries[c], tmp.data(), tmp.size() * sizeof(float)).wait();
      }
    }

    // 3. Per-layer weights (trunk + bit-exact NVFP4/MXFP8 expert shards)
    layers.resize(cfg.layers);
    std::vector<uint16_t> tmp_bf;
    for (int l = 0; l < cfg.layers; ++l) {
      auto &lw = layers[l];
      lw.is_local = cfg.is_local(l);
      lw.is_nvfp4 = (l < cfg.nvfp4_layers());
      lw.moe_fmt = lw.is_nvfp4 ? MoeFmt::nvfp4 : MoeFmt::mxfp8;
      const std::string p = "model.llm.layers." + std::to_string(l) + ".";

      if (lw.is_local) {
        lw.attn_norm = up_bf16(p + "attn_norm.weight");
      } else {
        // Stack [q_input_norm, k_input_norm, v_input_norm] -> [3, H]
        const auto &qn = trunk.at(p + "q_input_norm.weight");
        const auto &kn = trunk.at(p + "k_input_norm.weight");
        const auto &vn = trunk.at(p + "v_input_norm.weight");
        lw.attn_norm = dev_alloc<bf16>(3 * H);
        q.memcpy(lw.attn_norm + 0 * H, qn.ptr, qn.nbytes).wait();
        q.memcpy(lw.attn_norm + 1 * H, kn.ptr, kn.nbytes).wait();
        q.memcpy(lw.attn_norm + 2 * H, vn.ptr, vn.nbytes).wait();
      }
      lw.mlp_norm = up_bf16(p + "mlp_norm.weight");

      {
        std::vector<uint16_t> g_bf, qg_bf;
        load_mat_bf16(p + "attn.wq_du.weight", QD, H, tmp_bf);
        load_mat_bf16(p + "attn.gate_attn.weight", QD, H, g_bf);
        qg_bf.resize(static_cast<size_t>(2 * QD) * H);
        std::memcpy(qg_bf.data(), tmp_bf.data(), tmp_bf.size() * 2);
        std::memcpy(qg_bf.data() + tmp_bf.size(), g_bf.data(), g_bf.size() * 2);
        lw.w_qg = pack_dense(qg_bf.data(), 2 * QD, H, false, stream_l2);
      }
      load_mat_bf16(p + "attn.wk_dv.weight", KVD, H, tmp_bf);
      lw.wk = pack_dense(tmp_bf.data(), KVD, H, false, stream_l2);
      load_mat_bf16(p + "attn.wv_dv.weight", KVD, H, tmp_bf);
      lw.wv = pack_dense(tmp_bf.data(), KVD, H, false, stream_l2);
      // Keep wr_du [384, 2304] exact BF16 (only 1.7 MB/layer = 40 MB total, avoids 32 dB outlier rows!)
      load_mat_bf16(p + "attn.wr_du.weight", RD, H, tmp_bf);
      lw.wr = pack_dense(tmp_bf.data(), RD, H, true, stream_l2);
      load_mat_bf16(p + "attn.wo_ud.weight", H, QD, tmp_bf);
      lw.wo = pack_dense(tmp_bf.data(), H, QD, false, stream_l2);

      lw.sink_w = up_bf16(p + "attn.attn_sink_proj.weight");
      lw.q_scale = up_bf16(p + "attn.q_l2_clip.scale");
      lw.r_scale = up_bf16(p + "attn.rel_l2_clip.scale");
      lw.rel_proj = up_bf16(p + "attn.rel_logits_proj.proj");

      if (lw.is_local) {
        lw.k_sconv_w = up_bf16(p + "attn.k_sconv.weight");
        lw.v_sconv_w = up_bf16(p + "attn.v_sconv.weight");
      } else {
        lw.k_sconv_w = up_bf16(p + "attn.k_sconv.static_w");
        lw.v_sconv_w = up_bf16(p + "attn.v_sconv.static_w");
        lw.k_sconv_proj = up_bf16(p + "attn.k_sconv.weight_proj");
        lw.v_sconv_proj = up_bf16(p + "attn.v_sconv.weight_proj");
      }
      lw.attn_sconv_w = up_bf16(p + "attn_sconv.weight");
      lw.mlp_sconv_w = up_bf16(p + "mlp_sconv.weight");

      if (cfg.is_core(l)) {
        const char *snames[4] = {"attn", "k", "v", "mlp"};
        std::vector<uint16_t> g_bf, f_bf, gf_bf;
        for (int s = 0; s < 4; ++s) {
          const std::string cp = p + "controllers." + snames[s] + ".";
          load_mat_bf16(cp + "down_weight", cfg.gate_rank, 2 * H, tmp_bf);
          lw.ctrl_down[s] = pack_dense(tmp_bf.data(), cfg.gate_rank, 2 * H, false, stream_l2);
          load_mat_bf16(cp + "gain_weight", H, cfg.gate_rank, g_bf);
          load_mat_bf16(cp + "forget_weight", H, cfg.gate_rank, f_bf);
          gf_bf.resize(static_cast<size_t>(2 * H) * cfg.gate_rank);
          std::memcpy(gf_bf.data(), g_bf.data(), g_bf.size() * 2);
          std::memcpy(gf_bf.data() + g_bf.size(), f_bf.data(), f_bf.size() * 2);
          lw.ctrl_gf[s] = pack_dense(gf_bf.data(), 2 * H, cfg.gate_rank, false, stream_l2);
        }
      }

      load_mat_bf16(p + "mlp.gate.weight", cfg.n_experts, H, tmp_bf);
      lw.router_w = pack_dense(tmp_bf.data(), cfg.n_experts, H, true, stream_l2);
      {
        const auto &tb = trunk.at(p + "mlp.gate.bias");
        lw.router_b = dev_alloc<float>(cfg.n_experts);
        q.memcpy(lw.router_b, tb.ptr, tb.nbytes).wait();
      }

      // Load bit-exact experts from per-layer pack shard or HF file
      auto load_exp = [&](const SafeFile &ef) {
        const auto &w13 = ef.at(p + "mlp.experts.w13_weight");
        const auto &s13 = ef.at(p + "mlp.experts.w13_weight_scale");
        const auto &w2 = ef.at(p + "mlp.experts.w2_weight");
        const auto &s2 = ef.at(p + "mlp.experts.w2_weight_scale");
        lw.w13_w = dev_alloc<uint8_t>(w13.nbytes);
        lw.w13_s = dev_alloc<uint8_t>(s13.nbytes);
        lw.w2_w = dev_alloc<uint8_t>(w2.nbytes);
        lw.w2_s = dev_alloc<uint8_t>(s2.nbytes);
        // Repack [E, N, ng, bpg] -> N16-contiguous [E, N/16, ng, 16, bpg] (+0.000 GiB VRAM, 100% 128B/256B coalesced!)
        auto repack_nvfp4 = [&](const uint8_t *src_w, const uint8_t *src_s, int E, int N, int K,
                                uint8_t *dst_w_dev, uint8_t *dst_s_dev) {
          const int ng = K / 16;
          const int nt = N / 16;
          const size_t row_wb = static_cast<size_t>(ng) * 8;
          std::vector<uint8_t> tw(static_cast<size_t>(E) * N * row_wb);
          std::vector<uint8_t> ts(static_cast<size_t>(E) * N * ng);
#pragma omp parallel for schedule(static)
          for (int e = 0; e < E; ++e) {
            const uint8_t *ew = src_w + static_cast<size_t>(e) * N * row_wb;
            const uint8_t *es = src_s + static_cast<size_t>(e) * N * ng;
            uint8_t *dw = tw.data() + static_cast<size_t>(e) * N * row_wb;
            uint8_t *ds = ts.data() + static_cast<size_t>(e) * N * ng;
            for (int t = 0; t < nt; ++t) {
              for (int g = 0; g < ng; ++g) {
                uint8_t *wout = dw + (static_cast<size_t>(t) * ng + g) * 128;
                uint8_t *sout = ds + (static_cast<size_t>(t) * ng + g) * 16;
                // VNNI-2 hardware DPAS order: byte [kp*16 + n] = (nib[n, 2*kp], nib[n, 2*kp+1])!
                for (int n = 0; n < 16; ++n) {
                  const int row = t * 16 + n;
                  const uint8_t *rptr = ew + static_cast<size_t>(row) * row_wb + g * 8;
                  for (int kp = 0; kp < 8; ++kp) wout[kp * 16 + n] = rptr[kp];
                  sout[n] = es[static_cast<size_t>(row) * ng + g];
                }
              }
            }
          }
          q.memcpy(dst_w_dev, tw.data(), tw.size()).wait();
          q.memcpy(dst_s_dev, ts.data(), ts.size()).wait();
        };
        auto repack_mxfp8 = [&](const uint8_t *src_w, const uint8_t *src_s, int E, int N, int K,
                                uint8_t *dst_w_dev, uint8_t *dst_s_dev) {
          const int ng = K / 32;
          const int nt = N / 16;
          std::vector<uint8_t> tw(static_cast<size_t>(E) * N * K);
          std::vector<uint8_t> ts(static_cast<size_t>(E) * N * ng);
#pragma omp parallel for schedule(static)
          for (int e = 0; e < E; ++e) {
            const uint8_t *ew = src_w + static_cast<size_t>(e) * N * K;
            const uint8_t *es = src_s + static_cast<size_t>(e) * N * ng;
            uint8_t *dw = tw.data() + static_cast<size_t>(e) * N * K;
            uint8_t *ds = ts.data() + static_cast<size_t>(e) * N * ng;
            for (int t = 0; t < nt; ++t) {
              for (int g = 0; g < ng; ++g) {
                uint8_t *wout = dw + (static_cast<size_t>(t) * ng + g) * 512;
                uint8_t *sout = ds + (static_cast<size_t>(t) * ng + g) * 16;
                // VNNI-2 hardware DPAS order: half0 [kp*32 + n*2 + 0..1], half1 [256 + kp*32 + n*2 + 0..1]!
                for (int n = 0; n < 16; ++n) {
                  const int row = t * 16 + n;
                  const uint8_t *rptr = ew + static_cast<size_t>(row) * K + g * 32;
                  for (int kp = 0; kp < 8; ++kp) {
                    wout[kp * 32 + n * 2 + 0] = rptr[2 * kp + 0];
                    wout[kp * 32 + n * 2 + 1] = rptr[2 * kp + 1];
                    wout[256 + kp * 32 + n * 2 + 0] = rptr[16 + 2 * kp + 0];
                    wout[256 + kp * 32 + n * 2 + 1] = rptr[16 + 2 * kp + 1];
                  }
                  sout[n] = es[static_cast<size_t>(row) * ng + g];
                }
              }
            }
          }
          q.memcpy(dst_w_dev, tw.data(), tw.size()).wait();
          q.memcpy(dst_s_dev, ts.data(), ts.size()).wait();
        };
        if (lw.is_nvfp4) {
          repack_nvfp4(w13.ptr, s13.ptr, cfg.n_experts, 2 * cfg.intermediate, H, lw.w13_w, lw.w13_s);
          repack_nvfp4(w2.ptr, s2.ptr, cfg.n_experts, H, cfg.intermediate, lw.w2_w, lw.w2_s);
        } else {
          repack_mxfp8(w13.ptr, s13.ptr, cfg.n_experts, 2 * cfg.intermediate, H, lw.w13_w, lw.w13_s);
          repack_mxfp8(w2.ptr, s2.ptr, cfg.n_experts, H, cfg.intermediate, lw.w2_w, lw.w2_s);
        }
        if (lw.is_nvfp4) {
          const auto &a13 = ef.at(p + "mlp.experts.w13_weight_amax");
          const auto &d13 = ef.at(p + "mlp.experts.w13_weight_outer_scale_denominator");
          const auto &a2 = ef.at(p + "mlp.experts.w2_weight_amax");
          const auto &d2 = ef.at(p + "mlp.experts.w2_weight_outer_scale_denominator");
          lw.w13_amax = dev_alloc<float>(cfg.n_experts);
          lw.w2_amax = dev_alloc<float>(cfg.n_experts);
          q.memcpy(lw.w13_amax, a13.ptr, a13.nbytes).wait();
          q.memcpy(lw.w2_amax, a2.ptr, a2.nbytes).wait();
          std::memcpy(&lw.w13_denom, d13.ptr, 4);
          std::memcpy(&lw.w2_denom, d2.ptr, 4);
        }
      };
      if (is_pack) {
        MoeFmt det_fmt = MoeFmt::nvfp4;
        std::string det_path;
        if (!detect_layer_moe_fmt(opt.model_dir, l, det_fmt, det_path))
          throw std::runtime_error("inkling2: missing expert shard for layer " + std::to_string(l));
        lw.moe_fmt = det_fmt;
        lw.is_nvfp4 = (det_fmt == MoeFmt::nvfp4);
        SafeFile ef(det_path);
        if (det_fmt == MoeFmt::nvfp4 || det_fmt == MoeFmt::mxfp8) {
          load_exp(ef);
        } else {
          const std::string tag = (det_fmt == MoeFmt::iq3s) ? "iq3s" : "iq2s";
          const auto &w13 = ef.at(p + "mlp.experts.w13_weight_" + tag);
          const auto &w2 = ef.at(p + "mlp.experts.w2_weight_" + tag);
          const size_t exp_w13 = static_cast<size_t>(cfg.n_experts) * (2 * cfg.intermediate) * iq_row_bytes_for(det_fmt, H);
          const size_t exp_w2 = static_cast<size_t>(cfg.n_experts) * H * iq_row_bytes_for(det_fmt, cfg.intermediate);
          if (w13.nbytes != exp_w13 || w2.nbytes != exp_w2)
            throw std::runtime_error("inkling2: bad " + tag + " expert size on layer " + std::to_string(l));
          const int blk_bytes = static_cast<int>(iq_block_bytes_for(det_fmt));
          const int nb_w13 = (H + 255) / 256;
          const int nb_w2 = (cfg.intermediate + 255) / 256;
          std::vector<uint8_t> soa_w13(w13.nbytes);
          std::vector<uint8_t> soa_w2(w2.nbytes);
          repack_iq_soa16(w13.ptr, soa_w13.data(), cfg.n_experts, 2 * cfg.intermediate, nb_w13, blk_bytes);
          repack_iq_soa16(w2.ptr, soa_w2.data(), cfg.n_experts, H, nb_w2, blk_bytes);
          lw.w13_w = dev_alloc<uint8_t>(w13.nbytes);
          lw.w2_w = dev_alloc<uint8_t>(w2.nbytes);
          q.memcpy(lw.w13_w, soa_w13.data(), w13.nbytes).wait();
          q.memcpy(lw.w2_w, soa_w2.data(), w2.nbytes).wait();
          if (det_fmt == MoeFmt::iq3s && !d_iq3s_grid) {
            uint64_t g3[512];
            build_iq3s_grid_bf16(g3);
            d_iq3s_grid = dev_alloc<uint64_t>(512);
            q.memcpy(d_iq3s_grid, g3, sizeof(g3)).wait();
          } else if (det_fmt == MoeFmt::iq2s && !d_iq2s_grid) {
            uint64_t g2[2048];
            build_iq2s_grid_bf16(g2);
            d_iq2s_grid = dev_alloc<uint64_t>(2048);
            q.memcpy(d_iq2s_grid, g2, sizeof(g2)).wait();
          }
        }
      } else {
        load_exp(trunk);
      }
    }

    // 4. Build 48-visit execution schedule
    for (int i = 0; i < cfg.core_start; ++i) visits.push_back({i, 0, cfg.is_local(i)});
    for (int p = 0; p < cfg.num_passes; ++p)
      for (int i = cfg.core_start; i < cfg.core_end; ++i) visits.push_back({i, p, cfg.is_local(i)});
    coda_visit_idx = static_cast<int>(visits.size());
    for (int i = cfg.core_end; i < cfg.layers; ++i) visits.push_back({i, 0, cfg.is_local(i)});
    coda_num_blocks = (cfg.core_end + cfg.attn_res_block - 1) / cfg.attn_res_block;

    // 5. Optional Self-Speculative LoRA (31 MB Q8) OR native DFlare drafter (loaded BEFORE KV fit!)
    if (!opt.selfspec_lora.empty() && opt.drafter != 0) {
      selfspec_lora = SelfSpecLoRA::load(opt.selfspec_lora, cfg, q);
      selfspec_prelude_reuse = env_flag("XEN_SELFSPEC_PRELUDE_REUSE", true);
      std::fprintf(stderr,
                   "inkling2: 1-Loop Self-Speculative LoRA loaded (%s, %.2f MiB Q8, max_draft=%d, conf_tau=%.2f, cum_tau=%.2f, prelude_reuse=%d)\n",
                   opt.selfspec_lora.c_str(), static_cast<double>(selfspec_lora->vram_bytes()) / 1048576.0,
                   selfspec_lora->default_max_draft(), selfspec_lora->conf_tau(), selfspec_lora->cum_tau(),
                   selfspec_prelude_reuse ? 1 : 0);
    } else {
      std::string df_path = opt.drafter_file;
      if (df_path.empty() && opt.drafter != 0) {
        const std::string p1 = opt.model_dir + "/mtp/dflare.safetensors";
        const std::string p2 = opt.model_dir + "/mtp.safetensors";
        if (std::filesystem::exists(p1)) df_path = p1;
        else if (std::filesystem::exists(p2)) df_path = p2;
      }
      if (!df_path.empty() && opt.drafter != 0 && cfg.mtp.present) {
        dflare = std::make_unique<DFlare>(q, cfg, df_path, emb_q8, embed_norm, unembed_bf16, lm_head,
                                          opt.slots, opt.context, opt.drafter_int4, stream_l2);
        std::fprintf(stderr, "inkling2: native DFlare drafter loaded (%s, depth=%d, weights=%s, shared_lm_head=1)\n",
                     df_path.c_str(), std::min(opt.drafter_depth, dflare->max_depth()),
                     opt.drafter_int4 ? "int4-w4g128" : "int8");
      }
    }
    if (!opt.qsa_model.empty()) {
      const char *me = std::getenv("XEN_INKLING2_QSA_MIN_POS");
      const int min_sp = (me && me[0] != '\0') ? std::atoi(me) : 2048;
      kvqsa = InklingKvQsa::load(opt.qsa_model, cfg, q, opt.context, opt.slots, max_b, opt.qsa_topk, min_sp);
      std::fprintf(stderr,
                   "inkling2: KVQSA active (8 global visits, top_k=%d blocks, min_pos=%d, %.1f MiB VRAM, file=%s)\n",
                   kvqsa->top_k_blocks(), kvqsa->min_sparse_pos(),
                   static_cast<double>(kvqsa->vram_bytes()) / 1048576.0, opt.qsa_model.c_str());
    }
    unembed_bf16.clear();
    unembed_bf16.shrink_to_fit();
    max_rows_cap = std::max(16, opt.slots);

    // 6. Allocate scratch buffers BEFORE KV fit (PR #90 real-free-VRAM accounting!)
    d_ids = dev_alloc<int32_t>(max_b);
    d_pos0 = dev_alloc<int32_t>(1);
    d_slot_pos = dev_alloc<int32_t>(max_rows_cap);
    d_parent = dev_alloc<int32_t>(max_rows_cap);
    d_stack = dev_alloc<bf16>(static_cast<size_t>(5) * max_b * H);
    d_prelude_partial = dev_alloc<bf16>(static_cast<size_t>(max_b) * H);
    d_prelude_dests = dev_alloc<float>(static_cast<size_t>(max_b) * H);
    d_bank = dev_alloc<bf16>(static_cast<size_t>(2) * max_b * H);
    d_in_bf16 = dev_alloc<bf16>(static_cast<size_t>(3) * max_b * H);
    d_in_f32 = dev_alloc<float>(static_cast<size_t>(3) * max_b * H);
    d_msg_f32 = dev_alloc<float>(static_cast<size_t>(4) * max_b * H);
    d_ctrl_pair = dev_alloc<bf16>(static_cast<size_t>(3) * max_b * 2 * H);
    d_ctrl_h = dev_alloc<float>(static_cast<size_t>(3) * max_b * cfg.gate_rank);
    d_ctrl_hb = dev_alloc<bf16>(static_cast<size_t>(3) * max_b * cfg.gate_rank);
    d_ctrl_gf = dev_alloc<float>(static_cast<size_t>(3) * max_b * 2 * H);
    d_qg_f = dev_alloc<float>(static_cast<size_t>(max_b) * (2 * QD));
    d_r_f = dev_alloc<float>(static_cast<size_t>(max_b) * RD);
    d_sink_f = dev_alloc<float>(static_cast<size_t>(max_b) * cfg.heads);
    d_k_f = dev_alloc<float>(static_cast<size_t>(max_b) * KVD);
    d_v_f = dev_alloc<float>(static_cast<size_t>(max_b) * KVD);
    d_k_b = dev_alloc<bf16>(static_cast<size_t>(max_b) * KVD);
    d_v_b = dev_alloc<bf16>(static_cast<size_t>(max_b) * KVD);
    d_dyn_k = dev_alloc<float>(static_cast<size_t>(max_b) * cfg.kv_heads * 4);
    d_dyn_v = dev_alloc<float>(static_cast<size_t>(max_b) * cfg.kv_heads * 4);
    d_k_norm = dev_alloc<bf16>(static_cast<size_t>(max_b) * KVD);
    d_v_norm = dev_alloc<bf16>(static_cast<size_t>(max_b) * KVD);
    d_q_ready = dev_alloc<bf16>(static_cast<size_t>(max_b) * QD);
    d_rel_logits = dev_alloc<bf16>(static_cast<size_t>(max_b) * cfg.heads * cfg.rel_extent);
    d_attn_ctx = dev_alloc<bf16>(static_cast<size_t>(max_b) * QD);
    d_attn_split = dev_alloc<float>(static_cast<size_t>(max_rows_cap) * cfg.heads * max_splits * (cfg.head_dim + 2));
    d_wo_f = dev_alloc<float>(static_cast<size_t>(max_b) * H);
    d_wo_b = dev_alloc<bf16>(static_cast<size_t>(max_b) * H);
    d_attn_out = dev_alloc<bf16>(static_cast<size_t>(max_b) * H);
    d_mlp_in_b = dev_alloc<bf16>(static_cast<size_t>(max_b) * H);
    d_mlp_in_f = dev_alloc<float>(static_cast<size_t>(max_b) * H);
    d_router_f = dev_alloc<float>(static_cast<size_t>(max_b) * cfg.n_experts);
    d_topk_ids = dev_alloc<int32_t>(static_cast<size_t>(max_b) * cfg.topk);
    d_topk_w = dev_alloc<float>(static_cast<size_t>(max_b) * cfg.topk);
    d_moe_act = dev_alloc<bf16>(static_cast<size_t>(max_b) * cfg.topk * cfg.intermediate);
    d_moe_out = dev_alloc<bf16>(static_cast<size_t>(max_b) * H);
    d_final_h = dev_alloc<bf16>(static_cast<size_t>(max_b) * H);
    d_logits = dev_alloc<float>(static_cast<size_t>(max_rows_cap) * V);
    d_taps = dev_alloc<bf16>(static_cast<size_t>(max_b) * 4 * H);
    d_last_taps = dev_alloc<bf16>(static_cast<size_t>(opt.slots) * 4 * H);
    prof_on = env_flag("XEN_INKLING2_PROF", false);
    graphs_on = opt.graphs && !prof_on && env_flag("XEN_INKLING2_GRAPHS", true);
    sampler.init(q, max_rows_cap, V, cfg.unpadded_vocab);
    moe_sc.init(q, max_b, H, cfg.topk);

    // 7. PR #90 Real-Free-VRAM KV Fit & Allocation (40 local fixed-1024 + 8 global up to opt.context!)
    const size_t q_bytes_per_tok_head = (kv_mode == KvMode::int4) ? 64 : 128;
    const size_t s_elems_per_tok_head = (kv_mode == KvMode::int4) ? 2 : 1;
    const size_t bytes_per_global_tok = 8ull * 2ull * cfg.kv_heads * (q_bytes_per_tok_head + s_elems_per_tok_head * 2);
    const size_t local_fixed_bytes = static_cast<size_t>(opt.slots) * 40ull * cfg.sliding_window * 2ull * cfg.kv_heads *
                                     (q_bytes_per_tok_head + s_elems_per_tok_head * 2);
    const size_t want_kv_bytes = local_fixed_bytes + static_cast<size_t>(opt.slots) * opt.context * bytes_per_global_tok;
    std::fprintf(stderr, "inkling2: allocating KV cache (%s, %d slots x %d ctx, %.3f GiB total: %.3f GiB local + %.3f GiB global)\n",
                 kv_mode == KvMode::int4 ? "int4-wht64" : "int8", opt.slots, opt.context,
                 double(want_kv_bytes) / 1073741824.0, double(local_fixed_bytes) / 1073741824.0,
                 double(want_kv_bytes - local_fixed_bytes) / 1073741824.0);

    const size_t sconv_row_elems = static_cast<size_t>(2 * KVD + 2 * H);
    const size_t sconv_visit_hist = 4 * sconv_row_elems;
    const size_t sconv_visit_ver = static_cast<size_t>(max_rows_cap) * sconv_row_elems;
    slot_st.resize(opt.slots);
    for (int s = 0; s < opt.slots; ++s) {
      auto &ss = slot_st[s];
      ss.sconv_hist_elems = visits.size() * sconv_visit_hist;
      ss.sconv_hist_slab = dev_alloc<bf16>(ss.sconv_hist_elems);
      ss.sconv_snap_slab = dev_alloc<bf16>(ss.sconv_hist_elems);
      ss.sconv_ver_slab = dev_alloc<bf16>(visits.size() * sconv_visit_ver);
      q.memset(ss.sconv_hist_slab, 0, ss.sconv_hist_elems * sizeof(bf16));
      ss.vs.resize(visits.size());
      for (size_t v = 0; v < visits.size(); ++v) {
        auto &vs = ss.vs[v];
        vs.is_local = visits[v].is_local;
        vs.cap = vs.is_local ? cfg.sliding_window : opt.context;
        const size_t q_sz = static_cast<size_t>(vs.cap) * cfg.kv_heads * q_bytes_per_tok_head;
        const size_t s_sz = static_cast<size_t>(vs.cap) * cfg.kv_heads * s_elems_per_tok_head;
        vs.k_q = dev_alloc<uint8_t>(q_sz);
        vs.v_q = dev_alloc<uint8_t>(q_sz);
        vs.k_s = dev_alloc<sycl::half>(s_sz);
        vs.v_s = dev_alloc<sycl::half>(s_sz);
        bf16 *hb = ss.sconv_hist_slab + v * sconv_visit_hist;
        bf16 *sb = ss.sconv_snap_slab + v * sconv_visit_hist;
        bf16 *vb = ss.sconv_ver_slab + v * sconv_visit_ver;
        vs.k_hist = hb;
        vs.v_hist = hb + 4 * KVD;
        vs.attn_hist = hb + 8 * KVD;
        vs.mlp_hist = hb + 8 * KVD + 4 * H;
        vs.k_snap = sb;
        vs.v_snap = sb + 4 * KVD;
        vs.attn_snap = sb + 8 * KVD;
        vs.mlp_snap = sb + 8 * KVD + 4 * H;
        vs.k_ver = vb;
        vs.v_ver = vb + static_cast<size_t>(max_rows_cap) * KVD;
        vs.attn_ver = vb + static_cast<size_t>(max_rows_cap) * (2 * KVD);
        vs.mlp_ver = vb + static_cast<size_t>(max_rows_cap) * (2 * KVD + H);
      }
      if (selfspec_lora) {
        const size_t q_snap_bytes = static_cast<size_t>(kDraftLocalVisits) * max_rows_cap * cfg.kv_heads * q_bytes_per_tok_head;
        const size_t s_snap_elems = static_cast<size_t>(kDraftLocalVisits) * max_rows_cap * cfg.kv_heads * s_elems_per_tok_head;
        ss.ss_kq_snap = dev_alloc<uint8_t>(q_snap_bytes);
        ss.ss_vq_snap = dev_alloc<uint8_t>(q_snap_bytes);
        ss.ss_ks_snap = dev_alloc<sycl::half>(s_snap_elems);
        ss.ss_vs_snap = dev_alloc<sycl::half>(s_snap_elems);
        void *hkq[kDraftLocalVisits], *hvq[kDraftLocalVisits];
        sycl::half *hks[kDraftLocalVisits], *hvs[kDraftLocalVisits];
        for (int li = 0; li < kDraftLocalVisits; ++li) {
          const auto &vs = ss.vs[kDraftLocalIdx[li]];
          hkq[li] = vs.k_q;
          hvq[li] = vs.v_q;
          hks[li] = vs.k_s;
          hvs[li] = vs.v_s;
        }
        ss.ss_kq_ptrs = dev_alloc<void *>(kDraftLocalVisits);
        ss.ss_vq_ptrs = dev_alloc<void *>(kDraftLocalVisits);
        ss.ss_ks_ptrs = dev_alloc<sycl::half *>(kDraftLocalVisits);
        ss.ss_vs_ptrs = dev_alloc<sycl::half *>(kDraftLocalVisits);
        q.memcpy(ss.ss_kq_ptrs, hkq, sizeof(hkq));
        q.memcpy(ss.ss_vq_ptrs, hvq, sizeof(hvq));
        q.memcpy(ss.ss_ks_ptrs, hks, sizeof(hks));
        q.memcpy(ss.ss_vs_ptrs, hvs, sizeof(hvs));
      }
    }
    if (selfspec_lora) {
      d_pre_stack0 = dev_alloc<bf16>(static_cast<size_t>(max_rows_cap) * H);
      d_pre_stack1 = dev_alloc<bf16>(static_cast<size_t>(max_rows_cap) * H);
      d_ss_pre_k = dev_alloc<bf16>(static_cast<size_t>(cfg.core_start) * KVD);
      d_ss_pre_v = dev_alloc<bf16>(static_cast<size_t>(cfg.core_start) * KVD);
      d_ss_pre_attn = dev_alloc<bf16>(static_cast<size_t>(cfg.core_start) * H);
      d_ss_pre_mlp = dev_alloc<bf16>(static_cast<size_t>(cfg.core_start) * H);
      d_pre_row = dev_alloc<int32_t>(1);
    }
    q.wait();
    int n_nv = 0, n_mx = 0, n_iq3 = 0, n_iq2 = 0;
    for (const auto &lw : layers) {
      if (lw.moe_fmt == MoeFmt::nvfp4) ++n_nv;
      else if (lw.moe_fmt == MoeFmt::mxfp8) ++n_mx;
      else if (lw.moe_fmt == MoeFmt::iq3s) ++n_iq3;
      else if (lw.moe_fmt == MoeFmt::iq2s) ++n_iq2;
    }
    std::fprintf(stderr, "inkling2: model ready (48 visits, %d layers: %d NVFP4 + %d MXFP8 + %d IQ3_S + %d IQ2_S)\n",
                 cfg.layers, n_nv, n_mx, n_iq3, n_iq2);
  }

  ~Impl() {
    q.wait();
    q.wait();
    graphs.clear();
    ms_graphs.clear();
    graft_graphs.clear();
    ms_graft_graphs.clear();
    draft_graphs.clear();
    core_verify_graphs.clear();
    dflare.reset();
    kvqsa.reset();
    selfspec_lora.reset();
    moe_sc.destroy(q);
    sampler.destroy(q);
    for (void *p : allocs) sycl::free(p, q);
  }

  void run_blend(int layer_id, int s0, int ns, const float *dest, bool dest_bc,
                 const float *msg, const bf16 *norm_w, bool norm_bc, bf16 *out, int rows) {
    const int H = cfg.hidden;
    const int R = cfg.gate_rank;
    k_ctrl_pair_rmsnorm(q, dest, dest_bc, msg, d_ctrl_pair, ns, rows, H, cfg.rms_eps);
    const auto &lw = layers[layer_id];
    for (int k = 0; k < ns; ++k) {
      const bf16 *pr = d_ctrl_pair + static_cast<size_t>(k) * rows * (2 * H);
      float *hf = d_ctrl_h + static_cast<size_t>(k) * rows * R;
      bf16 *hb = d_ctrl_hb + static_cast<size_t>(k) * rows * R;
      float *gf = d_ctrl_gf + static_cast<size_t>(k) * rows * (2 * H);
      run_dense(pr, lw.ctrl_down[s0 + k], hf, rows);
      k_f32_to_bf16(q, hf, hb, static_cast<int64_t>(rows) * R);
      run_dense(hb, lw.ctrl_gf[s0 + k], gf, rows);
    }
    k_ctrl_blend_rmsnorm(q, dest, dest_bc, msg, d_ctrl_gf, norm_w, norm_bc, out, ns, rows, H, cfg.rms_eps);
  }

  // Run exact 48-visit forward pass for a single slot over `rows` tokens starting at `pos0`.
  // Writes softcapped logits for the requested output rows into `logits_dst` (if compute_logits_rows > 0:
  // computes logits for the last `compute_logits_rows` rows of the chunk, e.g., 1 for prefill, `rows` for decode/verify).
  static int bucket_splits(int kv_len, bool is_local, int max_sp, int rows, int heads) {
    (void)heads;
    if (rows > 16) return 1;
    int sp = 16;  // Uniform 16 splits for all kv_len <= 1024 -> bit-exact rows=1 vs rows=4..16 parity!
    if (!is_local) {
      if (kv_len >= 4096) sp = 64;
      else if (kv_len >= 2048) sp = 32;
    }
    sp = std::min(sp, max_sp);
    return std::max(1, sp);
  }

  // phase: 0 = full eager/ungrafted pass; 1 = graph pre-L18 (v=0..41 up to k_sconv_static);
  //        2 = graph post-L18 (L18 graft + L18 AttnRes + v=42..47 + lm_head).
  void forward_slot_body(int slot, int rows, int pos0, const int32_t *pos0_dev,
                         const int32_t *parent_dev, bool save_ver_sconv, bool capture_taps,
                         float *logits_dst, int compute_logits_rows, int loc_sp, int glob_sp,
                         int phase = 0, bool graft_on = false) {
    const int H = cfg.hidden;
    const int QD = cfg.heads * cfg.head_dim;
    const int KVD = cfg.kv_heads * cfg.head_dim;
    const int stack_stride = rows * H;
    auto &ss = slot_st[slot];
    const bool do_prof = (phase == 0) && !pos0_dev && prof_on &&
                         ((rows == 1 && prof_printed_dec < 2) || (rows == 8 && prof_printed_dec < 4) ||
                          (rows >= 128 && prof_printed_pf < 2));
    double t_embed = 0, t_attn_res = 0, t_blend = 0, t_attn_proj = 0, t_kv_sconv = 0, t_qr = 0, t_attn = 0, t_wo_sconv = 0, t_router = 0, t_moe4 = 0, t_moe8 = 0, t_lm = 0;
    auto mark = [&](double &acc, auto &&fn) {
      if (!do_prof) { fn(); return; }
      q.wait();
      auto a = std::chrono::steady_clock::now();
      fn();
      q.wait();
      acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
    };

    int num_blocks = 0;
    int prelude_blocks = 0;
    bool have_prelude_dests = false;
    int cur_in_streams = 1;
    int v_begin = 0;
    const int v_end = (phase == 1) ? coda_visit_idx : static_cast<int>(visits.size());

    if (phase != 2) {
      mark(t_embed, [&] { k_embed_q8_norm(q, d_ids, emb_q8, embed_norm, d_stack, rows, H, cfg.rms_eps); });
    } else {
      v_begin = coda_visit_idx;
      num_blocks = coda_num_blocks;
      bf16 *h18 = d_stack + static_cast<size_t>(num_blocks) * stack_stride;
      if (graft_on && graft) graft->apply_layer1_device(0, q, h18, rows);
      const int next_i = visits[coda_visit_idx].layer;
      const int nq = layers[next_i].is_local ? 1 : 3;
      cur_in_streams = nq;
      k_attn_res(q, d_stack, num_blocks, stack_stride, h18, nullptr,
                 attn_res_attn_q[next_i - 1], nq, layers[next_i].attn_norm, d_in_bf16, nullptr,
                 rows, H, cfg.rms_eps, cfg.attn_res_norm_values);
    }

    for (int v = v_begin; v < v_end; ++v) {
      const int i = visits[v].layer;
      const int pass_idx = visits[v].pass;
      const bool looped = (pass_idx > 0);
      const auto &lw = layers[i];
      auto &vs = ss.vs[v];

      if (i == cfg.core_start && !looped) {
        prelude_blocks = num_blocks;
        q.memcpy(d_prelude_partial, d_stack + static_cast<size_t>(num_blocks) * stack_stride,
                 static_cast<size_t>(stack_stride) * sizeof(bf16));
      } else if (i == cfg.core_start && looped) {
        q.memcpy(d_bank, d_stack + static_cast<size_t>(prelude_blocks + 1) * stack_stride,
                 static_cast<size_t>(2 * stack_stride) * sizeof(bf16));
        num_blocks = prelude_blocks;
        q.memcpy(d_stack + static_cast<size_t>(num_blocks) * stack_stride, d_prelude_partial,
                 static_cast<size_t>(stack_stride) * sizeof(bf16));
        if (!have_prelude_dests) {
          k_attn_res(q, d_stack, num_blocks, stack_stride, d_prelude_partial, nullptr,
                     attn_res_attn_q[i - 1], 1, nullptr, nullptr, d_prelude_dests,
                     rows, H, cfg.rms_eps, cfg.attn_res_norm_values);
          have_prelude_dests = true;
        }
        q.memcpy(d_in_f32, d_prelude_dests, static_cast<size_t>(stack_stride) * sizeof(float));
        cur_in_streams = 1;
      }

      if (capture_taps) {
        int tap_idx = -1;
        if (v == 5) tap_idx = 0;
        else if (v == 23) tap_idx = 1;
        else if (v == 41) tap_idx = 2;
        if (tap_idx >= 0) {
          const bf16 *src = d_stack + static_cast<size_t>(num_blocks) * stack_stride;
          bf16 *dst = d_taps;
          const int64_t tot = static_cast<int64_t>(rows) * H;
          constexpr int kWG = 256;
          const size_t gsz = static_cast<size_t>((tot + kWG - 1) / kWG) * kWG;
          q.submit([&](sycl::handler &h) {
            h.parallel_for(sycl::nd_range<1>(gsz, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
              const int64_t idx = static_cast<int64_t>(it.get_global_id(0));
              if (idx >= tot) return;
              const int t = static_cast<int>(idx / H);
              const int c = static_cast<int>(idx % H);
              dst[(static_cast<size_t>(t) * 4 + tap_idx) * H + c] = src[idx];
            });
          });
        }
      }

      int attn_streams = 1;
      if (looped) {
        k_attn_res(q, d_bank, 1, stack_stride, d_bank + stack_stride, nullptr,
                   msg_queries[i - cfg.core_start], 4, nullptr, nullptr, d_msg_f32,
                   rows, H, cfg.rms_eps, true);
        run_blend(i, 0, 3, d_in_f32, lw.is_local, d_msg_f32, lw.attn_norm, lw.is_local, d_in_bf16, rows);
        attn_streams = 3;
      } else if (v == 0) {
        k_rmsnorm_bf16(q, d_stack, lw.attn_norm, d_in_bf16, rows, H, cfg.rms_eps);
        attn_streams = 1;
      } else {
        attn_streams = cur_in_streams;
      }

      const bf16 *x_q = d_in_bf16;
      const bf16 *x_k = (attn_streams == 3) ? (d_in_bf16 + stack_stride) : d_in_bf16;
      const bf16 *x_v = (attn_streams == 3) ? (d_in_bf16 + 2 * stack_stride) : d_in_bf16;

      mark(t_attn_proj, [&] {
        run_dense(x_q, lw.w_qg, d_qg_f, rows);
        run_dense(x_q, lw.wr, d_r_f, rows);
        k_bf16_gemm_f32(q, x_q, lw.sink_w, d_sink_f, rows, cfg.heads, H);
        run_dense(x_k, lw.wk, d_k_f, rows);
        run_dense(x_v, lw.wv, d_v_f, rows);
      });
      if (save_ver_sconv) {
        k_f32_to_bf16(q, d_k_f, vs.k_ver, static_cast<int64_t>(rows) * KVD);
        k_f32_to_bf16(q, d_v_f, vs.v_ver, static_cast<int64_t>(rows) * KVD);
      }

      const float *dk_ptr = nullptr;
      const float *dv_ptr = nullptr;
      if (!lw.is_local) {
        k_bf16_gemm_f32(q, x_k, lw.k_sconv_proj, d_dyn_k, rows, cfg.kv_heads * 4, H);
        k_bf16_gemm_f32(q, x_v, lw.v_sconv_proj, d_dyn_v, rows, cfg.kv_heads * 4, H);
        dk_ptr = d_dyn_k;
        dv_ptr = d_dyn_v;
      }

      mark(t_kv_sconv, [&] {
        k_attn_kv_sconv_norm(q, nullptr, nullptr, lw.k_sconv_w, lw.v_sconv_w, dk_ptr, dv_ptr,
                             vs.k_hist, vs.k_hist, vs.v_hist, vs.v_hist, d_k_norm, d_v_norm,
                             rows, cfg.kv_heads, cfg.head_dim, pos0, cfg.qk_l2_clip, cfg.rms_eps, true,
                             pos0_dev, d_k_f, d_v_f, KVD, 0, 0);
        k_kv_write(q, d_k_norm, d_v_norm, vs.k_q, vs.k_s, vs.v_q, vs.v_s,
                   rows, cfg.kv_heads, cfg.head_dim, pos0, vs.cap, vs.is_local, kv_mode, pos0_dev);
      });

      mark(t_qr, [&] {
        k_attn_qr_prologue(q, d_qg_f, d_r_f, lw.q_scale, lw.r_scale, lw.rel_proj,
                           d_q_ready, d_rel_logits, rows, cfg.heads, cfg.head_dim, cfg.d_rel, cfg.rel_extent,
                           pos0, cfg.qk_l2_clip, cfg.rel_l2_clip, cfg.rms_eps,
                           !lw.is_local, cfg.log_scaling_n_floor, cfg.log_scaling_alpha, pos0_dev, 2 * QD);
      });

      mark(t_attn, [&] {
        const int fsp = lw.is_local ? loc_sp : glob_sp;
        QsaPlan qplan{};
        const QsaPlan *qplan_ptr = nullptr;
        if (!lw.is_local && kvqsa) {
          const int gi = InklingKvQsa::global_index_of(i, pass_idx);
          if (gi >= 0) {
            if (rows > InklingKvQsa::kMaxDecodeRows || !pos0_dev) {
              kvqsa->prefill_keys(gi, slot, pos0, rows, x_k);
            } else {
              qplan = kvqsa->decode_plan(gi, slot, pos0_dev, rows, x_q, x_k, save_ver_sconv);
              qplan_ptr = &qplan;
            }
          }
        }
        k_inkling_attention(q, d_q_ready, d_rel_logits, d_qg_f, d_sink_f,
                            vs.k_q, vs.k_s, vs.v_q, vs.v_s, parent_dev,
                            d_attn_ctx, d_attn_split, max_splits,
                            rows, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.rel_extent,
                            pos0, vs.cap, vs.is_local, kv_mode, pos0_dev, 2 * QD, QD, fsp, qplan_ptr);
      });
      mark(t_wo_sconv, [&] {
        run_dense(d_attn_ctx, lw.wo, d_wo_f, rows);
      });
      if (save_ver_sconv) k_f32_to_bf16(q, d_wo_f, vs.attn_ver, static_cast<int64_t>(rows) * H);

      const bool first = (i % cfg.attn_res_block == 0);
      k_sconv_static(q, nullptr, lw.attn_sconv_w, vs.attn_hist, vs.attn_hist, nullptr, nullptr,
                     d_attn_out, rows, H, pos0, true, pos0_dev, d_wo_f);
      const bf16 *partial = d_stack + static_cast<size_t>(num_blocks) * stack_stride;
      if (looped) {
        k_attn_res(q, d_stack, num_blocks + (first ? 1 : 0), stack_stride,
                   first ? nullptr : partial, d_attn_out, attn_res_mlp_q[i], 1,
                   nullptr, nullptr, d_mlp_in_f, rows, H, cfg.rms_eps, cfg.attn_res_norm_values);
        run_blend(i, 3, 1, d_mlp_in_f, false, d_msg_f32 + 3 * stack_stride, lw.mlp_norm, false, d_mlp_in_b, rows);
      } else {
        k_attn_res(q, d_stack, num_blocks + (first ? 1 : 0), stack_stride,
                   first ? nullptr : partial, d_attn_out, attn_res_mlp_q[i], 1,
                   lw.mlp_norm, d_mlp_in_b, nullptr, rows, H, cfg.rms_eps, cfg.attn_res_norm_values);
      }

      mark(t_router, [&] {
        run_dense(d_mlp_in_b, lw.router_w, d_router_f, rows);
        k_inkling_route(q, d_router_f, lw.router_b, d_topk_ids, d_topk_w, rows, cfg.n_experts, cfg.topk, cfg.route_scale);
      });
      if (lw.moe_fmt == MoeFmt::nvfp4) {
        mark(t_moe4, [&] {
          k_moe_nvfp4_forward(q, d_mlp_in_b, d_topk_ids, d_topk_w,
                              lw.w13_w, lw.w13_s, lw.w13_amax, lw.w13_denom,
                              lw.w2_w, lw.w2_s, lw.w2_amax, lw.w2_denom,
                              d_moe_act, d_moe_out, &moe_sc, rows, H, cfg.intermediate, cfg.topk,
                              cfg.gate_softcap, cfg.up_softcap, stream_l2);
        });
      } else if (lw.moe_fmt == MoeFmt::mxfp8) {
        mark(t_moe8, [&] {
          k_moe_mxfp8_forward(q, d_mlp_in_b, d_topk_ids, d_topk_w,
                              lw.w13_w, lw.w13_s, lw.w2_w, lw.w2_s,
                              d_moe_act, d_moe_out, &moe_sc, rows, H, cfg.intermediate, cfg.topk,
                              cfg.gate_softcap, cfg.up_softcap, stream_l2);
        });
      } else {
        mark(t_moe4, [&] {
          k_moe_iq_forward(q, lw.moe_fmt, d_mlp_in_b, d_topk_ids, d_topk_w,
                           lw.w13_w, lw.w2_w, d_iq3s_grid, d_iq2s_grid,
                           d_moe_act, d_moe_out, &moe_sc, rows, H, cfg.intermediate, cfg.topk,
                           cfg.gate_softcap, cfg.up_softcap, stream_l2);
        });
      }
      if (save_ver_sconv) q.memcpy(vs.mlp_ver, d_moe_out, static_cast<size_t>(rows) * H * sizeof(bf16));

      const bf16 *res = first ? nullptr : partial;
      if (first) num_blocks += 1;
      bf16 *dst_blk = d_stack + static_cast<size_t>(num_blocks) * stack_stride;
      k_sconv_static(q, d_moe_out, lw.mlp_sconv_w, vs.mlp_hist, vs.mlp_hist, res, d_attn_out,
                     dst_blk, rows, H, pos0, true, pos0_dev, nullptr);

      if (v + 1 == static_cast<int>(visits.size())) {
        k_attn_res(q, d_stack, num_blocks, stack_stride, dst_blk, nullptr,
                   attn_res_out_q, 1, final_norm, d_final_h, nullptr,
                   rows, H, cfg.rms_eps, cfg.attn_res_norm_values);
        if (capture_taps) {
          const bf16 *src = d_final_h;
          bf16 *dst = d_taps;
          const int64_t tot = static_cast<int64_t>(rows) * H;
          constexpr int kWG = 256;
          const size_t gsz = static_cast<size_t>((tot + kWG - 1) / kWG) * kWG;
          q.submit([&](sycl::handler &h) {
            h.parallel_for(sycl::nd_range<1>(gsz, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
              const int64_t idx = static_cast<int64_t>(it.get_global_id(0));
              if (idx >= tot) return;
              const int t = static_cast<int>(idx / H);
              const int c = static_cast<int>(idx % H);
              dst[(static_cast<size_t>(t) * 4 + 3) * H + c] = src[idx];
            });
          });
        }
      } else {
        if (phase == 1 && v + 1 == coda_visit_idx) break;
        if (phase == 0 && graft_on && graft && v + 1 == coda_visit_idx) {
          if (rows <= graft->max_rows()) {
            graft->upload_staged(0, q, rows);
            graft->apply_layer1_device(0, q, dst_blk, rows);
          } else {
            bf16 *h_dev = dst_blk;
            graft->apply_prefill_tiled(std::span<bf16 *const>(&h_dev, 1), rows);
          }
        }
        const int next_i = visits[v + 1].layer;
        const int next_pass = visits[v + 1].pass;
        if (next_i == cfg.core_start && next_pass > 0) continue;
        const int nq = layers[next_i].is_local ? 1 : 3;
        cur_in_streams = nq;
        if (next_pass > 0) {
          k_attn_res(q, d_stack, num_blocks, stack_stride, dst_blk, nullptr,
                     attn_res_attn_q[next_i - 1], nq, nullptr, nullptr, d_in_f32,
                     rows, H, cfg.rms_eps, cfg.attn_res_norm_values);
        } else {
          k_attn_res(q, d_stack, num_blocks, stack_stride, dst_blk, nullptr,
                     attn_res_attn_q[next_i - 1], nq, layers[next_i].attn_norm, d_in_bf16, nullptr,
                     rows, H, cfg.rms_eps, cfg.attn_res_norm_values);
        }
      }
    }

    if (phase == 1) return;

    if (capture_taps) {
      q.memcpy(d_last_taps + static_cast<size_t>(slot) * 4 * H, d_taps + static_cast<size_t>(rows - 1) * 4 * H,
               static_cast<size_t>(4 * H) * sizeof(bf16));
    }

    if (compute_logits_rows > 0 && logits_dst != nullptr) {
      mark(t_lm, [&] {
        const int start_row = rows - compute_logits_rows;
        run_dense(d_final_h + static_cast<size_t>(start_row) * H, lm_head, logits_dst, compute_logits_rows);
        k_softcap_logits(q, logits_dst, compute_logits_rows, cfg.vocab, cfg.unpadded_vocab, cfg.final_logit_softcap);
      });
    }
    if (do_prof) {
      if (rows >= 128) ++prof_printed_pf; else ++prof_printed_dec;
      const double sum = t_embed + t_attn_res + t_blend + t_attn_proj + t_kv_sconv + t_qr + t_attn + t_wo_sconv + t_router + t_moe4 + t_moe8 + t_lm;
      std::fprintf(stderr,
                   "STAGE_PROF[rows=%d pos0=%d]: sum=%.2fms | proj=%.2f kv_sc=%.2f qr=%.2f attn=%.2f wo=%.2f rtr=%.2f moe_nvfp4(40)=%.2f moe_mxfp8(8)=%.2f lm=%.2f emb=%.2f\n",
                   rows, pos0, sum, t_attn_proj, t_kv_sconv, t_qr, t_attn, t_wo_sconv, t_router, t_moe4, t_moe8, t_lm, t_embed);
    }
  }

  void forward_slot(int slot, const int32_t *host_tokens, int rows, int pos0,
                    const int32_t *parent_dev, bool save_ver_sconv, bool capture_taps,
                    float *logits_dst, int compute_logits_rows) {
    h_ids.assign(host_tokens, host_tokens + rows);
    q.memcpy(d_ids, h_ids.data(), static_cast<size_t>(rows) * sizeof(int32_t));

    const int loc_sp = bucket_splits(std::min(pos0 + rows, cfg.sliding_window), true, max_splits, rows, cfg.heads);
    const int eff_glob_len = (kvqsa && rows <= InklingKvQsa::kMaxDecodeRows && pos0 >= kvqsa->min_sparse_pos())
                                 ? std::min(pos0 + rows, kvqsa->top_k_blocks() * 4 + rows + 4)
                                 : (pos0 + rows);
    const int glob_sp = bucket_splits(eff_glob_len, false, max_splits, rows, cfg.heads);
    const bool graft_on = (graft != nullptr && graft->alpha() != 0.0f);

    if (graphs_on && rows <= max_rows_cap && (logits_dst == nullptr || logits_dst == d_logits)) {
      q.fill<int32_t>(d_pos0, pos0, 1);
      const GKey key{slot, rows, save_ver_sconv ? 1 : 0, capture_taps ? 1 : 0,
                     compute_logits_rows, parent_dev ? 1 : 0, loc_sp, glob_sp};
      if (!graft_on) {
        auto it = graphs.find(key);
        if (it == graphs.end()) {
          namespace sx = sycl::ext::oneapi::experimental;
          try {
            if (graphs.size() >= 64) { q.wait(); graphs.clear(); }
            sx::command_graph<sx::graph_state::modifiable> g(ctx, dev);
            g.begin_recording(q);
            forward_slot_body(slot, rows, pos0, d_pos0, parent_dev, save_ver_sconv, capture_taps,
                              logits_dst, compute_logits_rows, loc_sp, glob_sp, 0, false);
            g.end_recording(q);
            auto [ins, _] = graphs.emplace(key, g.finalize());
            it = ins;
          } catch (...) {
            graphs_on = false;
          }
        }
        if (graphs_on && it != graphs.end()) {
          q.ext_oneapi_graph(it->second);
          return;
        }
      } else if (rows <= graft->max_rows()) {
        auto it = graft_graphs.find(key);
        if (it == graft_graphs.end()) {
          namespace sx = sycl::ext::oneapi::experimental;
          try {
            if (graft_graphs.size() >= 64) { q.wait(); graft_graphs.clear(); }
            q.wait();
            sx::command_graph<sx::graph_state::modifiable> g1(ctx, dev);
            g1.begin_recording(q);
            forward_slot_body(slot, rows, pos0, d_pos0, parent_dev, save_ver_sconv, capture_taps,
                              logits_dst, compute_logits_rows, loc_sp, glob_sp, 1, true);
            g1.end_recording(q);
            auto e1 = g1.finalize();
            sx::command_graph<sx::graph_state::modifiable> g2(ctx, dev);
            g2.begin_recording(q);
            forward_slot_body(slot, rows, pos0, d_pos0, parent_dev, save_ver_sconv, capture_taps,
                              logits_dst, compute_logits_rows, loc_sp, glob_sp, 2, true);
            g2.end_recording(q);
            auto e2 = g2.finalize();
            it = graft_graphs.emplace(key, GraftPair{std::move(e1), std::move(e2)}).first;
          } catch (...) {
            graphs_on = false;
          }
        }
        if (graphs_on && it != graft_graphs.end()) {
          q.ext_oneapi_graph(it->second.pre_l18);
          graft->upload_staged(0, q, rows);
          q.ext_oneapi_graph(it->second.post_l18);
          return;
        }
      }
    }
    const int32_t *eager_pos_d = nullptr;
    if (kvqsa && rows <= InklingKvQsa::kMaxDecodeRows && compute_logits_rows > 0) {
      q.fill<int32_t>(d_pos0, pos0, 1);
      eager_pos_d = d_pos0;
    }
    forward_slot_body(slot, rows, pos0, eager_pos_d, parent_dev, save_ver_sconv, capture_taps,
                      logits_dst, compute_logits_rows, loc_sp, glob_sp, 0, graft_on);
  }

  void forward_multi_slot_body(const std::vector<int> &slots_v, bool capture_taps, int loc_sp, int glob_sp,
                               int phase = 0, bool graft_on = false) {
    const int N = static_cast<int>(slots_v.size());
    const int H = cfg.hidden;
    const int QD = cfg.heads * cfg.head_dim;
    const int KVD = cfg.kv_heads * cfg.head_dim;
    const int stack_stride = N * H;

    int num_blocks = 0;
    int prelude_blocks = 0;
    bool have_prelude_dests = false;
    int cur_in_streams = 1;
    int v_begin = 0;
    const int v_end = (phase == 1) ? coda_visit_idx : static_cast<int>(visits.size());

    if (phase != 2) {
      k_embed_q8_norm(q, d_ids, emb_q8, embed_norm, d_stack, N, H, cfg.rms_eps);
    } else {
      v_begin = coda_visit_idx;
      num_blocks = coda_num_blocks;
      bf16 *h18 = d_stack + static_cast<size_t>(num_blocks) * stack_stride;
      if (graft_on && graft) graft->apply_layer1_device(0, q, h18, N);
      const int next_i = visits[coda_visit_idx].layer;
      const int nq = layers[next_i].is_local ? 1 : 3;
      cur_in_streams = nq;
      k_attn_res(q, d_stack, num_blocks, stack_stride, h18, nullptr,
                 attn_res_attn_q[next_i - 1], nq, layers[next_i].attn_norm, d_in_bf16, nullptr,
                 N, H, cfg.rms_eps, cfg.attn_res_norm_values);
    }

    for (int v = v_begin; v < v_end; ++v) {
      const int i = visits[v].layer;
      const int pass_idx = visits[v].pass;
      const bool looped = (pass_idx > 0);
      const auto &lw = layers[i];

      if (i == cfg.core_start && !looped) {
        prelude_blocks = num_blocks;
        q.memcpy(d_prelude_partial, d_stack + static_cast<size_t>(num_blocks) * stack_stride,
                 static_cast<size_t>(stack_stride) * sizeof(bf16));
      } else if (i == cfg.core_start && looped) {
        q.memcpy(d_bank, d_stack + static_cast<size_t>(prelude_blocks + 1) * stack_stride,
                 static_cast<size_t>(2 * stack_stride) * sizeof(bf16));
        num_blocks = prelude_blocks;
        q.memcpy(d_stack + static_cast<size_t>(num_blocks) * stack_stride, d_prelude_partial,
                 static_cast<size_t>(stack_stride) * sizeof(bf16));
        if (!have_prelude_dests) {
          k_attn_res(q, d_stack, num_blocks, stack_stride, d_prelude_partial, nullptr,
                     attn_res_attn_q[i - 1], 1, nullptr, nullptr, d_prelude_dests,
                     N, H, cfg.rms_eps, cfg.attn_res_norm_values);
          have_prelude_dests = true;
        }
        q.memcpy(d_in_f32, d_prelude_dests, static_cast<size_t>(stack_stride) * sizeof(float));
        cur_in_streams = 1;
      }

      if (capture_taps) {
        int tap_idx = -1;
        if (v == 5) tap_idx = 0;
        else if (v == 23) tap_idx = 1;
        else if (v == 41) tap_idx = 2;
        if (tap_idx >= 0) {
          const bf16 *src = d_stack + static_cast<size_t>(num_blocks) * stack_stride;
          for (int b = 0; b < N; ++b) {
            q.memcpy(d_last_taps + (static_cast<size_t>(slots_v[b]) * 4 + tap_idx) * H,
                     src + static_cast<size_t>(b) * H, static_cast<size_t>(H) * sizeof(bf16));
          }
        }
      }

      int attn_streams = 1;
      if (looped) {
        k_attn_res(q, d_bank, 1, stack_stride, d_bank + stack_stride, nullptr,
                   msg_queries[i - cfg.core_start], 4, nullptr, nullptr, d_msg_f32,
                   N, H, cfg.rms_eps, true);
        run_blend(i, 0, 3, d_in_f32, lw.is_local, d_msg_f32, lw.attn_norm, lw.is_local, d_in_bf16, N);
        attn_streams = 3;
      } else if (v == 0) {
        k_rmsnorm_bf16(q, d_stack, lw.attn_norm, d_in_bf16, N, H, cfg.rms_eps);
        attn_streams = 1;
      } else {
        attn_streams = cur_in_streams;
      }

      const bf16 *x_q = d_in_bf16;
      const bf16 *x_k = (attn_streams == 3) ? (d_in_bf16 + stack_stride) : d_in_bf16;
      const bf16 *x_v = (attn_streams == 3) ? (d_in_bf16 + 2 * stack_stride) : d_in_bf16;

      run_dense(x_q, lw.w_qg, d_qg_f, N);
      run_dense(x_q, lw.wr, d_r_f, N);
      k_bf16_gemm_f32(q, x_q, lw.sink_w, d_sink_f, N, cfg.heads, H);
      run_dense(x_k, lw.wk, d_k_f, N);
      run_dense(x_v, lw.wv, d_v_f, N);
      if (!lw.is_local) {
        k_bf16_gemm_f32(q, x_k, lw.k_sconv_proj, d_dyn_k, N, cfg.kv_heads * 4, H);
        k_bf16_gemm_f32(q, x_v, lw.v_sconv_proj, d_dyn_v, N, cfg.kv_heads * 4, H);
      }

      const int fsp = lw.is_local ? loc_sp : glob_sp;
      for (int b = 0; b < N; ++b) {
        auto &ss = slot_st[slots_v[b]];
        auto &vs = ss.vs[v];
        const int32_t *p_dev = d_slot_pos + b;
        const float *dk = lw.is_local ? nullptr : (d_dyn_k + static_cast<size_t>(b) * cfg.kv_heads * 4);
        const float *dv = lw.is_local ? nullptr : (d_dyn_v + static_cast<size_t>(b) * cfg.kv_heads * 4);
        k_attn_kv_sconv_norm(q, nullptr, nullptr, lw.k_sconv_w, lw.v_sconv_w, dk, dv,
                             vs.k_hist, vs.k_hist, vs.v_hist, vs.v_hist,
                             d_k_norm + static_cast<size_t>(b) * KVD, d_v_norm + static_cast<size_t>(b) * KVD,
                             1, cfg.kv_heads, cfg.head_dim, 0, cfg.qk_l2_clip, cfg.rms_eps, true,
                             p_dev, d_k_f + static_cast<size_t>(b) * KVD, d_v_f + static_cast<size_t>(b) * KVD, KVD, 0, 0);
        k_kv_write(q, d_k_norm + static_cast<size_t>(b) * KVD, d_v_norm + static_cast<size_t>(b) * KVD,
                   vs.k_q, vs.k_s, vs.v_q, vs.v_s, 1, cfg.kv_heads, cfg.head_dim, 0, vs.cap, vs.is_local, kv_mode, p_dev);
        k_attn_qr_prologue(q, d_qg_f + static_cast<size_t>(b) * (2 * QD), d_r_f + static_cast<size_t>(b) * (cfg.heads * cfg.d_rel),
                           lw.q_scale, lw.r_scale, lw.rel_proj,
                           d_q_ready + static_cast<size_t>(b) * QD, d_rel_logits + static_cast<size_t>(b) * cfg.heads * cfg.rel_extent,
                           1, cfg.heads, cfg.head_dim, cfg.d_rel, cfg.rel_extent,
                           0, cfg.qk_l2_clip, cfg.rel_l2_clip, cfg.rms_eps,
                           !lw.is_local, cfg.log_scaling_n_floor, cfg.log_scaling_alpha, p_dev, 2 * QD);
        QsaPlan qplan{};
        const QsaPlan *qplan_ptr = nullptr;
        if (!lw.is_local && kvqsa) {
          const int gi = InklingKvQsa::global_index_of(i, pass_idx);
          if (gi >= 0) {
            qplan = kvqsa->decode_plan(gi, slots_v[b], p_dev, 1,
                                       x_q + static_cast<size_t>(b) * H,
                                       x_k + static_cast<size_t>(b) * H, false);
            qplan_ptr = &qplan;
          }
        }
        k_inkling_attention(q, d_q_ready + static_cast<size_t>(b) * QD,
                            d_rel_logits + static_cast<size_t>(b) * cfg.heads * cfg.rel_extent,
                            d_qg_f + static_cast<size_t>(b) * (2 * QD), d_sink_f + static_cast<size_t>(b) * cfg.heads,
                            vs.k_q, vs.k_s, vs.v_q, vs.v_s, nullptr,
                            d_attn_ctx + static_cast<size_t>(b) * QD, d_attn_split, max_splits,
                            1, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.rel_extent,
                            0, vs.cap, vs.is_local, kv_mode, p_dev, 2 * QD, QD, fsp, qplan_ptr);
      }

      run_dense(d_attn_ctx, lw.wo, d_wo_f, N);
      const bool first = (i % cfg.attn_res_block == 0);
      for (int b = 0; b < N; ++b) {
        auto &ss = slot_st[slots_v[b]];
        auto &vs = ss.vs[v];
        k_sconv_static(q, nullptr, lw.attn_sconv_w, vs.attn_hist, vs.attn_hist, nullptr, nullptr,
                       d_attn_out + static_cast<size_t>(b) * H, 1, H, 0, true, d_slot_pos + b,
                       d_wo_f + static_cast<size_t>(b) * H);
      }

      const bf16 *partial = d_stack + static_cast<size_t>(num_blocks) * stack_stride;
      if (looped) {
        k_attn_res(q, d_stack, num_blocks + (first ? 1 : 0), stack_stride,
                   first ? nullptr : partial, d_attn_out, attn_res_mlp_q[i], 1,
                   nullptr, nullptr, d_mlp_in_f, N, H, cfg.rms_eps, cfg.attn_res_norm_values);
        run_blend(i, 3, 1, d_mlp_in_f, false, d_msg_f32 + 3 * stack_stride, lw.mlp_norm, false, d_mlp_in_b, N);
      } else {
        k_attn_res(q, d_stack, num_blocks + (first ? 1 : 0), stack_stride,
                   first ? nullptr : partial, d_attn_out, attn_res_mlp_q[i], 1,
                   lw.mlp_norm, d_mlp_in_b, nullptr, N, H, cfg.rms_eps, cfg.attn_res_norm_values);
      }

      run_dense(d_mlp_in_b, lw.router_w, d_router_f, N);
      k_inkling_route(q, d_router_f, lw.router_b, d_topk_ids, d_topk_w, N, cfg.n_experts, cfg.topk, cfg.route_scale);
      if (lw.moe_fmt == MoeFmt::nvfp4) {
        k_moe_nvfp4_forward(q, d_mlp_in_b, d_topk_ids, d_topk_w,
                            lw.w13_w, lw.w13_s, lw.w13_amax, lw.w13_denom,
                            lw.w2_w, lw.w2_s, lw.w2_amax, lw.w2_denom,
                            d_moe_act, d_moe_out, &moe_sc, N, H, cfg.intermediate, cfg.topk,
                            cfg.gate_softcap, cfg.up_softcap, stream_l2);
      } else if (lw.moe_fmt == MoeFmt::mxfp8) {
        k_moe_mxfp8_forward(q, d_mlp_in_b, d_topk_ids, d_topk_w,
                            lw.w13_w, lw.w13_s, lw.w2_w, lw.w2_s,
                            d_moe_act, d_moe_out, &moe_sc, N, H, cfg.intermediate, cfg.topk,
                            cfg.gate_softcap, cfg.up_softcap, stream_l2);
      } else {
        k_moe_iq_forward(q, lw.moe_fmt, d_mlp_in_b, d_topk_ids, d_topk_w,
                         lw.w13_w, lw.w2_w, d_iq3s_grid, d_iq2s_grid,
                         d_moe_act, d_moe_out, &moe_sc, N, H, cfg.intermediate, cfg.topk,
                         cfg.gate_softcap, cfg.up_softcap, stream_l2);
      }

      const bf16 *res = first ? nullptr : partial;
      if (first) num_blocks += 1;
      bf16 *dst_blk = d_stack + static_cast<size_t>(num_blocks) * stack_stride;
      for (int b = 0; b < N; ++b) {
        auto &ss = slot_st[slots_v[b]];
        auto &vs = ss.vs[v];
        const bf16 *rb = res ? (res + static_cast<size_t>(b) * H) : nullptr;
        k_sconv_static(q, d_moe_out + static_cast<size_t>(b) * H, lw.mlp_sconv_w, vs.mlp_hist, vs.mlp_hist,
                       rb, d_attn_out + static_cast<size_t>(b) * H, dst_blk + static_cast<size_t>(b) * H,
                       1, H, 0, true, d_slot_pos + b);
      }

      if (v + 1 == static_cast<int>(visits.size())) {
        k_attn_res(q, d_stack, num_blocks, stack_stride, dst_blk, nullptr,
                   attn_res_out_q, 1, final_norm, d_final_h, nullptr,
                   N, H, cfg.rms_eps, cfg.attn_res_norm_values);
        if (capture_taps) {
          for (int b = 0; b < N; ++b) {
            q.memcpy(d_last_taps + (static_cast<size_t>(slots_v[b]) * 4 + 3) * H,
                     d_final_h + static_cast<size_t>(b) * H, static_cast<size_t>(H) * sizeof(bf16));
          }
        }
      } else {
        if (phase == 1 && v + 1 == coda_visit_idx) break;
        if (phase == 0 && graft_on && graft && v + 1 == coda_visit_idx) {
          if (N <= graft->max_rows()) {
            graft->upload_staged(0, q, N);
            graft->apply_layer1_device(0, q, dst_blk, N);
          } else {
            bf16 *h_dev = dst_blk;
            graft->apply_prefill_tiled(std::span<bf16 *const>(&h_dev, 1), N);
          }
        }
        const int next_i = visits[v + 1].layer;
        const int next_pass = visits[v + 1].pass;
        if (next_i == cfg.core_start && next_pass > 0) continue;
        const int nq = layers[next_i].is_local ? 1 : 3;
        cur_in_streams = nq;
        if (next_pass > 0) {
          k_attn_res(q, d_stack, num_blocks, stack_stride, dst_blk, nullptr,
                     attn_res_attn_q[next_i - 1], nq, nullptr, nullptr, d_in_f32,
                     N, H, cfg.rms_eps, cfg.attn_res_norm_values);
        } else {
          k_attn_res(q, d_stack, num_blocks, stack_stride, dst_blk, nullptr,
                     attn_res_attn_q[next_i - 1], nq, layers[next_i].attn_norm, d_in_bf16, nullptr,
                     N, H, cfg.rms_eps, cfg.attn_res_norm_values);
        }
      }
    }

    if (phase == 1) return;

    run_dense(d_final_h, lm_head, d_logits, N);
    k_softcap_logits(q, d_logits, N, cfg.vocab, cfg.unpadded_vocab, cfg.final_logit_softcap);
  }

  void forward_multi_slot(const std::vector<int> &slots_v, const int32_t *host_tokens, bool capture_taps) {
    const int N = static_cast<int>(slots_v.size());
    h_ids.assign(host_tokens, host_tokens + N);
    h_slot_pos.resize(static_cast<size_t>(N));
    int max_pos = 0;
    for (int b = 0; b < N; ++b) {
      h_slot_pos[b] = slot_st[slots_v[b]].pos;
      max_pos = std::max(max_pos, h_slot_pos[b]);
    }
    q.memcpy(d_ids, h_ids.data(), static_cast<size_t>(N) * sizeof(int32_t));
    q.memcpy(d_slot_pos, h_slot_pos.data(), static_cast<size_t>(N) * sizeof(int32_t));

    const int loc_sp = bucket_splits(std::min(max_pos + 1, cfg.sliding_window), true, max_splits, 1, cfg.heads);
    const int eff_glob_len = (kvqsa && max_pos >= kvqsa->min_sparse_pos())
                                 ? std::min(max_pos + 1, kvqsa->top_k_blocks() * 4 + 8)
                                 : (max_pos + 1);
    const int glob_sp = bucket_splits(eff_glob_len, false, max_splits, 1, cfg.heads);
    const bool graft_on = (graft != nullptr && graft->alpha() != 0.0f);
    if (graphs_on) {
      uint64_t key = 14695981039346656037ull;
      auto mix = [&](uint64_t x) { key ^= x; key *= 1099511628211ull; };
      mix(static_cast<uint64_t>(N));
      mix(static_cast<uint64_t>(loc_sp));
      mix(static_cast<uint64_t>(glob_sp));
      mix(static_cast<uint64_t>(capture_taps ? 1 : 0));
      for (int s : slots_v) mix(static_cast<uint64_t>(s + 1));
      if (!graft_on) {
        auto it = ms_graphs.find(key);
        if (it == ms_graphs.end()) {
          if (ms_graphs.size() >= 64) { q.wait(); ms_graphs.clear(); }
          try {
            namespace sycl_exp = sycl::ext::oneapi::experimental;
            sycl_exp::command_graph<sycl_exp::graph_state::modifiable> g(ctx, dev);
            q.wait();
            g.begin_recording(q);
            forward_multi_slot_body(slots_v, capture_taps, loc_sp, glob_sp, 0, false);
            g.end_recording(q);
            auto exec = g.finalize();
            it = ms_graphs.emplace(key, std::move(exec)).first;
          } catch (const std::exception &e) {
            std::fprintf(stderr, "inkling2: multi-slot SYCL graph capture failed (%s), falling back\n", e.what());
            graphs_on = false;
          }
        }
        if (graphs_on && it != ms_graphs.end()) {
          q.ext_oneapi_graph(it->second);
          return;
        }
      } else if (N <= graft->max_rows()) {
        auto it = ms_graft_graphs.find(key);
        if (it == ms_graft_graphs.end()) {
          if (ms_graft_graphs.size() >= 64) { q.wait(); ms_graft_graphs.clear(); }
          try {
            namespace sycl_exp = sycl::ext::oneapi::experimental;
            q.wait();
            sycl_exp::command_graph<sycl_exp::graph_state::modifiable> g1(ctx, dev);
            g1.begin_recording(q);
            forward_multi_slot_body(slots_v, capture_taps, loc_sp, glob_sp, 1, true);
            g1.end_recording(q);
            auto e1 = g1.finalize();
            sycl_exp::command_graph<sycl_exp::graph_state::modifiable> g2(ctx, dev);
            g2.begin_recording(q);
            forward_multi_slot_body(slots_v, capture_taps, loc_sp, glob_sp, 2, true);
            g2.end_recording(q);
            auto e2 = g2.finalize();
            it = ms_graft_graphs.emplace(key, GraftPair{std::move(e1), std::move(e2)}).first;
          } catch (const std::exception &e) {
            std::fprintf(stderr, "inkling2: multi-slot grafted SYCL graph capture failed (%s), falling back\n", e.what());
            graphs_on = false;
          }
        }
        if (graphs_on && it != ms_graft_graphs.end()) {
          q.ext_oneapi_graph(it->second.pre_l18);
          graft->upload_staged(0, q, N);
          q.ext_oneapi_graph(it->second.post_l18);
          return;
        }
      }
    }
    forward_multi_slot_body(slots_v, capture_taps, loc_sp, glob_sp, 0, graft_on);
  }

  void snapshot_sconv(int slot) {
    auto &ss = slot_st[slot];
    q.memcpy(ss.sconv_snap_slab, ss.sconv_hist_slab, ss.sconv_hist_elems * sizeof(bf16));
  }

  void commit_sconv_prefix(int slot, int n_keep, int pos0) {
    auto &ss = slot_st[slot];
    const int H = cfg.hidden;
    const int KVD = cfg.kv_heads * cfg.head_dim;
    const int mcap = max_rows_cap;
    const int row_elems = 2 * KVD + 2 * H;
    const size_t visit_hist = static_cast<size_t>(4) * row_elems;
    const size_t visit_ver = static_cast<size_t>(mcap) * row_elems;
    const int start = std::max(0, n_keep - 4);
    int map_t[4] = {-1, -1, -1, -1};
    for (int t = start; t < n_keep; ++t) map_t[(pos0 + t) & 3] = t;
    const int mt0 = map_t[0], mt1 = map_t[1], mt2 = map_t[2], mt3 = map_t[3];

    bf16 *hist_slab = ss.sconv_hist_slab;
    const bf16 *snap_slab = ss.sconv_snap_slab;
    const bf16 *ver_slab = ss.sconv_ver_slab;
    const size_t total = ss.sconv_hist_elems;
    constexpr int kWG = 256;
    const size_t gsz = ((total + kWG - 1) / kWG) * kWG;
    q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(gsz, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        const size_t v = idx / visit_hist;
        const size_t rem = idx % visit_hist;
        int ring = 0;
        int col = 0;
        size_t ver_off = 0;
        const size_t b0 = static_cast<size_t>(4 * KVD);
        const size_t b1 = static_cast<size_t>(8 * KVD);
        const size_t b2 = b1 + static_cast<size_t>(4 * H);
        if (rem < b0) {
          ring = static_cast<int>(rem / KVD);
          col = static_cast<int>(rem % KVD);
          ver_off = 0;
        } else if (rem < b1) {
          const size_t r1 = rem - b0;
          ring = static_cast<int>(r1 / KVD);
          col = static_cast<int>(r1 % KVD);
          ver_off = static_cast<size_t>(mcap) * KVD;
        } else if (rem < b2) {
          const size_t r2 = rem - b1;
          ring = static_cast<int>(r2 / H);
          col = static_cast<int>(r2 % H);
          ver_off = static_cast<size_t>(mcap) * (2 * KVD);
        } else {
          const size_t r3 = rem - b2;
          ring = static_cast<int>(r3 / H);
          col = static_cast<int>(r3 % H);
          ver_off = static_cast<size_t>(mcap) * (2 * KVD + H);
        }
        const int t = (ring == 0) ? mt0 : (ring == 1) ? mt1 : (ring == 2) ? mt2 : mt3;
        if (t >= 0) {
          const size_t stride_c = (rem < b1) ? static_cast<size_t>(KVD) : static_cast<size_t>(H);
          hist_slab[idx] = ver_slab[v * visit_ver + ver_off + static_cast<size_t>(t) * stride_c + col];
        } else {
          hist_slab[idx] = snap_slab[idx];
        }
      });
    });
  }

  // Save or restore local KV ring slots [pos0 + t_beg .. pos0 + t_end) mod cap for draft-touched local visits [li_beg .. li_end).
  void local_kv_ring_xfer(int slot, int pos0, int t_beg, int t_end, int li_beg, int li_end, bool to_snap) {
    if (t_end <= t_beg || li_end <= li_beg) return;
    auto &ss = slot_st[slot];
    const int n_vis = li_end - li_beg;
    const int n_tok = t_end - t_beg;
    const int cap = cfg.sliding_window;
    const int kvh = cfg.kv_heads;
    const int q_b = (kv_mode == KvMode::int4) ? 64 : 128;
    const int s_e = (kv_mode == KvMode::int4) ? 2 : 1;
    const int max_r = max_rows_cap;
    void *const *kq_ptrs = ss.ss_kq_ptrs;
    void *const *vq_ptrs = ss.ss_vq_ptrs;
    sycl::half *const *ks_ptrs = ss.ss_ks_ptrs;
    sycl::half *const *vs_ptrs = ss.ss_vs_ptrs;
    uint8_t *kq_snap = ss.ss_kq_snap;
    uint8_t *vq_snap = ss.ss_vq_snap;
    sycl::half *ks_snap = ss.ss_ks_snap;
    sycl::half *vs_snap = ss.ss_vs_snap;
    const int total_pairs = n_vis * n_tok * kvh;
    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(total_pairs) * 32, 32),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
          const int wg = static_cast<int>(it.get_group(0));
          const int lane = static_cast<int>(it.get_local_id(0));
          const int kh = wg % kvh;
          const int rem = wg / kvh;
          const int ti = rem % n_tok;
          const int vi = rem / n_tok;
          const int li = li_beg + vi;
          const int t = t_beg + ti;
          const int ring_pos = (pos0 + t) % cap;
          const size_t ring_h = static_cast<size_t>(ring_pos) * kvh + kh;
          const size_t snap_h = (static_cast<size_t>(li) * max_r + t) * kvh + kh;
          uint8_t *rkq = static_cast<uint8_t *>(kq_ptrs[li]) + ring_h * q_b;
          uint8_t *rvq = static_cast<uint8_t *>(vq_ptrs[li]) + ring_h * q_b;
          uint8_t *skq = kq_snap + snap_h * q_b;
          uint8_t *svq = vq_snap + snap_h * q_b;
          const int iters = q_b / 32;  // 2 for int4, 4 for int8
          if (to_snap) {
            for (int c = 0; c < iters; ++c) {
              skq[lane + c * 32] = rkq[lane + c * 32];
              svq[lane + c * 32] = rvq[lane + c * 32];
            }
            if (lane < s_e) {
              ks_snap[snap_h * s_e + lane] = ks_ptrs[li][ring_h * s_e + lane];
              vs_snap[snap_h * s_e + lane] = vs_ptrs[li][ring_h * s_e + lane];
            }
          } else {
            for (int c = 0; c < iters; ++c) {
              rkq[lane + c * 32] = skq[lane + c * 32];
              rvq[lane + c * 32] = svq[lane + c * 32];
            }
            if (lane < s_e) {
              ks_ptrs[li][ring_h * s_e + lane] = ks_snap[snap_h * s_e + lane];
              vs_ptrs[li][ring_h * s_e + lane] = vs_snap[snap_h * s_e + lane];
            }
          }
        });
  }


  void abort_prelude_cache(int slot) {
    auto &ss = slot_st[slot];
    if (!ss.prelude_valid) return;
    restore_sconv_range(slot, 0, cfg.core_start);
    local_kv_ring_xfer(slot, ss.ss_snap_pos0, 0, static_cast<int>(ss.prelude_tokens.size()),
                       0, kPreludeLocalCount, /*to_snap=*/false);
    ss.prelude_valid = false;
    ss.prelude_tokens.clear();
  }
  void restore_sconv_range(int slot, int v_beg, int v_end) {
    auto &ss = slot_st[slot];
    const size_t visit_hist = static_cast<size_t>(4) * (2 * cfg.kv_heads * cfg.head_dim + 2 * cfg.hidden);
    const size_t off = static_cast<size_t>(v_beg) * visit_hist;
    const size_t cnt = static_cast<size_t>(v_end - v_beg) * visit_hist;
    q.memcpy(ss.sconv_hist_slab + off, ss.sconv_snap_slab + off, cnt * sizeof(bf16));
  }

  // Run 1-row frozen Prelude L0..5 (visits 0..5) and save d_stack[0..1] + sconv_ver row `pre_row`.
  void run_prelude_1row(int slot, int32_t token, int pos0, int pre_row, int loc_sp, int glob_sp) {
    const int H = cfg.hidden;
    const int QD = cfg.heads * cfg.head_dim;
    const int KVD = cfg.kv_heads * cfg.head_dim;
    auto &ss = slot_st[slot];
    q.fill<int32_t>(d_ids, token, 1);
    q.fill<int32_t>(d_pos0, pos0, 1);
    k_embed_q8_norm(q, d_ids, emb_q8, embed_norm, d_stack, 1, H, cfg.rms_eps);
    int num_blocks = 0;
    int cur_in_streams = 1;
    for (int v = 0; v < cfg.core_start; ++v) {
      const int i = visits[v].layer;
      const auto &lw = layers[i];
      auto &vs = ss.vs[v];
      int attn_streams = 1;
      if (v == 0) {
        k_rmsnorm_bf16(q, d_stack, lw.attn_norm, d_in_bf16, 1, H, cfg.rms_eps);
      } else {
        attn_streams = cur_in_streams;
      }
      const bf16 *x_q = d_in_bf16;
      const bf16 *x_k = (attn_streams == 3) ? (d_in_bf16 + H) : d_in_bf16;
      const bf16 *x_v = (attn_streams == 3) ? (d_in_bf16 + 2 * H) : d_in_bf16;
      run_dense(x_q, lw.w_qg, d_qg_f, 1);
      run_dense(x_q, lw.wr, d_r_f, 1);
      k_bf16_gemm_f32(q, x_q, lw.sink_w, d_sink_f, 1, cfg.heads, H);
      run_dense(x_k, lw.wk, d_k_f, 1);
      run_dense(x_v, lw.wv, d_v_f, 1);
      k_f32_to_bf16(q, d_k_f, vs.k_ver + static_cast<size_t>(pre_row) * KVD, KVD);
      k_f32_to_bf16(q, d_v_f, vs.v_ver + static_cast<size_t>(pre_row) * KVD, KVD);
      const float *dk_ptr = nullptr, *dv_ptr = nullptr;
      if (!lw.is_local) {
        k_bf16_gemm_f32(q, x_k, lw.k_sconv_proj, d_dyn_k, 1, cfg.kv_heads * 4, H);
        k_bf16_gemm_f32(q, x_v, lw.v_sconv_proj, d_dyn_v, 1, cfg.kv_heads * 4, H);
        dk_ptr = d_dyn_k; dv_ptr = d_dyn_v;
      }
      k_attn_kv_sconv_norm(q, nullptr, nullptr, lw.k_sconv_w, lw.v_sconv_w, dk_ptr, dv_ptr,
                           vs.k_hist, vs.k_hist, vs.v_hist, vs.v_hist, d_k_norm, d_v_norm,
                           1, cfg.kv_heads, cfg.head_dim, pos0, cfg.qk_l2_clip, cfg.rms_eps, true,
                           d_pos0, d_k_f, d_v_f, KVD, 0, 0);
      k_kv_write(q, d_k_norm, d_v_norm, vs.k_q, vs.k_s, vs.v_q, vs.v_s,
                 1, cfg.kv_heads, cfg.head_dim, pos0, vs.cap, vs.is_local, kv_mode, d_pos0);
      k_attn_qr_prologue(q, d_qg_f, d_r_f, lw.q_scale, lw.r_scale, lw.rel_proj,
                         d_q_ready, d_rel_logits, 1, cfg.heads, cfg.head_dim, cfg.d_rel, cfg.rel_extent,
                         pos0, cfg.qk_l2_clip, cfg.rel_l2_clip, cfg.rms_eps,
                         !lw.is_local, cfg.log_scaling_n_floor, cfg.log_scaling_alpha, d_pos0, 2 * QD);
      const int fsp = lw.is_local ? loc_sp : glob_sp;
      k_inkling_attention(q, d_q_ready, d_rel_logits, d_qg_f, d_sink_f,
                          vs.k_q, vs.k_s, vs.v_q, vs.v_s, nullptr,
                          d_attn_ctx, d_attn_split, max_splits,
                          1, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.rel_extent,
                          pos0, vs.cap, vs.is_local, kv_mode, d_pos0, 2 * QD, QD, fsp, nullptr);
      run_dense(d_attn_ctx, lw.wo, d_wo_f, 1);
      k_f32_to_bf16(q, d_wo_f, vs.attn_ver + static_cast<size_t>(pre_row) * H, H);
      const bool first = (i % cfg.attn_res_block == 0);
      k_sconv_static(q, nullptr, lw.attn_sconv_w, vs.attn_hist, vs.attn_hist, nullptr, nullptr,
                     d_attn_out, 1, H, pos0, true, d_pos0, d_wo_f);
      const bf16 *partial = d_stack + static_cast<size_t>(num_blocks) * H;
      k_attn_res(q, d_stack, num_blocks + (first ? 1 : 0), H,
                 first ? nullptr : partial, d_attn_out, attn_res_mlp_q[i], 1,
                 lw.mlp_norm, d_mlp_in_b, nullptr, 1, H, cfg.rms_eps, cfg.attn_res_norm_values);
      run_dense(d_mlp_in_b, lw.router_w, d_router_f, 1);
      k_inkling_route(q, d_router_f, lw.router_b, d_topk_ids, d_topk_w, 1, cfg.n_experts, cfg.topk, cfg.route_scale);
      if (lw.moe_fmt == MoeFmt::nvfp4) {
        k_moe_nvfp4_forward(q, d_mlp_in_b, d_topk_ids, d_topk_w, lw.w13_w, lw.w13_s, lw.w13_amax, lw.w13_denom,
                            lw.w2_w, lw.w2_s, lw.w2_amax, lw.w2_denom, d_moe_act, d_moe_out, &moe_sc,
                            1, H, cfg.intermediate, cfg.topk, cfg.gate_softcap, cfg.up_softcap, stream_l2);
      } else if (lw.moe_fmt == MoeFmt::mxfp8) {
        k_moe_mxfp8_forward(q, d_mlp_in_b, d_topk_ids, d_topk_w, lw.w13_w, lw.w13_s, lw.w2_w, lw.w2_s,
                            d_moe_act, d_moe_out, &moe_sc, 1, H, cfg.intermediate, cfg.topk,
                            cfg.gate_softcap, cfg.up_softcap, stream_l2);
      } else {
        k_moe_iq_forward(q, lw.moe_fmt, d_mlp_in_b, d_topk_ids, d_topk_w, lw.w13_w, lw.w2_w, d_iq3s_grid, d_iq2s_grid,
                         d_moe_act, d_moe_out, &moe_sc, 1, H, cfg.intermediate, cfg.topk,
                         cfg.gate_softcap, cfg.up_softcap, stream_l2);
      }
      q.memcpy(vs.mlp_ver + static_cast<size_t>(pre_row) * H, d_moe_out, static_cast<size_t>(H) * sizeof(bf16));
      const bf16 *res = first ? nullptr : partial;
      if (first) num_blocks += 1;
      bf16 *dst_blk = d_stack + static_cast<size_t>(num_blocks) * H;
      k_sconv_static(q, d_moe_out, lw.mlp_sconv_w, vs.mlp_hist, vs.mlp_hist, res, d_attn_out,
                     dst_blk, 1, H, pos0, true, d_pos0, nullptr);
      if (v + 1 < cfg.core_start) {
        const int next_i = visits[v + 1].layer;
        const int nq = layers[next_i].is_local ? 1 : 3;
        cur_in_streams = nq;
        k_attn_res(q, d_stack, num_blocks, H, dst_blk, nullptr,
                   attn_res_attn_q[next_i - 1], nq, layers[next_i].attn_norm, d_in_bf16, nullptr,
                   1, H, cfg.rms_eps, cfg.attn_res_norm_values);
      }
    }
    q.memcpy(d_pre_stack0 + static_cast<size_t>(pre_row) * H, d_stack, static_cast<size_t>(H) * sizeof(bf16));
    q.memcpy(d_pre_stack1 + static_cast<size_t>(pre_row) * H, d_stack + H, static_cast<size_t>(H) * sizeof(bf16));
  }

  // 1-Loop 24-visit draft step (rows=1, SYCL step-graph safe via d_pos0):
  //   v=0..5 (Prelude, base weights) -> v=6..17 (Core pass 0, with Q8 LoRA) -> v=42..47 (Coda, with Q8 LoRA) -> logits.
  void forward_1loop_draft_body(int slot, int loc_sp, int glob_sp) {
    const int H = cfg.hidden;
    const int QD = cfg.heads * cfg.head_dim;
    const int KVD = cfg.kv_heads * cfg.head_dim;
    auto &ss = slot_st[slot];
    k_embed_q8_norm(q, d_ids, emb_q8, embed_norm, d_stack, 1, H, cfg.rms_eps);
    int num_blocks = 0;
    int cur_in_streams = 1;
    // 24 visits: 0..17, then 42..47
    constexpr int kDraftVisits = 24;
    for (int dv = 0; dv < kDraftVisits; ++dv) {
      const int v = (dv < 18) ? dv : (coda_visit_idx + (dv - 18));
      const int i = visits[v].layer;
      const int pass_idx = visits[v].pass;
      const auto &lw = layers[i];
      auto &vs = ss.vs[v];
      const bool use_lora = selfspec_lora && selfspec_lora->has_layer(i);

      int attn_streams = 1;
      if (dv == 0) {
        k_rmsnorm_bf16(q, d_stack, lw.attn_norm, d_in_bf16, 1, H, cfg.rms_eps);
      } else {
        attn_streams = cur_in_streams;
      }
      const bf16 *x_q = d_in_bf16;
      const bf16 *x_k = (attn_streams == 3) ? (d_in_bf16 + H) : d_in_bf16;
      const bf16 *x_v = (attn_streams == 3) ? (d_in_bf16 + 2 * H) : d_in_bf16;

      run_dense(x_q, lw.w_qg, d_qg_f, 1);
      run_dense(x_q, lw.wr, d_r_f, 1);
      k_bf16_gemm_f32(q, x_q, lw.sink_w, d_sink_f, 1, cfg.heads, H);
      run_dense(x_k, lw.wk, d_k_f, 1);
      run_dense(x_v, lw.wv, d_v_f, 1);
      if (use_lora) {
        const auto &lm = selfspec_lora->layer(i);
        selfspec_lora->add_pair_f32(x_q, lm.wq_du, d_qg_f, 0, x_q, lm.gate_attn, d_qg_f, QD);
        selfspec_lora->add_pair_f32(x_k, lm.wk_dv, d_k_f, 0, x_v, lm.wv_dv, d_v_f, 0);
      }
      if (dv < cfg.core_start) {
        k_f32_to_bf16(q, d_k_f, d_ss_pre_k + static_cast<size_t>(dv) * KVD, KVD);
        k_f32_to_bf16(q, d_v_f, d_ss_pre_v + static_cast<size_t>(dv) * KVD, KVD);
      }
      const float *dk_ptr = nullptr, *dv_ptr = nullptr;
      if (!lw.is_local) {
        k_bf16_gemm_f32(q, x_k, lw.k_sconv_proj, d_dyn_k, 1, cfg.kv_heads * 4, H);
        k_bf16_gemm_f32(q, x_v, lw.v_sconv_proj, d_dyn_v, 1, cfg.kv_heads * 4, H);
        dk_ptr = d_dyn_k; dv_ptr = d_dyn_v;
      }
      k_attn_kv_sconv_norm(q, nullptr, nullptr, lw.k_sconv_w, lw.v_sconv_w, dk_ptr, dv_ptr,
                           vs.k_hist, vs.k_hist, vs.v_hist, vs.v_hist, d_k_norm, d_v_norm,
                           1, cfg.kv_heads, cfg.head_dim, 0, cfg.qk_l2_clip, cfg.rms_eps, true,
                           d_pos0, d_k_f, d_v_f, KVD, 0, 0);
      k_kv_write(q, d_k_norm, d_v_norm, vs.k_q, vs.k_s, vs.v_q, vs.v_s,
                 1, cfg.kv_heads, cfg.head_dim, 0, vs.cap, vs.is_local, kv_mode, d_pos0);
      k_attn_qr_prologue(q, d_qg_f, d_r_f, lw.q_scale, lw.r_scale, lw.rel_proj,
                         d_q_ready, d_rel_logits, 1, cfg.heads, cfg.head_dim, cfg.d_rel, cfg.rel_extent,
                         0, cfg.qk_l2_clip, cfg.rel_l2_clip, cfg.rms_eps,
                         !lw.is_local, cfg.log_scaling_n_floor, cfg.log_scaling_alpha, d_pos0, 2 * QD);
      const int fsp = lw.is_local ? loc_sp : glob_sp;
      QsaPlan qplan{};
      const QsaPlan *qplan_ptr = nullptr;
      if (!lw.is_local && kvqsa) {
        const int gi = InklingKvQsa::global_index_of(i, pass_idx);
        if (gi >= 0) {
          qplan = kvqsa->decode_plan(gi, slot, d_pos0, 1, x_q, x_k, /*is_speculative=*/true);
          qplan_ptr = &qplan;
        }
      }
      k_inkling_attention(q, d_q_ready, d_rel_logits, d_qg_f, d_sink_f,
                          vs.k_q, vs.k_s, vs.v_q, vs.v_s, nullptr,
                          d_attn_ctx, d_attn_split, max_splits,
                          1, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.rel_extent,
                          0, vs.cap, vs.is_local, kv_mode, d_pos0, 2 * QD, QD, fsp, qplan_ptr);
      run_dense(d_attn_ctx, lw.wo, d_wo_f, 1);
      if (use_lora) selfspec_lora->add_f32(d_attn_ctx, selfspec_lora->layer(i).wo_ud, d_wo_f, 0);
      if (dv < cfg.core_start) k_f32_to_bf16(q, d_wo_f, d_ss_pre_attn + static_cast<size_t>(dv) * H, H);

      const bool first = (i % cfg.attn_res_block == 0);
      k_sconv_static(q, nullptr, lw.attn_sconv_w, vs.attn_hist, vs.attn_hist, nullptr, nullptr,
                     d_attn_out, 1, H, 0, true, d_pos0, d_wo_f);
      const bf16 *partial = d_stack + static_cast<size_t>(num_blocks) * H;
      k_attn_res(q, d_stack, num_blocks + (first ? 1 : 0), H,
                 first ? nullptr : partial, d_attn_out, attn_res_mlp_q[i], 1,
                 lw.mlp_norm, d_mlp_in_b, nullptr, 1, H, cfg.rms_eps, cfg.attn_res_norm_values);

      run_dense(d_mlp_in_b, lw.router_w, d_router_f, 1);
      if (use_lora) selfspec_lora->add_f32(d_mlp_in_b, selfspec_lora->layer(i).mlp_gate, d_router_f, 0);
      k_inkling_route(q, d_router_f, lw.router_b, d_topk_ids, d_topk_w, 1, cfg.n_experts, cfg.topk, cfg.route_scale);
      if (lw.moe_fmt == MoeFmt::nvfp4) {
        k_moe_nvfp4_forward(q, d_mlp_in_b, d_topk_ids, d_topk_w, lw.w13_w, lw.w13_s, lw.w13_amax, lw.w13_denom,
                            lw.w2_w, lw.w2_s, lw.w2_amax, lw.w2_denom, d_moe_act, d_moe_out, &moe_sc,
                            1, H, cfg.intermediate, cfg.topk, cfg.gate_softcap, cfg.up_softcap, stream_l2);
      } else if (lw.moe_fmt == MoeFmt::mxfp8) {
        k_moe_mxfp8_forward(q, d_mlp_in_b, d_topk_ids, d_topk_w, lw.w13_w, lw.w13_s, lw.w2_w, lw.w2_s,
                            d_moe_act, d_moe_out, &moe_sc, 1, H, cfg.intermediate, cfg.topk,
                            cfg.gate_softcap, cfg.up_softcap, stream_l2);
      } else {
        k_moe_iq_forward(q, lw.moe_fmt, d_mlp_in_b, d_topk_ids, d_topk_w, lw.w13_w, lw.w2_w, d_iq3s_grid, d_iq2s_grid,
                         d_moe_act, d_moe_out, &moe_sc, 1, H, cfg.intermediate, cfg.topk,
                         cfg.gate_softcap, cfg.up_softcap, stream_l2);
      }
      if (use_lora) selfspec_lora->add_bf16(d_mlp_in_b, selfspec_lora->layer(i).mlp_out, d_moe_out);
      if (dv < cfg.core_start) q.memcpy(d_ss_pre_mlp + static_cast<size_t>(dv) * H, d_moe_out, static_cast<size_t>(H) * sizeof(bf16));

      const bf16 *res = first ? nullptr : partial;
      if (first) num_blocks += 1;
      bf16 *dst_blk = d_stack + static_cast<size_t>(num_blocks) * H;
      k_sconv_static(q, d_moe_out, lw.mlp_sconv_w, vs.mlp_hist, vs.mlp_hist, res, d_attn_out,
                     dst_blk, 1, H, 0, true, d_pos0, nullptr);

      if (dv == cfg.core_start - 1) {
        // Single in-graph kernel saves Prelude outputs + v=0..5 sconv_ver rows when *d_pre_row >= 0
        struct PrePtrs {
          bf16 *k_ver[6];
          bf16 *v_ver[6];
          bf16 *a_ver[6];
          bf16 *m_ver[6];
        };
        PrePtrs pp{};
        for (int pv = 0; pv < 6; ++pv) {
          pp.k_ver[pv] = ss.vs[pv].k_ver;
          pp.v_ver[pv] = ss.vs[pv].v_ver;
          pp.a_ver[pv] = ss.vs[pv].attn_ver;
          pp.m_ver[pv] = ss.vs[pv].mlp_ver;
        }
        const int32_t *pre_row_p = d_pre_row;
        const bf16 *src_s0 = d_stack;
        const bf16 *src_s1 = dst_blk;
        const bf16 *src_pk = d_ss_pre_k;
        const bf16 *src_pv = d_ss_pre_v;
        const bf16 *src_pa = d_ss_pre_attn;
        const bf16 *src_pm = d_ss_pre_mlp;
        bf16 *dst_s0 = d_pre_stack0;
        bf16 *dst_s1 = d_pre_stack1;
        const int total_elems = 2 * H + 6 * (2 * KVD + 2 * H);
        constexpr int kWg = 256;
        const size_t gsz = static_cast<size_t>((total_elems + kWg - 1) / kWg) * kWg;
        q.parallel_for(sycl::nd_range<1>(gsz, kWg), [=](sycl::nd_item<1> it) {
          const int row = *pre_row_p;
          if (row < 0) return;
          int idx = static_cast<int>(it.get_global_id(0));
          if (idx >= total_elems) return;
          if (idx < H) { dst_s0[static_cast<size_t>(row) * H + idx] = src_s0[idx]; return; }
          idx -= H;
          if (idx < H) { dst_s1[static_cast<size_t>(row) * H + idx] = src_s1[idx]; return; }
          idx -= H;
          const int per_v = 2 * KVD + 2 * H;
          const int pv = idx / per_v;
          int rem = idx - pv * per_v;
          if (rem < KVD) { pp.k_ver[pv][static_cast<size_t>(row) * KVD + rem] = src_pk[static_cast<size_t>(pv) * KVD + rem]; return; }
          rem -= KVD;
          if (rem < KVD) { pp.v_ver[pv][static_cast<size_t>(row) * KVD + rem] = src_pv[static_cast<size_t>(pv) * KVD + rem]; return; }
          rem -= KVD;
          if (rem < H) { pp.a_ver[pv][static_cast<size_t>(row) * H + rem] = src_pa[static_cast<size_t>(pv) * H + rem]; return; }
          rem -= H;
          pp.m_ver[pv][static_cast<size_t>(row) * H + rem] = src_pm[static_cast<size_t>(pv) * H + rem];
        });
      }

      if (dv + 1 == kDraftVisits) {
        k_attn_res(q, d_stack, num_blocks, H, dst_blk, nullptr,
                   attn_res_out_q, 1, final_norm, d_final_h, nullptr,
                   1, H, cfg.rms_eps, cfg.attn_res_norm_values);
      } else {
        const int next_v = (dv + 1 < 18) ? (dv + 1) : (coda_visit_idx + (dv + 1 - 18));
        const int next_i = visits[next_v].layer;
        const int nq = layers[next_i].is_local ? 1 : 3;
        cur_in_streams = nq;
        k_attn_res(q, d_stack, num_blocks, H, dst_blk, nullptr,
                   attn_res_attn_q[next_i - 1], nq, layers[next_i].attn_norm, d_in_bf16, nullptr,
                   1, H, cfg.rms_eps, cfg.attn_res_norm_values);
      }
    }
    run_dense(d_final_h, lm_head, d_logits, 1);
    k_softcap_logits(q, d_logits, 1, cfg.vocab, cfg.unpadded_vocab, cfg.final_logit_softcap);
    selfspec_lora->launch_argmax_and_conf(d_logits, cfg.unpadded_vocab);
  }

  // 42-visit verify body starting at v=6 (Core L6..17 x 3 + Coda L18..23, base weights, ZERO LoRA, SYCL graph safe!)
  void forward_core_verify_body(int slot, int rows, int loc_sp, int glob_sp) {
    const int H = cfg.hidden;
    const int QD = cfg.heads * cfg.head_dim;
    const int KVD = cfg.kv_heads * cfg.head_dim;
    const int stack_stride = rows * H;
    auto &ss = slot_st[slot];
    int num_blocks = 1;  // Prelude L0..5 produced d_stack[0] and d_stack[1] (num_blocks=1)
    int prelude_blocks = 1;
    bool have_prelude_dests = false;
    int cur_in_streams = layers[cfg.core_start].is_local ? 1 : 3;

    // Populate d_stack[0..1] from d_pre_stack0/1 and run attn_res for layer 6
    q.memcpy(d_stack, d_pre_stack0, static_cast<size_t>(stack_stride) * sizeof(bf16));
    q.memcpy(d_stack + stack_stride, d_pre_stack1, static_cast<size_t>(stack_stride) * sizeof(bf16));
    k_attn_res(q, d_stack, num_blocks, stack_stride, d_stack + stack_stride, nullptr,
               attn_res_attn_q[cfg.core_start - 1], cur_in_streams, layers[cfg.core_start].attn_norm,
               d_in_bf16, nullptr, rows, H, cfg.rms_eps, cfg.attn_res_norm_values);

    for (int v = cfg.core_start; v < static_cast<int>(visits.size()); ++v) {
      const int i = visits[v].layer;
      const int pass_idx = visits[v].pass;
      const bool looped = (pass_idx > 0);
      const auto &lw = layers[i];
      auto &vs = ss.vs[v];

      if (i == cfg.core_start && !looped) {
        prelude_blocks = num_blocks;
        q.memcpy(d_prelude_partial, d_stack + static_cast<size_t>(num_blocks) * stack_stride,
                 static_cast<size_t>(stack_stride) * sizeof(bf16));
      } else if (i == cfg.core_start && looped) {
        q.memcpy(d_bank, d_stack + static_cast<size_t>(prelude_blocks + 1) * stack_stride,
                 static_cast<size_t>(2 * stack_stride) * sizeof(bf16));
        num_blocks = prelude_blocks;
        q.memcpy(d_stack + static_cast<size_t>(num_blocks) * stack_stride, d_prelude_partial,
                 static_cast<size_t>(stack_stride) * sizeof(bf16));
        if (!have_prelude_dests) {
          k_attn_res(q, d_stack, num_blocks, stack_stride, d_prelude_partial, nullptr,
                     attn_res_attn_q[i - 1], 1, nullptr, nullptr, d_prelude_dests,
                     rows, H, cfg.rms_eps, cfg.attn_res_norm_values);
          have_prelude_dests = true;
        }
        q.memcpy(d_in_f32, d_prelude_dests, static_cast<size_t>(stack_stride) * sizeof(float));
        cur_in_streams = 1;
      }

      int attn_streams = 1;
      if (looped) {
        k_attn_res(q, d_bank, 1, stack_stride, d_bank + stack_stride, nullptr,
                   msg_queries[i - cfg.core_start], 4, nullptr, nullptr, d_msg_f32,
                   rows, H, cfg.rms_eps, true);
        run_blend(i, 0, 3, d_in_f32, lw.is_local, d_msg_f32, lw.attn_norm, lw.is_local, d_in_bf16, rows);
        attn_streams = 3;
      } else {
        attn_streams = cur_in_streams;
      }
      const bf16 *x_q = d_in_bf16;
      const bf16 *x_k = (attn_streams == 3) ? (d_in_bf16 + stack_stride) : d_in_bf16;
      const bf16 *x_v = (attn_streams == 3) ? (d_in_bf16 + 2 * stack_stride) : d_in_bf16;

      run_dense(x_q, lw.w_qg, d_qg_f, rows);
      run_dense(x_q, lw.wr, d_r_f, rows);
      k_bf16_gemm_f32(q, x_q, lw.sink_w, d_sink_f, rows, cfg.heads, H);
      run_dense(x_k, lw.wk, d_k_f, rows);
      run_dense(x_v, lw.wv, d_v_f, rows);
      k_f32_to_bf16(q, d_k_f, vs.k_ver, static_cast<int64_t>(rows) * KVD);
      k_f32_to_bf16(q, d_v_f, vs.v_ver, static_cast<int64_t>(rows) * KVD);

      const float *dk_ptr = nullptr, *dv_ptr = nullptr;
      if (!lw.is_local) {
        k_bf16_gemm_f32(q, x_k, lw.k_sconv_proj, d_dyn_k, rows, cfg.kv_heads * 4, H);
        k_bf16_gemm_f32(q, x_v, lw.v_sconv_proj, d_dyn_v, rows, cfg.kv_heads * 4, H);
        dk_ptr = d_dyn_k; dv_ptr = d_dyn_v;
      }
      k_attn_kv_sconv_norm(q, nullptr, nullptr, lw.k_sconv_w, lw.v_sconv_w, dk_ptr, dv_ptr,
                           vs.k_hist, vs.k_hist, vs.v_hist, vs.v_hist, d_k_norm, d_v_norm,
                           rows, cfg.kv_heads, cfg.head_dim, 0, cfg.qk_l2_clip, cfg.rms_eps, true,
                           d_pos0, d_k_f, d_v_f, KVD, 0, 0);
      k_kv_write(q, d_k_norm, d_v_norm, vs.k_q, vs.k_s, vs.v_q, vs.v_s,
                 rows, cfg.kv_heads, cfg.head_dim, 0, vs.cap, vs.is_local, kv_mode, d_pos0);
      k_attn_qr_prologue(q, d_qg_f, d_r_f, lw.q_scale, lw.r_scale, lw.rel_proj,
                         d_q_ready, d_rel_logits, rows, cfg.heads, cfg.head_dim, cfg.d_rel, cfg.rel_extent,
                         0, cfg.qk_l2_clip, cfg.rel_l2_clip, cfg.rms_eps,
                         !lw.is_local, cfg.log_scaling_n_floor, cfg.log_scaling_alpha, d_pos0, 2 * QD);
      const int fsp = lw.is_local ? loc_sp : glob_sp;
      k_inkling_attention(q, d_q_ready, d_rel_logits, d_qg_f, d_sink_f,
                          vs.k_q, vs.k_s, vs.v_q, vs.v_s, nullptr,
                          d_attn_ctx, d_attn_split, max_splits,
                          rows, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.rel_extent,
                          0, vs.cap, vs.is_local, kv_mode, d_pos0, 2 * QD, QD, fsp, nullptr);
      run_dense(d_attn_ctx, lw.wo, d_wo_f, rows);
      k_f32_to_bf16(q, d_wo_f, vs.attn_ver, static_cast<int64_t>(rows) * H);

      const bool first = (i % cfg.attn_res_block == 0);
      k_sconv_static(q, nullptr, lw.attn_sconv_w, vs.attn_hist, vs.attn_hist, nullptr, nullptr,
                     d_attn_out, rows, H, 0, true, d_pos0, d_wo_f);
      const bf16 *partial = d_stack + static_cast<size_t>(num_blocks) * stack_stride;
      if (looped) {
        k_attn_res(q, d_stack, num_blocks + (first ? 1 : 0), stack_stride,
                   first ? nullptr : partial, d_attn_out, attn_res_mlp_q[i], 1,
                   nullptr, nullptr, d_mlp_in_f, rows, H, cfg.rms_eps, cfg.attn_res_norm_values);
        run_blend(i, 3, 1, d_mlp_in_f, false, d_msg_f32 + 3 * stack_stride, lw.mlp_norm, false, d_mlp_in_b, rows);
      } else {
        k_attn_res(q, d_stack, num_blocks + (first ? 1 : 0), stack_stride,
                   first ? nullptr : partial, d_attn_out, attn_res_mlp_q[i], 1,
                   lw.mlp_norm, d_mlp_in_b, nullptr, rows, H, cfg.rms_eps, cfg.attn_res_norm_values);
      }
      run_dense(d_mlp_in_b, lw.router_w, d_router_f, rows);
      k_inkling_route(q, d_router_f, lw.router_b, d_topk_ids, d_topk_w, rows, cfg.n_experts, cfg.topk, cfg.route_scale);
      if (lw.moe_fmt == MoeFmt::nvfp4) {
        k_moe_nvfp4_forward(q, d_mlp_in_b, d_topk_ids, d_topk_w, lw.w13_w, lw.w13_s, lw.w13_amax, lw.w13_denom,
                            lw.w2_w, lw.w2_s, lw.w2_amax, lw.w2_denom, d_moe_act, d_moe_out, &moe_sc,
                            rows, H, cfg.intermediate, cfg.topk, cfg.gate_softcap, cfg.up_softcap, stream_l2);
      } else if (lw.moe_fmt == MoeFmt::mxfp8) {
        k_moe_mxfp8_forward(q, d_mlp_in_b, d_topk_ids, d_topk_w, lw.w13_w, lw.w13_s, lw.w2_w, lw.w2_s,
                            d_moe_act, d_moe_out, &moe_sc, rows, H, cfg.intermediate, cfg.topk,
                            cfg.gate_softcap, cfg.up_softcap, stream_l2);
      } else {
        k_moe_iq_forward(q, lw.moe_fmt, d_mlp_in_b, d_topk_ids, d_topk_w, lw.w13_w, lw.w2_w, d_iq3s_grid, d_iq2s_grid,
                         d_moe_act, d_moe_out, &moe_sc, rows, H, cfg.intermediate, cfg.topk,
                         cfg.gate_softcap, cfg.up_softcap, stream_l2);
      }
      q.memcpy(vs.mlp_ver, d_moe_out, static_cast<size_t>(rows) * H * sizeof(bf16));

      const bf16 *res = first ? nullptr : partial;
      if (first) num_blocks += 1;
      bf16 *dst_blk = d_stack + static_cast<size_t>(num_blocks) * stack_stride;
      k_sconv_static(q, d_moe_out, lw.mlp_sconv_w, vs.mlp_hist, vs.mlp_hist, res, d_attn_out,
                     dst_blk, rows, H, 0, true, d_pos0, nullptr);

      if (v + 1 == static_cast<int>(visits.size())) {
        k_attn_res(q, d_stack, num_blocks, stack_stride, dst_blk, nullptr,
                   attn_res_out_q, 1, final_norm, d_final_h, nullptr,
                   rows, H, cfg.rms_eps, cfg.attn_res_norm_values);
      } else {
        const int next_i = visits[v + 1].layer;
        const int next_pass = visits[v + 1].pass;
        if (next_i == cfg.core_start && next_pass > 0) continue;
        const int nq = layers[next_i].is_local ? 1 : 3;
        cur_in_streams = nq;
        if (next_pass > 0) {
          k_attn_res(q, d_stack, num_blocks, stack_stride, dst_blk, nullptr,
                     attn_res_attn_q[next_i - 1], nq, nullptr, nullptr, d_in_f32,
                     rows, H, cfg.rms_eps, cfg.attn_res_norm_values);
        } else {
          k_attn_res(q, d_stack, num_blocks, stack_stride, dst_blk, nullptr,
                     attn_res_attn_q[next_i - 1], nq, layers[next_i].attn_norm, d_in_bf16, nullptr,
                     rows, H, cfg.rms_eps, cfg.attn_res_norm_values);
        }
      }
    }
    run_dense(d_final_h, lm_head, d_logits, rows);
    k_softcap_logits(q, d_logits, rows, cfg.vocab, cfg.unpadded_vocab, cfg.final_logit_softcap);
  }

  std::vector<int32_t> selfspec_draft(int slot, int32_t anchor, int depth) {
    auto &ss = slot_st[slot];
    const int pos0 = ss.pos;
    const int max_k = std::min({depth, max_rows_cap - 1, opt.context - pos0 - 1});
    if (max_k <= 0) return {};

    // 1. Snapshot sconv history + 20 draft-touched local KV ring slices for positions [pos0 .. pos0 + max_k]
    snapshot_sconv(slot);
    ss.ss_snap_pos0 = pos0;
    ss.ss_snap_n = max_k + 1;
    local_kv_ring_xfer(slot, pos0, 0, max_k + 1, 0, kDraftLocalVisits, /*to_snap=*/true);

    // 2. Autoregressive 1-Loop (+Q8 LoRA) drafting up to max_k tokens with confidence early-stop
    const float conf_tau = selfspec_lora->conf_tau();
    const float cum_tau = selfspec_lora->cum_tau();
    const bool cache_prelude = selfspec_prelude_reuse && !kvqsa && !(graft && graft->alpha() != 0.0f);
    std::vector<int32_t> drafts;
    drafts.reserve(static_cast<size_t>(max_k));
    ss.prelude_tokens.clear();
    ss.prelude_valid = false;

    int32_t cur = anchor;
    float cum_conf = 1.0f;
    for (int d_i = 0; d_i < max_k; ++d_i) {
      const int p = pos0 + d_i;
      const int loc_sp = bucket_splits(std::min(p + 1, cfg.sliding_window), true, max_splits, 1, cfg.heads);
      const int eff_g = (kvqsa && p >= kvqsa->min_sparse_pos())
                            ? std::min(p + 1, kvqsa->top_k_blocks() * 4 + 8)
                            : (p + 1);
      const int glob_sp = bucket_splits(eff_g, false, max_splits, 1, cfg.heads);
      q.fill<int32_t>(d_ids, cur, 1);
      q.fill<int32_t>(d_pos0, p, 1);
      q.fill<int32_t>(d_pre_row, cache_prelude ? d_i : -1, 1);

      bool ran_graph = false;
      if (graphs_on) {
        const DraftGKey key{slot, loc_sp, glob_sp};
        auto it = draft_graphs.find(key);
        if (it == draft_graphs.end()) {
          namespace sx = sycl::ext::oneapi::experimental;
          try {
            if (draft_graphs.size() >= 32) { q.wait(); draft_graphs.clear(); }
            q.wait();
            sx::command_graph<sx::graph_state::modifiable> g(ctx, dev);
            g.begin_recording(q);
            forward_1loop_draft_body(slot, loc_sp, glob_sp);
            g.end_recording(q);
            it = draft_graphs.emplace(key, g.finalize()).first;
          } catch (...) {
            graphs_on = false;
          }
        }
        if (graphs_on && it != draft_graphs.end()) {
          q.ext_oneapi_graph(it->second);
          ran_graph = true;
        }
      }
      if (!ran_graph) forward_1loop_draft_body(slot, loc_sp, glob_sp);

      if (cache_prelude) ss.prelude_tokens.push_back(cur);
      auto [tok, conf] = selfspec_lora->read_argmax_and_conf();
      drafts.push_back(tok);
      cum_conf *= conf;
      cur = tok;
      if (conf < conf_tau || cum_conf < cum_tau) break;
    }

    // 3. Roll back post-prelude (v=6..47) sconv & local KV ring cleanly (keep v=0..5 if Prelude cache armed)
    const int k_done = static_cast<int>(drafts.size());
    if (cache_prelude && k_done > 0) {
      restore_sconv_range(slot, cfg.core_start, static_cast<int>(visits.size()));
      local_kv_ring_xfer(slot, pos0, 0, k_done, kPreludeLocalCount, kDraftLocalVisits, /*to_snap=*/false);
      ss.prelude_pos0 = pos0;
      ss.prelude_valid = true;
    } else {
      restore_sconv_range(slot, 0, static_cast<int>(visits.size()));
      local_kv_ring_xfer(slot, pos0, 0, k_done, 0, kDraftLocalVisits, /*to_snap=*/false);
      ss.prelude_valid = false;
    }
    return drafts;
  }
};

Model::Model(const ModelOptions &opt) : m_(std::make_unique<Impl>(opt)) {}
Model::~Model() = default;

const Config &Model::config() const { return m_->cfg; }
std::vector<server::Device> Model::devices() const { return {m_->dev_info}; }
std::string Model::drafter_name() const {
  if (m_->selfspec_lora) return "selfspec-lora";
  if (m_->dflare && m_->dflare->ready()) return "dflare";
  return "none";
}
int64_t Model::vocab() const { return m_->cfg.vocab; }
sycl::queue &Model::queue() { return m_->q; }
void Model::set_engram_graft(engram_graft::GraftLayer *graft) {
  if (m_->graft != graft) {
    m_->q.wait();
    m_->graphs.clear();
    m_->ms_graphs.clear();
    m_->graft_graphs.clear();
    m_->ms_graft_graphs.clear();
  }
  m_->graft = graft;
  if (graft) graft->init_slots(m_->opt.slots, 0);
}

int Model::slots() const { return m_->opt.slots; }
int64_t Model::capacity() const { return m_->opt.context; }
int Model::max_rows() const { return m_->max_rows_cap; }
int Model::prefill_chunk() const { return m_->max_b; }
int Model::lookup_seg_rows_max() const { return m_->opt.copy_lookup ? m_->max_rows_cap : 0; }

bool Model::verifies_trees(std::span<const int> slots, std::span<const int> rows) const {
  int tot = 0;
  for (int r : rows) tot += r;
  return slots.size() == 1 && tot <= m_->max_rows_cap;
}

int Model::draft_depth(int sequences) const {
  if (sequences != 1) return 0;
  if (m_->selfspec_lora) return std::min(m_->selfspec_lora->default_max_draft(), m_->max_rows_cap - 1);
  if (m_->dflare && m_->dflare->ready()) return std::min(m_->opt.drafter_depth, m_->dflare->max_depth());
  return 0;
}

void Model::begin(int slot) {
  const int H = m_->cfg.hidden;
  const int KVD = m_->cfg.kv_heads * m_->cfg.head_dim;
  auto &ss = m_->slot_st[slot];
  ss.pos = 0;
  ss.verify_rows = 0;
  (void)H;
  (void)KVD;
  m_->q.memset(ss.sconv_hist_slab, 0, ss.sconv_hist_elems * sizeof(bf16));
  ss.prelude_valid = false;
  ss.verify_used_prelude = false;
  ss.prelude_tokens.clear();
  if (m_->dflare) m_->dflare->reset_slot(slot);
  if (m_->kvqsa) m_->kvqsa->reset_slot(slot);
  if (m_->graft) m_->graft->reset_slot(slot);
}

void Model::prefill(int slot, const int32_t *tokens, int n, int32_t next) {
  m_->abort_prelude_cache(slot);
  (void)next;  // lookahead token belongs to the next chunk, never re-prefilled here
  if (n <= 0) return;
  auto &ss = m_->slot_st[slot];
  const bool want_taps = (m_->dflare && m_->dflare->ready());
  int off = 0;
  while (off < n) {
    const int chunk = std::min(m_->max_b, n - off);
    const bool is_last = (off + chunk == n);
    if (m_->graft) m_->graft->begin_prefill_chunk(slot, tokens + off, chunk);
    m_->forward_slot(slot, tokens + off, chunk, ss.pos, nullptr, false, want_taps,
                     is_last ? m_->d_logits : nullptr, is_last ? 1 : 0);
    if (want_taps) m_->dflare->ingest_context(slot, m_->d_taps, ss.pos, chunk);
    m_->q.wait();  // ensure d_ids copy & chunk execution complete before caller reuses tokens or next chunk
    ss.pos += chunk;
    off += chunk;
  }
  m_->last_rows = 1;
  m_->last_slots = {slot};
  m_->last_seg_rows = {1};
}

void Model::prefill_rows(int slot, const int32_t *tokens, int n, int32_t next, const RowsFn &on_rows) {
  (void)next;
  if (n <= 0) return;
  auto &ss = m_->slot_st[slot];
  const int H = m_->cfg.hidden;
  const int V = m_->cfg.vocab;
  const bool want_taps = (m_->dflare && m_->dflare->ready());
  std::vector<float> host_lg;
  int off = 0;
  while (off < n) {
    const int chunk = std::min(m_->max_b, n - off);
    if (m_->graft) m_->graft->begin_prefill_chunk(slot, tokens + off, chunk);
    m_->forward_slot(slot, tokens + off, chunk, ss.pos, nullptr, false, want_taps, nullptr, 0);
    if (want_taps) m_->dflare->ingest_context(slot, m_->d_taps, ss.pos, chunk);
    // Project d_final_h[0..chunk-1] in tiles of max_rows_cap into d_logits and emit via on_rows
    for (int r0 = 0; r0 < chunk; r0 += m_->max_rows_cap) {
      const int nr = std::min(m_->max_rows_cap, chunk - r0);
      m_->run_dense(m_->d_final_h + static_cast<size_t>(r0) * H, m_->lm_head, m_->d_logits, nr);
      k_softcap_logits(m_->q, m_->d_logits, nr, V, m_->cfg.unpadded_vocab, m_->cfg.final_logit_softcap);
      host_lg.resize(static_cast<size_t>(nr) * V);
      m_->q.memcpy(host_lg.data(), m_->d_logits, host_lg.size() * sizeof(float)).wait();
      on_rows(off + r0, nr, host_lg.data());
    }
    // Leave last row logits in d_logits[0..V-1] for prefill_pick / prefill_logits
    if (off + chunk == n) {
      m_->run_dense(m_->d_final_h + static_cast<size_t>(chunk - 1) * H, m_->lm_head, m_->d_logits, 1);
      k_softcap_logits(m_->q, m_->d_logits, 1, V, m_->cfg.unpadded_vocab, m_->cfg.final_logit_softcap);
      m_->q.wait();
    }
    ss.pos += chunk;
    off += chunk;
  }
  m_->last_rows = 1;
  m_->last_slots = {slot};
  m_->last_seg_rows = {1};
}

int32_t Model::prefill_pick() {
  int32_t tok = 0;
  GpuSampleReq rq{};
  rq.temperature = 0.0f;
  m_->sampler.sample(m_->q, m_->d_logits, 1, &rq, &tok);
  return tok;
}

void Model::prefill_logits(std::vector<float> &row) {
  row.resize(m_->cfg.vocab);
  m_->q.memcpy(row.data(), m_->d_logits, static_cast<size_t>(m_->cfg.vocab) * sizeof(float)).wait();
}

void Model::step(const std::vector<int> &slots_v, const int32_t *tokens) {
  for (int s : slots_v) m_->abort_prelude_cache(s);
  const int n = static_cast<int>(slots_v.size());
  const bool want_taps = (m_->dflare && m_->dflare->ready());
  if (n == 1) {
    const int s = slots_v[0];
    auto &ss = m_->slot_st[s];
    if (m_->graft) m_->graft->begin_step_batch(slots_v, tokens);
    m_->forward_slot(s, tokens, 1, ss.pos, nullptr, false, want_taps, m_->d_logits, 1);
    if (want_taps) m_->dflare->ingest_context(s, m_->d_taps, ss.pos, 1);
    ss.pos += 1;
  } else if (n > 1 && n <= m_->max_rows_cap) {
    if (m_->graft) m_->graft->begin_step_batch(slots_v, tokens);
    m_->forward_multi_slot(slots_v, tokens, want_taps);
    for (int i = 0; i < n; ++i) {
      const int s = slots_v[i];
      if (want_taps) m_->dflare->ingest_context(s, m_->d_last_taps + static_cast<size_t>(s) * 4 * m_->cfg.hidden, m_->slot_st[s].pos, 1);
      m_->slot_st[s].pos += 1;
    }
  } else {
    for (int i = 0; i < n; ++i) {
      const int s = slots_v[i];
      auto &ss = m_->slot_st[s];
      if (m_->graft) {
        const int s_one[1] = {s};
        m_->graft->begin_step_batch(s_one, tokens + i);
      }
      m_->forward_slot(s, tokens + i, 1, ss.pos, nullptr, false, want_taps,
                       m_->d_logits + static_cast<size_t>(i) * m_->cfg.vocab, 1);
      if (want_taps) m_->dflare->ingest_context(s, m_->d_taps, ss.pos, 1);
      ss.pos += 1;
    }
  }
  m_->last_rows = n;
  m_->last_slots = slots_v;
  m_->last_seg_rows.assign(n, 1);
}

std::vector<int32_t> Model::first_drafts(int slot, int32_t first, int depth, int sequences) {
  if (depth <= 0 || sequences != 1) return {};
  if (m_->selfspec_lora) return m_->selfspec_draft(slot, first, depth);
  if (!m_->dflare || !m_->dflare->ready()) return {};
  const int H = m_->cfg.hidden;
  return m_->dflare->draft(slot, first, m_->slot_st[slot].pos, m_->d_last_taps + static_cast<size_t>(slot) * 4 * H, depth);
}

void Model::verify(const std::vector<SpecSeg> &segments) {
  const bool want_taps = (m_->dflare && m_->dflare->ready());
  int out_row = 0;
  m_->last_slots.clear();
  m_->last_seg_rows.clear();
  for (const auto &seg : segments) {
    if (seg.rows < 0 || out_row + seg.rows > m_->max_rows_cap)
      throw std::runtime_error("inkling2: verify rows exceed max_rows_cap");
    auto &ss = m_->slot_st[seg.slot];
    ss.verify_rows = seg.rows;
    ss.verify_pos0 = ss.pos;
    ss.verify_used_prelude = false;
    const bool prelude_hit = (m_->selfspec_lora && m_->selfspec_prelude_reuse && !m_->kvqsa &&
                              !(m_->graft && m_->graft->alpha() != 0.0f) && !seg.parent && out_row == 0 &&
                              ss.prelude_valid && ss.pos == ss.prelude_pos0 &&
                              seg.rows == static_cast<int>(ss.prelude_tokens.size()) + 1 &&
                              std::equal(ss.prelude_tokens.begin(), ss.prelude_tokens.end(), seg.tokens));
    if (prelude_hit) {
      // Exact 42-visit verify reusing frozen Prelude L0..5 for first k tokens + 1-row Prelude for token k!
      const int k_cached = static_cast<int>(ss.prelude_tokens.size());
      const int loc_sp_1 = Impl::bucket_splits(std::min(ss.pos + k_cached + 1, m_->cfg.sliding_window), true, m_->max_splits, 1, m_->cfg.heads);
      const int glob_sp_1 = Impl::bucket_splits(ss.pos + k_cached + 1, false, m_->max_splits, 1, m_->cfg.heads);
      m_->run_prelude_1row(seg.slot, seg.tokens[k_cached], ss.pos + k_cached, k_cached, loc_sp_1, glob_sp_1);
      const int loc_sp = Impl::bucket_splits(std::min(ss.pos + seg.rows, m_->cfg.sliding_window), true, m_->max_splits, seg.rows, m_->cfg.heads);
      const int glob_sp = Impl::bucket_splits(ss.pos + seg.rows, false, m_->max_splits, seg.rows, m_->cfg.heads);
      m_->q.fill<int32_t>(m_->d_pos0, ss.pos, 1);
      bool ran_g = false;
      if (m_->graphs_on) {
        const Impl::CoreGKey key{seg.slot, seg.rows, loc_sp, glob_sp};
        auto it = m_->core_verify_graphs.find(key);
        if (it == m_->core_verify_graphs.end()) {
          namespace sx = sycl::ext::oneapi::experimental;
          try {
            if (m_->core_verify_graphs.size() >= 64) { m_->q.wait(); m_->core_verify_graphs.clear(); }
            m_->q.wait();
            sx::command_graph<sx::graph_state::modifiable> g(m_->ctx, m_->dev);
            g.begin_recording(m_->q);
            m_->forward_core_verify_body(seg.slot, seg.rows, loc_sp, glob_sp);
            g.end_recording(m_->q);
            it = m_->core_verify_graphs.emplace(key, g.finalize()).first;
          } catch (...) {
            m_->graphs_on = false;
          }
        }
        if (m_->graphs_on && it != m_->core_verify_graphs.end()) {
          m_->q.ext_oneapi_graph(it->second);
          ran_g = true;
        }
      }
      if (!ran_g) m_->forward_core_verify_body(seg.slot, seg.rows, loc_sp, glob_sp);
      ss.verify_used_prelude = true;
      ss.prelude_valid = false;
    } else {
      if (ss.prelude_valid) {
        // Miss (e.g. copy-lookup or KVQSA): restore Prelude v=0..5 sconv + local KV ring before full 48-visit verify
        m_->restore_sconv_range(seg.slot, 0, m_->cfg.core_start);
        m_->local_kv_ring_xfer(seg.slot, ss.ss_snap_pos0, 0, static_cast<int>(ss.prelude_tokens.size()),
                               0, Impl::kPreludeLocalCount, /*to_snap=*/false);
        ss.prelude_valid = false;
      }
      m_->snapshot_sconv(seg.slot);
      const int32_t *pdev = nullptr;
      if (seg.parent) {
        m_->q.memcpy(m_->d_parent, seg.parent, static_cast<size_t>(seg.rows) * sizeof(int32_t));
        pdev = m_->d_parent;
      }
      if (m_->graft) {
        const int sl[1] = {seg.slot};
        const int ln[1] = {seg.rows};
        const int *pr[1] = {seg.parent};
        m_->graft->begin_verify_segments(sl, ln, seg.tokens, pr);
      }
      m_->forward_slot(seg.slot, seg.tokens, seg.rows, ss.pos, pdev, true, want_taps,
                       m_->d_logits + static_cast<size_t>(out_row) * m_->cfg.vocab, seg.rows);
    }
    out_row += seg.rows;
    m_->last_slots.push_back(seg.slot);
    m_->last_seg_rows.push_back(seg.rows);
  }
  m_->last_rows = out_row;
}

std::vector<std::vector<int32_t>> Model::accept(const std::vector<SpecAccept> &accepted) {
  std::vector<std::vector<int32_t>> out(accepted.size());
  const int H = m_->cfg.hidden;
  const size_t n_acc = std::min(accepted.size(), m_->last_slots.size());
  for (size_t i = 0; i < n_acc; ++i) {
    const int slot = m_->last_slots[i];
    auto &ss = m_->slot_st[slot];
    const int keep = std::clamp(accepted[i].n, 0, ss.verify_rows);
    if (keep <= 0) continue;
    if (ss.verify_used_prelude && keep < ss.verify_rows) {
      // Restore rejected Prelude local KV ring entries [verify_pos0 + keep .. verify_pos0 + verify_rows)
      m_->local_kv_ring_xfer(slot, ss.ss_snap_pos0, keep, ss.verify_rows,
                             0, Impl::kPreludeLocalCount, /*to_snap=*/false);
    }
    ss.verify_used_prelude = false;
    m_->commit_sconv_prefix(slot, keep, ss.verify_pos0);
    if (m_->kvqsa) m_->kvqsa->commit_accepted(slot, ss.verify_pos0, keep);
    if (m_->graft) {
      const int accepted_node = accepted[i].path ? accepted[i].path[keep - 1] : (keep - 1);
      m_->graft->commit_verify(slot, accepted_node);
    }
    if (m_->dflare && m_->dflare->ready()) {
      m_->dflare->ingest_context(slot, m_->d_taps, ss.verify_pos0, keep);
      m_->q.memcpy(m_->d_last_taps + static_cast<size_t>(slot) * 4 * H,
                   m_->d_taps + static_cast<size_t>(keep - 1) * 4 * H,
                   static_cast<size_t>(4 * H) * sizeof(bf16));
    }
    ss.pos = ss.verify_pos0 + keep;
    if (accepted[i].depth > 0 && n_acc == 1 && accepted[i].next != nullptr) {
      const int32_t anchor = accepted[i].next[keep - 1];
      if (m_->selfspec_lora) {
        out[i] = m_->selfspec_draft(slot, anchor, accepted[i].depth);
      } else if (m_->dflare && m_->dflare->ready()) {
        out[i] = m_->dflare->draft(slot, anchor, ss.pos,
                                   m_->d_last_taps + static_cast<size_t>(slot) * 4 * H, accepted[i].depth);
      }
    }
  }
  return out;
}

void Model::picks(int n, int32_t *out) {
  std::vector<GpuSampleReq> rqs(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) rqs[i].temperature = 0.0f;
  m_->sampler.sample(m_->q, m_->d_logits, n, rqs.data(), out);
}

void Model::logits(int n, std::vector<float> &out) {
  out.resize(static_cast<size_t>(n) * m_->cfg.vocab);
  m_->q.memcpy(out.data(), m_->d_logits, out.size() * sizeof(float)).wait();
}

bool Model::device_sample() const { return true; }

bool Model::sample_gpu(int rows, const GpuSampleReq *reqs, int32_t *out) {
  return m_->sampler.sample(m_->q, m_->d_logits, rows, reqs, out);
}

bool Model::prefill_sample_gpu(const GpuSampleReq &req, int32_t &out) {
  return m_->sampler.sample(m_->q, m_->d_logits, 1, &req, &out);
}

}  // namespace xenithium::arch::inkling2
