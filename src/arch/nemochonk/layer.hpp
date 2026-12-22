#pragma once
#include "events.hpp"
#include "scratch.hpp"
#include "prefill.hpp"
#include "xenithium/arch/nemochonk/arch.hpp"
#include <string>
#include <unordered_map>
#include <vector>
#include <cstddef>
#include <stdexcept>

namespace xenithium::nemochonk {
inline constexpr int kRows = arch::nemochonk::kPrefillRows;

struct Tensor {
  void *data{};
  size_t bytes{};
  int k{}, n{}, experts{};
  bool bf16{};        // source dtype
  float *row_scale{}; // non-null for opt-in INT8 projection storage
  // Optional local copy of the independently packed second output half.
  void *upper{};
  float *upper_scale{};
};

// Owns all per-layer USM including state. Input and output buffers are device
// pointers on one in-order queue. Tensor names omit the blk.N. prefix.
struct Layer {
  sycl::queue &q;
  int id, ctx;
  StageScratch *scratch;
  const int capacity;
  int router_min_rows = kMaxRows + 1;
  // The owning layer retains GDP state, cache and unsharded parameters.
  // Metadata on the owner describes the full logical matrix.
  // Set by the scheduler, never inferred from the number of verifier rows.
  bool prefill = false;
  const bool split_prefill = prefill_option("XEN_NEMO_SPLIT_PREFILL");
  bool local_prompt() const { return prefill && split_prefill; }
  int remote_rows() const { return split_prefill ? 4 : capacity; }
  Layer *peer = nullptr;
  float *local_plane = nullptr, *remote_plane = nullptr;
  KernelTimes *events = nullptr;
  void record(const sycl::event &ev, const char *op) const {
    if (events)
      events->add(ev, op);
  }
  std::vector<void *> owned;
  sycl::ext::oneapi::bfloat16 *converted = nullptr;
  std::unordered_map<std::string, Tensor> tensors;
  Layer(sycl::queue &queue, int index, int context, StageScratch *pool = nullptr)
      : q(queue), id(index), ctx(context), scratch(pool), capacity(pool ? pool->rows : kRows) {}
  template <class T> T *work(Slot id, size_t count) {
    return scratch ? scratch->get<T>(q, id, count) : alloc<T>(count);
  }
  Layer(const Layer &) = delete;
  Layer &operator=(const Layer &) = delete;
  ~Layer() {
    q.wait();
    for (auto p : owned)
      sycl::free(p, q);
  }
  template <class T> T *alloc(size_t count) {
    auto p = sycl::aligned_alloc_device<T>(128, count, q);
    if (!p)
      throw std::bad_alloc();
    owned.push_back(p);
    return p;
  }
  const float *param(const std::string &key) const {
    const auto &t = tensors.at(key);
    if (t.bf16 || t.experts != 1)
      throw std::logic_error("expected fp32 vector: " + key);
    return static_cast<const float *>(t.data);
  }
  using bf = sycl::ext::oneapi::bfloat16;
  bf *pad_lo = nullptr;  // low bf16 activation plane for the padded small projections
  const bool dense_a8 = prefill_option("XEN_NEMO_DENSE_A8");
  int8_t *quantized = nullptr;
  float *scales = nullptr;
  float *pad_out = nullptr;  // workspace for bf16 projections padded to 16 columns (ssm_alpha/beta)
  int pad_cols = 0;          // padded width (columns) of those projections
  sycl::event gemm(int rows, const bf *a, const void *w, const float *scale, int n, int k, float *out, int split = 0);
  bf *cast_input(const float *input, int rows, int k);
  void project(const std::string &key, const bf *input, float *output, int rows);
  void mv(const std::string &key, const float *input, float *output, int rows = 1);
  void rms(const float *x, const float *scale, float *out, int n, float eps, int rows = 1);
};
} // namespace xenithium::nemochonk
