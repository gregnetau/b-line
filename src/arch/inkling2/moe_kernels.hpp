#pragma once
// Inkling-2-Mini MoE kernels: exact router (sigmoid+bias, log_sigmoid softmax * 8),
// bit-exact native NVFP4 (L0..19) & native MXFP8 (L20..23) SiTU MoE with 64B/128B coalesced
// ESIMD decode and expert-binned deterministic prefill.

#include <sycl/sycl.hpp>
#include <cstdint>

namespace xenithium::arch::inkling2 {

using bf16 = sycl::ext::oneapi::bfloat16;

// Scratch for expert-binned prefill (allocated once per Model, ~20 MB at max_b=512).
struct MoeScratch {
  int32_t *exp_cnt = nullptr;   // [128]
  int32_t *exp_off = nullptr;   // [129]
  int32_t *exp_cur = nullptr;   // [128]
  int32_t *bin_rk = nullptr;    // [max_b * topk]
  int32_t *task_e = nullptr;    // [max_b * topk + 128]
  int32_t *task_beg = nullptr;  // [max_b * topk + 128]
  int32_t *task_cnt = nullptr;  // [max_b * topk + 128]
  int32_t *n_tasks = nullptr;   // [1]
  bf16 *w2_part = nullptr;      // [max_b * topk * hidden]
  int cap_rows = 0;
  int hidden = 0;
  int topk = 0;

  void init(sycl::queue &q, int max_rows, int H, int K) {
    destroy(q);
    cap_rows = max_rows;
    hidden = H;
    topk = K;
    const size_t rk = static_cast<size_t>(max_rows) * K;
    const size_t max_t = rk + 128;
    exp_cnt = sycl::malloc_device<int32_t>(128, q);
    exp_off = sycl::malloc_device<int32_t>(129, q);
    exp_cur = sycl::malloc_device<int32_t>(128, q);
    bin_rk = sycl::malloc_device<int32_t>(rk, q);
    task_e = sycl::malloc_device<int32_t>(max_t, q);
    task_beg = sycl::malloc_device<int32_t>(max_t, q);
    task_cnt = sycl::malloc_device<int32_t>(max_t, q);
    n_tasks = sycl::malloc_device<int32_t>(1, q);
    w2_part = sycl::malloc_device<bf16>(rk * H, q);
  }

  void destroy(sycl::queue &q) {
    auto f = [&](auto *&p) {
      if (p) {
        sycl::free(p, q);
        p = nullptr;
      }
    };
    f(exp_cnt); f(exp_off); f(exp_cur); f(bin_rk);
    f(task_e); f(task_beg); f(task_cnt); f(n_tasks); f(w2_part);
    cap_rows = 0;
  }
};

void build_expert_bins(sycl::queue &q, const int32_t *topk_ids, int total_rk, MoeScratch &sc);

sycl::event k_moe_reduce_sum(sycl::queue &q, const bf16 *w2_part, bf16 *out, int rows, int hidden, int topk);

sycl::event k_inkling_route(sycl::queue &q, const float *logits, const float *bias,
                            int32_t *topk_ids, float *topk_w,
                            int rows, int n_experts, int topk, float route_scale);

sycl::event k_moe_nvfp4_forward(sycl::queue &q, const bf16 *x, const int32_t *topk_ids, const float *topk_w,
                                const uint8_t *w13_w, const uint8_t *w13_s, const float *w13_amax, float w13_denom,
                                const uint8_t *w2_w, const uint8_t *w2_s, const float *w2_amax, float w2_denom,
                                bf16 *act_buf, bf16 *out, MoeScratch *scratch,
                                int rows, int hidden, int inter, int topk,
                                float gate_cap, float up_cap, bool stream_l2);

sycl::event k_moe_mxfp8_forward(sycl::queue &q, const bf16 *x, const int32_t *topk_ids, const float *topk_w,
                                const uint8_t *w13_w, const uint8_t *w13_s,
                                const uint8_t *w2_w, const uint8_t *w2_s,
                                bf16 *act_buf, bf16 *out, MoeScratch *scratch,
                                int rows, int hidden, int inter, int topk,
                                float gate_cap, float up_cap, bool stream_l2);

}  // namespace xenithium::arch::inkling2
