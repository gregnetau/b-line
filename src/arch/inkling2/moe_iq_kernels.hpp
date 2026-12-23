#pragma once
// Native IQ3_S (110 B/256) & IQ2_S (82 B/256) MoE GPU kernels for B-Line Mini (Inkling-2-Mini):
//   - Lossless SOA-16 tile layout (+0 B VRAM; 100% coalesced 32B/64B/128B block_loads, zero scattered weight gathers!)
//   - Pre-converted BF16 grid LUTs (4 KB IQ3_S / 16 KB IQ2_S) + 6-instruction bitwise XOR sign-flip (zero float converts!)
//   - Fast ESIMD XMX dpas<8,1> + K-split + L2-streaming decode (rows <= 4, fused topk=8 w2 with zero w2_part traffic!)
//   - Split zero-spill ESIMD XMX verify/concurrency (rows 5..8: dpas<8,1/8,4>) & prefill (rows > 8: dpas<8,8>)

#include "iq_dequant.hpp"
#include "moe_kernels.hpp"

namespace xenithium::arch::inkling2 {

sycl::event k_moe_iq_forward(sycl::queue &q, MoeFmt fmt,
                             const bf16 *x, const int32_t *topk_ids, const float *topk_w,
                             const uint8_t *w13_iq, const uint8_t *w2_iq,
                             const uint64_t *iq3s_grid_bf16_d, const uint64_t *iq2s_grid_bf16_d,
                             bf16 *act_buf, bf16 *out, MoeScratch *scratch,
                             int rows, int hidden, int inter, int topk,
                             float gate_cap, float up_cap, bool stream_l2 = true);

}  // namespace xenithium::arch::inkling2
