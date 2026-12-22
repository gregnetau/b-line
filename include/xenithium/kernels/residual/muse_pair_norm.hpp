#pragma once
// Xenithium · fused Muse sublayer epilogue (ESIMD): optional TP2 mailbox sum + centered post-RMSNorm
// + residual add + next-sublayer RMSNorm + optional QAT g256 int8 prequant in a single work-group-per-row launch.
#include <cstdint>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/comm/wire.hpp"

namespace xenithium::kernels {

// Fuses up to three Muse sublayer-boundary kernels into one ESIMD launch (ng = n / 256 items per row work-group,
// each item owning one exact 256-column QAT group):
//   1. When wire != nullptr: TP2 mailbox all-reduce of fp32 partials `part` (bf16 or fp32 wire, parity & 1)
//   2. Centered post-RMSNorm (1 + post_gain, post_eps) + bf16 residual add into `res` (in-place)
//   3. Next-sublayer RMSNorm (pre_gain, centered if pre_centered else plain, pre_eps), optionally writing `xn_out`
//   4. When qat_aq != nullptr: per-group (256-col) QAT int8 prequant (`qat_aq`, `qat_sa`, `qat_rs`, `ng_pad`) with
//      zero extra work-group barrier because each work-item holds its full 256-column group in registers.
// Requires: rows >= 1, n >= 256, n % 256 == 0, n / 256 <= 64.
// When wire != nullptr: requires !wire->quad.on(), !wire->split, rows <= wire->rows_max, n <= wire->n_max,
//   wire->inbox != nullptr, wire->peer_inbox != nullptr, wire->error != nullptr.
// When qat_aq != nullptr: requires qat_sa != nullptr, qat_rs != nullptr, ng_pad >= n / 256.
// At least one of xn_out or qat_aq must be non-null.
sycl::event muse_pair_post_norm_rmsnorm_qat(
    sycl::queue &q,
    const float *part,
    const PairRowsWire *wire,
    int parity,
    sycl::ext::oneapi::bfloat16 *res,
    const sycl::ext::oneapi::bfloat16 *post_gain,
    const sycl::ext::oneapi::bfloat16 *pre_gain,
    int n,
    float post_eps,
    float pre_eps,
    int rows,
    bool pre_centered,
    sycl::ext::oneapi::bfloat16 *xn_out,
    int8_t *qat_aq,
    float *qat_sa,
    sycl::ext::oneapi::bfloat16 *qat_rs,
    int ng_pad);


// ---- TP4 prefill lane exchange (copy-engine transport; see engine_model.cpp lane_exchange) ----
// A row "blob" = n int8 codes (+127 bias) then n/32 bf16 scales: exactly the int8-g32 wire's payload, row-contiguous.
constexpr size_t muse_lane_stride(int n) { return static_cast<size_t>(n) + static_cast<size_t>(n / 32) * 2; }
// part (fp32 [rows][n]) -> blob rows (same quantisation as the in-kernel int8 wire). dep: an earlier event the stores must follow.
sycl::event muse_lane_quant(sycl::queue &q, const float *part, int rows, int n, uint8_t *blob, const sycl::event *dep);
// pair = deq(own) + deq(peer) (fp32), re-quantised into out (hop 2's payload).
sycl::event muse_lane_pair_requant(sycl::queue &q, int rows, int n, const uint8_t *own, const uint8_t *peer, uint8_t *out, const sycl::event *dep);
// One work-item spins until *flag == expect, then fences. Bounded: a timeout sets error[0] (sticky; later waits return at once), and the
// caller must read it before it uses anything computed after the wait.
sycl::event muse_lane_wait(sycl::queue &q, uint32_t *flag, uint32_t expect, uint32_t *error);
// The fused epilogue of muse_pair_post_norm_rmsnorm_qat with the sum taken from two blobs: deq(own) + deq(peer).
sycl::event muse_lane_post_norm_rmsnorm_qat(
    sycl::queue &q, const uint8_t *own, const uint8_t *peer, sycl::ext::oneapi::bfloat16 *res,
    const sycl::ext::oneapi::bfloat16 *post_gain, const sycl::ext::oneapi::bfloat16 *pre_gain, int n, float post_eps,
    float pre_eps, int rows, bool pre_centered, sycl::ext::oneapi::bfloat16 *xn_out, int8_t *qat_aq, float *qat_sa,
    sycl::ext::oneapi::bfloat16 *qat_rs, int ng_pad);

}  // namespace xenithium::kernels
