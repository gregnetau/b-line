// Xenithium · qwen38 prefill: a prompt's tokens through the model LAYER-MAJOR, in chunks.
//
// Within a chunk of m rows (positions pos .. pos + m - 1), layer l runs on every row before layer
// l + 1 starts. Causality holds without any per-row ordering trick: every state a layer keeps is
// per layer (GDN S / window / pending log, the QSA caches, the PLE ring), and within a layer the
// rows still run in position order. The chunk's multi-stream state and the block outputs live in
// chunk-sized buffers (Card::Pf); a 4-row slice of them is a view at row offset 4 s.
//
// The components run on many-row kernels; against the same tokens in 4-row step()s the numerics differ by
// fp32 summation order:
//   HC mixers: hc_mixer_rows (pf_dense) over the whole chunk.
//   MoE: moe_rows over the whole chunk (expert TP; EP2 keeps the decode kernels per slice).
//   GDN: gdn_rows over the whole chunk (commits every row: the next decode step replays none).
//   QSA: qsa_rows: projections + two-card sum over the chunk (stage A), prep over the chunk and
//        score / select / attn / merge per 64-row batch (stage B; bit-identical to stage A).
//   PLE block: ple_rows over the whole chunk.
// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#include <algorithm>
#include <functional>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/arch/qwen38/dense_hint.hpp"
#include "xenithium/arch/common/vision.hpp"
#include "xenithium/kernels/head/head.hpp"
#include "xenithium/kernels/head/logprob.hpp"
#include "xenithium/kernels/gemm/pf_dense.hpp"
#include "xenithium/rt/card.hpp"  // launch_profile (the stamps' clock)
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include "model_internal.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/kv_capacity_error.hpp"

namespace xenithium::arch::qwen38 {

namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

void Model::prefill(const int32_t *tokens, int n, const std::function<void(int, int)> &on_rows, int32_t next_after) {
  if (pf_run_) throw std::logic_error("qwen38 model: prefill while a split prefill call is pending");
  const Seq &sq = seqs_[static_cast<size_t>(slot_)];
  if (sq.pending) throw std::logic_error("qwen38 model: prefill while a verify waits for its commit");
  if (!sq.pf_committed && sq.last_rows > k::kGdnRows)  // the many-row GDN replays up to 4 pending rows (live_ok)
    throw std::logic_error("qwen38 model: a prefill after a step that kept more than 4 rows (step one row first)");
  if (!sq.pf_committed && sq.last_rows > 0 && sq.path != 0)  // the many-row GDN replays a chain
    throw std::logic_error("qwen38 model: a prefill after a tree step that kept a branch (step one row first)");
  if (n < 1) throw std::invalid_argument("qwen38 model: prefill of no tokens");
  if (sq.pos + n > cap_) throw util::KvCapacityError(sq.pos, n, cap_);
  for (int r0 = 0; r0 < n; r0 += opt_.prefill_chunk) {
    const int m = std::min(opt_.prefill_chunk, n - r0);
    pf_start(tokens + r0, m, r0, on_rows, r0 + m < n ? tokens[r0 + m] : next_after);
    pf_layers_run(cfg_.layers);
    pf_finish();
  }
}

// See model.hpp. The request rides pf_lp_ through the chunks of one prefill() call.
bool Model::pf_logprob_rows() const {
  for (int c = 0; c < nc_; ++c)
    if (cards_[static_cast<size_t>(c)]->pf.lp_rows <= 0) return false;
  return true;
}

void Model::prefill_logprobs(const int32_t *tokens, int n, int32_t next_after, const int32_t *targets, int top, std::vector<float> &rec, std::vector<float> &xt) {
  if (!pf_logprob_rows()) throw std::logic_error("qwen38 model: prefill_logprobs needs the many-row head (expert TP)");
  if (top < 0 || top > k::kLpMaxTop) throw std::invalid_argument("qwen38 model: prefill_logprobs top");
  rec.assign(static_cast<size_t>(nc_) * n * k::kLpRec, 0.f);  // a record per card
  xt.assign(static_cast<size_t>(n), std::numeric_limits<float>::infinity());
  const PfLp lp{targets, n, top, rec.data(), xt.data()};
  pf_lp_ = &lp;
  try {
    prefill(tokens, n, {}, next_after);
  } catch (...) {
    pf_lp_ = nullptr;
    throw;
  }
  pf_lp_ = nullptr;
}

void Model::prefill_begin(const int32_t *tokens, int n, int32_t next_after) {
  if (pf_run_) throw std::logic_error("qwen38 model: prefill_begin while a split prefill call is pending");
  const Seq &sq = seqs_[static_cast<size_t>(slot_)];
  if (sq.pending) throw std::logic_error("qwen38 model: prefill while a verify waits for its commit");
  if (!sq.pf_committed && sq.last_rows > k::kGdnRows)  // the many-row GDN replays up to 4 pending rows (live_ok)
    throw std::logic_error("qwen38 model: a prefill after a step that kept more than 4 rows (step one row first)");
  if (!sq.pf_committed && sq.last_rows > 0 && sq.path != 0)  // the many-row GDN replays a chain
    throw std::logic_error("qwen38 model: a prefill after a tree step that kept a branch (step one row first)");
  if (n < 1 || n > opt_.prefill_chunk) throw std::invalid_argument("qwen38 model: prefill_begin takes 1..prefill_chunk tokens");
  if (sq.pos + n > cap_) throw util::KvCapacityError(sq.pos, n, cap_);
  pf_start(tokens, n, 0, {}, next_after);
}

bool Model::prefill_advance(int layers) {
  if (!pf_run_) throw std::logic_error("qwen38 model: prefill_advance without a pending prefill call");
  pf_layers_run(std::max(1, layers));
  if (pf_run_->l < cfg_.layers) {
    // the part's device time lands in its wall time (the engine's cost model times the parts); the
    // last part waits in the head
    for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
    return false;
  }
  pf_finish();
  return true;
}

void Model::prefill_abort() {
  if (!pf_run_) return;
  // Drain every card's compute and side queues before releasing pf_run_ (R.tokens) or allowing the next
  // pf_start() / pf_ple_rows() to mutate pf_words_, vis_ids_, pf_rope_host_, or pf_ple_. Swallow queue
  // exceptions per queue so a faulted card never skips draining remaining cards or resetting pf_run_.
  for (int c = 0; c < nc_; ++c) {
    try {
      fab_.compute(c).wait();
    } catch (...) {
    }
    if (cards_[static_cast<size_t>(c)]->pf.side) {
      try {
        cards_[static_cast<size_t>(c)]->pf.side->wait();
      } catch (...) {
      }
    }
  }
  seqs_[static_cast<size_t>(pf_run_->slot)].broken = true;  // never resumed live
  for (const PfRun::Lane &ln : pf_run_->merged ? pf_run_->members : pf_run_->lanes) seqs_[static_cast<size_t>(ln.slot)].broken = true;  // (a merged call: every member)
  pf_run_.reset();
}

std::vector<int32_t> Model::draft_after_prefill(int32_t first, int depth, int seqs) {
  if (!dflash_ && !mtp_) throw std::logic_error("qwen38 model: no drafter loaded (ModelOptions::mtp_dir / dflash_dir)");
  drafter_ctx_flush();  // the prompt's kept DFlash pass into the ring before the first drafts read it
  const bool mtp_drafting = mtp_drafts(seqs);
  if (mtp_) {
    Mtp &M = *mtp_;
    if (M.last_rows < 1) throw std::logic_error("qwen38 model: draft_after_prefill without a drafted prefill");
    const int last = M.last_rows - 1;
    // pass 1 ran with the pick; the emitted token differs (sampled): its last row again, with the token (the drafter KV
    // must hold it whichever drafter drafts; KV only when DFlash drafts)
    if (M.ids_host[last] != first) {
      M.wait_ids(nc_);  // wait only on prior memcpy reading M.ids_host before overwriting
      M.ids_host[last] = first;
      for (int c = 0; c < nc_; ++c) {
        M.ids_ev[c] = fab_.compute(c).memcpy(M.cards[static_cast<size_t>(c)].ids, M.ids_host, static_cast<size_t>(M.last_rows) * 4);
        M.ids_ev_valid[c] = true;
      }
      mtp_pass(0, M.last_rows, per_card([&](int c) -> const bf16 * { return head_->residual(c); }),
               per_card([&](int c) -> const int32_t * { return M.cards[static_cast<size_t>(c)].ids; }), M.p1_segs, M.p1_seg_rows, !mtp_drafting);
    }
    if (mtp_drafting) return draft_chain(last, depth);  // the prompt is in the DFlash context too (the prefill put it there)
  }
  // the prompt is in the drafter's context; the block starts at the position after it
  const Seq &sq = seqs_[static_cast<size_t>(slot_)];
  if (!sq.pf_committed) throw std::logic_error("qwen38 model: draft_after_prefill follows a prefill");
  return dflash_drafts({arch::DFlash::Seg{slot_, sq.pos, sq.pos, first}}, 0, depth, seqs)[0];  // the step's sequences
}

namespace {
const char *pf_prof_env() {
  static const char *e = util::env_value("XEN_PF_PROFILE");  // unset, empty or "0" = off
  return e;
}
// XEN_PF_PROFILE=1: both cards drained after each phase, host wall per phase summed over the
// layers and printed per chunk (a diagnostic: the waits serialise the cards' queues).
// XEN_PF_PROFILE=2: no waits; a barrier per phase on card 0's in-order queue, the
// device time between consecutive barriers summed per phase (what the chunk costs the card).
// XEN_PF_PROFILE=3: as 2, but a one-item stamp kernel per phase writes card 0's
// GT-clock counter instead of a barrier, and the split sums' wait kernels write their own spans; no
// barriers and no per-kernel events, so the side queue's copies keep their overlap. Cycles -> ms by a
// calibration over the call (the first and last stamps' events on each card).
bool pf_mode(const char *v) { return pf_prof_env() != nullptr && std::string(pf_prof_env()) == v; }
bool pf_prof() { return pf_prof_env() != nullptr && !pf_mode("2") && !pf_mode("3"); }
bool pf_dprof() { return pf_mode("2"); }
bool pf_sprof() { return pf_mode("3"); }
bool pf_eprof() { return pf_prof() || pf_dprof(); }  // the modes that collect events and barriers
// In the event modes on profiling queues, card 0's GDN / QSA launches go into the call's stage traces
// (PfRun::gdn_trace / qsa_trace), printed per chunk by pf_finish
template <class Trace>
Trace *stage_trace(const Fabric &fab, int c, Trace &trace) {
  return pf_eprof() && fab.profiling() && c == 0 ? &trace : nullptr;
}
constexpr int kPfStampWords = 32768;  // per card per call (mode 3)
constexpr int kPfSpanShared = 3;      // PfRun::SplitSpan::kind of a shared rows' wait (0 - 2: the GDN / QSA / MoE sums)
}  // namespace

void Model::pf_mark(int i) {
  PfRun &R = *pf_run_;
  if (pf_dprof()) R.dmarks.push_back({i, fab_.compute(0).ext_oneapi_submit_barrier()});
  if (pf_sprof() && R.stamp_n[0] < kPfStampWords) {
    k::stamp(fab_.compute(0), pf_stamps_[0] + R.stamp_n[0]);
    R.smarks.push_back({i, R.stamp_n[0]++});
    {  // host submit time per phase (no waits; a phase whose host time exceeds its device time starves the cards)
      const auto now = std::chrono::steady_clock::now();
      if (R.smarks.size() > 1) R.ph[i] += std::chrono::duration<double, std::milli>(now - R.tick).count();
      R.tick = now;
    }
  }
  if (!pf_prof()) return;
  for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
  const auto now = std::chrono::steady_clock::now();
  R.ph[i] += std::chrono::duration<double, std::milli>(now - R.tick).count();
  R.tick = now;
}

// trace (diagnostic): card 0's rows after a module
void Model::pf_tr(const std::string &name, const bf16 *dev, int width) {
  if (!pf_trace_) return;
  if (!pf_trace_->points.empty()) {  // the point = the name after "L<l>."
    const size_t dot = name.size() > 1 && name[0] == 'L' ? name.find('.') : std::string::npos;
    const std::string point = dot == std::string::npos ? name : name.substr(dot + 1);
    if (std::find(pf_trace_->points.begin(), pf_trace_->points.end(), point) == pf_trace_->points.end()) return;
  }
  for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
  const int rows = std::min(pf_trace_->rows, pf_run_->m);
  std::vector<uint16_t> h(static_cast<size_t>(rows) * width);
  fab_.compute(0).memcpy(h.data(), dev, h.size() * 2).wait();
  pf_trace_->names.push_back(name);
  pf_trace_->data.push_back(std::move(h));
  pf_trace_->widths.push_back(width);
}

void Model::pf_start(const int32_t *tokens, int m, int row_base, const std::function<void(int, int)> &on_rows, int32_t next_after, const pfm::Plan *mg) {
  drafter_ctx_flush();  // a kept DFlash pass reads the features and buffers this call rewrites
  if (!mg) pf_members_.clear();  // a call of one sequence: the head's row is the call's own last row (prefill_member_row is for merged calls)
  if (!mg) kv_need(slot_, seqs_[static_cast<size_t>(slot_)].pos + m);  // the chunk's KV pages (target + drafter); a merged call's were taken per member
  pf_run_ = std::make_unique<PfRun>();
  PfRun &R = *pf_run_;
  R.tokens.assign(tokens, tokens + m);
  R.m = m;
  R.row_base = row_base;
  R.slices = (m + 3) / 4;
  R.next_after = next_after;
  R.on_rows = on_rows;
  // The chunk runs on the current slot: its state pointers are chosen here on the host (a prefill is
  // never recorded), and the slice records name the slot for the kernels that read it on the device.
  R.slot = slot_;
  Seq &sq = seqs_[static_cast<size_t>(R.slot)];
  R.pos0 = sq.pos;
  R.gp0 = sq.gdn_par;  // the slot's GDN parity: its previous step wrote window / log [gp0 ^ 1]
  if (mg) {  // one lane per sequence (pf_merge.hpp); the call's own names are the first member's
    R.merged = true;
    R.plan = *mg;
    R.slices = 0;
    for (const pfm::Lane &pl : mg->lanes) {
      PfRun::Lane ln;
      ln.r0 = pl.row0;
      ln.m = pl.m;
      ln.slot = pl.slot;
      ln.pos = pl.pos;
      ln.w0 = pl.w0;
      ln.gp0 = pl.gp0;
      R.members.push_back(ln);
    }
    // PF_FUSED: the members share a few group lanes (one sum / share / wait per module per group instead of per prompt)
    if (pf_fused_ && opt_.gdn_scan && nc_ == kMaxCards && pfm::fusable(*mg)) {
      // W3 probe (x6..x11 calls of 636..1208 rows): one group lane 0.320-0.333 ms/row, two lanes 0.344-0.349, so one by default
      // (XEN_QWEN38_PF_FUSED_LANES=2..4 to override); unfused merged calls 0.52-0.85 ms/row, a lone call 0.54-0.56
      const int ng = pf_fused_lanes_ > 0 ? pf_fused_lanes_ : 1;
      R.groups = pfm::fuse(*mg, ng);
      R.fused = true;
      for (const pfm::Group &g : R.groups) {
        PfRun::Lane ln = R.members[static_cast<size_t>(g.mem0)];  // the group's first member names the lane's slot, position, parity
        ln.r0 = g.row0;
        ln.m = g.m;
        ln.w0 = g.w0;
        R.lanes.push_back(ln);
      }
      if (pf_fused_owner_) {  // XEN_QWEN38_PF_FUSED_OWNER=1: owner-routed MoE and GDN inputs over each group lane (same bits)
        const Card &K0 = *cards_[0];
        R.moe_routed = opt_.prefill_moe_a8 && K0.pf.moe.blk && K0.pf.moe.blk_n && k::moe_rows_blk8_shape(ms_.shape_of(0));
        R.gdn_owner = K0.pf.gx_q != nullptr;
      }
    } else {
      R.lanes = R.members;
    }
    R.moe_lanes = static_cast<int>(R.lanes.size());  // at most 2048 rows: one MoE call over every lane
  } else if (const int lanes = pf_lane_count(m); lanes > 0) {  // the rows by owner, in lanes
    // A lane ends where a call may end and keep every bit: at a position that is a multiple of kPfLaneAlign, at least
    // kPfOwnerMinRows rows from the lane's start and from the call's end (a live resume's call starts at any position,
    // so the cuts are placed by position, not by row): pf_exact.hpp pf_lane_cuts.
    const std::vector<int> cuts = pf_lane_cuts(pf_lane_rule(), R.pos0, m, lanes);
    int w0 = 0;
    for (size_t j = 0; j + 1 < cuts.size(); ++j) {
      PfRun::Lane ln;
      ln.r0 = cuts[j];
      ln.m = cuts[j + 1] - cuts[j];
      ln.slot = R.slot;
      ln.pos = R.pos0 + ln.r0;
      ln.w0 = w0;
      ln.gp0 = R.gp0 ^ static_cast<int>(j & 1);
      w0 += (ln.m + 3) / 4;
      R.lanes.push_back(ln);
    }
    R.moe_lanes = pf_moe_lanes(pf_lane_rule(), nc_, static_cast<int>(R.lanes.size()), m, pfx_);
    const Card &K0 = *cards_[0];
    R.moe_routed = opt_.prefill_moe_a8 && K0.pf.moe.blk && K0.pf.moe.blk_n && k::moe_rows_blk8_shape(ms_.shape_of(0));
    // two cards' W4A16 MoE routed by owner too (XEN_PF_ROUTE_OWNER_TP2; pf_exact.hpp pf_route_owner_bf16)
    R.moe_route_bf16 = pf_route_owner_bf16(pfx_, nc_, true, opt_.prefill_moe_a8, R.moe_routed);
    R.gdn_owner = K0.pf.gx_q != nullptr && (nc_ == kMaxCards || pfx_.owner_tp2 == 1);  // two cards with OWNER_TP2=1
    if (nc_ == 2) ++pfx_stats_.owner_calls;
    if (R.moe_route_bf16) ++pfx_stats_.route_owner_calls;
  }
  const int32_t *tk = R.tokens.data();

  // PLE rows of the whole chunk (host): made by pf_ple_rows when the PLE layer is next, so the host's table read runs
  // while the cards compute the layers before it. A calibration layer that is not the PLE layer skips them (an NVMe
  // gather per sample).
  R.ple_rows_due = !pf_skip_ple_;
  // Slice records (rows.hpp): position of the slice's row 0, the GDN accept count (the previous
  // slice's rows), the slot.
  pf_words_.assign(static_cast<size_t>(R.slices) * k::kSegRec, 0);
  for (int s = 0; s < R.slices; ++s) {
    int32_t *w = pf_words_.data() + static_cast<size_t>(s) * k::kSegRec;
    w[k::kSegPos] = static_cast<int32_t>(R.pos0 + 4 * s);
    w[k::kSegRope] = static_cast<int32_t>(sq.rope_delta + sq.mrope_d);  // its YaRN tier's table rows (qsa.hpp) + the M-RoPE delta (chunk start)
    w[k::kSegAccept] = s == 0 ? sq.last_rows : 4;
    w[k::kSegParity] = sq.gdn_par;
    w[k::kSegSlot] = R.slot;
  }
  // Each lane's slice records, from the lane's own first row (the lanes' GDN / QSA calls read these; the call's records
  // above stay as they are for the drafter's pass): a later lane starts as a next call would, with nothing pending to
  // replay and the GDN parity the lanes before it flipped.
  const size_t lane_words_at = pf_words_.size();
  if (mg) {
    for (const pfm::SliceRec &sr : pfm::lane_records(*mg)) {
      pf_words_.resize(pf_words_.size() + k::kSegRec, 0);
      int32_t *w = pf_words_.data() + pf_words_.size() - k::kSegRec;
      w[k::kSegPos] = static_cast<int32_t>(sr.pos);
      w[k::kSegRope] = static_cast<int32_t>(sr.rope);
      w[k::kSegAccept] = sr.accept;
      w[k::kSegParity] = sr.parity;
      w[k::kSegSlot] = sr.slot;
    }
  } else
  for (const PfRun::Lane &ln : R.lanes)
    for (int s = 0; s < (ln.m + 3) / 4; ++s) {
      pf_words_.resize(pf_words_.size() + k::kSegRec, 0);
      int32_t *w = pf_words_.data() + pf_words_.size() - k::kSegRec;
      w[k::kSegPos] = static_cast<int32_t>(R.pos0 + ln.r0 + 4 * s);
      w[k::kSegRope] = static_cast<int32_t>(sq.rope_delta + sq.mrope_d);
      w[k::kSegAccept] = s > 0 ? 4 : ln.r0 == 0 ? sq.last_rows : 0;
      w[k::kSegParity] = ln.gp0;
      w[k::kSegSlot] = R.slot;
    }
  R.cs.resize(static_cast<size_t>(nc_));  // the chunk's HC state per card, indices as the head's
  R.fetch = pf_fetch_cap_ > 0 && nc_ > 1 && R.lanes.empty() && ms_.shape.tp && m >= kPfFetchMinRows && ls_.cold[0] > 0 && !calib_cap_ && !calib_hook_;
  const int32_t *dev_ids = tk;
  if (vis_) {  // image ids -> image rows (the images this chunk or the drafter's next token names encoded first)
    if (next_after >= cfg_.vocab) vis_map(&next_after, 1, vis_tmp_);
    dev_ids = vis_map(tk, m, vis_ids_);
    if (mrope_on_ && !mg) pf_rope_rows(tk, m);  // image rows' 3-D rope (R.mrope_rows); sq.mrope_d moves to the chunk's end
  }
  {
    // Copy pageable host inputs (pf_words_, dev_ids, pf_rope_host_) and wait before launching kernels or returning,
    // so reallocation, prefill_abort(), or exception unwind can never unmap/free them while GPU DMA is queued.
    bool drained = false;
    struct DrainGuard {
      Fabric &fab;
      int nc;
      bool &done;
      ~DrainGuard() {
        if (done) return;
        for (int c = 0; c < nc; ++c) {
          try {
            fab.compute(c).wait();
          } catch (...) {
          }
        }
      }
    } guard{fab_, nc_, drained};
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(c);
      Card &K = *cards_[static_cast<size_t>(c)];
      if (lane_words_at) q.memcpy(K.pf.words, pf_words_.data(), lane_words_at * 4);
      if (pf_words_.size() > lane_words_at) q.memcpy(K.pf.lane_words, pf_words_.data() + lane_words_at, (pf_words_.size() - lane_words_at) * 4);
      q.memcpy(K.pf.ids, dev_ids, static_cast<size_t>(m) * 4);
      if (R.mrope_rows) q.memcpy(K.pf.rope_rows, pf_rope_host_.data(), static_cast<size_t>(m) * kMropeRow * 2);
    }
    for (int c = 0; c < nc_; ++c) fab_.compute(c).wait_and_throw();
    drained = true;
  }
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(c);
    Card &K = *cards_[static_cast<size_t>(c)];
    const k::HcState &hst = head_->state(c);
    k::HcState &st = R.cs[static_cast<size_t>(c)];
    st = hst;
    R.start_cur[c] = hst.cur;
    R.start_lcur[c] = hst.lcur;
    for (int i = 0; i < 2; ++i) {
      st.res[i] = K.pf.res[i];
      st.lora[i] = K.pf.lora[i];
    }
    embed_rows(q, c, K.pf.ids, m, hs_.shape.streams, st.residual());
  }
  if (pf_dprof()) R.dmarks.push_back({-1, fab_.compute(0).ext_oneapi_submit_barrier()});
  if (pf_sprof()) {
    for (int c = 0; c < nc_; ++c) {
      if (!pf_stamps_[c]) pf_stamps_[c] = static_cast<uint64_t *>(fab_.alloc(static_cast<size_t>(c), kPfStampWords * 8));
      fab_.compute(c).memset(pf_stamps_[c], 0, kPfStampWords * 8);  // a wait that never ran reads 0
      R.cal[c][0] = k::stamp(fab_.compute(c), pf_stamps_[c] + R.stamp_n[c]);
      R.cal_at[c][0] = R.stamp_n[c]++;
    }
    R.smarks.push_back({-1, R.cal_at[0][0]});
  }
  R.t_sub0 = std::chrono::steady_clock::now();
  R.tick = R.t_sub0;
  pf_mark(4);
  R.ph[4] = 0;
  pf_tr("embed.res", R.cs[0].residual(), hs_.shape.width());
}

// Finish a chunk's two-card sum after both cards' split-mode kernels. add: the MoE's shared
// term (MoeRowsScratch sy x sg).

namespace {

namespace esimd = sycl::ext::intel::esimd;
inline constexpr size_t q38_bulk_i8_row_bytes(int n_act) { return static_cast<size_t>(n_act) + static_cast<size_t>(n_act / 32) * 2u; }

struct Q38BulkArQuantK;
struct Q38BulkArWaitK;
template <bool ADD>
struct Q38BulkArDeqSumK;

sycl::event k_q38_bulk_ar_quant(sycl::queue &q, const float *part, int rows, int n_act, uint8_t *blob) {
  const int ng = n_act / 256;
  const size_t row_b = q38_bulk_i8_row_bytes(n_act);
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(ng);
  constexpr size_t kWg = 64;
  const size_t global = ((total + kWg - 1) / kWg) * kWg;
  return q.parallel_for<Q38BulkArQuantK>(sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t idx = it.get_global_id(0);
    if (idx >= total) return;
    const size_t row = idx / static_cast<size_t>(ng);
    const int g = static_cast<int>(idx % static_cast<size_t>(ng));
    const float *src = part + row * static_cast<size_t>(n_act) + static_cast<size_t>(g) * 256u;
    uint8_t *rb = blob + row * row_b;
    esimd::simd<uint8_t, 256> codes256;
    esimd::simd<bf16, 8> scales_b;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      esimd::simd<float, 64> v64 = esimd::block_load<float, 64>(src + p * 64);
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int b = p * 2 + sub;
        const esimd::simd<float, 32> v = v64.template select<32, 1>(sub * 32);
        const esimd::simd<float, 8> s8(esimd::hmax<float>(esimd::abs(v)) * (1.f / 127.f));
        const esimd::simd<bf16, 8> sb = s8;
        const esimd::simd<float, 8> sf = sb;
        const float sc = sf[0] > 0.f ? static_cast<float>(sf[0]) : 1.f;
        esimd::simd<float, 32> c = esimd::rnde<float, 32>(v * (1.f / sc));
        c = esimd::min<float, 32>(esimd::max<float, 32>(c, esimd::simd<float, 32>(-127.f)), esimd::simd<float, 32>(127.f));
        codes256.template select<32, 1>(b * 32) = esimd::convert<uint8_t>(esimd::convert<int>(c) + 127);
        scales_b[b] = static_cast<bf16>(sc);
      }
    }
    esimd::block_store<uint8_t, 256>(rb + static_cast<size_t>(g) * 256u, codes256);
    esimd::block_store<bf16, 8>(reinterpret_cast<bf16 *>(rb + static_cast<size_t>(n_act) + static_cast<size_t>(g) * 16u), scales_b);
  });
}

sycl::event k_q38_bulk_ar_wait(sycl::queue &q, uint32_t *flag, uint32_t expect, uint32_t *error) {
  return q.single_task<Q38BulkArWaitK>([=]() {
    if (*error != 0) return;
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                     sycl::access::address_space::global_space>
        a(*flag);
    uint64_t spins = 0;
    while (a.load() != expect) {
      if (++spins > (1ull << 26)) {
        *error = 1u;
        return;
      }
    }
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
  });
}

template <bool ADD>
sycl::event k_q38_bulk_ar_deq_sum(sycl::queue &q, const uint8_t *own, const uint8_t *peer, int rows, int n_act,
                                  bf16 *out, const float *add_p, const float *add_scale) {
  const int ng = n_act / 256;
  const size_t row_b = q38_bulk_i8_row_bytes(n_act);
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(ng);
  constexpr size_t kWg = 64;
  const size_t global = ((total + kWg - 1) / kWg) * kWg;
  constexpr auto kPeerUc = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                             esimd::cache_hint_L2<esimd::cache_hint::uncached>};
  return q.parallel_for<Q38BulkArDeqSumK<ADD>>(sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t idx = it.get_global_id(0);
    if (idx >= total) return;
    const size_t row = idx / static_cast<size_t>(ng);
    const int g = static_cast<int>(idx % static_cast<size_t>(ng));
    const uint8_t *ro = own + row * row_b;
    const uint8_t *rp = peer + row * row_b;
    const esimd::simd<bf16, 8> so_b =
        esimd::block_load<bf16, 8>(reinterpret_cast<const bf16 *>(ro + static_cast<size_t>(n_act) + static_cast<size_t>(g) * 16u));
    const esimd::simd<bf16, 8> sp_b =
        esimd::block_load<bf16, 8>(reinterpret_cast<const bf16 *>(rp + static_cast<size_t>(n_act) + static_cast<size_t>(g) * 16u), kPeerUc);
    esimd::simd<uint8_t, 256> co256 = esimd::block_load<uint8_t, 256>(ro + static_cast<size_t>(g) * 256u);
    esimd::simd<uint8_t, 256> cp256 = esimd::block_load<uint8_t, 256>(rp + static_cast<size_t>(g) * 256u, kPeerUc);
    bf16 *dst = out + row * static_cast<size_t>(n_act) + static_cast<size_t>(g) * 256u;
    const float sc_add = ADD ? add_scale[row] : 0.f;
    const float *ap_base = ADD ? (add_p + row * static_cast<size_t>(n_act) + static_cast<size_t>(g) * 256u) : nullptr;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      esimd::simd<bf16, 128> ob128;
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        const int b = half * 4 + sub;
        const esimd::simd<uint8_t, 32> co = co256.template select<32, 1>(b * 32);
        const esimd::simd<uint8_t, 32> cp = cp256.template select<32, 1>(b * 32);
        const esimd::simd<float, 32> fo = esimd::convert<float>(esimd::convert<int>(co) - 127) * static_cast<float>(so_b[b]);
        const esimd::simd<float, 32> fp = esimd::convert<float>(esimd::convert<int>(cp) - 127) * static_cast<float>(sp_b[b]);
        esimd::simd<float, 32> sum = fo + fp;
        if constexpr (ADD) {
          const esimd::simd<float, 32> pv = esimd::block_load<float, 32>(ap_base + static_cast<size_t>(b) * 32u);
          sum = pv * sc_add + sum;
        }
        ob128.template select<32, 1>(sub * 32) = esimd::simd<bf16, 32>(sum);
      }
      esimd::block_store<bf16, 128>(dst + static_cast<size_t>(half) * 128u, ob128);
    }
  });
}

}  // namespace

void Model::pf_bcs_allreduce_tp2(const float *part0, const float *part1, bf16 *out0, bf16 *out1, int m,
                                 const k::PairSplitAdd *add0, const k::PairSplitAdd *add1) {
  const int H = cfg_.hidden;
  if (m < 1 || m > opt_.prefill_chunk || (H % 256) != 0)
    throw std::invalid_argument("qwen38 pf_bcs_allreduce_tp2: invalid rows or hidden size");
  const float *srcs[2] = {part0, part1};
  bf16 *dsts[2] = {out0, out1};
  const k::PairSplitAdd *adds[2] = {add0, add1};
  const size_t row_b = q38_bulk_i8_row_bytes(H);
  const int L = (m >= 512) ? bcs_pf_lanes_ : 1;
  const uint32_t use = bcs_pf_use_++;
  const int par = static_cast<int>(use & 1u);
  const int ring = static_cast<int>(use % static_cast<uint32_t>(Card::Pf::kBcsEvRing));
  const uint32_t val = (use % 4094u) + 1u;
  for (int t = 0; t < L; ++t) {
    const int sr0 = (m * t) / L;
    const int sm = (m * (t + 1)) / L - sr0;
    if (sm <= 0) continue;
    for (int c = 0; c < 2; ++c) {
      Card &S = *cards_[static_cast<size_t>(c)];
      Card &P = *cards_[static_cast<size_t>(c ^ 1)];
      const size_t off = static_cast<size_t>(sr0) * row_b;
      const size_t bytes = static_cast<size_t>(sm) * row_b;
      if (use >= static_cast<uint32_t>(Card::Pf::kBcsEvRing)) S.pf.bcs_q_ev[ring][t].wait();
      sycl::event eq = k_q38_bulk_ar_quant(fab_.compute(static_cast<size_t>(c)), srcs[c] + static_cast<size_t>(sr0) * H, sm, H,
                                           S.pf.bcs_send[par] + off);
      S.pf.bcs_q_ev[ring][t] = eq;
      ze_event_handle_t ev_q = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(eq);
      ze_event_handle_t mid = S.pf.bcs_mid_ev[par][t];
      ze_event_handle_t done = S.pf.bcs_done_ev[par][t];
      zeCommandListAppendMemoryCopy(S.pf.bcs_list, P.pf.bcs_recv[par] + off, S.pf.bcs_send[par] + off, bytes, mid, 1, &ev_q);
      zeCommandListAppendMemoryCopy(S.pf.bcs_list, P.pf.bcs_flags + static_cast<size_t>(par * Card::Pf::kBcsMaxLanes + t) * 4u,
                                    S.pf.bcs_tab + static_cast<size_t>(val) * 4u, 16, done, 1, &mid);
      zeCommandListAppendBarrier(S.pf.bcs_list, nullptr, 1, &done);
      zeCommandListAppendEventReset(S.pf.bcs_list, mid);
      zeCommandListAppendEventReset(S.pf.bcs_list, done);
    }
  }
  for (int t = 0; t < L; ++t) {
    const int sr0 = (m * t) / L;
    const int sm = (m * (t + 1)) / L - sr0;
    if (sm <= 0) continue;
    for (int c = 0; c < 2; ++c) {
      Card &S = *cards_[static_cast<size_t>(c)];
      auto &q = fab_.compute(static_cast<size_t>(c));
      const size_t off = static_cast<size_t>(sr0) * row_b;
      k_q38_bulk_ar_wait(q, S.pf.bcs_flags + static_cast<size_t>(par * Card::Pf::kBcsMaxLanes + t) * 4u, val, S.pw.error);
      if (adds[c]) {
        k_q38_bulk_ar_deq_sum<true>(q, S.pf.bcs_send[par] + off, S.pf.bcs_recv[par] + off, sm, H,
                                    dsts[c] + static_cast<size_t>(sr0) * H,
                                    adds[c]->p + static_cast<size_t>(sr0) * H, adds[c]->scale + sr0);
      } else {
        k_q38_bulk_ar_deq_sum<false>(q, S.pf.bcs_send[par] + off, S.pf.bcs_recv[par] + off, sm, H,
                                     dsts[c] + static_cast<size_t>(sr0) * H, nullptr, nullptr);
      }
    }
  }
}

template <class PartOf, class OutOf>
// sent: the cards' copies already sent (pair_split_send by the producer: their events).
void Model::pf_split_sum(PartOf part_of, OutOf out_of, bool add, int kind, const sycl::event *sent) {
  const int m = pf_run_->m;
  if (nc_ < 2) throw std::logic_error("qwen38 model: the split sum needs two or four cards");
  sycl::queue *q[kMaxCards], *side[kMaxCards];
  const float *part[kMaxCards];
  bf16 *out[kMaxCards];
  k::PairSplit sp[kMaxCards];
  k::PairSplitAdd ad[kMaxCards];
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    q[c] = &fab_.compute(c);
    side[c] = sent ? &*K.pf.side : nullptr;  // under kPairSplitSendMinRows: (compute queue)
    part[c] = part_of(K);
    out[c] = out_of(K);
    sp[c] = K.pf.split;
    if (add) sp[c].bf16 = false;  // the MoE sums stay fp32 (its short calls' wire has no bf16 form: equal bits per call size)
    ad[c] = k::PairSplitAdd{K.pf.moe.sy, K.pf.moe.sg};
  }
  sycl::event prev[kMaxCards];
  if (pf_eprof())
    for (int c = 0; c < nc_; ++c) prev[c] = q[c]->ext_oneapi_submit_barrier();
  PfRun &R = *pf_run_;
  const bool spans = pf_sprof() && R.stamp_n[0] + 4 <= kPfStampWords && R.stamp_n[nc_ - 1] + 4 <= kPfStampWords;
  if (spans) {
    PfRun::SplitSpan s;
    s.kind = kind;
    for (int c = 0; c < nc_; ++c) {
      s.at[c] = R.stamp_n[c];
      sp[c].wait_span = pf_stamps_[c] + R.stamp_n[c];
      R.stamp_n[c] += 4;
    }
    R.split_span.push_back(s);
  }
  pf_split_seq_ = k::pair_split_next_seq(pf_split_seq_);
  k::PairSplitEvents ev;
  // With the producers' sends the consumer mixer takes the peer's rows late (pf_mix_rows), so the back copy runs beside
  // the card's own rows (from kPairSplitDeferMinRows).
  const bool defer = sent && m >= k::kPairSplitDeferMinRows;
  if (sent) {
    ev = k::pair_split_finish(q, side, m, cfg_.hidden, part, out, sp, pf_split_seq_, add ? ad : nullptr, defer ? k::SplitRows::deferred : k::SplitRows::all);
    for (int c = 0; c < nc_; ++c) ev.copy[c] = sent[c];
  } else {
    ev = k::pair_split_rows(q, m, cfg_.hidden, part, out, sp, pf_split_seq_, add ? ad : nullptr, side);
  }
  if (pf_eprof()) {
    PfRun::SplitRec rec{kind, ev, {}};
    for (int c = 0; c < nc_; ++c) rec.prev[c] = prev[c];
    pf_run_->split_ev.push_back(rec);
  }
  if (defer) {
    pf_run_->pend_seq = pf_split_seq_;
    pf_run_->pend_rec = pf_eprof() ? static_cast<int>(pf_run_->split_ev.size()) - 1 : -1;
    for (int c = 0; c < nc_; ++c) pf_run_->pend_span[c] = spans ? sp[c].wait_span : nullptr;
  }
}

void Model::pf_split_wait() {
  PfRun &R = *pf_run_;
  if (!R.pend_seq) return;
  for (int c = 0; c < nc_; ++c) {
    k::PairSplit sp = cards_[static_cast<size_t>(c)]->pf.split;
    sp.wait_span = R.pend_span[c];
    const sycl::event e = k::pair_split_wait(fab_.compute(c), sp, R.pend_seq);
    if (R.pend_rec >= 0) R.split_ev[static_cast<size_t>(R.pend_rec)].ev.done[c] = e;
  }
  R.pend_seq = 0;
  R.pend_rec = -1;
}

namespace {
constexpr int kPfHcPartIgpu = 512;  // pf_mix_rows: the HC row part on an integrated GPU
}  // namespace

void Model::pf_mix_rows(int c, const bf16 *block, const k::HcWeights &w, bf16 *out) {
  PfRun &R = *pf_run_;
  auto &q = fab_.compute(c);
  Card &K = *cards_[static_cast<size_t>(c)];
  k::HcState &st = R.cs[static_cast<size_t>(c)];
  if (!R.pend_seq || !block) {
    // The mixer in row parts (hc_mixer_rows_part: parts == one call, bit for bit), so each part's normed rows are still in cache
    // when its down GEMM reads them. Default: 512-row parts on an integrated GPU (Arc B390: the chunk's HC 368 -> 280 ms per 4,096
    // rows, the 2,048-row down GEMM read its 32 MiB of normed rows back from memory at 5.5 TF/s), one call elsewhere.
    // XEN_PF_HC_PART=N overrides (0 = one call).
    static const int hc_part = [this] {
      const char *v = util::env_value("XEN_PF_HC_PART");
      if (v) return std::max(0, std::atoi(v));
      return card_integrated(fab_.ze_device(0)) ? kPfHcPartIgpu : 0;
    }();
    if (hc_part > 0 && R.m > hc_part) {
      for (int r0 = 0; r0 < R.m; r0 += hc_part) k::hc_mixer_rows_part(q, hs_.shape, r0, std::min(R.m, r0 + hc_part), st, block, w, K.pf.hc, out);
      k::hc_mixer_rows_flip(st, w);
      return;
    }
    k::hc_mixer_rows(q, hs_.shape, R.m, st, block, w, K.pf.hc, out);
    return;
  }
  // block's own rows are this card's sum (ordered on q); the peer's arrive by its back copy
  int lo = 0, hi = 0;
  k::pair_split_owner_rows(c, R.m, &lo, &hi, nc_);
  k::hc_mixer_rows_part(q, hs_.shape, lo, hi, st, block, w, K.pf.hc, out);
  const sycl::event e = k::pair_split_wait(q, K.pf.split, R.pend_seq);
  if (R.pend_rec >= 0) R.split_ev[static_cast<size_t>(R.pend_rec)].ev.done[c] = e;
  if (lo > 0) k::hc_mixer_rows_part(q, hs_.shape, 0, lo, st, block, w, K.pf.hc, out);
  if (hi < R.m) k::hc_mixer_rows_part(q, hs_.shape, hi, R.m, st, block, w, K.pf.hc, out);
  k::hc_mixer_rows_flip(st, w);
  if (c == nc_ - 1) {  // every card waited
    R.pend_seq = 0;
    R.pend_rec = -1;
  }
}

// ---- a prefill call's rows by owner ---------------------------------------------------------------------------------
// A row belongs to one card (kernels::pair_split_owner_rows inside its lane): only that card keeps the row's streams
// (res, lora) and runs its mixers, instead of every card holding every row's streams and running every mixer on every
// row. A mixer's output is a module's input, which every card needs for its partial, so the owner copies it to the
// other cards (pf_lane_share); a module's sum is read by the owner's next mixer only, so the partials go to the owner
// and nothing comes back (SplitRows::owner). After the last layer the owners share the chunk's state (pf_owner_state)
// and the head and the drafters find every row on every card. Each row runs the same kernels on the same values: the
// same bits.
//
// Lanes: the copies take as long as they take on the cards' links, so they must not stand between two kernels. The
// call's rows therefore go through each mixer and each GDN / QSA as several calls, the lanes (a lane's rows continue
// the previous lane's exactly as a next prefill call would), and a card's queue alternates the lanes: while one lane's
// inputs or partials are on the link, the card computes the others. A lane's sum is queued right before the mixer that
// reads it. The MoE is cheaper per row the more rows a call has (rows per expert tile), so one MoE call spans several
// lanes (pf_lanes_moe) and sends each lane's partial as its own. The lane counts by call size: model.hpp kPf*.
namespace {
struct RowRange {
  int lo = 0, hi = 0;
  int rows() const { return hi - lo; }
};
// Card `card`'s rows of the lane [r0, r0 + m), as rows of the call.
RowRange lane_own_rows(int card, int cards, int r0, int m) {
  int lo = 0, hi = 0;
  k::pair_split_owner_rows(card, m, &lo, &hi, cards);
  return {r0 + lo, r0 + hi};
}
}  // namespace

// The pending call's PLE rows on the host, once: the n-gram context advances past the chunk (committed). Called where the
// PLE layer's launches (or a graph that holds them) are next: pf_start's host work then overlaps layer 0's device time
// (6-6.5 ms a 4,096-row call: the ids, the table read, the dequant into the pinned pf_ple_).
void Model::pf_ple_rows() {
  PfRun &R = *pf_run_;
  if (!R.ple_rows_due) return;
  R.ple_rows_due = false;
  const int m = R.m;
  const int32_t *tk = R.tokens.data();
  Seq &sq = seqs_[static_cast<size_t>(R.slot)];
  std::vector<int64_t> toks(static_cast<size_t>(m));
  const int32_t vocab = cfg_.vocab;  // an image (video) position's PLE n-grams see the image (video) token
  for (int r = 0; r < m; ++r) toks[static_cast<size_t>(r)] = vis_ && tk[r] >= vocab ? vis_->pad_token(tk[r]) : tk[r];  // video: <|video_pad|>
  std::vector<int64_t> ids(static_cast<size_t>(m) * ple_tab_->heads());
  std::vector<uint8_t> codes(ids.size() * ple_tab_->row_bytes());
  if (R.merged) {  // each member's rows read and advance its own slot's n-gram context
    const size_t heads = static_cast<size_t>(ple_tab_->heads());
    for (const pfm::Lane &pl : R.plan.lanes)
      ple_tab_->ids(toks.data() + pl.row0, pl.m, seqs_[static_cast<size_t>(pl.slot)].ple_ctx, ids.data() + static_cast<size_t>(pl.row0) * heads);
  } else {
    ple_tab_->ids(toks.data(), m, sq.ple_ctx, ids.data());
  }
  ple_tab_->read(ids.data(), m, codes.data());
  ple_tab_->dequant(codes.data(), m, pf_ple_);
}

int Model::pf_lane_count(int m) const {
  // the diagnostics that read a card's whole chunk state mid-call keep every row on every card
  const bool whole_state = pf_trace_ || calib_cap_ || calib_hook_ || pf_eprof();
  // Four cards; two only with XEN_PF_OWNER_TP2 (pf_exact.hpp): the same bits, but a mixer row is saved once there,
  // not three times, against the same copies (a measured A/B decides).
  return pf_owner_lanes(pf_lane_rule(), nc_, ms_.shape.tp, whole_state, m, pfx_);
}

PfLaneRule Model::pf_lane_rule() const {
  PfLaneRule r;
  r.max_cards = kMaxCards;
  r.owner_min_rows = kPfOwnerMinRows;
  r.two_lane_rows = kPfTwoLaneRows;
  r.four_lane_rows = kPfFourLaneRows;
  r.lanes_max = pf_lanes_max_ > 0 ? std::min(pf_lanes_max_, kPfLanesMax) : kPfLanesMax;  // XEN_PF_LANES_MAX caps the owner lanes (0 = as before)
  r.moe_two_call_rows = kPfMoeTwoCallRows;
  r.lane_align = kPfLaneAlign;
  return r;
}

PfExact Model::set_prefill_exact(const PfExact &want) {
  if (pf_run_) throw std::logic_error("qwen38 model: set_prefill_exact while a split prefill call is pending");
  pfx_ = pf_exact_effective(want, nc_, ms_.shape.tp, pfx_gdn_bufs_, pfx_sel_bufs_, !opt_.prefill_moe_a8);
  return pfx_;
}

// ---- the DFlash context pass off the first token's path (pf_exact.hpp PfDfCtx) ----
PfDfCtx Model::set_prefill_dfctx(const PfDfCtx &want) {
  if (pf_run_) throw std::logic_error("qwen38 model: set_prefill_dfctx while a split prefill call is pending");
  drafter_ctx_flush();  // a pass kept under the old setting goes first
  dfx_ = pf_dfctx_effective(want, dflash_ != nullptr, opt_.calib);
  return dfx_;
}

void Model::df_ctx_pass(int m, int64_t pos0, int slot, int parity, int row0, int64_t call_pos0) {
  std::vector<arch::DFlash::Lend> lend(static_cast<size_t>(nc_));
  k::PairRowsWire pw[kMaxCards];
  // In host-staged mode, route the DFlash context fc all-reduce through host-staged pair_split_rows instead of
  // pair_reduce_rows so a 4096-row / merged prompt does not emit uncached mailbox traffic.
  const bool use_split = fab_.host_staged() && nc_ > 1 && m <= cards_[0]->pf.split.rows_max &&
                         (!cards_[0]->pf.split.bf16 || cfg_.hidden % 256 == 0);
  const uint32_t split_seq = use_split ? (pf_split_seq_ = k::pair_split_next_seq(pf_split_seq_)) : 0;
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    pw[c] = K.pf.pw;  // (set at load only: the same wire whenever the pass is queued)
    pw[c].split = false;
    pw[c].send = nullptr;
    lend[static_cast<size_t>(c)] = {K.pf.xa, K.pf.xm, df_part_[c], df_ykv_[c], wire_of(pw[c]),
                                    use_split ? &K.pf.split : nullptr, split_seq};
  }
  // prefill_ctx settles the slot's deferred decode rows below its own first position; a pass of a call's later rows
  // (`ring`) settles them below the call's first position instead, as the whole call's pass would
  if (pos0 != call_pos0) dflash_->settle(slot, call_pos0);
  dflash_->prefill_ctx(m, pos0, slot, lend, parity, row0);
}

// The kept pass, queued now. Its inputs are as pf_finish left them: every model call that could write them (the
// prompt's features, the borrowed chunk buffers, the prefill wire's mailbox and parity) or read what the pass writes
// (the drafter's ring and its deferred rows) calls this first; the head reads between (the pick, the logits) touch
// neither. So the pass runs the same kernels on the same bits in the same order relative to every other access of
// them as when pf_finish queued it.
void Model::drafter_ctx_flush() {
  if (!df_kept_.armed) return;
  const DfKept d = df_kept_;
  df_kept_ = DfKept{};
  df_ctx_pass(d.m, d.pos0, d.slot, d.parity, d.row0, d.call_pos0);
  ++dfx_stats_.flushed;
}

template <class BufOf>
Model::PfShared Model::pf_shared(BufOf buf_of, size_t row_bytes) {
  PfShared set;
  set.row_bytes = row_bytes;
  for (int c = 0; c < nc_; ++c) set.bufs[c] = buf_of(*cards_[static_cast<size_t>(c)]);
  return set;
}

void Model::pf_lane_share(int lane, std::span<const PfShared> sets, std::span<const sycl::event> written, int tail) {
  PfRun::Lane &ln = pf_run_->lanes[static_cast<size_t>(lane)];
  std::vector<PfShared> at_lane(sets.begin(), sets.end());  // the lane's rows of each buffer
  std::vector<k::SplitShare> shares;
  for (PfShared &set : at_lane) {
    for (int c = 0; c < nc_; ++c) set.bufs[c] = static_cast<std::byte *>(set.bufs[c]) + static_cast<size_t>(ln.r0) * set.row_bytes;
    shares.push_back({set.bufs, set.row_bytes});
  }
  ln.share_seq = pf_split_seq_ = k::pair_split_next_seq(pf_split_seq_);
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    const sycl::event *after = written.empty() ? nullptr : &written[static_cast<size_t>(c)];
    k::pair_split_share(fab_.compute(c), &*K.pf.side, c, ln.m, shares, K.pf.lane[lane], ln.share_seq, after, tail);
  }
}

void Model::pf_lane_wait(int lane) {
  PfRun &R = *pf_run_;
  const PfRun::Lane &ln = R.lanes[static_cast<size_t>(lane)];
  const bool spans = pf_sprof() && R.stamp_n[0] + 4 <= kPfStampWords && R.stamp_n[nc_ - 1] + 4 <= kPfStampWords;
  PfRun::SplitSpan span;
  span.kind = kPfSpanShared;
  for (int c = 0; c < nc_; ++c) {
    k::PairSplit sp = cards_[static_cast<size_t>(c)]->pf.lane[lane];
    if (spans) {
      span.at[c] = R.stamp_n[c];
      sp.wait_span = pf_stamps_[c] + R.stamp_n[c];
      R.stamp_n[c] += 4;
    }
    k::pair_split_wait(fab_.compute(c), sp, ln.share_seq);
  }
  if (spans) R.split_span.push_back(span);
}

bool Model::pf_lane_sum(int lane, k::QuadOwnerSum *into) {
  PfRun &R = *pf_run_;
  PfRun::Lane &ln = R.lanes[static_cast<size_t>(lane)];
  if (ln.pend_kind < 0) return false;
  const bool moe = ln.pend_kind == 2;
  const size_t at = static_cast<size_t>(ln.r0) * cfg_.hidden;
  sycl::queue *q[kMaxCards], *side[kMaxCards];
  const float *part[kMaxCards];
  bf16 *out[kMaxCards];
  k::PairSplit sp[kMaxCards];
  k::PairSplitAdd add[kMaxCards];
  const bool spans = pf_sprof() && R.stamp_n[0] + 4 <= kPfStampWords && R.stamp_n[nc_ - 1] + 4 <= kPfStampWords;
  PfRun::SplitSpan span;
  span.kind = ln.pend_kind;
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    q[c] = &fab_.compute(c);
    side[c] = &*K.pf.side;
    part[c] = (moe ? K.pf.moe.part : ln.pend_kind == 1 ? K.pf.qsa.partial : K.pf.gdn.partial) + at;
    out[c] = (moe ? K.pf.ym : K.pf.ya) + at;
    sp[c] = K.pf.lane[lane];
    if (moe) {  // the MoE sums stay fp32; its shared expert's term joins the sum
      sp[c].bf16 = false;
      add[c] = k::PairSplitAdd{K.pf.moe.sy + at, K.pf.moe.sg + ln.r0};
    }
    if (spans) {
      span.at[c] = R.stamp_n[c];
      sp[c].wait_span = pf_stamps_[c] + R.stamp_n[c];
      R.stamp_n[c] += 4;
    }
  }
  if (spans) R.split_span.push_back(span);
  if (into) {
    for (int c = 0; c < nc_; ++c) into[c] = k::pair_split_owner_sum(ln.m, cfg_.hidden, part[c], out[c], sp[c], ln.pend_seq, moe ? &add[c] : nullptr);
  } else {
    k::pair_split_finish(q, side, ln.m, cfg_.hidden, part, out, sp, ln.pend_seq, moe ? add : nullptr, k::SplitRows::owner);
  }
  ln.pend_kind = -1;
  return true;
}

void Model::pf_lane_mixers(int layer, PfMixer which) {
  PfRun &R = *pf_run_;
  const int H = cfg_.hidden, W = hs_.shape.width();
  const bool attention = which == PfMixer::attention;
  // the block the mixer combines: the previous module's sum (none before the first layer; the PLE block combined its own)
  const bool has_block = !attention || (layer > 0 && layer != ps_.layer);
  const int feature = attention && dflash_ ? df_feat_at_[static_cast<size_t>(layer)] : -1;  // a drafter feature
  auto weights_of = [&](int c) -> const k::HcWeights & { return attention ? hs_.attn[c][layer] : hs_.mlp[c][layer]; };
  // The block's pending sum (the previous module's: the MoE's into ym, GDN / QSA's into ya) made by the mixer's first
  // launch, which waits for the other cards' partials itself: two launches less a lane, the same bits.
  const bool sum_in_mixer = has_block && nc_ == kMaxCards && k::hc_sum_norm_supported(hs_.shape);  // (a four-card sum: pair_split_owner_sum)
  for (int j = 0; j < static_cast<int>(R.lanes.size()); ++j) {
    const PfRun::Lane &ln = R.lanes[static_cast<size_t>(j)];
    k::QuadOwnerSum block_sum[kMaxCards];
    const bool sum_taken = pf_lane_sum(j, sum_in_mixer ? block_sum : nullptr) && sum_in_mixer;
    sycl::event written[kMaxCards];  // per card: its last kernel that writes the rows shared below
    for (int c = 0; c < nc_; ++c) {
      Card &K = *cards_[static_cast<size_t>(c)];
      const RowRange own = lane_own_rows(c, nc_, ln.r0, ln.m);
      const k::HcState &st = R.cs[static_cast<size_t>(c)];
      const bf16 *block = has_block ? (attention ? K.pf.ym : K.pf.ya) : nullptr;
      written[c] = k::hc_mixer_rows_part(fab_.compute(c), hs_.shape, own.lo, own.hi, st, block, weights_of(c), K.pf.hc, attention ? K.pf.xa : K.pf.xm,
                                         sum_taken ? &block_sum[c] : nullptr)
                       .up;
      // the feature = the streams' mean: the card's own rows of the whole mean into pf.ya (free until this layer's
      // GDN / QSA sum), shared below; pf_lane_attention then takes each card's columns of it
      if (feature >= 0 && !df_feat_xa_)
        written[c] = k::df_mean_cols(fab_.compute(c), own.rows(), st.residual() + static_cast<size_t>(own.lo) * W, hs_.shape.streams, H, 0,
                                     K.pf.ya + static_cast<size_t>(own.lo) * H, H, 0, H);
    }
    if (!attention && R.moe_routed) {
      for (int c = 0; c < nc_; ++c) {
        const RowRange own = lane_own_rows(c, nc_, ln.r0, ln.m);
        written[c] = pf_moe_route_own(c, own.lo, own.hi, layer);
      }
      const std::array<PfShared, 4> sets = pf_moe_route_sets();
      pf_lane_share(j, sets, std::span<const sycl::event>(written, static_cast<size_t>(nc_)));
      continue;
    }
    if (!attention && R.moe_route_bf16) {  // the W4A16 MoE's router + top-k on the owner, shared with the bf16 row
      for (int c = 0; c < nc_; ++c) {
        const RowRange own = lane_own_rows(c, nc_, ln.r0, ln.m);
        if (own.rows() > 0) written[c] = pf_moe_route_own(c, own.lo, own.hi, layer, false);
      }
      const std::array<PfShared, 3> sets = pf_moe_route_bf16_sets();
      pf_lane_share(j, sets, std::span<const sycl::event>(written, static_cast<size_t>(nc_)));
      continue;
    }
    const size_t row_bytes = static_cast<size_t>(H) * sizeof(bf16);
    std::vector<PfShared> sets;
    if (attention && R.gdn_owner && !cfg_.full_attention[layer]) {  // a GDN layer: its input by owner
      for (int c = 0; c < nc_; ++c) {
        const RowRange own = lane_own_rows(c, nc_, ln.r0, ln.m);
        if (own.rows() > 0) written[c] = pf_gdn_owner_inputs(c, own.lo, own.hi, layer);
      }
      const std::array<PfShared, 3> gx = pf_gdn_owner_sets();
      sets.assign(gx.begin(), gx.end());
    } else {
      sets.push_back(attention ? pf_shared([](Card &K) { return K.pf.xa; }, row_bytes) : pf_shared([](Card &K) { return K.pf.xm; }, row_bytes));
    }
    if (feature >= 0 && !df_feat_xa_) sets.push_back(pf_shared([](Card &K) { return K.pf.ya; }, row_bytes));
    // the attention-input tap: a GDN layer by owner shares only its int8 rows; the feature needs every row's xa
    if (feature >= 0 && df_feat_xa_ && attention && R.gdn_owner && !cfg_.full_attention[layer])
      sets.push_back(pf_shared([](Card &K) { return K.pf.xa; }, row_bytes));
    pf_lane_share(j, sets, std::span<const sycl::event>(written, static_cast<size_t>(nc_)));
  }
  for (int c = 0; c < nc_; ++c) k::hc_mixer_rows_flip(R.cs[static_cast<size_t>(c)], weights_of(c));
}

// The MoE's routing and int8 input of the card's own rows (the rows' places in the chunk-sized scratch: pf_lanes_moe
// reads them there). a8 false: the routing only (logits, ids, topw, sg), the router on the bf16 rows as
// moe_rows' own router launch reads them. Returns the last launch's event (what pf_lane_share copies after).
sycl::event Model::pf_moe_route_own(int c, int lo, int hi, int layer, bool a8) {
  Card &K = *cards_[static_cast<size_t>(c)];
  const k::MoeEvents e = k::moe_rows_route(fab_.compute(c), ms_.shape_of(c), lo, hi, K.pf.xm, ms_.w[c][layer], K.pf.moe, a8);
  return e.route;
}

// The GDN layers' input by owner: card c's own rows [lo, hi) of the attention mixer's output (pf.xa), quantised per row
// as the qkvz GEMM's W8A8 would (pf_a8_quantize) and dotted with every card's a | b (gdn_rows_ab over the stacked
// weights, card s's heads at columns s ab_n of a row), at the rows' places in the chunk. A row's bits depend neither on
// the card that makes them nor on the rows beside it, so each card's gdn_rows reads the bits it would have made.
// Returns the last launch's event.
sycl::event Model::pf_gdn_owner_inputs(int c, int lo, int hi, int layer) {
  Card &K = *cards_[static_cast<size_t>(c)];
  auto &q = fab_.compute(c);
  const int H = cfg_.hidden, rows = hi - lo, abn = gs_.shape_of(0).ab_n();
  const size_t r = static_cast<size_t>(lo);
  const bf16 *x = K.pf.xa + r * H;
  k::PfA8 a8{K.pf.gx_q + r * H, K.pf.gx_s + r, true};
  k::pf_a8_quantize(q, rows, x, H, H, a8);
  // every card's heads in one launch: the stacked weights as one card's of all heads (a = the stack, b = its second
  // half: row j of either at j x hidden); a dot's bits do not depend on its neighbours
  k::GdnShape all = gs_.shape;
  all.cards = 1, all.card = 0;
  k::GdnWeights w;
  w.a = K.pf.gx_w[static_cast<size_t>(layer)];
  w.b = w.a + static_cast<size_t>(all.vh()) * H;
  return k::gdn_rows_ab(q, all, rows, x, w, K.pf.gx_ab + r * nc_ * abn, nc_ * abn);
}

// What a row's owner shares of a GDN layer's input instead of its bf16 row: the int8 row and its scale, every card's
// a | b dots.
std::array<Model::PfShared, 3> Model::pf_gdn_owner_sets() {
  const size_t H = static_cast<size_t>(cfg_.hidden), abn = static_cast<size_t>(gs_.shape_of(0).ab_n());
  return {pf_shared([](Card &C) { return C.pf.gx_q; }, H), pf_shared([](Card &C) { return C.pf.gx_s; }, sizeof(float)),
          pf_shared([](Card &C) { return C.pf.gx_ab; }, static_cast<size_t>(nc_) * abn * sizeof(float))};
}

// What a row's owner shares of the MoE input instead of its bf16 row: the int8 row and its group scales, the top-k ids
// and weights (the shared expert's gate stays with the owner, which alone adds the shared term).
std::array<Model::PfShared, 4> Model::pf_moe_route_sets() {
  const int H = cfg_.hidden, K = cfg_.topk;
  return {pf_shared([](Card &C) { return C.pf.moe.xq; }, static_cast<size_t>(H)),
          pf_shared([](Card &C) { return C.pf.moe.xs; }, static_cast<size_t>(H / k::kMoeXGroup) * sizeof(float)),
          pf_shared([](Card &C) { return C.pf.moe.ids; }, static_cast<size_t>(K) * sizeof(int32_t)),
          pf_shared([](Card &C) { return C.pf.moe.topw; }, static_cast<size_t>(K) * sizeof(float))};
}

// (two cards, W4A16): what a row's owner shares of the MoE input - the bf16 row (the routed experts read every
// row of it), the top-k ids and weights (the shared gate stays with the owner, as above).
std::array<Model::PfShared, 3> Model::pf_moe_route_bf16_sets() {
  const int H = cfg_.hidden, K = cfg_.topk;
  return {pf_shared([](Card &C) { return C.pf.xm; }, static_cast<size_t>(H) * sizeof(bf16)),
          pf_shared([](Card &C) { return C.pf.moe.ids; }, static_cast<size_t>(K) * sizeof(int32_t)),
          pf_shared([](Card &C) { return C.pf.moe.topw; }, static_cast<size_t>(K) * sizeof(float))};
}

// PF_FUSED: the attention module of one GROUP lane: the group's members' rows (contiguous) go through the module's
// row-wise stages once (the GDN qkvz GEMM, the out GEMM and its split send; the QSA qkv / idx projections, the pair combine and
// the o stage) and through the per-sequence stages one member after the other, each on its own slot's state and position, with
// the member's own slice records. One comm lane per group: a sum, a share and a wait per module instead of one per prompt.
// The bits are a member's lone call's: nothing in a member's stages reads another member's rows (the scratch the members share is
// rewritten in order on the card's queue; what the group's out stage reads, the y / attn rows, sits at the member's offset).
void Model::pf_group_attention(int lane, int layer) {
  PfRun &R = *pf_run_;
  PfRun::Lane &ln = R.lanes[static_cast<size_t>(lane)];
  const pfm::Group &G = R.groups[static_cast<size_t>(lane)];
  const int H = cfg_.hidden;
  const size_t at = static_cast<size_t>(ln.r0) * H;
  pf_lane_wait(lane);
  if (dflash_ && df_feat_at_[static_cast<size_t>(layer)] >= 0)
    for (int c = 0; c < nc_; ++c)
      dflash_->capture(c, fab_.compute(c), df_feat_at_[static_cast<size_t>(layer)],
                       (df_feat_xa_ ? cards_[static_cast<size_t>(c)]->pf.xa : cards_[static_cast<size_t>(c)]->pf.ya) + at, ln.m,
                       dflash_->prefill_features(c) + static_cast<size_t>(ln.r0) * dflash_->feat_cols());
  ln.pend_seq = pf_split_seq_ = k::pair_split_next_seq(pf_split_seq_);
  ln.pend_kind = cfg_.full_attention[layer] ? 1 : 0;
  k::PairSplitSend send[kMaxCards];
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    auto &q = fab_.compute(c);
    k::PairRowsWire pw = K.pf.pw;
    pw.split = true;
    send[c] = {&*K.pf.side, &K.pf.lane[lane], ln.pend_seq};
    pw.send = &send[c];
    if (!cfg_.full_attention[layer]) {
      const k::GdnState &g = K.gst[static_cast<size_t>(layer)];
      const k::GdnShape gsh = gs_.shape_of(c);
      const k::GdnWeights &gw = gs_.w[c][layer];
      k::GdnRowsScratch sc = K.pf.gdn;
      sc.partial += at;
      sc.trace = stage_trace(fab_, c, R.gdn_trace);
      if (R.gdn_owner) sc.x8 = k::PfA8{K.pf.gx_q + at, K.pf.gx_s + ln.r0, true, true};
      k::gdn_rows_qkvz(q, gsh, ln.m, K.pf.xa + at, gw, sc);  // the group's rows once
      sc.x8 = {};  // qkvz already ran above; per-member gdn_rows expects !sc.x8.ready when sc.qkvz_ready
      const size_t ldy = static_cast<size_t>(gw.qkvz.n), VW = static_cast<size_t>(gsh.val_w());
      const int abn = gsh.ab_n();
      for (int i = G.mem0; i < G.mem1; ++i) {
        const PfRun::Lane &mb = R.members[static_cast<size_t>(i)];
        const size_t rel = static_cast<size_t>(mb.r0 - ln.r0), slot = static_cast<size_t>(mb.slot);
        const int32_t *words = K.pf.lane_words + static_cast<size_t>(mb.w0) * k::kSegRec;
        k::GdnRowsState rs;
        rs.S = g.S + slot * g.slot_S;
        rs.win_in = g.win[mb.gp0 ^ 1] + slot * g.slot_win;
        rs.win_out = g.win[mb.gp0] + slot * g.slot_win;
        rs.log_y = g.y[mb.gp0 ^ 1] + slot * g.slot_y;
        rs.log_ab = g.ab[mb.gp0 ^ 1] + slot * g.slot_ab;
        rs.accept = words + k::kSegAccept;
        rs.pos = opt_.gdn_scan ? static_cast<int>(mb.pos) : -1;
        k::GdnRowsScratch ms = sc;
        ms.yq += rel * ldy;  // the member's rows of the group's qkvz
        if (ms.yq16) ms.yq16 += rel * ldy;
        ms.y += rel * VW;    // and of the gated rows the group's out stage reads
        if (R.gdn_owner) {   // the member's rows of the owners' a | b dots (stride nc_ * abn)
          ms.ab_in = K.pf.gx_ab + (static_cast<size_t>(mb.r0) * nc_ + static_cast<size_t>(c)) * abn;
          ms.ab_ld = nc_ * abn;
        }
        ms.qkvz_ready = true;
        ms.out_later = true;
        k::gdn_rows(q, gsh, mb.m, K.pf.xa + at + rel * H, gw, rs, ms, wire_of(pw), pf_pair_parity_, K.pf.ya + at + rel * H);
      }
      k::gdn_rows_out(q, gsh, ln.m, gw, sc, wire_of(pw), pf_pair_parity_, K.pf.ya + at);
    } else {
      k::QsaRowsScratch sc = K.pf.qsa;
      sc.partial += at;
      sc.trace = stage_trace(fab_, c, R.qsa_trace);
      if (sc.pair.inbox) {
        const size_t pw0 = static_cast<size_t>(ln.r0) * qs_.shape.hq() * k::kQsaPairWords;
        sc.pend += pw0;
        sc.pair.inbox += pw0;
        sc.pair.peer_inbox += pw0;
        sc.pair_parity = pf_kv_parity_;
      }
      std::vector<k::QsaMember> mem;
      for (int i = G.mem0; i < G.mem1; ++i) {
        const PfRun::Lane &mb = R.members[static_cast<size_t>(i)];
        mem.push_back({mb.r0 - ln.r0, mb.m, K.pf.lane_words + static_cast<size_t>(mb.w0) * k::kSegRec, mb.pos});
      }
      k::qsa_rows(q, qs_.shape_of(c), ln.m, K.pf.xa + at, qs_.w[c][layer], K.qc[static_cast<size_t>(layer)], K.rope, mem[0].words, k::kSegRec, mem[0].pos0,
                  K.qsc, sc, wire_of(pw), pf_pair_parity_, K.pf.ya + at, std::nullopt, mem);
    }
  }
  pf_pair_parity_ ^= 1;
  if (cfg_.full_attention[layer]) pf_kv_parity_ ^= 1;
}

void Model::pf_lane_attention(int lane, int layer) {
  PfRun &R = *pf_run_;
  if (R.fused) return pf_group_attention(lane, layer);
  PfRun::Lane &ln = R.lanes[static_cast<size_t>(lane)];
  const int H = cfg_.hidden;
  const size_t at = static_cast<size_t>(ln.r0) * H, slot = static_cast<size_t>(ln.slot);  // (the lane's own slot and position)
  pf_lane_wait(lane);
  if (dflash_ && df_feat_at_[static_cast<size_t>(layer)] >= 0)  // each card's columns of the feature, from every row's mean
    for (int c = 0; c < nc_; ++c)
      dflash_->capture(c, fab_.compute(c), df_feat_at_[static_cast<size_t>(layer)],
                       (df_feat_xa_ ? cards_[static_cast<size_t>(c)]->pf.xa : cards_[static_cast<size_t>(c)]->pf.ya) + at, ln.m,
                       dflash_->prefill_features(c) + static_cast<size_t>(ln.r0) * dflash_->feat_cols());
  ln.pend_seq = pf_split_seq_ = k::pair_split_next_seq(pf_split_seq_);
  ln.pend_kind = cfg_.full_attention[layer] ? 1 : 0;
  // The QSA indexer by owner rows on four cards: each card scores and selects its own rows of the lane and shares their
  // selection (sel, sel_n), instead of every card selecting every row (the same bits: a row's top-512 depends only on
  // its own scores). Only where a select runs: the lane's last row past 512 complete blocks.
  // two cards with XEN_PF_SEL_OWNER_TP2 (their selection flag lines set up at load)
  const bool sel_owner = cfg_.full_attention[layer] && pf_sel_by_owner(pf_lane_rule(), nc_, pfx_) && (ln.pos + ln.m) / k::kQsaCompress > k::kQsaTopBlocks;
  if (sel_owner && nc_ == 2) ++pfx_stats_.sel_owner_lanes;
  const uint32_t sel_seq = sel_owner ? (pf_split_seq_ = k::pair_split_next_seq(pf_split_seq_)) : 0;
  k::PairSplitSend send[kMaxCards];
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    k::PairRowsWire pw = K.pf.pw;
    pw.split = true;
    send[c] = {&*K.pf.side, &K.pf.lane[lane], ln.pend_seq};
    pw.send = &send[c];
    const int32_t *words = K.pf.lane_words + static_cast<size_t>(ln.w0) * k::kSegRec;  // the lane's first slice record
    if (!cfg_.full_attention[layer]) {
      // GDN over the lane: replays the previous step's pending rows (the call's first lane only), commits through its last row
      const k::GdnState &g = K.gst[static_cast<size_t>(layer)];
      k::GdnRowsState rs;
      rs.S = g.S + slot * g.slot_S;
      rs.win_in = g.win[ln.gp0 ^ 1] + slot * g.slot_win;
      rs.win_out = g.win[ln.gp0] + slot * g.slot_win;  // what the slot's next parity (gp0 ^ 1) reads
      rs.log_y = g.y[ln.gp0 ^ 1] + slot * g.slot_y;
      rs.log_ab = g.ab[ln.gp0 ^ 1] + slot * g.slot_ab;
      rs.accept = words + k::kSegAccept;
      rs.pos = opt_.gdn_scan ? static_cast<int>(ln.pos) : -1;
      k::GdnRowsScratch sc = K.pf.gdn;
      sc.partial += at;  // the lane's own rows of the partial: its sum runs after the other lanes' modules
      sc.trace = stage_trace(fab_, c, R.gdn_trace);
      if (R.gdn_owner) {  // the lane's rows as their owners made them (pf_gdn_owner_inputs): x is not read
        const int abn = gs_.shape_of(c).ab_n();
        sc.x8 = k::PfA8{K.pf.gx_q + at, K.pf.gx_s + ln.r0, true, true};
        sc.ab_in = K.pf.gx_ab + (static_cast<size_t>(ln.r0) * nc_ + static_cast<size_t>(c)) * abn;
        sc.ab_ld = nc_ * abn;
      }
      k::gdn_rows(fab_.compute(c), gs_.shape_of(c), ln.m, K.pf.xa + at, gs_.w[c][layer], rs, sc, wire_of(pw), pf_pair_parity_, K.pf.ya + at);
    } else {
      k::QsaRowsScratch sc = K.pf.qsa;
      sc.partial += at;
      sc.trace = stage_trace(fab_, c, R.qsa_trace);
      if (sc.pair.inbox) {  // the KV split by tokens: the lane's rows of the call's merge states and mailbox
        const size_t pw0 = static_cast<size_t>(ln.r0) * qs_.shape.hq() * k::kQsaPairWords;
        sc.pend += pw0;
        sc.pair.inbox += pw0;
        sc.pair.peer_inbox += pw0;  // (rows_max stays the parities' stride; the lane's rows end inside it)
        sc.pair_parity = pf_kv_parity_;
      }
      std::function<void(const sycl::event *)> between;
      if (sel_owner) {
        // the lane's rows of sel / sel_n (a peer's share lands there while this card may still read the lane before)
        const size_t sel_at = static_cast<size_t>(ln.r0);
        sc.sel += sel_at * k::kQsaTopBlocks;
        sc.sel_n += sel_at;
        const RowRange own = lane_own_rows(c, nc_, 0, ln.m);
        sc.sel_lo = own.lo / k::kQsaRows * k::kQsaRows;
        sc.sel_hi = std::min(ln.m, (own.hi + k::kQsaRows - 1) / k::kQsaRows * k::kQsaRows);
        between = [this, c, lane, sel_at, sel_seq, m = ln.m](const sycl::event *after) {
          Card &Kc = *cards_[static_cast<size_t>(c)];
          const PfShared sets[] = {pf_shared([&](Card &X) { return X.pf.qsa.sel + sel_at * k::kQsaTopBlocks; }, k::kQsaTopBlocks * sizeof(int32_t)),
                                   pf_shared([&](Card &X) { return X.pf.qsa.sel_n + sel_at; }, sizeof(int32_t))};
          const k::SplitShare shares[] = {{sets[0].bufs, sets[0].row_bytes}, {sets[1].bufs, sets[1].row_bytes}};
          k::pair_split_share(fab_.compute(c), &*Kc.pf.side, c, m, shares, Kc.pf.sel[lane], sel_seq, after);
          k::pair_split_wait(fab_.compute(c), Kc.pf.sel[lane], sel_seq);
        };
        sc.between = &between;
      }
      k::QsaShape qsh = qs_.shape_of(c);
      if (R.mrope_rows) qsh.rope_rows = K.pf.rope_rows + static_cast<size_t>(ln.r0) * kMropeRow;  // the lane's rows of the chunk's rope rows
      k::qsa_rows(fab_.compute(c), qsh, ln.m, K.pf.xa + at, qs_.w[c][layer], K.qc[static_cast<size_t>(layer)], K.rope, words, k::kSegRec,
                  ln.pos, K.qsc, sc, wire_of(pw), pf_pair_parity_, K.pf.ya + at);
    }
  }
  pf_pair_parity_ ^= 1;
  if (cfg_.full_attention[layer]) pf_kv_parity_ ^= 1;
}

void Model::pf_lanes_moe(int lane0, int count, int layer) {
  PfRun &R = *pf_run_;
  const int per = ms_.shape.per_card(), r0 = R.lanes[static_cast<size_t>(lane0)].r0;
  const size_t at = static_cast<size_t>(r0) * cfg_.hidden;
  int m = 0;
  for (int j = lane0; j < lane0 + count; ++j) {
    PfRun::Lane &ln = R.lanes[static_cast<size_t>(j)];
    pf_lane_wait(j);
    ln.pend_seq = pf_split_seq_ = k::pair_split_next_seq(pf_split_seq_);
    ln.pend_kind = 2;
    m += ln.m;
  }
  k::PairSplitSend send[kMaxCards][kPfLaneBufs];
  k::PairSplit fp32_split[kMaxCards][kPfLaneBufs];
  k::MoeSplitPart parts[kMaxCards][kPfLaneBufs];
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    k::MoeWeights w = ms_.w[c][layer];
    w.blobs = K.tab + static_cast<size_t>(layer) * per;
    if (K.cold) w.cold = K.cold + static_cast<size_t>(layer) * per;  // cold-expert staging
    k::MoeRowsWire mw = K.pf.mw;
    mw.split = true;
    mw.shared_own_rows = true;  // a lane's sum adds the shared term on its own rows only
    for (int i = 0; i < count; ++i) {
      const PfRun::Lane &ln = R.lanes[static_cast<size_t>(lane0 + i)];
      fp32_split[c][i] = K.pf.lane[lane0 + i];
      fp32_split[c][i].bf16 = false;  // fp32 MoE sums
      send[c][i] = {&*K.pf.side, &fp32_split[c][i], ln.pend_seq};
      parts[c][i] = {ln.r0 - r0, ln.m, &send[c][i]};
    }
    mw.parts = std::span<const k::MoeSplitPart>(parts[c], static_cast<size_t>(count));
    mw.routed = R.moe_routed || R.moe_route_bf16;  // (W4A16 routed by owner, the bf16 x shared)
    // Per-row buffers at the rows' places in the chunk: what the lanes' sums read later (the partial, the shared term)
    // and what the rows' owners routed and shared before the call (pf_lane_mixers).
    k::MoeRowsScratch sc = K.pf.moe;
    const size_t rows = static_cast<size_t>(r0);
    sc.part += at;
    sc.sy += at;
    sc.sg += rows;
    sc.logits += rows * ms_.w[c][layer].router.n;
    sc.ids += rows * cfg_.topk;
    sc.topw += rows * cfg_.topk;
    sc.xq += at;
    sc.xs += rows * (cfg_.hidden / k::kMoeXGroup);
    k::moe_rows(fab_.compute(c), ms_.shape_of(c), m, K.pf.xm + at, w, sc, wire_of(mw), pf_moe_parity_, K.pf.ym + at, opt_.prefill_moe_a8);
  }
  pf_moe_parity_ ^= 1;
}

// Each owner range (>= kPfOwnerMinRows / kMaxCards rows) holds a neighbour's conv window and, the last one, the ring's rows.
static_assert(k::kPleRing >= k::kPleDil * (k::kPleTaps - 1) && k::kPleRing * kMaxCards <= kPfOwnerMinRows, "PLE tail rows by owner");

void Model::pf_owner_ple(int layer) {
  PfRun &R = *pf_run_;
  if (R.merged) {  // a merged call keeps the every-card PLE block below (one member per slot's ring and position)
    // Every member's rows on every card, each on its own slot's ring and position (the conv reads the rows BEFORE a
    // row: never a neighbour member's), so every card needs every row's streams first: before the first layer the
    // embeddings (every card has them), later the owners share the chunk's state.
    if (layer > 0) pf_owner_state();
    pf_ple_rows();
    const size_t Wr = static_cast<size_t>(hs_.shape.width());
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(c);
      Card &K = *cards_[static_cast<size_t>(c)];
      k::HcState &st = R.cs[static_cast<size_t>(c)];
      if (layer > 0) k::hc_combine(q, hs_.shape, R.m, st, K.pf.ym);
      for (const PfRun::Lane &ln : R.members) {  // (every member: a fused group's lane spans several)
        k::PleState pl = K.ple_st;
        pl.ring += static_cast<size_t>(ln.slot) * pl.slot_elems;
        k::ple_rows(q, ps_.shape, ln.m, ln.pos, reinterpret_cast<const bf16 *>(pf_ple_) + static_cast<size_t>(ln.r0) * ps_.shape.emb, ps_.w[c], pl, K.pf.ple,
                    st.residual() + static_cast<size_t>(ln.r0) * Wr);
      }
    }
    pf_mark(1);
    return;
  }
  // Each row on its owner, as the mixers: the pending combine and the block's kv GEMM and gate on the card's own rows
  // (the rows' residual streams live there), then each owner's last rows of conv inputs to every card (a row's conv
  // reads the 9 inputs before it, and the ring takes the chunk's last kPleRing), then the conv on the own rows. The same
  // bits as the block on every row: each row's arithmetic is its own (the kv GEMM's rows do not depend on the call).
  const int lanes = static_cast<int>(R.lanes.size());
  if (layer > 0)
    for (int j = 0; j < lanes; ++j) pf_lane_sum(j);
  pf_ple_rows();
  const bf16 *emb = reinterpret_cast<const bf16 *>(pf_ple_);
  const int C = ps_.shape.width();
  for (int j = 0; j < lanes; ++j) {
    const PfRun::Lane &ln = R.lanes[static_cast<size_t>(j)];
    sycl::event gated[kMaxCards];
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(c);
      Card &K = *cards_[static_cast<size_t>(c)];
      const RowRange own = lane_own_rows(c, nc_, ln.r0, ln.m);
      k::HcState st = R.cs[static_cast<size_t>(c)];  // each lane's rows from the same buffers (the flip after every lane)
      if (layer > 0) k::hc_combine_at(q, hs_.shape, k::RowRange{own.lo, own.hi}, st, K.pf.ym);
      gated[c] = k::ple_rows_gate(q, ps_.shape, own.lo, own.hi, emb, ps_.w[c], K.pf.ple, st.residual()).gate;
    }
    const PfShared x = pf_shared([](Card &K) { return K.pf.ple.x; }, static_cast<size_t>(C) * sizeof(bf16));
    pf_lane_share(j, std::span<const PfShared>(&x, 1), std::span<const sycl::event>(gated, static_cast<size_t>(nc_)), k::kPleRing);
  }
  if (layer > 0)
    for (int c = 0; c < nc_; ++c) R.cs[static_cast<size_t>(c)].cur ^= 1;
  for (int j = 0; j < lanes; ++j) pf_lane_wait(j);
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(c);
    Card &K = *cards_[static_cast<size_t>(c)];
    k::PleState ps = K.ple_st;
    ps.ring += static_cast<size_t>(R.slot) * ps.slot_elems;
    for (int j = 0; j < lanes; ++j) {
      const PfRun::Lane &ln = R.lanes[static_cast<size_t>(j)];
      const RowRange own = lane_own_rows(c, nc_, ln.r0, ln.m);
      k::ple_rows_conv(q, ps_.shape, own.lo, own.hi, R.m, R.pos0, ps_.w[c], ps, K.pf.ple, R.cs[static_cast<size_t>(c)].residual(), j == lanes - 1);
    }
  }
  pf_mark(1);
}

// Every card gets every row of the chunk's state: the lanes' pending sums, then the owners' rows of the residual
// streams, the injection logits and that sum to the other cards.
void Model::pf_owner_state() {
  PfRun &R = *pf_run_;
  const k::HcState &st = R.cs[0];  // the cards' indices and strides agree (each mixer flips every card alike)
  const int cur = st.cur, lcur = st.lcur;
  const PfShared sets[] = {
      pf_shared([&](Card &K) { return K.pf.res[cur]; }, static_cast<size_t>(hs_.shape.width()) * sizeof(bf16)),
      pf_shared([&](Card &K) { return K.pf.lora[lcur]; }, static_cast<size_t>(st.lora_ld) * sizeof(float)),
      pf_shared([](Card &K) { return K.pf.ym; }, static_cast<size_t>(cfg_.hidden) * sizeof(bf16)),  // the last layer's pending sum
  };
  for (int j = 0; j < static_cast<int>(R.lanes.size()); ++j) {
    pf_lane_sum(j);
    pf_lane_share(j, sets);
  }
  for (int j = 0; j < static_cast<int>(R.lanes.size()); ++j) pf_lane_wait(j);
}

void Model::pf_layers_owner(int count) {
  PfRun &R = *pf_run_;
  const int L = cfg_.layers, lanes = static_cast<int>(R.lanes.size());
  const int l_end = std::min(L, R.l + count);
  for (; R.l < l_end; ++R.l) {
    const int l = R.l;
    if (l == ps_.layer) pf_owner_ple(l);
    pf_lane_mixers(l, PfMixer::attention);
    pf_mark(0);
    for (int j = 0; j < lanes; ++j) pf_lane_attention(j, l);
    pf_mark(cfg_.full_attention[l] ? 2 : 5);
    pf_lane_mixers(l, PfMixer::mlp);
    pf_mark(0);
    for (int j = 0; j < lanes; j += R.moe_lanes) pf_lanes_moe(j, std::min(R.moe_lanes, lanes - j), l);
    pf_mark(3);
  }
  if (R.l == L) {
    pf_owner_state();
    if (pf_sprof()) R.sub_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - R.t_sub0).count();
  }
}

// The layer-ahead fetch: the cards' blob tables and cold flags as they stand (the compute queue drained: the lending's
// and the exchange's updates are in, and no MoE of an earlier call still reads a buffer), then per layer the cold
// experts the ranking routes most get a buffer slot, as many as the call's compute hides the copies of (the link moves
// ~kPfFetchPer4K blobs per layer while a 4,096-row call computes a layer; more would stall the call).
void Model::pf_fetch_lists(int m) {
  const int L = cfg_.layers, per = ms_.shape.per_card();
  const size_t stride = experts_->stride(), n = static_cast<size_t>(L) * per;
  const int cap = std::min<int>(pf_fetch_cap_, static_cast<int>(static_cast<int64_t>(kPfFetchPer4K) * m / 4096));
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    auto &q = fab_.compute(c);
    q.memcpy(K.pf.htab, K.tab, n * sizeof(const uint8_t *));
    q.memcpy(K.pf.hflag, K.cold, n);
  }
  for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    for (int l = 0; l < L; ++l) {
      auto &src = K.pf.hsrc[static_cast<size_t>(l)];
      src.clear();
      const size_t e0 = static_cast<size_t>(l) * per;
      const int16_t *order = pf_fetch_order_.data() + e0;
      for (int k = 0; k < per && static_cast<int>(src.size()) < cap; ++k)
        if (const size_t e = e0 + static_cast<size_t>(order[k]); K.pf.hflag[e] == 1) {
          src.push_back(K.pf.htab[e]);
          K.pf.htab[e] = K.pf.fbuf[l % kPfFetchBufs] + (src.size() - 1) * stride;
          K.pf.hflag[e] = 0;
        }
    }
  }
}

// The bytes per card a gap's copies may take: gap 1 runs beside layer l's mixer and attention (from the previous MoE's
// sum to layer l's attention send), gap 2 beside layer l's MLP mixer and MoE (to the MoE's send). Their lengths at
// 8,192 rows on two cards (ms; measured on a probe timeline), for fewer rows the same (a 4,096-row call is link bound:
// every gap filled), for more in proportion; at the host link's rate per card while both cards fetch.
size_t Model::pf_fetch_gap(int l, int gap) const {
  constexpr double kGdnGapMs = 14, kQsaGapMs = 38, kMoeGapMs = 10, kGbPerS = 7.0;
  const double ms = gap == 2 ? kMoeGapMs : cfg_.full_attention[l] ? kQsaGapMs : kGdnGapMs;
  return static_cast<size_t>(ms * std::max(1.0, pf_run_->m / 8192.0) * kGbPerS * 1e6);
}

// The fetch's copies on every card's side queue, in the gaps between the two-card sums' copies: the card has one copy
// engine, and a send queued behind a fetch waits for it, so each gap gets as many bytes as it hides (`bytes` per card).
// Layer x's copies go to buffer x % kPfFetchBufs, whose last reader (layer x - 3's MoE) the queue's earlier copies
// already follow; the layers through `must` are queued whole (their MoE is next), none past `last`.
void Model::pf_fetch_some(size_t bytes, int must, int last) {
  PfRun &R = *pf_run_;
  const int per = ms_.shape.per_card();
  const size_t stride = experts_->stride();
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    auto &q = *K.pf.side;
    size_t left = bytes;
    while (R.fq_l[c] <= last) {
      const int l = R.fq_l[c], b = l % kPfFetchBufs;
      const auto &src = K.pf.hsrc[static_cast<size_t>(l)];
      size_t &j = R.fq_j[c];
      if (j == 0) {  // the layer's tables (no barrier on the side queue: behind one the compute queue stalls, 2.4x)
        const size_t e0 = static_cast<size_t>(l) * per;
        q.memcpy(K.pf.ftab[b], K.pf.htab + e0, static_cast<size_t>(per) * sizeof(const uint8_t *));
        R.fq_ev[c] = q.memcpy(K.pf.fflag[b], K.pf.hflag + e0, static_cast<size_t>(per));
      }
      const size_t take = l <= must ? src.size() - j : std::min(src.size() - j, left / stride);
      for (size_t i = 0; i < take; ++i) R.fq_ev[c] = q.memcpy(K.pf.fbuf[b] + (j + i) * stride, src[j + i], stride);
      j += take;
      left -= std::min(left, take * stride);
      if (j < src.size()) break;  // the gap is full
      R.fetched[c][b] = R.fq_ev[c];  // the layer's last copy (in order on the side queue)
      ++R.fq_l[c];
      j = 0;
    }
  }
}

void Model::pf_layers(int count) {
  PfRun &R = *pf_run_;
  if (!R.lanes.empty()) {
    pf_layers_owner(count);
    return;
  }
  const int L = cfg_.layers, H = cfg_.hidden, W = hs_.shape.width(), per = ms_.shape.per_card();
  const int m = R.m, slices = R.slices;
  auto slice_rows = [&](int s) { return std::min(4, m - 4 * s); };
  const int64_t pos0 = R.pos0;
  auto &cs = R.cs;
  auto rows_at = [&](bf16 *p, int s) { return p + static_cast<size_t>(s) * 4 * H; };
  const bool prof = pf_prof();
  // The chunk's two-card sums (GDN, QSA, MoE) split over the cards from kPfSplitMinRows rows (pair_split_rows: copies
  // instead of mailbox words; the same bits). The producers (GDN / QSA out projection, MoE combine) finish the peer's
  // rows first and send them on the card's side queue, so the copy runs beside their own rows (and the shared expert);
  // pf_split_sum finishes. TP1 has no two-card sum (no split, no sends); TP4 splits as TP2 (each card owns a quarter of
  // the rows; the thresholds are TP2's).
  const bool use_bcs = bcs_pf_on_ && nc_ == 2 && m >= 256 && m <= opt_.prefill_chunk && (H % 256 == 0) && cards_[0]->pf.bcs_ready && cards_[1]->pf.bcs_ready && !pf_eprof() && !pf_sprof();
  const bool split = nc_ > 1 && m >= kPfSplitMinRows, send_ok = !use_bcs && nc_ > 1 && m >= k::kPairSplitSendMinRows;
  // XEN_PF_SHARED_OWN (two cards; not with a calibration that reads every row's shared term)
  const bool shared_own = pf_shared_own_rows(pfx_, nc_, send_ok, false, calib_cap_ != nullptr || calib_hook_ != nullptr);
  if (shared_own && R.l == 0) ++pfx_stats_.shared_own_calls;
  const int l_end = std::min(L, R.l + count);
  // the layer-ahead fetch: nothing is fetched across the parts of a split call (the lending may change between them),
  // so a part starts with its first layer's fetch
  if (R.fetch) {
    pf_fetch_lists(m);
    for (int c = 0; c < nc_; ++c) R.fq_l[c] = R.l, R.fq_j[c] = 0;
    pf_fetch_some(pf_fetch_gap(R.l, 1), R.l, std::min(l_end - 1, R.l + 2));
  }
  for (; R.l < l_end; ++R.l) {
    const int l = R.l;
    const int fetch_last = std::min(l_end - 1, l + 2);  // the fetch runs up to two layers ahead (kPfFetchBufs)
    // attention mixer over the chunk (PLE first on its layer: the pending combine, then the block per slice)
    if (l == ps_.layer) pf_ple_rows();
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(c);
      Card &K = *cards_[static_cast<size_t>(c)];
      k::HcState &st = cs[static_cast<size_t>(c)];
      const bf16 *blk = l > 0 ? K.pf.ym : nullptr;
      if (l == ps_.layer) {
        if (c == 0) pf_split_wait();  // the combine and PLE's conv read every row
        if (blk) {
          k::hc_combine(q, hs_.shape, m, st, blk);
          blk = nullptr;
        }
        // the position and the slot's ring from slice 0's record (a recorded call replays at any position, any slot)
        k::ple_rows(q, ps_.shape, m, pos0, reinterpret_cast<const bf16 *>(pf_ple_), ps_.w[c], K.ple_st, K.pf.ple, st.residual(), K.pf.words);
      }
    }
    if (l == ps_.layer) pf_mark(1);
    if (pf_trace_) {
      const std::string L_ = "L" + std::to_string(l) + ".";
      if (l == ps_.layer) pf_tr(L_ + "ple.res", cs[0].residual(), W);
      if (l > 0 && l != ps_.layer) pf_tr(L_ + "ym_in", cards_[0]->pf.ym, H);
    }
    for (int c = 0; c < nc_; ++c) {
      Card &K = *cards_[static_cast<size_t>(c)];
      const bf16 *blk = l > 0 && l != ps_.layer ? K.pf.ym : nullptr;
      pf_mix_rows(c, blk, hs_.attn[c][l], K.pf.xa);
      if (dflash_ && df_feat_at_[static_cast<size_t>(l)] >= 0 && df_feat_xa_)  // the attention-input tap of every chunk row
        dflash_->capture(c, fab_.compute(c), df_feat_at_[static_cast<size_t>(l)], K.pf.xa, m, dflash_->prefill_features(c));
      else if (dflash_ && df_feat_at_[static_cast<size_t>(l)] >= 0)  // a drafter feature of every chunk row
        dflash_->capture_mean(c, fab_.compute(c), df_feat_at_[static_cast<size_t>(l)], cs[static_cast<size_t>(c)].residual(), hs_.shape.streams, m,
                              dflash_->prefill_features(c));
    }
    pf_mark(0);
    if (pf_trace_) {
      pf_tr("L" + std::to_string(l) + ".attn_mix.res", cs[0].residual(), W);
      pf_tr("L" + std::to_string(l) + ".xa", cards_[0]->pf.xa, H);
    }
    sycl::event sent[kMaxCards];  // the split's peer copies, sent by the producers
    k::PairSplitSend send[kMaxCards];
    if (!cfg_.full_attention[l]) {
      // GDN over the chunk: replays the previous step's pending rows, commits through the last row
      for (int c = 0; c < nc_; ++c) {
        Card &K = *cards_[static_cast<size_t>(c)];
        const k::GdnState &g = K.gst[static_cast<size_t>(l)];
        k::GdnRowsState rs;
        // the slot's state at the sequence's parity, and the position, from slice 0's record (its slot and parity are
        // the call's: a recorded call replays at any position, any slot)
        rs.rec = K.pf.words;
        rs.bufs = g;
        rs.accept = K.pf.words + k::kSegAccept;  // slice 0's accept = the previous step's rows
        rs.pos = opt_.gdn_scan ? static_cast<int>(R.pos0) : -1;  // chunks at absolute multiples of 64
        k::PairRowsWire pw = K.pf.pw;
        pw.split = split;
        if (send_ok) {
          send[c] = {&*K.pf.side, &K.pf.split, k::pair_split_next_seq(pf_split_seq_)};
          pw.send = &send[c];
        }
        k::GdnRowsScratch gsc = K.pf.gdn;
        gsc.trace = stage_trace(fab_, c, R.gdn_trace);
        sent[c] = k::gdn_rows(fab_.compute(c), gs_.shape_of(c), m, K.pf.xa, gs_.w[c][l], rs, gsc, wire_of(pw), pf_pair_parity_, K.pf.ya).send;
      }
      if (use_bcs) pf_bcs_allreduce_tp2(cards_[0]->pf.gdn.partial, cards_[1]->pf.gdn.partial, cards_[0]->pf.ya, cards_[1]->pf.ya, m);
      else if (split) pf_split_sum([&](Card &K) { return K.pf.gdn.partial; }, [&](Card &K) { return K.pf.ya; }, false, 0, send_ok ? sent : nullptr);
      if (R.fetch) pf_fetch_some(pf_fetch_gap(l, 2), l, fetch_last);
      pf_pair_parity_ ^= 1;
    } else {
      // QSA over the chunk: projections + two-card sum, prep, then 64-row batches of the middle
      for (int c = 0; c < nc_; ++c) {
        Card &K = *cards_[static_cast<size_t>(c)];
        k::PairRowsWire pw = K.pf.pw;
        pw.split = split;
        if (send_ok) {
          send[c] = {&*K.pf.side, &K.pf.split, k::pair_split_next_seq(pf_split_seq_)};
          pw.send = &send[c];
        }
        k::QsaRowsScratch qrs = K.pf.qsa;
        qrs.trace = stage_trace(fab_, c, R.qsa_trace);
        qrs.pair_parity = pf_kv_parity_;
        k::QsaShape qsh = qs_.shape_of(c);
        if (R.mrope_rows) qsh.rope_rows = K.pf.rope_rows;
        sent[c] = k::qsa_rows(fab_.compute(c), qsh, m, K.pf.xa, qs_.w[c][l], K.qc[static_cast<size_t>(l)], K.rope, K.pf.words, k::kSegRec, pos0, K.qsc,
                    qrs, wire_of(pw), pf_pair_parity_, K.pf.ya, R.qsa_bound).send;
      }
      if (use_bcs) pf_bcs_allreduce_tp2(cards_[0]->pf.qsa.partial, cards_[1]->pf.qsa.partial, cards_[0]->pf.ya, cards_[1]->pf.ya, m);
      else if (split) pf_split_sum([&](Card &K) { return K.pf.qsa.partial; }, [&](Card &K) { return K.pf.ya; }, false, 1, send_ok ? sent : nullptr);
      if (R.fetch) pf_fetch_some(pf_fetch_gap(l, 2), l, fetch_last);
      pf_pair_parity_ ^= 1;
      pf_kv_parity_ ^= 1;
    }
    pf_mark(cfg_.full_attention[l] ? 2 : 5);
    pf_tr("L" + std::to_string(l) + (cfg_.full_attention[l] ? ".qsa.ya" : ".gdn.ya"), cards_[0]->pf.ya, H);
    // MLP mixer over the chunk, then the MoE per 4-row slice (decode kernels)
    for (int c = 0; c < nc_; ++c) {
      Card &K = *cards_[static_cast<size_t>(c)];
      pf_mix_rows(c, K.pf.ya, hs_.mlp[c][l], K.pf.xm);
    }
    pf_mark(0);
    if (pf_trace_) {
      pf_tr("L" + std::to_string(l) + ".mlp_mix.res", cs[0].residual(), W);
      pf_tr("L" + std::to_string(l) + ".xm", cards_[0]->pf.xm, H);
    }
    if (calib_cap_ && l == calib_layer_) {  // the MoE's input, the residual, the injection logits (card 0)
      for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
      if (pf_run_->pend_seq) pf_split_wait();
      calib_capture_mix(m, cs[0], cards_[0]->pf.xm);
    }
    if (ms_.shape.tp) {
      for (int c = 0; c < nc_; ++c) {
        Card &K = *cards_[static_cast<size_t>(c)];
        k::MoeWeights w = ms_.w[c][l];
        w.blobs = K.tab + static_cast<size_t>(l) * per;
        if (K.cold) w.cold = K.cold + static_cast<size_t>(l) * per;  // cold-expert staging
        if (R.fetch) {  // the layer's fetched blobs (what was not fetched: its cold flag, for the in-call staging)
          const int b = l % kPfFetchBufs;
          fab_.compute(c).ext_oneapi_submit_barrier({R.fetched[c][b]});
          w.blobs = K.pf.ftab[b];
          w.cold = K.pf.fflag[b];
        }
        k::MoeRowsWire mw = K.pf.mw;
        mw.split = split;
        k::PairSplit msp = K.pf.split;
        msp.bf16 = false;  // fp32 MoE sums (pf_split_sum)
        if (send_ok) {
          send[c] = {&*K.pf.side, &msp, k::pair_split_next_seq(pf_split_seq_)};
          mw.send = &send[c];
        }
        // XEN_PF_SHARED_OWN: the split sum adds the shared term on each row's owner only (pf_split_sum ->
        // pair_split_finish reads PairSplitAdd at the owner's rows), so the shared expert runs on the own rows only
        mw.shared_own_rows = shared_own;
        const auto me = k::moe_rows(fab_.compute(c), ms_.shape_of(c), m, K.pf.xm, w, K.pf.moe, wire_of(mw), pf_moe_parity_, K.pf.ym, opt_.prefill_moe_a8);
        if (prof || pf_dprof()) (c == 0 ? R.moe_ev : R.moe_ev1).push_back(me);
        sent[c] = me.send;
      }
      if (use_bcs) {
        const k::PairSplitAdd a0{cards_[0]->pf.moe.sy, cards_[0]->pf.moe.sg};
        const k::PairSplitAdd a1{cards_[1]->pf.moe.sy, cards_[1]->pf.moe.sg};
        pf_bcs_allreduce_tp2(cards_[0]->pf.moe.part, cards_[1]->pf.moe.part, cards_[0]->pf.ym, cards_[1]->pf.ym, m, &a0, &a1);
      } else if (split) pf_split_sum([&](Card &K) { return K.pf.moe.part; }, [&](Card &K) { return K.pf.ym; }, true, 2, send_ok ? sent : nullptr);
      if (R.fetch) pf_fetch_some(l + 1 < l_end ? pf_fetch_gap(l + 1, 1) : 0, -1, fetch_last);
      pf_moe_parity_ ^= 1;
      // the routing (card 0's; both cards route the same rows identically)
      if (pf_trace_) pf_tr("L" + std::to_string(l) + ".moe.ids", reinterpret_cast<const bf16 *>(cards_[0]->pf.moe.ids), 2 * cfg_.topk);
      if ((calib_cap_ || calib_hook_) && l == calib_layer_) {  // routing + the shared term; the hook's MoE output
        pf_split_wait();
        for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
        calib_capture_moe(l, m);
      }
    } else {
    for (int s = 0; s < slices; ++s) {
      const int rows = slice_rows(s);
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(c);
        Card &K = *cards_[static_cast<size_t>(c)];
        k::MoeWeights w = ms_.w[c][l];
        w.blobs = K.tab + static_cast<size_t>(l) * per;
        k::MoeScratch sc = K.msc;
        sc.route = K.msc.route + l;
        k::moe_decode(q, ms_.shape_of(c), rows, rows_at(K.pf.xm, s), w, sc, wire_of(K.mw), moe_parity_, rows_at(K.pf.ym, s), opt_.moe_gu_ksplit, opt_.moe_dn_ksplit);
      }
      moe_parity_ ^= 1;
    }
    }
    pf_mark(3);
    pf_tr("L" + std::to_string(l) + ".moe.ym", cards_[0]->pf.ym, H);
  }
  pf_split_wait();  // the head, the drafter and decode steps between the parts read every row
  if ((pf_dprof() || pf_sprof()) && R.l == L) R.sub_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - R.t_sub0).count();
}

// ---- prompt-call graphs ---------------------------------------------------------------------------------------------
// ModelOptions::prefill_graphs. A prompt call's layers (or a part's) recorded into one SYCL graph per card and
// replayed, as the decode steps are (model.cpp, "step graphs"). The launches' host values are the key (PfGraphKey);
// what changes from call to call lives on the device: the slice records (position, accepted rows, slot, GDN parity), the
// token ids and the PLE rows (written by pf_start before the layers), the expert tables. The launches that took the
// position or the sequence's buffers from the host read them from the call's first slice record instead, for every
// call (the PLE block: position, the slot's ring; the GDN layers: the chunk split, the slot's state at its parity), and
// the QSA indexer's grid takes the key's bound bucket while a graph records (the same bits: kernels::qsa_rows). So a
// graph serves every slot and position under its bucket. The split sums' flag lines carry sequence numbers the
// recording bakes in: each graph raises and waits on its own lines (Card::Pf::flag_lines), so a replay's first wait on
// a line never meets its own number left over (a line only ever holds that graph's numbers, and a call writes each
// line at least twice: two sums per layer). Calls of kPfGraphMaxRows rows and more (their copies beside the kernels on
// the side queue, the lanes), the diagnostics (profiles, traces, calibration) and the layer-ahead fetch keep their
// launches.
namespace {
static_assert(kPfGraphMaxRows <= kPfOwnerMinRows && kPfGraphMaxRows <= k::kPairSplitSendMinRows,
              "a recorded prompt call must keep every copy on its compute queue (no lanes, no sends)");
}  // namespace

std::optional<Model::PfGraphKey> Model::pf_graph_key(int count) const {
  const PfRun &R = *pf_run_;
  const bool diagnostic = profiling_ || pf_trace_ || calib_cap_ || calib_hook_ || pf_prof_env() != nullptr;
  if (!opt_.prefill_graphs || diagnostic || R.m >= kPfGraphMaxRows || R.mrope_rows || !R.lanes.empty() || R.fetch || !ms_.shape.tp) return std::nullopt;
  const k::HcState &st = R.cs[0];
  return PfGraphKey{.rows = R.m,
                    .layer0 = R.l,
                    .layer_end = std::min(cfg_.layers, R.l + count),
                    .qsa_bound = bound_bucket(R.pos0 + R.m),
                    .pair_parity = pf_pair_parity_,
                    .kv_parity = pf_kv_parity_,
                    .moe_parity = pf_moe_parity_,
                    .hc_cur = st.cur,
                    .hc_lcur = st.lcur,
                    .hc_lora_ld = st.lora_ld};
}

void Model::pf_layers_run(int count) {
  const auto key = pf_graph_key(count);
  if (!key) return pf_layers(count);
  if (pf_run_->l <= ps_.layer && ps_.layer < key->layer_end) pf_ple_rows();  // a graph reads them as it replays
  if (!pf_graphs_) pf_graphs_ = std::make_unique<PfGraphs>();
  PfGraphs &G = *pf_graphs_;
  if (!G.map.contains(*key)) {
    if (G.seen.size() >= static_cast<size_t>(kPfGraphSeenMax)) G.seen.clear();
    if (++G.seen[*key] < kPfGraphRecordAt) return pf_layers(count);
    G.seen.erase(*key);
    if (!pf_record_graph(*key, count)) return;  // the layers ran launch by launch
  }
  pf_replay_graph(*key);
}

void Model::pf_flag_set(int set) {
  for (int c = 0; c < nc_; ++c) {
    k::PairSplit &sp = cards_[static_cast<size_t>(c)]->pf.split;
    sp.flags = cards_[static_cast<size_t>(c)]->pf.flag_lines[set];
    if (nc_ == 2) sp.peer_flags = cards_[static_cast<size_t>(1 - c)]->pf.flag_lines[set];
    if (nc_ == kMaxCards)
      for (int d = 0; d < nc_; ++d) sp.flags_of[d] = cards_[static_cast<size_t>(d)]->pf.flag_lines[set];
  }
}

// Records the pending call's next layers (from its current host state, nothing runs) as the graph of `key`, then sets
// the host state back to the start: the caller replays it. On a failed finalize (device memory) every graph is evicted
// and the recording retried once; a second failure runs the layers launch by launch and returns false.
bool Model::pf_record_graph(const PfGraphKey &key, int count) {
  namespace sx = sycl::ext::oneapi::experimental;
  PfGraphs &G = *pf_graphs_;
  PfRun &R = *pf_run_;
  const bool split = nc_ > 1 && R.m >= kPfSplitMinRows;  // the call's sums wait on the split flag lines
  if (split && !cards_[0]->pf.flag_lines[1]) throw std::logic_error("qwen38 model: prompt-call graphs need a model loaded with ModelOptions::prefill_graphs");
  auto drain = [&] {
    for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
  };
  auto record = [&]() -> PfGraphs::Entry {
    graph_room();
    if (G.map.size() >= static_cast<size_t>(kPfGraphsMax)) {  // the least recently replayed prompt-call graph goes
      auto lru = std::min_element(G.map.begin(), G.map.end(), [](const auto &a, const auto &b) { return a.second.used < b.second.used; });
      drain();
      G.erase(lru);
      ++graphs_evicted_;
    }
    PfGraphs::Entry e;
    if (split) {
      // (fewer graphs than sets: one is free) A free set's lines hold an evicted graph's numbers: zeroed on every card
      // before any card replays (a peer's first flag must not land before this card's reset)
      e.flag_set = G.free_flag_sets.back();
      G.free_flag_sets.pop_back();
      if (fab_.host_staged()) {
        fab_.compute(0).memset(cards_[0]->pf.flag_lines[e.flag_set], 0, k::kPairSplitHostFlagBytes);
      } else {
        for (int c = 0; c < nc_; ++c) fab_.compute(c).memset(cards_[static_cast<size_t>(c)]->pf.flag_lines[e.flag_set], 0, k::kPairSplitFlagBytes);
      }
      drain();
    }
    std::vector<PfGraphs::Hc> start_hc;
    for (const k::HcState &st : R.cs) start_hc.push_back({st.cur, st.lcur, st.lora_ld});
    const int pp = pf_pair_parity_, kp = pf_kv_parity_, mp = pf_moe_parity_;
    auto restore = [&] {  // the call's host state as before the recording
      for (int c = 0; c < nc_; ++c) {
        k::HcState &st = R.cs[static_cast<size_t>(c)];
        st.cur = start_hc[static_cast<size_t>(c)].cur, st.lcur = start_hc[static_cast<size_t>(c)].lcur, st.lora_ld = start_hc[static_cast<size_t>(c)].lora_ld;
      }
      pf_pair_parity_ = pp, pf_kv_parity_ = kp, pf_moe_parity_ = mp;
      R.l = key.layer0;
      R.qsa_bound.reset();
      pf_flag_set(0);
    };
    std::vector<sx::command_graph<sx::graph_state::modifiable>> g;
    for (int c = 0; c < nc_; ++c) g.emplace_back(fab_.compute(c).get_context(), fab_.compute(c).get_device());
    for (int c = 0; c < nc_; ++c) g[static_cast<size_t>(c)].begin_recording(fab_.compute(c));
    pf_flag_set(e.flag_set);
    R.qsa_bound = key.qsa_bound;
    try {
      pf_layers(count);
    } catch (...) {
      for (int c = 0; c < nc_; ++c) g[static_cast<size_t>(c)].end_recording();
      restore();
      if (e.flag_set > 0) G.free_flag_sets.push_back(e.flag_set);
      throw;
    }
    for (int c = 0; c < nc_; ++c) g[static_cast<size_t>(c)].end_recording();
    for (const k::HcState &st : R.cs) e.end_hc.push_back({st.cur, st.lcur, st.lora_ld});
    e.end_pair = pf_pair_parity_, e.end_kv = pf_kv_parity_, e.end_moe = pf_moe_parity_;
    restore();
    try {
      for (int c = 0; c < nc_; ++c) e.exec.push_back(g[static_cast<size_t>(c)].finalize());
    } catch (const std::exception &x) {
      if (e.flag_set > 0) G.free_flag_sets.push_back(e.flag_set);
      throw GraphRecordError(std::string("qwen38 model: prompt-call graph finalize: ") + x.what());
    }
    return e;
  };
  const auto t0 = std::chrono::steady_clock::now();
  try {
    G.map.emplace(key, record());
  } catch (const GraphRecordError &) {
    graph_room(true);
    try {
      G.map.emplace(key, record());
    } catch (const GraphRecordError &y) {
      if (graphs_eager_++ == 0) std::fprintf(stderr, "qwen38: %s; this prompt call runs without a graph\n", y.what());
      pf_layers(count);
      return false;
    }
  }
  ++pf_graphs_n_;
  pf_graphs_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

// The pending call's next layers from the graph of `key` (its host state is the key's), then the host state the
// recording left: the HC state indices, the layer, the wires' parities.
void Model::pf_replay_graph(const PfGraphKey &key) {
  PfGraphs::Entry &e = pf_graphs_->map.at(key);
  PfRun &R = *pf_run_;
  e.used = ++graph_tick_;
  // every card's graph in flight together: the waits inside pair up across the cards
  for (int c = 0; c < nc_; ++c) fab_.compute(c).ext_oneapi_graph(e.exec[static_cast<size_t>(c)]);
  for (int c = 0; c < nc_; ++c) {
    k::HcState &st = R.cs[static_cast<size_t>(c)];
    const PfGraphs::Hc &h = e.end_hc[static_cast<size_t>(c)];
    st.cur = h.cur, st.lcur = h.lcur, st.lora_ld = h.lora_ld;
  }
  R.l = key.layer_end;
  pf_pair_parity_ = e.end_pair, pf_kv_parity_ = e.end_kv, pf_moe_parity_ = e.end_moe;
  ++pf_graphs_replayed_;
}

void Model::pf_finish() {
  if (pf_run_->merged) return pf_finish_merged();
  PfRun &R = *pf_run_;
  slot_ = R.slot;  // the drafter's pass 1 names it (decode steps between the parts do not move it)
  const int H = cfg_.hidden, W = hs_.shape.width();
  const int m = R.m, slices = R.slices, row_base = R.row_base;
  const int32_t next_after = R.next_after;
  const int32_t *tokens = R.tokens.data();
  const auto &on_rows = R.on_rows;
  auto slice_rows = [&](int s) { return std::min(4, m - 4 * s); };
  Seq &sq = seqs_[static_cast<size_t>(R.slot)];
  const int64_t pos0 = R.pos0;
  const int gp0 = R.gp0;
  auto &cs = R.cs;
  const bool prof = pf_prof(), dprof = pf_dprof();
  // A 4-row slice of the chunk state: res rows at 4 s; lora rows at the current row stride (the
  // many-row mixers write [m][down.n] contiguous).
  auto view = [&](const k::HcState &st, int s) {
    k::HcState v = st;
    for (int i = 0; i < 2; ++i) {
      v.res[i] = st.res[i] + static_cast<size_t>(s) * 4 * W;
      v.lora[i] = st.lora[i] + static_cast<size_t>(s) * 4 * st.lora_ld;
    }
    return v;
  };
  auto rows_at = [&](bf16 *p, int s) { return p + static_cast<size_t>(s) * 4 * H; };
  // The head's indices: the chunk's, shifted by what decode steps between the call's parts flipped
  // (none for an unsplit call).
  int shift_cur[kMaxCards], shift_lcur[kMaxCards];
  for (int c = 0; c < nc_; ++c) {
    shift_cur[c] = head_->state(c).cur ^ R.start_cur[c];
    shift_lcur[c] = head_->state(c).lcur ^ R.start_lcur[c];
  }

  // Head: the last slice (or every slice with on_rows / the slices drafter) on the head's own state:
  // its rows are copied in under the chunk's indices, then the final mixer / lm_head / pick run as in
  // a step. The drafter's pass 1 (its prompt KV): slices = after each slice's head on the head's
  // hidden rows; rows = once over the chunk after the head (mtp_prefill_rows).
  const MtpPrefill dmode = !mtp_ ? MtpPrefill::off : (mtp_pf_ == MtpPrefill::rows && !ms_.shape.tp ? MtpPrefill::slices : mtp_pf_);
  const bool draft_slices = dmode == MtpPrefill::slices;
  auto next_of = [&](int i, const std::vector<int32_t> &last_picks) {  // row i's next token (last_picks: the last slice's)
    const int32_t nx = i + 1 < m ? tokens[i + 1] : next_after;
    return nx >= 0 ? nx : last_picks.at(static_cast<size_t>(i % 4));
  };
  std::vector<int32_t> last_picks;
  if (pf_lp_) pf_head_rows();  // every row's logprob records; the last slice's head below as always
  for (int s = on_rows || draft_slices ? 0 : slices - 1; s < slices; ++s) {
    const int rows = slice_rows(s);
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(c);
      k::HcState &hst = head_->state(c);
      const k::HcState v = view(cs[static_cast<size_t>(c)], s);
      hst.cur = v.cur ^ shift_cur[c];
      hst.lcur = v.lcur ^ shift_lcur[c];
      hst.lora_ld = v.lora_ld;
      // copy kernel, not d2d q.memcpy: final_mix right behind reads both (a d2d memcpy was seen overtaken on B60 / L0 v2)
      auto *dr = reinterpret_cast<uint16_t *>(hst.res[hst.cur]);
      const auto *sr = reinterpret_cast<const uint16_t *>(v.res[v.cur]);
      float *dl = hst.lora[hst.lcur];
      const float *sl = v.lora[v.lcur];
      const size_t nr = static_cast<size_t>(k::kDecodeRows) * W, nl = static_cast<size_t>(k::kDecodeRows) * v.lora_ld;
      q.parallel_for(sycl::range<1>(std::max(nr, nl)), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        if (i < nr) dr[i] = sr[i];
        if (i < nl) dl[i] = sl[i];
      });
    }
    head_->final_mix(rows, per_card([&](int c) { return rows_at(cards_[static_cast<size_t>(c)]->pf.ym, s); }));
    head_->lm_pick(rows);
    head_->wait();
    if (on_rows) on_rows(row_base + 4 * s, rows);
    if (s == slices - 1 && next_after < 0) last_picks = head_->tokens(0, rows);
    if (draft_slices) {
      Mtp &M = *mtp_;
      M.wait_ids(nc_);  // wait only on prior memcpy reading M.ids_host before overwriting
      std::vector<int32_t> picks;
      for (int r = 0; r < rows; ++r) {
        const int i = 4 * s + r;
        int32_t nx = i + 1 < m ? tokens[i + 1] : next_after;
        if (nx < 0) {
          if (picks.empty()) picks = head_->tokens(0, rows);
          nx = picks[static_cast<size_t>(r)];
        }
        M.ids_host[r] = nx;
      }
      if (vis_) {  // a prompt's next token may be an image position
        const int32_t *mp = vis_map(M.ids_host, rows, vis_tmp_);
        for (int r = 0; r < rows; ++r) M.ids_host[r] = mp[r];
      }
      sq.run_pos = pos0 + 4 * s;
      sq.run_rows = rows;
      for (int c = 0; c < nc_; ++c) {
        M.ids_ev[c] = fab_.compute(c).memcpy(M.cards[static_cast<size_t>(c)].ids, M.ids_host, static_cast<size_t>(rows) * 4);
        M.ids_ev_valid[c] = true;
      }
      M.p1_segs = {{R.slot, sq.run_pos}};
      M.p1_seg_rows = rows;
      mtp_pass(0, rows, per_card([&](int c) -> const bf16 * { return head_->residual(c); }), per_card([&](int c) -> const int32_t * { return M.cards[static_cast<size_t>(c)].ids; }), M.p1_segs, rows);
      M.last_rows = rows;
      if (mtp_pf_picks_) {
        const auto d = draft_picks(rows);
        mtp_pf_picks_->insert(mtp_pf_picks_->end(), d.begin(), d.end());
      }
    }
  }
  pf_mark(4);
  if (dmode == MtpPrefill::rows) {
    std::vector<int32_t> next(static_cast<size_t>(m));
    for (int i = 0; i < m; ++i) next[static_cast<size_t>(i)] = next_of(i, last_picks);
    sq.run_pos = pos0 + 4 * (slices - 1);
    sq.run_rows = slice_rows(slices - 1);
    mtp_prefill_rows(m, pos0, cs, next);
    pf_mark(6);
  }
  if (dflash_) {  // every row of the chunk into the drafter's context (its features need no next token);
    // the chunk's bf16 rows (pf.xa / pf.xm) and pair wire are free after the layers and the head.
    // (XEN_PF_DFLASH_CTX, pf_exact.hpp): `ring` runs the rows the ring keeps only (the rows before them write
    // entries the later rows of this pass write again); `after` keeps the prompt's last call's pass past its pick: the
    // same pass (rows, buffers, the wire parity taken here) is queued by drafter_ctx_flush at the start of the next call
    // that queues device work, after the pick has been read.
    const int skip = pf_dfctx_skip(dfx_, m, dflash_->ring_tokens());
    if (skip > 0) {
      ++dfx_stats_.ring_calls;
      dfx_stats_.ring_rows_skipped += skip;
    }
    const int parity = pf_pair_parity_;
    pf_pair_parity_ ^= 1;
    if (pf_dfctx_keep(dfx_, next_after)) {
      df_kept_ = DfKept{.armed = true, .m = m - skip, .row0 = skip, .slot = R.slot, .parity = parity, .pos0 = pos0 + skip, .call_pos0 = pos0};
      ++dfx_stats_.kept;
    } else {
      df_ctx_pass(m - skip, pos0 + skip, R.slot, parity, skip, pos0);
      pf_mark(6);
    }
  }
  for (int mc = 0; mc < nc_ && (prof || dprof); ++mc) {
    const auto &mev = mc == 0 ? R.moe_ev : R.moe_ev1;
    if (mev.empty()) continue;
    fab_.compute(mc).wait();
    double t[7] = {};
    auto ms = [](const sycl::event &a, const sycl::event &b) {
      return static_cast<double>(b.get_profiling_info<sycl::info::event_profiling::command_end>() - a.get_profiling_info<sycl::info::event_profiling::command_start>()) / 1e6;
    };
    for (const auto &e : mev) {
      t[0] += ms(e.router, e.router);
      t[1] += ms(e.route, e.route);
      t[2] += ms(e.gate_up, e.gate_up);
      t[3] += ms(e.down, e.down);
      t[4] += ms(e.combine, e.combine);
      t[5] += ms(e.topk, e.topk);
      t[6] += ms(e.shared_gu, e.shared_down);
    }
    std::printf("  moe card %d kernels: router %.1f, topk %.1f, group %.1f, gate_up %.1f, down %.1f, shared %.1f, combine %.1f ms\n", mc, t[0], t[5], t[1], t[2], t[3], t[6], t[4]);
  }
  // The split sums per card and kind, device clock of that card (each card's own clock: no cross-card times). pre: the
  // barrier after the partial's producer (its end = the producer's end), copy: the partial's half to the peer, wait:
  // from the copy's end to the peer's flag (the flag store + skew), sum, back: the rows' copy to the peer, tail: from
  // back's end to the peer's rows' flag. The producers send the copy before their own rows, so gap is negative (the
  // overlap) and all = the exposed part. XEN_PF_PROFILE=2's barriers can stop the side queue's copy from running beside
  // the kernels on some runs: time the overlap without the profile. A deferred sum's wait follows the consumer's own
  // rows, so its tail and all include them.
  if ((prof || dprof) && !R.split_ev.empty()) {
    for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
    auto st = [](const sycl::event &e) { return e.get_profiling_info<sycl::info::event_profiling::command_start>(); };
    auto en = [](const sycl::event &e) { return e.get_profiling_info<sycl::info::event_profiling::command_end>(); };
    auto d = [](uint64_t a, uint64_t b) { return static_cast<double>(static_cast<int64_t>(b - a)) / 1e6; };
    static const char *names[3] = {"gdn", "qsa", "moe"};
    for (int kind = 0; kind < 3; ++kind)
      for (int c = 0; c < nc_; ++c) {
        double t[7] = {};
        int n = 0;
        for (const auto &x : R.split_ev) {
          if (x.kind != kind) continue;
          const auto &e = x.ev;
          ++n;
          t[0] += d(en(x.prev[c]), st(e.copy[c]));      // gap: producer end -> copy start
          t[1] += d(st(e.copy[c]), en(e.copy[c]));      // copy
          t[2] += d(en(e.copy[c]), en(e.recv[c]));      // flag + wait for the peer's half
          t[3] += d(st(e.sum[c]), en(e.sum[c]));        // sum
          t[4] += d(st(e.back[c]), en(e.back[c]));      // back copy
          t[5] += d(en(e.back[c]), en(e.done[c]));      // flag + wait for the peer's rows
          t[6] += d(en(x.prev[c]), en(e.done[c]));      // all
        }
        if (n)
          std::printf("  split %s card %d, %d sums: gap %.2f, copy %.2f, wait %.2f, sum %.2f, back %.2f, tail %.2f = %.2f ms (%.3f per sum)\n", names[kind], c, n,
                      t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[6] / n);
      }
  }
  if (pf_sprof() && R.smarks.size() > 1) {
    for (int c = 0; c < nc_; ++c) {
      R.cal[c][1] = k::stamp(fab_.compute(c), pf_stamps_[c] + R.stamp_n[c]);
      R.cal_at[c][1] = R.stamp_n[c]++;
    }
    std::vector<uint64_t> st[kMaxCards];
    double ns_per[kMaxCards] = {};
    for (int c = 0; c < nc_; ++c) {
      fab_.compute(c).wait();
      st[c].resize(static_cast<size_t>(R.stamp_n[c]));
      fab_.compute(c).memcpy(st[c].data(), pf_stamps_[c], st[c].size() * 8).wait();
      auto end_of = [](const sycl::event &e) { return e.get_profiling_info<sycl::info::event_profiling::command_end>(); };
      const double ticks = static_cast<double>(st[c][static_cast<size_t>(R.cal_at[c][1])] - st[c][static_cast<size_t>(R.cal_at[c][0])]);
      if (fab_.profiling()) {
        const double ns = static_cast<double>(end_of(R.cal[c][1]) - end_of(R.cal[c][0]));
        ns_per[c] = ticks > 0 ? ns / ticks : 0;
      } else {
        // queues without event profiling (the server's): the card's nominal timestamp clock (its launch profile)
        ns_per[c] = rt::launch_profile(fab_.device(static_cast<size_t>(c))).ns_per_timestamp();
      }
    }
    auto ms0 = [&](uint64_t a, uint64_t b) { return static_cast<double>(static_cast<int64_t>(b - a)) * ns_per[0] / 1e6; };
    double d[7] = {};
    for (size_t i = 1; i < R.smarks.size(); ++i)
      d[R.smarks[i].first] += ms0(st[0][static_cast<size_t>(R.smarks[i - 1].second)], st[0][static_cast<size_t>(R.smarks[i].second)]);
    const double span = ms0(st[0][static_cast<size_t>(R.smarks.front().second)], st[0][static_cast<size_t>(R.smarks.back().second)]);
    std::printf("prefill chunk %d rows at %lld, card 0 device time (stamps, GT %.2f / %.2f GHz): hc %.2f, ple %.2f, qsa %.2f, gdn %.2f, moe %.2f, head %.2f, drafter %.2f = "
                "%.2f ms; host submit of the layers %.2f ms\n",
                m, static_cast<long long>(pos0), ns_per[0] > 0 ? 1.0 / ns_per[0] : 0.0, ns_per[1] > 0 ? 1.0 / ns_per[1] : 0.0, d[0], d[1], d[2], d[5], d[3], d[4], d[6],
                span, R.sub_ms);
    std::printf("prefill chunk %d rows, host submit per phase: hc %.2f, ple %.2f, qsa %.2f, gdn %.2f, moe %.2f, head (to the end) %.2f ms\n", m, R.ph[0], R.ph[1],
                R.ph[2], R.ph[5], R.ph[3], R.ph[4]);
    // The split sums' waits, each measured by the wait kernel itself (entry -> the flag seen): recv =
    // the peer's partial, rows = the peer's finished rows (deferred: after the consumer's own rows).
    static const char *names[4] = {"gdn", "qsa", "moe", "rows shared"};  // (the last: kPfSpanShared, pf_lane_wait)
    for (int kind = 0; kind < 4; ++kind)
      for (int c = 0; c < nc_; ++c) {
        double recv = 0, rows = 0;
        int n = 0, spun = 0;
        for (const auto &s : R.split_span) {
          if (s.kind != kind) continue;
          const uint64_t *w = st[c].data() + s.at[c];
          const double a = static_cast<double>(w[1] - w[0]) * ns_per[c] / 1e6, b = static_cast<double>(w[3] - w[2]) * ns_per[c] / 1e6;
          recv += a;
          rows += b;
          spun += (a > 0.002) + (b > 0.002);
          ++n;
        }
        if (n)
          std::printf("  split %s card %d, %d sums (stamps): wait recv %.3f, wait rows %.3f ms (%.4f per sum); %d of %d waits > 2 us\n", names[kind], c, n, recv, rows,
                      (recv + rows) / n, spun, 2 * n);
      }
  }
  if (dprof && R.dmarks.size() > 1) {
    fab_.compute(0).wait();
    double d[7] = {};
    auto end_of = [](const sycl::event &e) { return e.get_profiling_info<sycl::info::event_profiling::command_end>(); };
    for (size_t i = 1; i < R.dmarks.size(); ++i) d[R.dmarks[i].first] += static_cast<double>(end_of(R.dmarks[i].second) - end_of(R.dmarks[i - 1].second)) / 1e6;
    const double span = static_cast<double>(end_of(R.dmarks.back().second) - end_of(R.dmarks.front().second)) / 1e6;
    std::printf("prefill chunk %d rows at %lld, card 0 device time: hc %.2f, ple %.2f, qsa %.2f, gdn %.2f, moe %.2f, head %.2f, drafter %.2f = %.2f ms; host submit of the layers %.2f ms\n", m,
                static_cast<long long>(pos0), d[0], d[1], d[2], d[5], d[3], d[4], d[6], span, R.sub_ms);
  }
  if (prof)
    std::printf("prefill chunk %d rows at %lld: hc %.1f, ple %.1f, qsa %.1f, gdn %.1f, moe %.1f, head %.1f, drafter %.1f ms\n", m, static_cast<long long>(pos0), R.ph[0], R.ph[1],
                R.ph[2], R.ph[5], R.ph[3], R.ph[4], R.ph[6]);
  if (!R.qsa_trace.ev[0].empty() || !R.gdn_trace.ev[0].empty()) {  // card 0's GDN / QSA kernel ms by stage
    fab_.compute(0).wait();
    std::string line = "prefill chunk " + std::to_string(m) + " rows at " + std::to_string(pos0) + ", card 0 kernel ms by stage: QSA";
    char b[64];
    for (int st = 0; st < static_cast<int>(k::QsaStage::kCount); ++st) {
      std::snprintf(b, sizeof b, " %s %.2f,", k::qsa_stage_name(static_cast<k::QsaStage>(st)), R.qsa_trace.ms(st));
      line += b;
    }
    line += " GDN";
    for (int st = 0; st < static_cast<int>(k::GdnStage::kCount); ++st) {
      std::snprintf(b, sizeof b, " %s %.2f,", k::gdn_stage_name(static_cast<k::GdnStage>(st)), R.gdn_trace.ms(st));
      line += b;
    }
    line.pop_back();
    std::printf("%s\n", line.c_str());
  }
  // A chunk flips the HC state indices as one step does (each mixer once), so it advances the step
  // parity by one: recorded step graphs key on the parity and check the indices against it. Relative
  // to the parity now (decode steps may have run between the call's parts).
  step_parity_ ^= 1;
  const size_t gdn_commits = R.lanes.empty() ? 1 : R.lanes.size();  // each lane commits its rows as a call does
  sq.gdn_par = gp0 ^ static_cast<int>(gdn_commits & 1);
  sq.pos += m;
  sq.last_rows = 0;  // every GDN layer committed its rows: the next step replays nothing
  sq.pf_committed = true;  // a snapshot may be taken now
  pf_run_.reset();
}


// ---- one call for several sequences (pf_merge.hpp) -----------------------------------------------------------------
int Model::prefill_merge_rows() const {
  // the diagnostics that read a card's whole chunk state mid-call keep their one-sequence calls; the MTP layer's pass 1
  // is per call (its own rows), and prompt logprobs run their own head
  if (!pf_merge_ || mtp_ || pf_lp_ || pf_trace_ || calib_cap_ || calib_hook_ || pf_eprof() || pf_skip_ple_) return 0;
  return std::min(opt_.prefill_chunk, pfm::kMaxLanes * pfm::kSegMax);
}

int Model::prefill_merge_max() const { return prefill_merge_rows() > 0 ? std::min<int>(pfm::kMaxLanes, Head::kRows) : 1; }

bool Model::prefill_mergeable(int slot, const int32_t *ids, int n) const {
  if (prefill_merge_rows() == 0 || slot < 0 || slot >= slots() || !ids) return false;
  const Seq &sq = seqs_[static_cast<size_t>(slot)];
  pfm::Check c;
  c.n = n;
  c.pos = sq.pos;
  c.cap = cap_;
  c.broken = sq.broken;
  c.pending = sq.pending;
  c.pf_committed = sq.pf_committed;
  c.last_rows = sq.last_rows;
  c.path = sq.path;
  c.gdn_rows = k::kGdnRows;
  for (int r = 0; r < n; ++r)
    if (ids[r] < 0 || ids[r] >= cfg_.vocab) c.text_only = false;  // an image's rows carry their own rope: not merged
  return pfm::mergeable(c);
}

int Model::prefill_member_row(int slot) const {
  for (size_t i = 0; i < pf_members_.size(); ++i)
    if (pf_members_[i] == slot) return static_cast<int>(i);
  throw std::logic_error("qwen38 model: the slot was not in the last prefill call");
}

void Model::prefill_begin(const PrefillSeg *in, int count) {
  if (!in || count < 1) throw std::invalid_argument("qwen38 model: prefill_begin takes at least one sequence");
  if (count == 1) {
    use_slot(in[0].slot);
    prefill_begin(in[0].tokens, in[0].n, in[0].next);
    pf_members_ = {in[0].slot};
    return;
  }
  if (pf_run_) throw std::logic_error("qwen38 model: prefill_begin while a split prefill call is pending");
  if (count > prefill_merge_max()) throw std::invalid_argument("qwen38 model: a prefill call carries at most " + std::to_string(prefill_merge_max()) + " sequences");
  drafter_ctx_flush();  // before the members' KV pages and the call (pf_start would too)
  std::vector<pfm::SegIn> si;
  std::vector<int32_t> ids;
  for (int i = 0; i < count; ++i) {
    if (!prefill_mergeable(in[i].slot, in[i].tokens, in[i].n)) throw std::invalid_argument("qwen38 model: a prompt that may not share a prefill call");
    const Seq &sq = seqs_[static_cast<size_t>(in[i].slot)];
    si.push_back({in[i].slot, in[i].n, sq.pos, sq.last_rows, sq.rope_delta + sq.mrope_d, sq.gdn_par});  // (text only; + the M-RoPE delta of a resumed sequence)
    ids.insert(ids.end(), in[i].tokens, in[i].tokens + in[i].n);
  }
  pfm::Plan plan;
  std::string why;
  if (!pfm::plan(si, prefill_merge_rows(), plan, &why)) throw std::invalid_argument("qwen38 model: prefill_begin: " + why);
  for (const pfm::Lane &l : plan.lanes) kv_need(l.slot, l.pos + l.m);  // every member's KV pages (target + drafter)
  use_slot(in[0].slot);
  pf_start(ids.data(), plan.rows, 0, {}, -1, &plan);
  pf_members_.clear();
  for (const pfm::Lane &l : plan.lanes) pf_members_.push_back(l.slot);
}

// A merged call's finish: every member's last row goes into one head pass (row i = member i), the DFlash context takes
// each member's rows (its own position and slot), and each slot's state advances as after a call of its own.
void Model::pf_finish_merged() {
  PfRun &R = *pf_run_;
  slot_ = R.slot;
  const int H = cfg_.hidden, W = hs_.shape.width();
  const int K = static_cast<int>(R.members.size());
  auto &cs = R.cs;
  int shift_cur[kMaxCards], shift_lcur[kMaxCards];
  for (int c = 0; c < nc_; ++c) {
    shift_cur[c] = head_->state(c).cur ^ R.start_cur[c];
    shift_lcur[c] = head_->state(c).lcur ^ R.start_lcur[c];
  }
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(c);
    Card &Kc = *cards_[static_cast<size_t>(c)];
    k::HcState &hst = head_->state(c);
    const k::HcState &v = cs[static_cast<size_t>(c)];
    hst.cur = v.cur ^ shift_cur[c];
    hst.lcur = v.lcur ^ shift_lcur[c];
    hst.lora_ld = v.lora_ld;
    for (int i = 0; i < K; ++i) {
      const size_t row = static_cast<size_t>(R.members[static_cast<size_t>(i)].r0 + R.members[static_cast<size_t>(i)].m - 1);
      // copy kernel, not d2d q.memcpy: final_mix right behind reads all three (a d2d memcpy was seen overtaken on B60 / L0 v2)
      auto *dr = reinterpret_cast<uint16_t *>(hst.res[hst.cur] + static_cast<size_t>(i) * W);
      const auto *sr = reinterpret_cast<const uint16_t *>(v.res[v.cur] + row * W);
      float *dl = hst.lora[hst.lcur] + static_cast<size_t>(i) * v.lora_ld;
      const float *sl = v.lora[v.lcur] + row * v.lora_ld;
      auto *dy = reinterpret_cast<uint16_t *>(Kc.pf.xa + static_cast<size_t>(i) * H);
      const auto *sy = reinterpret_cast<const uint16_t *>(Kc.pf.ym + row * H);  // the last layer's pending sum (shared by pf_owner_state)
      const size_t nr = static_cast<size_t>(W), nl = static_cast<size_t>(v.lora_ld), ny = static_cast<size_t>(H);
      q.parallel_for(sycl::range<1>(std::max(nr, std::max(nl, ny))), [=](sycl::id<1> idx) {
        const size_t j = idx[0];
        if (j < nr) dr[j] = sr[j];
        if (j < nl) dl[j] = sl[j];
        if (j < ny) dy[j] = sy[j];
      });
    }
  }
  head_->final_mix(K, per_card([&](int c) { return cards_[static_cast<size_t>(c)]->pf.xa; }));
  head_->lm_pick(K);
  head_->wait();
  pf_mark(4);
  if (dflash_) {  // every member's rows into the drafter's context (the rows' features were captured per lane)
    std::vector<arch::DFlash::Lend> lend(static_cast<size_t>(nc_));
    k::PairRowsWire pw[kMaxCards];
    for (int c = 0; c < nc_; ++c) {
      Card &Kc = *cards_[static_cast<size_t>(c)];
      pw[c] = Kc.pf.pw;
      pw[c].split = false;
      pw[c].send = nullptr;
      lend[static_cast<size_t>(c)] = {Kc.pf.xa, Kc.pf.xm, df_part_[c], df_ykv_[c], wire_of(pw[c])};
    }
    for (const PfRun::Lane &ln : R.members) {
      dflash_->prefill_ctx(ln.m, ln.pos, ln.slot, lend, pf_pair_parity_, ln.r0);
      pf_pair_parity_ ^= 1;
    }
    pf_mark(6);
  }
  step_parity_ ^= 1;  // the call flipped the HC state indices as one step does
  for (const PfRun::Lane &ln : R.members) {
    Seq &s = seqs_[static_cast<size_t>(ln.slot)];
    s.gdn_par = ln.gp0 ^ 1;  // one commit per member
    s.pos += ln.m;
    s.last_rows = 0;
    s.pf_committed = true;
  }
  pf_run_.reset();
}

int Model::pf_run_slot() const { return pf_run_ ? pf_run_->slot : -1; }

// The many-row head of a prompt-logprobs prefill, for the pending call's chunk.
// Its lm_head keeps bf16 activations under prefill_dense_a8: the records must equal the head per
// 4-row slice (decode numerics) bit for bit.
// The final mixer over the chunk on a COPY of its HC state (it writes the other res / lora buffers,
// which nothing reads after the layers: the last slice's head copies the current ones, the drafter's
// combine rewrites the other), its output in pf.xa (dead after the layers). Then per group of lp_rows
// rows: lm_head on pf_dense into pf.moe.y as bf16 (groups of as many rows as y holds, 105
// at 512-row chunks: 5 lm_head passes per chunk; the logits rounded once, as logprob_stats rounds
// them), the targets' logits from their owning cards to the host and back to both cards, the records.
// pf.xa / moe.y / hc scratch are reused by the drafter's pass afterwards (in order on each queue).
void Model::pf_head_rows() {
  PfRun &R = *pf_run_;
  const PfLp &L = *pf_lp_;
  const int m = R.m, H = cfg_.hidden, V = head_->vocab_per_card();
  if (R.row_base + m > L.n) throw std::logic_error("qwen38 model: prefill_logprobs rows");
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    k::HcState v = R.cs[static_cast<size_t>(c)];
    k::hc_mixer_rows(fab_.compute(c), hs_.shape, m, v, K.pf.ym, head_->final_weights(c), K.pf.hc, K.pf.xa);
  }
  const int G = std::min(cards_[0]->pf.lp_rows, cards_[static_cast<size_t>(nc_ - 1)]->pf.lp_rows);
  std::vector<int32_t> tg(static_cast<size_t>(m));
  std::vector<std::vector<float>> own(static_cast<size_t>(nc_), std::vector<float>(static_cast<size_t>(m)));
  const int64_t vocab_total = static_cast<int64_t>(nc_) * V;
  for (int i = 0; i < m; ++i) {
    tg[static_cast<size_t>(i)] = L.targets[R.row_base + i];
    if (static_cast<int64_t>(tg[static_cast<size_t>(i)]) >= vocab_total) throw std::invalid_argument("qwen38 model: logprob target outside the vocabulary");
  }
  bool drained = false;
  struct DrainGuard {
    Fabric &fab;
    int nc;
    bool &done;
    ~DrainGuard() {
      if (done) return;
      for (int c = 0; c < nc; ++c) {
        try {
          fab.compute(c).wait();
        } catch (...) {
        }
      }
    }
  } guard{fab_, nc_, drained};
  for (int g0 = 0; g0 < m; g0 += G) {
    const int gr = std::min(G, m - g0);
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(c);
      Card &K = *cards_[static_cast<size_t>(c)];
      auto *lg = reinterpret_cast<bf16 *>(K.pf.moe.y);
      q.memcpy(K.pf.lp_tgt, tg.data() + g0, static_cast<size_t>(gr) * 4);
      k::pf_dense(q, gr, head_->lm_weights(c), K.pf.xa + static_cast<size_t>(g0) * H, H, k::PfOut{nullptr, lg, V});
      k::logprob_targets(q, lg, V, gr, V, c * V, K.pf.lp_tgt, K.pf.lp_xt);
    }
    // the copies to pageable host memory block the host until their queue drains: both cards' heads are queued first,
    // so they run together
    for (int c = 0; c < nc_; ++c) fab_.compute(c).memcpy(own[c].data() + g0, cards_[static_cast<size_t>(c)]->pf.lp_xt, static_cast<size_t>(gr) * 4);
    for (int c = 0; c < nc_; ++c) fab_.compute(c).wait_and_throw();
    float *xt = L.xt + R.row_base + g0;
    for (int i = 0; i < gr; ++i) {
      const int32_t t = tg[static_cast<size_t>(g0 + i)];
      xt[i] = t < 0 ? std::numeric_limits<float>::infinity() : own[t / V][static_cast<size_t>(g0 + i)];
    }
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(c);
      Card &K = *cards_[static_cast<size_t>(c)];
      q.memcpy(K.pf.lp_xt, xt, static_cast<size_t>(gr) * 4);
      k::logprob_stats_rows(q, reinterpret_cast<const bf16 *>(K.pf.moe.y), V, gr, V, c * V, L.top, K.pf.lp_xt, K.pf.lp_rec);
    }
    for (int c = 0; c < nc_; ++c)
      fab_.compute(c).memcpy(L.rec + (static_cast<size_t>(c) * L.n + R.row_base + g0) * k::kLpRec, cards_[static_cast<size_t>(c)]->pf.lp_rec,
                             static_cast<size_t>(gr) * k::kLpRec * 4);
  }
  for (int c = 0; c < nc_; ++c) fab_.compute(c).wait_and_throw();
  drained = true;
}

// ---- calibration (the drafter's) --------------------------------------------------
// A CalibState's first m rows into the chunk's HC state (residual, the injection logits at the lora
// columns [lowrank, lowrank + S) under prev_layer's MLP mixer stride) and pf.ym, both cards.
void Model::calib_put_state(std::vector<k::HcState> &cs, const CalibState &in, int m, int prev_layer) {
  const int H = cfg_.hidden, W = hs_.shape.width(), S = hs_.shape.streams;
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(c);
    Card &K = *cards_[static_cast<size_t>(c)];
    k::HcState &st = cs[static_cast<size_t>(c)];
    st.lora_ld = hs_.mlp[c][prev_layer].down.n;  // what that layer's MLP mixer leaves
    q.memcpy(st.residual(), in.res.data(), static_cast<size_t>(m) * W * 2);
    q.memcpy(K.pf.ym, in.ym.data(), static_cast<size_t>(m) * H * 2);
    q.memcpy(calib_tmp_[c], in.inj.data(), static_cast<size_t>(m) * S * 4);
    float *lora = st.lora[st.lcur];
    const float *tmp = calib_tmp_[c];
    const int ld = st.lora_ld, col = hs_.shape.lowrank;
    q.parallel_for(sycl::range<1>(static_cast<size_t>(m) * S), [=](sycl::id<1> i) {
      lora[(i / S) * static_cast<size_t>(ld) + col + i % S] = tmp[i];
    });
    q.wait();
  }
}

// Card 0's state after a block: its residual, the injection logits, pf.ym (the pending MoE output).
void Model::calib_get_state(const k::HcState &st, int m, CalibState &out) {
  const int H = cfg_.hidden, W = hs_.shape.width(), S = hs_.shape.streams;
  auto &q = fab_.compute(0);
  out.m = m;
  out.res.resize(static_cast<size_t>(m) * W);
  out.inj.resize(static_cast<size_t>(m) * S);
  out.ym.resize(static_cast<size_t>(m) * H);
  const float *lora = st.lora[st.lcur];
  float *tmp = calib_tmp_[0];
  const int ld = st.lora_ld, col = hs_.shape.lowrank;
  q.parallel_for(sycl::range<1>(static_cast<size_t>(m) * S), [=](sycl::id<1> i) {
    tmp[i] = lora[(i / S) * static_cast<size_t>(ld) + col + i % S];
  });
  q.memcpy(out.res.data(), st.residual(), out.res.size() * 2);
  q.memcpy(out.inj.data(), tmp, out.inj.size() * 4);
  q.memcpy(out.ym.data(), cards_[0]->pf.ym, out.ym.size() * 2);
  q.wait();
}

// After the MLP mixer (both cards drained): the MoE's input, the residual, the injection logits.
void Model::calib_capture_mix(int m, const k::HcState &st, const bf16 *xm) {
  const int H = cfg_.hidden, W = hs_.shape.width(), Si = hs_.shape.streams;
  const size_t S = static_cast<size_t>(Si);
  auto &q = fab_.compute(0);
  CalibCapture &cp = *calib_cap_;
  cp.xm.resize(static_cast<size_t>(m) * H);
  cp.res.resize(static_cast<size_t>(m) * W);
  cp.inj.resize(static_cast<size_t>(m) * S);
  const float *lora = st.lora[st.lcur];
  const int ld = st.lora_ld, col = hs_.shape.lowrank;
  float *tmp = calib_tmp_[0];
  q.parallel_for(sycl::range<1>(static_cast<size_t>(m) * S), [=](sycl::id<1> i) {
    tmp[i] = lora[(i / Si) * static_cast<size_t>(ld) + col + i % Si];
  });
  q.memcpy(cp.xm.data(), xm, cp.xm.size() * 2);
  q.memcpy(cp.res.data(), st.residual(), cp.res.size() * 2);
  q.memcpy(cp.inj.data(), tmp, cp.inj.size() * 4);
  q.wait();
}

// After the MoE (both cards drained): routing + the shared term (card 0's moe_rows scratch); the
// hook's output replaces pf.ym on both cards.
void Model::calib_capture_moe(int layer, int m) {
  const int H = cfg_.hidden;
  CalibCapture &cp = *calib_cap_;
  const auto &mr = cards_[0]->pf.moe;
  auto &q = fab_.compute(0);
  const size_t K = static_cast<size_t>(cfg_.topk);
  cp.ids.resize(static_cast<size_t>(m) * K);
  cp.topw.resize(cp.ids.size());
  cp.sg.resize(static_cast<size_t>(m));
  cp.sy.resize(static_cast<size_t>(m) * H);
  q.memcpy(cp.ids.data(), mr.ids, cp.ids.size() * 4);
  q.memcpy(cp.topw.data(), mr.topw, cp.topw.size() * 4);
  q.memcpy(cp.sg.data(), mr.sg, cp.sg.size() * 4);
  q.memcpy(cp.sy.data(), mr.sy, cp.sy.size() * 4);
  q.wait();
  if (calib_hook_) {
    std::vector<uint16_t> ym;
    (*calib_hook_)(layer, cp, ym);
    if (ym.size() != static_cast<size_t>(m) * H) throw std::runtime_error("qwen38 model: calib hook wrote the wrong size");
    for (int c = 0; c < nc_; ++c) fab_.compute(c).memcpy(cards_[static_cast<size_t>(c)]->pf.ym, ym.data(), ym.size() * 2).wait();
  }
}

void Model::calib_layer(const int32_t *tokens, int m, int layer, const CalibState *in, CalibState *out, CalibCapture *cap,
                        const CalibMoeHook *hook) {
  if (!ms_.shape.tp) throw std::logic_error("qwen38 model: calib_layer needs expert TP (the many-row MoE)");
  if (m < 1 || m > opt_.prefill_chunk) throw std::invalid_argument("qwen38 model: calib_layer takes 1..prefill_chunk rows");
  if (layer < 0 || layer >= cfg_.layers) throw std::invalid_argument("qwen38 model: calib_layer: no such layer");
  if ((layer == 0) != (in == nullptr)) throw std::invalid_argument("qwen38 model: calib_layer: layer 0 starts from the embedding, others from `in`");
  if (in && (in->m != m || in->res.size() != static_cast<size_t>(m) * hs_.shape.width() ||
             in->inj.size() != static_cast<size_t>(m) * hs_.shape.streams || in->ym.size() != static_cast<size_t>(m) * cfg_.hidden))
    throw std::invalid_argument("qwen38 model: calib_layer: input state sizes");
  if (pf_run_) throw std::logic_error("qwen38 model: calib_layer while a prefill call is pending");
  use_slot(0);
  begin_sequence();
  pf_skip_ple_ = layer != ps_.layer;
  CalibCapture local;
  try {
    pf_start(tokens, m, 0, {}, -1);
    pf_skip_ple_ = false;
    PfRun &R = *pf_run_;
    if (in) {
      calib_put_state(R.cs, *in, m, layer - 1);
      R.l = layer;
    }
    calib_layer_ = layer;
    calib_cap_ = cap ? cap : (hook ? &local : nullptr);
    calib_hook_ = hook;
    pf_layers(1);
    for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
    if (out) calib_get_state(R.cs[0], m, *out);
  } catch (...) {
    pf_skip_ple_ = false;
    calib_cap_ = nullptr;
    calib_hook_ = nullptr;
    calib_layer_ = -1;
    pf_run_.reset();
    throw;
  }
  calib_cap_ = nullptr;
  calib_hook_ = nullptr;
  calib_layer_ = -1;
  pf_run_.reset();
}

void Model::calib_final_state(const int32_t *tokens, int m, CalibState &out) {
  if (!ms_.shape.tp) throw std::logic_error("qwen38 model: calib_final_state needs expert TP (the many-row MoE)");
  if (m < 1 || m > opt_.prefill_chunk) throw std::invalid_argument("qwen38 model: calib_final_state takes 1..prefill_chunk rows");
  if (pf_run_) throw std::logic_error("qwen38 model: calib_final_state while a prefill call is pending");
  use_slot(0);
  begin_sequence();
  try {
    pf_start(tokens, m, 0, {}, -1);
    PfRun &R = *pf_run_;
    pf_layers(cfg_.layers);
    for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
    calib_get_state(R.cs[0], m, out);
  } catch (...) {
    pf_run_.reset();
    throw;
  }
  pf_run_.reset();
}

// The drafter's layer (calib_layer_ == layers marks it for mtp_prefill_rows' capture points).
void Model::calib_mtp(const int32_t *tokens, int m, const CalibState &in, const int32_t *next, CalibState *out, CalibCapture *cap,
                      const CalibMoeHook *hook, std::vector<uint16_t> *head_in) {
  if (!mtp_) throw std::logic_error("qwen38 model: calib_mtp needs a drafter (ModelOptions::mtp_dir)");
  if (!ms_.shape.tp) throw std::logic_error("qwen38 model: calib_mtp needs expert TP (the many-row pass)");
  if (m < 1 || m > opt_.prefill_chunk) throw std::invalid_argument("qwen38 model: calib_mtp takes 1..prefill_chunk rows");
  if (in.m < m || in.res.size() != static_cast<size_t>(in.m) * hs_.shape.width() || in.inj.size() != static_cast<size_t>(in.m) * hs_.shape.streams ||
      in.ym.size() != static_cast<size_t>(in.m) * cfg_.hidden)
    throw std::invalid_argument("qwen38 model: calib_mtp: input state sizes");
  if (pf_run_) throw std::logic_error("qwen38 model: calib_mtp while a prefill call is pending");
  use_slot(0);
  begin_sequence();
  pf_skip_ple_ = true;
  CalibCapture local;
  auto clear = [&] {
    pf_skip_ple_ = false;
    calib_cap_ = nullptr;
    calib_hook_ = nullptr;
    calib_layer_ = -1;
    pf_run_.reset();
  };
  try {
    pf_start(tokens, m, 0, {}, -1);  // the chunk's records (positions, slot 0); the embedding is unused
    pf_skip_ple_ = false;
    PfRun &R = *pf_run_;
    calib_put_state(R.cs, in, m, cfg_.layers - 1);
    R.l = cfg_.layers;
    calib_layer_ = cfg_.layers;
    calib_cap_ = cap ? cap : (hook ? &local : nullptr);
    calib_hook_ = hook;
    std::vector<k::HcState> ds;
    mtp_prefill_rows(m, R.pos0, R.cs, std::vector<int32_t>(next, next + m), &ds);
    for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
    if (out) calib_get_state(ds[0], m, *out);
    if (head_in) {  // the final mixer over every row (combines the pending MoE output)
      for (int c = 0; c < nc_; ++c) {
        Card &K = *cards_[static_cast<size_t>(c)];
        k::hc_mixer_rows(fab_.compute(c), hs_.shape, m, ds[static_cast<size_t>(c)], K.pf.ym, mtp_->cards[static_cast<size_t>(c)].fin, K.pf.hc, K.pf.xa);
      }
      head_in->resize(static_cast<size_t>(m) * cfg_.hidden);
      fab_.compute(1).wait();
      fab_.compute(0).memcpy(head_in->data(), cards_[0]->pf.xa, head_in->size() * 2).wait();
    }
  } catch (...) {
    clear();
    throw;
  }
  clear();
}

// The head on a CalibState after the last layer (pf_head_rows' path: final mixer over the rows, lm_head per group into
// pf.moe.y as bf16).
void Model::calib_logits(const int32_t *tokens, int m, const CalibState &in, const LogitSink &sink) {
  if (!ms_.shape.tp || !pf_logprob_rows()) throw std::logic_error("qwen38 model: calib_logits needs expert TP (the many-row head)");
  if (m < 1 || m > opt_.prefill_chunk) throw std::invalid_argument("qwen38 model: calib_logits takes 1..prefill_chunk rows");
  if (in.m < m || in.res.size() != static_cast<size_t>(in.m) * hs_.shape.width() || in.inj.size() != static_cast<size_t>(in.m) * hs_.shape.streams ||
      in.ym.size() != static_cast<size_t>(in.m) * cfg_.hidden)
    throw std::invalid_argument("qwen38 model: calib_logits: input state sizes");
  if (pf_run_) throw std::logic_error("qwen38 model: calib_logits while a prefill call is pending");
  use_slot(0);
  begin_sequence();
  pf_skip_ple_ = true;
  try {
    pf_start(tokens, m, 0, {}, -1);
    pf_skip_ple_ = false;
    PfRun &R = *pf_run_;
    calib_put_state(R.cs, in, m, cfg_.layers - 1);
    const int H = cfg_.hidden, V = head_->vocab_per_card();
    for (int c = 0; c < nc_; ++c) {
      Card &K = *cards_[static_cast<size_t>(c)];
      k::HcState v = R.cs[static_cast<size_t>(c)];
      k::hc_mixer_rows(fab_.compute(c), hs_.shape, m, v, K.pf.ym, head_->final_weights(c), K.pf.hc, K.pf.xa);
    }
    const int G = std::min(cards_[0]->pf.lp_rows, cards_[static_cast<size_t>(nc_ - 1)]->pf.lp_rows);
    std::vector<uint16_t> half[kMaxCards], joined;
    for (int g0 = 0; g0 < m; g0 += G) {
      const int gr = std::min(G, m - g0);
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(c);
        Card &K = *cards_[static_cast<size_t>(c)];
        auto *lg = reinterpret_cast<bf16 *>(K.pf.moe.y);
        k::pf_dense(q, gr, head_->lm_weights(c), K.pf.xa + static_cast<size_t>(g0) * H, H, k::PfOut{nullptr, lg, V});
        half[c].resize(static_cast<size_t>(gr) * V);
        q.memcpy(half[c].data(), lg, half[c].size() * 2);
      }
      for (int c = 0; c < nc_; ++c) fab_.compute(c).wait_and_throw();
      joined.resize(static_cast<size_t>(gr) * nc_ * V);
      for (int r = 0; r < gr; ++r)
        for (int c = 0; c < nc_; ++c)
          std::memcpy(joined.data() + (static_cast<size_t>(r) * nc_ + c) * V, half[c].data() + static_cast<size_t>(r) * V, static_cast<size_t>(V) * 2);
      sink(g0, gr, joined.data());
    }
  } catch (...) {
    for (int c = 0; c < nc_; ++c) {
      try {
        fab_.compute(c).wait();
        if (cards_[static_cast<size_t>(c)]->pf.side) cards_[static_cast<size_t>(c)]->pf.side->wait();
      } catch (...) {
      }
    }
    pf_skip_ple_ = false;
    pf_run_.reset();
    throw;
  }
  pf_run_.reset();
}

// the chunk's M-RoPE rope rows (mrope.hpp) into pf_rope_host_ when it holds image ids; sq.mrope_d moves to the chunk's end.
// A chunk holding an image must start and end on a multiple of 4 positions (a compressed index key's block starts at one):
// otherwise the straddling block's key is roped by its first token's table row, which an image token has no row in.
void Model::pf_rope_rows(const int32_t *ids, int m) {
  PfRun &R = *pf_run_;
  Seq &sq = seqs_[static_cast<size_t>(R.slot)];
  model::Mrope mr;
  for (int i = 0; i < 3; ++i) mr.sec[i] = mrope_sec_[i];
  int64_t d = sq.mrope_d;
  const bool any = mrope_chunk_rows(mr, rope_host_.data(), R.pos0, ids, m, cfg_.vocab, d,
                                    [&](int64_t id, model::MropeImage &im) { return vis_->image(id, im); }, pf_rope_host_);
  if (!any) return;
  if (R.pos0 % 4 != 0)
    std::fprintf(stderr, "qwen38 model: M-RoPE chunk with image rows starts at position %lld (not a multiple of 4): a straddling index block is roped approximately\n",
                 static_cast<long long>(R.pos0));
  R.mrope_rows = true;
  sq.mrope_d = d;
}

// Image input (set_vision).
void Model::set_vision(VisionStore *v) {
  if (v && v->cards() < static_cast<int>(fab_.size()))
    throw std::invalid_argument("qwen38 model: the image store holds rows on " + std::to_string(v->cards()) + " cards, the model gathers on " +
                                std::to_string(fab_.size()));
  vis_ = v;
}

const int32_t *Model::vis_map(const int32_t *tokens, int m, std::vector<int32_t> &buf) {
  if (!vis_) return tokens;
  buf.resize(static_cast<size_t>(m));
  vis_->prepare(tokens, m, buf.data());
  return buf.data();
}

void Model::embed_rows(sycl::queue &q, int c, const int32_t *ids, int rows, int streams, bf16 *out) {
  if (!vis_) {
    k::embed_gather(q, head_->embed_table(c), ids, rows, cfg_.hidden, streams, out, static_cast<int32_t>(cfg_.vocab));
    return;
  }
  k::embed_gather_ext(q, head_->embed_table(c), ids, rows, cfg_.hidden, streams, out, static_cast<const bf16 *>(vis_->pool(c)), static_cast<int32_t>(vis_->vocab()),
                      static_cast<int32_t>(cfg_.vocab), static_cast<int32_t>(vis_->rows()));
}

}  // namespace xenithium::arch::qwen38
