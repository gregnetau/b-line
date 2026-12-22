// c693 TP4 dense exchange, SYCL half: host-staged all-gathers over the cards' own queues and pinned blocks.
// Every call is a collective: all ranks must call the same exchange in the same order (Forward's TP4 layer branches do).
// On the host, rank 0 gathers the slices into each destination card's pinned full area; each card copies its own full
// area to device on its own in-order queue. No card ever reads or writes another card's memory: this is the host-staged
// transport (the default). Peer transport is refused in tp4_dense.hpp::check_peer_allowed until a shared-context peer
// exchange exists in this build.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <level_zero/ze_api.h>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include "tp4_dense.hpp"
#include "peer_flags.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::tp4 {
namespace px = xenithium::arch::ds41::px;

struct Card {
  int rank = 0;
  sycl::queue *q = nullptr;
  uint8_t *block = nullptr;  // pinned host block, ExchangeLayout::total bytes
};

class Exchange {
 public:
  Exchange(std::vector<Card> cards, size_t max_slice_bytes, size_t max_full_bytes)
      : cards_(std::move(cards)), layout_(ExchangeLayout::plan(max_slice_bytes, max_full_bytes)), ranks_(static_cast<int>(cards_.size())) {
    if (ranks_ < 2) throw std::invalid_argument("tp4::Exchange: needs 2 or more cards");
    for (int r = 0; r < ranks_; ++r) {
      if (!cards_[static_cast<size_t>(r)].q) throw std::invalid_argument("tp4::Exchange: null queue");
      if (!cards_[static_cast<size_t>(r)].block) throw std::invalid_argument("tp4::Exchange: null host block");
      if (cards_[static_cast<size_t>(r)].rank != r) throw std::invalid_argument("tp4::Exchange: card ranks must be 0..N-1 in order");
    }
    last_h2d_.resize(static_cast<size_t>(ranks_));
    has_last_.assign(static_cast<size_t>(ranks_), uint8_t{0});
    // c763 XEN_DS41_PF_XCHG=1 (default off): in the host-staged gather every receiving rank's own thread assembles its full rows from the pinned slices (in
    // parallel, between the same two barriers) instead of rank 0 assembling all of them alone. Byte copies of the same bytes: results unchanged.
    if (const char *e = std::getenv("XEN_DS41_PF_XCHG")) par_host_ = std::string(e) == "1";
  }
  bool par_host() const { return par_host_; }
  void set_par_host(bool on) { par_host_ = on; }  // c763: per request (from one thread, between requests)

  const ExchangeLayout &layout() const { return layout_; }
  int ranks() const { return ranks_; }

  // ---- c721 peer transport (XEN_P2P_MODE=peer, one root complex): the collectives of small calls (<= peer_rows rows) run on the cards' own queues with NO host
  // wait and NO thread barrier: each rank copies its slice into every receiver's Fabric mailbox, raises a flag in every rank's mailbox, spins on its own flags
  // for all four senders (every rank waits for all four in every collective, whatever the mask: that bounds how far a sender can run ahead, so two
  // alternating data buffers are enough) and assembles the full rows locally. Bigger calls (prefill chunks) keep the host-staged path above.
  // c765: big_rows > 0 = PROMPT-SIZE calls over the peer path too (the caller sizes region_bytes for its largest prompt-chunk collective, as Qwen sizes its mailbox for rows_max):
  // gather_rows / gather_multi then have no row limit of their own, only the mailbox region bound (a call that does not fit stays host-staged). 0 = c751 behaviour (<= peer_rows).
  void enable_peer(xenithium::Fabric &fab, int peer_rows, size_t region_bytes, double spin_s, int big_rows = 0) {
    if (ranks_ != 4) throw std::invalid_argument("tp4::Exchange::enable_peer: the peer collectives are written for exactly 4 cards");
    fab_ = &fab;
    if (const char *e = std::getenv("XEN_DS41_TP4_PEER_PROBE")) peer_probe_ = std::atoi(e);  // TIMING PROBE ONLY (wrong results): 1 = no collective work at all, 2 = send only (no wait, no assemble)
    if (const char *e = std::getenv("XEN_DS41_TP4_PEER_KINDS")) peer_kinds_ = std::atoi(e);  // bisect switch: bit 0 gathers, bit 1 broadcasts, bit 2 embed rows (default all)
    peer_rows_ = peer_rows;
    for (auto &c : cards_)
      if (!c.q->is_in_order()) throw std::runtime_error("tp4 peer: the mailbox protocol and the status snapshot need in-order queues");
    trace_ = std::getenv("XEN_DS41_TP4_TRACE") != nullptr;      // c751: one stderr line per collective and rank (kind, seq, sizes, null flags) BEFORE the launch
    // c765: the c751 wrong data at prompt-size rows was DPC++ range rounding of the ESIMD send kernel (peer_flags.hpp esimd_items); fixed, so prompt-size calls may use the peer path.
    // The switch is now a parameter (the server reads XEN_DS41_TP4_PEER_BIG); the old probe-only value is refused so an old window script cannot silently mean something else.
    if (const char *pb = std::getenv("XEN_DS41_TP4_PEER_BIG"); pb && std::string(pb) == "wrong-data") throw std::runtime_error("XEN_DS41_TP4_PEER_BIG=wrong-data is gone (c765: the cause was range rounding, fixed): use XEN_DS41_TP4_PEER_BIG=1 on the server or --big on the probe");
    if (big_rows < 0) throw std::invalid_argument("tp4::Exchange::enable_peer: big_rows < 0");
    peer_big_ = big_rows > 0;
    big_rows_ = big_rows;
    if (const char *e = std::getenv("XEN_DS41_TP4_TAKE_THREADS")) {  // c765: work-items of the take kernels (default 128 = c751); 16..1024, a multiple of 16
      const int v = std::atoi(e);
      if (v < 16 || v > 1024 || v % 16) throw std::runtime_error("XEN_DS41_TP4_TAKE_THREADS must be 16..1024 and a multiple of 16");
      take_threads_ = static_cast<size_t>(v);
    }
    if (const char *e = std::getenv("XEN_DS41_MOE_XCHG")) {
      moe_xchg_ = std::atoi(e);
      if (moe_xchg_ < 0 || moe_xchg_ > 2) throw std::runtime_error("XEN_DS41_MOE_XCHG must be 0, 1 or 2");
    }  // c787: 0 off (default), 1 batched 128-word messages (send launch, then take launch; same regions, words and parity), 2 = 1 + the MoE act / combine rows travel as bf16 (RNE) pairs: half the link bytes (c787b)
    if (const char *e = std::getenv("XEN_DS41_XCHG_ALL")) {  // c814: 0 off (default); 1 = the attention-side gathers (qkv, wo_a, wo_b, router, compressor) use the c787 batched-message kernels too; 2 = 1 + the segments the caller marks exact in bf16 (wo_b y, compressor kv when rounded) travel as bf16 pairs
      xchg_all_ = std::atoi(e);
      if (xchg_all_ < 0 || xchg_all_ > 2) throw std::runtime_error("XEN_DS41_XCHG_ALL must be 0, 1 or 2");
    }
    if (const char *e = std::getenv("XEN_DS41_MOE_XCHG_THREADS")) {
      const int v = std::atoi(e);
      if (v < 16 || v > 4096 || v % 16) throw std::runtime_error("XEN_DS41_MOE_XCHG_THREADS must be 16..4096 and a multiple of 16");
      moe_threads_ = static_cast<size_t>(v);
    }
    auto env_default_on = [](const char *name) {
      const char *e = std::getenv(name);
      if (!e || !*e) return true;
      return std::strcmp(e, "0") != 0 && std::strcmp(e, "off") != 0 && std::strcmp(e, "false") != 0;
    };
    // v1.4.5 Wave-3: WIRE_I8 (INT8-g32 decode mailbox, XEN_DS41_WIRE_I8=0 disables) and Level-Zero BCS 3-stage prefill AllGather (XEN_DS41_BCS_PREFILL=0 disables).
    wire_i8_ = env_default_on("XEN_DS41_WIRE_I8");
    const bool want_bcs = env_default_on("XEN_DS41_BCS_PREFILL");
    bcast_check_ = std::getenv("XEN_DS41_TP4_BCAST_CHECK") != nullptr;  // c785
    sync_ = std::getenv("XEN_DS41_TP4_SYNC") != nullptr;        // c751: wait for each collective on its own queue and throw with its description (slow; diagnosis only)
    // c726: every region holds the padded rows of one sender (rows padded to 128-byte chunks) plus a marker chunk
    region_bytes_ = (region_bytes + static_cast<size_t>(peer_rows_ + 1) * 4 * 128 + 255) / 256 * 256;  // the caller passes the largest single collective (merged segments summed); + the row padding of up to 4 segments
    const size_t total = static_cast<size_t>(2) * ranks_ * region_bytes_;
    for (int r = 0; r < ranks_; ++r) {
      uint8_t *m = static_cast<uint8_t *>(fab.alloc_mailbox(static_cast<size_t>(r), total));
      if (reinterpret_cast<uintptr_t>(m) % 128 != 0) throw std::runtime_error("tp4 peer: the mailbox is not 128-byte aligned (the uncached block accesses assume it)");
      if (total % (px::kChunk * 4) != 0) throw std::runtime_error("tp4 peer: the mailbox size is not a multiple of 128 bytes");
      px::fill_empty(*cards_[static_cast<size_t>(r)].q, reinterpret_cast<uint32_t *>(m), static_cast<int64_t>(total / 4));  // every word empty (Qwen kPairMailEmpty), uncached stores (c751)
      cards_[static_cast<size_t>(r)].q->wait();
      mb_.push_back(m);
      uint32_t *st = sycl::aligned_alloc_device<uint32_t>(128, 64, *cards_[static_cast<size_t>(r)].q);
      if (!st) throw std::runtime_error("tp4 peer: cannot allocate the status words");
      cards_[static_cast<size_t>(r)].q->memset(st, 0, 256).wait();  // the snapshot half (words 16..31) and spare words: ordinary memory
      px::clear_status(*cards_[static_cast<size_t>(r)].q, st);       // the status line itself (words 0..15): uncached, like every later access
      cards_[static_cast<size_t>(r)].q->wait();
      status_.push_back(st);
    }
    for (int r = 0; r < ranks_; ++r) fab.ready_for_peer_copies(static_cast<size_t>(r), mb_[static_cast<size_t>(r)]);
    seq_.assign(static_cast<size_t>(ranks_), 0);
    // spin limit: spin_s seconds of the device clock (rdtsc ticks per second measured with a spinning kernel)
    const double rate = px::rdtsc_rate(*cards_[0].q);
    wait_cycles_ = static_cast<uint64_t>(rate * spin_s);
    // v1.4.5 Wave-3: Level-Zero BCS 3-stage pipelined prefill AllGather across 4 same-RC cards.
    if (want_bcs && fab.size() >= 4) {
      bcs_cap_bytes_ = std::max<size_t>(size_t{4} << 20, std::min<size_t>(region_bytes_, size_t{8} << 20));
      bcs_cap_bytes_ = (bcs_cap_bytes_ + 255u) & ~size_t{255};
      bool ok = true;
      for (int r = 0; r < 4 && ok; ++r) {
        ze_device_handle_t zdev = fab.ze_device(static_cast<size_t>(r));
        ze_command_queue_desc_t qd{};
        qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        qd.ordinal = fab.copy(static_cast<size_t>(r)).ordinal();
        qd.index = 0;
        qd.flags = 0;
        qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        qd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
        if (zeCommandListCreateImmediate(fab.ze_context(), zdev, &qd, &bcs_list_[r]) != ZE_RESULT_SUCCESS) {
          ok = false;
          break;
        }
        ze_event_pool_desc_t epd{};
        epd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
        epd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
        epd.count = static_cast<uint32_t>(2 * kBcsMaxLanes * 4);
        if (zeEventPoolCreate(fab.ze_context(), &epd, 1, &zdev, &bcs_epool_[r]) != ZE_RESULT_SUCCESS) {
          ok = false;
          break;
        }
        for (int pr = 0; pr < 2 && ok; ++pr) {
          bcs_send_[r][pr] = static_cast<uint8_t *>(fab.alloc(static_cast<size_t>(r), bcs_cap_bytes_));
          for (int s = 0; s < 4; ++s)
            bcs_recv_[r][pr][s] = (s == r) ? nullptr : static_cast<uint8_t *>(fab.alloc_stage(static_cast<size_t>(r), bcs_cap_bytes_));
          for (int t = 0; t < kBcsMaxLanes && ok; ++t) {
            for (int p = 0; p < 4 && ok; ++p) {
              ze_event_desc_t ed{};
              ed.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
              ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
              ed.wait = ZE_EVENT_SCOPE_FLAG_HOST;
              ed.index = static_cast<uint32_t>((pr * kBcsMaxLanes + t) * 4 + p);
              if (zeEventCreate(bcs_epool_[r], &ed, &bcs_ev_[r][pr][t][p]) != ZE_RESULT_SUCCESS) ok = false;
            }
          }
        }
      }
      if (ok) {
        bulk_bcs_on_ = true;
      } else {
        destroy_bcs();
      }
    }
    std::printf("tp4: peer exchange over Fabric mailboxes (Qwen protocol: data word = flag), %d rows per call at most%s, %.2f MiB per card, spin limit %.1f s = %llu device ticks (%.1f MHz), take threads %zu, moe xchg %d (threads %zu), wire_i8 %d, bcs_prefill %d\n", peer_rows_,
                peer_big_ ? (" (prompt chunks up to " + std::to_string(big_rows_) + " rows too: c765 big mode, region-bound only)").c_str() : "", static_cast<double>(total) / 1048576.0, spin_s,
                static_cast<unsigned long long>(wait_cycles_), rate / 1e6, take_threads_, moe_xchg_, moe_threads_, wire_i8_ ? 1 : 0, bulk_bcs_on_ ? 1 : 0);
  }
  // c787 (probe only): change the exchange configuration between phases, from ONE thread while no rank is inside a collective (all ranks parked at a barrier)
  void set_xchg_cfg(int moe_mode, size_t moe_threads, size_t take_threads) {
    moe_xchg_ = moe_mode;
    moe_threads_ = moe_threads;
    take_threads_ = take_threads;
  }
  bool peer_on() const { return fab_ != nullptr; }
  int xchg_all() const { return xchg_all_; }  // c814: callers pass fast = (xchg_all() >= 1) and w16 = (xchg_all() >= 2 && the rows are exact in bf16)
  bool moe_wire16() const { return moe_xchg_ >= 2; }  // every MoE segment (4-byte elements, even slice) then travels as bf16; the caller checks its slices are even  // c787b: the caller then fp8-round-trips its activation SLICES before the gather (blocks of 32 never straddle a slice) and skips the post-gather round trip
  void destroy_bcs() {
    for (int r = 0; r < 4; ++r) {
      if (bcs_list_[r]) zeCommandListHostSynchronize(bcs_list_[r], UINT64_MAX);
      for (int pr = 0; pr < 2; ++pr)
        for (int t = 0; t < kBcsMaxLanes; ++t)
          for (int p = 0; p < 4; ++p)
            if (bcs_ev_[r][pr][t][p]) {
              zeEventDestroy(bcs_ev_[r][pr][t][p]);
              bcs_ev_[r][pr][t][p] = nullptr;
            }
      if (bcs_epool_[r]) {
        zeEventPoolDestroy(bcs_epool_[r]);
        bcs_epool_[r] = nullptr;
      }
      if (bcs_list_[r]) {
        zeCommandListDestroy(bcs_list_[r]);
        bcs_list_[r] = nullptr;
      }
      if (fab_) {
        for (int pr = 0; pr < 2; ++pr) {
          if (bcs_send_[r][pr]) { fab_->release(bcs_send_[r][pr]); bcs_send_[r][pr] = nullptr; }
          for (int s = 0; s < 4; ++s)
            if (bcs_recv_[r][pr][s]) { fab_->release(bcs_recv_[r][pr][s]); bcs_recv_[r][pr][s] = nullptr; }
        }
      }
    }
    bulk_bcs_on_ = false;
  }
  bool wire_i8() const { return wire_i8_; }
  bool bcs_prefill_on() const { return bulk_bcs_on_; }
  ~Exchange() {
    if (fab_) {
      for (auto &c : cards_)
        if (c.q) try { c.q->wait(); } catch (...) {}
      destroy_bcs();
      for (size_t r = 0; r < mb_.size(); ++r) {
        fab_->release(mb_[r]);
        sycl::free(status_[r], *cards_[r].q);
      }
    }
  }
  // c721: called by the server at the START of every request, from one thread while no stage thread runs. Drains every queue, then (after a dropped / timed-out / aborted request, or when the ranks'
  // sequence numbers differ) clears every mailbox flag and the status words and restarts the sequence at 0 on all ranks, so one failure cannot corrupt a later request.
  void begin_request() {
    if (!fab_) return;
    for (auto &c : cards_) c.q->wait();
    bool same = true;
    for (size_t r = 1; r < seq_.size(); ++r) same = same && seq_[r] == seq_[0];
    if (!same) poisoned_.store(true);
    if (!poisoned_.load()) return;
    const size_t total = static_cast<size_t>(2) * ranks_ * region_bytes_;
    for (int r = 0; r < ranks_; ++r) {
      px::fill_empty(*cards_[static_cast<size_t>(r)].q, reinterpret_cast<uint32_t *>(mb_[static_cast<size_t>(r)]), static_cast<int64_t>(total / 4));  // every word empty (c726 protocol), uncached (c751)
      px::clear_status(*cards_[static_cast<size_t>(r)].q, status_[static_cast<size_t>(r)]);
      cards_[static_cast<size_t>(r)].q->wait();
      seq_[static_cast<size_t>(r)] = 0;
    }
    aborted_.store(false);
    poisoned_.store(false);
    std::fprintf(stderr, "tp4 peer exchange: reset after a failed request (flags cleared, sequence restarted)\n");
  }
  // fatal-to-the-request check of the spin timeouts (called by the server after every step, from one thread, with the queues idle)
  void check_peer() {
    if (!fab_) return;
    try {
      for (auto &c : cards_) c.q->wait_and_throw();  // c751: surfaces an asynchronous device error (device lost) here, before the status snapshot; the probe switch / mailbox reset below needs idle queues
    } catch (const std::exception &e) {
      poisoned_.store(true);
      throw std::runtime_error(std::string("tp4 peer exchange: device error while waiting for the queues (the request is dropped): ") + e.what());
    }
    // c751: called at step boundaries only (the server after every forward step / request, never per collective): ONE snapshot kernel + ONE async copy per card, then one wait
    uint32_t st = 0;
    uint32_t snap[4][16] = {};
    for (size_t r = 0; r < status_.size() && r < 4; ++r) {
      if (!cards_[r].q->is_in_order()) throw std::runtime_error("tp4 peer: check_peer needs in-order queues");
      px::snapshot_status(*cards_[r].q, status_[r]);
      cards_[r].q->memcpy(snap[r], status_[r] + 16, sizeof(snap[r]));
    }
    for (size_t r = 0; r < status_.size() && r < 4; ++r) cards_[r].q->wait_and_throw();
    for (size_t r = 0; r < status_.size() && r < 4; ++r) {
      st |= snap[r][0];
      if (snap[r][0]) {
        px::clear_status(*cards_[r].q, status_[r]);
        cards_[r].q->wait();
      }
    }
    if (st) {
      poisoned_.store(true);  // the mailboxes / sequence numbers of the dropped request are in an unknown state: begin_request() rebuilds them
      throw std::runtime_error((st & px::kErrBounds) ? "tp4 peer exchange: a kernel found a chunk outside the mailbox region or a null pointer (status bit 2): the request is dropped"
                                                     : "tp4 peer exchange: a spin kernel timed out: the request is dropped");
    }
    // c726: probe switch from a file (timing probes without a restart; read between steps, the queues are idle) and per-call collective counts
    if (const char *pf = std::getenv("XEN_DS41_TP4_PEER_PROBE_FILE")) {
      if (std::FILE *f = std::fopen(pf, "r")) {
        int v = 0;
        if (std::fscanf(f, "%d", &v) == 1 && v != peer_probe_) {
          peer_probe_ = v;  // a probe that skips takes leaves full slots: empty every mailbox again and restart the sequence
          for (size_t r = 0; r < mb_.size(); ++r) {
            px::fill_empty(*cards_[r].q, reinterpret_cast<uint32_t *>(mb_[r]), 2 * static_cast<int64_t>(ranks_) * static_cast<int64_t>(region_bytes_ / 4));
            cards_[r].q->wait();
          }
          std::fill(seq_.begin(), seq_.end(), 0u);
        }
        std::fclose(f);
      }
    }
    if (std::getenv("XEN_DS41_TP4_STATS")) {
      const uint64_t g = n_gather_.load(), b = n_bcast_.load(), e = n_embed_.load(), r = n_reduce_.load();
      if (g + b + e + r != stat_prev_[0] + stat_prev_[1] + stat_prev_[2] + stat_prev_[3])
        std::printf("tp4 stats: collectives this call %llu (gathers %llu broadcasts %llu embeds %llu reduces %llu) probe %d\n", static_cast<unsigned long long>(g + b + e + r - stat_prev_[0] - stat_prev_[1] - stat_prev_[2] - stat_prev_[3]),
                    static_cast<unsigned long long>(g - stat_prev_[0]), static_cast<unsigned long long>(b - stat_prev_[1]), static_cast<unsigned long long>(e - stat_prev_[2]), static_cast<unsigned long long>(r - stat_prev_[3]), peer_probe_);
      stat_prev_[0] = g, stat_prev_[1] = b, stat_prev_[2] = e, stat_prev_[3] = r;
    }
  }

  // Local slice on every card is `src_dev` ([rows][slice_elems] of elem_bytes). Cards in dst_mask receive the full
  // rows ([rows][full_elems]) in `dst_dev` (may equal src_dev when the buffer is the same scratch). Enumeration-size
  // values per element; byte copies only.
  // c787: moe = true marks the two MoE exchanges (act gather, combine); with XEN_DS41_MOE_XCHG set they use the batched-message kernels (same layout and bits)
  void gather_rows(int rank, const void *src_dev, void *dst_dev, int rows, int64_t slice_elems, int64_t full_elems, int elem_bytes,
                   uint32_t dst_mask = 0xffffffffu, bool moe = false, bool fast = false, bool w16 = false) {
    if (rows < 0 || slice_elems < 0 || full_elems != slice_elems * ranks_ || elem_bytes < 1) throw std::invalid_argument("tp4::Exchange::gather_rows: bad layout");
    if (rows == 0) return;
    const size_t slice_bytes = static_cast<size_t>(rows) * static_cast<size_t>(slice_elems) * static_cast<size_t>(elem_bytes);
    const size_t full_bytes = static_cast<size_t>(rows) * static_cast<size_t>(full_elems) * static_cast<size_t>(elem_bytes);
    layout_.check(slice_bytes, full_bytes);
    const bool bcs_i8 = wire_i8_ && elem_bytes == 4 && (slice_elems % 32) == 0 && (w16 || (moe && moe_xchg_ >= 2));
    const size_t bcs_need = bcs_i8 ? static_cast<size_t>(rows) * px::bcs_i8_row_bytes(slice_elems) : slice_bytes;
    const int bcs_min_rows = peer_big_ ? 512 : 32;
    if (bulk_bcs_on_ && !capture_[static_cast<size_t>(rank)] && rows >= bcs_min_rows && (slice_elems * elem_bytes) % 4 == 0 &&
        bcs_need >= 65536 && bcs_need <= bcs_cap_bytes_ && src_dev != nullptr) {
      bcs_gather_rows(rank, src_dev, (dst_mask & (1u << rank)) ? dst_dev : nullptr, rows, slice_elems, elem_bytes, bcs_i8);
      return;
    }
    if (peer_ok(rows, slice_bytes, full_bytes)) {
      peer_gather_rows(rank, src_dev, dst_dev, rows, slice_elems, elem_bytes, dst_mask, moe, fast, w16);
      return;
    }
    wait_last_h2d(rank);
    Card &me = cards_[static_cast<size_t>(rank)];
    auto ev = me.q->memcpy(me.block + layout_.slice_off, src_dev, slice_bytes);
    ev.wait();
    barrier(rank);
    if (par_host_) {  // c763: each receiver assembles its own full rows (the slices are all in pinned host memory after the first barrier)
      if (dst_mask & (1u << rank)) {
        if (ranks_ > 8) throw std::runtime_error("c763 par_host: more than 8 ranks");
        const uint8_t *slices[8];
        for (int r = 0; r < ranks_; ++r) slices[r] = cards_[static_cast<size_t>(r)].block + layout_.slice_off;
        host_gather_rows(slices, me.block + layout_.full_off, ranks_, rows, slice_elems, full_elems, elem_bytes);
      }
    } else if (rank == 0) {
      std::vector<const uint8_t *> slices(static_cast<size_t>(ranks_));
      std::vector<uint8_t *> dsts(static_cast<size_t>(ranks_), nullptr);
      for (int r = 0; r < ranks_; ++r) {
        slices[static_cast<size_t>(r)] = cards_[static_cast<size_t>(r)].block + layout_.slice_off;
        if (dst_mask & (1u << r)) dsts[static_cast<size_t>(r)] = cards_[static_cast<size_t>(r)].block + layout_.full_off;
      }
      host_gather_rows_to(slices.data(), dsts.data(), dst_mask, ranks_, rows, slice_elems, full_elems, elem_bytes);
    }
    barrier(rank);  // no rank overwrites its slice area (next collective) while another still reads it
    if (dst_mask & (1u << rank)) {
      auto h = me.q->memcpy(dst_dev, me.block + layout_.full_off, full_bytes);
      last_h2d_[static_cast<size_t>(rank)] = h;
      has_last_[static_cast<size_t>(rank)] = 1;
    }
  }

  // One owner broadcasts `bytes` from its device to every card's `dst_dev`.
  void broadcast(int rank, int owner, const void *src_dev, void *dst_dev, size_t bytes) {
    if (bytes == 0) return;
    layout_.check(bytes, bytes);
    if (owner < 0 || owner >= ranks_) throw std::invalid_argument("tp4::Exchange::broadcast: bad owner");
    if (fab_ && (peer_kinds_ & 2) && bytes % 4 == 0 && static_cast<size_t>(pad32(static_cast<int64_t>(bytes / 4)) + px::kChunk) * 4 <= region_bytes_) {  // same answer on every rank (sizes are identical): no rank throws while others spin
      peer_broadcast(rank, owner, src_dev, dst_dev, bytes);  // int32 payload (ids, nvalid)
      return;
    }
    wait_last_h2d(rank);
    Card &me = cards_[static_cast<size_t>(rank)];
    if (rank == owner) {
      auto ev = me.q->memcpy(me.block + layout_.slice_off, src_dev, bytes);
      ev.wait();
    }
    barrier(rank);
    if (rank == 0) {
      const uint8_t *src = cards_[static_cast<size_t>(owner)].block + layout_.slice_off;
      for (int r = 0; r < ranks_; ++r) std::memcpy(cards_[static_cast<size_t>(r)].block + layout_.full_off, src, bytes);
    }
    barrier(rank);
    auto h = me.q->memcpy(dst_dev, me.block + layout_.full_off, bytes);
    last_h2d_[static_cast<size_t>(rank)] = h;
    has_last_[static_cast<size_t>(rank)] = 1;
  }

  // Token rows split by vocab row owner: card r owns ids in [r*vocab_slice, (r+1)*vocab_slice). `embed_dev` is this
  // card's slice [vocab_slice][hidden] bf16; `dst_dev` receives the full [rows][hidden] bf16 rows on every card.
  void gather_embed_rows(int rank, const int32_t *ids, int rows, int hidden, int vocab, const uint16_t *embed_dev, uint16_t *dst_dev) {
    if (!ids || rows < 0 || hidden <= 0 || vocab <= 0 || vocab % ranks_) throw std::invalid_argument("tp4::Exchange::gather_embed_rows: bad args");
    if (rows == 0) return;
    const size_t row_bytes = static_cast<size_t>(hidden) * 2;
    const size_t full_bytes = static_cast<size_t>(rows) * row_bytes;
    layout_.check(full_bytes, full_bytes);
    if (fab_ && (peer_kinds_ & 4) && rows <= px::kMaxEmbedRows && rows <= peer_rows_ && (full_bytes + px::kChunk * 4) <= region_bytes_ && (hidden / 2) % px::kChunk == 0 && hidden % 2 == 0) {
      peer_embed(rank, ids, rows, hidden, vocab, embed_dev, dst_dev);
      return;
    }
    wait_last_h2d(rank);
    const int vs = vocab / ranks_;
    Card &me = cards_[static_cast<size_t>(rank)];
    bool copied = false;
    for (int t = 0; t < rows; ++t) {
      const int id = ids[t];
      if (id < 0 || id >= vocab) throw std::out_of_range("tp4::Exchange::gather_embed_rows: token id outside vocab");
      if (id / vs != rank) continue;
      const uint16_t *src = embed_dev + static_cast<size_t>(id - rank * vs) * static_cast<size_t>(hidden);
      me.q->memcpy(me.block + layout_.slice_off + static_cast<size_t>(t) * row_bytes, src, row_bytes);
      copied = true;
    }
    if (copied) me.q->wait();
    barrier(rank);
    if (rank == 0) {
      std::vector<const uint8_t *> tables(static_cast<size_t>(ranks_));
      for (int r = 0; r < ranks_; ++r) tables[static_cast<size_t>(r)] = cards_[static_cast<size_t>(r)].block + layout_.slice_off;
      for (int r = 0; r < ranks_; ++r) host_gather_embed_rows(tables.data(), cards_[static_cast<size_t>(r)].block + layout_.full_off, ids, rows, Geom{ranks_, hidden, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, vocab, 0, 0, 0, 0}, 2);
    }
    barrier(rank);
    auto h = me.q->memcpy(dst_dev, me.block + layout_.full_off, full_bytes);
    last_h2d_[static_cast<size_t>(rank)] = h;
    has_last_[static_cast<size_t>(rank)] = 1;
  }

  // ---- c726 (Qwen-layout mode): fewer, fused collectives ----------------------------------------------------------------------------------
  struct GatherSeg {
    const void *src;
    void *dst;  // null: this rank takes (the run-ahead bound) but assembles nothing
    int64_t slice_elems;  // per row
    int elem_bytes;
    int rows;
    bool w16 = false;  // c814: the caller guarantees every element is exactly representable in bf16 (fp32 payload, even slice): it may travel as bf16 pairs (XEN_DS41_XCHG_ALL=2)
  };
  struct BcastSeg {
    const void *src;
    void *dst;
    size_t bytes;
  };
  // two int32 buffers (ids, nvalid) broadcast from one owner in ONE collective
  void broadcast2(int rank, int owner, const BcastSeg &a, const BcastSeg &b) {
    if (fab_ && (peer_kinds_ & 2) && a.bytes % 4 == 0 && b.bytes % 4 == 0 && static_cast<size_t>(pad32(a.bytes / 4) + pad32(b.bytes / 4) + px::kChunk) * 4 <= region_bytes_) {
      BcastSeg sg[2] = {a, b};
      peer_broadcast_segs(rank, owner, sg, 2);
      return;
    }
    broadcast(rank, owner, a.src, a.dst, a.bytes);
    broadcast(rank, owner, b.src, b.dst, b.bytes);
  }
  // up to 4 gathers (each with its own row count) in one collective; host-staged fallback = one gather per segment (same numbers)
  // returns true when the collective ran on the peer path, false when it fell back to the host-staged gathers (the probe counts both)
  bool gather_multi(int rank, const GatherSeg *segs, int nseg, bool moe = false, bool fast = false) {
    if (nseg < 1 || nseg > 4) throw std::invalid_argument("tp4::Exchange::gather_multi: 1..4 segments");
    bool ok = fab_ && (peer_kinds_ & 1);
    int64_t words = 0;
    for (int i = 0; i < nseg && ok; ++i) {
      const int64_t sb = segs[i].slice_elems * segs[i].elem_bytes;
      ok = sb % 4 == 0 && segs[i].rows > 0 && (peer_big_ || segs[i].rows <= peer_rows_);  // c751: same row limit as gather_rows; c765 big mode: only the region bound below
      const int wm = seg_wire_mode(segs[i], moe);
      words += static_cast<int64_t>(segs[i].rows) * pad32(wm == 2 ? px::wire_i8_words(segs[i].slice_elems) : wm == 1 ? sb / 8 : sb / 4);
    }
    if (ok && static_cast<size_t>(words) * 4 <= region_bytes_) {
      // c750: the peer-vs-host choice above uses the shapes only (identical on every rank); a null source here is a caller bug and throws loudly on this rank (the other ranks' bounded spin then reports the timeout instead of a mixed peer / host hang)
      for (int i = 0; i < nseg; ++i)
        if (!segs[i].src) throw std::invalid_argument("tp4::Exchange::gather_multi: null source on the peer path (rank-uniform decision)");
      peer_gather_segs(rank, segs, nseg, moe, fast);
      return true;
    }
    for (int i = 0; i < nseg; ++i)
      if (!segs[i].dst) throw std::invalid_argument("tp4::Exchange::gather_multi: the host-staged path needs a destination for every segment");
    for (int i = 0; i < nseg; ++i)
      gather_rows(rank, segs[i].src, segs[i].dst, segs[i].rows, segs[i].slice_elems, segs[i].slice_elems * ranks_, segs[i].elem_bytes, 0xffffffffu, moe, fast, segs[i].w16);
    return false;
  }
  // fp32 all-reduce of a [n] partial (every rank holds its own): out = (p0 + p1) + (p2 + p3), identical bits on every rank. One collective on the peer path;
  // host-staged: gather every partial and add in the same order (slow path, prompt chunks).
  void reduce_sum(int rank, const float *partial_dev, float *out_dev, int64_t n) {
    if (n <= 0) return;
    if (ranks_ != 4) throw std::runtime_error("tp4::Exchange::reduce_sum: the Qwen layout reduce is written for exactly 4 cards");
    if (fab_ && (peer_kinds_ & 1) && static_cast<size_t>(pad32(n)) * 4 <= region_bytes_) {
      peer_reduce(rank, partial_dev, out_dev, n);
      return;
    }
    throw std::runtime_error("tp4::Exchange::reduce_sum: the host-staged path is not wired (the Qwen layout mode needs the peer exchange and <= peer_rows rows per call)");
  }
  int peer_rows() const { return peer_rows_; }
  bool peer_big() const { return peer_big_; }
  size_t region_bytes() const { return region_bytes_; }
  // rows of D fp32 one reduce collective can carry (the mailbox region bound)
  // c751: exact: the largest R with pad32(R * D) words in a region (D = 5120 is a multiple of 32, so there is no padding; the loop covers other D)
  int reduce_max_rows(int D) const {
    int n = std::max(1, static_cast<int>(region_bytes_ / (static_cast<size_t>(D) * 4)));
    while (n > 1 && static_cast<size_t>(pad32(static_cast<int64_t>(n) * D)) * 4 > region_bytes_) --n;
    return n;
  }
  // c726: startup check of the Qwen-layout mode (fails before any request): peer exchange on, 4 cards, a region that holds peer_rows x hidden fp32
  void check_qwen_ready(int hidden) const {
    if (!fab_ || ranks_ != 4) throw std::runtime_error("XEN_DS41_TP4_QWEN=1 needs the peer exchange (XEN_P2P_MODE=peer, one root complex) and exactly 4 cards");
    if (static_cast<size_t>(hidden) * 4 + 128 > region_bytes_) throw std::runtime_error("XEN_DS41_TP4_QWEN=1: the mailbox region is smaller than one row of hidden fp32");
  }
  bool peer_rows_ok(int rows) const { return fab_ && rows > 0 && rows <= peer_rows_; }

  // ---- c785 step graph (XEN_DS41_GRAPH=1): a TP4 decode step is recorded into one SYCL graph per card. The peer collectives are plain kernels (send + take), so
  // they record as they are; the only host state in them is the mailbox PARITY of the collective sequence number (baked into the kernels as a region pointer).
  // A recorded step of N collectives starts at parity p; replaying it needs the sequence to be at parity p again and advances it by N (graph_advance). A
  // host-staged collective (waits, host memcpy) cannot be recorded: while capture is on for a rank it throws (wait_last_h2d is the first call of every
  // host-staged path). The graph path needs the full peer set (gathers, broadcasts) and none of the debug switches.
  bool graph_ok() const { return fab_ && peer_probe_ == 0 && !sync_ && !trace_ && (peer_kinds_ & 3) == 3 && !bcast_check_; }
  uint32_t graph_seq(int rank) const { return seq_[static_cast<size_t>(rank)]; }
  void graph_advance(int rank, uint32_t n) { seq_[static_cast<size_t>(rank)] += n; }
  void graph_restore(int rank, uint32_t seq) { seq_[static_cast<size_t>(rank)] = seq; }
  void graph_capture(int rank, bool on) { capture_[static_cast<size_t>(rank)] = on; }

 private:
  // ---- c721 peer collectives (device side only; every rank thread enqueues on its own queue) --------------------------------------------------
  // c765 big mode: no row limit and no full-rows bound (a sender's region holds only its own padded slice rows: peer_gather_segs / validate_segs); the
  // default keeps the c721 / c751 decision unchanged (rows <= peer_rows and the full rows within a region), so decode calls go exactly where they went before.
  bool peer_ok(int rows, size_t slice_bytes, size_t full_bytes) const {
    return fab_ && (peer_kinds_ & 1) && rows > 0 && (peer_big_ || (rows <= peer_rows_ && full_bytes <= region_bytes_)) && (slice_bytes / static_cast<size_t>(rows)) % 4 == 0 &&
           static_cast<size_t>(rows) * static_cast<size_t>(pad32(static_cast<int64_t>(slice_bytes / static_cast<size_t>(rows) / 4))) * 4 <= region_bytes_;
  }
  uint32_t *region(int r, uint32_t parity, int sender) const {
    return reinterpret_cast<uint32_t *>(mb_[static_cast<size_t>(r)] + (static_cast<int64_t>(parity) * ranks_ + sender) * static_cast<int64_t>(region_bytes_));
  }
  int64_t stride_words() const { return static_cast<int64_t>(region_bytes_) / 4; }
  static int64_t pad32(int64_t w) { return (w + px::kChunk - 1) / px::kChunk * px::kChunk; }
  px::Ptr4<uint32_t> all_regions(uint32_t par, int sender) const {
    px::Ptr4<uint32_t> d;
    for (int k = 0; k < ranks_; ++k) d.p[k] = region(k, par, sender);
    return d;
  }
  void peer_gather_rows(int rank, const void *src_dev, void *dst_dev, int rows, int64_t slice_elems, int elem_bytes, uint32_t dst_mask, bool moe = false, bool fast = false, bool w16 = false) {
    if (!src_dev) throw std::invalid_argument("tp4::Exchange::gather_rows: every rank contributes a slice (src_dev is null)");
    if ((dst_mask & (1u << rank)) && !dst_dev) throw std::invalid_argument("tp4::Exchange::gather_rows: this rank is a receiver but dst_dev is null");
    GatherSeg sg{src_dev, (dst_mask & (1u << rank)) ? dst_dev : nullptr, slice_elems, elem_bytes, rows, w16};
    peer_gather_segs(rank, &sg, 1, moe, fast);
  }
  // c726: up to 4 gathers in ONE collective (one send kernel, one take kernel): the segments go back to back in the sender's region.
  int seg_wire_mode(const GatherSeg &sg, bool moe) const {  // 2 = WIRE_I8 (INT8-g32), 1 = BF16 pairs, 0 = raw 32-bit
    if (sg.elem_bytes != 4 || sg.slice_elems % 2 != 0) return 0;
    const bool allow = (moe && moe_xchg_ >= 2) || (sg.w16 && xchg_all_ >= 2);
    if (!allow) return 0;
    if (wire_i8_ && (sg.slice_elems % 32) == 0) return 2;
    return 1;
  }
  bool seg_w16(const GatherSeg &sg, bool moe) const { return seg_wire_mode(sg, moe) >= 1; }
  void bcs_gather_rows(int rank, const void *src_dev, void *dst_dev, int rows, int64_t slice_elems, int elem_bytes, bool use_i8) {
    if (rank == 0) n_gather_.fetch_add(1, std::memory_order_relaxed);
    if (aborted_) throw std::runtime_error("tp4::Exchange: collective aborted after a rank failed");
    sycl::queue &q = *cards_[static_cast<size_t>(rank)].q;
    const uint32_t use = bcs_use_[static_cast<size_t>(rank)]++;
    const int par = static_cast<int>(use & 1u);
    const int ring = static_cast<int>(use % static_cast<uint32_t>(kBcsEvRing));
    const int L = (rows >= 128) ? 3 : 1;
    // Wait for our own Stage-3 consumption of this parity before peers can overwrite bcs_recv_[rank][par].
    if (bcs_s3_has_[rank][par]) {
      bcs_s3_ev_[rank][par].wait();
      bcs_s3_has_[rank][par] = false;
    }
    for (int t = 0; t < L; ++t)
      for (int p = 0; p < 4; ++p)
        if (p != rank) zeEventHostReset(bcs_ev_[rank][par][t][p]);
    barrier(rank);
    const size_t row_b = use_i8 ? px::bcs_i8_row_bytes(slice_elems) : static_cast<size_t>(slice_elems * elem_bytes);
    const int64_t sw = slice_elems * elem_bytes / 4;
    for (int t = 0; t < L; ++t) {
      const int r0 = (rows * t) / L;
      const int rm = (rows * (t + 1)) / L - r0;
      if (rm <= 0) continue;
      const size_t off = static_cast<size_t>(r0) * row_b;
      const size_t bytes = static_cast<size_t>(rm) * row_b;
      if (use >= static_cast<uint32_t>(kBcsEvRing)) bcs_q_ev_[rank][ring][t].wait();
      sycl::event eq;
      if (use_i8) {
        eq = px::bcs_quant_i8(q, static_cast<const float *>(src_dev) + static_cast<int64_t>(r0) * slice_elems, rm, slice_elems,
                              bcs_send_[rank][par] + off);
      } else {
        eq = q.memcpy(bcs_send_[rank][par] + off, static_cast<const uint8_t *>(src_dev) + off, bytes);
      }
      bcs_q_ev_[rank][ring][t] = eq;
      ze_event_handle_t ev_q = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(eq);
      for (int p = 0; p < 4; ++p) {
        if (p == rank) continue;
        zeCommandListAppendMemoryCopy(bcs_list_[rank], bcs_recv_[p][par][rank] + off, bcs_send_[rank][par] + off, bytes,
                                      bcs_ev_[rank][par][t][p], 1, &ev_q);
      }
    }
    barrier(rank);  // All 4 ranks have submitted Stage-2 BCS peer copies.
    sycl::event last_s3;
    bool has_s3 = false;
    for (int t = 0; t < L; ++t) {
      const int r0 = (rows * t) / L;
      const int rm = (rows * (t + 1)) / L - r0;
      if (rm <= 0) continue;
      for (int p = 0; p < 4; ++p)
        if (p != rank) zeEventHostSynchronize(bcs_ev_[p][par][t][rank], UINT64_MAX);
      if (dst_dev) {
        const size_t off = static_cast<size_t>(r0) * row_b;
        if (use_i8) {
          px::Ptr4<const uint8_t> blobs;
          for (int s = 0; s < 4; ++s) blobs.p[s] = (s == rank) ? (bcs_send_[rank][par] + off) : (bcs_recv_[rank][par][s] + off);
          last_s3 = px::bcs_deq_gather_i8(q, blobs, rank, rm, slice_elems, static_cast<float *>(dst_dev) + static_cast<int64_t>(r0) * 4 * slice_elems);
        } else {
          px::Ptr4<const uint32_t> blobs;
          for (int s = 0; s < 4; ++s)
            blobs.p[s] = reinterpret_cast<const uint32_t *>((s == rank) ? (bcs_send_[rank][par] + off) : (bcs_recv_[rank][par][s] + off));
          last_s3 = px::bcs_assemble_raw(q, blobs, rank, rm, sw, static_cast<uint32_t *>(dst_dev) + static_cast<int64_t>(r0) * 4 * sw);
        }
        has_s3 = true;
      }
    }
    if (has_s3) {
      bcs_s3_ev_[rank][par] = last_s3;
      bcs_s3_has_[rank][par] = true;
    }
    barrier(rank);  // All 4 ranks finished synchronizing on bcs_ev_[*][par] before next reuse.
  }
  void peer_gather_segs(int rank, const GatherSeg *segs, int nseg, bool moe = false, bool fast = false) {
    if (rank == 0) n_gather_.fetch_add(1, std::memory_order_relaxed);
    if (aborted_) throw std::runtime_error("tp4::Exchange: collective aborted after a rank failed");
    sycl::queue &q = *cards_[static_cast<size_t>(rank)].q;
    const uint32_t want = ++seq_[static_cast<size_t>(rank)], par = want & 1u;
    if (peer_probe_ == 1) return;
    px::GSegs g;
    g.n = nseg;
    int64_t off = 0;
    for (int i = 0; i < nseg; ++i) {
      px::GSeg &s = g.s[i];
      s.src = static_cast<const uint32_t *>(segs[i].src);
      s.dst = static_cast<uint32_t *>(segs[i].dst);
      s.w16 = seg_wire_mode(segs[i], moe);  // 2 = WIRE_I8, 1 = bf16, 0 = raw
      s.orig_elems = static_cast<int32_t>(segs[i].slice_elems);
      s.sw = s.w16 == 2 ? px::wire_i8_words(segs[i].slice_elems) : (segs[i].slice_elems * segs[i].elem_bytes / (s.w16 == 1 ? 8 : 4));
      s.pw = pad32(s.sw);
      s.cpr = static_cast<int32_t>(s.pw / px::kChunk);
      s.rows = segs[i].rows;
      s.off = off;
      off += static_cast<int64_t>(segs[i].rows) * s.pw;
    }
    if (static_cast<size_t>(off) * 4 > region_bytes_) throw std::runtime_error("tp4 peer gather: the segments do not fit a mailbox region");
    validate_segs(g, 0, true, "gather");
    uint32_t *const err = status_[static_cast<size_t>(rank)];
    const int64_t rw = static_cast<int64_t>(region_bytes_ / 4);
    std::string what;
    if (trace_ || sync_) {
      for (int i = 0; i < nseg; ++i)
        what += "seg" + std::to_string(i) + "(rows " + std::to_string(segs[i].rows) + " sw " + std::to_string(g.s[i].sw) + " pw " + std::to_string(g.s[i].pw) + " off " + std::to_string(g.s[i].off) + (segs[i].src ? "" : " SRC-NULL") + (segs[i].dst ? "" : " dst-null") + ") ";
      what += "end " + std::to_string(off) + "/" + std::to_string(rw);
      trace(rank, "gather", want, what.c_str());
    }
    // c726: two kernels: one send (an uncached block store of every 128-byte chunk into the four ranks' regions; the data words ARE the flags) and one
    // take + assemble (spin on the own region, assemble the full rows, empty the slots). Ranks that receive nothing still take (that bounds the run-ahead).
    // c757: gathers carry the same +1 bias as the broadcasts (xm = 1, exact for every 32-bit word except 0xFFFFFFFE, which is flagged as an error by the sender). With xm = 0 a payload word 0xFFFFFFFF (an int32 -1,
    // or an all-ones float / bf16-pair NaN) equals the empty pattern and was silently remapped to the canonical NaN 0x7fc00000 (audit 9e49c31: possible cause of the open prompt-size wrong-data case).
    bool any_wire_comp = false;
    for (int i = 0; i < nseg; ++i) any_wire_comp |= g.s[i].w16 != 0;
    if (((moe && moe_xchg_ >= 1) || (fast && xchg_all_ >= 1) || any_wire_comp) && peer_probe_ == 0) {  // c787: batched messages (same words, same regions, same parity)
      px::send_gather_fast(q, g, all_regions(par, rank), 1u, rw, err);
      px::take_gather_fast(q, g, region(rank, par, 0), stride_words(), ranks_, 1u, wait_cycles_, err, moe_threads_);
      if (sync_) finish(rank, "gather", want, what);
      return;
    }
    px::send_gather(q, g, all_regions(par, rank), 1u, rw, err);
    if (peer_probe_ == 2) return;
    px::take_gather(q, g, region(rank, par, 0), stride_words(), ranks_, 1u, wait_cycles_, err, take_threads_);
    if (sync_) finish(rank, "gather", want, what);
  }
  void peer_broadcast(int rank, int owner, const void *src_dev, void *dst_dev, size_t bytes) {
    BcastSeg sg{src_dev, dst_dev, bytes};
    peer_broadcast_segs(rank, owner, &sg, 1);
  }
  void peer_broadcast_segs(int rank, int owner, const BcastSeg *segs, int nseg) {
    if (rank == 0) n_bcast_.fetch_add(1, std::memory_order_relaxed);
    if (aborted_) throw std::runtime_error("tp4::Exchange: collective aborted after a rank failed");
    sycl::queue &q = *cards_[static_cast<size_t>(rank)].q;
    const uint32_t want = ++seq_[static_cast<size_t>(rank)], par = want & 1u;
    if (peer_probe_ == 1) return;
    px::GSegs g;
    g.n = nseg;
    int64_t off = 0;
    for (int i = 0; i < nseg; ++i) {
      if ((rank == owner && !segs[i].src) || !segs[i].dst) throw std::invalid_argument("tp4::Exchange::broadcast: null pointer");
      px::GSeg &s = g.s[i];
      s.src = static_cast<const uint32_t *>(segs[i].src);
      s.dst = static_cast<uint32_t *>(segs[i].dst);
      s.sw = static_cast<int64_t>(segs[i].bytes / 4);
      s.pw = pad32(s.sw);
      s.cpr = static_cast<int32_t>(s.pw / px::kChunk);
      s.rows = 1;  // one row of pw words (same accounting as a gather: rows * pw)
      s.off = off;
      off += s.pw;
    }
    validate_segs(g, px::kChunk, rank == owner, "broadcast");
    if (trace_ || sync_) {  // (strings are built only in diagnosis runs)
      std::string w = "owner " + std::to_string(owner) + " n " + std::to_string(nseg) + " pw0 " + std::to_string(g.s[0].pw) + (nseg > 1 ? " pw1 " + std::to_string(g.s[1].pw) : std::string());
      trace(rank, "bcast", want, w.c_str());
    }
    const uint32_t xm = 1u;  // int32 payload travels as value + 1: -1 (0xFFFFFFFF, the empty pattern) becomes 0 (xor 0x80000000 came back as 0x7FFFFFFE on this toolchain: measured c726)
    px::send_bcast(q, g, rank == owner, all_regions(par, rank), xm, static_cast<int64_t>(region_bytes_ / 4), status_[static_cast<size_t>(rank)]);
    if (peer_probe_ == 2) return;
    const bool bcheck = bcast_check_;
    std::vector<uint32_t> pre;
    if (bcheck && rank == owner) {  // DEBUG: the owner's words BEFORE the take overwrites them in place
      q.wait();
      pre.resize(static_cast<size_t>(g.s[0].sw));
      q.memcpy(pre.data(), g.s[0].src, pre.size() * 4).wait();
    }
    px::take_bcast(q, g, region(rank, par, 0), stride_words(), owner, ranks_, xm, wait_cycles_, status_[static_cast<size_t>(rank)], take_threads_);
    if (sync_) finish(rank, "bcast", want, "owner " + std::to_string(owner));
    if (bcast_check_) {  // DEBUG: compare every rank's received words with the owner's source (slow: waits on the queue)
      q.wait();
      std::vector<uint32_t> got(static_cast<size_t>(g.s[0].sw));
      q.memcpy(got.data(), g.s[0].dst, got.size() * 4).wait();
      std::vector<uint32_t> src;
      if (rank == owner) src = pre;  // pre-take words of the owner
      std::lock_guard<std::mutex> lk(dbg_mu_);
      auto &e = dbg_[want];
      if (rank == owner) e.src = src;
      e.got[rank] = got;
      e.n++;
      if (e.n == ranks_) {
        size_t bad = 0;
        for (int r = 0; r < ranks_; ++r)
          for (size_t i = 0; i < e.src.size() && i < e.got[r].size(); ++i)
            if (e.got[r][i] != e.src[i] && bad++ < 8) std::printf("BCAST-CHECK seq %u rank %d word %zu got %08x want %08x (words %zu)\n", want, r, i, e.got[r][i], e.src[i], e.src.size());
        if (!bad) std::printf("BCAST-CHECK seq %u ok (%zu words)\n", want, e.src.size());
        dbg_.erase(want);
      }
    }
  }
  void peer_reduce(int rank, const float *partial, float *out, int64_t n) {
    if (aborted_) throw std::runtime_error("tp4::Exchange: collective aborted after a rank failed");
    sycl::queue &q = *cards_[static_cast<size_t>(rank)].q;
    const uint32_t want = ++seq_[static_cast<size_t>(rank)], par = want & 1u;
    if (rank == 0) n_reduce_.fetch_add(1, std::memory_order_relaxed);
    if (peer_probe_ == 1) return;
    px::GSegs g;
    g.n = 1;
    g.s[0].src = reinterpret_cast<const uint32_t *>(partial);
    g.s[0].dst = nullptr;
    g.s[0].sw = n;
    g.s[0].pw = pad32(n);
    g.s[0].cpr = static_cast<int32_t>(g.s[0].pw / px::kChunk);
    g.s[0].rows = 1;
    validate_segs(g, 0, true, "reduce");
    if (!out) throw std::runtime_error("tp4 peer reduce: null output");
    if (trace_) trace(rank, "reduce", want, ("n " + std::to_string(n) + " pw " + std::to_string(g.s[0].pw)).c_str());
    if (wire_i8_ && (n % 32) == 0 && peer_probe_ == 0) {
      px::send_reduce_i8(q, partial, n, all_regions(par, rank), static_cast<int64_t>(region_bytes_ / 4), status_[static_cast<size_t>(rank)]);
      px::take_reduce_i8(q, region(rank, par, 0), stride_words(), out, n, ranks_, 0.0f, wait_cycles_, status_[static_cast<size_t>(rank)], take_threads_);
    } else {
      px::send_gather(q, g, all_regions(par, rank), 0u, static_cast<int64_t>(region_bytes_ / 4), status_[static_cast<size_t>(rank)]);
      if (peer_probe_ == 2) return;
      px::take_reduce(q, region(rank, par, 0), stride_words(), out, n, g.s[0].pw, ranks_, 0.0f, wait_cycles_, status_[static_cast<size_t>(rank)], take_threads_);
    }
    if (sync_) finish(rank, "reduce", want, "n " + std::to_string(n));
  }
  void peer_embed(int rank, const int32_t *ids, int rows, int hidden, int vocab, const uint16_t *embed_dev, uint16_t *dst_dev) {
    if (rank == 0) n_embed_.fetch_add(1, std::memory_order_relaxed);
    if (!embed_dev || !dst_dev) throw std::invalid_argument("tp4::Exchange::gather_embed_rows: null pointer");
    if (peer_probe_ == 1) return;
    if (aborted_) throw std::runtime_error("tp4::Exchange: collective aborted after a rank failed");
    sycl::queue &q = *cards_[static_cast<size_t>(rank)].q;
    const uint32_t want = ++seq_[static_cast<size_t>(rank)], par = want & 1u;
    const int vs = vocab / ranks_;
    if (rows > px::kMaxEmbedRows) throw std::invalid_argument("tp4::Exchange::gather_embed_rows: more rows than the peer embed table holds");
    px::EmbedRows er;
    er.n = rows;
    for (int t = 0; t < rows; ++t) {
      const int id = ids[t];
      if (id < 0 || id >= vocab) throw std::out_of_range("tp4::Exchange::gather_embed_rows: token id outside vocab");
      er.owner[t] = id / vs;
      er.src_word[t] = static_cast<int64_t>(id - er.owner[t] * vs) * hidden / 2;
    }
    const int64_t row_words = hidden / 2;
    if (row_words % px::kChunk) throw std::invalid_argument("tp4::Exchange::gather_embed_rows: hidden/2 must be a multiple of 32");
    if ((px::kChunk + static_cast<int64_t>(rows) * row_words) * 4 > static_cast<int64_t>(region_bytes_)) throw std::runtime_error("tp4 peer embed: the rows do not fit a mailbox region");
    if (trace_) trace(rank, "embed", want, ("rows " + std::to_string(rows) + " row_words " + std::to_string(row_words)).c_str());
    px::send_embed(q, reinterpret_cast<const uint32_t *>(embed_dev), er, rank, row_words, all_regions(par, rank), static_cast<int64_t>(region_bytes_ / 4), status_[static_cast<size_t>(rank)]);
    if (peer_probe_ == 2) return;
    px::take_embed(q, region(rank, par, 0), stride_words(), reinterpret_cast<uint32_t *>(dst_dev), er, row_words, ranks_, wait_cycles_, status_[static_cast<size_t>(rank)]);
    if (sync_) finish(rank, "embed", want, "rows " + std::to_string(rows));
  }

  // ---- c751 diagnostics and host-side validation ---------------------------------------------------------------------------------------------
  uint32_t read_status(size_t r) {
    if (!cards_[r].q->is_in_order()) throw std::runtime_error("tp4 peer: read_status needs an in-order queue");
    px::snapshot_status(*cards_[r].q, status_[r]);
    uint32_t v[16] = {};
    cards_[r].q->memcpy(v, status_[r] + 16, sizeof(v)).wait();
    return v[0];
  }
  void trace(int rank, const char *kind, uint32_t want, const char *what) const {
    if (trace_) std::fprintf(stderr, "tp4-trace rank %d seq %u %s %s\n", rank, want, kind, what);
  }
  // after a collective is enqueued: with XEN_DS41_TP4_SYNC=1 wait for it and throw with its description (a device fault then names the collective)
  void finish(int rank, const char *kind, uint32_t want, const std::string &what) {
    if (!sync_) return;
    try {
      cards_[static_cast<size_t>(rank)].q->wait_and_throw();
    } catch (const std::exception &e) {
      throw std::runtime_error(std::string("tp4 peer ") + kind + " seq " + std::to_string(want) + " rank " + std::to_string(rank) + " [" + what + "]: " + e.what());
    }
    const uint32_t st = read_status(static_cast<size_t>(rank));
    if (st) throw std::runtime_error(std::string("tp4 peer ") + kind + " seq " + std::to_string(want) + " rank " + std::to_string(rank) + " [" + what + "]: status word " + std::to_string(st));
  }
  // the exact end (in words) of a collective's data in a sender's region must not pass the region; null source pointers are refused here, before any launch
  void validate_segs(const px::GSegs &g, int64_t marker_words, bool need_src, const char *kind) const {
    const int64_t region_words = static_cast<int64_t>(region_bytes_ / 4);
    const std::string k = std::string("tp4 peer ") + kind + ": ";
    if (g.n < 1 || g.n > 4) throw std::runtime_error(k + "1..4 segments");
    int64_t run = 0;  // first word of the next segment (after the marker chunk, if any)
    for (int i = 0; i < g.n; ++i) {
      const px::GSeg &s = g.s[i];
      if (need_src && !s.src) throw std::runtime_error(k + "null source in segment " + std::to_string(i));
      if (s.sw <= 0 || s.pw % px::kChunk != 0 || s.pw < s.sw || static_cast<int64_t>(s.cpr) * px::kChunk != s.pw || s.rows < 1) throw std::runtime_error(k + "bad segment geometry");
      if (s.off != run) throw std::runtime_error(k + "segment " + std::to_string(i) + " does not follow the previous one");
      run += static_cast<int64_t>(s.rows) * s.pw;  // identical to the gather / broadcast offset sums (rows * pw)
      if (marker_words + run > region_words) throw std::runtime_error(k + "segment " + std::to_string(i) + " ends at word " + std::to_string(marker_words + run) + " of " + std::to_string(region_words));
    }
  }
  void wait_last_h2d(int rank) {
    if (capture_[static_cast<size_t>(rank)]) throw std::runtime_error("tp4::Exchange: a host-staged collective cannot be recorded into the step graph (rank " + std::to_string(rank) + ")");
    const size_t r = static_cast<size_t>(rank);
    if (has_last_[r]) {
      last_h2d_[r].wait();
      has_last_[r] = 0;
    }
  }
  void barrier(int rank) {
    (void)rank;
    std::unique_lock<std::mutex> lk(mu_);
    if (aborted_) throw std::runtime_error("tp4::Exchange: collective aborted after a rank failed");
    const uint64_t e = epoch_;
    if (++arrived_ == ranks_) {
      arrived_ = 0;
      ++epoch_;
      cv_.notify_all();
    } else {
      cv_.wait(lk, [&] { return epoch_ != e || aborted_; });
      if (aborted_) throw std::runtime_error("tp4::Exchange: collective aborted after a rank failed");
    }
  }
 public:
  // Called from a failing stage thread so the other ranks' barriers wake and throw instead of hanging.
  void abort() {
    std::unique_lock<std::mutex> lk(mu_);
    aborted_ = true;
    poisoned_.store(true);
    cv_.notify_all();
  }
  void clear_abort() {
    std::unique_lock<std::mutex> lk(mu_);
    aborted_ = false;
    arrived_ = 0;
  }

  std::vector<Card> cards_;
  ExchangeLayout layout_;
  int ranks_ = 0;
  bool capture_[4] = {false, false, false, false};  // c785: a step graph is being recorded for this rank
  bool bcast_check_ = false;                       // c785: XEN_DS41_TP4_BCAST_CHECK read once (was a getenv per broadcast)
  std::mutex mu_;
  std::condition_variable cv_;
  int arrived_ = 0;
  uint64_t epoch_ = 0;
  std::vector<sycl::event> last_h2d_;
  std::vector<uint8_t> has_last_;  // one byte per rank: written by four rank threads at once, vector<bool> would race
  std::atomic<bool> poisoned_{false};
  std::atomic<bool> aborted_{false};  // c721: read by the peer collectives without the lock
  std::atomic<uint64_t> n_gather_{0}, n_bcast_{0}, n_embed_{0}, n_reduce_{0};  // rank 0 only (every rank makes the same calls)
  // c721 peer
  xenithium::Fabric *fab_ = nullptr;
  int peer_rows_ = 0;
  int peer_kinds_ = 7;
  int peer_probe_ = 0;
  size_t region_bytes_ = 0;
  uint64_t wait_cycles_ = 1000000000ull;
  bool trace_ = false, sync_ = false, peer_big_ = false;
  int big_rows_ = 0;                          // c765: prompt-chunk rows the caller sized the regions for (big mode; informational)
  int xchg_all_ = 0;                          // c814: XEN_DS41_XCHG_ALL (see enable_peer)
  int moe_xchg_ = 2;                          // c787 / c787b: XEN_DS41_MOE_XCHG (c786: default 2 = batched bf16 wire, identical output on cards, faster; 1 = batched fp32; 0 = old per-row messages)
  size_t moe_threads_ = 512;                  // c787: XEN_DS41_MOE_XCHG_THREADS
  size_t take_threads_ = px::kTakeThreads;    // c765: XEN_DS41_TP4_TAKE_THREADS
  bool par_host_ = false;  // c763 XEN_DS41_PF_XCHG
  std::vector<uint8_t *> mb_;
  std::vector<uint32_t *> status_;
  struct Dbg { std::vector<uint32_t> src; std::vector<uint32_t> got[4]; int n = 0; };
  std::mutex dbg_mu_;
  std::map<uint32_t, Dbg> dbg_;
  uint64_t stat_prev_[4] = {0, 0, 0, 0};
  std::vector<uint32_t> seq_;  // per rank, touched by that rank's thread only
  // v1.4.5 Wave-3: WIRE_I8 (INT8-g32 decode mailbox) + Level-Zero BCS 3-stage prefill AllGather state.
  static constexpr int kBcsMaxLanes = 4;
  static constexpr int kBcsEvRing = 16;
  bool wire_i8_ = false;
  bool bulk_bcs_on_ = false;
  size_t bcs_cap_bytes_ = 0;
  uint32_t bcs_use_[4] = {0, 0, 0, 0};
  ze_command_list_handle_t bcs_list_[4] = {};
  ze_event_pool_handle_t bcs_epool_[4] = {};
  ze_event_handle_t bcs_ev_[4][2][kBcsMaxLanes][4] = {};
  uint8_t *bcs_send_[4][2] = {};
  uint8_t *bcs_recv_[4][2][4] = {};
  sycl::event bcs_q_ev_[4][kBcsEvRing][kBcsMaxLanes] = {};
  sycl::event bcs_s3_ev_[4][2] = {};
  bool bcs_s3_has_[4][2] = {};
};

}  // namespace xenithium::tp4
