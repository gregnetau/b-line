#pragma once

#include "layer.hpp"
#include "xenithium/arch/nemochonk/arch.hpp"
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace xenithium::nemochonk {

// Device views owned by Layer. Exactly one representation is allocated.
// All element offsets use 64-bit size_t to stay overflow-free at 8 slots x 1M context.
struct HalfKV {
  sycl::half *keys{}, *values{};
  HalfKV slice(int slot, int ctx) const {
    const size_t off = size_t(slot) * size_t(ctx) * 256;
    return {keys + off, values + off};
  }
  float key(int p, int i) const { return float(keys[size_t(p) * 256 + i]); }
  float value(int p, int i) const { return float(values[size_t(p) * 256 + i]); }
};

struct PackedKV {
  enum class HeadMode { single, pair, adaptive };
  using bf16 = sycl::ext::oneapi::bfloat16;
  int8_t *keys{};
  uint8_t *values{};
  float *ks{};
  bf16 *vs{};
  void allocate(Layer &l, int slots = 1);
  PackedKV slice(int slot, int ctx) const {
    const size_t base = size_t(slot) * size_t(ctx);
    return {keys + base * 256, values + base * 128, ks + base, vs + base * 8};
  }
  sycl::event append(sycl::queue &q, const float *key, const float *value, int pos, int rows) const;
  // One causal segment batch, or a separate ordered sparse selection per query.
  void attend(sycl::queue &q, const float *query, const int32_t *selected, int pos, int rows,
              float *partials, float *result, KernelTimes *events, HeadMode mode) const;
  float key(int p, int i) const { return float(keys[size_t(p) * 256 + i]) * ks[size_t(p)]; }
  float value(int p, int i) const {
    const int code = (values[size_t(p) * 128 + i / 2] >> (4 * (i & 1))) & 15;
    return float((code ^ 8) - 8) * float(vs[size_t(p) * 8 + i / 32]);
  }
};

// Rotated 2x128 Walsh-Hadamard (H_128 * diag(s)) + G64 symmetric [-7..+7] 4-bit K & V
// with 4x bf16 scales per token (272 B/tok; 404 B/tok total with scaled FP8 E4M3 indexer).
struct Int4KV {
  using bf16 = sycl::ext::oneapi::bfloat16;
  uint8_t *keys{};
  uint8_t *values{};
  bf16 *ks{};
  bf16 *vs{};
  void allocate(Layer &l, int slots = 1);
  Int4KV slice(int slot, int ctx) const {
    const size_t base = size_t(slot) * size_t(ctx);
    return {keys + base * 128, values + base * 128, ks + base * 4, vs + base * 4};
  }
  sycl::event append(sycl::queue &q, const float *key, const float *value, int pos, int rows) const;
  void attend(sycl::queue &q, const float *query, const int32_t *selected, int pos, int rows,
              float *partials, float *result, KernelTimes *events, PackedKV::HeadMode mode) const;
  float key(int p, int i) const {
    const int code = (keys[size_t(p) * 128 + i / 2] >> (4 * (i & 1))) & 15;
    return float((code ^ 8) - 8) * float(ks[size_t(p) * 4 + i / 64]);
  }
  float value(int p, int i) const {
    const int code = (values[size_t(p) * 128 + i / 2] >> (4 * (i & 1))) & 15;
    return float((code ^ 8) - 8) * float(vs[size_t(p) * 4 + i / 64]);
  }
};

// NemoChonk Nano Preview sparse MQA attention, supporting 1..8 concurrent slots and
// fp16 / int8-v4 / rotated-G64-int4 (+ FP8 E4M3 indexer) KV formats up to 1M context.
struct Attention {
  explicit Attention(Layer &l, arch::nemochonk::KvMode kv = arch::nemochonk::KvMode::fp16, int slots = 1);
  Attention(Layer &l, bool v4)
      : Attention(l, v4 ? arch::nemochonk::KvMode::int8_v4 : arch::nemochonk::KvMode::fp16, 1) {}

  void reset(Layer &l);
  void reset(Layer &l, int slot);
  void rewind(int pos) { rewind(0, pos); }
  void rewind(int slot, int pos);
  void set_next(int slot, int pos);
  int next_pos(int slot = 0) const { return next_.at(size_t(slot)); }
  int num_slots() const { return slots_; }
  arch::nemochonk::KvMode kv_mode() const { return kv_mode_; }

  // Prime the draft cache from known target pairs without computing queries.
  void append(Layer &l, const float *x, int pos, int rows) { append(l, x, 0, pos, rows); }
  void append(Layer &l, const float *x, int slot, int pos, int rows);
  void step(Layer &l, const float *x, float *out, int pos, int rows = 1) { step(l, x, out, 0, pos, rows); }
  void step(Layer &l, const float *x, float *out, int slot, int pos, int rows);
  // Batched multi-slot decode: 1 token per slot across n_seqs distinct slots (shared dense GEMMs).
  void step_batch(Layer &l, const float *x, float *out, const int *slots, const int *positions, int n_seqs);

  // Prefix fork (D2D) & Tier-2 spill/restore: exact contiguous device spans for [0, tokens) of `slot`.
  std::vector<std::pair<char *, size_t>> kv_pieces(int slot, int tokens) const;
  void copy_kv_d2d(int dst_slot, int src_slot, int tokens);

private:
  void append_projected(Layer &l, const float *k_src, const float *v_src, const float *ik_src, int slot, int pos,
                        int rows);
  Layer *owner_;
  int slots_ = 1;
  int index_tile_ = 128;
  arch::nemochonk::KvMode kv_mode_ = arch::nemochonk::KvMode::fp16;
  std::vector<int> next_;
  HalfKV half_;
  PackedKV packed_;
  Int4KV int4_;
  PackedKV::HeadMode head_mode_ = PackedKV::HeadMode::single;
  sycl::half *index_keys_{};
  uint8_t *index_fp8_{};
  float *index_scale_{};
  float *query_, *key_, *value_, *result_, *partials_;
  float *index_key_, *normal_, *index_query_, *head_weights_;
  uint32_t *ranks_;
  int32_t *selected_;
};

} // namespace xenithium::nemochonk
