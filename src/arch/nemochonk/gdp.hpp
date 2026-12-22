#pragma once
#include <vector>

namespace xenithium::nemochonk {
struct Layer;

inline constexpr int gram_floats(int rows) {
  return ((rows + 3) / 4) * 24 * 16 * 12;
}
// Inputs follow the normalized Q / K / V planes in Gdp::step. Result is
// gated, before RMS. Exposed internally for independent recurrence tests.
void chunk_gdp(Layer &l, int rows, const float *qkv, const float *decay, const float *beta, const float *gate,
               float *state, float *result, float *gram);

// 1..8 streams of Gated Delta Product state for one recurrent layer.
// Layer owns all allocations. Calls enqueue work on its in-order queue.
struct Gdp {
  explicit Gdp(Layer &l, int slots = 1);
  void reset(Layer &l);
  void reset(Layer &l, int slot);
  void replay(int pos, int rows = 1) { replay(0, pos, rows); }
  void replay(int slot, int pos, int rows);
  void cancel_recording(int pos, int rows = 1) { cancel_recording(0, pos, rows); }
  void cancel_recording(int slot, int pos, int rows);
  void ensure_verify_tape(Layer &l);
  static constexpr int snapshot_floats = 3 * 16896 + 24 * 128 * 64;
  void save(float *dst) const { save(0, dst); }
  void save(int slot, float *dst) const;
  void restore(const float *src, int pos) { restore(0, src, pos); }
  void restore(int slot, const float *src, int pos);
  void step(Layer &l, const float *x, float *out, int pos, int rows = 1, bool verify = false) {
    step(l, x, out, 0, pos, rows, verify);
  }
  void step(Layer &l, const float *x, float *out, int slot, int pos, int rows = 1, bool verify = false);
  // Batched multi-slot decode (1 token per slot across n_seqs distinct slots).
  void step_batch(Layer &l, const float *x, float *out, const int *slots, const int *positions, int n_seqs);
  void commit_prefix(int count, int end) { commit_prefix(0, count, end); }
  void commit_prefix(int slot, int count, int end);

private:
  const Layer *owner_;
  int slots_ = 1;
  float *gram_ = nullptr;
  float *tape_ = nullptr;
  std::vector<int> next_;
  bool fuse_ = false;
  float *history_, *state_, *qkv_, *decay_, *beta_, *gate_, *result_;
  const float *conv_, *a_, *dt_, *norm_;
};
} // namespace xenithium::nemochonk
