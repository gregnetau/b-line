// SPDX-License-Identifier: Apache-2.0
// B-Line v1.5 Clean-Room Cross-Model Engram Grafting — Causal UTF-8 Suffix Bridge Implementation.
#include "engram_graft/utf8_bridge.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "xenithium/arch/deepseek41/ref.hpp"

namespace xenithium::engram_graft {

namespace {
template <typename T>
void append_le(std::vector<uint8_t> &dst, T val) {
  uint8_t raw[sizeof(T)];
  std::memcpy(raw, &val, sizeof(T));
  dst.insert(dst.end(), raw, raw + sizeof(T));
}

template <typename T>
T read_le(std::span<const uint8_t> src, size_t &off) {
  if (off > src.size() || sizeof(T) > src.size() - off)
    throw std::runtime_error("engram_graft: truncated snapshot buffer");
  T val{};
  std::memcpy(&val, src.data() + off, sizeof(T));
  off += sizeof(T);
  return val;
}
}  // namespace

int utf8_expected_len(uint8_t lead) noexcept {
  if (lead <= 0x7Fu) return 1;
  if (lead >= 0xC2u && lead <= 0xDFu) return 2;
  if (lead >= 0xE0u && lead <= 0xEFu) return 3;
  if (lead >= 0xF0u && lead <= 0xF4u) return 4;
  return 0;  // invalid lead byte (0x80..0xC1, 0xF5..0xFF)
}

bool utf8_valid_continuation(std::span<const uint8_t> pending, uint8_t byte) noexcept {
  if (pending.empty() || byte < 0x80u || byte > 0xBFu) return false;
  if (pending.size() == 1) {
    const uint8_t lead = pending[0];
    if (lead == 0xE0u && byte < 0xA0u) return false;  // overlong 3-byte
    if (lead == 0xEDu && byte > 0x9Fu) return false;  // UTF-16 surrogate U+D800..U+DFFF
    if (lead == 0xF0u && byte < 0x90u) return false;  // overlong 4-byte
    if (lead == 0xF4u && byte > 0x8Fu) return false;  // > U+10FFFF
  }
  return true;
}

bool utf8_is_valid_strict(std::string_view s) noexcept {
  size_t i = 0;
  const size_t n = s.size();
  while (i < n) {
    const uint8_t lead = static_cast<uint8_t>(s[i]);
    const int exp = utf8_expected_len(lead);
    if (exp == 0 || i + static_cast<size_t>(exp) > n) return false;
    uint8_t pend[4];
    pend[0] = lead;
    for (int k = 1; k < exp; ++k) {
      const uint8_t b = static_cast<uint8_t>(s[i + static_cast<size_t>(k)]);
      if (!utf8_valid_continuation(std::span<const uint8_t>(pend, static_cast<size_t>(k)), b)) return false;
      pend[k] = b;
    }
    i += static_cast<size_t>(exp);
  }
  return true;
}

std::string canonicalize_nfkc_lower_ascii(std::string_view input) {
  std::string out;
  out.reserve(input.size());
  bool prev_space = false;
  size_t i = 0;
  while (i < input.size()) {
    const uint8_t b = static_cast<uint8_t>(input[i]);
    // Fullwidth ASCII U+FF01..U+FF5E (EF BC 81 .. EF BD 9E) -> ASCII 0x21..0x7E
    if (b == 0xEFu && i + 2 < input.size()) {
      const uint8_t b1 = static_cast<uint8_t>(input[i + 1]);
      const uint8_t b2 = static_cast<uint8_t>(input[i + 2]);
      uint32_t cp = 0;
      if (b1 == 0xBCu && b2 >= 0x81u && b2 <= 0xBFu) cp = 0xFF00u + (b2 - 0x80u);
      else if (b1 == 0xBDu && b2 >= 0x80u && b2 <= 0x9Eu) cp = 0xFF40u + (b2 - 0x80u);
      if (cp >= 0xFF01u && cp <= 0xFF5Eu) {
        char asc = static_cast<char>(cp - 0xFEE0u);
        if (asc >= 'A' && asc <= 'Z') asc = static_cast<char>(asc - 'A' + 'a');
        out.push_back(asc);
        prev_space = false;
        i += 3;
        continue;
      }
    }
    // NBSP U+00A0 (C2 A0) -> collapsed ASCII space
    if (b == 0xC2u && i + 1 < input.size() && static_cast<uint8_t>(input[i + 1]) == 0xA0u) {
      if (!out.empty() && !prev_space) {
        out.push_back(' ');
        prev_space = true;
      }
      i += 2;
      continue;
    }
    if (b == ' ' || b == '\t' || b == '\r' || b == '\n' || b == '\f' || b == '\v') {
      if (!out.empty() && !prev_space) {
        out.push_back(' ');
        prev_space = true;
      }
      ++i;
      continue;
    }
    if (b >= 'A' && b <= 'Z') {
      out.push_back(static_cast<char>(b - 'A' + 'a'));
    } else {
      out.push_back(static_cast<char>(b));
    }
    prev_space = false;
    ++i;
  }
  while (!out.empty() && out.back() == ' ') out.pop_back();
  return out;
}

CausalUtf8Bridge::CausalUtf8Bridge(size_t max_window_bytes) : max_window_bytes_(max_window_bytes) {
  if (max_window_bytes_ < kMinWindowBytes || max_window_bytes_ > 65535u) {
    throw std::invalid_argument("engram_graft: max_window_bytes must be in [64, 65535]");
  }
  committed_.reserve(max_window_bytes_);
  pending_.reserve(4);
}

void CausalUtf8Bridge::reset() noexcept {
  committed_.clear();
  pending_.clear();
  total_committed_bytes_ = 0;
}

void CausalUtf8Bridge::trim_committed_window() {
  if (committed_.size() <= max_window_bytes_) return;
  size_t cut = committed_.size() - max_window_bytes_;
  // Advance past any UTF-8 continuation bytes (10xxxxxx) to land strictly on a codepoint start.
  while (cut < committed_.size() && (committed_[cut] & 0xC0u) == 0x80u) ++cut;
  committed_.erase(committed_.begin(), committed_.begin() + static_cast<std::ptrdiff_t>(cut));
}

BridgeStepResult CausalUtf8Bridge::step(std::span<const uint8_t> token_bytes) {
  BridgeStepResult res;
  if (token_bytes.empty() || token_bytes.size() > max_window_bytes_) {
    pending_.clear();
    committed_.clear();
    res.valid_commit = false;
    res.total_committed_bytes = total_committed_bytes_;
    return res;
  }

  bool had_invalid = false;
  size_t newly_committed = 0;
  for (const uint8_t b : token_bytes) {
    if (pending_.empty()) {
      const int exp = utf8_expected_len(b);
      if (exp == 1) {
        committed_.push_back(b);
        ++total_committed_bytes_;
        ++newly_committed;
      } else if (exp >= 2 && exp <= 4) {
        pending_.push_back(b);
      } else {
        had_invalid = true;
      }
    } else {
      if (utf8_valid_continuation(pending_, b)) {
        pending_.push_back(b);
        if (static_cast<int>(pending_.size()) == utf8_expected_len(pending_[0])) {
          committed_.insert(committed_.end(), pending_.begin(), pending_.end());
          total_committed_bytes_ += pending_.size();
          newly_committed += pending_.size();
          pending_.clear();
        }
      } else {
        // Invalid continuation: drop corrupt pending bytes (never U+FFFD!),
        // and re-evaluate `b` as a fresh lead byte so later tokens resynchronize cleanly.
        had_invalid = true;
        pending_.clear();
        const int exp = utf8_expected_len(b);
        if (exp == 1) {
          committed_.push_back(b);
          ++total_committed_bytes_;
          ++newly_committed;
        } else if (exp >= 2 && exp <= 4) {
          pending_.push_back(b);
        }
      }
    }
  }

  trim_committed_window();
  res.total_committed_bytes = total_committed_bytes_;
  if (had_invalid || !pending_.empty() || newly_committed == 0 || committed_.empty()) {
    res.valid_commit = false;
    return res;
  }

  res.valid_commit = true;
  res.window.assign(reinterpret_cast<const char *>(committed_.data()), committed_.size());
  return res;
}

std::vector<uint8_t> CausalUtf8Bridge::serialize_snapshot(size_t tail_cap_bytes) const {
  size_t start = 0;
  if (tail_cap_bytes > 0 && committed_.size() > tail_cap_bytes) {
    start = committed_.size() - tail_cap_bytes;
    while (start < committed_.size() && (committed_[start] & 0xC0u) == 0x80u) ++start;
  }
  const size_t comp_len = committed_.size() - start;
  std::vector<uint8_t> out;
  out.reserve(20 + pending_.size() + comp_len);
  append_le<uint32_t>(out, kSnapshotMagic);
  append_le<uint16_t>(out, kSnapshotVersion);
  append_le<uint16_t>(out, static_cast<uint16_t>(max_window_bytes_));
  append_le<uint64_t>(out, total_committed_bytes_);
  append_le<uint8_t>(out, static_cast<uint8_t>(pending_.size()));
  append_le<uint8_t>(out, 0u);  // reserved
  append_le<uint16_t>(out, static_cast<uint16_t>(comp_len));
  out.insert(out.end(), pending_.begin(), pending_.end());
  out.insert(out.end(), committed_.begin() + static_cast<std::ptrdiff_t>(start), committed_.end());
  return out;
}

CausalUtf8Bridge CausalUtf8Bridge::deserialize_snapshot(std::span<const uint8_t> data) {
  size_t off = 0;
  const uint32_t magic = read_le<uint32_t>(data, off);
  const uint16_t ver = read_le<uint16_t>(data, off);
  const uint16_t max_win = read_le<uint16_t>(data, off);
  const uint64_t total_bytes = read_le<uint64_t>(data, off);
  const uint8_t pend_len = read_le<uint8_t>(data, off);
  const uint8_t reserved = read_le<uint8_t>(data, off);
  const uint16_t comp_len = read_le<uint16_t>(data, off);
  if (magic != kSnapshotMagic || ver != kSnapshotVersion || reserved != 0)
    throw std::runtime_error("engram_graft: invalid UTF-8 bridge snapshot header");
  if (max_win < kMinWindowBytes || pend_len > 3 || comp_len > max_win || total_bytes < comp_len)
    throw std::runtime_error("engram_graft: out-of-range UTF-8 bridge snapshot sizes");
  if (off + pend_len + comp_len != data.size())
    throw std::runtime_error("engram_graft: UTF-8 bridge snapshot payload size mismatch");

  CausalUtf8Bridge b(max_win);
  b.total_committed_bytes_ = total_bytes;
  if (pend_len > 0) {
    const uint8_t lead = data[off];
    const int exp = utf8_expected_len(lead);
    if (exp < 2 || pend_len >= exp)
      throw std::runtime_error("engram_graft: invalid pending UTF-8 lead in snapshot");
    b.pending_.push_back(lead);
    for (uint8_t k = 1; k < pend_len; ++k) {
      const uint8_t c = data[off + k];
      if (!utf8_valid_continuation(b.pending_, c))
        throw std::runtime_error("engram_graft: invalid pending UTF-8 continuation in snapshot");
      b.pending_.push_back(c);
    }
    off += pend_len;
  }
  if (comp_len > 0) {
    std::string_view sv(reinterpret_cast<const char *>(data.data() + off), comp_len);
    if (!utf8_is_valid_strict(sv))
      throw std::runtime_error("engram_graft: invalid committed UTF-8 window in snapshot");
    b.committed_.assign(data.begin() + static_cast<std::ptrdiff_t>(off),
                        data.begin() + static_cast<std::ptrdiff_t>(off + comp_len));
  }
  return b;
}

TreeBridgeBatch TreeBridgeBatch::evaluate(const CausalUtf8Bridge &base_state,
                                          std::span<const std::string_view> token_bytes_per_row,
                                          std::span<const int32_t> parents) {
  if (token_bytes_per_row.size() != parents.size())
    throw std::invalid_argument("engram_graft: TreeBridgeBatch token/parent size mismatch");
  if (token_bytes_per_row.size() > kMaxRows)
    throw std::invalid_argument("engram_graft: TreeBridgeBatch exceeds 512 verify rows");
  TreeBridgeBatch out;
  const size_t n = token_bytes_per_row.size();
  out.node_states.reserve(n);
  out.results.reserve(n);
  for (size_t r = 0; r < n; ++r) {
    const int32_t p = parents[r];
    if (p < -1 || p >= static_cast<int32_t>(r))
      throw std::out_of_range("engram_graft: TreeBridgeBatch parent index must be -1 or < r");
    CausalUtf8Bridge st = (p < 0) ? base_state.clone() : out.node_states[static_cast<size_t>(p)].clone();
    BridgeStepResult step_res = st.step(token_bytes_per_row[r]);
    out.node_states.push_back(std::move(st));
    out.results.push_back(std::move(step_res));
  }
  return out;
}

void TreeBridgeBatch::commit_leaf(CausalUtf8Bridge &slot_state, int32_t accepted_node) const {
  if (accepted_node < 0) return;
  if (static_cast<size_t>(accepted_node) >= node_states.size())
    throw std::out_of_range("engram_graft: accepted_node out of range");
  slot_state.rollback(node_states[static_cast<size_t>(accepted_node)]);
}

Layer1Hasher::Layer1Hasher(const ds41::engram::Plan &layer1_plan) {
  if (layer1_plan.layers.size() != 1 || layer1_plan.layers[0] != 1)
    throw std::invalid_argument("engram_graft: Layer1Hasher requires a layer-1-only Plan");
  if (layer1_plan.primes.size() != kHashCols || layer1_plan.multipliers.size() != kNgram)
    throw std::invalid_argument("engram_graft: Layer1Hasher expects 24 primes and 4 multipliers");
  pad_ = layer1_plan.pad;
  token_map_ = layer1_plan.token_map;
  for (int i = 0; i < kNgram; ++i) mult_[static_cast<size_t>(i)] = layer1_plan.multipliers[static_cast<size_t>(i)];

  const std::string m_err = arch::deepseek41::ref::engram_check_multipliers(
      mult_.data(), kNgram, std::max<int64_t>(layer1_plan.compressed_vocab, pad_));
  if (!m_err.empty()) throw std::invalid_argument("engram_graft: bad Layer-1 multipliers: " + m_err);

  primes_.resize(kNgram - 1);
  offsets_.reserve(kHashCols);
  int64_t run = 0;
  for (int g = 0; g < kNgram - 1; ++g) {
    primes_[static_cast<size_t>(g)].assign(
        layer1_plan.primes.begin() + g * kHeads, layer1_plan.primes.begin() + (g + 1) * kHeads);
    for (int h = 0; h < kHeads; ++h) {
      const int64_t p = primes_[static_cast<size_t>(g)][static_cast<size_t>(h)];
      if (p <= 0) throw std::invalid_argument("engram_graft: non-positive prime in Layer-1 plan");
      offsets_.push_back(run);
      run += p;
    }
  }
  total_rows_ = run;
  if (!layer1_plan.rows.empty() && layer1_plan.rows[0] != total_rows_)
    throw std::invalid_argument("engram_graft: Layer-1 rows does not match sum of primes");
}

bool Layer1Hasher::hash_last(std::span<const int32_t> donor_token_ids,
                             std::array<int64_t, kHashCols> &out_ids) const {
  if (donor_token_ids.empty()) {
    out_ids.fill(0);
    return false;
  }
  std::vector<int64_t> comp(donor_token_ids.size());
  for (size_t i = 0; i < donor_token_ids.size(); ++i) {
    const int32_t tid = donor_token_ids[i];
    comp[i] = (tid >= 0 && static_cast<size_t>(tid) < token_map_.size())
                  ? token_map_[static_cast<size_t>(tid)]
                  : -1;
  }
  arch::deepseek41::ref::engram_hash_ids(
      comp.data(), static_cast<int64_t>(comp.size() - 1), kNgram, kHeads,
      mult_.data(), primes_, offsets_, pad_, out_ids.data());
  return true;
}

}  // namespace xenithium::engram_graft
