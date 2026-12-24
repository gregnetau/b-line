// Xenithium · l2_ahead_put: the prefetch lists of l2_ahead.hpp in device memory.
#include "xenithium/kernels/l2_ahead.hpp"

#include <cstring>
#include <map>
#include <mutex>
#include <new>
#include <string>
#include <utility>

namespace xenithium::kernels {
namespace {

constexpr size_t kSlot = 320, kChunkSlots = 256;  // a set (264 bytes) on 64-byte lines
static_assert(sizeof(L2AheadSet) <= kSlot);

struct Pool {
  sycl::queue q;
  char *at = nullptr;
  size_t left = 0;
  std::map<std::string, const L2AheadSet *> sets;  // by their bytes
};

}  // namespace

const L2AheadSet *l2_ahead_put(sycl::queue &q, const L2AheadSet &s) {
  if (!s.a[0].w) return nullptr;
  static std::mutex mu;
  static auto *pools = new std::map<std::pair<size_t, size_t>, Pool>;  // by (context, device); lives as long as the process
  const std::lock_guard<std::mutex> lock(mu);
  const std::pair<size_t, size_t> id{std::hash<sycl::context>{}(q.get_context()), std::hash<sycl::device>{}(q.get_device())};
  auto it = pools->find(id);
  if (it == pools->end()) it = pools->emplace(id, Pool{sycl::queue(q.get_context(), q.get_device(), sycl::property::queue::in_order{}), nullptr, 0, {}}).first;
  Pool &p = it->second;
  char raw[sizeof(L2Ahead) * L2AheadSet::kN + sizeof(uint32_t)];
  std::memcpy(raw, s.a, sizeof(s.a));
  std::memcpy(raw + sizeof(s.a), &s.cyc16, sizeof(uint32_t));
  std::string key(raw, sizeof(raw));
  if (const auto f = p.sets.find(key); f != p.sets.end()) return f->second;
  if (!p.left) {
    p.at = static_cast<char *>(sycl::aligned_alloc_device(64, kSlot * kChunkSlots, p.q));
    if (!p.at) throw std::bad_alloc();
    p.left = kChunkSlots;
  }
  char *const dst = p.at;
  p.q.memcpy(dst, raw, sizeof(raw)).wait_and_throw();
  p.at += kSlot, --p.left;
  return p.sets.emplace(std::move(key), reinterpret_cast<const L2AheadSet *>(dst)).first->second;
}

}  // namespace xenithium::kernels
