// Xenithium · L2AheadPool: the prefetch lists of l2_ahead.hpp in device memory.
#include "xenithium/kernels/l2_ahead.hpp"

#include <cstring>
#include <new>
#include <utility>

namespace xenithium::kernels {
namespace {

constexpr size_t kSlot = 320, kChunkSlots = 256;  // a set (264 bytes) on 64-byte lines
static_assert(sizeof(L2AheadSet) <= kSlot);

}  // namespace

L2AheadPool::~L2AheadPool() {
  for (Card &p : cards_)
    for (char *m : p.chunks) try {
        sycl::free(m, p.q);
      } catch (...) {  // the device is gone: so is its memory
      }
}

const L2AheadSet *L2AheadPool::put(sycl::queue &q, const L2AheadSet &s) {
  if (!s.a[0].w) return nullptr;
  const std::lock_guard<std::mutex> lock(mu_);
  Card *p = nullptr;
  for (Card &c : cards_)
    if (c.q.get_device() == q.get_device() && c.q.get_context() == q.get_context()) p = &c;
  if (!p) p = &cards_.emplace_back(Card{sycl::queue(q.get_context(), q.get_device(), sycl::property::queue::in_order{}), {}, 0, {}});
  char raw[sizeof(L2Ahead) * L2AheadSet::kN + sizeof(uint32_t)];
  std::memcpy(raw, s.a, sizeof(s.a));
  std::memcpy(raw + sizeof(s.a), &s.cyc16, sizeof(uint32_t));
  std::string key(raw, sizeof(raw));
  if (const auto f = p->sets.find(key); f != p->sets.end()) return f->second;
  if (p->used == p->chunks.size() * kChunkSlots) {
    p->chunks.reserve(p->chunks.size() + 1);  // (so that push_back cannot throw and lose the memory)
    char *const m = static_cast<char *>(sycl::aligned_alloc_device(64, kSlot * kChunkSlots, p->q));
    if (!m) throw std::bad_alloc();
    p->chunks.push_back(m);
  }
  char *const dst = p->chunks.back() + p->used % kChunkSlots * kSlot;
  p->q.memcpy(dst, raw, sizeof(raw)).wait_and_throw();
  ++p->used;
  return p->sets.emplace(std::move(key), reinterpret_cast<const L2AheadSet *>(dst)).first->second;
}

}  // namespace xenithium::kernels
