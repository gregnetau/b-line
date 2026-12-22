// Xenithium · shared per-card L2 cache streaming helpers for discrete vs integrated GPUs.
#pragma once

#include <cstddef>

#include <level_zero/ze_api.h>

#include "xenithium/kernels/gemm/dense.hpp"

namespace xenithium::arch {

// ZE_DEVICE_PROPERTY_FLAG_INTEGRATED (l0::DeviceInfo::integrated) of one card.
inline bool card_integrated(ze_device_handle_t device) {
  if (!device) return false;
  ze_device_properties_t props{};
  props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
  return zeDeviceGetProperties(device, &props) == ZE_RESULT_SUCCESS &&
         (props.flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED) != 0;
}

// kernels::streamed() guarded by card type:
// - Discrete Arc Pro (B60/B70): stream single-use decode trunk matrices past L2 (DenseL2::stream).
// - Integrated GPU (Panther Lake / Arc B390, shared LPDDR5/LLC): stream only up to kStreamIgpuMaxBytes.
inline constexpr size_t kStreamIgpuMaxBytes = size_t{4} << 20;

[[nodiscard]] inline kernels::DenseWeights streamed_for(const kernels::DenseWeights &w, bool integrated) {
  return integrated && w.bytes() > kStreamIgpuMaxBytes ? w : kernels::streamed(w);
}

}  // namespace xenithium::arch
