// Xenithium · qwen38: re-exports shared L2 streaming & iGPU helpers (common/dense_hint.hpp).
#pragma once

#include "xenithium/arch/common/dense_hint.hpp"

namespace xenithium::arch::qwen38 {
using arch::card_integrated;
using arch::kStreamIgpuMaxBytes;
using arch::streamed_for;
}  // namespace xenithium::arch::qwen38
