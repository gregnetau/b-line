<!-- SPDX-License-Identifier: Apache-2.0 -->
# Provenance & Clean-Room Statement (`src/engram_graft/`)

All source files in `src/engram_graft/` are original, clean-room **Apache License 2.0** C++20 implementations authored by `nxtlvltech` for **B-Line** (an extensively modified fork originally based on Niluthon's Xenithium, Apache-2.0, not endorsed).

## Clean-Room Policy
- Zero source code, headers, patches, or pretrained weights from any non-commercial external repository are copied, adapted, or used for initialization in this directory.
- Automated host tests (`xenithium-test-engram-graft-host`) scan this directory to enforce zero forbidden non-commercial license headers or identifiers.

## Upstream Component Licenses
- **Donor Engram Tables & Tokenizer (`DeepSeek-V4.1-Flash`):** MIT License (DeepSeek). The hashing formulas reuse B-Line's existing Apache-2.0 `src/arch/deepseek41/ref_engram.cpp` and `src/arch/ds41/engram_{rows,cache}.{hpp,cpp}` modules.
- **Recipient Models:** Subject to their respective upstream open-weight licenses (Meta for Muse-Glimmer-1.5-30B; Mistral 5 Ecosystem Open-Weight License for NemoChonk-Nano-95B-A7B; Qwen for Qwen4-35B-A3B). Recipient weights remain strictly frozen and unmodified.
- **Trained Graft Adapters (`bline-engram-graft-v1`):** Exported safetensors files must declare `"license": "apache-2.0"` and `"provenance": "clean-room"` in their `__metadata__` header; `GraftAdapter::load()` rejects adapters lacking clean-room Apache-2.0 metadata.
