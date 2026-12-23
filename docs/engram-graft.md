# Cross-Model Layer-1 Engram Grafting (`v1.5.0-rc1` Pre-Release, Opt-In)

> **Status:** `v1.5.0-rc1` Pre-Release — **strictly opt-in** via `--engram-graft`. When `--engram-graft` is omitted, zero Engram memory is allocated and baseline `v1.4.4` execution is untouched. When `--engram-graft-alpha 0.0` is set, the graft writes zero bytes to the residual stream (verified `5/5` greedy chat + `20/20` held-out QA bit-exact parity on `2× B70`).

## Clean-Room Apache-2.0 Provenance

B-Line's cross-model Engram grafting engine (`src/engram_graft/`) and adapter weights are **100% clean-room Apache-2.0** implementations.

- **No third-party donor weights are redistributed** in B-Line or in our Hugging Face adapter repositories.
- Users supply their own local DeepSeek-V4.1 Layer-1 Engram table directory via `--engram-tables <dir>` (reading only Layer 1, ~101 GiB on NVMe via `O_DIRECT` into an `8 GiB` host-RAM LFU `RowCache`).
- Every adapter file carries `license=apache-2.0` and `provenance=clean-room` metadata verified at load time.

## Architecture Overview

1. **Causal UTF-8 Suffix Bridge (`src/engram_graft/utf8_bridge.cpp`):** Deterministically converts recipient token streams (e.g. Muse `o200k` or NemoChonk `Tekken v15`) into committed UTF-8 byte windows (holding back incomplete multi-byte UTF-8 codepoints) and re-encodes them with the donor tokenizer to hash Layer-1 24-head Engram IDs.
2. **Async Layer-0 Overlap (`src/engram_graft/slot_tracker.cpp`, `src/engram_graft/graft_layer.cpp`):** While the GPU executes `embed + Layer 0` (`exec_l0` SYCL graph split), a dedicated worker thread performs donor tokenization, Layer-1 hashing, and `RowCache` gather concurrently.
3. **Native ESIMD XMX BF16 DPAS Projection + Sparse Gate:** Fused FP8 E4M3/UE8M0 dequantization + RMSNorm feeds stacked `[W_key; W_val]` BF16 XMX `dpas` GEMM, followed by a calibrated sparse gate (`max(0, sigmoid(z) - tau)`) injected into Layer 1's residual stream (`alpha * gamma * g_tilde * v`).
4. **Tier-2 KV Spill-Tag Isolation:** Active graft settings are mixed into `combine_spill_tag()` so ungrafted KV spill files are never mixed with grafted sessions.

## 1-Command Manifest Setup (`scripts/make-engram-json.py`)

Use `scripts/make-engram-json.py` to generate and validate a Layer-1-only `engram-L1.json` manifest (O(1) safetensors header inspection — zero copying of the 101 GiB table!), verify adapter SHA-256 / Apache-2.0 clean-room metadata / dimensions / `alpha` / tokenizer hash, and print ready-to-run `bline-server` and `run_engram_pytorch.py` commands:

```bash
# 1) Existing local DeepSeek-V4.1 Layer-1 shard + adapter validation
python3 scripts/make-engram-json.py \
  --tables-dir /path/to/deepseek-v4.1-engram-dir \
  --adapter /path/to/muse_engram_l1_graft_v3.safetensors \
  --alpha 1.0

# 2) Custom docs/code/JSONL folder -> compact custom Layer-1 table + manifest
python3 scripts/make-engram-json.py \
  --docs-dir /path/to/my-docs \
  --tables-dir /path/to/custom-engram-out \
  --adapter /path/to/engram_l1_graft.safetensors

# 3) Verify an existing manifest + adapter without rewriting
python3 scripts/make-engram-json.py \
  --tables-dir /path/to/deepseek-v4.1-engram-dir \
  --adapter /path/to/muse_engram_l1_graft_v3.safetensors \
  --verify-only
```

## CLI Flags (`bline-server`)

| Flag | Default | Description |
|---|---|---|
| `--engram-graft <path>` | *(off)* | Path to clean-room Apache-2.0 Layer-1 graft adapter (`.safetensors`). |
| `--engram-tables <dir>` | *(none)* | Directory containing the user's local Layer-1 Engram table + `engram.json` + donor `tokenizer.json`. |
| `--engram-graft-alpha <float>` | `1.0` | Residual injection scale (`0.0` = bit-exact off-switch; `1.0` = calibrated full strength). |

## Quick Start (`2× Intel Arc Pro B70`, Muse-Glimmer-1.5-30B + DBlaze-P8 + Engram V3)

```bash
XEN_MUSE_TP2_ROW=0 \
XEN_MUSE_WIRE_I8=1 \
XEN_MUSE_LOC_SPLIT=1 \
XEN_MUSE_GRAPHS=1 \
XEN_MUSE_QAT_DIR=~/c846-muse-gpu/packs/muse-text-qat/qat \
XEN_MUSE_QAT_ONEDNN=1 \
XEN_MUSE_QAT_FULL=1 \
XEN_MUSE_QAT_HEAD=1 \
XEN_DS41_ENGRAM_CACHE_PREFAULT=1 \
./build/bline-server \
  --model ~/c846-muse-gpu/packs/muse-text-w4g32 \
  --served-model-name muse \
  --tp 2 --kv int8 --context 16384 --slots 1 \
  --drafter 1 --drafter-model /path/to/muse-dblaze-p8 \
  --drafter-wide 15 --drafter-cut 0 --drafter-tree 7 --drafter-tree-wide 15 \
  --draft-vocab 0 --drafter-int4 1 \
  --engram-graft /path/to/muse_engram_l1_graft_v3.safetensors \
  --engram-tables /path/to/deepseek-v4.1-engram-dir \
  --engram-graft-alpha 1.0
```

## Measured Live `2× B70` Results (`Muse QAT + DBlaze-P8 tw15`, `tau = 0.40`, `FAULT_DELTA = 0`)

- **Gate 1A Off-Switch (`--engram-graft-alpha 0.0`):** `5/5` bit-exact greedy chat (`128` tok) + `20/20` bit-exact held-out QA parity (`SYCL step graph recorded`, `graph_unavailable = false`).
- **Warm Step Overhead & VRAM:** `+0.30 ms/step` (`+1.28%`, `23.43 → 23.73 ms`, `p90 23.74 → 24.09 ms`), VRAM `+162.6 MiB/card` (`TP2 GPU 320.9 MiB` total). Warm greedy throughput `222.81 tok/s` (`+9.18%` vs `204.07` Base); warm `T=1.0, p=0.95, k=64` `141.64 / 141.27 tok/s` (ungrafted `DBlaze-P8` Base `167.82 tok/s`).
- **Held-Out Live HTTP `/v1/completions` Quality (`Base` vs `+Engram V3`, zero-contamination):**
  - **120 Closed-Book Factual QA:** Strict Prefix EM `70.00% → 87.50%` (`+25.00%` rel, `21W / 0L`, McNemar `p = 0.000001`); Whole-Token Entity EM `79.17% → 87.50%` (`+10.53%` rel, `11W / 1L`, `p = 0.006348`); Token F1 `0.6780 → 0.9053`.
  - **60 Niche Coding & 3D/CAD API QA:** Strict Prefix EM `28.33% → 45.00%` (`+58.82%` rel, `14W / 4L`, `p = 0.030884`); Whole-Token Entity EM `40.00% → 45.00%` (`+12.50%` rel, `7W / 4L`, `p = 0.548828`); Token F1 `0.2115 → 0.4972`.
- **PyTorch BF16 3-Arm Verification (`SHUFFLED_HASH` Negative Control):** `0.0000%` shuffled gate active rate and `0.00000` NLL / `0.00%` EM drift across all 5 held-out splits (`59,343×–120,558×` true-vs-shuffled selectivity), plus teacher-forced perplexity wins on Factual Prose (`-7.54%`), Code Passages (`-0.57%`), and General Chat/Math (`-3.57%`).
