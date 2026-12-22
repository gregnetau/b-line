# B-Line on Panther Lake (Arc B390 integrated graphics)

<sub>B-Line, built on Niluthon's Xenithium.</sub>

Qwen4-35B-A3B (the B-Line int4 pack) runs on one Panther Lake laptop / mini-PC GPU: Intel Core Ultra X7 358H and
Ultra 7 366H, Arc B390 (12 Xe3 cores, 96 CUs, 2.5 GHz), integrated, sharing the system's LPDDR5 memory. It is one card,
`--tp 1`. Discrete Arc cards are not affected by anything on this page.

## What is different on an integrated GPU

| | on a discrete card | on Arc B390 (`ZE_DEVICE_PROPERTY_FLAG_INTEGRATED`) |
| --- | --- | --- |
| Free memory | sysman reads the card's VRAM | there is no device-local memory; budgets come from `/proc/meminfo` MemAvailable (at most Level Zero's total, less what the server holds) less `XEN_IGPU_MARGIN_GIB` (default 4.0) |
| Decode dense matrices | `streamed` hint (past L2), +2 % on B70 | matrices over 4 MiB keep the default hint: `streamed` reads them at 60-80 % of the 113.5 GB/s read ceiling, through L2 at 96-99 % |
| Prefill HC mixer | one call per chunk | 512-row parts (`hc_mixer_rows_part`, the same bits) so the normed rows stay in cache; `XEN_PF_HC_PART=<rows>` overrides, 0 = one call |

None of these change a value: the integrated path gives the same tokens and logprobs as the same build would with the
discrete card's choices.

## Build

The engine builds ahead of time for the B390 with `-DXENITHIUM_SYCL_DEVICE=ptl-h`. We build and run in a container
(no oneAPI on the host): `intel/omix:0.5.0-devel-ubuntu24.04` (oneAPI 2026.2 and the compute runtime) with oneDNN added
(`intel-oneapi-dnnl-devel-2026.1`).

```sh
RGID=$(getent group render | cut -d: -f3)    # the numeric gid: the image has no 'render' group
docker run --rm -v $PWD:/work -w /work <image> bash -lc '
  source scripts/oneapi-env.sh
  cmake -S . -B build-ptl -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx -DXENITHIUM_SYCL_DEVICE=ptl-h
  ninja -C build-ptl xenithium-server xenithium-bench'
```

## Run

```sh
docker run -d --device /dev/dri --group-add $RGID --network host -e XEN_PLE_RESIDENT=0 \
  -v $PWD:/work -v /path/to/models:/models:ro -w /work <image> bash -lc '
  source scripts/oneapi-env.sh
  exec build-ptl/xenithium-server --model /models/Qwen4-35B-A3B-B-Line-int4 --tp 1 --card 0 --slots 1 \
    --context 40960 --kv-pool-tokens 40960 --kv int8-v4 --host 127.0.0.1 --port 8080 \
    --mtp /models/Qwen4-35B-A3B-B-Line-int4/runtime/mtp-int4-vhead --drafter 1 --mtp-depth 2'
```

- **Memory:** the whole model, the KV pool and the desktop share one pool of system memory (about 61 GiB usable on a
  64 GB machine). Keep `XEN_PLE_RESIDENT=0` (the engram table stays on disk instead of 21 GB of host RAM) and size the
  context to what you need. The server prints its estimate once: `l0: integrated GPU ...: budgets from MemAvailable ...`.
  MemAvailable drops as pages are touched, not when Level Zero allocates them, so an allocation not yet written (a
  fresh KV pool) is not in a later reading; the margin covers that. Raise `XEN_IGPU_MARGIN_GIB` if the desktop needs
  more room, or give `--kv-pool-tokens` / `--context` explicitly.
- **MTP depth 2:** `--mtp-depth 2` is 6-10 % faster than the default 3 on B390 (the step is bandwidth-bound and a third
  draft is accepted too rarely to pay for itself). Drafting is lossless: the same tokens as without it at temperature 0.
- **DFlash2:** `--drafter 1 --drafter-model <Qwen4-35B-A3B-Dflash2> --drafter-feat-tap 1` instead of `--mtp`.

## Measured

`xenithium-bench run --suite quick` (model-card sampling: T 0.7, top-p 0.95, top-k 20; seed 1), one slot,
`--context 40960 --kv int8-v4`, Core Ultra X7 358H with 64 GB LPDDR5, kernel 7.0.0-44, `intel/omix:0.5.0` runtime.
Upstream main with #84-#86, then with #87 too. Each leg is a fresh server; legs ran in the order A B B A, and the kernel log showed no GPU fault or reset across them.

| | decode, benchmark mix | agentic mix | prefill 2K / 8K / 32K tok/s | decode at 32K depth |
| --- | --- | --- | --- | --- |
| #84-#86, no drafter | 28.2 tok/s | 28.1 | 2,141 / 2,238 / 2,178 | 27.8 |
| + #87 (iGPU tuning), no drafter | 33.8 | 33.8 | 2,270 / 2,359 / 2,336 | 33.1 |
| #84-#86, MTP depth 2 | 48.5 | 47.7 | 2,090 / 2,159 / 2,134 | 49.2 |
| + #87, MTP depth 2 | **55.6** | 55.2 | 2,172 / 2,270 / 2,238 | 56.4 |

MTP accepts 2.2 tokens per step on this mix. TTFT for the short category prompts is 114-162 ms.

## Not supported yet

- More than one slot has not been measured on B390.
- `XEN_QSA_PF_XMX` (the XMX QSA prefill) stays off on B390 as everywhere: against the default path it measures KL
  0.15 / top-1 87 % on our 36K-position text, but so does `XEN_QSA_PF_TILES=1` (the decode tiling, no XMX), so the
  number is how far two valid roundings of the QSA prefill drift apart on this model, not an XMX fault. It has not
  passed a KL gate against the reference model yet.
- Tests that need two devices (`wire`) are skipped; `moe` fails on B390 exactly as on B70 (W8 1-bit differences,
  pre-existing).
