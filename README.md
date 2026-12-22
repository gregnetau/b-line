<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/bline-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="media/bline-logo-light.svg">
  <img alt="B-Line" src="media/bline-logo-light.svg" width="320">
</picture>

<h3>Run frontier local AI at full speed on Intel Arc Pro GPUs.</h3>

Chat, code, tool-call, and work with images locally — pure C++20, SYCL &amp; XMX, zero Python runtime.

[Models](#models) · [Quick Start](#quick-start) · [DBlaze Drafters](#dblaze-drafters-cross-platform) · [Hardware](#hardware--platforms) · [Release Conditions](docs/RELEASE-CONDITIONS.md) · [Docs](#documentation)

<p>
  <a href="https://github.com/nxtlvlyt/b-line/releases/latest"><img src="https://img.shields.io/github/v/release/nxtlvlyt/b-line?style=flat-square&color=0284c7&label=release" alt="Latest Release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-16a34a?style=flat-square" alt="License: Apache 2.0"></a>
  <a href="https://huggingface.co/nxtlvltech"><img src="https://img.shields.io/badge/Hugging%20Face-nxtlvltech-f59e0b?style=flat-square&logo=huggingface&logoColor=white" alt="Hugging Face"></a>
  <a href="https://x.com/nxtlvltech"><img src="https://img.shields.io/badge/X-@nxtlvltech-111827?style=flat-square&logo=x&logoColor=white" alt="X @nxtlvltech"></a>
</p>

</div>

**Open source, local, and built for real-world throughput.** Run frontier open-weight models on 1×, 2×, or 4× Intel Arc Pro B70 / B65 / B60 cards — with full **OpenAI Chat Completions (`/v1/chat/completions`)**, **OpenAI Responses (`/v1/responses`)**, and **Anthropic Messages (`/v1/messages` + `/v1/messages/count_tokens`)** APIs, built-in Web UI, and strict, reproducible **[Release & Benchmark Conditions](docs/RELEASE-CONDITIONS.md)** (`temp=1.0` model-card headlines, full vocab, copy lookup OFF, `FAULT_DELTA = 0`).

<p align="center">
  <a href="docs/nemo-gpu-preview.md"><img src="docs/images/nemo-b70-hero.png" alt="NemoChonk-Nano-95B-A7B v1.4.4 on Intel Arc Pro B70 &amp; B60 — 238.0 tok/s on 4x B70 (+73%), 176.4 tok/s on 2x B70 (+51%), 119.6 tok/s on 2x B60 (+33%) at T=1.0, plus 5-for-5 XMX prefill over xe-serve (7,128 to 5,075 tok/s)" width="100%"></a>
</p>

<p align="center">
  <a href="docs/muse-gpu-preview.md"><img src="docs/images/muse-b70-hero.png" alt="Muse-Glimmer-1.5-30B on Intel Arc Pro B70 — 165 / 244 / 318 tok/s model-card temp=1.0, up to 399 tok/s greedy" width="100%"></a>
</p>

---

## Models

Click any model for verified speeds, packs, and setup guides. All downloadable packs ship with `SHA256SUMS` on **[Hugging Face](https://huggingface.co/nxtlvltech)**.

<details open>
<summary><b>NemoChonk-Nano-95B-A7B</b> · Mistral — <code>238.0 / 176.4 tok/s</code> (4× / 2× B70), <code>119.6 tok/s</code> (2× B60), <code>7,128 → 5,075 tok/s</code> XMX Prefill, <code>1M</code> NIAH 4/4 (<code>v1.4.4</code>)</summary>
<br>

Full `v1.4.4` stack: **6-kernel XMX prefill** beating `xe-serve` **5-for-5 from `4K` to `256K`** on `2× B70` (`7,128` 4K, `6,254` 32K, `5,812` 64K, `5,440` 128K, **`5,075` 256K = `2.65×`!**; **`2,013 tok/s` at `1M` NIAH `4/4 PASS`**, saving `-5.1 min` TTFT), **fused small-row MXFP4 MoE + ESIMD streams/`wht64` + graph-safe 128-GRF DSA + 256-bin/1-DMA `TpGpuSampler`** pushing **zero-flag `build/bline-server`** to **`238.0 tok/s`** on `4× B70` (`+73.1%` vs `v1.4.2`, `+11.8%` vs `v1.4.3`), **`176.4 tok/s`** on `2× B70` (`+50.9%` vs `v1.4.2`, beating `xe-serve` `172.2` peak out of the box!), and **`119.6 tok/s`** on `2× B60` Mixed Pack (auto pack-aware IQ `cut=0.25`), first-class **`bline-server` &amp; `bline-bench`** aliases (`-> xenithium-server`/`xenithium-bench`), plus community PRs **`#70`** (`@nicois` HEIC/AVIF/WebP), **`#84–#87`** (`@glorysdj` Intel Panther Lake `Arc B390` iGPU), **`#89`** (`@gregnetau` deep-context GQA), and **`#90`** (`@deriknel` live free-VRAM `fit_batch`).

| Setup (`build/bline-server`, Zero-Flag, 10 Held-Out 5-Domain Prompts, Copy Lookup OFF) | Mode | Peak VRAM / Card | **Model-Card `T=1.0, p=0.95` Decode / Wall `tok/s`** | *Greedy `T=0.0` (Separate)* |
|---|---|---:|---:|---:|
| **4× Arc Pro B70 `TP4`** (`MXFP4 + Q8_0`, `1M` ctx `--kv int4`) | **Zero-Flag Wide-Tree** (`tw7, cut=0.25`) | `15.21 GiB` | **`238.0`** / `231.3` *(med `248.3`; **`+73.1%`** vs `v1.4.2`, **`+11.8%`** vs `v1.4.3`; Plain `184.2`)* | **`264.2`** / `256.3` *(med `268.9`)* |
| **2× Arc Pro B70 `TP2`** (`MXFP4 + Q8_0`, `1M` ctx `--kv int4`) | **Zero-Flag Wide-Tree** (`tw5, cut=0.08, t=1.5`) | `27.69–27.90 GiB` | **`176.4`** / `172.0` *(3-run mean; **`+50.9%`** vs `v1.4.2`, beats `xe-serve` `172.2` OOTB; Plain `134.4`)* | **`186.2–187.0`** *(med **`195.2`**)* |
| **2× Arc Pro B60 `24 GB`** (`Mixed Pack`, `KL 0.0568`, `128K --kv int4`)* | **Zero-Flag Auto IQ** (`tw5, cut=0.25`) | `21.95–23.20 GiB`* | **`119.6`** / `117.2` *(med `123.5`; **`+33.0%`** vs `v1.4.2`, **`+3.3%`** vs `v1.4.3`)* | **`126.3`** / `123.7` |
| **1× Arc Pro B70 `TP1`** (`IQ2_S+IQ2_XXS` `28.5 GiB`, `32K --kv int4`, exp.) | Plain (`iq_xmx=1`, `4K` **`1,344 tok/s`** = **`5.44×`**) | `28.99 GiB` | **`61.9`** *(`PROMPTS_5`, `16.21 ms/step`)* | **`62.1`** *(`16.16 ms/step`)* |

*\*`2× B60` Mixed Pack (`41.38 GiB`) verified on `2× B70` with `XEN_NEMO_BATCH=1024` (`21.95 GiB/card` 4K prefill `4,450 tok/s`, `22.03 GiB/card` 128K prefill `3,596 tok/s`, `22.999` READY / `23.202 GiB` peak post-6-graphs under pinned batch + `head_w4=1`; real 24 GB B60 runs unpinned PR `#90` `fit_batch` enforcing the `0.5 GiB` reserve `<= 22.8 GiB/card`).*

<p align="center">
  <a href="docs/nemo-gpu-preview.md"><img src="docs/images/nemo-quant-pareto.png" alt="NemoChonk-Nano-95B-A7B Quantization Quality vs Size Pareto Frontier — B-Line MXFP4+Q8 (KL 0.00467) and 2x B60 Mixed Pack (KL 0.05681)" width="100%"></a>
</p>

- **5-for-5 Prefill &amp; `1M` NIAH (`2× B70`, `--kv int4`):** `4K` **`7,128`** · `32K` **`6,254`** · `64K` **`5,812`** · `128K` **`5,440`** · **`256K` `5,075 tok/s`** (**`2.65×`** vs `xe-serve` `1,912`); **`4× B70` peer quad:** `4K` **`6,369`** → `128K` **`5,059`** → `256K` **`4,691 tok/s`**; **`1M` NIAH `4/4 PASS` at `2,013 tok/s`** (`28.84 GiB/card`, `1.62×` faster, `-5.1 min` TTFT).
- **Concurrency (`--slots 8 --graphs 1`, `ctx=16K`, `T=1.0`, Copy OFF, Zero-Flag):** **`4× B70`** `C=4` **`394.4`** wall (`488.1` sum-dec), `C=8` **`491.1`** wall (**`682.1`** sum-dec, `85.3/u`; Greedy **`500.0`** wall / **`708.3`** sum-dec); **`2× B70`** `C=2` **`272.0`** wall (`295.1` dec), `C=4` **`323.6`** wall (`388.0` dec), `C=8` **`387.6`** wall (`526.5` sum-dec; Greedy **`402.3`** wall) — Issue `#72` `1→4→1` drain PASS, `10/10` `LL10` exact lossless on both `4× B70` (`340.1 tok/s`), `2× B70` (`299.7 tok/s`), and `2× B60` Mixed (`194.6 tok/s`).
- **v1.4.5 Wave-3 &amp; Vision (`#59`):** Stacked `GDP_STATE_ESIMD=2` + fused `b.attn_kv` pushes zero-flag `C=1` `T=1.0, p=0.95, top_k=0` Copy OFF to **`239.5 tok/s`** (`4× B70`) and **`181.4 tok/s`** (`2× B70`), plus `4× B70` `C=8` multi-slot (`--slots 8, ctx 64K`) **`523.72 tok/s`** agg (`74.15/user`), preserving `2× B60` Mixed Pack IQ `cut=0.25` headroom (`<= 22.8 GiB/card`); 30-layer Pixtral Vision OCR **`1.09 s`** GPU (`+1.71 GiB` Card 0 only, `84 ms` warm encode) or **`2.73 s`** CPU (`+0.000 GiB` VRAM), now with multimodal `role="tool"` image support (`#59`); PR `#82` `--kv-spill-dir` **`3/3` byte-exact** cold-restart restore; `FAULT_DELTA = 0`.
- **Links:** [NemoChonk `v1.4.4` GPU Guide](docs/nemo-gpu-preview.md) · [CPU Preview](docs/nemo-cpu-preview.md) · [`MXFP4 + Q8_0` Pack](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-MXFP4-Q8) · [`2× B60` Mixed Pack](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-2xB60-Mixed) · [`DBlaze-2 V2` Drafter](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-DBlaze-V2) · [`Vision Q8` Pack](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-Vision-Q8)

</details>

<details open>
<summary><b>Muse-Glimmer-1.5-30B</b> · Meta — <code>165 / 244 / 318 tok/s</code> (1× / 2× / 4× B70, <code>temp=1.0</code>)</summary>
<br>

Full `v1.4.1` stack: official Meta INT4 QAT `g256` XMX repack (`scripts/muse/build_qat_pack.py`), fused INT8-g32 PCIe mailbox (`XEN_MUSE_WIRE_I8=1`), rotated 4-bit KV (`--kv int4`, **`8× 1M` live** on 2×/4× B70), multi-slot `--slots 1..8`, **57×** prefix cache + `snap_fork`, **111 ms** Host-RAM KV restore (`--kv-spill-dir ram`), GPU &amp; zero-VRAM CPU **Vision** (`22/22`), native recipient/tool parser (`200/200`), and lossless `--copy-lookup 1`.

| Setup (`xenithium-server`, QAT `g256`, Copy Lookup OFF) | Drafter | Model-Card `temp=1.0` (Pooled / Med) | Greedy `temp=0.0` (Labeled Separately) |
|---|---|---:|---:|
| **1× Arc Pro B70** (`tw23`) | **DBlaze-P8 Full (2.77B)** | **165.4 / 164.7 tok/s** *(Stock `158.5/157.6`)* | **196.8 / 198.8 tok/s** *(Stock `188.4/186.9`)* |
| **2× Arc Pro B70 TP2** (`tw15`) | **DBlaze-P7 / P8 Full** | **243.7 / 244.3 tok/s** *(P7; P8 `239.2/241.9`)* | **295.4 / 302.6 tok/s** *(P8; +11.6% vs Stock `271.2`)* |
| **4× Arc Pro B70 TP4** (`tw15`) | **DBlaze-P7** | **308.0 / 317.9 tok/s** *(decode)* | **392.0 / 399.4 tok/s** *(decode)* |

- **Concurrency &amp; 4-Bit KV (`2× B70`, `temp=1.0`):** `8× 8K` = **`507.8 tok/s`** (`62.5/user`); `8× 128K` = **`323.1 tok/s`** (`39.9/user`, `128K` KV = `965 MB` `int8` / `526 MB` `int4`); **`8× 1M`** live in `48.42 GiB` (`1M` KV = `3.69 GiB` `int4` vs `6.76 GiB` `int8`).
- **v1.4.5 Zero-Flag, Vision (`#77`) &amp; Copy Lookup:** Zero-flag `DBlaze-P8` defaults (`depth=15, draft_vocab=0`) + on-device `TpGpuSampler` (`k=0`) lift zero-flag `T=1.0, p=0.95, top_k=0` (`10×512`, Copy OFF) to **`155.1 tok/s`** (`2× B70`, **`+37.5%`** vs `v1.4.4`) and **`193.1 tok/s`** (`4× B70`, **`2.39×`** vs Plain; Greedy `175.3 / 231.2`, `10/10 LL10`). GPU Vision `63–85 ms` (`+1.99 GiB` Card 0 only) or CPU Vision (`+0.000 GiB` VRAM), `0.0%` text decode regression, with multimodal `role="tool"` images verified (`#77`). Paired `OFF vs ON` code editing with `--copy-lookup 1`: `517.7 → 1,165.5 tok/s` (`temp=1.0`), `611.2 → 1,781.5 tok/s` (`temp=0.0`).
- **Links:** [Muse GPU Guide](docs/muse-gpu-preview.md) · [Hugging Face Collection (8 repos)](https://huggingface.co/collections/nxtlvltech/muse-glimmer-15-30b-for-intel-arc-pro-b70-b-line-6b280d38faec90e5a11d77ab)

</details>

<details>
<summary><b>Qwen4-35B-A3B</b> · Qwen — <code>322–334 / 439–443 tok/s</code> (1× / 2× B70), <code>1,122 tok/s</code> @ 16 users</summary>
<br>

![Qwen4-35B-A3B on Intel Arc Pro B70](docs/images/hero.png)

| Metric (4-bit experts, int8 dense, DFlash-2 on, 1M ctx) | 2× Arc Pro B70 | 1× Arc Pro B70 |
|---|---:|---:|
| 1 user decode | **439–443 tok/s** | **322–334 tok/s** *(141 drafter off)* |
| 16 users concurrent total | **1,122 tok/s** | **773 tok/s** |
| Longest prompt tested | **1M tokens** | **192K tokens** |

- **`v1.4.5` Full Stack (`bline-server`, `--kv int8 --prefix-cache 0`, Copy OFF):** Integer XMX `u8×s8` QSA prefill (`2.85×` faster `128K` attention) + 256B ESIMD `HC` mixers + Level-Zero BCS 3-stage `INT8-g32` prefill AllReduce + `INT8-g32` decode wires + shared `TpGpuSampler` + PR `#93` (`@glorysdj` BF16 `qkvz` prompt GDN) deliver **`9,101 / 8,803 / 8,493 tok/s`** (`4K / 32K / 128K`, **`+32.6%–34.3%`**) on `2× B70` and **`8,269 / 7,475 tok/s`** (`4K / 128K`, **`+46.0%`**) on `1× B70`, plus `2× B70` `DBlaze-FT` **`300.7 tok/s`** (`T=1.0, p=0.95, top_k=20`, `10×512`) and **`285.6 tok/s`** (`top_k=0`, **`+67.3%`** vs `v1.4.4`; Greedy `T=0.0` separate `334.4`, `10/10 LL10`; Code-Edit Greedy `--copy-lookup 1` **`576.4 tok/s`**, `3/3` bit-exact).
- Supports **8-bit experts** (`--bits 8`, KL `0.0272` vs `0.0445`), experimental **12 / 16 GB small-card mode** (`--small-cards`), and optional agent/tool-tuned **`DBlaze-FT`** drafter (`+15–17%` on agent &amp; tool workloads).
- **Links:** [Qwen4 Guide](docs/qwen4-35b-a3b.md) · [Small Cards (12/16 GB)](docs/SMALLCARD.md) · [Hugging Face Collection (`1,500+` downloads)](https://huggingface.co/collections/nxtlvltech/qwen4-and-qwen38-for-intel-arc-pro-b70-b-line-6b284d95f4db6fa5d5a64c7c)

</details>

<details>
<summary><b>Qwen3.8-Flash-Next</b> · Qwen — 4× B70 Sparse QSA, <code>262K–1M</code> multi-user serving</summary>
<br>

- Multi-card peer fabric (`scripts/install.sh --model qwen38`) with trained `K8V4` QSA, DFlash-2 speculative decoding, and async NVMe Tier-2 KV spill.
- **Links:** [Qwen3.8 Guide](docs/qwen38.md) · [Trained QSA Notes](docs/trained-k8v4-qsa.md) · [Hugging Face Pack](https://huggingface.co/nxtlvltech/Qwen3.8-Flash-Next-B-Line-int4)

</details>

<details>
<summary><b>DeepSeek-V4.1-Flash</b> · DeepSeek — 6× B70, <code>1M</code> context &amp; NVMe slot reload</summary>
<br>

- Custom B-Line IQ quantization kernels (`XEN_DS41_IQ_XMX=1`), resident Engram tables, and `~7.3 s` engine / `11.1 s` wall `1M` NVMe slot reload.
- **Links:** [DeepSeek Guide](docs/deepseek.md) · [IQ Formats](docs/ds41-iq-formats.md) · [Hugging Face Collection](https://huggingface.co/collections/nxtlvltech/deepseek-v41-flash-for-intel-arc-pro-b70-b-line-6b284d95fa481a47713b6e48)

</details>

---

## Quick Start

### Option 1 — One-command installer (Qwen4 / Qwen3.8 on Ubuntu 26.04)

```bash
git clone https://github.com/nxtlvlyt/b-line && cd b-line
scripts/install.sh --dry-run     # inspects GPUs, RAM, and disk — changes nothing
scripts/install.sh               # installs driver, builds engine, downloads verified pack & serves
```

- **Web UI:** `http://127.0.0.1:8000/ui` (key at `~/.local/share/bline/api-key`, never printed).
- **Coding Tools:** Connect Codex CLI, OpenCode, Cline, Continue, Open WebUI, or Claude Code → **[Connect your tools](docs/connect.md)**.
- **Day-2 Control:** `scripts/bline-ctl.sh status | ui | doctor | logs | update | stop | start`.

### Option 2 — Build from source (Muse-Glimmer 1.5 `v1.4.1`, all models)

```bash
git clone https://github.com/nxtlvlyt/b-line && cd b-line
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx -DXENITHIUM_BUILD_TESTS=ON
cmake --build build --target bline-server xenithium-muse-engine xenithium-test-chat-muse -j8
```

`build/bline-server` and `build/bline-bench` are created automatically alongside the compatible `xenithium-server` and `xenithium-bench` binaries. See **[docs/muse-gpu-preview.md](docs/muse-gpu-preview.md)** for ready-to-paste `1×`, `2×`, and `4×` B70 launch commands and `scripts/muse/build_qat_pack.py`.

---

## DBlaze Drafters (Cross-Platform)

<p align="center">
  <a href="https://huggingface.co/nxtlvltech/Muse-Glimmer-1.5-30B-B-Line-DBlaze-P8"><img src="docs/images/muse-dblaze-p8-h2h.png" alt="DBlaze-P8 2.77B Full-Weight vs Meta Stock head-to-head on Intel Arc Pro B70" width="100%"></a>
</p>

Our zero-contamination **DBlaze** speculative drafters are trained purely inside Intel Arc Pro B70 VRAM (including the **2.77B full-weight unfrozen** `Muse DBlaze-P8` on 8× B70) and published for the **entire local AI community**:

- **Standard Hugging Face `safetensors`** — drop-in format for B-Line and other DFlash-2 compatible engines.
- **Native `llama.cpp` GGUF (`bf16`, `q8_0`, `q4_k_m`)** — `arch=dflash`, `81/81` tensors verified with `gguf.GGUFReader`, ready for `llama.cpp` DFlash builds on NVIDIA, AMD, Intel, and Apple Silicon.

👉 **[Browse DBlaze Speculative Drafters Collection on Hugging Face](https://huggingface.co/collections/nxtlvltech/dblaze-speculative-drafters-cross-platform-6b284d950f70562767078ac7)**

---

## Hardware & Platforms

- **Recommended GPUs:** 1×, 2×, or 4× **Intel Arc Pro B70 / B65 (32 GB)** or **B60 (24 GB)** on Linux 7.0+ (`xe` driver), NEO `26.44`, oneAPI `2026.2+`.
- **12–16 GB Cards &amp; Intel Core Ultra iGPUs:** Arc B580 / Pro B50 via `scripts/install.sh --small-cards` ([docs/SMALLCARD.md](docs/SMALLCARD.md)), plus **Intel Panther Lake `Arc B390` iGPU** support (`PRs #84–#87` &amp; `#93` by `@glorysdj`, [docs/ptl-b390.md](docs/ptl-b390.md)).
- **Ubuntu 24.04 &amp; Windows 11 (WSL2):** Run via Docker ([docs/docker.md](docs/docker.md), [docs/wsl.md](docs/wsl.md)) — the container bundles its own oneAPI runtime and does not touch host oneAPI.
- **Community Replications:** Independently verified by community builders across 1×/2×/4× B70, B65, B60, Proxmox passthrough, and Threadripper/Ryzen hosts — see [`label:replication`](https://github.com/nxtlvlyt/b-line/issues?q=label%3Areplication) and [`#57`](https://github.com/nxtlvlyt/b-line/issues/57).

---

## Documentation

| Guide | What it covers |
|---|---|
| [RELEASE-CONDITIONS.md](docs/RELEASE-CONDITIONS.md) | Sampling, lossless verification, zero-contamination, disclosure &amp; `FAULT_DELTA = 0` rules |
| [nemo-gpu-preview.md](docs/nemo-gpu-preview.md) | NemoChonk-Nano-95B-A7B `v1.4.4` (`TP4`/`TP2`/`2× B60`/`1× B70`, 6-kernel XMX prefill, Wide-Tree, `1M` NIAH, Vision) |
| [muse-gpu-preview.md](docs/muse-gpu-preview.md) | Muse-Glimmer 1.5 `v1.4.1` build, `TP1`/`TP2`/`TP4`, Vision, 4-bit KV &amp; launch commands |
| [install.md](docs/install.md) | Installer flags, day-2 updates, rollback &amp; safety checks ([SECURITY.md](SECURITY.md)) |
| [connect.md](docs/connect.md) | OpenAI (`/v1/chat/completions`, `/v1/responses`) &amp; Anthropic (`/v1/messages`) API + coding tools |
| [bench-guide.md](docs/bench-guide.md) | Running reproducible `bline-bench` (`xenithium-bench`) suites &amp; comparing servers |
| [drafting.md](docs/drafting.md) | DFlash-2 &amp; DBlaze speculative decoding details |
| [troubleshooting.md](docs/troubleshooting.md) | PCIe topology, chipset slots (`XEN_P2P_MODE=host`), kernels, RAM &amp; containers |
| [upstream-reference.md](docs/upstream-reference.md) | Archived upstream reference tables, kernel map &amp; architecture overview |

---

## Licence &amp; Attribution

**B-Line** is licensed under the **Apache License, Version 2.0** (see [LICENSE](LICENSE)).<br>
B-Line is an extensively modified fork originally based on [Xenithium](https://github.com/Niluthon/Xenithium) by **Niluthon** (Apache-2.0, upstream commit `ab8e45b8`); upstream copyright and modification notices are preserved in [NOTICE](NOTICE). Not endorsed by Niluthon or any model creator.

Model weights, drafters, and LoRA adapters are subject to their respective upstream licenses (Meta, Qwen, DeepSeek, Mistral, RadixArk, Inco AI) and are not distributed in this repository. Huge thanks to community contributors and testers (`@deriknel`, `@TanWeiXuan`, `@gregnetau`, `@glorysdj`, `@nicois`, and everyone in [`label:replication`](https://github.com/nxtlvlyt/b-line/issues?q=label%3Areplication)).
