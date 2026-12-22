- **[docs/qwen38.md](qwen38.md):** hardware & VRAM/RAM breakdown, why one PCIe root complex matters (and host-staged mode across complexes), 1-card & 2-card RAM-expert modes, expected speeds, settings, manual setup, and our two-phase model-download plan (Intel AutoRound int4 now; B-Line's own int4 with generic calibration only later after quality checks).
- **[docs/install.md](install.md):** `scripts/install.sh --model qwen38` flags, multi-copy router (`scripts/bline-router.py`), `scripts/bline-ctl.sh`, and `--uninstall`.
- **[docs/transport.md](transport.md):** host-staged transport (`XEN_P2P_MODE=host|topo`) design and opt-in dual-RC switches.
- **[CHANGES.md](../CHANGES.md):** full list of B-Line modifications over upstream `ab8e45b`.

---

## ⚡ Engine Highlights & Upstream Reference Benchmarks

B-Line's native C++20 / SYCL / ESIMD / XMX core supports 1-, 2-, and 4-GPU execution on Intel Arc Pro B70, B65, and B60 GPUs with zero Python runtime dependency.

- **⚡ Native GPU performance:** SYCL + ESIMD kernels compiled ahead of time for `bmg`, direct Level Zero queues, and low-overhead multi-GPU tensor parallelism.
- **🐍 Fully native runtime:** C++20 inference, tokenizer, Jinja template interpreter, reasoning and tool-call parsers, and GPU samplers — no Python runtime dependency.
- **🚀 Fast decoding and scaling:** DFlash 2, DSpine b16, MTP, dynamic prefix caching, step graphs, and 1-, 2-, or 4-GPU execution.
- **🔌 OpenAI-compatible API:** Chat, completions, and responses endpoints with streaming, tool calling, image input, and optional FFmpeg video decoding.

---

## 📊 Performance Benchmarks

> **Benchmark Environment:** Runs conducted using `xenithium-bench` against a live server on a dedicated host equipped with **4x Intel® Arc™ Pro B70**, power-capped to **220 W per card**.<br>

Decode and throughput rates are in tokens/s; prefill and long-context values are shown in the order listed in their column headers. TTFT is in seconds.

### 🖥️ Results by GPU Configuration

<details>
<summary><b>🟢 4-Card Configuration (4x Intel Arc Pro B70 — Maximum Throughput)</b></summary>
<br>

> Highest throughput configuration, leveraging 4-way tensor parallelism (`TP=4`) with Level Zero direct peer exchange.

| Model | Drafter | Slots | Decode<br>tok/s | Concurrent<br>1 / 4 / 8 / 16 | Prefill tok/s<br>8K / 32K / 128K | Long-context tok/s<br>32K / 109K | TTFT<br>8K (s) | Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3.8 Flash-Next** | `DFlash 2` | 16 | **353** | 319 / 592 / 693 / **757** | 7,736 / 7,922 / 7,744 | 217 / 186 | **1.0** | 100% |

</details>

<details>
<summary><b>🔵 2-Card Configuration (2x Intel Arc Pro B70 — Dual-GPU Balanced Setup)</b></summary>
<br>

> Balanced multi-GPU configuration (`TP=2`), offering superior decode and prefill efficiency for 27B and MoE architectures.

| Model | Drafter | Slots | Decode<br>tok/s | Concurrent<br>1 / 4 / 8 / 16 | Prefill tok/s<br>8K / 32K / 128K | Long-context tok/s<br>32K / 109K | TTFT<br>8K (s) | Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Recursive Flint INT4** | `DFlash 2` | 8 | **502** | 466 / 704 / **829** | 13,010 / 11,184 / 6,551 | 361 / 272 | **0.4** | 100% |
| **Qwen3.8-27B AutoRound** | `DSpine b16` | 16 | **273** | 224 / 448 / 652 / **783** | 4,557 / 4,119 / 2,793 | 173 / 135 | **1.7** | 97% |
| **Qwen3.8-27B Swift-1.5** | `DSpine b16` | 16 | **272** | 227 / 461 / 687 / **769** | 4,542 / 4,081 / 2,775 | 174 / 151 | **1.7** | 97% |
| **Qwen3.8 Flash-Next** | `DFlash 2` | 16 | **145** | 120 / 183 / 205 / **214** | 2,676 / 2,717 / 2,577 | 123 / 99 | **2.9** | 100% |

</details>

<details>
<summary><b>🟣 1-Card Configuration (1x Intel Arc Pro B70 — Single GPU Setup)</b></summary>
<br>

> Minimal hardware footprint (`TP=1`). Models run on a single discrete B70 GPU with INT8 KV-cache optimization.

| Model | Drafter | Slots | Decode<br>tok/s | Concurrent<br>1 / 4 / 8 | Prefill tok/s<br>8K / 32K / 128K | Long-context tok/s<br>32K / 109K | TTFT<br>8K (s) | Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Recursive Flint INT4** | `DFlash 2` | 8 | **334** | 312 / 456 / **534** | 8,017 / 6,633 / 3,606 | 219 / 168 | **0.7** | 94% |
| **Qwen3.8-27B AutoRound** | `DSpine b16` | 8 | **155** | 132 / 266 / **389** | 2,470 / 2,151 / 1,394 | 97 / 71 | **3.1** | 97% |
| **Qwen3.8-27B Swift-1.5** | *None (Plain)* | 8 | **94** | 88 / 250 / **314** | 2,518 / 2,216 / 1,406 | 75 / 61 | **3.1** | 100% |

</details>

---

### 🤖 View by Model Architecture & Scaling

<details>
<summary><b>🔹 Qwen3.8 Flash-Next (MoE + Gated DeltaNet Hybrid)</b></summary>
<br>

| Configuration | Drafter | Slots | Decode<br>tok/s | Concurrent<br>1 / 4 / 8 / 16 | Prefill tok/s<br>8K / 32K / 128K | Long-context tok/s<br>32K / 109K | TTFT<br>8K (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4 Cards** | `DFlash 2` | 16 | **353** | 319 / 592 / 693 / **757** | 7,736 / 7,922 / 7,744 | 217 / 186 | 1.0 |
| **2 Cards** | `DFlash 2` | 16 | **145** | 120 / 183 / 205 / **214** | 2,676 / 2,717 / 2,577 | 123 / 99 | 2.9 |

</details>

<details>
<summary><b>🔹 Recursive Flint INT4 (MoE, 256 Experts Top-6)</b></summary>
<br>

| Configuration | Drafter | Slots | Decode<br>tok/s | Concurrent<br>1 / 4 / 8 | Prefill tok/s<br>8K / 32K / 128K | Long-context tok/s<br>32K / 109K | TTFT<br>8K (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2 Cards** | `DFlash 2` | 8 | **502** | 466 / 704 / **829** | 13,010 / 11,184 / 6,551 | 361 / 272 | **0.4** |
| **1 Card** | `DFlash 2` | 8 | **334** | 312 / 456 / **534** | 8,017 / 6,633 / 3,606 | 219 / 168 | **0.7** |

</details>

<details>
<summary><b>🔹 Qwen3.8-27B (Swift-1.5 & AutoRound Checkpoints)</b></summary>
<br>

| Checkpoint & Config | Drafter | Slots | Decode<br>tok/s | Concurrent<br>1 / 4 / 8 / 16 | Prefill tok/s<br>8K / 32K / 128K | Long-context tok/s<br>32K / 109K | TTFT<br>8K (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AutoRound (2 Cards)** | `DSpine b16` | 16 | **273** | 224 / 448 / 652 / **783** | 4,557 / 4,119 / 2,793 | 173 / 135 | 1.7 |
| **Swift-1.5 (2 Cards)** | `DSpine b16` | 16 | **272** | 227 / 461 / 687 / **769** | 4,542 / 4,081 / 2,775 | 174 / 151 | 1.7 |
| **AutoRound (1 Card)** | `DSpine b16` | 8 | **155** | 132 / 266 / **389** / — | 2,470 / 2,151 / 1,394 | 97 / 71 | 3.1 |
| **Swift-1.5 (1 Card)** | *None (Plain)* | 8 | **94** | 88 / 250 / **314** / — | 2,518 / 2,216 / 1,406 | 75 / 61 | 3.1 |

</details>

<details>
<summary><b>📖 Column Explanations & How to Run Your Own Benchmarks</b></summary>
<br>

| Metric / Column | Description |
| :--- | :--- |
| **Single-Stream Decode** | Headline generation rate in tokens/sec for a single active request across standard benchmark categories. |
| **Throughput (1/4/8/16)** | Aggregate token generation rate across concurrent requests (`-` means concurrency exceeds allocated slots). |
| **Prefill Rate** | Prompt ingestion speed (tokens/sec) at 8K, 32K, and 128K context depths with prefix caching bypassed. |
| **Decode @ Depth** | Sustained generation speed when processing context with 32K / 109K prompt tokens already loaded. |
| **TTFT (8K)** | Time to First Token for an 8,192-token prompt. |
| **Drafter** | Speculative decoding engine: `DFlash 2` (block drafter), `DSpine b16` (16-token speculative chunks), or `none`. |
| **Quality** | Greedy accuracy percentage across 34 standardized reasoning/factual probe questions. |

#### Reproduce or Benchmark Your Machine:
```bash
# Run standard test suite:
build/xenithium-bench run

# Benchmark with custom concurrency levels:
build/xenithium-bench run --set concurrency.levels=1,2,4,8
```
Detailed methodology is available in the [Benchmarking Guide](bench-guide.md) and [Benchmark Reference](bench.md).

</details>

---

## 🚀 Trained QSA: Fast Long-Context Decode

Dense attention scales quadratically with context length by reading the entire KV cache on every token. **Trained QSA (Query-Aware Sparse Attention)** dynamically scores the cache via a compact trained selector, reading only the top 512 four-token blocks above 8K context tokens.

| Metric | Dense Attention | Trained QSA | Gain / Advantage |
| :--- | :---: | :---: | :---: |
| **KV Cache Reads / Token** | Entire KV Cache | Top-512 blocks (> 8,192 tokens) | **Dramatic memory bandwidth reduction** |
| **4 Concurrent Users @ 200k Context** | 159.76 tok/s | **203.01 tok/s** | **+27.1% higher joint throughput** |
| **5 Concurrent Users @ 176k Context** | 164.98 tok/s | **192.03 tok/s** | **+16.4% higher joint throughput** |
| **Prerequisites** | None | Trained bank + `--kv int8-v4` | Low footprint plug-and-play |

> **Quick Setup:** Download the [Trained QSA Bank v3 on Hugging Face](https://huggingface.co/Wrapzii/xenithium-qsa-v3-qwen3.8-27b) for Qwen3.8-27B / Swift-1.5. Place `qsa-indexers.safetensors` into your models folder and start with:
> ```bash
> XEN_MODEL_ENV=swift15-27b-int4-baked-qsa scripts/start-server.sh
> ```
> Full benchmark details and parameter sets are documented in [docs/trained-k8v4-qsa.md](trained-k8v4-qsa.md), [docs/qwen38-27b/recommended-settings.md](qwen38-27b/recommended-settings.md), and [docs/qwen38-flash-next/recommended-settings.md](qwen38-flash-next/recommended-settings.md).

---

## 📦 Supported Models

| Model Name | Architecture | GPU Cards | Checkpoint (`~/models/...`) | Drafter (`~/models/...`) |
| :--- | :---: | :---: | :--- | :--- |
| **Qwen3.8 Flash-Next** | `qwen38` | 4 / 2 / 1 | [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) | [`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) |
| **Qwen3.8-27B (Swift-1.5)** | `qwen35` | 2 / 1 | [`ukisai/Swift-1.5-Qwen3.8-27b-W4A16-AutoRound`](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27b-W4A16-AutoRound/tree/main) | [`tencent/Qwen3.8-27B-DSpine-b16`](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16)<br>[`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)<br>[`Launch80/Qwen3.8-27B-DFlash2-Int4`](https://huggingface.co/Launch80/Qwen3.8-27B-DFlash2-Int4-baked-drafter) |
| **Qwen3.8-27B (AutoRound)** | `qwen35` | 2 / 1 | [`dbirks/Qwen3.8-27B-W4A16-AutoRound`](https://huggingface.co/dbirks/Qwen3.8-27B-W4A16-AutoRound)<br>*(LoRA adapter: [muni501/hermes-r32](https://huggingface.co/muni501/Qwen3.8-27B-hermes-r32-lora))* | Same drafters as Swift-1.5 |
| **Qwen3.8-27B (Uncensored Baked)** | `qwen35` | 2 / 1 | [`Launch80/Swift-1.5-Qwen3.8-27B-Uncensored-Int4-baked`](https://huggingface.co/Launch80/Swift-1.5-Qwen3.8-27B-Uncensored-Int4-baked) | `qwen38-27b-dflash2-int4-gptq` or `dflash2` *(DSpine requires bf16 head)* |
| **Recursive Flint INT4** | `flint` | 2 / 1 | [`RecursiveSI/flint-int4`](https://huggingface.co/RecursiveSI/flint-int4) | `flint-dflash2` |
| **Nanbeige4.3-33B** | `llama` | 2 / 1 | [`Nanbeige/Nanbeige4.3-33B-INT4`](https://huggingface.co/Nanbeige/Nanbeige4.3-33B-INT4) | *None* |
| **Muse-Glimmer-1.5-30B** *(GPU preview, 1 B70; CPU preview also available)* | `muse` | 1 | [`meta-models/Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) + our `muse-text-w4g32` pack (16.11 GB, staged on octo; not yet on HF) | *none yet* (the DFlash-2 `-assistant` checkpoints are not read) |
| **Mistral 5 Nano / NemoChonk-95B-A7B-Preview** *(GPU preview, 2 x B70/B60)* | `nemochonk` | 2 | [`TanWeiXuan/b-line` `nemo-nano-b60-int4-v1`](https://github.com/TanWeiXuan/b-line/releases/tag/nemo-nano-b60-int4-v1) (pinned INT4-g128 conversion) or [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (original MXFP4, ~60 GB) | *None* (native MTP sidecar available) |
| **DeepSeek-V4.1-Flash-1214** *(compact quant, 4 x B70)* | `deepseek41` | 4 | our quant [`nxtlvltech/DeepSeek-V4.1-Flash-1214-B-Line-IQ`](https://huggingface.co/nxtlvltech/DeepSeek-V4.1-Flash-1214-B-Line-IQ) *(download it, then install from that folder)* + DeepSeek-AI's Engram files from [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (linked from your folder or downloaded for you) | DeepSeek's own DSpark (MTP) layers, in the engine's API |

<details>
<summary><b>🔍 Architectural Capabilities & Recommendations</b></summary>
<br>

- **Qwen3.8 Flash-Next** *(MoE + Gated DeltaNet hybrid)*: MTP or DFlash 2 drafter, dynamic prefix cache, step graphs, KV lending, multimodal vision.
- **Qwen3.8-27B** *(Dense Gated DeltaNet hybrid)*: Dual drafters support (DSpine b16 for 1–8 streams + internal MTP layer kicking in at $\ge 9$ streams via `XEN_DRAFTER_MTP_FROM=9`). W4A8 prefill GEMM and page-selected sparse attention.
- **Recursive Flint INT4** *(MoE, 256 experts top-6, sliding-window + full attention with sinks)*: High-throughput INT4 prefill, DFlash 2, full 262K context on a single card.
- **Nanbeige4.3-33B** *(Dense Llama architecture)*: Multi-row prefill, prefix cache.
- **Muse-Glimmer-1.5-30B** *(dense causal transformer, gated GQA attention, [Local, Local, Local, Global] × 13, RoPE on the local layers only, SwiGLU; Meta Superintelligence Labs, Apache-2.0)*: **GPU preview on one Arc Pro B70** (engine path: XMX W4-g32 projection/head kernels + new XMX attention for the gated GQA with the [Local, Local, Local, Global] pattern; bf16 KV): **1,370–1,410 tok/s prefill at 4K, 1,302 at 32K; 23.7–25.3 tok/s decode** (28–29 short); parity 24/24 greedy / 66/66 top-1 vs the CPU reference. Also a CPU preview (`xenithium-muse-forward`): [docs/muse-gpu-preview.md](muse-gpu-preview.md) · [docs/muse-glimmer.md](muse-glimmer.md).
- **Mistral 5 Nano (NemoChonk-95B-A7B-Preview)** *(hybrid Gated Delta Net + dense MQA attention MoE, 95.2B total / 6.7B active, 512 routed experts top-10; Mistral 5 Ecosystem Open-Weight License)*: **GPU preview on a pair of Arc Pro B70/B60 cards** (the community port by TanWeiXuan, B70 measurements by deriknel; merged with `-DXENITHIUM_NEMOCHONK=ON`): all 28 expert blocks on the cards, **999 tok/s prefill / 66 tok/s decode** at 512 tokens (2x B70, INT8 dense; 762 / 59 at 32K), XMX/DPAS kernels, MTP + prefix cache. Also a CPU preview for trying the model without cards. [docs/nemo-gpu-preview.md](nemo-gpu-preview.md) · [docs/nemo-cpu-preview.md](nemo-cpu-preview.md)
- **DeepSeek-V4.1-Flash-1214** *(MoE, 256 routed experts per layer, mHC, Engram, compressed + indexed attention; DeepSeek-AI, MIT)*: our compact quant puts every expert in the cards of a 4 x Arc Pro B70 box (all 4 cards on one PCIe root complex, each working on every layer), DeepSeek's Engram tables (190 GiB) are read from RAM (about 206 GiB RAM in all); parallel tool calls through the OpenAI API and `/ui`. One request at a time, 8192-token context in this release; measured speeds, copied from our test logs, are in [docs/deepseek.md](deepseek.md).

> *Note on Weights & Licenses:* Checkpoints and drafters are licensed separately by their respective upstream creators. Refer to [docs/models.md](models.md) for downloading instructions.

</details>

---

## 💻 System Requirements

| Requirement | Specification | Notes |
| :--- | :--- | :--- |
| **GPU Hardware** | 1, 2, or 4 **Intel® Arc™ Pro B-series** GPUs | Developed and optimized on Arc Pro B70 (Xe2 Battlemage) |
| **VRAM Footprint** | ~6.5 GiB (Qwen 27B), ~8.8 GiB (Nanbeige), ~10.5 GiB (Flint) | Weights per card at TP2. Remaining VRAM allocated to KV cache pool. |
| **Operating System** | Linux with `xe` kernel driver | Ubuntu 26.04 LTS (Kernel 7.0+) |
| **GPU Driver & Runtime**| Level Zero loader `libze1` / `libze-dev` 1.32+ | `libze-intel-gpu1` 26.35+, `libigc2` 2.41+ |
| **Compiler Toolchain** | **Intel oneAPI 2026.2** (`icpx`) | Native DPC++/C++ with SYCL runtime |
| **Compute Libraries** | **oneDNN 3.13.2** | W4A8 prefill GEMMs and opt-in prefill attention |
| **Build Tools** | CMake $\ge$ 3.28, Ninja, C++20 standard library | Zero external runtime dependencies |

<details>
<summary><b>🔧 Deep Dive: Automated Dependency Management (<code>install-deps.sh</code>)</b></summary>
<br>

`scripts/install-deps.sh` configures Intel's official apt repository and the `kobuk-team/intel-graphics` PPA using SHA-256 verified signing keys. It pins exact tested package versions:
- Compiler & SYCL Runtime: `2026.2.0-863`
- oneDNN: `2026.1.0-617`
- Compute Runtime: `26.35.39758.17` with `libigc2` `2.41.15`
- Level Zero: `1.32.0`

Pins are written to `/etc/apt/preferences.d/xenithium-deps.pref` to guarantee reproducible, rock-solid builds across updates.

</details>

---

## 🚀 Deployment & Execution

Choose the interactive launcher for local use, a `server.env` settings file for repeatable runs, direct CLI execution for scripts, or Docker for containerized deployment.

<details>
<summary><b>Method 1: Interactive TUI Launcher (Recommended for Local Dev)</b></summary>
<br>

The launcher provides an intuitive interface to select models, adjust concurrency/context on the fly, observe real-time GPU metrics, and trigger benchmark runs:

```bash
scripts/build-host.sh xenithium-launch xenithium-server
scripts/launch.sh
```
*See [docs/launcher.md](launcher.md) for full keybindings and navigation guide.*

</details>

<details>
<summary><b>Method 2: Production Script with <code>server.env</code></b></summary>
<br>

Define server configuration in `./server.env`:
```ini
XEN_MODEL=$HOME/models/flint-int4
XEN_SERVED_NAME=flint
XEN_SLOTS=4             # Concurrent request slots
XEN_CONTEXT=32768       # Max context length per request
XEN_TP=2                # 2 = Dual GPU (TP2), 1 = Single GPU
XEN_KV=int8             # INT8 KV cache
```
Launch the service:
```bash
scripts/start-server.sh
```

</details>

<details>
<summary><b>Method 3: Direct Binary Execution</b></summary>
<br>

```bash
# a non-loopback --host needs --api-key-file (or --allow-insecure-bind); without --host it listens on 127.0.0.1
./build/xenithium-server \
  --model ~/models/flint-int4 \
  --host 0.0.0.0 \
  --api-key-file ~/.bline-key \
  --port 8000 \
  --slots 4 \
  --context 32768 \
  --tp 2
```

</details>

<details>
<summary><b>Method 4: Production Docker Containerization</b></summary>
<br>

The container gets `/dev/dri` (the cards), this folder and your checkpoint folders (read-only), and nothing else: no docker socket, no host process table, no host network, no home-folder mount. The API is published on `127.0.0.1` only and needs the key in `./api-key` (made once by `scripts/docker.sh`, mode 600). The launcher TUI and the old everything-shared setup are in `compose.dev.yaml`, development only (`XEN_COMPOSE_DEV=1 scripts/docker.sh ...`; read its warning first). The host needs only Docker with Compose v2, the `xe` kernel driver (Linux 7.0+) and `/dev/dri` (no oneAPI), so this is also the supported route on **Ubuntu 24.04** hosts (where `glibc 2.39` cannot install oneAPI 2026.2 apt packages directly):

```bash
# Start server in detached mode
scripts/docker.sh up -d server

# View server initialization logs
scripts/docker.sh logs -f server

# Stop server and release Level Zero handles
scripts/docker.sh down
```

To reuse pre-fetched locked PPA `.deb` files during a container build (Podman only, as `docker build` has no `--volume`), pass `--build-arg XEN_DEPS_DEBS=/debs --volume /path/to/locked-debs:/debs:ro` to `podman build -t xenithium:beta -f docker/Dockerfile .`. This covers only the locked PPA `.deb` files; the Ubuntu and Intel apt packages in the same stages still need network access (or a local apt mirror). See [docs/install.md](install.md).

</details>

---

## 🌐 OpenAI-Compatible API

Xenithium serves as an immediate drop-in replacement for OpenAI API clients.

| Endpoint | Method | Capabilities |
| :--- | :---: | :--- |
| `/v1/chat/completions` | `POST` | Multi-turn chat, SSE streaming, reasoning output (`reasoning`), tool calling |
| `/v1/completions` | `POST` | Raw text completions |
| `/v1/responses` | `POST` | Stateless structured responses, instructions, and function execution |
| `/v1/messages`, `/v1/messages/count_tokens` | `POST` | Anthropic Messages API (stateless): text, images, tool use, streaming, thinking blocks; `x-api-key` or Bearer key |
| `/v1/models` | `GET` | List currently loaded active model |
| `/health`, `/version`, `/metrics` | `GET` | Readiness check (`503` while startup prefix-cache pinning / warm-up runs, `200` once ready), build commit hash, real-time Level Zero metrics |

### Example: Tool Calling & Reasoning

With `tool_choice: "none"` the tools are left out of the prompt (Qwen4 and Qwen3.8), so the model answers in text; before rc4 the tools were still shown, the model could write a call, and the reply came back empty (reported in nxtlvlyt/b-line issue #10). A call the model writes inside its thinking block is now returned when the request has tools.

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "flint",
    "messages": [
      {"role": "user", "content": "What is the status of node #4?"}
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_node_status",
          "description": "Fetch current status of a cluster node",
          "parameters": {
            "type": "object",
            "properties": {"node_id": {"type": "integer"}},
            "required": ["node_id"]
          }
        }
      }
    ]
  }'
```

*Vision input:* Enable with `XEN_VISION=1`. Accepts base64 `data:` and HTTP URLs for images, or video files parsed directly via FFmpeg (`XEN_VISION_FFMPEG`).

*Thinking toggle:* Chat requests accept top-level `"enable_thinking": true|false` (same meaning as `chat_template_kwargs.enable_thinking`; if both are sent, `chat_template_kwargs.enable_thinking` wins), as well as `"reasoning_effort": "off"`.

---

## 📚 Documentation Index

| Guide | Description |
| :--- | :--- |
| 🔌 [Connect Your Tools](connect.md) | Connect Codex CLI, OpenCode, Cline, Continue, Open WebUI, Claude Code (via proxy), Python, and `curl` |
| 🚀 [One-Command Installer](install.md) | `scripts/install.sh` steps, flags, Web UI, day-2 updates, and LAN access |
| 🤖 [Opt-In Agent & Workspace Tools](agent.md) | Jailed workspace file tools with Plan (read-only) and Ask (approve diffs) modes; off by default |
| 🌐 [Agent Web, Skills & MCP](agent-web.md) | SSRF-safe web fetch/search, read-only `SKILL.md` skills, stdlib MCP client; off by default |
| 🩺 [Troubleshooting](troubleshooting.md) | Slow speeds, PCIe link widths, kernel 7.0 `xe` resets, containers, RAM, and WSL2 |
| 📖 [Model Setup Guide](models.md) | Checkpoint layouts, directory structures, and downloading steps |
| 🧠 [Muse-Glimmer GPU Preview](muse-gpu-preview.md) | Muse-Glimmer-1.5-30B on one Arc Pro B70: 1,370 tok/s prefill, 24 tok/s decode, XMX W4-g32 kernels, bf16 KV |
| 🧠 [NemoChonk GPU Preview](nemo-gpu-preview.md) | Mistral 5 Nano (NemoChonk-95B-A7B-Preview) on 2 x Arc Pro B70/B60: 999 tok/s prefill, 66 tok/s decode, XMX kernels, MTP |
| 🧠 [NemoChonk CPU Preview](nemo-cpu-preview.md) | Mistral 5 Nano on the CPU: one command, ~0.3–0.4 s/token, parity, limits |
| ⚙️ [Server Environment & Flags](server-env.md) | Complete reference of environment variables, CLI flags, and tuning parameters |
| 🖥️ [Launcher TUI Guide](launcher.md) | Interface navigation, diagnostics, and real-time monitoring |
| 🧩 [LoRA Adapter Support](lora.md) | Loading runtime LoRA adapters on dense architectures |
| 🎯 [Swift-1.5 27B Tuning](qwen38-27b/recommended-settings.md) | Measured high-performance flags per use case |
| ⚡ [Qwen3.8 Flash-Next Tuning](qwen38-flash-next/recommended-settings.md) | Measured 4-card high-throughput configuration |
| 📊 [Benchmarking Manual](bench-guide.md) | Running synthetic and standard benchmark suites |
| 🔬 [Benchmark Reference](bench.md) | Metric computation formulas, concurrency sweeps, and scenarios |

---

## 🗂️ Repository Architecture

```
xenithium-repo/
├── include/xenithium/       # Public C++ headers
├── src/
│   ├── arch/                # Architecture definitions (qwen35, qwen38, flint, llama)
│   ├── kernels/             # SYCL & ESIMD kernels (gemm, attention, moe, comm, drafter)
│   ├── model/               # Model weights loaders, safetensors, placement
│   ├── rt/                  # Level Zero hardware runtime & multi-GPU TP fabric
│   ├── core/                # Batching scheduler, prefix cache, speculative engine
│   ├── server/              # High-concurrency HTTP/REST server & SSE streaming
│   └── text/                # Native Tokenizer, Unicode tables, Jinja parser
├── tools/
│   ├── server/              # xenithium-server entry point
│   ├── launch/              # TUI launcher binary
│   └── bench/               # xenithium-bench benchmarking suite
├── docs/                    # Architectural guides, benchmarks, and references
├── docker/                  # Dockerfile and dependency manifests
└── scripts/                 # Automation scripts (install, build, launch, test)
```

---

## 📄 Licence & Attribution

**B-Line** is licensed under the **Apache License, Version 2.0** (see [LICENSE](../LICENSE)).<br>
B-Line is an extensively modified fork originally based on [Xenithium](https://github.com/Niluthon/Xenithium) by **Niluthon** (Apache-2.0, upstream commit `ab8e45b8`); upstream copyright and modification notices are preserved in [NOTICE](../NOTICE). Not endorsed by Niluthon or any model creator.

> *Third-Party Models:* Model weights, drafters, and LoRA adapters referenced in this repository are subject to their respective creators' third-party licenses. B-Line does not distribute weights or modify upstream licensing terms. Verify all model terms prior to deployment.

---

## Qwen4-35B-A3B on Intel Arc Pro B70 (B-Line)

![Qwen4-35B-A3B on Intel Arc Pro B70: 439 tok/s for 1 user on 2 cards (439-443 over runs), 322 tok/s median for 1 user on 1 card (141 with the drafter off), 1,122 tok/s total for 16 users on 2 cards, and a 1M-token prompt tested on 2 cards](images/hero.png)

**Credit:** Xenithium is Niluthon's engine (Apache-2.0); this repository is our Qwen4 port and patches on it. The
DFlash2 drafter is RadixArk's ([Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2); not
included here; its page now lists Apache-2.0, checked 8 Dec 2026). Qwen4-35B-A3B is Qwen's (Apache-2.0). No weights are shipped.

| | 2 cards | 1 card |
|---|---:|---:|
| 1 user, decode | 439-443 tok/s | 334 tok/s |
| 16 users at once, total | 1,122 tok/s | 773 tok/s |
| longest prompt tested | 1M tokens | 192K tokens |
| 1 user, drafter off / on (one card, 18 runs, same text) | | 141 / 322 tok/s (median) |

4-bit experts, int8 dense weights, int8 / int4 KV cache, 16 slots, 1M context, vision on, measured 4 Dec 2026 on
2 x Arc Pro B70 with Intel compute-runtime 26.44.

*Which run is which:* the table, the picture above and the cookbook figures (439-443 / 1,122) are from our early hand-started measurements on the first Qwen4 build. For rc3 the same-script re-measure on the unified engine reads 440 tok/s (2 cards) and 323 (1 card) for one user, against 432 and 322 for rc2's own chart run; the rc2 card gate read 1,060 for 16 users on 2 cards (a busier box than the hand-started run) and the rc3 gate 1,123 against rc2's 1,119. Treat these as the same speed, not a gain.

**Against upstream Xenithium v0.1.0** (Niluthon's release of 8 Dec 2026, run on the same two cards, same day, same checkpoint and drafter, one bench binary): on pure writing Qwen4 on 2 cards is tied with upstream at 1-16 users; on normal answers B-Line is tied at 1-2 users and 3-8 % behind at 4-16 users (the larger of 3 % and the run-to-run spread decides "tied"); with upstream's context set to 1M tokens, as ours is, normal answers read 5.9 % behind at 4 users, tied at 8 and 3.6 % behind at 16. Each side ran its own thinking setting, so the normal-answers rows are not a like-for-like thinking comparison. We do not claim to be faster there.

**Optional drafter for agent and tool work: DBlaze-FT** ([nxtlvltech/DBlaze-FT-Qwen4-35B-A3B](https://huggingface.co/nxtlvltech/DBlaze-FT-Qwen4-35B-A3B), weights on Hugging Face, none here). It is a retrain of RadixArk's `Qwen4-35B-A3B-Dflash2` base drafter (Apache-2.0) on answers from the Qwen team's Qwen4-35B-A3B models to NVIDIA's public datasets (Nemotron-Agentic-v1 and Nemotron-Post-Training-Dataset-v2, CC BY 4.0). Same folder layout, same `config.json`: download it and set `DRAFTER=` (`XEN_DRAFTER_MODEL`); `--drafter-feat-tap 1` is required (the serve scripts pass it). Measured with BottleCap's ThinkingCap int4 checkpoint on 2 x B70, one user, it decodes about 15 % faster on agent conversations (314 to 361 tok/s) and 17 % on tool calls (335 to 392), 6 % on short thinking-off replies, and at the same speed on chat, code, maths and prose with thinking on and on sampled benchmark text; on stock Qwen4 and Swift agent work gains 11 % and 8 %. Re-measured on rc9 with the method of the speed charts (mostly thinking-off chat, code and maths), it reads -1 % to +3 % against RadixArk's drafter on 1 and 2 cards, within noise. Replies are identical. RadixArk's drafter stays the default. Other engines load it as-is but need the same feature tap for this speed-up (not measured there). Tables and steps: [docs/drafting.md](drafting.md#dblaze-ft-a-drafter-tuned-for-agent-and-tool-work-optional).

### 12 GB and 16 GB cards (experimental)

Qwen4 also runs on one 12 GB or 16 GB Arc card (B580, Pro B50) by keeping most experts in host RAM, with the DFlash 2 drafter on: `scripts/install.sh --small-cards`, or `SMALL=12|16 scripts/b70/serve-smallcard.sh`. **Measured on a 32 GB Arc Pro B70 capped to each class's memory (not on a native small card):** 16 GB class 152-270 tok/s for one user depending on the text (210 on a mixed benchmark, peak VRAM 15.6 GiB), 12 GB class 101-159 tok/s (137 mixed, peak 11.6 GiB), answer quality 97.1 % on our test set, the same as the uncapped card. A native B580 or Pro B50 has less memory bandwidth than a B70, so expect lower speeds there; reports welcome. The idea of running this model on small cards with experts in host RAM is Xe Serve's (Apache-2.0). Details, the VRAM budget and the host RAM needed (about 45 GiB): [docs/SMALLCARD.md](SMALLCARD.md).

- [docs/connect.md](connect.md): connect Codex CLI, OpenCode, Cline, Continue, Open WebUI, Claude Code (via proxy), Python, and `curl` to B-Line's OpenAI-compatible API and key file.
- [docs/install.md](install.md): `scripts/install.sh`, one command from a fresh box to a served model (1-8 cards).
  Day-2: `scripts/bline-ctl.sh update` upgrades transactionally (stages the new engine first, smoke-tests it, rolls
  code, engine binaries and the running stack back on any failure); `check-settings` / `reset-settings` handle the
  saved settings. See [docs/install.md](install.md), "Updating B-Line" and "Resetting saved settings".
- [docs/troubleshooting.md](troubleshooting.md): slow with many users, slow first token, x1 in `lspci`, chipset slots, kernel, containers, RAM, installer problems.
- [docs/b70-cookbook.md](b70-cookbook.md): build, bake, serve on 1 or 2 cards, bench, every result, known limits (the manual path).
- [docs/drafting.md](drafting.md): the DFlash2 drafter, our loader / feature-tap / serving changes around it,
  acceptance, numbers with it on and off, its licence (Apache-2.0) and download.
- [proof/PROOF.md](../proof/PROOF.md): the one-card numbers with raw stream logs and a script to recompute them.
- [scripts/b70/](../scripts/b70): the cookbook's scripts. [UPDATES.md](../UPDATES.md): later results, newest first.

![Drafter on vs off on one Intel Arc Pro B70, tokens per second: chat 249 vs 141, code 377 vs 141, maths 419 vs 141, story 186 vs 141; median of all 18 runs 322 vs 141, with the same text either way](images/drafter-on-off.png)

The full proof image, with the greedy rows, min-max ranges and the one-card evidence: [proof/proof.png](../proof/proof.png).

The images above are the 4 Dec 2026 results. Our later rc2 two-card numbers per prompt are in [Our rc2 two-card chart](#our-rc2-two-card-chart-8-dec-2026).

### 8-bit experts (`--bits 8`)

An optional build with the routed experts in int8 (one scale per output row, bf16 activations) instead of 4-bit:
answers closer to the BF16 model, at some speed and half the KV room. 2 cards per copy are recommended; one card works at about 152 tok/s for one user (186 tok/s together for 4 users, 171 for 16; measured 10 Dec 2026; 4-bit on one card: 334). The pre-baked files:
[nxtlvltech/Qwen4-35B-A3B-B-Line-int8](https://huggingface.co/nxtlvltech/Qwen4-35B-A3B-B-Line-int8) (about 60 GB).

```bash
scripts/install.sh --bits 8
```

Measured on our box: 2 x Arc Pro B70, 5 Dec 2026, both builds in one session while other servers ran on the box's
other cards (so the 4-bit speeds are below the table above).

| | 4-bit | 8-bit |
|---|---:|---:|
| 1 user | 424 tok/s | 364 tok/s |
| 4 users at once, total | 675 tok/s | 595 tok/s |
| 16 users at once, total | 839 tok/s | 801 tok/s |
| KL to the BF16 model (lower is closer) | 0.0445 | 0.0272 |
| Same top token as the BF16 model | 92.0 % | 94.5-94.8 % |
| Question bank / coding set | 253 / 315, 87 / 108 | 253 / 315, 86 / 108 |
| KV room on 2 cards | 3,406,656 tokens | 1,853,568 tokens |

Details: [docs/qwen4-quant.md](qwen4-quant.md#q8-experts-option) and [docs/install.md](install.md).

### Our rc2 two-card chart (8 Dec 2026)

Our own run on the rc2 build, same script and prompts as the 4 Dec chart (`reproduce.sh`): 1 user, 512-token answers,
thinking off, 3 runs per row, int4 model, RadixArk's DFlash2 drafter on. Speed is completion tokens over the time from
first to last content chunk, timed by the client from the raw stream. Box: 2 x Arc Pro B70 on our EPYC server in x8 PCIe
slots (the #1 tester's 503 below was on x16 slots). Median of 3 runs, min-max in brackets.

| Prompt | 2 cards, rc2, tok/s | 1 card, rc2, tok/s |
|---|---:|---:|
| Code, temperature 0.6 | 552 (510-590) | 380 |
| Code, greedy | 531 | 429 |
| Maths, temperature 0.6 | 552 (547-612) | 424 |
| Chat, temperature 0.6 / greedy | 342 / 344 | 254 / 268 |
| Prose story, temperature 0.6 | 255 | 190 |
| All 18 runs, median | 432 | 322 |

Drafter off, same runs: 191 on 2 cards, 142 on 1 card. The 1-card numbers are unchanged from 4 Dec (median 322).
These are numbers from one box and one script, not a comparison with other setups.

### Replications

Testers have re-run this port on their own machines. The numbers are theirs, from their own runs, as posted in
the issues (#1's second run in its follow-up on r/LocalLLM; the single B60 on r/IntelArc, added with the tester's OK; the two single-B70 rows from public Reddit posts).

| Setup | Cards | Kernel | 1 user, tok/s | 16 users, total tok/s | Prompt read, tok/s | Issue |
|---|---|---|---|---|---|---|
| WRX80 / EPYC workstation, x16 slots, runtime 26.44, oneAPI 2026.2 in Docker | 2 x Arc Pro B70 | 7.0.0-44 (Ubuntu stock) | 503 at `e703e6c` with the `serve-2card.sh` defaults (407 on an earlier build, `6e43f18`) | 1,105 at `e703e6c` (1,223 on `6e43f18`) | 11,300 / 11,300 / 11,060 at 8K / 32K / 128K with the prompt-read switches (9,240 / 9,250 / 8,760 without) | [#1](https://github.com/nxtlvlyt/b-line/issues/1) |
| EPYC 7302, runtime 26.44.40734.8, oneAPI component layout, icpx 2026.2.1 | 2 x Arc Pro B65 (32 GB) | 7.0.0-44 (Ubuntu 26.04.1 stock) | 328 (172 with the drafter off); one card 263 (130 with the drafter off) | 931 | 7,700-8,100 flat from 2K to 128K | [#2](https://github.com/nxtlvlyt/b-line/issues/2) |
| Ryzen 7 9700X, X870 board, runtime 26.44.40734.8, oneAPI 2026.2, published int4 model (`52ea655`), prompt-read switches off, one slot at 258K | 2 x Arc Pro B60 (24 GB) | 7.0.0-44 (Ubuntu 24.04.5) | 332 (agent mix 319) | not run (one slot) | 6,000-6,800 from 2K to 128K | [#4](https://github.com/nxtlvlyt/b-line/issues/4) |
| Ryzen 9 9950X3D, Docker image, runtime 26.44.40734.8 | 1 x Arc Pro B60 (24 GB) | 7.0.0-44 (Ubuntu 24.04.5) | 201 | 273 | 3,164 at 64K | r/IntelArc |
| Ryzen 5 5600 desktop, 46 GiB RAM, card also drives the display, built from source, `serve-1card.sh`, 1M pool / 16 slots | 1 x Arc Pro B70 (x16) | 7.0.0-34 (Ubuntu 24.04.5) | 217-370 by task (temperature 0); ~300 in a long agent session at 40-80K context | not run | 5,926 at ~10K, 5,552 at 134K | [#5](https://github.com/nxtlvlyt/b-line/issues/5) |
| HP Z6 G4 workstation, Xeon Gold 6230R, 192 GB DDR4-2933, PCIe 3.0 x16 to each card, runtime 26.44.40734.8 (unpacked), oneAPI 2026.2.1, 8-bit model, `serve-2card.sh` (1M context, 16 slots), thinking off | 2 x Arc Pro B70 | 7.0.0-44 (Ubuntu 26.04) | 400 (175 with the drafter off; `reproduce.sh` median 331 over 18 runs, 217-516) | 829 (554 at 4 users) | 10,300-10,400 from 8K to 64K | [#9](https://github.com/nxtlvlyt/b-line/issues/9) |
| i5-14400, Proxmox VM with GPU passthrough, 256K, one slot | 1 x Arc Pro B70 | Ubuntu 26.04 (VM) | chat 227, code 314, maths 502, agent 269 (136 with the drafter off, flat to 258K) | not run (one slot) | 6,690 at 8K to 5,621 at 258K | Reddit |
| AMD EPYC 9115 (16 cores), 128 GB, Proxmox VM (12 cores, 64 GB) with PCIe passthrough of both cards | 2 x Arc Pro B70 (ASUS) | Ubuntu Server 26.04 (VM) | 451 (agent mix 424) | 1,210 (89.9 each) | 11,587-12,062 flat from 2K to 128K | [#20](https://github.com/nxtlvlyt/b-line/issues/20) |
| Core Ultra 7 270K Plus, 94 GiB, cards on different PCIe root complexes (host-staged TP2), runtime 26.40, b-line v1.0.0, Qwen4-35B-A3B int8 experts, drafter off | 2 x Arc Pro B70 | 7.0.0-44 | 173 (4 users 426, 8 users 461) | not run | 6.0K; 164 tok/s at 32K depth; 1M-token prompt: 338 s to the first token, 131 tok/s after it, needle at 35 % found | [#30](https://github.com/nxtlvlyt/b-line/issues/30) |

Quality checks: 34/34 on #1, #2 and #4, 34/34 on #20, 34/34 in 10 of 10 reruns on #9 (5 with the prefix cache off, 5 with it on and warm; one earlier 33/34 with the cache on is being looked into), 33/34 on the single B60, 107/107 of the Proxmox tester's own checks (99/99 repeat runs byte-identical). On 24 GB cards all experts fit on two cards; one card holds fewer, so speed drops more. #1's prompt-read numbers with the switches are within 0.3-1.9 % of ours on x8
slots, and on kernel 7.0.0-44 `XEN_UNCOMPRESSED=none` changed nothing in #1's control run (no driver compression there).
Their setup snags led to the script fixes in [UPDATES.md](../UPDATES.md) (5 Dec).
Tried it on another card or board? Please open an issue with your hardware, kernel, runtime and `xenithium-bench` output.

---

## Qwen3.8-Flash-Next on Intel Arc Pro B70 (B-Line)

**Credit:** Xenithium is Niluthon's native C++20 / SYCL / ESIMD inference engine (Apache-2.0); B-Line is our unofficial
modified fork on top of it. **Qwen3.8-Flash-Next** is Qwen's model. The public W4A16 int4 checkpoint is Intel's
([Intel/Qwen3.8-Flash-Next-W4A16-AutoRound](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)).
The checkpoint (181.2 GB, revision `4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`) is under the Qwen community licence
(`qwen-community-1.0`). Speculative decoding uses the third-party **DFlash 2** drafter by **Inco AI**
([`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2), Apache-2.0, revision
`a22a1744e85c17364dcc54a6a420af7135d4c7f6`); B-Line **never re-hosts** any drafter or third-party weights — the installer
downloads directly from Hugging Face to your disk and checks every large file against a pinned sha256 list.

Community reports with other inference engines see roughly **~85 tok/s on 1x Arc Pro B70** and **under 150 tok/s on
4 cards**. On **4x Arc Pro B70 in one PCIe root complex**, B-Line measured **~250 tok/s for 1 user on normal answers (311 on pure writing) / 746 tok/s for 16 users together / 935
tok/s for 64 users together** (8 Dec 2026: all 58.03 GiB of symmetric int4 experts in VRAM, `int8-v4` KV cache, DFlash 2
drafter, 64 slots). The 746 / 935 figures are from our earlier preview card gate (8 Dec); the 1-user figures are medians of the 8 Dec parity run, taken while other jobs
kept the box busy. The rc3 gate (8 Dec 2026, Eastern) read 247 tok/s on normal answers and 310 on pure writing, about even with the previous build. An earlier build of ours read 298 tok/s for 1 user on a quiet box (7 Dec). Greedy output is identical to our production build (8 of 8 prompts). The rc4 gate (8 Dec 2026, Eastern; run on the build before the small-card code was added) read the same as rc3 within 2 % at 1, 4 and 16 users, normal answers and pure writing (one user, normal answers: 249 and 243 tok/s on two rc4 boots against 242 on rc3's one usable boot; 16 users 690-710 against 695). **Against upstream Xenithium v0.1.0** run on 4 cards the same day (rc3 build, ratios of total tok/s): normal answers 1.37-1.53 times upstream's at 8 and 16 users, pure writing 1.40 times at 16 users, and within noise at 1-4 users except pure writing at 2 users (about 6 % behind); each side ran its own thinking setting, so the normal-answers rows are not a like-for-like thinking comparison. Qwen3.8-Flash-Next is included in B-Line 1.0.0.
