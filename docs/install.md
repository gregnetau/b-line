# One-command install

<sub>Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).</sub>

`scripts/install.sh` takes an Ubuntu 26.04 machine with 1 or more Arc Pro B70 / B65 (32 GB) or B60 (24 GB) cards to a running
Qwen4-35B-A3B with an OpenAI API, in one command. It is the [cookbook](b70-cookbook.md) path, scripted: it calls the same
`scripts/b70/` scripts and adds nothing of its own to the engine.

**Credit:** B-Line, built on Niluthon's Xenithium. The DFlash2 drafter is RadixArk's (Apache-2.0 on its page): the
installer downloads it from their page to your disk and never re-hosts it. Qwen4-35B-A3B is Qwen's.

**Status:** tested on fake machines (fake PCI tree, fake downloads, fake build and servers: `tests/install/`), and run
once for real (5 Dec 2026) on two Arc Pro B70 cards of our 12-card box, which serves other models on its other cards
(`--pci` two cards, `--share-host`, existing model files with `--model-dir`). Steps 1-5 with `--no-serve`: checks 3 s,
driver download and unpack 4 s, build with the host tests 9 min 21 s (16 jobs; on that 5 Dec build 30 of 31 host tests
passed before `thinking-budget-host` was fixed — all host gates pass in the current build), model and drafter found and checked in 1 s. Steps 6-7 then ran on the same
two cards. Every number below was measured on our box, with the same bench and settings (xenithium-bench, concurrency,
thinking off) as our hand-started server on those two cards:
- One 2-card copy answered `/health` 26 s after its start. The smoke test passed, and requests without the key or with
  a wrong key got 401. Greedy output was identical to our hand-started server on 3 prompts. Speed: 1 user 438 and 421
  tok/s, 4 users 767, 16 users 1,077; our hand-started server: 443, 786 and 1,122. That is 1-5 % lower; the copy ran at
  the lowest CPU priority on 30 host threads.
- `--copies-of 1` started two 1-card copies behind the router. Each conversation stayed on one copy. After a `kill -9`
  of one idle copy, the router kept answering: 275 of 276 requests got 200, and the one sent into the dying copy got 502
  (by design, a request a copy already took is never sent twice). The supervisor started the copy again after
  `BLINE_RETRY_MIN` (60 s).
- Speed through the router: 1 user 333 tok/s, the same as one copy on its own (296 before the router turned Nagle off;
  see CHANGES.md); 16 users 1,217-1,255 and 32 users 1,557-1,570 (2 runs; the estimate below said about 1,550).
- `--uninstall` removed only what the installer had added. The model folders kept every file with the same size and
  time, and the files of the other server already on the box were unchanged.

The cookbook's manual steps are what we measured; this script is the same steps in order.

```bash
git clone https://github.com/nxtlvlyt/b-line && cd b-line
scripts/install.sh --dry-run     # shows every step and changes nothing
scripts/install.sh               # asks before each download and each sudo step
```

Run it as your own user, not with sudo: it asks for sudo itself for the few steps that need root, and refuses to run as
root.

Windows 11: `install.sh` sets up native Linux only (under WSL2 it stops and says so); run B-Line with Docker under WSL2
instead: [wsl.md](wsl.md).

### Which model: the table in step 1

After it has found the cards (how many, B70 / B65 / B60 or a small card) and the free RAM, step 1 shows what this
installer can set up on them and how fast each runs, **measured, with who measured it and where it is written**:

```
Models this installer can set up on 1 x Arc Pro B60, 120 GiB RAM free. Speeds are measured (the source is named), never estimated:
   #   model                      cards/copy  copies   fits               1 user         many users               measured by (source)
   1   Qwen4-35B-A3B 4-bit        1           1        yes                201-264 tok/s  273 tok/s at 16 users    testers (r/IntelArc; issue #6 on xenithium-bench quick) (README.md tester table; docs/b70-cookbook.md (#6, ufaf0052))
   2   Qwen4-35B-A3B 8-bit        1           1        yes                not measured
   3   Qwen3.8-Flash-Next 4-bit   1           1        needs 32 GB cards  not measured
   Also shipped as presets, set up with scripts/bline-ctl.sh models install <id> (not by this installer), 1 user:
     ...
  ok    model: #1, Qwen4-35B-A3B 4-bit, 1 card(s) per copy (the default: the fastest measured that fits)
```

- The speeds come from `scripts/data/expected-speed.json`: every figure is quoted from the README, the cookbook or a
  doc named in its row, and `tests/install/test-recommend.py` checks that every number is still in that document. A
  model, card count or card type nobody measured reads **not measured**; mixed card types read **not measured (mixed
  cards)**. Nothing is scaled or guessed.
- "fits" uses the installer's own rules: Qwen3.8-Flash-Next needs 32 GB cards, the 10-16 GB cards take only the 4-bit
  model on one card each, and the RAM per copy is the installer's (29 GiB for Qwen4, 3 GiB with the low-RAM settings,
  59 GiB for an 8-bit copy on one card, 32 / 48 / 64 GiB for Qwen3.8 on 4 / 2 / 1 cards).
- The default is the fitting choice with the highest measured 1-user speed. On every layout the installer knew before,
  that is what it installed before (Qwen4-35B-A3B 4-bit, copies of 2 cards). In a real run on a terminal it asks
  (Enter takes the default); with `--yes`, `--dry-run`, no terminal, or your own `--model` / `--bits` / `--copies-of`,
  it does not ask, and your flags decide.

### One 24 GB card

On an Arc Pro B60 (24 GB) the installer writes its 24 GB settings into `copies.env` (`XEN_CONTEXT=131072 XEN_SLOTS=4
XEN_KV_POOL_TOKENS=262144 XEN_RESERVE=1.6 XEN_VISION=0`; issue #6). For one card started by hand there are two presets,
picked by name only:

```bash
PRESET=qwen4-35b-a3b-24gb CARD=0 DRAFTER=~/models-qwen4/Qwen4-35B-A3B-Dflash2 scripts/b70/serve-1card.sh
PRESET=qwen4-35b-a3b-24gb-vision ...     # the same with image input
```

| preset | context and KV pool | vision | hot experts (a ceiling) | where the numbers come from |
| --- | --- | --- | --- | --- |
| `qwen4-35b-a3b-24gb` | 131,072 tokens (one pool, ~1.1 GiB), 4 slots | off | 9,500 of 10,240 | native B60, 262K pool: the engine kept 9,051-9,182 (issue #6, two testers); WSL2 B60 at 128K: 9,500 worked, all 10,240 ended in `DEVICE_LOST` (r/IntelArc) |
| `qwen4-35b-a3b-24gb-vision` | the same | on (~0.9 GB) | 8,500 | WSL2 B60 with vision on: 8,500 safe (r/IntelArc) |

Both keep `XEN_RESERVE=1.6`, the DFlash 2 drafter (from `serve-1card.sh`) and the recorded hot-expert ranking (about
700-1,200 experts stay in host RAM, so which ones are hot matters). The hot count is a ceiling: the engine keeps the
smaller of it and what fits, and says so in its log. Speed on one B60 (tester reports, not ours): 201 tok/s for one user
and 273 for 16 together (r/IntelArc), 248-264 tok/s on `xenithium-bench run --suite quick` (issue #6). Not measured with
these exact presets yet. A 32 GB host: add `XEN_PLE_RESIDENT=0 XEN_PREFIX_CACHE_GIB=3` ("Low-RAM hosts" below). The Arc
Pro B65 is a 32 GB card: it takes the normal settings.

## Qwen3.8-Flash-Next (`--model qwen38`)

Full hardware, PCIe topology, expected speeds, settings, and model-download plan: [docs/qwen38.md](qwen38.md).

- **Default layout:** 4 cards per copy (`--copies-of 4`, `XEN_SLOTS=64`, all 58.03 GiB of experts in VRAM) whenever 4 or more 32 GB cards are selected; automatically chooses 2-card (`--copies-of 2`, 16 slots, cold experts in RAM) on 2–3 cards or 1-card (`--copies-of 1`, 4 slots, cold experts in RAM) on 1 card. On 5–7 cards with `--copies-of 4`, leftover cards stay unused rather than mixing a full-VRAM 4-card copy with slower RAM-expert copies behind one router.
- **PCIe link check (a warning only):** `check-pcie-topo.py` also reads each card's link width and its bridges' (see [qwen38.md](qwen38.md) "PCIe link check"); `scripts/start-server.sh` runs it and prints a warning when a card runs below its link width or hangs off a narrower link such as the chipset's. It never changes anything or stops a start.
- **PCIe root-complex safety check:** Before installing or serving any multi-card Qwen3.8 copy, the installer runs `scripts/b70/check-pcie-topo.py` (Linux sysfs `pciDDDD:BB` matching `src/util/transport.cpp`, with `lspci -Dtv` fallback):
  - **All cards in one root complex:** selects direct P2P (`XEN_P2P_MODE=peer`) for full ~250 (1 user, busy box) / 746 / 935 tok/s speed.
  - **Cards split across multiple root complexes (or unknown topology):** with default `--p2p auto`, prints a clear warning and **automatically switches to host-staged mode (`XEN_P2P_MODE=host`)** so cards never issue cross-RC peer BAR writes that can trigger AMD EPYC Data Fabric sync floods / hard resets. If 4 cards on a larger machine share one root complex, it prints the exact `--pci ...` command to select them.
  - **Explicit `--p2p peer` across root complexes:** refused (STOP) unless you also pass `--unsafe-cross-rc`.
  - **Resident PLE in host-staged mode:** when `XEN_P2P_MODE != peer` and at least 96 GiB free RAM per copy is available, the installer automatically enables `XEN_PLE_RESIDENT=1` (as recommended by [docs/transport.md](transport.md)).
- **Model-download plan:**
  - **Phase 1 (now):** Downloads `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` (181.2 GB) into `<target>.part`, validates its structure and checks every large file against the pinned sha256 list `scripts/data/qwen38-model.sha256`, and renames atomically into place. No local bake needed (step 5 skips straight to optional card clocks). Downloads the third-party DFlash 2 drafter directly from Hugging Face (never re-hosted; `--no-drafter` skips it).
  - **Our own checkpoint:** B-Line's int4 checkpoint `nxtlvltech/Qwen3.8-Flash-Next-B-Line-int4` is on Hugging Face; download it yourself and give the folder to `--model-dir` (the installer finds it by its content and warns that its files are not in the pinned Intel checksum list).
- **RAM and disk:** Minimum free host RAM per copy: **32 GiB** (TP4, or >= 96 GiB for `XEN_PLE_RESIDENT=1` in host-staged mode), **48 GiB** (TP2), **64 GiB** (TP1). Disk: ~169 GiB (181.2 GB) for the Intel AutoRound checkpoint + ~1 GiB for the drafter + 5 GiB margin.


## The steps

Each step prints one status line, is safe to run again, and is remembered in `~/.local/share/bline/state`. If a step
fails, fix the line marked `STOP` and run the same command again: finished steps are skipped.

| # | Step | What it does | Needs |
|---|---|---|---|
| 1 | checks | OS, kernel (7.0 or newer, `xe` driver), the cards (by PCI id: B70 `e223`, B65 `e222`, B60 `e211`; 24 GB B60 cards are accepted with a plain note about the smaller KV pool and fewer hot experts on 1 card; `--pci` picks exact ones), slot link at the root port, access to `/dev/dri/renderD*` (the render group), RAM, memlock hard limit (warns if under 24 GiB so the 21 GB PLE table can be `mlock`ed), disk (a download that stopped half way counts what it has), Docker or host mode, free cards (no other program has their render node open), other GPU programs on the machine (a `xenithium-server` B-Line did not start, or any program with another card open: a stop unless `--share-host`), free ports. Every miss gets a plain explanation. | nothing changed |
| 2 | runtime | Intel compute-runtime 26.44.40734.8 + IGC 2.43.9 + gmmlib 22.10.2 unpacked into `~/neo-26.44.40734.8` by `scripts/b70/get-neo-26.44.sh` (sha256 checked, not installed system-wide). Compile tools (cmake, ninja, git, a C++ compiler). Level Zero loader: the system one when its headers are there too (`libze1` + `libze-dev`), else built from source into `~/ze-loader-1.34.0` (`build-ze-loader.sh`). oneAPI 2026.2+: found automatically (newest `>= 2026.2` umbrella or component layout, or the folder `XEN_ONEAPI` names: an umbrella folder, or a conda / pip environment with `bin/icpx` and `lib/`); oneDNN's library and its headers are checked too (a conda environment often has `libdnnl.so` without the headers: point `XEN_DNNL_ROOT` at a oneDNN 3.13+ install). If oneAPI is missing, it explains how to get it from Intel's apt repository and offers to run `scripts/install-deps.sh` (see "What needs root"). | downloads (asked); sudo only for oneAPI or build tools (asked, with the reason) |
| 3 | build | Compiles with oneAPI and runs the CPU tests (`scripts/b70/build.sh --test`, log in `~/.local/share/bline/logs/build.log`), **or**, when a prebuilt engine is pinned and built for exactly this NEO compute runtime and oneAPI release, downloads and verifies that instead (see "Prebuilt engine"). `--build-from-source` always compiles. | 10-20 minutes compiling; a download otherwise |
| 4 | model | Finds model files by content (see `--model-dir`), else by default downloads our pre-baked 4-bit model `nxtlvltech/Qwen4-35B-A3B-B-Line-int4` (about 45 GB) at a pinned revision (`--bits 8`: the 8-bit one, see "8-bit experts" below); with `--from-source`, or while no revision is pinned in `install.sh` (it then says so and does this), it downloads `Qwen/Qwen4-35B-A3B` at revision `849378c8db0d` (about 106 GB) and bakes it in step 5. The drafter `RadixArk/Qwen4-35B-A3B-Dflash2` at `cb9d9b218715` (0.8 GB) always comes from RadixArk's page. Everything is fetched by the native downloader `scripts/bline-fetch.py` (Python 3 standard library: no `pipx`, no `hf`); `--downloader hf` and `--from-source` use the Hugging Face CLI instead. Downloads resume; every file is checked against `scripts/data/*.sha256`, and a check that failed is run again on the next run (a bad file of its own download stops the install until you delete it; files you gave with `--model-dir` only get a warning). The pre-baked model is downloaded into `<model folder>.part` and used only after all of this holds: it has no links and no file that is not in `scripts/data/qwen4-35b-a3b-bline-int4.sha256`, its own `SHA256SUMS` is identical to that list, `config.json` has the 4-bit format this installer reads (`xenithium_bake` `autoround-gpu-public-q4-g128` or `rtn`, `ple_embedding_dtype` `int8`), this checkout contains the commit `ca440bc` that added the format (when it is a git checkout), and every file's sha256 matches. Then the folder is renamed into place, so a stopped or damaged download is never taken for a finished model. With a BF16 source or a baked model already on disk (`--model-dir`), nothing is downloaded for the model. | downloads (asked); `python3` only (the native downloader needs no `pipx` and no `hf` CLI; `--downloader hf` or `--from-source` needs the Hugging Face CLI installed yourself) |
| 5 | bake | Skipped with the pre-baked model. Otherwise `scripts/b70/bake.sh`: the 4-bit model, CPU only, about 4 minutes, about 80 GB of disk (`--bits 8`: `BITS=8`, about 2 minutes, about 107 GB). It never writes into a folder that holds another model. Then the card clock settings of cookbook 6b are shown and applied only if you agree, to the cards in use only (root, not permanent; a rerun after a reboot sets them again; the old values are saved once for `--uninstall`). | sudo only for 6b (asked) |
| 6 | serve | Makes the API key file, matches the cards to Level Zero numbers (and warns when a 2-card pair has no peer access), writes the layout, stops what an earlier run started and starts the copies through `scripts/bline-ctl.sh` (with one copy it also starts the web dashboard there, unless `--no-ui`), waits for each `/health`. A rerun with the same layout and every copy healthy restarts nothing. | |
| 7 | router + smoke test | With more than one copy, starts the router. Asks one question through it, checks that a request without the key is refused, prints the URL, the key file path and how to stop and start. | |

Disk: about 60 GB for the pre-baked model (45 GB download, spare room for the rename) plus 1 GB for the drafter. With
`--from-source`: about 190 GB when starting from nothing (106 GB source, 58 GB baked model, 21 GB work folder; the work folder can be
deleted afterwards). RAM: each server copy holds a 21 GB table in RAM and wants 8 GiB spare, so a box with 256 GB fits 11
copies; if RAM allows fewer copies than cards, the installer says so and leaves the last cards unused.

If something goes wrong, see [troubleshooting.md](troubleshooting.md).

## Flags

| Flag | |
|---|---|
| `--model qwen4\|qwen38` | Model to install: `qwen38` (Qwen3.8-Flash-Next, 4-card preset) or `qwen4` (Qwen4-35B-A3B, default). |
| `--dry-run` | print every action, change nothing (it still reads the machine) |
| `--yes` | yes to downloads and disk questions; never to sudo |
| `--sudo` | allow the root steps (oneAPI via `install-deps.sh`, build tools, card clocks) without asking each time |
| `--bits 4\|8` | the experts: 4-bit (default, 1 or more cards) or 8-bit experts (2 cards per copy recommended; 1 card works at about 152 tok/s; see "8-bit experts" below) |
| `--cards N` | use the first N cards (default all, at most 8; up to 16 if you ask, unmeasured) |
| `--pci LIST` | use exactly these cards, by PCI address, in this order: `--pci c3:00.0,cf:00.0` (or `0000:c3:00.0,...`; `lspci -D` lists them). Instead of `--cards`. A card that another program has open is refused. See "Beside other servers" below. |
| `--copies-of 1\|2\|4` | cards per server copy. `qwen4`: 2 (default with 2 or more cards) or 1. `qwen38`: 4 (default with 4 or more cards), 2 or 1 |
| `--p2p MODE` | (`qwen38`) Inter-card transport: `auto` (default: `peer` on one root complex, `host` across root complexes or unknown), `peer`, `host`, or `topo`. |
| `--unsafe-cross-rc` | (`qwen38`) Override the refusal of `--p2p peer` across multiple PCIe root complexes (reset risk). |
| `--slots N` | (`qwen38`) Concurrent request slots per copy (default `64` on 4 cards, `16` on 2, `4` on 1; capped at 16 on < 4 cards). |
| `--no-drafter` | (`qwen38`) Skip downloading the third-party DFlash 2 drafter and serve the main checkpoint alone. |
| `--model-dir PATH` | use files already on disk; give it more than once for files in several places. PATH and its sub-folders are searched by content: `config.json` with a Qwen4Moe architecture and every shard of its index (BF16 source), this port's 4-bit bake, or its 8-bit bake with `--bits 8` (`quantization_config` with `xenithium_bake` and the bits asked for, every layer's `experts-LNN` file, `trunk-*` and `ple-int8-*` files; another quantization is not used), or a DFlash architecture with its `model.safetensors` (drafter). Folder names do not matter; an incomplete folder is reported and skipped. Files you give are only read: never written into, never deleted. A download or the bake that would write into a `--model-dir` folder (or into an existing folder of yours inside one, such as a half-done download or bake) stops the install; point `--models-dir` elsewhere. |
| `--models-dir PATH` | where downloads and the baked model go: `PATH/src`, `PATH/qwen4-35b-a3b-w4` (or `PATH/qwen4-35b-a3b-w8` with `--bits 8`; default `~/models-src`, `~/models/qwen4-35b-a3b-w4` or `-w8`) |
| `--port N` | the port you use (default 8000) |
| `--host ADDR` | IPv4 listen address (default `127.0.0.1`; `0.0.0.0` opens it to the network, the key is then your only guard) |
| `--share-host` | other GPU programs (another `xenithium-server`, vLLM, ...) run on other cards of this machine: run beside them on B-Line's own cards. Off by default: without it the installer stops when it sees them. |
| `--small-cards` | EXPERIMENTAL: also accept 10-16 GB Battlemage cards (Arc B580 `e20b`, B570 `e20c`, Arc Pro B50 `e212`): one card per copy, the 12 or 16 GB preset, 4-bit model only, most experts in host RAM (about 45 GiB of RAM). Never run on a native card yet; speeds are estimates. Without the flag those cards are listed and left alone; Alchemist cards (A770 ...) are never used. See [SMALLCARD.md](SMALLCARD.md). |
| `--no-serve` | stop after step 5 (checks, runtime, build, model, bake): nothing is started. Busy cards and ports are only warned about, so the long steps can run while the cards still serve something else. Run again without it to serve. |
| `--from-source` | do not download the pre-baked model: download Qwen's BF16 originals (about 106 GB) and bake them here with `scripts/b70/bake.sh`, as before. The 8-bit pre-baked files were built from Qwen's originals with that script (round-to-nearest, no calibration data), so `--bits 8 --from-source` rebuilds them: compare the result with `qwen4-35b-a3b-bline-int8.sha256`. The 4-bit pre-baked experts are GPU-calibrated (AutoRound, public data only) and are better than what this script bakes (round-to-nearest); `--from-source` gives the plain round-to-nearest model, whose files differ from `qwen4-35b-a3b-bline-int4.sha256`. |
| `--low-ram MODE` | `auto` (default), `on` or `off`. On a qwen4 host with less than 40 GiB of RAM, `auto` writes `XEN_PLE_RESIDENT=0` and `XEN_PREFIX_CACHE_GIB=3` into `copies.env` and prints that it did, with the reason; `on` and `off` force the choice. See "Low-RAM hosts". |
| `--build-from-source` | compile the engine here even when a prebuilt one is pinned and fits (see "Prebuilt engine" and "Building from source"). Over an engine that came from a prebuilt release it compiles again and drops the prebuilt marker. Not the same as `--from-source`, which is about the model files. |
| `--downloader hf\|native` | the model and drafter download: `native` (default, `scripts/bline-fetch.py`: no `pipx`/`hf` required, progress and ETA, resume, mirror fallback, sha256 of every file as it arrives; see "Downloads") or `hf` (the Hugging Face CLI, also used for `--from-source`). |
| `--import-dir DIR` | repeatable. Look in DIR for model files you already have (any file name, any folder, a Hugging Face cache `blobs/` folder works) and use them; only what is missing is downloaded. Found by size first, then sha256; nothing in DIR is changed. Implies the native downloader. |
| `--mirror NAME` | native downloader: use only this mirror from `scripts/data/mirrors.json`. A third-party mirror is used only when you name it. |
| `--force` | run the driver and build steps again (the model files and the bake are found by content) |
| `--uninstall` | stop the servers and remove only what the installer added (see below) |
| `--purge-models` | with `--uninstall`: also delete model files the installer downloaded or baked |

Environment: `BLINE_HOME` (state, key, logs, spill; default `~/.local/share/bline`; not your home folder itself),
`NEO_DIR`, `ZE_LOADER_DIR`, `XEN_ONEAPI` / `ONEAPI_ROOT`, `XEN_DNNL_ROOT` as in the cookbook (`XEN_ONEAPI` and
`XEN_DNNL_ROOT` are kept in the layout, so the copies get them also when `bline-ctl.sh` starts them from another shell),
`JOBS` (parallel build jobs, default all cores), `BLINE_ENGINE_MANIFEST` / `BLINE_ENGINE_URL` (the prebuilt engine pin and its address), `BLINE_SPILL_GIB` (the KV spill cap per copy in GiB, or `off`).

## Low-RAM hosts (32 GB system RAM)

Reported in nxtlvlyt/b-line issues #11 (dzbodula) and #12 (deriknel). The defaults assume a host with plenty of RAM. On a 32 GB machine two things need to be set:

- `XEN_PLE_RESIDENT=0`. The default copies the 21.1 GB per-layer (PLE) table into RAM; that table plus the 8 GiB of spare room does not fit in 32 GB. With `0` the rows are read through the page cache instead.
- `XEN_PREFIX_CACHE_GIB=3`. The default pins 8 GiB of host RAM for the prefix cache's snapshots; on a desktop that pushed the machine into swap. A smaller cache remembers fewer finished conversations, so more prompts are read again.

Nothing else changes. **The installer picks these for you** (`--low-ram auto`, the default, qwen4 only): when the host has less than 40 GiB of RAM (a 32 GB machine reads 30 GiB: its MemTotal is about 31,472,492 kB) it prints `low-RAM settings: ON, chosen for you (...)` and, on a real run, writes the two lines into `$BLINE_HOME/copies.env`, once, when that file does not exist yet. A `copies.env` you already have is never touched: the installer names the missing lines in a warning instead. With these settings the RAM check no longer counts the 21 GB table (it is read from disk): a copy then needs about 11 GiB free (its 3 GiB prefix cache plus 8 GiB spare), not 29, and the memlock warning for the table is not printed. In a `--dry-run` a failing RAM check is reported as a warning and the dry run goes on. `--low-ram off` skips it, `--low-ram on` forces it on a bigger host. For a hand-started server, set the two variables in the environment of `scripts/start-server.sh`. The same file also carries the 24 GB card preset (issue #6) when both apply.

## Prebuilt engine

Compiling takes 10-20 minutes. When a release of the engine is **pinned** in `scripts/data/engine-release.json`, step 3
can download it instead. It does so only when all of this holds, checked by `scripts/bline-engine-fetch.py check-compat`
before anything is downloaded:

- the NEO compute runtime on this machine (the `neo-<version>` folder step 2 unpacked) is the one the engine was built
  against (26.44), and the oneAPI release is the one it was built with (2026.2): an unknown or different version means
  "compile";
- the CPU architecture, the kernel (7.0 or newer), glibc (2.39 or newer) and the GPU device ids match (the pin names
  the Arc Pro B70 `e223`, the B65 `e222` and the B60 `e211`);
- the pin names a release that is really published. **The pin this checkout ships is not published yet:** it is the
  `PLACEHOLDER` pin (`release_tag`, `git_commit` and `git_describe` all `PLACEHOLDER`, every sha256 64 zeros, every
  size 0, `built_utc` 1970-01-01T00:00:00Z), because there is no 1.0 tarball to pin yet. `bline-engine-fetch.py
  validate` refuses it strictly (exit 1) and accepts it for shape only with `--allow-placeholder`, and a pin whose
  `git_describe` says `not-published` (a local test build) is refused the same way. `install.sh` then prints
  `engine: no prebuilt engine published yet (...): compiling from source` and compiles here, instead of starting a
  download that would 404. The release CI workflow (`ci/release-artifacts.yml`) lands in `.github/workflows/` in a
  follow-up; until prebuilt downloads are published, `install.sh` builds from source. Once published, a release asset
  (built from the engine source with Intel's icpx) replaces this
  pin by copying `dist/<tarball>.manifest.json` over it ([releasing.md](releasing.md) step 2).
  (rc7.1 pinned the engine built from the tag `bline-rc7`, release
  asset `bline-engine-v0.7.0-rc7-linux-x86_64-bmg-neo26.44.tar.gz`, NEO 26.44.40734.8, oneAPI 2026.2; that pin is kept
  as a test fixture, `tests/install/engine-release-rc7.json`.)

If any of it fails the installer says why in one line (`engine: no usable prebuilt engine (...): compiling from source`)
and compiles. When the pin does fit, the installer asks the same question at the start of step 2 and then installs the
**runtime libraries only**: no oneAPI compiler (`icpx`) and no build tools (`cmake`, `ninja`, `g++`) are added and no
sudo is asked. A **fresh Ubuntu 26.04 host** with no oneAPI at all is handled the same way: the strict check cannot
know a version that is not installed yet, so step 2 asks the same question with `--lenient-versions` (only an unknown
or missing version becomes a warning; a mismatched CPU, OS, kernel, glibc, GPU or NEO release, and an unpublished or
`PLACEHOLDER` pin, are still refused), and when the host fits it installs the **runtime libraries only** through one
`sudo` step — `scripts/install-deps.sh --runtime` (Intel's oneAPI runtime without the compiler, plus `libze1` for
`libze_loader.so.1`) — skips the build tools (`git`, `cmake`, `ninja`, `g++`) and the `ze-loader` compile, then
re-checks the strict verdict before step 3 downloads. Zero `sudo` still applies when the oneAPI runtime is already
present. What the prebuilt path still needs on the machine is the runtime: the NEO 26.44 compute runtime step 2
unpacks, the Level Zero loader (`libze_loader.so.1`, from the system `libze1` package or built once), and the oneAPI
2026.2 runtime libraries (`libdnnl.so.3`). A host that does not fit keeps the whole compile path (build tools, `icpx`,
the oneDNN headers and `build.sh`).

What the download does: `https://` only (a redirect to anything else is refused); a size cap (the size in the pin, at most
1 GiB); the tarball name must be a plain `bline-engine-*.tar.gz`; the sha256 of the tarball, then of **every file inside**
and of the inner `manifest.json` and `SHA256SUMS`, are checked; the tarball is unpacked by our own code as plain files and
folders under `bline-engine/` only (no link, device, setuid bit, `..` or absolute path; a compression bomb is refused) into
a side folder, then swapped into `build/` in one step. A failed or interrupted download leaves `build/` as it was; a stopped
download resumes (`~/.local/share/bline/cache`). Nothing from the tarball is run by the installer itself. An engine that is
already built (from source or prebuilt) is never replaced by the installer's step 3 (use `--force`, or `--build-from-source`
over a prebuilt one); `scripts/bline-update.py` is what moves an installed engine to a newer release.

The tarball holds the seven programs, `libxenithium_kernels_xl.so`, `LICENSE` and `NOTICE`, plus its own `manifest.json`
and `SHA256SUMS`; Intel's oneAPI libraries (`libsycl`, `libdnnl`, `libur`) are never inside it, the host supplies them. A
file in `build/` named `.bline-prebuilt.json` records which release it is. Making a release is in
[releasing.md](releasing.md). Environment: `BLINE_ENGINE_MANIFEST` (another pin file), `BLINE_ENGINE_URL` (another https
address for the tarball; the sha256 still has to match the pin).

## Downloads (`bline-fetch`)

`scripts/bline-fetch.py` is the downloader behind `--downloader native` and `--import-dir`, and works on its own:

- `download --target ID --dest DIR`: every file of the target's sha256 list, one at a time. It shows the file, bytes,
  percent, speed and an ETA for the file and for the whole job (a line every 5 seconds when not on a terminal). A stopped
  run resumes (`<file>.part`, HTTP Range; a server that ignores Range restarts that one file). A file only gets its real
  name after its sha256 matched. A mirror that is down, answers 404, serves wrong bytes or serves a **git-LFS pointer**
  instead of the weights is skipped for that file and the next mirror is tried; the reason is printed. The token for a
  gated repository comes from the environment variable named in `mirrors.json` (`HF_TOKEN`), goes only to that host and is
  never printed or sent along a redirect to another host.
- `import-local --target ID --dest DIR --scan DIR...`: reuse model files already on this machine. **The size pre-filter is
  mandatory**: a file is only read and hashed when its size is the size of a file still missing, so a disk full of other
  files costs one `stat` each, not a read. That needs the size of every file: `scripts/data/<list>.sha256.sizes` ships
  for the 4-bit and 8-bit Qwen4 models, the DFlash2 drafter, and the pinned Qwen3.8 model and drafter, and
  `bline-fetch.py make-sizes --target ID --dir GOOD_COPY` writes one from a copy that matches its
  sha256 list. Without a sizes list the command stops and says so. Git-LFS pointers found on the way are named and
  skipped. Placing is `--mode auto` (a hard link on the same disk: no extra space, but the two names are one file, so
  keep the original and never edit either; otherwise a verified copy), `copy` or `link`. The scanned folders are never
  changed. On a test host, finding the 63 files of the 4-bit model in two model folders took 35 seconds.
- Exit codes: 0 done, 1 failed, 2 bad arguments or no sizes list, 3 `import-local` found only part of the files.

`install.sh` verifies the folder afterwards exactly as it does for the Hugging Face tool, so the downloader is not
trusted for the result, only for the transfer. `scripts/bline-models.py install ID --downloader native --import-dir DIR`
(the model picker, `bline-ctl.sh models install`) passes the three flags on to the installer for B-Line models; for the
upstream checkpoints, which `scripts/download-model.sh` fetches, they are ignored with a note.

## Building from source (`--build-from-source`)

Step 3 compiles the engine on your machine unless a prebuilt one fits (next section), with oneAPI 2026.2+ DPC++ (`icpx`,
oneDNN, Level Zero, and the 26.44 compute runtime's `ocloc` for ahead-of-time device code; our published benchmarks were
measured on oneAPI 2026.2). `--build-from-source` forces the compile. It is not `--from-source`, which decides where the **model** comes from
(Qwen's BF16 originals baked here, instead of the pre-baked download).

- **Through the installer:** `scripts/install.sh --build-from-source --no-serve` does everything except start the servers (checks, runtime, build, model, bake). The build uses all cores
  (`JOBS=N` to lower it on a small machine) and takes roughly 10-20 minutes.
- **By hand, as the installer does:** `scripts/b70/build.sh` (add `--test` for the host test gates). It needs `NEO_DIR` (the unpacked runtime, `scripts/b70/get-neo-26.44.sh`),
  oneAPI 2026.2+ (`XEN_ONEAPI`), and optionally `ZE_LOADER_DIR` (`scripts/b70/build-ze-loader.sh`). The generic route, without our device-code step, is `scripts/build-host.sh [target...]`.
- **In a container:** the Dockerfile's stages are `deps` (compiler, oneDNN, build tools from `scripts/install-deps.sh`), `build` (the engine, then the host gates) and `runtime`. `scripts/docker.sh build` builds all three. To use only the toolchain,
  `docker build -f docker/Dockerfile --target deps -t bline-deps .` gives an image with the compiler and nothing of ours; mount the source tree into it and run `scripts/build-host.sh` there. `memlock` must be unlimited when the server runs in a container (`compose.yaml` sets it).
- **Locked GPU debs from a folder (podman):** the `deps`/`runtime` stages read `XEN_DEPS_DEBS=DIR` — the locked PPA `.deb` files `scripts/install-deps.sh` fetches, each sha256-checked against `docker/deps.lock`, so a wrong or tampered file is refused. `docker build` has no `--volume` flag (that is podman/buildah); BuildKit's equivalent (`--build-context debs=DIR` plus `RUN --mount=type=bind,from=debs,target=/debs`) would need a Dockerfile change this PR does not make, so the example is podman:
  ```bash
  podman build -f docker/Dockerfile -t xenithium:beta \
    --build-arg XEN_DEPS_DEBS=/debs --volume /path/to/locked-debs:/debs:ro .
  ```
  **Limit:** this covers the locked PPA `.deb`s only — the Ubuntu and Intel apt packages in the same stages still come from the network, so a fully offline build needs a local apt mirror as well.
- **Before you start:** `scripts/install-deps.sh` (which the installer offers when oneAPI is missing) adds Intel's apt repository and the kobuk-team PPA, installs that PPA's GPU packages system-wide and pins them in `/etc/apt/preferences.d/xenithium-deps.pref`; that can hold back or downgrade the host's own GPU packages. If you would rather not, install the two oneAPI packages by hand, as the installer shows.
- **Answers to read:** the server's `message.reasoning` (and `delta.reasoning` when streaming) hold the thinking; the reply is in `content`. `max_tokens` counts the reasoning tokens too, so a long thought can leave `content` empty: raise `max_tokens`, or set `XEN_THINKING_BUDGET` (see [qwen4-best-answers.md](qwen4-best-answers.md)).

## 8-bit experts (`--bits 8`)

```bash
scripts/install.sh --bits 8 --dry-run      # the plan, changes nothing
scripts/install.sh --bits 8                # downloads the pre-baked 8-bit model (about 60 GB, sha256 checked), serves it
scripts/install.sh --bits 8 --from-source  # Qwen's BF16 originals + BITS=8 scripts/b70/bake.sh instead
```

- **What it is.** The same Qwen4-35B-A3B with the routed experts stored as int8, one fp32 scale per output row, and bf16
  activations (W8A16). Everything else is the 4-bit build's: trunk BF16 on disk (int8 per row at load), engram table
  int8 rows in host RAM, router and norms BF16. Round-to-nearest, no calibration data. Answers are closer to the BF16
  model; it costs some speed and half the KV room. Details: [qwen4-quant.md](qwen4-quant.md#q8-experts-option).
- **Cards.** 2 cards per copy recommended (Arc Pro B70 / B65, 32 GB): 364 tok/s for one user. One card works too
  (1 card, `--copies-of 1`, or the odd last card of a 3-card machine becomes a 1-card copy, as with 4-bit): the int8
  experts (30.1 GiB) do not all fit a 31.3 GiB card, so the engine keeps 4,638 of the 10,240 on the card (plus 2,780
  lent into free KV pages; KV pool 1,048,576 tokens) and reads the rest from host RAM over PCIe. Measured on one
  Arc Pro B70 (10 Dec 2026): 152 tok/s for 1 user, 186 tok/s together for 4 users, 171 for 16 users. That is below 4-bit on one
  card (334 for 1 user) and above other engines' 4-bit on one B70. The installer prints one warning with these
  speeds; the 1-card copy runs with `XEN_W8_ONE_CARD=1` (set by `serve-1card.sh`) and vision off, as measured.
  With 2 or more cards the default stays 2-card copies. Not run end to end through the installer on real cards
  (the card numbers come from hand-started servers: `XEN_Q38_TP=1 XEN_W8_ONE_CARD=1 XEN_RESERVE=1.6
  XEN_PREFILL_CHUNK=4096`).
- **RAM.** A 2-card copy needs what a 4-bit copy needs (the 21 GB engram table plus 8 GiB spare). A 1-card 8-bit copy
  also keeps the experts that are not on the card in host RAM: about 30 GB of experts + the 21 GB table + 8 GiB spare,
  so the installer wants 59 GiB free for the first 1-card copy and 51 GiB more for each further one, and says so in
  plain words when it is short. Copies that do not fit are left out (the 2-card ones are placed first).
- **Download and disk.** Step 4 downloads `nxtlvltech/Qwen4-35B-A3B-B-Line-int8` at a pinned revision into
  `~/models/qwen4-35b-a3b-w8` (about 60 GB; disk wanted about 65 GB plus 1 GB for the drafter) and checks it as it checks
  the 4-bit one: only the listed files, its `SHA256SUMS` identical to `scripts/data/qwen4-35b-a3b-bline-int8.sha256`, the
  8-bit format in `config.json` (`xenithium_bake` `rtn8`, `xenithium_expert_format` `w8r1`), a checkout that contains
  commit `0b52ab5`, every file's sha256. The download has no two-card expert packs, so the server packs the experts at
  each load. With `--from-source`: Qwen's originals (106 GB), then `BITS=8 scripts/b70/bake.sh` (about 2 minutes on the
  CPU, 92.6 GB written with the packs); about 215 GB of disk when starting from nothing (the 21 GB work folder can be
  deleted afterwards). RAM: as the 4-bit model for 2-card copies (see RAM above for 1 card).
- **Model name.** The copies answer to `qwen4-35b-a3b-w8` (the 4-bit model: `qwen4-35b-a3b`); the smoke test and the
  summary at the end use it.
- **Status.** `--bits 8` is tested on the fake machines (`tests/install/`), not yet run end to end on real cards. The
  numbers below are from our hand-started servers (the one-card numbers are in Cards above).

Measured on our box, 2 x Arc Pro B70, 5 Dec 2026, 4-bit and 8-bit in the same session. Other servers were busy on the
box's other cards, so the 4-bit numbers here are lower than the quiet-box ones above (443 / 1,122): compare the two
columns with each other.

| Users | 4-bit | 8-bit |
|---|---:|---:|
| 1 | 424 tok/s | 364 tok/s |
| 4 at once, total | 675 tok/s | 595 tok/s |
| 16 at once, total | 839 tok/s | 801 tok/s |

- Against the BF16 model on the cards (2,048 tokens): KL 0.0272 (4-bit 0.0445), same top token 94.5-94.8 % (92.0 %),
  perplexity 3.81 (3.84; BF16 3.80).
- Our question bank 253 / 315 (4-bit 253) and coding set 86 / 108 (4-bit 87), 0 errors (temperature 0.6, effort
  `xhigh`, thinking budget 6,144): the same within run-to-run noise.
- KV pool on 2 cards: 1,853,568 tokens, about 7 chats of 262K or one of 1M (4-bit: 3,406,656, about 13).
- Exactness: the GPU kernel gates' 8-bit sections pass 628 / 628 (bit-exact against the int8 dense GEMM and exact
  sums), and the card KL check gives bit-identical results at 1 and at 4 rows per step.

## Card layouts (`--model qwen38`)

| Cards | Default (`--copies-of 4` on >= 4) | 1 user (tok/s) | 16 users/copy (tok/s) | 64 users/copy (tok/s) | Notes |
|---:|---|---:|---:|---:|---|
| 1 | 1 x TP1 (4 slots) | ~88.4 *(community ref)* | — | — | ~40 GiB experts in RAM (`XEN_MOE_CPU=auto`), >= 64 GiB RAM |
| 2 | 1 x TP2 (16 slots) | ~145 *(upstream easy ref)* | ~214 *(upstream easy ref)* | — | ~15–16 GiB experts in RAM (`XEN_MOE_CPU=auto`), >= 48 GiB RAM |
| 4 (one RC) | 1 x TP4 (64 slots, `peer`) | **~250** *(1 user, normal answers, busy box, 8 Dec; 298 quiet, earlier build, 7 Dec)* | **746** *(16 users, 8 Dec)* | **935** *(64 users, 8 Dec)* | All 58 GiB experts in VRAM; no router |
| 4 (cross RC) | 1 x TP4 (64 slots, `host`) | *pending card run* | *pending card run* | *pending card run* | Auto-selected by PCIe check; zero peer BAR writes; `XEN_PLE_RESIDENT=1` if >= 96 GiB RAM |
| 8 (two RCs, 4 per RC) | 2 x TP4 behind router (`--max-inflight 64`) | ~250/copy (1 user, busy box) | ~1,492 *(ESTIMATE ONLY)* | ~1,870 *(ESTIMATE ONLY)* | Multi-copy throughput is **ESTIMATE ONLY, not measured** |


## Beside other servers (`--pci`, `--share-host`, `--no-serve`)

By default the installer wants the machine to itself. On a machine where other programs already use some of the cards:

```bash
scripts/install.sh --pci c3:00.0,cf:00.0 --share-host --no-serve   # checks, driver, build, model, bake; starts nothing
scripts/install.sh --pci c3:00.0,cf:00.0 --share-host              # later, with those two cards free: serve
```

- `--pci` takes exactly the cards named, in that order (pairs for 2-card copies are made in that order). Their Level
  Zero numbers are guessed from their place among the B70 / B65 / B60 cards in PCI order and checked with
  `xenithium-probe devices` run with `ZE_AFFINITY_MASK` set to the guess, so the probe does not open the other cards.
  Only when the guess is wrong (another Intel GPU is seen by Level Zero too) does it ask about every card. With `--pci`
  or `--share-host` the numbers are never left at the guess: when the probe cannot tell (no probe, or no PCI addresses
  in its answer), the install stops, because a wrong number would start a copy on a card that is not in the list.
- A card is busy when a process has its render node (`/dev/dri/renderD*`, from `/sys/bus/pci/devices/<address>/drm/`)
  open; B-Line's own copies do not count. A busy card stops the install (a warning with `--no-serve`). Processes of other
  users cannot be seen without root.
- `--share-host` allows other GPU programs on the other cards, with a warning: they share the host's CPU, RAM, disk and
  PCIe with B-Line, so speeds can be lower than ours (measured on machines to themselves), and a card or PCIe fault can
  stop every program on the machine. Every copy starts with `XEN_OTHER_SERVER_OK=1`, and `bline-ctl.sh` does not start
  (or restart) a copy while another program has one of its cards open. The render node is that guard, so with
  `--share-host` a card in use without one (no `xe` driver bound) stops the install.

## How the cards are used

The layout pairs cards in PCI order. Before it starts anything, the installer asks `xenithium-probe` for the Level Zero
number of each card (flat hierarchy), matched by PCI address: another Intel GPU (such as the CPU's) can come first in
Level Zero, and then the numbers differ from the PCI positions. A card Level Zero does not see stops the install.
Copies never share memory and there is no card-to-card traffic between copies; inside a 2-card copy the engine runs its
usual 2-card tensor parallel. Each copy has its own card mask (`ZE_AFFINITY_MASK`, set by `serve-1card.sh` /
`serve-2card.sh` from `CARD` / `CARDS`), port, log, KV spill folder (`--kv-spill-dir`) and expert-ranking file. They start
with `XEN_OTHER_SERVER_OK=1` (the copies run side by side on different cards), and only while every `xenithium-server`
on the machine is one of them. Behind the router they listen on `127.0.0.1` only.

**KV spill** (`--kv-spill-dir`, the prefix cache's disk tier) is not part of the measured runs. It is capped per copy:
by default half the free disk at `BLINE_HOME`, shared by the copies, at most 64 GiB each, and off when that is under
4 GiB. `BLINE_SPILL_GIB=N` sets the cap, `BLINE_SPILL_GIB=off` turns it off. The directory stores `index.bin` (which
holds token IDs of user prompts so sessions survive restarts) alongside the spilled KV records, so treat it as user
data. It is safe to clear while the copies are stopped (`scripts/bline-ctl.sh stop`); do not delete files under a
running copy. More in [server-env](server-env.md#tier-2-kv-spill-on-disk).

| Cards | Default: copies of 2 | Total, 16 users per copy | With `--copies-of 1` | Total, 16 users per copy |
|---:|---|---:|---|---:|
| 1 | one 1-card copy (measured) | 773 | same | 773 |
| 2 | one 2-card copy (measured) | 1,122 | 2 x 1 card | 1,557-1,570 (measured, 2 runs) |
| 3 | 2 + 1 | about 1,900 | 3 x 1 | about 2,320 |
| 4 | 2 x 2 | about 2,240 | 4 x 1 | about 3,090 |
| 5 | 2 + 2 + 1 | about 3,020 | 5 x 1 | about 3,870 |
| 6 | 3 x 2 | about 3,370 | 6 x 1 | about 4,640 |
| 7 | 3 x 2 + 1 | about 4,140 | 7 x 1 | about 5,410 |
| 8 | 4 x 2 | about 4,490 | 8 x 1 | about 6,180 |

**Every "about" number is an estimate, not a measurement** (every row from 3 cards on). They are
the number of copies times the 16-user total we measured for one copy (1,122 for 2 cards, 773 for 1 card), ignoring the router, the host CPU and RAM bandwidth that the copies
share, and the PCIe topology. The only multi-copy layout we have run is 2 x 1 card (16 users per copy, through the
router; the Status section above). The estimate for it was about 1,550. One user keeps 443 tok/s on a 2-card copy and
334 on a 1-card copy (measured on single copies); more copies add users, not speed for one user. 2-card copies fit best
on cards that sit on the same PCIe switch or CPU; the installer pairs cards in PCI order and does not know your wiring.
We also want to measure 4 cards as 2 x 2 against one 4-card server (today the engine refuses Qwen4 on 4 cards; see the
cookbook's Known limits).

## The router (more than one copy)

`scripts/bline-router.py` is a small Python 3 program (standard library only) outside the engine. It listens on your
port and sends requests to the copies:

- OpenAI API passthrough for everything under `/v1/`, streaming (SSE) included, and `/v1/models`.
- The API key is checked once, at the router, before the request body is read; the file is read at start and the key
  never appears on a command line or in a log. Request bodies need a `Content-Length` (chunked uploads get `411`).
- Bodies are capped at 256 MiB by default (`XEN_ROUTER_MAX_BODY`, bytes; `-1` = no cap). The server has its own cap
  (`XEN_MAX_BODY_BYTES`); set both to `-1` to let an outer proxy be the only limit.
- Least-busy copy (fewest requests in flight), with stickiness: the same system prompt + first user message goes to the
  same copy again, so that copy's prefix cache is reused. A full or dead copy is skipped for that request.
- Health checks (`/health` on each copy, every 5 s). A dead copy is skipped; the supervisor restarts it; the router takes
  it back when it answers. A request is sent to another copy only when the first one never got it; when a copy fails
  after it had the whole request, the client gets `502` (so one bad request cannot take every copy down in turn).
- Backpressure: a copy takes at most 16 requests at once (its slots). When all are full, requests wait up to 30 s
  (at most 64 waiting), then get `429` with `Retry-After`. If no copy is up: `503`. `GET /v1/models` is not held
  behind full slots. A client that stops sending or reading for 120 s is dropped.
- It logs one line per request (method, path, status, copy port, seconds) and never a body, header or key.
- `GET /health` on the router needs no key (200 when a copy is up). `GET /router/status` (key needed) shows each copy.

With one copy there is no router: the server itself listens on your port with `--api-key-file`.

## Web UI

The install starts a built-in web chat and status page at `/ui` (and redirects `/` to `/ui`): `scripts/ui/index.html`
plus five local `/ui/assets/*.js` scripts (Chat, Status, Metrics, Setup, Models and Benchmark tabs; no external resources
of any kind; it talks only to this machine).

- With several copies the router serves `/ui` and `/v1` on your port: `http://127.0.0.1:8000/ui`.
- With one copy, `scripts/bline-ui.py` (started and supervised by `bline-ctl.sh`) fronts `copy1` on your `--host:--port`
  by default (`http://127.0.0.1:8000/ui` and `/v1` on one port, while `copy1` listens internally on `127.0.0.1:--port+1`).
  Pass `--ui-port N` (1024-65000, never the copy's own port) to put the UI on a separate loopback-only port instead.
- `--no-ui` starts no dashboard at all; with several copies the router then runs without its own `/ui` too.
- The API key is typed once per browser tab and lives only in that tab's `sessionStorage` ("bline_api_key"); the page
  sends it as `Authorization: Bearer` on its API calls and nowhere else: never in a URL, never in a log, never in the
  page source. Closing the tab forgets it; `localStorage` holds only the theme choice. On loopback binds chats save
  atomically on disk under `$BLINE_HOME/chats/`; on non-loopback binds chats stay private in browser IndexedDB. The key
  file itself is never served.
- `GET /ui` needs no key (the static shell). `GET /ui/api/status` needs the key and reports each copy (decode rate,
  requests waiting), the cards' sensors, and the key file's path, never its content.
- `/ui`, `/ui/assets/*.js`, and `/ui/api/*` answer with `Cache-Control: no-store`, `X-Content-Type-Options: nosniff` and
  a strict content-security policy (`default-src 'none'`, `script-src 'self'`, `connect-src 'self'`, `frame-ancestors 'none'`).
- The **Benchmark** tab runs `xenithium-bench run --suite quick` against this port (about 3 minutes: decode, 1 / 4 / 8
  users, prompt reads to 32K, decode at 32K; the same command as the launcher's Bench tab) and shows its results table.
  It can start one run, stop it, and read results, nothing else: `POST /ui/api/bench` takes only `{"action": "start"}`
  or `{"action": "stop"}`, `GET /ui/api/bench` returns the state, the last log lines and the headline numbers. Both
  need the key, with the same headers as `/ui/api/status`. The key reaches the benchmark in its environment
  (`XEN_BENCH_API_KEY`), never on its command line, and is cut out of the log lines the page shows. Runs are written
  where the launcher's Bench tab and `xenithium-bench compare` find them (`$XEN_BENCH_RUNS`, else
  `~/.xenithium/bench/runs`, named `<time>-ui-quick`). It needs `build/xenithium-bench` (built with the engine).
- The **Metrics** tab draws the last 10 minutes as live charts, one reading every 2 s: decode speed (all requests and per
  request), requests running and waiting, KV cache use, engine steps per second, tokens per step with the drafter, each
  card's power and busy share, and the Tier-2 spill saves, restores and index moves and the preemptions as counters, with
  the current values as tiles above and a table under every chart. `GET /ui/api/metrics` (key needed, the same headers as
  `/ui/api/status`, read-only: GET and HEAD only) answers from a ring of 300 readings kept by the router or the
  single-copy UI; `?since=N` returns only the readings after N. Readings are taken only while someone reads the route:
  the first read starts one sampler thread, which ends 30 s after the last read, so with nobody watching nothing is
  scraped or read (`--metrics-interval S`, `--metrics-idle S` change the 2 s and the 30 s). The page asks only while the
  tab is shown and the browser tab is visible. Each reading is every copy's own `/metrics` plus, per card, from the xe
  driver's sysfs with no root: the board power from the hwmon energy counter, the busy share from
  `tile0/gt0/gtidle/idle_residency_ms` (the share of the interval the GT was not idle), the clock from
  `tile0/gt0/freq0/act_freq`, and the VRAM your own programs hold on it from the kernel's DRM fdinfo (`/proc/<pid>/fdinfo`,
  this user's processes only; `--procfs ''` turns it off). Reading the clock or the idle counter can wake a card the
  driver had put to sleep (runtime power management); a card the server runs on is in use anyway.
  Latency and traffic charts (new): time to first token, inter-token latency, end-to-end request latency and queue time
  as p50 / p90 / p99, prefill speed next to decode speed, prefix-cache hit rate, drafter acceptance, requests per second
  by finish reason, prompt and output length percentiles, and each card's temperature. The percentiles are worked out in
  the sampler from the changes in the server's histograms (`vllm:time_to_first_token_seconds`,
  `vllm:inter_token_latency_seconds`, `vllm:e2e_request_latency_seconds`, `vllm:request_queue_time_seconds`,
  `vllm:request_prompt_tokens`, `vllm:request_generation_tokens`) over the last 30 s of readings (60 s in the hour view),
  with Prometheus's `histogram_quantile` interpolation inside a bucket; the inter-token gap is one sample per request per
  step, so a step that keeps 3 tokens is one gap. **Last hour** (`GET /ui/api/metrics?view=hour`) shows one reading
  every 10 s (360 readings, bounded memory; `--metrics-coarse S` changes the 10 s); since readings are only taken while
  the page is being watched, it holds only that time. **Download CSV** / **Download JSON** save the readings on screen.

## Start, stop, status

```bash
scripts/bline-ctl.sh status        # each copy and the router: healthy / down
scripts/bline-ctl.sh ui            # print the dashboard URL and key file path (never the key)
scripts/bline-ctl.sh doctor [--live|--json]  # read-only host & server diagnostics
scripts/bline-ctl.sh agent status  # opt-in agent workspace allow-list (OFF by default; docs/agent.md)
scripts/bline-ctl.sh stop
scripts/bline-ctl.sh start
scripts/bline-ctl.sh logs [copy1|router|ui|supervisor]
scripts/bline-ctl.sh unit          # prints an optional systemd --user unit
scripts/bline-ctl.sh update        # the transactional day-2 upgrade (below)
scripts/bline-ctl.sh check-settings  # warn about saved settings that conflict (below)
scripts/bline-ctl.sh reset-settings  # back up and reset the saved settings (below)
```

`logs ui` follows the dashboard of a single copy (`scripts/bline-ui.py`, `logs/ui.log`); with several copies the router
serves `/ui` itself and its request lines go to `logs/router.log`.

`stop` sends SIGTERM and waits `BLINE_STOP_WAIT` seconds (default 30) before SIGKILL; with `BLINE_STOP_KILL=0` it never
sends SIGKILL, names what still runs and exits 1.

`start` runs a small supervisor (a shell loop, your user, no system service). It starts the copies one after the other
(they all write `models/qwen4-35b-a3b.env` at start) and restarts any copy or the router that dies. A copy that dies
within 2 minutes of its start is tried again after a pause that grows from 15 s to 5 minutes (its log says why);
`BLINE_RETRY_MIN=S` makes every restart wait at least S seconds (for hosts that want a pause between one engine's stop
and the next start). It does
not survive a reboot; for that, use the unit `unit` prints (which includes `LimitMEMLOCK=infinity` so the server can
`mlock` its 21 GB PLE table; if your user session's hard memlock limit is below 24 GiB, add `* soft memlock unlimited`
and `* hard memlock unlimited` in `/etc/security/limits.d/99-bline-memlock.conf` or `DefaultLimitMEMLOCK=infinity` for
systemd user units). Every process it starts carries a tag in its environment, and
`stop` only signals tagged processes, so a pid file left from before a reboot never hits another program.

The copies do not read the repo's `server.env` (an upstream launcher file for other models). They run the cookbook's
settings; `XEN_*` lines in `~/.local/share/bline/copies.env` override them for every copy. For example, when sharing one
OpenAI-compatible gateway across multiple backends or models, add `XEN_SERVED_NAME=<your-gateway-model-id>` to
`~/.local/share/bline/copies.env` so `/v1/models` and request matching use that exact name (otherwise requests for another
model name return 404).

Use it (the header comes from the key file, so the key stays off the command line):

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H @<(printf 'Authorization: Bearer %s\n' "$(cat ~/.local/share/bline/api-key)") \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

With `--bits 8` the model name is `qwen4-35b-a3b-w8`. For copy-paste setups for coding tools and clients (Codex CLI,
OpenCode, Cline, Continue, Open WebUI, Claude Code via a local proxy, Python, and `curl`), see
[Connect your tools](connect.md).

## Reach the API from another computer

Everything listens on 127.0.0.1 (this machine only) unless you chose otherwise. The installer stores your choices in
the layout file, `~/.local/share/bline/layout` (`$BLINE_HOME/layout`), and `scripts/bline-ctl.sh` reads them from there
at every start: its `host=` line wins over the defaults at the top of `bline-ctl.sh` (such as `HOST_L`), so editing the
script does nothing.

To open the API to your home network:

1. Either run the installer again with the options you used before plus `--host 0.0.0.0` (it rewrites the layout), or
   edit the layout: change `host=127.0.0.1` to `host=0.0.0.0`. With one copy (no `router` line in the layout) change
   `copy_host=127.0.0.1` to `copy_host=0.0.0.0` too; with a router leave `copy_host=` as it is. (Installers before rc8
   wrote `copy_host=127.0.0.1` for a single copy even with `--host 0.0.0.0`, so an older layout needs that edit.)
2. Restart: `scripts/bline-ctl.sh stop && scripts/bline-ctl.sh start`, then `scripts/bline-ctl.sh status`.
3. From the other computer, use `http://<this machine's address>:8000/v1` (your `--port`) with the key.

What listens where:

- **With a router** (two or more copies): only the router listens on `host`; the copies stay on 127.0.0.1, so every
  request goes through the router's queue. The router also serves the dashboard on that port (`/ui`): the page itself
  loads without a key, its status and model calls need the key.
- **With one copy**: by default `scripts/bline-ui.py` listens on `host:port` (serving both `/v1` and `/ui`) while
  `copy1` stays internal on `127.0.0.1` (`port + 1`); chats stay in browser-local IndexedDB on non-loopback binds. With
  `--no-ui` or an explicit `--ui-port`, `copy1` listens on `host` and a split UI stays on `127.0.0.1`.
- **The key.** A bind other than 127.0.0.1 is accepted because the installer made an API key file (`keyfile=` in the
  layout, `~/.local/share/bline/api-key`): the copies and the router start with it and refuse requests without it.
  Clients send `Authorization: Bearer <key>` (in an OpenAI client, the key is its `api_key`).
- **Keep it on your home network.** The API is plain HTTP and the key is its only guard: do not forward the port on
  your internet router.

## Updating B-Line (day-2 upgrades)

`scripts/bline-ctl.sh update` upgrades an installed B-Line transactionally: either the stack runs
the new version with a verified chat answer, or it runs the old version exactly as before.

```bash
scripts/bline-ctl.sh update                     # git: fetch, fast-forward, stage, swap, smoke test
scripts/bline-ctl.sh update --check             # what would happen; changes nothing
scripts/bline-ctl.sh update --dry-run           # the whole plan; changes nothing
scripts/bline-ctl.sh update --yes               # no confirmation prompt (needed without a terminal)
scripts/bline-ctl.sh update --from-tarball REL.tar --tarball-sha256=HEX
scripts/bline-ctl.sh update --no-restart        # swap code + engine; do not touch the running servers
scripts/bline-ctl.sh update --keep-backups 5    # keep the 5 newest backups (default 3)
```

The order is fixed: arguments, lock, free-disk check, repo-clean check, snapshot, apply, stage the
new engine, swap, smoke test. A second `update` while one runs is refused with the running PID; a
leftover lock file whose holder died is reclaimed. The snapshot
(`~/.local/share/bline/backups/update-<UTC stamp>/`) holds the code, the layout, your settings and
the engine binaries before anything changes; `backups/last-successful-update` names the snapshot a
successful update ended with, and pruning never removes it. The tarball path verifies the sha256
before extracting (required for a URL), refuses members with `..`, absolute paths, symlinks,
hardlinks or device nodes, and swaps `scripts/` and `models/presets/` atomically.

What the smoke test does: waits for every copy's (and the router's) `/health`, asks one question
with the key from the key file (read into memory, never printed, never a command-line argument),
checks the answer is not empty, and checks a keyless `/v1/models` is refused with 401.

**Exit codes.**

| code | meaning |
|---|---|
| 0 | updated and smoke-verified, or already up to date, or `--check` / `--dry-run` / `--no-restart` |
| 1 | the update failed and rolled back cleanly (the old stack is healthy, or nothing was running) |
| 2 | a preflight refusal (bad arguments, another update running, too little disk, uncommitted changes, a diverged history): nothing changed |
| 3 | the update failed and rolled back, but the old stack did not come back healthy: the printed backup path and the manual steps |
| 4 | the rollback itself hit errors: the printed backup path and the manual steps |

**Rollback guarantees.** A failure while staging the engine never touches the running servers (the
old code is rolled back and the staged copy removed; the same holds for `--no-restart`). A failure
after the swap (a crash, a failed health wait, a failed smoke test) stops the new stack, restores
code, engine binaries, layout and settings from the snapshot, starts the old stack again and
verifies `/health`. `--no-restart` swaps code and engine binaries but leaves the running servers
alone; run `scripts/bline-ctl.sh restart` to activate it.

**Manual recovery** (exit 3 or 4): `scripts/bline-ctl.sh stop`, copy back what
`backups/update-<stamp>/meta.json` lists (the folder holds the old code, layout, settings and
engine binaries), then `scripts/bline-ctl.sh start`. The API key is never printed, logged or
snapshotted; it stays in `~/.local/share/bline/api-key`.

## Resetting saved settings

`start` and `status` run a quiet check (`check-settings --quiet-ok`): it never blocks and never
changes the exit status; when there is something to say, it says it.
`scripts/bline-ctl.sh check-settings` shows the same report on demand (`--json` for machines).

It warns (never errors) when:

- a `XEN_*` key in `~/.local/share/bline/copies.env` or in a `models/*.env` file is not one this
  version knows (the key and the file are named);
- a model settings file exists whose preset changed since the settings were saved, or whose preset
  hash was never recorded. A file with no preset of its own is custom: never touched, never warned.

A plain commit difference with nothing conflicting is an info, not a warning, and a missing
`settings.meta` (a first run after an upgrade) warns about nothing: it only says what it would do.

`scripts/bline-ctl.sh reset-settings` fixes what the warnings name. It backs everything up first
(`~/.local/share/bline/backups/settings-<UTC stamp>/`, with a sha256 manifest and an operations
log, complete before any mutation), then resets `copies.env` (a commented template, mode 600) and
the preset-backed `models/<id>*.env` files only. Custom model files, weights, the API key and the
layout are never touched.

```bash
scripts/bline-ctl.sh reset-settings --dry-run   # what would be reset; changes nothing
scripts/bline-ctl.sh reset-settings --yes       # back up, then reset (no confirmation prompt)
scripts/bline-ctl.sh reset-settings --target copies   # only copies.env
scripts/bline-ctl.sh reset-settings --restore ~/.local/share/bline/backups/settings-<stamp>
```

Without `--yes` it asks for confirmation; without a terminal that is a refusal (exit 2, re-run with
`--yes`). `--restore` verifies the backup's sha256s before copying anything back, snapshots the
current state first (so a wrong restore is undoable), and verifies every file after the copy.

## What it writes, what needs root

Under `~/.local/share/bline` (`BLINE_HOME`, mode 700): `state`, `added.list`, `paths.conf`, `layout`, `api-key` (mode
600, random, never printed), `copies.env`, `settings.meta` (the commit and the preset hashes the settings checks compare
against), `backups/` (the snapshots updates and settings resets keep), `run/` (pid files), `logs/`, `spill/copyN/`, `experts/` (with several copies),
`clocks.saved` and `aspm.saved` (if you let it set the clocks). Outside it: `~/neo-26.44.40734.8`, `~/ze-loader-1.34.0`
and its `.src` folder (if built), the repo's `build/`, the model folders, `models/qwen4-35b-a3b.env` in the repo (an own
copy of yours is kept as `models/qwen4-35b-a3b.env.before-bline` first).

**What needs root.** Only: build tools through apt, the card clocks and PCIe power policy, and oneAPI when it is missing,
through Xenithium's `scripts/install-deps.sh`. That script does more than oneAPI: it adds Intel's oneAPI apt source and the
kobuk-team intel-graphics PPA (Launchpad), installs that PPA's GPU packages (runtime 26.35, which B-Line does not use)
system-wide, and pins every package it installs in `/etc/apt/preferences.d/xenithium-deps.pref`. A newer package already
installed (for example runtime 26.44 against the lock's 26.35) is kept: not downloaded, not pinned back, not downgraded
(`scripts/install-deps.sh --allow-downgrade` is the explicit way to replace it). The locked 26.35 files that have left the
PPA's index are fetched from Launchpad's file store; if it does not answer, the script stops after about 2 minutes
(`XEN_DEPS_FETCH_BUDGET` seconds) and names the fix below. If you want less on your
system, install the two oneAPI packages by hand as the installer shows. Each root step is asked with its reason; without
a terminal, pass `--sudo` or do the step yourself and run again.

**Downloads.** The installer never pipes a download into a shell. It downloads from Intel's GitHub releases (driver
files, sha256 checked), GitHub (the Level Zero loader source, tag v1.34.0), Hugging Face (the models, pinned revisions,
sha256 checked), the pinned prebuilt engine release (https, only when one is published and fits), and PyPI through pipx (the `hf` command); `install-deps.sh`, if you let it run, from Intel's apt
repository and the PPA.

## Uninstall

`scripts/install.sh --uninstall` stops the servers and removes only what `added.list` says the installer created (driver
and loader folders, the build folder, models it downloaded or baked, also half-done ones, only with `--purge-models`, the
repo's `models/*.env` it wrote, state, key, logs, `settings.meta`, `backups/`), puts back your own `models/qwen4-35b-a3b.env` (or `-w8.env`), and puts the card clocks
and the PCIe power policy back. It does not remove apt packages and never touches model files you supplied with
`--model-dir`. A `BLINE_HOME` without B-Line state is left alone. If a server does not stop (`BLINE_STOP_KILL=0`), it
stops there and removes nothing, so `bline-ctl.sh` can still find and stop it. Try it with `--uninstall --dry-run` first.

## Not covered

Docker mode (use the README's compose path — does not touch host oneAPI, and is also the supported route on **Ubuntu 24.04**, because Intel's oneAPI 2026.2+
apt packages require `glibc 2.43` from Ubuntu 26.04; native Ubuntu 24.04.5 builds have been reported working by testers,
exact install details unknown), ModelScope downloads, other models (this installer is for Qwen4-35B-A3B on the
Arc Pro B70 / B65 / B60), distributions without `dpkg-deb`, and any layout of more than 8 cards that we have measured.

## Tests

`tests/install/test-install.sh WORKDIR` (fake machines for 1, 2, 3, 5, 8 and 12 cards, resume after a failed step,
restart of a killed copy, a new layout on a rerun, card numbers matched by PCI address, stale pid files, uninstall,
`--pci`, busy cards and other programs with and without `--share-host`, card numbers never guessed with `--pci` /
`--share-host`, `--no-serve`, `--model-dir` folders never written, a server that does not stop, a conda oneAPI, and
`--bits 8`: 1-card and 1+2-card layouts, the RAM check, download checks, fallback, disk, the served name, `--bits 4` the same as no flag; 1-card and 2-card Arc Pro B60 / B65 runs and memlock checks,
and the web UI: `/ui` up in 1-copy and 3-copy runs, `--no-ui` skips `bline-ui.py`, `--uninstall` stops it, the key never in `/ui`,
`/ui/api/status` or a log) and
`python3 -I tests/install/test-router.py` (the router against fake backends, its `/ui` routes and their auth) and
`python3 -I tests/install/test-ui.py` (the UI library, the single-copy server and the page, offline, including the
Benchmark tab over a stand-in `xenithium-bench`), `python3 -I tests/install/test-recommend.py` (the model table: every
speed re-found in its document, the defaults, the fit rules) and `python3 -I tests/install/test-wsl.py` (WSL2 mode in
`start-server.sh`, the 24 GB presets through `serve-1card.sh`, the Docker files; dry runs only).
The update machinery has its own host-only suites, all against fakes (a local bare git remote, a real `bline-ctl.sh`
supervisor over fake serve scripts, failure hooks for every rollback trigger): `tests/install/test-update-core.py`
(the primitives), `tests/install/test-settings.py` (staleness, reset, restore) and
`tests/install/test-update-e2e.py` (the end-to-end update, rollback, preflight, lock and prune scenarios, including
the check that the API key never reaches an output, a log or a backup).
`tests/install/test-prebuilt.py` (the pin and its 64-hex rules, the reproducible packer incl. umask and dry run, the compat gates, the https-only capped fetch with resume and unsafe tarballs) and `tests/install/test-fetch.py` (bline-fetch: progress, resume, mirror fallback, LFS pointers, import-local and its size pre-filter) use fake servers on 127.0.0.1 with a throw-away certificate. The installer sections for both are in `test-install.sh`.
They run on any Linux host: no GPU, no downloads, no sudo.
