#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#
# install.sh - one command from a fresh Ubuntu 26.04 box with Arc Pro B70 / B65 / B60 cards to a served Qwen4-35B-A3B
#              or Qwen3.8-Flash-Next (`--model qwen38`).
#
#   scripts/install.sh [--model qwen4|qwen38] [--dry-run] [--yes] [--sudo] [--bits 4|8] [--cards N | --pci LIST]
#                      [--copies-of 1|2|4] [--p2p auto|peer|host|topo] [--unsafe-cross-rc] [--slots N] [--no-drafter]
#                      [--model-dir PATH]... [--models-dir PATH] [--port N] [--host ADDR] [--share-host] [--no-serve]
#                      [--small-cards] [--force] [--from-source] [--build-from-source] [--no-ui] [--ui-port N]
#                      [--downloader hf|native] [--import-dir DIR] [--mirror NAME] [--low-ram auto|on|off]
#                      [--uninstall [--purge-models]]
#
# Seven steps, each one-line status, idempotent, resumable (a failed step is run again next time; finished ones are
# skipped). It calls the scripts in scripts/b70/ (nothing is duplicated here):
#   1 checks   2 runtime   3 build   4 model   5 bake   6 serve   7 router + smoke test
# For --model qwen4 (default): Step 4 downloads our pre-baked 4-bit model (about 45 GB, every file checked against
# scripts/data/*.sha256), so step 5 (the bake) is skipped; --bits 8 takes the 8-bit one (about 60 GB). --from-source
# downloads Qwen's BF16 originals (about 106 GB) and bakes them (step 5) instead.
# For --model qwen38: Step 4 downloads Intel/Qwen3.8-Flash-Next-W4A16-AutoRound (public int4 checkpoint; no bake needed)
# and the third-party DFlash 2 drafter by Inco AI (never re-hosted; --no-drafter skips it), checks PCIe root-complex layout via
# sysfs / lspci (auto-selecting XEN_P2P_MODE=host when cards span multiple root complexes), and serves the 4-card preset
# (or 2-card / 1-card with cold experts in host RAM). See docs/qwen38.md and docs/install.md. --help lists every flag.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BLINE_HOME=${BLINE_HOME:-$HOME/.local/share/bline}
# shellcheck source=lib-hf-download.sh
. "$REPO/scripts/lib-hf-download.sh"                 # hf_dl: parallel workers + hf_xet high-performance mode + size/time line

# ---- testing hooks (all optional; the defaults are the real machine) ----------------------------------------------
SCRIPTS=${BLINE_SCRIPTS:-$REPO/scripts}              # where b70/{get-neo-26.44,build,bake,serve-*}.sh come from
DATA=${BLINE_DATA:-$REPO/scripts/data}               # the sha256 manifests
SYSFS=${BLINE_SYSFS:-/sys}                           # PCI tree
OS_RELEASE=${BLINE_OS_RELEASE:-/etc/os-release}
MEMINFO=${BLINE_MEMINFO:-/proc/meminfo}
TOPO_CHECK=$REPO/scripts/b70/check-pcie-topo.py      # real PCIe root-complex checker (never mocked away)
# the build folder: always the repo's build/ (the serve scripts run build/xenithium-server); an inherited BUILD from
# your shell is not used. BLINE_BUILD is for the tests only.
BD=$(realpath -m "${BLINE_BUILD:-$REPO/build}")

# ---- pinned sources (Qwen4) -------------------------------------------------------------------------------------
QWEN_REPO=Qwen/Qwen4-35B-A3B
QWEN_REV=849378c8db0d4537b7c6731738147378729d8920
DRAFT_REPO=RadixArk/Qwen4-35B-A3B-Dflash2
DRAFT_REV=cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
# the pre-baked 4-bit model (built from Qwen's originals with scripts/b70/bake.sh; --from-source rebuilds it yourself)
BAKED_REPO=nxtlvltech/Qwen4-35B-A3B-B-Line-int4
# Pinned revision of that repo (8 Dec 2026 upload: GPU-calibrated experts; the 5 Dec revision 52ea655b was round-to-nearest). A value that is not a 40-hex commit makes the installer fall back to
# --from-source with a plain message. (BLINE_BAKED_REV is for the tests only.)
BAKED_REV=${BLINE_BAKED_REV:-d22d73d8e36bb86eaa60c696c576925df694e557}
BAKED_MANIFEST=qwen4-35b-a3b-bline-int4.sha256   # in scripts/data/; the repo's own SHA256SUMS must be identical to it
BAKED_MIN_COMMIT=ca440bc                         # first rebased B-Line commit that loads this format (Qwen4 port; pre-rebase 8c9e28b)
BAKED_DL_GIB=45 BAKED_NEED_GIB=60 BAKE_NEED_GIB=80   # download size; disk wanted for it (a part folder, then a rename); bake disk
# the pre-baked 8-bit model (--bits 8; built with BITS=8 scripts/b70/bake.sh; 2 cards per copy, 1 card works but slower).
BAKED8_REPO=nxtlvltech/Qwen4-35B-A3B-B-Line-int8
BAKED8_REV=${BLINE_BAKED8_REV:-2cbb88a9619d1c8455d9f6b290d703a784acd087}
BAKED8_MANIFEST=qwen4-35b-a3b-bline-int8.sha256
BAKED8_MIN_COMMIT=0b52ab5                        # the int8 experts with every W8 kernel fix (rebased; pre-rebase 7cf0ed9)
BAKED8_DL_GIB=60 BAKED8_NEED_GIB=65 BAKE8_NEED_GIB=107   # 56 GiB download + spare; bake: 86 output + 21 work
SERVED_NAME=qwen4-35b-a3b                        # the name the copies answer to (the -w8 preset serves qwen4-35b-a3b-w8)
W8_ONE_CARD_EXPERTS_GIB=30  # an 8-bit copy on ONE card: its int8 experts (30.1 GiB) do not fit the card; those not on it are read from host RAM
ENGRAM_GIB=21          # Qwen4: the server copies this table into RAM at load, once per copy
RAM_MARGIN_GIB=8       # ... and wants this much more available
LOW_RAM_COPY_GIB=3     # with the low-RAM settings a copy holds only its prefix cache (XEN_PREFIX_CACHE_GIB=3) in RAM, not the table
SLOTS=16
FROM_SOURCE=0
DOWNLOADER=native
IMPORT_DIRS=()
MIRROR=
BUILD_FROM_SOURCE=0         # --build-from-source: compile the engine here (what the installer always does)
LOW_RAM_REQ=auto            # --low-ram auto|on|off
LOW_RAM_BELOW_GIB=40        # auto: a host with less RAM than this gets the low-RAM settings (a 32 GB machine reads 30 GiB: MemTotal 31,472,492 kB)
LOW_RAM_PRESET="XEN_PLE_RESIDENT=0 XEN_PREFIX_CACHE_GIB=3"   # issues #11 (32 GB, 2x B65) and #12
unset BITS; BITS=4

# ---- pinned sources (Qwen3.8-Flash-Next) ------------------------------------------------------------------------
# Phase 1: Intel's public AutoRound W4A16 checkpoint now (no local bake needed); Phase 2: B-Line's own int4 checkpoint
# later after quality checks (generic calibration only). Both are pinned to the 40-hex commits measured for this release:
# every download below passes --revision, and sha256sum -c checks every listed file against scripts/data/ afterwards.
Q38_REPO=${BLINE_Q38_REPO:-Intel/Qwen3.8-Flash-Next-W4A16-AutoRound}
# Intel's checkpoint at this commit: 181.2 GB (181240433939 bytes) in 29 files, 19 of them LFS (HF API, .siblings[])
Q38_REV=${BLINE_Q38_REV:-4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897}
# scripts/data/qwen38-model.sha256: '<sha256>  <file>' for every LFS blob of that revision, '#' lines for the small
# non-LFS files. Q38_MANIFEST_OLD is the same list under the name earlier checkouts use; the first one found wins.
Q38_MANIFEST=qwen38-model.sha256
Q38_MANIFEST_OLD=qwen38-w4a16-intel.sha256
Q38_DL_GIB=181 Q38_NEED_GIB=175          # 181.2 GB to download; 168.8 GiB on disk, plus a spare
# Third-party DFlash 2 drafter by Inco AI (Apache-2.0; NEVER re-hosted by B-Line; downloaded directly from HF)
Q38_DRAFT_REPO=${BLINE_Q38_DRAFT_REPO:-incoai/Qwen3.8-Flash-Next-DFlash2}
# Inco AI's drafter at this commit: 1.2 GB (1206437758 bytes) in 6 files, 2 of them LFS (HF API)
Q38_DRAFT_REV=${BLINE_Q38_DRAFT_REV:-a22a1744e85c17364dcc54a6a420af7135d4c7f6}
Q38_DRAFT_MANIFEST=qwen38-drafter.sha256
Q38_DRAFT_MANIFEST_OLD=qwen38-flash-next-dflash2.sha256
Q38_DRAFT_DL_GIB=1
Q38_SERVED_NAME=qwen38-flash-next-w4a16-intel
Q38_ENV_ID=qwen38-w4a16-intel
# Per-copy minimum available host RAM for Qwen3.8-Flash-Next (TP4: all 58 GiB experts in VRAM; TP2/TP1: cold experts in RAM)
Q38_RAM_TP4_GIB=32 Q38_RAM_TP2_GIB=48 Q38_RAM_TP1_GIB=64
Q38_PLE_RESIDENT_MIN_GIB=96   # auto-enable XEN_PLE_RESIDENT=1 in host-staged mode only when >= 96 GiB free per copy

# ---- flags ----------------------------------------------------------------------------------------------------------
MODEL_KIND=qwen4 MODEL_SET=0 BITS_SET=0
SMALL_OK=0 DRY=0 YES=0 SUDO_OK=0 FORCE=0 UNINSTALL=0 PURGE=0 SHARE=0 NOSERVE=0 USE_PREBAKED=0 NO_UI=0
CARDS_WANT= PCI_SEL= COPIES_OF=2 COPIES_OF_SET=0 MODEL_DIRS=() MODELS_ROOT= PORT=8000 HOST=127.0.0.1 UI_PORT= UI_ON=0 UI_FRONT=0
P2P_REQ=auto P2P_EFF=peer UNSAFE_CROSS_RC=0 SLOTS_SET= NO_DRAFTER=0 PLE_RESIDENT_EFF=
SRC_DIR=$HOME/models-src MODEL_OUT=$HOME/models/qwen4-35b-a3b-w4
Q38_DRAFT_OUT=$HOME/models/qwen38-flash-next-dflash2
WAIT_S=${BLINE_WAIT:-900}

usage() { sed -n '5,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; cat <<'EOF'

Flags:
  --model qwen4|qwen38  which model to install: qwen4 (Qwen4-35B-A3B, default) or qwen38 (Qwen3.8-Flash-Next, 4-card preset)
  --dry-run             print every action, change nothing (reads the machine only)
  --yes                 answer yes to downloads and disk questions (it never covers sudo; see --sudo)
  --sudo                allow the steps that need root (apt for oneAPI, card clocks) without asking each time
  --bits 4|8            (qwen4 only) 4-bit experts (default) or 8-bit experts (2 cards per copy recommended)
  --cards N             use the first N cards found (default: all, at most 8)
  --pci LIST            use exactly these cards, by PCI address, in this order (comma list: c3:00.0,cf:00.0 or
                        0000:c3:00.0,...). Instead of --cards. A card another program has open is refused.
  --copies-of 1|2|4     cards per server copy. qwen4: 2 (default) or 1. qwen38: 4 (default with >= 4 cards, all experts
                        in VRAM), 2 (experts in RAM), or 1 (experts in RAM).
  --p2p MODE            (qwen38 only) inter-card transport: auto (default: peer if all cards in a copy share one PCIe
                        root complex, else host), peer, host (safe across root complexes), or topo.
  --unsafe-cross-rc     (qwen38 only) allow --p2p peer even when cards span multiple PCIe root complexes (reset risk)
  --slots N             (qwen38 only) concurrent request slots per copy (default: 64 on 4 cards, 16 on 2, 4 on 1)
  --no-drafter          (qwen38 only) skip the third-party DFlash 2 drafter download and serve the main model alone
  --model-dir PATH      use model files already on disk: PATH and its sub-folders are searched by content. Give it more
                        than once for files in several places. Files found this way are only read, never changed or deleted.
  --models-dir PATH     where downloads go (qwen4: PATH/src and PATH/qwen4-35b-a3b-w4|-w8; qwen38: PATH/qwen38-w4a16-intel
                        and PATH/qwen38-flash-next-dflash2)
  --port N              the one port you use (default 8000) for both the OpenAI API (/v1) and web dashboard (/ui; / redirects to /ui);
                        internal copies listen on 127.0.0.1 at N+1, N+2, ... (with one copy and --no-ui, copy1 takes --port directly)
  --host ADDR           IPv4 address to listen on (default 127.0.0.1; 0.0.0.0 opens it to the network; the key is required)
  --ui-port N           optional separate loopback port for the web dashboard when there is ONE copy (default: same as --port,
                        single-port API + /ui). With several copies the router serves the dashboard on --port: http://<host>:<port>/ui
  --no-ui               start no web dashboard (with several copies the router then runs without its own /ui too)
  --share-host          other programs (another xenithium-server, vLLM, ...) use OTHER cards of this machine: run beside
                        them on B-Line's own cards. Without it the installer stops when it sees them. Off by default.
  --no-serve            stop after step 5 (checks, runtime, build, model, bake): nothing is started. Cards and ports
                        that are busy now are only warned about. Run again without it to serve.
  --force               run the driver and build steps again (model files and the bake are found by content)
  --build-from-source   compile the engine on this machine even when a prebuilt release is pinned and fits. Default: if the release
                        pinned in scripts/data/engine-release.json matches this machine (NEO compute runtime and oneAPI
                        versions, CPU, kernel, glibc, GPU), step 3 downloads and verifies it instead of compiling for 10-20
                        minutes; if it does not match, or none is pinned yet, step 3 compiles. When it fits, step 2 installs the
                        runtime libraries only: no oneAPI compiler (icpx) and no build tools are added, and no sudo is asked.
                        Not --from-source (the model).
  --downloader hf|native  native (default) is scripts/bline-fetch.py: no pipx/hf required, progress with ETA, resume,
                        every file's checksum checked as it arrives, and mirror fallback (covers pre-baked models,
                        drafters, and pinned Qwen3.8); hf uses the Hugging Face CLI (also used for --from-source)
  --import-dir DIR      (qwen4 pre-baked model, repeatable) look in DIR for model files you already have (any file name, any
                        folder; found by size, then sha256) and use them instead of downloading them; what is missing is
                        fetched with the native downloader. Nothing in DIR is changed. Needs the sizes list of the model
  --mirror NAME         (native downloader) use only this mirror from scripts/data/mirrors.json (a third-party mirror is used
                        only when you name it)
  --from-source         (qwen4 only) download Qwen's BF16 originals (~106 GB) and bake locally instead of the pre-baked download
  --small-cards         (qwen4 only) EXPERIMENTAL: also accept 12-16 GB Battlemage cards (Arc B580, Arc Pro B50): one card per
                        copy, the smallcard preset (docs/SMALLCARD.md), most experts in host RAM. Without it those cards are listed and left alone.
  --low-ram MODE        auto (default) | on | off. On a host with less than 40 GiB of RAM (qwen4) the installer writes the
                        low-RAM settings XEN_PLE_RESIDENT=0 XEN_PREFIX_CACHE_GIB=3 into copies.env (issues #11, #12; see
                        docs/install.md "Low-RAM hosts") and prints what it chose; on / off force it.
  --uninstall           stop the servers and remove only what this installer added; model files stay
  --purge-models        with --uninstall: also delete the model files this installer downloaded or baked
Env: BLINE_HOME (state, key, logs; default ~/.local/share/bline), BLINE_SPILL_GIB (KV spill cap per copy, or off),
     NEO_DIR, ZE_LOADER_DIR, XEN_ONEAPI, XEN_DNNL_ROOT (as in the cookbook), JOBS (parallel build jobs).
EOF
}

while [ $# -gt 0 ]; do
  case $1 in
    --model) MODEL_KIND=${2:?--model qwen4|qwen38}; MODEL_SET=1; shift ;;
    --dry-run) DRY=1 ;; --yes|-y) YES=1 ;; --sudo) SUDO_OK=1 ;; --force) FORCE=1 ;; --from-source) FROM_SOURCE=1 ;; --build-from-source) BUILD_FROM_SOURCE=1 ;;
    --downloader) DOWNLOADER=${2:?--downloader hf|native}; shift; case $DOWNLOADER in hf|native) ;; *) echo "install.sh: --downloader takes hf or native" >&2; exit 2 ;; esac ;;
    --import-dir) IMPORT_DIRS+=("$(realpath -m "${2:?--import-dir DIR}")"); shift ;;
    --mirror) MIRROR=${2:?--mirror NAME}; shift ;;
    --bits) BITS=${2:?--bits 4|8}; BITS_SET=1; shift ;;
    --cards) CARDS_WANT=${2:?--cards N}; shift ;;
    --pci) PCI_SEL=${2:?--pci LIST}; shift ;;
    --share-host) SHARE=1 ;; --no-serve) NOSERVE=1 ;; --small-cards) SMALL_OK=1 ;;
    --copies-of) COPIES_OF=${2:?--copies-of 1|2|4}; COPIES_OF_SET=1; shift ;;
    --p2p) P2P_REQ=${2:?--p2p auto|peer|host|topo}; shift ;;
    --unsafe-cross-rc) UNSAFE_CROSS_RC=1 ;;
    --slots) SLOTS_SET=${2:?--slots N}; shift ;;
    --no-drafter) NO_DRAFTER=1 ;;
    --model-dir) MODEL_DIRS+=("${2:?--model-dir PATH}"); shift ;;
    --models-dir) MODELS_ROOT=$(realpath -m "${2:?--models-dir PATH}"); shift ;;
    --port) PORT=${2:?--port N}; shift ;;
    --host) HOST=${2:?--host ADDR}; shift ;;
    --low-ram) LOW_RAM_REQ=${2:?--low-ram auto|on|off}; shift ;;
    --no-ui) NO_UI=1 ;;
    --ui-port) UI_PORT=${2:?--ui-port N}; shift ;;
    --uninstall) UNINSTALL=1 ;; --purge-models) PURGE=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "install.sh: unknown flag $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done
case $MODEL_KIND in qwen4|qwen38) ;; *) echo "install.sh: --model must be qwen4 or qwen38" >&2; exit 2 ;; esac
[[ $BITS =~ ^[48]$ ]] || { echo "install.sh: --bits must be 4 or 8" >&2; exit 2; }
case $LOW_RAM_REQ in auto|on|off) ;; *) echo "install.sh: --low-ram must be auto, on or off" >&2; exit 2 ;; esac
case $P2P_REQ in auto|peer|host|topo) ;; *) echo "install.sh: --p2p must be auto, peer, host or topo" >&2; exit 2 ;; esac
# What the model choice decides (paths, served name, the 8-bit download); run again when step 1's model choice changes it.
derive_model_vars() {
  if [ "$MODEL_KIND" = qwen38 ]; then
    [ "$BITS" = 4 ] || { echo "install.sh: --model qwen38 uses 4-bit (Intel AutoRound W4A16) only; --bits 8 is for --model qwen4" >&2; exit 2; }
    [[ $COPIES_OF =~ ^[124]$ ]] || { echo "install.sh: --copies-of for --model qwen38 must be 1, 2 or 4" >&2; exit 2; }
    if [ -n "$SLOTS_SET" ]; then
      [[ $SLOTS_SET =~ ^[0-9]+$ ]] && [ "$SLOTS_SET" -ge 1 ] && [ "$SLOTS_SET" -le 64 ] || { echo "install.sh: --slots must be 1..64" >&2; exit 2; }
    fi
    if [ -n "$MODELS_ROOT" ]; then SRC_DIR=$MODELS_ROOT; MODEL_OUT=$MODELS_ROOT/qwen38-w4a16-intel; Q38_DRAFT_OUT=$MODELS_ROOT/qwen38-flash-next-dflash2
    else SRC_DIR=$HOME/models; MODEL_OUT=$HOME/models/qwen38-w4a16-intel; Q38_DRAFT_OUT=$HOME/models/qwen38-flash-next-dflash2; fi
    SERVED_NAME=$Q38_SERVED_NAME
  else
    [[ $COPIES_OF =~ ^[12]$ ]] || { echo "install.sh: --copies-of must be 1 or 2" >&2; exit 2; }
    if [ -n "$MODELS_ROOT" ]; then SRC_DIR=$MODELS_ROOT/src; MODEL_OUT=$MODELS_ROOT/qwen4-35b-a3b-w$BITS
    else SRC_DIR=$HOME/models-src; MODEL_OUT=$HOME/models/qwen4-35b-a3b-w$BITS; fi
    if [ "$BITS" = 8 ]; then
      BAKED_REPO=$BAKED8_REPO; BAKED_REV=$BAKED8_REV; BAKED_MANIFEST=$BAKED8_MANIFEST
      BAKED_MIN_COMMIT=$BAKED8_MIN_COMMIT; BAKED_DL_GIB=$BAKED8_DL_GIB; BAKED_NEED_GIB=$BAKED8_NEED_GIB; BAKE_NEED_GIB=$BAKE8_NEED_GIB
      SERVED_NAME=qwen4-35b-a3b-w8
    fi
  fi
  SRC_DIR=$(realpath -m "$SRC_DIR"); MODEL_OUT=$(realpath -m "$MODEL_OUT"); Q38_DRAFT_OUT=$(realpath -m "$Q38_DRAFT_OUT")
}
derive_model_vars
[[ $PORT =~ ^[0-9]+$ ]] && [ "$PORT" -ge 1024 ] && [ "$PORT" -le 65000 ] || { echo "install.sh: --port must be 1024-65000" >&2; exit 2; }
[ -z "$UI_PORT" ] || { [[ $UI_PORT =~ ^[0-9]+$ ]] && [ "$UI_PORT" -ge 1024 ] && [ "$UI_PORT" -le 65000 ] || { echo "install.sh: --ui-port must be 1024-65000" >&2; exit 2; }; }
[ -z "$CARDS_WANT" ] || { [[ $CARDS_WANT =~ ^[0-9]+$ ]] && [ "$CARDS_WANT" -ge 1 ] || { echo "install.sh: --cards must be a number >= 1" >&2; exit 2; }; }
[[ $HOST =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ || $HOST == localhost ]] || { echo "install.sh: --host takes an IPv4 address (127.0.0.1, 0.0.0.0, or one of this machine's)" >&2; exit 2; }
# --pci: full lower-case addresses (0000:c3:00.0), in the order given, each once
PCI_LIST=()
if [ -n "$PCI_SEL" ]; then
  [ -z "$CARDS_WANT" ] || { echo "install.sh: use --pci or --cards, not both" >&2; exit 2; }
  IFS=, read -ra _pl <<<"$PCI_SEL,"
  for a in "${_pl[@]}"; do
    a=${a,,}; [[ $a =~ ^[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$ ]] && a=0000:$a
    [[ $a =~ ^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$ ]] || { echo "install.sh: --pci: '$a' is not a PCI address (like c3:00.0 or 0000:c3:00.0; lspci -D lists them)" >&2; exit 2; }
    [[ " ${PCI_LIST[*]} " != *" $a "* ]] || { echo "install.sh: --pci: $a is listed twice" >&2; exit 2; }
    PCI_LIST+=("$a")
  done
  unset _pl a
fi
for i in "${!MODEL_DIRS[@]}"; do MODEL_DIRS[$i]=$(realpath -m "${MODEL_DIRS[$i]}"); done
# not as root: the downloads, the build and the servers belong to your user; the few root steps ask for sudo themselves
if [ "$(id -u)" = 0 ] && [ "${BLINE_ALLOW_ROOT:-0}" != 1 ]; then
  echo "install.sh: run it as your own user, not as root or with sudo. It asks for sudo itself for the few steps that need it." >&2; exit 2
fi
# BLINE_HOME gets state, the key, logs and KV spill files, and --uninstall deletes named entries in it: never / or $HOME
BLINE_HOME=$(realpath -m "$BLINE_HOME")
case $BLINE_HOME in /|"$(realpath -m "$HOME")"|"$REPO") echo "install.sh: BLINE_HOME=$BLINE_HOME: use a folder of its own (default ~/.local/share/bline)" >&2; exit 2 ;; esac

export NEO_DIR=$(realpath -m "${NEO_DIR:-$HOME/neo-26.44.40734.8}")
if [ -z "${ZE_LOADER_DIR:-}" ]; then ZE_LOADER_DIR=$HOME/ze-loader-1.34.0; fi
ZE_LOADER_DIR=$(realpath -m "$ZE_LOADER_DIR")

# ---- output helpers -----------------------------------------------------------------------------------------------
if [ -t 1 ]; then B=$'\e[1m'; G=$'\e[32m'; Y=$'\e[33m'; R=$'\e[31m'; Z=$'\e[0m'; else B= G= Y= R= Z=; fi
say()  { printf '%s\n' "$*"; }
ok()   { printf '  %sok%s    %s\n' "$G" "$Z" "$*"; }
warn() { printf '  %swarn%s  %s\n' "$Y" "$Z" "$*"; }
info() { printf '        %s\n' "$*"; }
skip() { printf '  %sskip%s  %s\n' "$G" "$Z" "$*"; }
plan() { printf '  %s+%s %s\n' "$B" "$Z" "$*"; }          # an action (printed in dry-run, announced when run)
STEP=
step() { STEP=$2; printf '\n%s[%s/7] %s%s\n' "$B" "$1" "$2" "$Z"; }
die()  { printf '  %sSTOP%s  %s\n' "$R" "$Z" "$*" >&2; exit 1; }
trap 'rc=$?; if [ $rc -ne 0 ] && [ -n "$STEP" ] && [ $DRY = 0 ] && [ $UNINSTALL = 0 ]; then
  printf "\ninstall.sh stopped in step \"%s\". Fix the line marked STOP, then run the same command again: finished steps are skipped and it resumes here.\n" "$STEP" >&2; fi' EXIT

q38_dl_fail_msg() {  # text for a failed Qwen3.8 download
  local m="the download of $Q38_REPO from Hugging Face failed (network, disk space, or the repository is not there)."
  case $Q38_REPO in nxtlvltech/*) m="$m B-Line's own int4 checkpoint (nxtlvltech/Qwen3.8-Flash-Next-B-Line-int4) is not installed by this script: download it yourself with hf and give the folder to --model-dir. Unset BLINE_Q38_REPO to download Intel's public checkpoint." ;; esac
  echo "$m Run the installer again to resume."
}
act() {  # act "what" cmd...   : dry-run prints, otherwise prints and runs
  local what=$1; shift
  if [ $DRY = 1 ]; then
    plan "$what"
    if [ "$1" = hf_dl ]; then info "HF_XET_HIGH_PERFORMANCE=1 $2 download $3 --revision $4 --local-dir $5 --max-workers ${BLINE_HF_WORKERS:-16}"; else info "$(printf '%s' "$*" | sed -E 's#(https?://)[^/@ ]*@#\1***@#g; s#([?&](token|key|access_token|sig|signature|auth)=)[^& ]*#\1***#Ig; s#(hf_|sk-|ghp_)[A-Za-z0-9_-]{8,}#\1***#g')"; fi
    return 0
  fi
  plan "$what"; "$@"
}
fetch_data_dir() {
  if [ -f "$DATA/mirrors.json" ]; then printf '%s' "$DATA"; else printf '%s' "$REPO/scripts/data"; fi
}
fetch_import() {
  local dest=$1; shift; local rc=0
  python3 -I "$REPO/scripts/bline-fetch.py" import-local --dest "$dest" "$@" || rc=$?
  [ $rc = 0 ] || [ $rc = 3 ] || die "bline-fetch import-local failed (exit $rc, see above); nothing was changed in the folders you gave."
}
confirm() {  # confirm "question"  (downloads, disk, RAM plan). 0 = yes
  if [ $DRY = 1 ]; then info "(would ask) $1"; return 0; fi
  if [ $YES = 1 ]; then info "$1 -> yes (--yes)"; return 0; fi
  if [ -t 0 ]; then local a; read -r -p "        $1 [y/N] " a; [[ $a == [yY]* ]]; return; fi
  info "$1 -> needs a yes: run again with --yes (no terminal here)"; return 1
}
confirm_sudo() {  # confirm_sudo "why" ; 0 = allowed
  if [ $DRY = 1 ]; then info "(would ask before sudo) $1"; return 0; fi
  if [ $SUDO_OK = 1 ]; then info "sudo: $1 (allowed by --sudo)"; return 0; fi
  if [ -t 0 ]; then local a; read -r -p "        needs root (sudo): $1. Run it? [y/N] " a; [[ $a == [yY]* ]]; return; fi
  info "needs root (sudo): $1. No terminal to ask on: run again with --sudo, or do it yourself and run this again."; return 1
}

# ---- state ----------------------------------------------------------------------------------------------------------
STATE=$BLINE_HOME/state ADDED=$BLINE_HOME/added.list CONF=$BLINE_HOME/paths.conf
mkhome() { mkdir -p "$BLINE_HOME" && chmod 700 "$BLINE_HOME"; }   # yours only: the key, and KV spill files of your chats
done_step() { [ $FORCE = 0 ] && [ -f "$STATE" ] && grep -qx "done:$1" "$STATE"; }
mark_done() { [ $DRY = 1 ] && return 0; mkhome; grep -qx "done:$1" "$STATE" 2>/dev/null || echo "done:$1" >> "$STATE"; }
added() {  # added TYPE PATH   (only things this installer created; recorded BEFORE the step runs, so a step that
           # stops half way is still cleaned up by --uninstall)
  [ $DRY = 1 ] && return 0; mkhome
  grep -qxF "$1	$2" "$ADDED" 2>/dev/null || printf '%s\t%s\n' "$1" "$2" >> "$ADDED"
}
is_added() { [ -f "$ADDED" ] && grep -qxF "$1	$2" "$ADDED"; }
conf_set() { [ $DRY = 1 ] && return 0; mkhome; touch "$CONF"; { grep -v "^$1=" "$CONF" || true; printf '%s=%q\n' "$1" "$2"; } > "$CONF.new"; mv "$CONF.new" "$CONF"; }
# our own processes carry BLINE_TAG=<BLINE_HOME>:<name> (bline-ctl.sh); a pid file is only trusted when the process has it
env_tag() {  # env_tag PID : prints the process's BLINE_TAG (empty when it has none or is gone)
  local l; while IFS= read -r -d '' l; do case $l in BLINE_TAG=*) printf '%s' "${l#BLINE_TAG=}"; return 0 ;; esac; done 2>/dev/null < "/proc/$1/environ"
  return 0
}
tagged() { local p; p=$(cat "$1" 2>/dev/null) || return 1; [[ $p =~ ^[0-9]+$ ]] || return 1; [ "$(env_tag "$p")" = "$BLINE_HOME:$2" ]; }
sup_running() { tagged "$BLINE_HOME/run/supervisor.pid" supervisor; }
BF16_DIR= BAKED_DIR= Q38_DIR= DRAFTER_DIR= Q38_DRAFTER_DIR=
# shellcheck disable=SC1090
[ -f "$CONF" ] && . "$CONF"

# ---- small readers ------------------------------------------------------------------------------------------------
rd() { local v; v=$(cat "$1" 2>/dev/null) || v=; printf '%s' "${v:-$2}"; }
meminfo_gib() { awk -v k="$1" '$1==k":" {printf "%d", $2/1048576}' "$MEMINFO"; }
free_gib() {  # free GiB on the file system that holds (or would hold) $1
  if [ -n "${BLINE_FAKE_DISK_GB:-}" ]; then echo "$BLINE_FAKE_DISK_GB"; return; fi
  local p=$1; while [ ! -e "$p" ] && [ "$p" != / ]; do p=$(dirname "$p"); done
  df -Pk "$p" | awk 'NR==2 {printf "%d", $4/1048576}'
}
port_busy() {  # port_busy PORT : something listens on it (on 127.0.0.1, or on the --host address)
  (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null && return 0
  case $HOST in 0.0.0.0|127.0.0.1|localhost) return 1 ;; esac
  (exec 3<>"/dev/tcp/$HOST/$1") 2>/dev/null
}
sys_has_lib() {
  if [ -n "${BLINE_FAKE_LIBS+x}" ]; then case " $BLINE_FAKE_LIBS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; fi
  ldconfig -p 2>/dev/null | grep -qF "$1 "
}
sys_has_hdr() {  # a header under /usr/include (the build needs level_zero/ze_api.h: the libze-dev package)
  if [ -n "${BLINE_FAKE_LIBS+x}" ]; then case " $BLINE_FAKE_LIBS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; fi
  [ -e "/usr/include/$1" ]
}
du_gib() { [ -e "$1" ] || { echo 0; return; }; du -sk "$1" 2>/dev/null | awk '{printf "%d", $1/1048576}'; }
# who has a card open: the processes whose open files include one of the card's render nodes (/dev/dri/renderD*).
# Processes of other users cannot be seen without root.
DEV_DRI=${BLINE_DEV_DRI:-/dev/dri}
render_nodes() {  # render_nodes PCI_ADDR : the card's render node paths, comma separated (empty when unknown)
  local r out=
  for r in "$SYSFS/bus/pci/devices/$1/drm"/renderD*; do [ -e "$r" ] && out="$out${out:+,}$DEV_DRI/$(basename "$r")"; done
  printf '%s' "$out"
}
node_holders() {  # node_holders NODES : "PID COMM" of each process that has one of NODES (comma list) open and is not ours
  local n args=() f p
  IFS=, read -ra n <<<"$1"
  for f in "${n[@]}"; do [ -n "$f" ] && args+=(${args[0]+-o} -lname "$(printf '%s' "$f" | sed 's/[][*?\\]/\\&/g')"); done
  [ "${#args[@]}" -gt 0 ] || return 0
  { find /proc/[0-9]*/fd -maxdepth 1 \( "${args[@]}" \) 2>/dev/null || true; } | while IFS= read -r f; do p=${f#/proc/}; echo "${p%%/*}"; done | sort -un |
    while read -r p; do
      [ "$p" != $$ ] || continue
      [[ $(env_tag "$p") == "$BLINE_HOME:"* ]] && continue   # one of our own copies
      printf '%s %s\n' "$p" "$(cat "/proc/$p/comm" 2>/dev/null || echo '?')"
    done
}
hf_tool() { if command -v hf >/dev/null 2>&1; then echo hf; elif command -v huggingface-cli >/dev/null 2>&1; then echo huggingface-cli; fi; }

# ---- what is a model folder? (by content, not by name) ----------------------------------------------------------
classify() {  # prints: bf16 | baked | q38-int4 | drafter | partial-<kind> | other-bits | other-quant | other-drafter | none
  python3 -I - "$1" "$BITS" "$MODEL_KIND" <<'PY'
import json, os, sys
d, want_bits, kind = sys.argv[1], int(sys.argv[2]), sys.argv[3]
def big(p, n=1000):
    try: return os.path.getsize(p) > n
    except OSError: return False
try: c = json.load(open(os.path.join(d, "config.json")))
except Exception: print("none"); sys.exit()
arch = " ".join(c.get("architectures") or [])
mtype = c.get("model_type") or (c.get("text_config") or {}).get("model_type") or ""
if "DFlash" in arch:
    h = c.get("hidden_size") or (c.get("text_config") or {}).get("hidden_size")
    if kind == "qwen38" and h is not None and h != 2560:
        print("other-drafter"); sys.exit()
    if kind == "qwen4" and h is not None and h != 2048:
        print("other-drafter"); sys.exit()
    ok = big(os.path.join(d, "model.safetensors"), 10_000_000)
    if not ok:
        idx = os.path.join(d, "model.safetensors.index.json")
        try:
            files = sorted(set(json.load(open(idx))["weight_map"].values()))
            ok = bool(files) and all(big(os.path.join(d, f)) for f in files)
        except Exception:
            ok = False
    print("drafter" if ok else "partial-drafter"); sys.exit()

if kind == "qwen38":
    if "Qwen4Exp" not in arch and mtype != "qwen4_exp":
        print("none"); sys.exit()
    q = c.get("quantization_config") or (c.get("text_config") or {}).get("quantization_config") or {}
    if not q or q.get("bits") != 4 or q.get("group_size") != 128 or q.get("sym") is not True:
        print("other-quant"); sys.exit()
    if q.get("quant_method") not in ("auto-round", "xenithium"):
        print("other-quant"); sys.exit()
    idx = os.path.join(d, "model.safetensors.index.json")
    if os.path.isfile(idx):
        try: files = sorted(set(json.load(open(idx))["weight_map"].values()))
        except Exception: files = None
        if not files: print("partial-q38"); sys.exit()
        bad = [f for f in files if not big(os.path.join(d, f))]
        print("partial-q38" if bad else "q38-int4"); sys.exit()
    # Future B-Line baked layout (no index file: experts-LNN + trunk-* + ple-*)
    n = (c.get("text_config") or {}).get("num_hidden_layers") or c.get("num_hidden_layers") or 0
    try: names = os.listdir(d)
    except OSError: names = []
    ok = n > 0 and all(big(os.path.join(d, "experts-L%02d.safetensors" % l)) for l in range(n))
    ok = ok and any(f.startswith("trunk-") and f.endswith(".safetensors") and big(os.path.join(d, f)) for f in names)
    ok = ok and any(f.startswith("ple-") and f.endswith(".safetensors") and big(os.path.join(d, f)) for f in names)
    print("q38-int4" if ok else "partial-q38"); sys.exit()

# qwen4
if "Qwen4Moe" not in arch: print("none"); sys.exit()
q = c.get("quantization_config") or (c.get("text_config") or {}).get("quantization_config") or {}
if q:
    # this port's bake (xenithium-bake assemble): no index file; experts-LNN, trunk-NN and ple-int8-* files instead
    if q.get("quant_method") not in ("auto-round", "xenithium") or "xenithium_bake" not in q or q.get("bits") not in (4, 8):
        print("other-quant"); sys.exit()
    if q.get("bits") != want_bits: print("other-bits"); sys.exit()
    n = (c.get("text_config") or {}).get("num_hidden_layers") or c.get("num_hidden_layers") or 0
    try: names = os.listdir(d)
    except OSError: names = []
    ok = n > 0 and all(big(os.path.join(d, "experts-L%02d.safetensors" % l)) for l in range(n))
    ok = ok and any(f.startswith("trunk-") and f.endswith(".safetensors") and big(os.path.join(d, f)) for f in names)
    ok = ok and any(f.startswith("ple-int8-") and f.endswith(".safetensors") and big(os.path.join(d, f)) for f in names)
    print("baked" if ok else "partial-baked"); sys.exit()
idx = os.path.join(d, "model.safetensors.index.json")
try: files = sorted(set(json.load(open(idx))["weight_map"].values()))
except Exception: files = None
if files is None:
    print("partial-bf16"); sys.exit()
bad = [f for f in files if not big(os.path.join(d, f))]
print("partial-bf16" if bad else "bf16")
PY
}
scan_dir() {  # scan_dir PATH : fills BF16_DIR / BAKED_DIR / Q38_DIR / DRAFTER_DIR with the first folders of each kind
  [ -d "$1" ] || return 0
  local cfg d k
  while IFS= read -r cfg; do
    d=$(dirname "$cfg"); k=$(classify "$d")
    case $k in
      bf16)     [ -n "$BF16_DIR" ]  || BF16_DIR=$d ;;
      baked)    [ -n "$BAKED_DIR" ] || BAKED_DIR=$d ;;
      q38-int4) [ -n "$Q38_DIR" ]   || Q38_DIR=$d ;;
      drafter)
        if [ "$MODEL_KIND" = qwen38 ]; then [ -n "$Q38_DRAFTER_DIR" ] || Q38_DRAFTER_DIR=$d
        else [ -n "$DRAFTER_DIR" ] || DRAFTER_DIR=$d; fi ;;
      partial-*) info "found $d: looks like a $k, not all files are there; not used" ;;
      other-bits)
        if [ "$BITS" = 8 ]; then info "found $d: this port's 4-bit baked model; not used with --bits 8"
        else info "found $d: this port's 8-bit baked model (pass --bits 8 to use it)"; fi ;;
      other-drafter) info "found $d: a DFlash 2 drafter for another model size; not used" ;;
      other-quant)
        if [ "$MODEL_KIND" = qwen38 ]; then info "found $d: a Qwen3.8 folder that is not a supported symmetric int4 g128 checkpoint; not used"
        else info "found $d: a quantized Qwen4 that is not this port's baked format; not used"; fi ;;
    esac
  done < <(find "$1" -maxdepth 3 -name config.json 2>/dev/null | sort)
}
valid_kind() { [ -n "$2" ] && [ "$(classify "$2")" = "$1" ]; }

# ---- layout ---------------------------------------------------------------------------------------------------------
CARD_ADDR=() CARD_DEV=() CARD_NAME=() CARD_WIDTH=() CARD_DRV=() OTHER_INTEL=0 N_B70=0 N_B65=0 N_B60=0 N_SMALL12=0 N_SMALL16=0 SMALL_SEEN=() UNSUPPORTED_SEEN=()
detect_cards() {
  local d v dev cls name real rpd
  for d in "$SYSFS"/bus/pci/devices/*; do
    [ -e "$d/vendor" ] || continue
    v=$(rd "$d/vendor" ""); [ "$v" = 0x8086 ] || continue
    cls=$(rd "$d/class" ""); case $cls in 0x03*) ;; *) continue ;; esac
    dev=$(rd "$d/device" ""); dev=${dev#0x}
    case $dev in
      e223) name="Arc Pro B70 (32 GB)" ;;
      e222) name="Arc Pro B65 (32 GB)" ;;
      e211) name="Arc Pro B60 (24 GB)" ;;
      # 10-16 GB Battlemage (docs/SMALLCARD.md): only with --small-cards, else listed and left alone. PCI ids from the xe
      # driver's list (B580 e20b, B570 e20c, Pro B50 e212); not seen on a native card by us.
      e20b|e20c|e212)
        case $dev in e20b) name="Arc B580 (12 GB)" ;; e20c) name="Arc B570 (10 GB)" ;; *) name="Arc Pro B50 (16 GB)" ;; esac
        if [ "$SMALL_OK" != 1 ]; then SMALL_SEEN+=("$name at $(basename "$d")"); OTHER_INTEL=$((OTHER_INTEL+1)); continue; fi ;;
      # Alchemist (Xe-HPG: A770 56a0 / A750 56a1 / A580 56a2 / A380 56a5 ...): the kernels here are Xe2 (Battlemage) only
      56a0|56a1|56a2|56a5|56a6|5690|5691|5692|5693|5694|5695|5696|5697|56b0|56b1|56b2|56b3)
        UNSUPPORTED_SEEN+=("Arc Alchemist (A-series) $dev at $(basename "$d")"); OTHER_INTEL=$((OTHER_INTEL+1)); continue ;;
      *) OTHER_INTEL=$((OTHER_INTEL+1)); continue ;;
    esac
    CARD_ADDR+=("$(basename "$d")"); CARD_DEV+=("$dev"); CARD_NAME+=("$name")
    # The slot link is the one at the host's root port. The card itself often reports x1 2.5 GT/s (an internal link
    # behind the card's own PCIe switch), which says nothing about the slot.
    real=$(readlink -f "$d" 2>/dev/null || echo "$d"); rpd=$d
    if [[ $real =~ ^(.*/pci[0-9a-f]{4}:[0-9a-f]{2})/([^/]+) ]]; then rpd=${BASH_REMATCH[1]}/${BASH_REMATCH[2]}; fi
    CARD_WIDTH+=("$(rd "$rpd/current_link_width" ?)/$(rd "$rpd/max_link_width" ?) $(rd "$rpd/current_link_speed" ?)")
    CARD_DRV+=("$( [ -L "$d/driver" ] && basename "$(readlink "$d/driver")" || echo none )")
  done
}

LAY_NAME=() LAY_CARDS=() LAY_PORT=() ROUTER_PORT= USE_CARDS=0 LEFTOVER_CARDS=0
compute_layout() {  # from MODEL_KIND, USE_CARDS, COPIES_OF, PORT, and the RAM limit in MAX_COPIES
  local n=$USE_CARDS i=0 lists=() c
  LEFTOVER_CARDS=0
  if [ "$MODEL_KIND" = qwen38 ]; then
    if [ "$COPIES_OF" = 4 ]; then
      while [ $((i+3)) -lt $n ]; do lists+=("$i,$((i+1)),$((i+2)),$((i+3))"); i=$((i+4)); done
      LEFTOVER_CARDS=$((n - i))
    elif [ "$COPIES_OF" = 2 ]; then
      while [ $((i+1)) -lt $n ]; do lists+=("$i,$((i+1))"); i=$((i+2)); done
      LEFTOVER_CARDS=$((n - i))
    else
      while [ $i -lt $n ]; do lists+=("$i"); i=$((i+1)); done
    fi
    WANT_COPIES=${#lists[@]}
    if [ -n "${MAX_COPIES:-}" ] && [ "${#lists[@]}" -gt "$MAX_COPIES" ]; then lists=("${lists[@]:0:$MAX_COPIES}"); fi
  else
    if [ "$COPIES_OF" = 1 ]; then while [ $i -lt $n ]; do lists+=("$i"); i=$((i+1)); done
    else
      while [ $((i+1)) -lt $n ]; do lists+=("$i,$((i+1))"); i=$((i+2)); done
      [ $i -lt $n ] && lists+=("$i")
    fi
    WANT_COPIES=${#lists[@]}
    if [ "$BITS" = 8 ] && [ -n "${RAM_AV:-}" ]; then
      # 8-bit: a 1-card copy also keeps the experts that do not fit its card in host RAM (about 30 GiB), a 2-card copy does not
      local budget=$((RAM_AV - RAM_MARGIN_GIB)) kept=()
      for c in "${lists[@]}"; do
        case $c in *,*) i=$ENGRAM_GIB ;; *) i=$((ENGRAM_GIB + W8_ONE_CARD_EXPERTS_GIB)) ;; esac
        [ "$budget" -ge "$i" ] || break
        budget=$((budget - i)); kept+=("$c")
      done
      lists=(${kept[@]+"${kept[@]}"})
    elif [ -n "${MAX_COPIES:-}" ] && [ "${#lists[@]}" -gt "$MAX_COPIES" ]; then lists=("${lists[@]:0:$MAX_COPIES}"); fi
  fi
  LAY_NAME=() LAY_CARDS=() LAY_PORT=() ROUTER_PORT=
  UI_ON=0 UI_FRONT=0
  if [ "${#lists[@]}" = 1 ]; then
    LAY_NAME=(copy1); LAY_CARDS=("${lists[0]}")
    if [ "$NO_UI" = 0 ] && { [ -z "$UI_PORT" ] || [ "$UI_PORT" = "$PORT" ]; }; then
      LAY_PORT=("$((PORT+1))")
      UI_PORT=$PORT
      UI_ON=1
      UI_FRONT=1
    elif [ "$NO_UI" = 0 ]; then
      LAY_PORT=("$PORT")
      UI_ON=1
    else
      LAY_PORT=("$PORT")
      UI_PORT=
    fi
  else
    ROUTER_PORT=$PORT i=0
    for c in "${lists[@]}"; do i=$((i+1)); LAY_NAME+=("copy$i"); LAY_CARDS+=("$c"); LAY_PORT+=("$((PORT+i))"); done
  fi
}

layout_summary() {
  local i t4=0 t2=0 t1=0
  for i in "${!LAY_NAME[@]}"; do
    case ${LAY_CARDS[$i]} in
      *,*,*,*) t4=$((t4+1)) ;;
      *,*)     t2=$((t2+1)) ;;
      *)       t1=$((t1+1)) ;;
    esac
    info "${LAY_NAME[$i]}: card(s) $(ze_list "${LAY_CARDS[$i]}")  port ${LAY_PORT[$i]}  log $BLINE_HOME/logs/${LAY_NAME[$i]}.log  KV spill $BLINE_HOME/spill/${LAY_NAME[$i]}"
  done
  [ -z "$ROUTER_PORT" ] || info "router: port $ROUTER_PORT (the one you use) -> least-busy copy, same conversation to the same copy"
  [ "$UI_FRONT" != 1 ] || info "web ui + api: port $UI_PORT (the one you use) -> /v1 and /ui on one port (/ redirects to /ui)"
  if [ "$MODEL_KIND" = qwen38 ]; then
    if [ $t4 -gt 0 ]; then
      if [ "$P2P_EFF" = peer ]; then
        if [ -z "$ROUTER_PORT" ]; then
          info "speed (measured, 4 cards in one PCIe root complex, upstream hard bench): 1 user ~250 tok/s on normal answers (busy box, 8 Dec; 298 on a quiet box, earlier build, 7 Dec); 16 users together 746 tok/s; 64 users together 935 tok/s"
          info "(community reports ~85 tok/s on 1x B70 and under 150 on 4 cards with other engines; 1-user speed drops when other programs keep the box busy)"
        else
          info "speed: per 4-card copy (measured in one PCIe root complex, upstream hard bench): 1 user ~250 tok/s on normal answers (busy box, 8 Dec; 298 on a quiet box, earlier build, 7 Dec); 16 users 746 tok/s; 64 users 935 tok/s."
          info "all users together, ESTIMATE ONLY, not measured on this layout: about $((t4*746)) tok/s at 16 users/copy, about $((t4*935)) tok/s at 64 users/copy"
          info "(multi-copy router and host contention are not measured on this layout)"
        fi
      else
        info "speed (host-staged / topology transport, XEN_P2P_MODE=$P2P_EFF): safe across PCIe root complexes; slower than direct-P2P same-RC (~250 / 746 / 935 tok/s); exact host-staged hard-bench numbers pending verification on this build"
      fi
    elif [ $t2 -gt 0 ]; then
      info "speed (2 cards, cold experts in host RAM): upstream standard-bench reference ~145 tok/s (1 user) / ~214 tok/s (16 users); hard-bench on this build not measured (4 cards keep all 58 GiB of experts in VRAM)"
    else
      info "speed (1 card, most experts in host RAM): not measured on this build (slower than 2-card because ~40 GiB of experts stream over PCIe/CPU); 4 cards keep all 58 GiB of experts in VRAM"
    fi
    return 0
  fi
  if [ "$BITS" = 8 ]; then
    if [ $t1 = 0 ]; then
      if [ -z "$ROUTER_PORT" ]; then
        info "speed (measured, 2 cards, 8-bit on a shared host): 1 user 364 tok/s (4-bit same session: 424); 16 users together 801 tok/s (4-bit: 839)"
      else
        info "speed: one user 364 tok/s on a 2-card 8-bit copy (measured on a shared host; 4-bit same session: 424)."
        info "all users together, ESTIMATE ONLY, not measured on this layout: about $((t2*801)) tok/s at 16 users per copy"
        info "(per 2-card 8-bit copy measured on a shared host: 801 tok/s; the router and the copies sharing one host are not measured)"
      fi
    else
      [ $t2 = 0 ] || info "speed: one user 364 tok/s on a 2-card 8-bit copy, 801 tok/s together at 16 users (measured on a shared host; 4-bit same session: 424 / 839)."
      info "speed on a 1-card 8-bit copy (measured on one Arc Pro B70): 1 user about 152 tok/s, 4 users together 186 tok/s, 16 users together 171 tok/s. (4-bit on one card: 334 for one user.)"
    fi
  elif [ "$N_SMALL" -gt 0 ]; then
    if [ "$SMALL_CLASS" = 12 ]; then info "speed (measured on a 32 GB B70 capped to 12 GB, with the drafter; not measured on a native 12 GB card): 101-159 tok/s for one user depending on the text, 137 on a mixed benchmark; answer quality equal to the full card on our 97.1 % test set (docs/SMALLCARD.md)"
    else info "speed (measured on a 32 GB B70 capped to 16 GB, with the drafter; not measured on a native 16 GB card): 152-270 tok/s for one user depending on the text, 210 on a mixed benchmark; answer quality equal to the full card on our 97.1 % test set (docs/SMALLCARD.md)"; fi
    info "one user per copy; a long chat is limited to $([ "$SMALL_CLASS" = 12 ] && echo 65,536 || echo 131,072) tokens"
  elif [ "$N_B60" = "$USE_CARDS" ]; then
    if [ -z "$ROUTER_PORT" ]; then
      if [ $t2 = 1 ]; then info "speed (measured on 2 x Arc Pro B60, 24 GB, tester report #4): 1 user 332 tok/s (16 users not measured)"
      else info "speed (measured on 1 x Arc Pro B60, 24 GB, tester report): 1 user 201 tok/s; 16 users together 273 tok/s"; fi
    else
      info "speed (measured on single Arc Pro B60 copies, 24 GB): 1 user 332 tok/s on a 2-card copy, 201 tok/s on a 1-card copy; multi-copy total is not measured on B60."
    fi
  elif [ "$N_B65" = "$USE_CARDS" ]; then
    if [ -z "$ROUTER_PORT" ]; then
      if [ $t2 = 1 ]; then info "speed (measured on 2 x Arc Pro B65, 32 GB, tester report #2): 1 user 328 tok/s; 16 users together 931 tok/s"
      else info "speed (measured on 1 x Arc Pro B65, 32 GB, tester report #2): 1 user 263 tok/s (16 users not measured)"; fi
    else
      info "speed (measured on single Arc Pro B65 copies, 32 GB, #2): 1 user 328 tok/s on a 2-card copy (931 total at 16), 263 tok/s on a 1-card copy; multi-copy total is not measured on B65."
    fi
  elif [ -z "$ROUTER_PORT" ]; then
    if [ $t2 = 1 ]; then info "speed (measured, 2 cards): 1 user 443 tok/s; 16 users together 1,122 tok/s"
    else info "speed (measured, 1 card): 1 user 334 tok/s; 16 users together 773 tok/s"; fi
  else
    info "speed: one user stays 443 tok/s on a 2-card copy and about 334 on a 1-card copy (measured on single copies)."
    if [ $t2 = 0 ] && [ $t1 = 2 ]; then
      info "all users together: 1,557-1,570 tok/s at 16 users per copy (measured on our two B70 cards through the router, 2 runs)"
    else
      info "all users together, ESTIMATE ONLY, not measured on this layout: about $((t2*1122 + t1*773)) tok/s at 16 users per copy"
      info "(per copy measured: 1,122 for 2 cards, 773 for 1 card; the router and the copies sharing one host are not measured)"
    fi
  fi
}

# =====================================================================================================================
# a failed optional speed setting: say what it needs and that skipping it is fine (we never run sudo ourselves; only the asked one)
optional_fail() {  # optional_fail WHAT   (the error text is in $BLINE_HOME/.sysfs.err)
  local e; e=$(tr '\n' ' ' < "$BLINE_HOME/.sysfs.err" 2>/dev/null | sed 's/ *$//'); rm -f "$BLINE_HOME/.sysfs.err"
  warn "could not set $1${e:+ ($e)}. This setting is optional: it needs root write access to the kernel's sysfs files (sudo, outside a container; a locked-down kernel refuses even root, 'Operation not permitted'). B-Line installs and serves without it; decode may be a little slower. You can skip it, or set it by hand later (cookbook step 6b)."
}
sudo_write() { printf '%s\n' "$1" | sudo tee "$2" >/dev/null; }   # sudo_write VALUE SYSFS_FILE
uninstall() {
  say "${B}B-Line uninstall$([ $DRY = 1 ] && echo ' (dry run)')${Z}"
  if [ -d "$BLINE_HOME" ] && [ ! -f "$BLINE_HOME/state" ] && [ ! -f "$ADDED" ] && [ ! -f "$BLINE_HOME/layout" ]; then
    info "$BLINE_HOME holds no B-Line state (no state, added.list or layout): nothing to do, nothing removed."; exit 0
  fi
  if [ -d "$BLINE_HOME/run" ]; then
    # a copy that is still running keeps its pid file: removing the files below would leave it running with nothing
    # that can stop it (BLINE_STOP_KILL=0 makes stop leave one that outlives SIGTERM)
    act "stop the servers" env BLINE_HOME="$BLINE_HOME" BLINE_NO_CLOCK_NOTE=1 "$REPO/scripts/bline-ctl.sh" stop </dev/null ||
      die "not everything stopped (named above), so nothing was removed. Stop it (scripts/bline-ctl.sh stop), then run --uninstall again."
  fi
  if [ ! -f "$ADDED" ]; then info "nothing recorded as added ($ADDED missing)"; fi
  local t p
  if [ -f "$ADDED" ]; then
    while IFS=$'\t' read -r t p <&3; do
      [ -n "$p" ] || continue
      # never a top-level or system folder, your home, the repo or BLINE_HOME itself, nor a path with ..
      case ${p%/} in ""|/|/*/..|*/../*|"$HOME"|"$REPO"|"$BLINE_HOME"|/usr|/usr/*|/etc|/etc/*|/var|/bin|/sbin|/lib*|/opt|/boot|/boot/*|/sys|/sys/*|/proc|/proc/*|/dev|/dev/*|/home|/root|/srv|/tmp|/mnt|/media) info "refusing to remove $p"; continue ;; /*) ;; *) continue ;; esac
      case $t in
        model)
          if [ $PURGE = 1 ]; then
            if [ -e "$p" ]; then act "delete model files $p (--purge-models)" rm -rf -- "$p" </dev/null; fi
          else info "keep model files $p (add --purge-models to delete)"; fi ;;
        dir|file)
          if [ -e "$p" ] || [ -L "$p" ]; then act "remove $p" rm -rf -- "$p" </dev/null; fi ;;
        envbak)  # your own models/<id>.env from before the install (the serve scripts rewrite that file)
          if [ -f "$p.before-bline" ]; then act "put back your $p" mv -f -- "$p.before-bline" "$p"; fi ;;
        pipx) if command -v pipx >/dev/null 2>&1; then act "remove the hf tool" pipx uninstall huggingface_hub </dev/null || true; fi ;;
        clocks) ;;
      esac
    done 3< "$ADDED"
  fi
  if [ -f "$BLINE_HOME/clocks.saved" ] || [ -f "$BLINE_HOME/aspm.saved" ]; then
    if confirm_sudo "put the card minimum clocks and the PCIe power policy back to the values saved before"; then
      local f v
      while read -r f v; do   # only sysfs min_freq files and plain numbers (the file is yours, but sudo writes it)
        [[ $f == "$SYSFS"/* && ${f#"$SYSFS"} =~ ^/[A-Za-z0-9_./:-]+/min_freq$ && $f != *..* && $v =~ ^[0-9]+$ ]] || { info "skipped a bad line in clocks.saved"; continue; }
        act "restore $f to $v" sudo_write "$v" "$f" </dev/null || true
      done 3<&- < <(cat "$BLINE_HOME/clocks.saved" 2>/dev/null)
      v=$(cat "$BLINE_HOME/aspm.saved" 2>/dev/null || true)
      if [[ $v =~ ^[a-z]+$ ]]; then act "restore the PCIe power policy to $v" sudo_write "$v" "$SYSFS/module/pcie_aspm/parameters/policy" || true; fi
    fi
  fi
  local x
  for x in state added.list paths.conf layout layout.new api-key run logs spill clocks.saved aspm.saved hdr copies.env experts settings.meta backups cache; do
    [ -e "$BLINE_HOME/$x" ] && act "remove $BLINE_HOME/$x" rm -rf -- "${BLINE_HOME:?}/$x"
  done
  [ $DRY = 1 ] || rmdir "$BLINE_HOME" 2>/dev/null || true
  info "not removed: apt packages (oneAPI, drivers) if you installed them, and your model files unless --purge-models."
  info "to remove the oneAPI packages: sudo apt remove 'intel-oneapi-*' (only if nothing else on this machine uses them)"
  exit 0
}
[ $UNINSTALL = 1 ] && uninstall

if [ "$MODEL_KIND" = qwen38 ]; then
  say "${B}B-Line install (Qwen3.8-Flash-Next)$([ $DRY = 1 ] && echo ' (dry run: nothing is changed)')${Z}   built on Niluthon's Xenithium; DFlash 2 drafter by Inco AI (Apache-2.0, never re-hosted)"
else
  say "${B}B-Line install$([ $DRY = 1 ] && echo ' (dry run: nothing is changed)')${Z}   built on Niluthon's Xenithium; drafter by RadixArk"
fi

# ---- 1 checks ---------------------------------------------------------------------------------------------------
MODE=host MAX_COPIES=
step 1 "checks"
# If running from a real q38-only checkout without qwen4_moe, guide users who forgot --model qwen38
if [ "$MODEL_KIND" = qwen4 ] && [ -f "$REPO/src/arch/qwen38/arch.cpp" ] && ! grep -q 'qwen4_moe' "$REPO/src/arch/qwen38/arch.cpp"; then
  m="this B-Line checkout serves Qwen3.8-Flash-Next (qwen4_exp) and does not include Qwen4-35B-A3B (qwen4_moe). Pass --model qwen38, or switch to B-Line main for Qwen4."
  if [ $DRY = 1 ]; then warn "$m"; else die "$m"; fi
fi
# OS
. "$OS_RELEASE" 2>/dev/null || true
if [ "${ID:-}" = ubuntu ] && [ "${VERSION_ID:-}" = 26.04 ]; then ok "OS: Ubuntu 26.04"
else warn "OS: ${PRETTY_NAME:-unknown}. B-Line is built and tested on Ubuntu 26.04; other systems may work but nobody has checked."; fi
for t in curl sha256sum python3 find awk; do command -v "$t" >/dev/null 2>&1 || die "$t is missing: install it (sudo apt install curl coreutils python3 findutils gawk) and run again."; done
# WSL2 (docs/wsl.md): Windows' Linux VM reaches the card through /dev/dxg, with no xe driver and no PCI device of the card
# in sysfs, so nothing below can find or set up the card there. The Docker route works under WSL2 (a Reddit r/IntelArc
# user's report). BLINE_WSL_ROOT is for the tests only (a fake tree).
if [ -e "${BLINE_WSL_ROOT:-}/dev/dxg" ] && { grep -qiE 'microsoft|wsl' "${BLINE_WSL_ROOT:-}/proc/version" 2>/dev/null || [ ! -e "${BLINE_WSL_ROOT:-}/sys/module/xe" ]; }; then
  die "this is Windows' WSL2 (/dev/dxg, no xe driver): install.sh sets up native Linux only. Under WSL2 run B-Line with Docker: docs/wsl.md (scripts/docker.sh adds compose.wsl.yaml by itself)."
fi
# kernel
KERNEL=${BLINE_KERNEL:-$(uname -r)}
kmaj=${KERNEL%%.*}; krest=${KERNEL#*.}; kmin=${krest%%[^0-9]*}
if [ "$kmaj" -ge 7 ] 2>/dev/null; then ok "kernel $KERNEL"
else die "kernel $KERNEL is too old: Arc Pro B70 / B65 / B60 need the xe driver of Linux 7.0 or newer (Ubuntu 26.04 ships 7.0). Update the kernel and run again."; fi
# bodogfoo's finding (issue #15): XEN_UNCOMPRESSED=all on Linux < 7.2 ends in UR_RESULT_ERROR_DEVICE_LOST
if [ "${XEN_UNCOMPRESSED:-}" = all ] && [ "${XEN_UNCOMPRESSED_ALL_OLD_KERNEL:-}" != 1 ] && [ "$kmaj" = 7 ] && [ "${kmin:-0}" -lt 2 ] 2>/dev/null; then
  warn "XEN_UNCOMPRESSED=all is set and the kernel is $KERNEL (older than 7.2): that ends in UR_RESULT_ERROR_DEVICE_LOST. The server falls back to the default (peer) and says so; unset it, or set XEN_UNCOMPRESSED_ALL_OLD_KERNEL=1 to keep it."
fi
# cards
detect_cards
NC=${#CARD_ADDR[@]}
if [ "$NC" = 0 ]; then
  for m in ${SMALL_SEEN[@]+"${SMALL_SEEN[@]}"}; do warn "found $m: a 10-16 GB card. B-Line can try it with --small-cards (experimental, docs/SMALLCARD.md)."; done
  for m in ${UNSUPPORTED_SEEN[@]+"${UNSUPPORTED_SEEN[@]}"}; do warn "found $m: not supported (the kernels need an Xe2 / Battlemage card)."; done
  die "no Arc Pro B70 / B65 / B60 card found. Check that the card is seated and powered, and that the kernel's xe driver is loaded (lspci | grep -iE 'e223|e222|e211')."
fi
ok "cards: $NC found"
for i in "${!CARD_ADDR[@]}"; do
  cw=${CARD_WIDTH[$i]%%/*}; rest=${CARD_WIDTH[$i]#*/}; mw=${rest%% *}; sp=${rest#* }
  info "card $i: ${CARD_NAME[$i]}  at ${CARD_ADDR[$i]}  slot link x$cw (up to x$mw, $sp)  driver ${CARD_DRV[$i]}"
done
for m in ${SMALL_SEEN[@]+"${SMALL_SEEN[@]}"}; do warn "found $m: 10-16 GB, not used. Add --small-cards to try it (experimental, docs/SMALLCARD.md)."; done
for m in ${UNSUPPORTED_SEEN[@]+"${UNSUPPORTED_SEEN[@]}"}; do warn "found $m: not supported (the kernels need an Xe2 / Battlemage card); not used."; done
[ "$OTHER_INTEL" = 0 ] || info "also found $OTHER_INTEL other Intel graphics device(s) (for example the CPU's): not used."
ALL_ADDR=("${CARD_ADDR[@]}")
POS=(); for ((i = 0; i < NC; i++)); do POS[$i]=$i; done   # each card's place among all the cards found (PCI order)
# --pci: exactly these cards, in this order (from here on the card lists hold only them)
if [ "${#PCI_LIST[@]}" -gt 0 ]; then
  sel=()
  for a in "${PCI_LIST[@]}"; do
    j=; for i in "${!ALL_ADDR[@]}"; do [ "${ALL_ADDR[$i]}" = "$a" ] && j=$i; done
    [ -n "$j" ] || die "--pci $a: no Arc Pro B70 / B65 / B60 at that address (the cards found are listed above; lspci -D | grep -iE 'e223|e222|e211')."
    sel+=("$j")
  done
  pick() { local -n arr=$1; local out=() k; for k in "${sel[@]}"; do out+=("${arr[$k]}"); done; arr=("${out[@]}"); }
  pick CARD_ADDR; pick CARD_DEV; pick CARD_NAME; pick CARD_WIDTH; pick CARD_DRV; POS=("${sel[@]}")
  ok "using ${#sel[@]} of the $NC cards (--pci, in this order): ${CARD_ADDR[*]}"
fi
ZE_IDX=("${POS[@]}")   # Level Zero number of each card: its PCI place until step 6 checks
ze_list() { local c out= x; IFS=, read -ra c <<<"$1"; for x in "${c[@]}"; do out="$out${out:+,}${ZE_IDX[$x]}"; done; echo "$out"; }
for i in "${!CARD_ADDR[@]}"; do
  [ "${CARD_DRV[$i]}" = xe ] || { warn "card ${CARD_ADDR[$i]} is not bound to the xe driver (it shows: ${CARD_DRV[$i]}). Without xe the card does not appear as a compute device."; break; }
done
for i in "${!CARD_WIDTH[@]}"; do
  w=${CARD_WIDTH[$i]%%/*}; mw=${CARD_WIDTH[$i]#*/}; mw=${mw%% *}
  if [[ $w =~ ^[0-9]+$ ]] && [ "$w" -lt 8 ]; then
    warn "card ${CARD_ADDR[$i]} runs at x$w. Loading the model is slower, and multi-card traffic (or RAM experts) is too. Another slot may be better."
  elif [[ $w =~ ^[0-9]+$ && $mw =~ ^[0-9]+$ ]] && [ "$w" -lt "$mw" ]; then
    info "card ${CARD_ADDR[$i]}: link x$w of x$mw right now (cards lower the link when idle; fine)."
  fi
done
# how many cards to use
USE_CARDS=$NC
if [ "${#PCI_LIST[@]}" -gt 0 ]; then USE_CARDS=${#PCI_LIST[@]}
elif [ -n "$CARDS_WANT" ]; then
  [ "$CARDS_WANT" -le "$NC" ] || die "--cards $CARDS_WANT asked for, only $NC found."
  USE_CARDS=$CARDS_WANT
elif [ "$NC" -gt 8 ]; then
  USE_CARDS=8; warn "$NC cards found; using the first 8 (the layout is only thought through up to 8). Use --cards N to use more; not measured."
fi
[ "$USE_CARDS" -le 16 ] || die "--cards up to 16 only."
N_B70=0 N_B65=0 N_B60=0 N_SMALL12=0 N_SMALL16=0 N_B570=0
for ((i = 0; i < USE_CARDS; i++)); do
  case ${CARD_DEV[$i]} in e223) N_B70=$((N_B70+1)) ;; e222) N_B65=$((N_B65+1)) ;; e211) N_B60=$((N_B60+1)) ;;
    e20b) N_SMALL12=$((N_SMALL12+1)) ;; e20c) N_SMALL12=$((N_SMALL12+1)); N_B570=$((N_B570+1)) ;; e212) N_SMALL16=$((N_SMALL16+1)) ;; esac
done
N_SMALL=$((N_SMALL12 + N_SMALL16)) SMALL_CLASS=
# ---- which model: what fits these cards and this RAM, with the speed measured for it (scripts/bline-recommend.py reads
# scripts/data/expected-speed.json: a measured figure with its source, or "not measured"; never an estimate). The fastest
# measured choice that fits is the default; in a real run on a terminal, without --yes and without --model / --bits /
# --copies-of, you are asked (Enter accepts the default). BLINE_PICK=N answers for the tests.
recommend_model() {
  local keys="" i k rec_ram rec_tot low=0 out rec cur pick n_rows ans line flags
  for ((i = 0; i < USE_CARDS; i++)); do
    case ${CARD_DEV[$i]} in e223) k=b70 ;; e222) k=b65 ;; e211) k=b60 ;; e20b|e20c) k=small12 ;; e212) k=small16 ;; *) k= ;; esac
    [ -n "$k" ] && keys="$keys${keys:+,}$k"
  done
  [ -n "$keys" ] || return 0
  rec_tot=$(meminfo_gib MemTotal); rec_ram=$(meminfo_gib MemAvailable)
  [ -z "${BLINE_FAKE_RAM_GB:-}" ] || { rec_tot=$BLINE_FAKE_RAM_GB; rec_ram=$BLINE_FAKE_RAM_GB; }
  case $LOW_RAM_REQ in on) low=1 ;; auto) [ "${rec_tot:-0}" -lt "$LOW_RAM_BELOW_GIB" ] 2>/dev/null && low=1 ;; esac
  # the cards per copy the installer takes by itself (qwen38 without --copies-of: 4, 2 or 1 by the cards; below)
  cur=$COPIES_OF
  if [ "$MODEL_KIND" = qwen38 ] && [ "$COPIES_OF_SET" = 0 ]; then
    if [ "$USE_CARDS" -ge 4 ]; then cur=4; elif [ "$USE_CARDS" -ge 2 ]; then cur=2; else cur=1; fi
  fi
  out=$(python3 -I "$REPO/scripts/bline-recommend.py" --cards "$keys" --ram-gib "${rec_ram:-0}" --low-ram "$low" --current "$MODEL_KIND:$BITS:$cur" \
        --rules "q4=$((ENGRAM_GIB + RAM_MARGIN_GIB)),q4low=$LOW_RAM_COPY_GIB,q4w8one=$((ENGRAM_GIB + RAM_MARGIN_GIB + W8_ONE_CARD_EXPERTS_GIB)),q38t4=$Q38_RAM_TP4_GIB,q38t2=$Q38_RAM_TP2_GIB,q38t1=$Q38_RAM_TP1_GIB" 2>&1) \
    || { warn "model table not shown: ${out##*$'\n'}"; return 0; }
  while IFS= read -r line; do case $line in \#*) ;; *) info "$line" ;; esac; done <<<"$out"
  rec=$(sed -n 's/^#recommended //p' <<<"$out"); cur=$(sed -n 's/^#current //p' <<<"$out")
  n_rows=$(grep -c '^#row ' <<<"$out")
  pick= flags=0
  if [ "$MODEL_SET" = 1 ] || [ "$BITS_SET" = 1 ] || [ "$COPIES_OF_SET" = 1 ]; then flags=1; fi
  if [ $flags = 1 ]; then   # your flags decide; the table is for information
    if [ "${cur:-0}" = 0 ]; then info "your flags choose a layout that is not in the table"; return 0; fi
    pick=$cur
  elif [ -n "${BLINE_PICK:-}" ]; then pick=$BLINE_PICK
  elif [ $DRY = 0 ] && [ $YES = 0 ] && [ -t 0 ] && [ -t 1 ]; then
    read -r -p "  Which model? Enter = #$rec (the fastest measured that fits): " ans || ans=
    pick=${ans:-$rec}
  else
    pick=$rec
  fi
  if ! [[ $pick =~ ^[0-9]+$ ]] || [ "$pick" -lt 1 ] || [ "$pick" -gt "$n_rows" ]; then
    warn "no model #$pick in the table: taking #$rec"; pick=$rec
  fi
  line=$(grep "^#row $pick " <<<"$out")
  read -r _ _ k i n_rows ans <<<"$line"   # kind bits cards-per-copy fits
  [ "$ans" = 1 ] || warn "#$pick does not fit this machine by the table's rules; the checks below say what is missing"
  if [ "$pick" != "$cur" ]; then
    MODEL_KIND=$k BITS=$i COPIES_OF=$n_rows
    [ "$MODEL_KIND" = qwen38 ] && COPIES_OF_SET=1
    derive_model_vars
  fi
  ok "model: #$pick, $([ "$MODEL_KIND" = qwen38 ] && echo "Qwen3.8-Flash-Next 4-bit" || echo "Qwen4-35B-A3B $BITS-bit"), $n_rows card(s) per copy$(
    if [ "$pick" = "$rec" ]; then echo " (the default: the fastest measured that fits)"; elif [ $flags = 1 ]; then echo " (your flags)"; else echo " (your choice)"; fi)"
}
recommend_model
if [ "$N_SMALL" -gt 0 ]; then
  [ "$MODEL_KIND" = qwen4 ] || die "--small-cards is for --model qwen4 only (Qwen3.8-Flash-Next needs four 32 GB cards)."
  if [ "$N_SMALL12" -gt 0 ] && [ "$N_SMALL16" -gt 0 ]; then die "12 GB (B580 / B570) and 16 GB (Pro B50) cards are both selected: each class has its own preset. Pick one kind with --pci."; fi
  if [ $((N_B70 + N_B65 + N_B60)) -gt 0 ]; then die "10-16 GB cards and 24-32 GB cards are both selected: they need different presets (copies.env is shared). Pick one kind with --pci."; fi
  [ "$N_SMALL12" -gt 0 ] && SMALL_CLASS=12 || SMALL_CLASS=16
  # small cards: one card per copy (a 2-card copy of 12 GB cards is not what the preset budgets)
  COPIES_OF=1
  [ "$BITS" = 4 ] || die "--small-cards works with the 4-bit model only (the 8-bit experts are twice the size: 30 GiB in host RAM per copy over a 12-16 GB card)."
  warn "10-16 GB card(s) found (--small-cards): EXPERIMENTAL. Qwen4-35B-A3B runs with most experts in host RAM, read over PCIe; the ${SMALL_CLASS} GB preset is used (context $([ "$SMALL_CLASS" = 12 ] && echo 65,536 || echo 131,072), 1 user per copy, DFlash 2 drafter on, no vision); not measured on a native ${SMALL_CLASS} GB card yet (speeds were measured on a capped 32 GB B70; docs/SMALLCARD.md)."
  [ "$N_B570" = 0 ] || warn "Arc B570 (10 GB) is below the 12 GB preset's budget: fewer experts stay in VRAM, so it is slower again. Untested."
  info "host RAM: expect to need about 45 GiB free for a copy (the 21 GB table + the experts that stay in RAM + working room); a 32 GB host: set XEN_PLE_RESIDENT=0 in $BLINE_HOME/copies.env (the table is then read from disk)."
fi
B60_PRESET="XEN_CONTEXT=131072 XEN_SLOTS=4 XEN_KV_POOL_TOKENS=262144 XEN_RESERVE=1.6 XEN_VISION=0"   # 24 GB preset (issue #6)
if [ "$N_B60" -gt 0 ]; then
  warn "Arc Pro B60 (24 GB) found: it works (testers measured it) but is less tried than the B70. A smaller 24 GB preset is used: ${B60_PRESET// /, }. Edit $BLINE_HOME/copies.env to change it."
  info "Arc Pro B60 (24 GB): smaller KV pool than a 32 GB card, and fewer hot experts fit on a 1-card copy (on 2 cards all 4-bit experts fit). Measured 4-bit speeds (tester reports): 1x B60 201 tok/s 1 user (273 total at 16), 2x B60 332 tok/s 1 user."
fi
if [ "$N_B65" -gt 0 ]; then
  info "Arc Pro B65 (32 GB): 20 Xe cores (32 GB VRAM). Measured 4-bit speeds (tester report, issue #2): 1x B65 263 tok/s 1 user, 2x B65 328 tok/s 1 user (931 total at 16)."
fi
if [ "$N_B60" -gt 0 ] && [ $((N_B70 + N_B65)) -gt 0 ] && [ "$N_SMALL" = 0 ]; then
  warn "mixed 24 GB (B60) and 32 GB (B70/B65) cards selected: a 2-card copy is bounded by its smaller card. Use --pci to pick matching cards."
fi

# Default --copies-of and --slots for --model qwen38
if [ "$MODEL_KIND" = qwen38 ]; then
  if [ "$COPIES_OF_SET" = 0 ]; then
    if [ "$USE_CARDS" -ge 4 ]; then COPIES_OF=4
    elif [ "$USE_CARDS" -ge 2 ]; then COPIES_OF=2
    else COPIES_OF=1; fi
  else
    [ "$COPIES_OF" -le "$USE_CARDS" ] || die "--copies-of $COPIES_OF asked for, only $USE_CARDS card(s) selected."
  fi
  if [ -n "$SLOTS_SET" ]; then
    if [ "$COPIES_OF" != 4 ] && [ "$SLOTS_SET" -gt 16 ]; then
      die "--slots $SLOTS_SET exceeds the 16-slot limit on $COPIES_OF-card Qwen3.8 (up to 64 slots require 4 cards)."
    fi
    SLOTS=$SLOTS_SET
  else
    case $COPIES_OF in 4) SLOTS=64 ;; 2) SLOTS=16 ;; 1) SLOTS=4 ;; esac
  fi
  if [ "$COPIES_OF" = 2 ]; then
    warn "Qwen3.8-Flash-Next on 2 cards per copy (TP2): 58 GiB of experts do not all fit 2 x 32 GB VRAM, so cold experts stay in host RAM (XEN_MOE_CPU=auto). 4 cards keep every expert in VRAM."
  elif [ "$COPIES_OF" = 1 ]; then
    warn "Qwen3.8-Flash-Next on 1 card per copy (TP1): most of the 58 GiB experts stay in host RAM and stream over PCIe / CPU (XEN_MOE_CPU=auto). 4 cards keep every expert in VRAM."
  fi
fi

if [ "$MODEL_KIND" = qwen4 ] && [ "$BITS" = 8 ] && { [ "$USE_CARDS" -lt 2 ] || [ "$COPIES_OF" = 1 ] || [ $((USE_CARDS % 2)) = 1 ]; }; then
  warn "8-bit on one card per copy: about 152 tok/s for one user and 186 tok/s together for 4 users (measured on one Arc Pro B70; 171 for 16 users). A 2-card copy: 364 tok/s for one user (4-bit on one card: 334). Most of the 8-bit experts then stay in host RAM and are read over PCIe."
fi

# soft(): a problem that only matters when the servers start: a warning in a dry run and with --no-serve, else a stop
soft() { if [ $DRY = 1 ] || [ $NOSERVE = 1 ]; then warn "$1$([ $NOSERVE = 1 ] && echo " (--no-serve: it has to be sorted out before you serve)")"; else die "$1"; fi; }
hard() { if [ $DRY = 1 ]; then warn "$1"; else die "$1"; fi; }   # a stop, only warned about in a dry run

# RAM
RAM_TOT=$(meminfo_gib MemTotal); RAM_AV=$(meminfo_gib MemAvailable)
[ -z "${BLINE_FAKE_RAM_GB:-}" ] || { RAM_TOT=$BLINE_FAKE_RAM_GB; RAM_AV=$BLINE_FAKE_RAM_GB; }
if sup_running; then RAM_AV=$RAM_TOT; fi   # our copies hold RAM now; they are restarted below
# low-RAM settings (issues #11, #12): on a small host the 21 GB per-layer table does not fit in RAM next to the rest, and the
# 8 GiB prefix cache pushes it into swap. Chosen here for qwen4 BEFORE the RAM check (that check leaves the table out when it is on),
# printed, and written to copies.env below.
LOW_RAM_EFF=0
if [ "$MODEL_KIND" = qwen4 ]; then
  case $LOW_RAM_REQ in
    on) LOW_RAM_EFF=1; info "low-RAM settings: ON (--low-ram on): ${LOW_RAM_PRESET// /, }" ;;
    off) info "low-RAM settings: off (--low-ram off); $RAM_TOT GiB RAM" ;;
    auto)
      if [ "$RAM_TOT" -lt "$LOW_RAM_BELOW_GIB" ]; then
        LOW_RAM_EFF=1; info "low-RAM settings: ON, chosen for you ($RAM_TOT GiB RAM is under $LOW_RAM_BELOW_GIB GiB): ${LOW_RAM_PRESET// /, } (--low-ram off to skip; docs/install.md, Low-RAM hosts)"
      else info "low-RAM settings: not needed ($RAM_TOT GiB RAM is $LOW_RAM_BELOW_GIB GiB or more; --low-ram on forces them)"; fi ;;
  esac
fi
if [ "$MODEL_KIND" = qwen38 ]; then
  case $COPIES_OF in
    4) Q38_RAM_NEED=$Q38_RAM_TP4_GIB ;;
    2) Q38_RAM_NEED=$Q38_RAM_TP2_GIB ;;
    1) Q38_RAM_NEED=$Q38_RAM_TP1_GIB ;;
  esac
  MAX_COPIES=$(( RAM_AV / Q38_RAM_NEED ))
  if [ "$MAX_COPIES" -lt 1 ]; then
    hard "RAM: $RAM_AV GiB available. A ${COPIES_OF}-card Qwen3.8-Flash-Next copy needs at least $Q38_RAM_NEED GiB free host RAM ($([ "$COPIES_OF" = 4 ] && echo "24 GiB prefix cache + host staging/overhead" || echo "cold routed experts in pinned host RAM + prefix cache + overhead")). Close programs or add memory."
    MAX_COPIES=1   # (a dry run goes on; a real run has stopped)
  fi
  ok "RAM: $RAM_TOT GiB ($RAM_AV available): room for $MAX_COPIES ${COPIES_OF}-card Qwen3.8 cop$([ "$MAX_COPIES" = 1 ] && echo y || echo ies) (at least $Q38_RAM_NEED GiB each)"
else
  # low-RAM settings on: XEN_PLE_RESIDENT=0, so the 21 GB table is read through the page cache, not copied into RAM; a copy then
  # holds only its prefix cache (LOW_RAM_COPY_GIB) next to the spare margin
  ENGRAM_RAM_GIB=$ENGRAM_GIB; [ "$LOW_RAM_EFF" = 0 ] || ENGRAM_RAM_GIB=$LOW_RAM_COPY_GIB
  MAX_COPIES=$(( (RAM_AV - RAM_MARGIN_GIB) / ENGRAM_RAM_GIB ))
  if [ "$N_SMALL" -gt 0 ]; then
    # a small-card copy also keeps the experts that do not fit its card in RAM (docs/SMALLCARD.md: 8.9 GiB at 12 GB, 5.4 at 16, ~12 at 10 GB)
    SMALL_COLD_GIB=6; [ "$SMALL_CLASS" != 12 ] || SMALL_COLD_GIB=9; [ "$N_B570" = 0 ] || SMALL_COLD_GIB=12
    MAX_COPIES=$(( (RAM_AV - RAM_MARGIN_GIB) / (ENGRAM_GIB + SMALL_COLD_GIB) ))
    # never refuse the first copy here: the warning below says what a smaller host must set
    [ "$MAX_COPIES" -ge 1 ] || MAX_COPIES=1
  fi
  if [ "$BITS" = 8 ] && { [ "$USE_CARDS" -lt 2 ] || [ "$COPIES_OF" = 1 ]; }; then
    # the first copy is a 1-card copy: the table plus the experts that do not fit its card
    W8_NEED=$((ENGRAM_GIB + W8_ONE_CARD_EXPERTS_GIB + RAM_MARGIN_GIB))
    [ "$RAM_AV" -ge "$W8_NEED" ] || hard "RAM: $RAM_AV GiB available. An 8-bit copy on one card keeps about ${W8_ONE_CARD_EXPERTS_GIB} GB of experts in RAM (they do not fit the card) plus a ${ENGRAM_GIB} GB table, and wants ${RAM_MARGIN_GIB} GiB more, so it needs at least $W8_NEED GiB free. Close programs, add memory, or use 2 cards per copy (needs only $((ENGRAM_GIB+RAM_MARGIN_GIB)) GiB)."
    ok "RAM: $RAM_TOT GiB ($RAM_AV available): enough for a 1-card 8-bit copy (about ${W8_ONE_CARD_EXPERTS_GIB} GB of experts in RAM + a ${ENGRAM_GIB} GB table, plus ${RAM_MARGIN_GIB} GiB spare; each further 1-card copy needs $((ENGRAM_GIB+W8_ONE_CARD_EXPERTS_GIB)) GiB more)"
  elif [ "$MAX_COPIES" -lt 1 ]; then
    if [ "$LOW_RAM_EFF" = 1 ]; then
      hard "RAM: $RAM_AV GiB available. With the low-RAM settings a server copy keeps its ${LOW_RAM_COPY_GIB} GiB prefix cache in RAM (the ${ENGRAM_GIB} GB table is read from disk) and wants ${RAM_MARGIN_GIB} GiB more, so it needs at least $((LOW_RAM_COPY_GIB+RAM_MARGIN_GIB)) GiB free. Close programs or add memory."
    else
      hard "RAM: $RAM_AV GiB available. One server copy copies a ${ENGRAM_GIB} GB table into RAM and wants ${RAM_MARGIN_GIB} GiB more, so it needs at least $((ENGRAM_GIB+RAM_MARGIN_GIB)) GiB free. Close programs or add memory.$([ "$LOW_RAM_REQ" = off ] && echo " (--low-ram off: the low-RAM settings, which read the table from disk, are not used.)")"
    fi
    [ "$DRY" = 0 ] || MAX_COPIES=1   # a dry run goes on to show the rest
  else
    if [ "$LOW_RAM_EFF" = 1 ]; then ok "RAM: $RAM_TOT GiB ($RAM_AV available): room for $MAX_COPIES server copies with the low-RAM settings (each holds a ${LOW_RAM_COPY_GIB} GiB prefix cache in RAM, the ${ENGRAM_GIB} GB table is read from disk, plus ${RAM_MARGIN_GIB} GiB spare)"
    else ok "RAM: $RAM_TOT GiB ($RAM_AV available): room for $MAX_COPIES server copies (each holds a ${ENGRAM_GIB} GB table in RAM, plus ${RAM_MARGIN_GIB} GiB spare)"; fi
  fi
fi
if [ "$N_SMALL" -gt 0 ] && [ "$RAM_AV" -lt 45 ]; then
  warn "RAM: $RAM_AV GiB available; a small-card copy wants about 45 GiB (the ${ENGRAM_GIB} GB table + the experts that stay in host RAM + working room). Below that set XEN_PLE_RESIDENT=0 in $BLINE_HOME/copies.env (the table is read from disk: slower prompts) and expect it to be tight on a 32 GB host."
fi

if [ "$MODEL_KIND" = qwen4 ]; then
  MEMLOCK_H=${BLINE_FAKE_MEMLOCK_KB:-$(ulimit -Hl 2>/dev/null || echo unlimited)}
  if [ "$LOW_RAM_EFF" = 0 ] && [[ $MEMLOCK_H =~ ^[0-9]+$ ]] && [ "$MEMLOCK_H" -lt $(( (ENGRAM_GIB + 3) * 1048576 )) ]; then
    warn "memlock hard limit is $((MEMLOCK_H / 1024)) MiB (need >= $((ENGRAM_GIB + 3)) GiB to mlock the ${ENGRAM_GIB} GB PLE table in RAM): the server still runs unlocked, but heavy disk I/O can swap out the table. To allow mlock: add '* soft memlock unlimited' and '* hard memlock unlimited' to /etc/security/limits.d/99-bline-memlock.conf (or LimitMEMLOCK=infinity in systemd), then log out and in."
  fi
fi
# docker / host
if command -v docker >/dev/null 2>&1 || command -v podman >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  . "$REPO/scripts/container-check.sh"
  hits=$(xen_gpu_containers 2>/dev/null || true)
  if [ -n "$hits" ]; then warn "containers that can reach the cards are running ($hits). The server refuses to start next to them; stop them, or set XEN_OTHER_CONTAINERS_OK=1 if they do not use the cards."; fi
  ok "mode: host (Docker or Podman is here, but this installer builds and serves on the host; for Docker see the README)"
else ok "mode: host (no Docker; the installer builds and serves on the host)"; fi
render_ok() { local f; for f in /dev/dri/renderD*; do [ -r "$f" ] && [ -w "$f" ] && return 0; done; return 1; }
if [ -z "${BLINE_SYSFS:-}" ] && ! render_ok; then
  m="you cannot open /dev/dri/renderD* (the cards): add yourself to the render group (sudo usermod -aG render,video \$USER), log out and in, then run again."
  if [ $DRY = 1 ]; then warn "$m"; else die "$m"; fi
fi
# the cards in use must be free: a process that has one of their render nodes open (other than our own copies) uses it
NODES=() busy= nonode=
for ((i = 0; i < USE_CARDS; i++)); do
  NODES[$i]=$(render_nodes "${CARD_ADDR[$i]}")
  [ -n "${NODES[$i]}" ] || nonode="$nonode ${CARD_ADDR[$i]}"
  while read -r hp hc; do [ -n "$hp" ] && busy="$busy ${CARD_ADDR[$i]} (pid $hp $hc)"; done < <(node_holders "${NODES[$i]}")
done
[ -z "$busy" ] || soft "card(s) in use by another program:$busy. A card runs one server at a time: stop that program, or pick other cards with --pci."
# beside other programs the render node is the only guard of B-Line's cards (here and in bline-ctl.sh before every start)
[ -z "$nonode" ] || [ $SHARE = 0 ] || soft "--share-host: no render node found for card(s)$nonode ($SYSFS/bus/pci/devices/<address>/drm/renderD*), so whether another program uses them cannot be checked. Check that the xe driver is bound to them."
# other GPU programs on the OTHER cards: a xenithium-server B-Line did not start, or any process with another card open
others=
while read -r fp; do
  [ -n "$fp" ] || continue
  [[ $(env_tag "$fp") == "$BLINE_HOME:"* ]] || others="$others $fp (xenithium-serve)"
done < <(pgrep -x xenithium-serve 2>/dev/null || true)
for a in "${ALL_ADDR[@]}"; do
  [[ " ${CARD_ADDR[*]:0:$USE_CARDS} " == *" $a "* ]] && continue
  while read -r hp hc; do [ -n "$hp" ] && [[ $others != *" $hp ("* ]] && others="$others $hp ($hc)"; done < <(node_holders "$(render_nodes "$a")")
done
if [ -n "$others" ]; then
  if [ $SHARE = 1 ]; then
    warn "--share-host: other GPU programs run on this machine (pid$others). B-Line uses only its own cards ($(IFS=,; echo "${CARD_ADDR[*]:0:$USE_CARDS}")) and starts beside them (XEN_OTHER_SERVER_OK=1)."
    info "They share this host's CPU, RAM, disk and PCIe with B-Line, so speeds can be lower than ours (measured on machines to themselves), and a card or PCIe fault can stop every program on the machine."
  else
    soft "other GPU programs run on this machine (pid$others). B-Line expects the machine to itself: stop them, or pass --share-host to run beside them on other cards (pick the cards with --pci)."
  fi
fi
[ ! -f "$REPO/server.env" ] || info "$REPO/server.env is not used by the B-Line copies (they run B-Line's preset settings; see docs/install.md)."

# models on disk? (read only), then disk space
for md in "${MODEL_DIRS[@]}"; do [ -d "$md" ] || warn "--model-dir $md: no such folder"; scan_dir "$md"; done
if [ "$MODEL_KIND" = qwen38 ]; then
  valid_kind q38-int4 "$Q38_DIR" || Q38_DIR=
  valid_kind drafter "$Q38_DRAFTER_DIR" || Q38_DRAFTER_DIR=
  if [ "${#MODEL_DIRS[@]}" = 0 ]; then scan_dir "$MODEL_OUT"; [ $NO_DRAFTER = 1 ] || scan_dir "$Q38_DRAFT_OUT"; fi
  valid_kind q38-int4 "$Q38_DIR" || Q38_DIR=
  valid_kind drafter "$Q38_DRAFTER_DIR" || Q38_DRAFTER_DIR=
else
  valid_kind bf16 "$BF16_DIR" || BF16_DIR=; valid_kind baked "$BAKED_DIR" || BAKED_DIR=; valid_kind drafter "$DRAFTER_DIR" || DRAFTER_DIR=
  if [ "${#MODEL_DIRS[@]}" = 0 ]; then scan_dir "$SRC_DIR"; scan_dir "$MODEL_OUT"; fi
  [ -z "$BAKED_DIR" ] && [ -f "$MODEL_OUT/.bline-baked" ] && valid_kind baked "$MODEL_OUT" && BAKED_DIR=$MODEL_OUT
fi
fs_of() { local p=$1; while [ ! -e "$p" ] && [ "$p" != / ]; do p=$(dirname "$p"); done; stat -c %d "$p" 2>/dev/null || echo 0; }
w_into() {  # w_into TARGET MODEL_DIR : writing TARGET would change MODEL_DIR's files
  [ "$1" = "$2" ] || [[ $2 == "$1"/* ]] || { [[ $1 == "$2"/* ]] && [ -e "$1" ] && ! is_added model "$1"; }
}

if [ "$MODEL_KIND" = qwen38 ]; then
  [ $FROM_SOURCE = 0 ] || info "--from-source is for --model qwen4; --model qwen38 uses Intel/Qwen3.8-Flash-Next-W4A16-AutoRound directly (no local bake)."
  d_src=0; d_out=0
  [ -n "$Q38_DIR" ] || d_out=$(( Q38_NEED_GIB - $(du_gib "$MODEL_OUT") - $(du_gib "$MODEL_OUT.part") ))
  [ "$d_out" -ge 0 ] || d_out=0
  if [ $NO_DRAFTER = 0 ] && [ -z "$Q38_DRAFTER_DIR" ]; then d_src=$Q38_DRAFT_DL_GIB; fi
  if [ -z "$Q38_DIR" ] && [ -f "$MODEL_OUT/config.json" ]; then
    case $(classify "$MODEL_OUT") in
      partial-q38) ;;
      *) die "$MODEL_OUT holds another model (not Qwen3.8-Flash-Next int4). Move it, or pick another place with --models-dir." ;;
    esac
  fi
  for md in "${MODEL_DIRS[@]}"; do
    tgt=()
    [ -n "$Q38_DIR" ] || tgt+=("$MODEL_OUT" "$MODEL_OUT.part")
    [ $NO_DRAFTER = 1 ] || [ -n "$Q38_DRAFTER_DIR" ] || tgt+=("$Q38_DRAFT_OUT")
    for t in "${tgt[@]}"; do
      if w_into "$t" "$md"; then
        hard "--model-dir $md is only read, but the installer would write $t. Point --models-dir at another place, or leave out --model-dir."
      fi
    done
  done
  disk_src=$(free_gib "$Q38_DRAFT_OUT"); disk_out=$(free_gib "$MODEL_OUT")
  if [ $((d_src+d_out)) -le 1 ]; then
    [ "$disk_src" -ge $((d_src+1)) ] || die "disk: $disk_src GiB free at $Q38_DRAFT_OUT, the drafter needs about 1 GiB. Free space or use --models-dir."
    ok "disk: nothing big to download ($disk_out GiB free)"
  else
    if [ "$(fs_of "$Q38_DRAFT_OUT")" = "$(fs_of "$MODEL_OUT")" ]; then
      [ "$disk_out" -ge $((d_src+d_out+5)) ] || die "disk: about $((d_src+d_out)) GiB are needed (Qwen3.8 checkpoint $d_out GiB$([ "$d_src" -gt 0 ] && echo ", drafter $d_src GiB")) and $disk_out GiB are free at $MODEL_OUT. Free space, point --models-dir at a bigger disk, or use --model-dir."
    else
      [ "$disk_out" -ge $((d_out+5)) ] || die "disk: $d_out GiB are needed for $MODEL_OUT and $disk_out GiB are free. Free space or use --models-dir."
      [ "$d_src" = 0 ] || [ "$disk_src" -ge $((d_src+2)) ] || die "disk: $d_src GiB are needed for the drafter at $Q38_DRAFT_OUT and $disk_src GiB are free."
    fi
    ok "disk: enough room (need about $d_out GiB for Qwen3.8 checkpoint$([ "$d_src" -gt 0 ] && echo " + $d_src GiB for drafter"); $disk_out GiB free)"
  fi
  if [ -n "$Q38_DIR" ]; then ok "model: Qwen3.8-Flash-Next int4 found: $Q38_DIR"
  else info "model: none on disk: will download $Q38_REPO (about $Q38_DL_GIB GB, Intel AutoRound int4; no local bake needed)"; fi
  if [ $NO_DRAFTER = 1 ]; then info "drafter: disabled (--no-drafter)"
  elif [ -n "$Q38_DRAFTER_DIR" ]; then ok "drafter: found $Q38_DRAFTER_DIR"
  else info "drafter: not on disk: will download $Q38_DRAFT_REPO (about $Q38_DRAFT_DL_GIB GB; third-party DFlash 2 drafter, never re-hosted)"; fi
else
  # what is still to come (a download or bake that stopped half way already holds part of it)
  # pre-baked download (default) or from source? A BF16 source already on disk is baked, not downloaded around.
  if [ $FROM_SOURCE = 0 ] && [ -z "$BAKED_DIR" ] && [ -z "$BF16_DIR" ]; then
    if [[ $BAKED_REV =~ ^[0-9a-f]{40}$ ]]; then
      [ -f "$DATA/$BAKED_MANIFEST" ] || die "the checksum list $DATA/$BAKED_MANIFEST is missing, so the pre-baked model cannot be checked. Use --from-source."
      [ -s "$DATA/$BAKED_MANIFEST" ] || die "the checksum list $DATA/$BAKED_MANIFEST is empty, so the pre-baked model cannot be checked. Use --from-source."
      USE_PREBAKED=1
    else
      info "the pre-baked model download is not available in this version yet (no published revision is pinned in install.sh): building it from Qwen's originals instead, as --from-source does"
    fi
  fi
  d_src=0; [ -n "$BF16_DIR" ] || [ -n "$BAKED_DIR" ] || [ $USE_PREBAKED = 1 ] || d_src=$(( 108 - $(du_gib "$SRC_DIR/Qwen4-35B-A3B") ))   # the BF16 download
  d_out=0; [ -n "$BAKED_DIR" ] || d_out=$(( BAKE_NEED_GIB - $(du_gib "$MODEL_OUT") - $(du_gib "$MODEL_OUT.work") ))   # bake: 80 (4-bit) or 107 (8-bit)
  [ $USE_PREBAKED = 0 ] || d_out=$(( BAKED_NEED_GIB - $(du_gib "$MODEL_OUT.part") ))                            # download + spare
  [ "$d_src" -ge 0 ] || d_src=0; [ "$d_out" -ge 0 ] || d_out=0
  [ -n "$DRAFTER_DIR" ] || d_src=$((d_src+1))
  # the bake writes into MODEL_OUT: never into a folder that holds another model
  if [ -z "$BAKED_DIR" ] && [ -f "$MODEL_OUT/config.json" ]; then
    case $(classify "$MODEL_OUT") in
      partial-baked) ;;   # an earlier bake that stopped: it is redone in place
      *) die "$MODEL_OUT holds another model (not this port's ${BITS}-bit bake), and the bake would write into it. Move it, or pick another place with --models-dir." ;;
    esac
  fi
  for md in "${MODEL_DIRS[@]}"; do
    tgt=()
    [ -n "$BAKED_DIR" ] || tgt+=("$MODEL_OUT" "$MODEL_OUT.work")
    [ $USE_PREBAKED = 0 ] || tgt+=("$MODEL_OUT.part")
    [ -n "$BAKED_DIR" ] || [ -n "$BF16_DIR" ] || [ $USE_PREBAKED = 1 ] || tgt+=("$SRC_DIR/Qwen4-35B-A3B")
    [ -n "$DRAFTER_DIR" ] || tgt+=("$SRC_DIR/Qwen4-35B-A3B-Dflash2")
    for t in "${tgt[@]}"; do
      if w_into "$t" "$md"; then
        hard "--model-dir $md is only read, but the installer would write $t (a download or the bake). Point --models-dir at another place, or leave out --model-dir and let the installer find and resume its own files."
      fi
    done
  done
  disk_src=$(free_gib "$SRC_DIR"); disk_out=$(free_gib "$MODEL_OUT")
  if [ $((d_src+d_out)) -le 1 ]; then
    [ "$disk_src" -ge $((d_src+1)) ] || die "disk: $disk_src GiB free at $SRC_DIR, the drafter needs about 1 GiB. Free space or use --models-dir."
    ok "disk: nothing big to download or bake ($disk_src GiB free)"
  else
    if [ "$(fs_of "$SRC_DIR")" = "$(fs_of "$MODEL_OUT")" ]; then
      [ "$disk_src" -ge $((d_src+d_out+5)) ] || die "disk: about $((d_src+d_out)) GiB are needed ($( [ $USE_PREBAKED = 1 ] && echo "pre-baked model $d_out GiB, drafter 1 GiB" || echo "BF16 source $d_src GiB, baking $d_out GiB")) and $disk_src GiB are free at $SRC_DIR. Free space, point --models-dir at a bigger disk, or use --model-dir for files you already have."
    else
      [ "$disk_src" -ge $((d_src+5)) ] || die "disk: $d_src GiB are needed for the download at $SRC_DIR and $disk_src GiB are free. Free space or use --models-dir."
      [ "$disk_out" -ge $((d_out+5)) ] || die "disk: $d_out GiB are needed for the baked model at $MODEL_OUT and $disk_out GiB are free. Free space or use --models-dir."
    fi
    ok "disk: enough room (need about $d_src GiB for downloads and $d_out GiB for $([ $USE_PREBAKED = 1 ] && echo "the pre-baked model" || echo baking); $disk_src / $disk_out GiB free)"
  fi
  if [ -n "$BAKED_DIR" ]; then ok "model: baked ${BITS}-bit model found: $BAKED_DIR"
  elif [ -n "$BF16_DIR" ]; then
    if [ "$BITS" = 8 ]; then ok "model: BF16 source found: $BF16_DIR (will be baked to 8-bit, about 2 minutes)"
    else ok "model: BF16 source found: $BF16_DIR (will be baked, about 4 minutes)"; fi
  elif [ $USE_PREBAKED = 1 ]; then info "model: none on disk: will download the pre-baked ${BITS}-bit model $BAKED_REPO (about $BAKED_DL_GIB GB); no bake"
  else info "model: none on disk: will download $QWEN_REPO (about 106 GB), then bake$([ "$BITS" = 8 ] && echo " (8-bit, BITS=8)")"; fi
  if [ -n "$DRAFTER_DIR" ]; then ok "drafter: found $DRAFTER_DIR"; else info "drafter: not on disk: will download $DRAFT_REPO (about 0.8 GB)"; fi
fi

# the layout
compute_layout
NCOP=${#LAY_NAME[@]}
if [ "$NCOP" = 0 ]; then
  die "no server copies fit the selected card / RAM configuration ($USE_CARDS card(s), --copies-of $COPIES_OF)."
fi
if [ "$NCOP" -lt "$WANT_COPIES" ]; then
  if [ "$MODEL_KIND" = qwen38 ]; then
    warn "RAM allows only $NCOP of $WANT_COPIES copies (each ${COPIES_OF}-card copy needs at least $Q38_RAM_NEED GiB free), so the last cards stay unused."
  elif [ "$BITS" = 8 ]; then warn "RAM allows only $NCOP of $WANT_COPIES copies (a 1-card 8-bit copy needs $((ENGRAM_GIB+W8_ONE_CARD_EXPERTS_GIB)) GiB, a 2-card copy $ENGRAM_GIB GiB), so the last cards stay unused. More RAM lets them all run."
  else warn "RAM allows only $MAX_COPIES copies, so the last cards stay unused. More RAM lets them all run."; fi
fi
if [ "$MODEL_KIND" = qwen38 ] && [ "$LEFTOVER_CARDS" -gt 0 ]; then
  warn "$USE_CARDS cards with --copies-of $COPIES_OF leaves $LEFTOVER_CARDS leftover card(s) unused (mixing a full-VRAM 4-card copy with slower RAM-expert copies behind one router is avoided; use --cards $((USE_CARDS - LEFTOVER_CARDS)), --pci, or --copies-of 2)."
fi

# ---- PCIe root-complex safety check (Qwen3.8 multi-card) --------------------------------------------------------
check_q38_pcie_topology() {
  local topo_extra=()
  [ -z "${BLINE_LSPCI_FILE:-}" ] || topo_extra+=(--lspci-file "$BLINE_LSPCI_FILE")
  [ "${BLINE_NO_LSPCI:-0}" != 1 ] || topo_extra+=(--no-lspci)
  P2P_EFF=peer
  local any_cross=0 any_unknown=0 cross_rcs="" i bdfs idx c jjson st rcs desc quad
  for i in "${!LAY_NAME[@]}"; do
    case ${LAY_CARDS[$i]} in *,*) ;; *) continue ;; esac
    bdfs=
    IFS=, read -ra idx <<<"${LAY_CARDS[$i]}"
    for c in "${idx[@]}"; do bdfs="$bdfs${bdfs:+,}${CARD_ADDR[$c]}"; done
    jjson=$(python3 -I "$TOPO_CHECK" --json --sysfs "$SYSFS" --pci "$bdfs" "${topo_extra[@]}" 2>/dev/null || true)
    [ -n "$jjson" ] || { any_unknown=1; continue; }
    read -r st rcs <<<"$(python3 -I -c 'import json,sys; d=json.loads(sys.argv[1]); print(d["status"], ",".join(sorted(d["by_root_complex"].keys())) or "unknown")' "$jjson")"
    desc=$(python3 -I -c 'import json,sys; d=json.loads(sys.argv[1]); print(", ".join("%s (%s, %s)" % (r["bdf"], r["root_complex"], r["source"]) for r in d["cards"]))' "$jjson")
    info "PCIe topology (${LAY_NAME[$i]}): $desc"
    case $st in
      shared-switch|same-root-complex)
        ok "PCIe topology (${LAY_NAME[$i]}): all ${#idx[@]} cards share one root complex ($rcs; $st) -> direct P2P safe" ;;
      cross-root-complex)
        any_cross=1
        cross_rcs="$cross_rcs${cross_rcs:+; }${LAY_NAME[$i]}: $rcs"
        warn "PCIe topology (${LAY_NAME[$i]}): cards span multiple PCIe root complexes ($rcs). Direct GPU-to-GPU P2P across root complexes can trigger AMD EPYC Data Fabric sync floods, PCIe completion timeouts, and hard machine resets." ;;
      *)
        any_unknown=1
        warn "PCIe topology (${LAY_NAME[$i]}): could not read PCIe root complexes from sysfs or lspci." ;;
    esac
  done

  if [ $any_cross = 1 ]; then
    # Check if the full machine has 4 cards on a single root complex and suggest --pci
    local all_bdfs; all_bdfs=$(IFS=,; echo "${ALL_ADDR[*]}")
    jjson=$(python3 -I "$TOPO_CHECK" --json --sysfs "$SYSFS" --pci "$all_bdfs" "${topo_extra[@]}" 2>/dev/null || true)
    if [ -n "$jjson" ]; then
      quad=$(python3 -I -c 'import json,sys; d=json.loads(sys.argv[1]); print(",".join(d.get("same_rc_quad") or []))' "$jjson")
      [ -z "$quad" ] || info "tip: 4 cards on this machine share one PCIe root complex; for full direct-P2P speed use: --pci $quad"
    fi
  fi

  case $P2P_REQ in
    auto)
      if [ $any_cross = 1 ]; then
        P2P_EFF=host
        warn "PCIe topology: auto-selecting host-staged transport (XEN_P2P_MODE=host) so cards never issue cross-root-complex peer BAR writes. Move all 4 cards onto one root complex (or pass --pci) for full ~250 (1 user) / 746 (16 users) / 935 (64 users) tok/s speed."
      elif [ $any_unknown = 1 ]; then
        P2P_EFF=host
        warn "PCIe topology: defaulting safely to host-staged transport (XEN_P2P_MODE=host) because root-complex layout could not be verified. Run 'lspci -Dtv' and pass --p2p peer if all cards share one root complex."
      else
        P2P_EFF=peer
      fi ;;
    host)
      P2P_EFF=host
      ok "PCIe transport: XEN_P2P_MODE=host (explicit; zero direct peer BAR writes)" ;;
    topo)
      P2P_EFF=topo
      ok "PCIe transport: XEN_P2P_MODE=topo (direct P2P only behind a shared PCIe switch; cross-RC pairs host-staged)" ;;
    peer)
      P2P_EFF=peer
      if [ $any_cross = 1 ]; then
        if [ $UNSAFE_CROSS_RC = 1 ]; then
          warn "PCIe topology: --p2p peer forced across multiple root complexes ($cross_rcs) via --unsafe-cross-rc; risk of PCIe CTO / machine reset!"
        else
          hard "PCIe topology: --p2p peer refused because cards span multiple PCIe root complexes ($cross_rcs). Direct P2P across root complexes can hard-reset the host. Use --p2p host (or omit --p2p for auto), move all 4 cards onto one root complex, or pass --unsafe-cross-rc to override."
        fi
      elif [ $any_unknown = 1 ]; then
        warn "PCIe topology: --p2p peer requested with unverified root-complex layout; confirm with 'lspci -Dtv' that all cards share one root complex."
      else
        ok "PCIe transport: XEN_P2P_MODE=peer (all cards verified on one root complex)"
      fi ;;
  esac

  # Auto-enable XEN_PLE_RESIDENT=1 in host-staged mode when plenty of RAM is free (strongly recommended by docs/transport.md)
  PLE_RESIDENT_EFF=
  if [ "$P2P_EFF" != peer ]; then
    if [ "$RAM_AV" -ge $((Q38_PLE_RESIDENT_MIN_GIB * NCOP)) ]; then
      PLE_RESIDENT_EFF=1
      info "host-staged mode: enabling XEN_PLE_RESIDENT=1 ($RAM_AV GiB RAM free >= $((Q38_PLE_RESIDENT_MIN_GIB * NCOP)) GiB; avoids unhidden PLE file reads before each step)"
    else
      PLE_RESIDENT_EFF=0
      info "host-staged mode: XEN_PLE_RESIDENT=0 (needs >= $((Q38_PLE_RESIDENT_MIN_GIB * NCOP)) GiB free RAM for ~48 GiB resident PLE table; reading PLE through page cache)"
    fi
  fi
}

if [ "$MODEL_KIND" = qwen38 ]; then
  if [ "$COPIES_OF" -gt 1 ]; then
    check_q38_pcie_topology
  else
    P2P_EFF=peer
    info "PCIe topology: 1-card mode (TP1), no inter-card P2P"
  fi
fi

say "  plan: $USE_CARDS card(s) -> $NCOP cop$([ "$NCOP" = 1 ] && echo y || echo ies)$([ "$NCOP" -gt 1 ] && echo ", plus one router")$([ "$MODEL_KIND" = qwen38 ] && echo " (Qwen3.8-Flash-Next, TP$COPIES_OF, $SLOTS slots, XEN_P2P_MODE=$P2P_EFF)")"
layout_summary
[ "$MODEL_KIND" = qwen38 ] || [ "$BITS" = 8 ] || [ "$COPIES_OF" = 1 ] || [ "$USE_CARDS" -lt 3 ] || info "one-card copies instead (--copies-of 1) give more users in total but each user is slower"
# Single-copy default: bline-ui.py takes --port for both /v1 and /ui while copy1 listens internally on --port+1.
# With --no-ui (or an explicit different --ui-port) copy1 keeps --port itself. With several copies the router serves /ui on --port.
if [ "$NO_UI" = 1 ]; then UI_PORT=; UI_ON=0; UI_FRONT=0; fi
if [ "$NCOP" != 1 ] && [ -n "$UI_PORT" ]; then warn "--ui-port is only used with a single copy: with a router the dashboard is served on --port ($PORT) itself"; UI_PORT=; fi
if [ "$UI_FRONT" = 1 ]; then
  port_list="$PORT (API + web UI), ${LAY_PORT[0]} (copy1)"
elif [ "$NCOP" = 1 ]; then
  port_list=$PORT
  if [ "$UI_ON" = 1 ]; then port_list="$port_list, $UI_PORT (web UI)"; fi
else
  port_list=$PORT..$((PORT+NCOP))
fi
pbusy=
if ! sup_running; then
  check_ports=("$PORT")
  for lp in "${LAY_PORT[@]}"; do
    if [ "$lp" != "$PORT" ]; then check_ports+=("$lp"); fi
  done
  for p in "${check_ports[@]}"; do
    if port_busy "$p"; then [ $NOSERVE = 1 ] && pbusy="$pbusy $p" || die "port $p is already in use. Pick another with --port."; fi
  done
  if [ "$UI_ON" = 1 ] && [ "$UI_PORT" != "$PORT" ] && port_busy "$UI_PORT"; then
    [ $NOSERVE = 1 ] && pbusy="$pbusy $UI_PORT (ui)" || die "port $UI_PORT (the web UI) is already in use. Pick another with --ui-port, or skip the dashboard with --no-ui."
  fi
fi
if [ -n "$pbusy" ]; then soft "port(s)$pbusy already in use. Pick another with --port."; else ok "ports free: $port_list"; fi
mark_done checks

# ---- the prebuilt engine verdict (asked in step 2 before anything needs root, and again in step 3) ------------------
# A pinned release is used only when scripts/bline-engine-fetch.py check-compat says this host fits it: the CPU, the
# OS, the kernel, glibc, a GPU with one of the pin's PCI device ids, the NEO compute runtime in NEO_DIR and the oneAPI
# release. The oneAPI version comes from the compiler when there is one, else from the oneAPI runtime libraries on disk
# (the newest release folder under ONEAPI_ROOT that carries the run-time libraries; see oneapi_runtime_ver below), so a
# machine that has only the runtime - all the prebuilt path needs - is described too. USE_PREBUILT=1 with ENGINE_REASON
# carrying why not: step 2 then installs the runtime libraries only, and step 3 downloads and verifies the release
# instead of compiling.
ENGINE_MANIFEST=${BLINE_ENGINE_MANIFEST:-$DATA/engine-release.json}
USE_PREBUILT=0; ENGINE_REASON=; ONEAPI_RT=; PREBUILT_ELIGIBLE=0
oneapi_find() { ( set +eu; . "$REPO/scripts/oneapi-env.sh" >/dev/null 2>&1; command -v icpx >/dev/null 2>&1 && icpx --version 2>/dev/null | head -1 ) 2>/dev/null || true; }
# oneapi_ver_ok TEXT : true when TEXT contains a oneAPI release YYYY.M >= 2026.2 (2026.2, 2026.3, 2027.x, ...)
oneapi_ver_ok() {
  local s=${1:-} maj min
  [[ $s =~ (^|[^0-9])(20[0-9]{2})\.([0-9]+) ]] || return 1
  maj=$((10#${BASH_REMATCH[2]})); min=$((10#${BASH_REMATCH[3]}))
  (( maj > 2026 || (maj == 2026 && min >= 2) ))
}
# oneapi_runtime_ver ROOT : the newest oneAPI release (YYYY.M) under ROOT whose run-time libraries are installed.
# Three layouts on disk, all accepted: the umbrella one (ROOT/<ver>/lib/libdnnl.so*, one level below the root), the
# apt component one (ROOT/<component>/<ver>/lib/, oneDNN's libdnnl.so* or the SYCL runtime's libsycl.so*) and a
# runtime-only apt install (install-deps.sh --runtime), where the two components carry DIFFERENT releases: the SYCL
# runtime is compiler/2026.2/lib/libsycl.so* while oneDNN is dnnl/2026.1/lib/libdnnl.so*. Scanning libdnnl.so* alone
# would then report 2026.1 and check-compat would reject a host that does run the pinned 2026.2 engine. Nothing at all
# is reported when no libdnnl.so* is anywhere under ROOT: a host without the oneDNN runtime is not a runtime host.
oneapi_runtime_ver() {
  local root=$1 c v f dnnl= names=()
  [ -d "$root" ] || return 0
  for f in "$root"/*/lib/libdnnl.so* "$root"/*/*/lib/libdnnl.so*; do
    if [ -e "$f" ]; then dnnl=$f; break; fi
  done
  [ -n "$dnnl" ] || return 0
  mapfile -t names < <( { for c in "$root"/*/; do
                           c=${c%/}; [ -d "$c" ] || continue
                           for v in "$c"/*/; do
                             v=${v%/}; [ -d "$v/lib" ] || continue
                             for f in "$v"/lib/libdnnl.so* "$v"/lib/libsycl.so*; do
                               [ -e "$f" ] || continue
                               printf '%s\n' "${v##*/}"; break
                             done
                           done
                         done
                         for v in "$root"/*/; do
                           v=${v%/}; [ -d "$v/lib" ] || continue
                           for f in "$v"/lib/libdnnl.so*; do [ -e "$f" ] || continue; printf '%s\n' "${v##*/}"; break; done
                         done; } | grep -E '^[0-9]{4}\.[0-9]+' | sort -u -V )
  if [ "${#names[@]}" -gt 0 ]; then printf '%s' "${names[-1]}"; fi
  return 0
}
prebuilt_verdict() {
  local oav ccargs cc ereason
  USE_PREBUILT=0; ENGINE_REASON=; PREBUILT_ELIGIBLE=0
  ONEAPI_RT=$(oneapi_runtime_ver "${ONEAPI_ROOT:-/opt/intel/oneapi}")
  if [ "$BUILD_FROM_SOURCE" = 1 ]; then
    ENGINE_REASON="--build-from-source: the engine is compiled here from this source tree"
  elif [ ! -f "$REPO/scripts/bline-engine-fetch.py" ]; then
    ENGINE_REASON="no prebuilt engine is available in this checkout: compiling from source"
  elif [ ! -f "$ENGINE_MANIFEST" ]; then
    ENGINE_REASON="no prebuilt engine published yet (manifest missing): compiling from source"
  else
    oav=$(printf '%s' "${ICPX:-}" | grep -oE '20[0-9]{2}\.[0-9]+' | head -n 1 || true)
    [ -n "$oav" ] || oav=$ONEAPI_RT
    ccargs=(check-compat --manifest "$ENGINE_MANIFEST" --repo "$REPO" --neo-dir "$NEO_DIR")
    [ -z "$oav" ] || ccargs+=(--oneapi-version "$oav")
    if cc=$(python3 -I "$REPO/scripts/bline-engine-fetch.py" "${ccargs[@]}" 2>&1); then
      USE_PREBUILT=1
    else
      ereason=$(printf '%s\n' "$cc" | sed -n 's/^incompatible: //p' | head -n 1)
      [ -n "$ereason" ] || ereason=$(printf '%s\n' "$cc" | grep -v '^{' | head -n 3 | tr '\n' ' ' | cut -c1-240)
      if printf '%s' "$ereason" | grep -qE 'PLACEHOLDER|not published|not-published'; then
        ENGINE_REASON="no prebuilt engine published yet (${ereason}): compiling from source"
      else
        ENGINE_REASON="no usable prebuilt engine (${ereason:-unknown reason}): compiling from source"
      fi
      # A fresh host has no oneAPI at all, so the strict check above cannot know the version and says "compile". Ask
      # the same question leniently (only an unknown or missing version becomes a warning; a mismatched CPU, OS,
      # kernel, glibc, GPU or NEO release, and an unpublished or PLACEHOLDER pin, are still refused). When that fits,
      # this host is eligible for the pinned engine and step 2 installs the runtime libraries only.
      if [ $USE_PREBUILT = 0 ] && [ -z "${ICPX:-}" ] && [ -z "$ONEAPI_RT" ] \
         && python3 -I "$REPO/scripts/bline-engine-fetch.py" check-compat --manifest "$ENGINE_MANIFEST" --repo "$REPO" \
              --neo-dir "$NEO_DIR" --lenient-versions >/dev/null 2>&1; then
        PREBUILT_ELIGIBLE=1
      fi
    fi
  fi
  return 0
}

# ---- 2 runtime --------------------------------------------------------------------------------------------------
step 2 "runtime (Intel GPU driver 26.44, Level Zero loader, oneAPI 2026.2+)"
neo_ok() { [ -e "$NEO_DIR/root/usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1" ] && [ -x "$NEO_DIR/root/usr/bin/ocloc-26.44.1" ]; }
if neo_ok && [ $FORCE = 0 ]; then skip "driver already unpacked in $NEO_DIR"
else
  info "The cards need Intel's compute-runtime 26.44.40734.8 with IGC 2.43.9 and gmmlib 22.10.2. Ubuntu's own driver gives wrong"
  info "answers on this model. The installer downloads 6 .deb files from Intel's GitHub releases (about 100 MB), checks their sha256"
  info "and unpacks them into $NEO_DIR. Nothing is installed system-wide, no sudo."
  command -v dpkg-deb >/dev/null 2>&1 || { [ $DRY = 1 ] && warn "dpkg-deb is missing (needed to unpack the .deb files; Debian or Ubuntu has it)." || die "dpkg-deb is missing. The driver step unpacks Intel's .deb files with it (Debian or Ubuntu)."; }
  confirm "Download and unpack the Intel driver files?" || die "download not confirmed."
  [ -e "$NEO_DIR" ] || added dir "$NEO_DIR"
  act "get the driver" env NEO_DIR="$NEO_DIR" "$SCRIPTS/b70/get-neo-26.44.sh"
fi
# The compiler probe and the prebuilt verdict run before anything that needs root, so a host that fits the pinned
# release learns here that this step is runtime libraries only.
ICPX=$(oneapi_find)
prebuilt_verdict
if [ $USE_PREBUILT = 1 ]; then
  ok "the pinned prebuilt engine fits this host: this step needs the runtime libraries only, no oneAPI compiler and no build tools"
elif [ $PREBUILT_ELIGIBLE = 1 ]; then
  ok "this host fits the pinned prebuilt engine once its runtime libraries are installed: this step needs the runtime libraries only, no oneAPI compiler and no build tools"
fi
# compile tools: the engine build needs cmake and ninja; the loader build (below) also git and a C++ compiler
missing=; for t in git cmake ninja g++; do command -v "$t" >/dev/null 2>&1 || missing="$missing $t"; done
if [ -n "$missing" ] && [ $USE_PREBUILT = 1 ]; then
  info "compile tools missing:$missing, and none are needed: the pinned prebuilt engine fits this host, so no compiler and no build tool is installed here (no sudo)"
elif [ -n "$missing" ] && [ $PREBUILT_ELIGIBLE = 1 ]; then
  info "compile tools missing:$missing, and none are needed: this host fits the pinned prebuilt engine, so this step adds the oneAPI runtime libraries only (scripts/install-deps.sh --runtime below) and installs no compiler and no build tool"
elif [ -n "$missing" ]; then
  info "compile tools missing:$missing"
  if confirm_sudo "sudo apt-get update && sudo apt-get install -y git cmake ninja-build build-essential (compile tools for the loader and the engine)"; then
    act "install build tools" sudo sh -c 'apt-get update -q && apt-get install -y git cmake ninja-build build-essential'
  else die "install git cmake ninja-build build-essential, then run again."; fi
fi
if [ -e "$ZE_LOADER_DIR/lib/libze_loader.so.1" ]; then skip "Level Zero loader in $ZE_LOADER_DIR"
elif sys_has_lib libze_loader.so.1 && sys_has_hdr level_zero/ze_api.h; then
  skip "Level Zero loader: the system one (libze1 + libze-dev) is installed. We measured with 1.34.0; a different version is untested."
elif [ $USE_PREBUILT = 1 ] && sys_has_lib libze_loader.so.1; then skip "Level Zero loader: runtime library (libze_loader.so.1) is installed"
elif [ $USE_PREBUILT = 1 ] && [ -n "$missing" ]; then
  hard "the Level Zero loader (libze_loader.so.1) is not installed and the compile tools that would build it are missing:$missing. The pinned prebuilt engine needs that loader at run time: install the runtime package (sudo apt install libze1) or the compile tools, then run again."
elif [ $PREBUILT_ELIGIBLE = 1 ]; then
  info "The Level Zero loader (libze_loader.so.1) is not installed and this step does not build it: the pinned prebuilt engine needs it only at run time, and scripts/install-deps.sh --runtime below installs it with the oneAPI runtime (Ubuntu's libze1 package)."
else
  info "The Level Zero loader (the layer the program talks to the card through) with its headers is not installed. The installer"
  info "builds Intel's v1.34.0 from source (github.com/oneapi-src/level-zero) into $ZE_LOADER_DIR (about 2 minutes, no sudo)."
  confirm "Download and build the Level Zero loader?" || die "not confirmed."
  [ -e "$ZE_LOADER_DIR" ] || added dir "$ZE_LOADER_DIR"; [ -e "$ZE_LOADER_DIR.src" ] || added dir "$ZE_LOADER_DIR.src"
  act "build the loader" env ZE_LOADER_DIR="$ZE_LOADER_DIR" "$SCRIPTS/b70/build-ze-loader.sh"
fi
if [ -n "$ICPX" ] && oneapi_ver_ok "$ICPX"; then ok "oneAPI 2026.2+ found ($ICPX)"
elif [ $USE_PREBUILT = 1 ] && [ -z "$ICPX" ] && [ -n "$ONEAPI_RT" ]; then
  ok "oneAPI runtime $ONEAPI_RT found under ${ONEAPI_ROOT:-/opt/intel/oneapi} (libdnnl.so* / libsycl.so*): the pinned prebuilt engine runs on the runtime libraries, so no oneAPI package is installed here"
elif [ $PREBUILT_ELIGIBLE = 1 ] && [ -z "$ICPX" ] && [ -z "$ONEAPI_RT" ]; then
  info "This host fits the pinned prebuilt engine; only the oneAPI runtime libraries are missing, so this step adds the"
  info "runtime only: no oneAPI compiler (icpx) and no build tools (git, cmake, ninja, g++) are installed here."
  info "The runtime-only packages, from Intel's apt repository (needs root): intel-oneapi-compiler-dpcpp-cpp-runtime-2026.2,"
  info "intel-oneapi-dnnl-2026.1 and libze1 (the Level Zero loader runtime, libze_loader.so.1)."
  info "scripts/install-deps.sh --runtime does more than those three packages: it adds Intel's oneAPI apt source and the"
  info "kobuk-team intel-graphics PPA (Launchpad), and pins what it installs in /etc/apt/preferences.d/xenithium-deps.pref."
  info "A newer GPU runtime already on this host is kept, never downgraded (only --allow-downgrade would replace it). Decline"
  info "this step and add the three packages by hand if you would rather not have that PPA and those pins on this host."
  if confirm_sudo "run scripts/install-deps.sh --runtime: Intel's oneAPI runtime (no compiler) + Level Zero runtime + the kobuk-team PPA and apt pins"; then
    act "install oneAPI runtime" sudo "$REPO/scripts/install-deps.sh" --runtime
    if [ $DRY = 0 ]; then
      ONEAPI_RT=$(oneapi_runtime_ver "${ONEAPI_ROOT:-/opt/intel/oneapi}")
      [ -n "$ONEAPI_RT" ] || die "oneAPI runtime still not found after install-deps.sh --runtime."
      [ -e "$ZE_LOADER_DIR/lib/libze_loader.so.1" ] || sys_has_lib libze_loader.so.1 \
        || die "libze_loader.so.1 still not found after install-deps.sh --runtime (Ubuntu's libze1 package provides it)."
      ok "oneAPI runtime $ONEAPI_RT found under ${ONEAPI_ROOT:-/opt/intel/oneapi} (libdnnl.so* / libsycl.so*): the pinned prebuilt engine runs on the runtime libraries, so no oneAPI compiler is installed here"
      prebuilt_verdict
      [ $USE_PREBUILT = 1 ] || die "the pinned prebuilt engine still does not fit this host after install-deps.sh --runtime: $ENGINE_REASON"
    fi
  else die "install the oneAPI 2026.2 runtime and libze1 as described above, then run again."; fi
else
  if [ -n "$ICPX" ]; then warn "found an older oneAPI compiler: $ICPX. B-Line needs oneAPI 2026.2 or newer (2026.2+)."; else info "oneAPI 2026.2+ (Intel's compiler and oneDNN) was not found."; fi
  info "How to get it (Intel's official apt repository, needs root):"
  info "  1. add Intel's key and source (the key is in docker/keys/oneapi.pub; scripts/install-deps.sh checks its sha256)"
  info "     deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main"
  info "  2. sudo apt install intel-oneapi-compiler-dpcpp-cpp-2026.2 intel-oneapi-dnnl-devel-2026.1"
  info "scripts/install-deps.sh (Xenithium's) does both, and more: it also adds the kobuk-team intel-graphics PPA (Launchpad), installs"
  info "its GPU packages (runtime 26.35) system-wide, and pins every package it installs in /etc/apt/preferences.d/xenithium-deps.pref."
  info "A newer GPU runtime already installed (say 26.44) is kept, never downgraded (only --allow-downgrade does that). If the PPA's"
  info "file store (launchpad.net) does not answer, it stops after about 2 minutes: then use the two apt packages in step 2 above."
  info "B-Line itself runs on the unpacked 26.44 runtime. If you want less on your system, do steps 1 and 2 by hand instead."
  info "Already installed elsewhere? export XEN_ONEAPI=<its oneAPI 2026.2+ folder> (or ONEAPI_ROOT) and run again."
  if confirm_sudo "run scripts/install-deps.sh: Intel's oneAPI apt source + the kobuk-team intel-graphics PPA, apt pins, oneAPI 2026.2, build tools, GPU packages"; then
    act "install oneAPI and build tools" sudo "$REPO/scripts/install-deps.sh"
    ICPX=$(oneapi_find)
    [ $DRY = 1 ] || { oneapi_ver_ok "$ICPX" || die "oneAPI 2026.2+ still not found after install-deps.sh."; }
  else die "install oneAPI 2026.2 or newer (2026.2+) as described above, then run again."; fi
fi
# oneDNN: the build takes libdnnl.so where CMake finds it ($DNNLROOT/lib first, then oneAPI's) and wants its headers
# beside it (lib/../include/oneapi/dnnl/dnnl.hpp).
dnnl_find() { ( set +eu; . "$REPO/scripts/oneapi-env.sh" >/dev/null 2>&1
  c=; [ -z "${DNNLROOT:-}" ] || c="$DNNLROOT/lib"
  IFS=:; for p in ${CMAKE_PREFIX_PATH:-}; do c="$c:$p/lib"; done
  c="$c:/opt/intel/oneapi/dnnl/latest/lib"
  for p in $PATH; do case $p in */bin|*/sbin) c="$c:${p%/*}/lib" ;; *) c="$c:$p/lib" ;; esac; done
  c="$c:/usr/local/lib:/usr/lib/x86_64-linux-gnu:/usr/lib"
  for p in $c; do
    [ -n "$p" ] && [ -e "$p/libdnnl.so" ] || continue
    if [ -f "$p/../include/oneapi/dnnl/dnnl.hpp" ]; then echo "ok $(realpath -m "$p")"; else echo "noheaders $(realpath -m "$p")"; fi; exit 0
  done; echo none ) 2>/dev/null || true; }
if [ -n "$ICPX" ]; then
  read -r dk dl <<<"$(dnnl_find)"
  case $dk in
    ok) ok "oneDNN found ($dl, with its headers)" ;;
    noheaders) hard "oneDNN: $dl has libdnnl.so but not its headers (../include/oneapi/dnnl/dnnl.hpp), so the build cannot use it. Install Intel's intel-oneapi-dnnl-devel-2026.1 (apt, as above), or point XEN_DNNL_ROOT at a oneDNN 3.13 install that has include/ and lib/, and run again." ;;
    *) hard "oneDNN (libdnnl.so) was not found. It comes with oneAPI (intel-oneapi-dnnl-devel-2026.1, apt, as above); one installed elsewhere: export XEN_DNNL_ROOT=<its folder with include/ and lib/>." ;;
  esac
fi
mark_done runtime

# ---- 3 build ----------------------------------------------------------------------------------------------------
step 3 "build (compile the server, run the host tests)"
export BUILD=$BD   # build.sh and bake.sh read BUILD
LOADER_ENV=(env); [ ! -e "$ZE_LOADER_DIR/lib/libze_loader.so.1" ] || LOADER_ENV=(env "ZE_LOADER_DIR=$ZE_LOADER_DIR")
# The prebuilt engine: used only when the pinned release (scripts/data/engine-release.json) was built for exactly this
# NEO compute runtime and oneAPI release (and the CPU, kernel, glibc and GPU fit). Anything else, or --build-from-source,
# compiles. Nothing from the tarball is ever run by this script; bline-engine-fetch.py downloads (https only, capped),
# checks the sha256 of the tarball and of every file, unpacks it safely and swaps it into place.
prebuilt_verdict
[ $USE_PREBUILT = 1 ] || info "engine: $ENGINE_REASON"
if done_step build && [ -x "$BD/xenithium-server" ] && ! { [ "$BUILD_FROM_SOURCE" = 1 ] && [ -f "$BD/.bline-prebuilt.json" ]; }; then skip "already built: $BD/xenithium-server$([ -f "$BD/.bline-prebuilt.json" ] && echo " (prebuilt release)")"
elif [ $USE_PREBUILT = 1 ]; then
  info "Downloads the prebuilt engine release (https, size-capped, sha256 of the tarball and of every file checked) instead of compiling it."
  FETCH_ARGS=(fetch --manifest "$ENGINE_MANIFEST" --dest-build "$BD" --cache-dir "$BLINE_HOME/cache")
  [ -z "${BLINE_ENGINE_URL:-}" ] || FETCH_ARGS+=(--url-override "$BLINE_ENGINE_URL")
  if [ $DRY = 1 ]; then plan "download and verify the prebuilt engine into $BD"; info "(python3 -I $REPO/scripts/bline-engine-fetch.py ${FETCH_ARGS[*]})"
  else
    confirm "Download the prebuilt B-Line engine?" || die "download not confirmed."
    [ -e "$BD" ] || added dir "$BD"
    mkhome; mkdir -p "$BLINE_HOME/logs"; added dir "$BLINE_HOME/cache"; plan "fetch (log: $BLINE_HOME/logs/fetch-engine.log)"
    python3 -I "$REPO/scripts/bline-engine-fetch.py" "${FETCH_ARGS[@]}" > "$BLINE_HOME/logs/fetch-engine.log" 2>&1 \
      || { tail -n 25 "$BLINE_HOME/logs/fetch-engine.log" >&2; die "the prebuilt engine download failed (last lines above; full log $BLINE_HOME/logs/fetch-engine.log). Run again, or use --build-from-source to compile it."; }
    [ -x "$BD/xenithium-server" ] || die "the prebuilt engine was installed but $BD/xenithium-server is missing."
    ok "prebuilt engine installed in $BD"
  fi
else
  info "Compiles the server with oneAPI (about 10-20 minutes the first time) and runs the CPU-only host tests."
  if [ $DRY = 1 ]; then plan "build"; info "(cd $REPO && NEO_DIR=$NEO_DIR ${LOADER_ENV[*]:1} $SCRIPTS/b70/build.sh --test) > $BLINE_HOME/logs/build.log"
  else
    [ -e "$BD" ] || added dir "$BD"
    mkhome; mkdir -p "$BLINE_HOME/logs"; plan "build (log: $BLINE_HOME/logs/build.log)"
    ( cd "$REPO" && "${LOADER_ENV[@]}" "$SCRIPTS/b70/build.sh" --test ) > "$BLINE_HOME/logs/build.log" 2>&1 \
      || { tail -n 25 "$BLINE_HOME/logs/build.log" >&2; die "the build failed (last lines above; full log $BLINE_HOME/logs/build.log)."; }
    [ -x "$BD/xenithium-server" ] || die "the build finished but $BD/xenithium-server is missing."
    rm -f "$BD/.bline-prebuilt.json"   # a source build over a prebuilt tree: it is no longer that release
    grep -E "tests passed|tests failed" "$BLINE_HOME/logs/build.log" | tail -n 1 | sed 's/^/        tests: /' || true
  fi
fi
mark_done build

# ---- 4 model ----------------------------------------------------------------------------------------------------
step 4 "model and drafter"
verify_sums() {  # verify_sums DIR MANIFEST NAME
  [ -f "$2" ] || { warn "no checksum list $2"; return 0; }
  if [ $DRY = 1 ]; then plan "check sha256 of $3 files against $(basename "$2")"; return 0; fi
  info "checking sha256 of $3 (reads every file once)"
  ( cd "$1" && sha256sum --quiet -c "$2" ) || return 1
}
# ---- Qwen3.8 integrity: the pinned revision's own list, scripts/data/qwen38-model.sha256 and qwen38-drafter.sha256 ----
# Both lists are sha256sum -c format: one '<sha256>  <file>' line per LFS blob of the pinned revision, and '#' comment
# lines for the small non-LFS files (they carry no lfs.sha256, so --revision covers them; GNU coreutils sha256sum
# ignores '#' lines, so they are harmless here). A file that does not match is never renamed into place: the failing
# names are printed and the installer stops with a non-zero exit.
q38_sums() {  # q38_sums NEW OLD : the list to use ($DATA/NEW, else $DATA/OLD for a checkout that still has the old name)
  local n
  for n in "$1" "$2"; do
    if [ -n "$n" ] && [ -f "$DATA/$n" ]; then printf '%s\n' "$DATA/$n"; return 0; fi
  done
  return 1
}
q38_verify() {  # q38_verify DIR MANIFEST NAME : sha256sum -c every listed file in DIR; stops, naming each bad or absent one
  local dir=$1 man=$2 name=$3 out rc=0 bad
  [ -f "$man" ] || die "the checksum list $man for $name is missing: it carries the sha256 of every file of the pinned revision. Put it back in scripts/data/ and run again."
  [ -s "$man" ] || die "the checksum list $man for $name is empty: there is nothing to check against. Put it back in scripts/data/ and run again."
  if [ $DRY = 1 ]; then plan "check sha256 of $name files against $(basename "$man")"; return 0; fi
  info "checking sha256 of $name against $(basename "$man") (reads every file once)"
  out=$( cd "$dir" && sha256sum --quiet -c "$man" 2>&1 ) || rc=$?
  if [ "$rc" != 0 ]; then
    if [ -n "$out" ]; then printf '%s\n' "$out" >&2; fi
    bad=$(sed -n 's/^\(.*\): FAILED.*/\1/p' <<<"$out" | awk '{printf "%s%s", sep, $0; sep=", "}')
    [ -n "$bad" ] || bad="a file listed in $(basename "$man")"
    die "sha256 check of $name failed: $bad does not match its sha256 (or is missing) in $dir. Delete those files and run again: the download resumes and fetches them anew."
  fi
  ok "$name: every file in $(basename "$man") matches its sha256"
}
# a check that passed is remembered (state "verified:DIR"); one that failed is run again next time
verified() { [ -f "$STATE" ] && grep -qxF "verified:$1" "$STATE"; }
mark_verified() { [ $DRY = 1 ] && return 0; mkhome; grep -qxF "verified:$1" "$STATE" 2>/dev/null || echo "verified:$1" >> "$STATE"; }
check_found() {  # check_found DIR MANIFEST NAME REV : files found on disk
  verified "$1" && return 0
  if verify_sums "$1" "$2" "$3"; then mark_verified "$1"; return 0; fi
  # our own download: a bad file must be fetched again, never used
  is_added model "$1" && die "a file in $1 does not match its sha256 (named above). Delete that file and run again: the download resumes and fetches it anew."
  warn "these files differ from revision ${4:0:12}, the one we measured. They may be another revision or damaged. Continuing."
}
need_hf() {  # the hf command, or a plain way to get it
  HF=$(hf_tool)
  if [ -z "$HF" ]; then
    info "The Hugging Face command (hf) is not installed. It comes with: pipx install huggingface_hub (no sudo; needs pipx)."
    if [ -x "$HOME/.local/bin/hf" ]; then   # installed before (pipx), only not on PATH: use it, do not install or own it
      export PATH="$HOME/.local/bin:$PATH"; info "found $HOME/.local/bin/hf (not on your PATH; 'pipx ensurepath' adds it)"
    elif command -v pipx >/dev/null 2>&1; then
      confirm "Install the hf tool with pipx?" || die "install hf (pipx install huggingface_hub; pipx ensurepath) and run again."
      pipx list --short 2>/dev/null | grep -qiE '^huggingface[-_]hub ' || added pipx huggingface_hub   # only if it is ours
      act "install hf" pipx install huggingface_hub
      [ $DRY = 1 ] || { export PATH="$HOME/.local/bin:$PATH"; HF=$(hf_tool); [ -n "$HF" ] || die "hf not on PATH after install: run 'pipx ensurepath', open a new shell and run again."; }
      HF=hf
    elif [ $DRY = 1 ]; then info "(would stop here: pipx is missing; sudo apt install pipx, then pipx install huggingface_hub)"
    else die "pipx is missing: sudo apt install pipx, then pipx install huggingface_hub, then run again (or use --model-dir for files you already have)."; fi
  fi
}

if [ "$MODEL_KIND" = qwen38 ]; then
  if [ -n "$Q38_DIR" ]; then
    skip "Qwen3.8-Flash-Next int4 on disk: $Q38_DIR"
    if [[ $Q38_REV =~ ^[0-9a-f]{40}$ ]]; then
      Q38_FOUND_SUMS=$(q38_sums "$Q38_MANIFEST" "$Q38_MANIFEST_OLD") || Q38_FOUND_SUMS=
      if [ -n "$Q38_FOUND_SUMS" ]; then
        check_found "$Q38_DIR" "$Q38_FOUND_SUMS" "Qwen3.8-Flash-Next" "$Q38_REV"
      else
        warn "no checksum list for $Q38_REPO ($DATA/$Q38_MANIFEST or $DATA/$Q38_MANIFEST_OLD): the folder on disk is not checked against any sha256 list."
      fi
    fi
  else
    if [[ $Q38_REV =~ ^[0-9a-f]{40}$ ]]; then
      info "Downloads $Q38_REPO at pinned revision $Q38_REV (about $Q38_DL_GIB GB, resumable) to $MODEL_OUT."
    else
      warn "$Q38_REPO has no pinned commit revision in this pre-release checkout yet (Q38_REV=$Q38_REV); downloading main branch (pin before public release)."
      info "Downloads $Q38_REPO (about $Q38_DL_GIB GB, Intel AutoRound W4A16 int4 public checkpoint; no local bake needed) to $MODEL_OUT."
    fi
    # the checksum list of the pinned revision: without it a pinned download is refused before it starts (a 181 GB
    # download that cannot be checked is not an install), and an unpinned one simply skips the check as before
    Q38_SUMS=$(q38_sums "$Q38_MANIFEST" "$Q38_MANIFEST_OLD") || Q38_SUMS=
    if [[ $Q38_REV =~ ^[0-9a-f]{40}$ ]]; then
      [ -n "$Q38_SUMS" ] || die "no checksum list for $Q38_REPO at revision $Q38_REV: looked for $DATA/$Q38_MANIFEST and $DATA/$Q38_MANIFEST_OLD. A pinned download is only accepted when every listed file can be checked. Restore scripts/data/ and run again."
      info "Integrity: after the download, sha256sum -c checks every file listed in $(basename "$Q38_SUMS"); the --revision pin covers the small non-LFS files."
    fi
    info "Plan: Intel's public AutoRound int4 checkpoint now; B-Line's own int4 (generic calibration only) will follow after quality checks (see docs/qwen38.md)."
    Q38_USE_NATIVE=0
    if [ "$DOWNLOADER" = native ] && [[ $Q38_REV =~ ^[0-9a-f]{40}$ ]] && [ -n "$Q38_SUMS" ]; then
      Q38_USE_NATIVE=1
    else
      need_hf
    fi
    if [ -n "$(ls -A "$MODEL_OUT" 2>/dev/null)" ]; then
      if [ "$(classify "$MODEL_OUT")" = partial-q38 ] && is_added model "$MODEL_OUT"; then
        info "removing unfinished download at $MODEL_OUT (created by an earlier run of this installer)"
        act "remove $MODEL_OUT" rm -rf -- "$MODEL_OUT"
      else
        die "$MODEL_OUT already holds files that are not a finished Qwen3.8-Flash-Next int4 model. Move them, or pick another place with --models-dir."
      fi
    fi
    confirm "Download $Q38_REPO (about $Q38_DL_GIB GB)?" || die "download not confirmed."
    [ -e "$MODEL_OUT" ] || added model "$MODEL_OUT"; [ -e "$MODEL_OUT.part" ] || added model "$MODEL_OUT.part"
    if [ "$Q38_USE_NATIVE" = 1 ]; then
      FA=(--target qwen38-model --manifest "$Q38_SUMS" --data-dir "$(fetch_data_dir)")
      if [ ${#IMPORT_DIRS[@]} -gt 0 ]; then
        IA=(); for d in "${IMPORT_DIRS[@]}"; do IA+=(--scan "$d"); done
        act "look for Qwen3.8 files you already have (${IMPORT_DIRS[*]})" fetch_import "$MODEL_OUT.part" "${FA[@]}" "${IA[@]}"
      fi
      [ -z "${BLINE_FETCH_URL_TEMPLATE:-}" ] || FA+=(--url-template "$BLINE_FETCH_URL_TEMPLATE" --rev "$Q38_REV")
      [ -z "$MIRROR" ] || FA+=(--mirror "$MIRROR")
      act "download Qwen3.8-Flash-Next with bline-fetch (resumes where it stopped; every file is verified)" python3 -I "$REPO/scripts/bline-fetch.py" download --dest "$MODEL_OUT.part" "${FA[@]}" || die "$(q38_dl_fail_msg)"
    elif [[ $Q38_REV =~ ^[0-9a-f]{40}$ ]]; then
      act "download Qwen3.8-Flash-Next (resumes where it stopped)" "${HF:-hf}" download "$Q38_REPO" --revision "$Q38_REV" --local-dir "$MODEL_OUT.part" || die "$(q38_dl_fail_msg)"
    else
      act "download Qwen3.8-Flash-Next (resumes where it stopped)" "${HF:-hf}" download "$Q38_REPO" --local-dir "$MODEL_OUT.part" || die "$(q38_dl_fail_msg)"
    fi
    if [ $DRY = 1 ]; then
      plan "validate Qwen3.8-Flash-Next checkpoint${Q38_SUMS:+ + sha256 against $(basename "$Q38_SUMS")}, then rename $MODEL_OUT.part to $MODEL_OUT"
    else
      if [ -n "$Q38_SUMS" ]; then
        q38_verify "$MODEL_OUT.part" "$Q38_SUMS" "Qwen3.8-Flash-Next"
      else
        warn "no checksum list for $Q38_REPO ($DATA/$Q38_MANIFEST or $DATA/$Q38_MANIFEST_OLD): the download is not checked against any sha256 list."
      fi
      valid_kind q38-int4 "$MODEL_OUT.part" || die "the download in $MODEL_OUT.part is not a complete Qwen3.8-Flash-Next symmetric int4 g128 checkpoint (config.json and every shard of model.safetensors.index.json)."
      rm -rf -- "$MODEL_OUT.part/.cache"
      mkdir -p "$(dirname "$MODEL_OUT")"; mv -T -- "$MODEL_OUT.part" "$MODEL_OUT" || die "could not rename $MODEL_OUT.part to $MODEL_OUT."
      mark_verified "$MODEL_OUT"
    fi
    Q38_DIR=$MODEL_OUT
  fi

  if [ $NO_DRAFTER = 1 ]; then
    skip "drafter skipped (--no-drafter)"
    Q38_DRAFTER_DIR=
  elif [ -n "$Q38_DRAFTER_DIR" ]; then
    skip "drafter on disk: $Q38_DRAFTER_DIR"
    if [[ $Q38_DRAFT_REV =~ ^[0-9a-f]{40}$ ]]; then
      Q38_DRAFT_FOUND_SUMS=$(q38_sums "$Q38_DRAFT_MANIFEST" "$Q38_DRAFT_MANIFEST_OLD") || Q38_DRAFT_FOUND_SUMS=
      if [ -n "$Q38_DRAFT_FOUND_SUMS" ]; then
        check_found "$Q38_DRAFTER_DIR" "$Q38_DRAFT_FOUND_SUMS" "the Qwen3.8 DFlash 2 drafter" "$Q38_DRAFT_REV"
      else
        warn "no checksum list for $Q38_DRAFT_REPO ($DATA/$Q38_DRAFT_MANIFEST or $DATA/$Q38_DRAFT_MANIFEST_OLD): the drafter on disk is not checked against any sha256 list."
      fi
    fi
  else
    info "The DFlash 2 drafter ($Q38_DRAFT_REPO, about $Q38_DRAFT_DL_GIB GB) is a third-party model by Inco AI (Apache-2.0)."
    info "It is downloaded directly from Hugging Face to your disk, NEVER re-hosted by B-Line. Check its licence on its Hugging Face page (or pass --no-drafter)."
    Q38_DRAFT_SUMS=$(q38_sums "$Q38_DRAFT_MANIFEST" "$Q38_DRAFT_MANIFEST_OLD") || Q38_DRAFT_SUMS=
    if [[ $Q38_DRAFT_REV =~ ^[0-9a-f]{40}$ ]]; then
      [ -n "$Q38_DRAFT_SUMS" ] || die "no checksum list for $Q38_DRAFT_REPO at revision $Q38_DRAFT_REV: looked for $DATA/$Q38_DRAFT_MANIFEST and $DATA/$Q38_DRAFT_MANIFEST_OLD. Restore scripts/data/ and run again."
      info "Integrity: after the download, sha256sum -c checks every file listed in $(basename "$Q38_DRAFT_SUMS"); the --revision pin covers the small non-LFS files."
    fi
    Q38_DRAFT_NATIVE=0
    if [ "$DOWNLOADER" = native ] && [[ $Q38_DRAFT_REV =~ ^[0-9a-f]{40}$ ]] && [ -n "$Q38_DRAFT_SUMS" ]; then
      Q38_DRAFT_NATIVE=1
    else
      need_hf
    fi
    confirm "Download the DFlash 2 drafter (~$Q38_DRAFT_DL_GIB GB) from huggingface.co/$Q38_DRAFT_REPO?" || die "download not confirmed."
    [ -e "$Q38_DRAFT_OUT" ] || added model "$Q38_DRAFT_OUT"
    if [ "$Q38_DRAFT_NATIVE" = 1 ]; then
      FA=(--target qwen38-drafter --manifest "$Q38_DRAFT_SUMS" --data-dir "$(fetch_data_dir)")
      if [ ${#IMPORT_DIRS[@]} -gt 0 ] && [ -f "${Q38_DRAFT_SUMS}.sizes" ]; then
        IA=(); for d in "${IMPORT_DIRS[@]}"; do IA+=(--scan "$d"); done
        act "look for Qwen3.8 drafter files you already have (${IMPORT_DIRS[*]})" fetch_import "$Q38_DRAFT_OUT" "${FA[@]}" "${IA[@]}"
      fi
      _q38d_tpl=${BLINE_FETCH_DRAFTER_URL_TEMPLATE:-${BLINE_FETCH_URL_TEMPLATE:-}}
      [ -z "$_q38d_tpl" ] || FA+=(--url-template "$_q38d_tpl" --rev "$Q38_DRAFT_REV")
      [ -z "$MIRROR" ] || FA+=(--mirror "$MIRROR")
      act "download the DFlash 2 drafter with bline-fetch" python3 -I "$REPO/scripts/bline-fetch.py" download --dest "$Q38_DRAFT_OUT" "${FA[@]}"
    elif [[ $Q38_DRAFT_REV =~ ^[0-9a-f]{40}$ ]]; then
      act "download the DFlash 2 drafter" "${HF:-hf}" download "$Q38_DRAFT_REPO" --revision "$Q38_DRAFT_REV" --local-dir "$Q38_DRAFT_OUT"
    else
      warn "$Q38_DRAFT_REPO has no pinned commit revision in this pre-release checkout yet (Q38_DRAFT_REV=$Q38_DRAFT_REV)."
      act "download the DFlash 2 drafter" "${HF:-hf}" download "$Q38_DRAFT_REPO" --local-dir "$Q38_DRAFT_OUT"
    fi
    if [ $DRY = 0 ]; then
      if [ -n "$Q38_DRAFT_SUMS" ]; then
        q38_verify "$Q38_DRAFT_OUT" "$Q38_DRAFT_SUMS" "the Qwen3.8 DFlash 2 drafter"
      else
        warn "no checksum list for $Q38_DRAFT_REPO ($DATA/$Q38_DRAFT_MANIFEST or $DATA/$Q38_DRAFT_MANIFEST_OLD): the drafter download is not checked against any sha256 list."
      fi
      valid_kind drafter "$Q38_DRAFT_OUT" || die "the drafter download in $Q38_DRAFT_OUT is not a complete Qwen3.8 DFlash 2 drafter."
      mark_verified "$Q38_DRAFT_OUT"
    fi
    Q38_DRAFTER_DIR=$Q38_DRAFT_OUT
  fi
  conf_set Q38_DIR "$Q38_DIR"; conf_set Q38_DRAFTER_DIR "$Q38_DRAFTER_DIR"
  mark_done model
else
  # the pre-baked model: downloaded into MODEL_OUT.part (a folder the scans never take for a model), checked there, and only
  # then renamed to MODEL_OUT. So a stopped or damaged download is never taken for a finished model, and a rerun resumes.
  prebaked_checks() {  # prebaked_checks DIR : what must hold on top of the sha256 of every listed file
    python3 -I - "$1" "$DATA/$BAKED_MANIFEST" "$BITS" <<'PY' || return 1
import json, os, sys
d, man, want_bits = sys.argv[1], sys.argv[2], int(sys.argv[3])
want = set(l.split(None, 1)[1].strip().lstrip("*") for l in open(man) if l.strip())
have, bad = set(), []
for root, dirs, files in os.walk(d):
    dirs[:] = [x for x in dirs if not (root == d and x == ".cache")]
    for f in files + [x for x in dirs if os.path.islink(os.path.join(root, x))]:
        p = os.path.join(root, f); rel = os.path.relpath(p, d)
        if os.path.islink(p): bad.append(rel); continue
        have.add(rel)
have -= {".gitattributes", "SHA256SUMS"}   # the hub's own file, and the list (compared below)
if bad: print("not a plain file: " + ", ".join(sorted(bad))); sys.exit(1)
if have - want: print("files that are not in the checksum list: " + ", ".join(sorted(have - want))); sys.exit(1)
try:
    if open(os.path.join(d, "SHA256SUMS"), "rb").read() != open(man, "rb").read(): print("the downloaded SHA256SUMS differs from the one shipped with this installer"); sys.exit(1)
except OSError: print("SHA256SUMS missing in the download"); sys.exit(1)
c = json.load(open(os.path.join(d, "config.json")))
q = c.get("quantization_config") or (c.get("text_config") or {}).get("quantization_config") or {}
# the bake (xenithium-bake assemble) writes ple_embedding_dtype into text_config
ple_dt = (c.get("text_config") or {}).get("ple_embedding_dtype") or c.get("ple_embedding_dtype")
if want_bits == 8:
    if q.get("bits") != 8 or q.get("xenithium_bake") != "rtn8" or q.get("xenithium_expert_format") != "w8r1" or ple_dt != "int8":
        print("format: config.json is not this installer's 8-bit format (quantization_config bits 8, xenithium_bake rtn8, xenithium_expert_format w8r1, ple_embedding_dtype int8): a newer or other format needs a newer B-Line"); sys.exit(1)
elif q.get("xenithium_bake") not in ("rtn", "autoround-gpu-public-q4-g128") or ple_dt != "int8":
    print("format: config.json is not this installer's 4-bit format (quantization_config.xenithium_bake rtn or autoround-gpu-public-q4-g128, ple_embedding_dtype int8): a newer or other format needs a newer B-Line"); sys.exit(1)
PY
  }
  if [ -n "$BAKED_DIR" ]; then skip "baked model on disk: $BAKED_DIR (no BF16 source needed)"
  elif [ $USE_PREBAKED = 1 ]; then
    # the engine must know the format: this repo must contain the commit that added it (checked when this is a git checkout)
    if [ -e "$REPO/.git" ] && command -v git >/dev/null 2>&1; then   # a tarball has no history to ask: its files are this version's
      { git -C "$REPO" cat-file -e "$BAKED_MIN_COMMIT^{commit}" 2>/dev/null && git -C "$REPO" merge-base --is-ancestor "$BAKED_MIN_COMMIT" HEAD 2>/dev/null; } ||
        die "this B-Line checkout does not contain commit $BAKED_MIN_COMMIT (an older or a shallow clone), which the pre-baked model needs. Update it (git pull, or git fetch --unshallow), or use --from-source."
    fi
    info "Downloads the pre-baked ${BITS}-bit model $BAKED_REPO at revision ${BAKED_REV:0:12} (about $BAKED_DL_GIB GB, resumable) to $MODEL_OUT."
    if [ "$BITS" = 8 ]; then info "It is Qwen4-35B-A3B quantized with BITS=8 scripts/b70/bake.sh (round-to-nearest, no calibration data); every file is checked against"
    else info "It is Qwen4-35B-A3B int4 with GPU-calibrated experts (AutoRound, public data only; not rebuilt by --from-source, which bakes round-to-nearest); every file is checked against"; fi
    info "scripts/data/$BAKED_MANIFEST before it is used. To build the same files yourself: --from-source$([ "$BITS" = 8 ] && echo " --bits 8")."
    if [ "$DOWNLOADER" != native ] && [ ${#IMPORT_DIRS[@]} -eq 0 ]; then
      need_hf
    fi
    # something of yours at MODEL_OUT: never written into (an unfinished bake of ours is the one exception, removed after the yes)
    stale=0
    if [ -n "$(ls -A "$MODEL_OUT" 2>/dev/null)" ]; then
      if [ "$(classify "$MODEL_OUT")" = partial-baked ] && is_added model "$MODEL_OUT"; then stale=1
      else die "$MODEL_OUT already holds files that are not a finished ${BITS}-bit model. Move them, or pick another place with --models-dir."; fi
    fi
    confirm "Download $BAKED_REPO (about $BAKED_DL_GIB GB)?" || die "download not confirmed."
    if [ $stale = 1 ]; then
      info "removing the unfinished bake at $MODEL_OUT (made by an earlier run of this installer)"
      act "remove $MODEL_OUT" rm -rf -- "$MODEL_OUT" "$MODEL_OUT.work"
    fi
    [ -e "$MODEL_OUT" ] || added model "$MODEL_OUT"; [ -e "$MODEL_OUT.part" ] || added model "$MODEL_OUT.part"
    if [ "$DOWNLOADER" = native ] || [ ${#IMPORT_DIRS[@]} -gt 0 ]; then
      FT=${BAKED_MANIFEST%.sha256}; FA=(--target "$FT" --manifest "$DATA/$BAKED_MANIFEST" --data-dir "$(fetch_data_dir)")
      if [ ${#IMPORT_DIRS[@]} -gt 0 ]; then
        IA=(); for d in "${IMPORT_DIRS[@]}"; do IA+=(--scan "$d"); done
        act "look for model files you already have (${IMPORT_DIRS[*]})" fetch_import "$MODEL_OUT.part" "${FA[@]}" "${IA[@]}"
      fi
      [ -z "${BLINE_FETCH_URL_TEMPLATE:-}" ] || FA+=(--url-template "$BLINE_FETCH_URL_TEMPLATE" --rev "$BAKED_REV")
      [ -z "$MIRROR" ] || FA+=(--mirror "$MIRROR")
      act "download the pre-baked model with bline-fetch (resumes where it stopped; every file's sha256 is checked)" python3 -I "$REPO/scripts/bline-fetch.py" download --dest "$MODEL_OUT.part" "${FA[@]}"
    else
      act "download the pre-baked model (resumes where it stopped)" hf_dl "${HF:-hf}" "$BAKED_REPO" "$BAKED_REV" "$MODEL_OUT.part" "$BAKED_DL_GIB"
    fi
    if [ $DRY = 1 ]; then plan "check the folder has only the listed files (no links), the format, the sha256 of every file, then rename $MODEL_OUT.part to $MODEL_OUT"
    else
      # first what is cheap (only listed plain files, our SHA256SUMS, the format), then the hashes: nothing is read through a link
      prebaked_checks "$MODEL_OUT.part" || die "the download in $MODEL_OUT.part is not what this installer expects (named above). Nothing was used. Delete $MODEL_OUT.part and run again, or use --from-source."
      verify_sums "$MODEL_OUT.part" "$DATA/$BAKED_MANIFEST" "the pre-baked model" || die "a file does not match its sha256 (named above). Delete that file in $MODEL_OUT.part and run again: the download resumes and fetches it anew. Nothing was used."
      valid_kind baked "$MODEL_OUT.part" || die "the download is not a complete ${BITS}-bit model folder (config.json, every layer's experts file, trunk and ple files)."
      rm -rf -- "$MODEL_OUT.part/.cache" "$MODEL_OUT.part/.gitattributes"
      : > "$MODEL_OUT.part/.bline-baked"
      mkdir -p "$(dirname "$MODEL_OUT")"; mv -T -- "$MODEL_OUT.part" "$MODEL_OUT" || die "could not rename $MODEL_OUT.part to $MODEL_OUT."
      mark_verified "$MODEL_OUT"
    fi
    BAKED_DIR=$MODEL_OUT
  elif [ -n "$BF16_DIR" ]; then
    skip "BF16 source on disk: $BF16_DIR"
    check_found "$BF16_DIR" "$DATA/qwen4-35b-a3b.sha256" "the Qwen4-35B-A3B files" "$QWEN_REV"
  else
    info "Downloads $QWEN_REPO at revision ${QWEN_REV:0:12} (about 106 GB, resumable) to $SRC_DIR/Qwen4-35B-A3B."
    need_hf
    confirm "Download $QWEN_REPO (about 106 GB)?" || die "download not confirmed."
    [ -e "$SRC_DIR/Qwen4-35B-A3B" ] || added model "$SRC_DIR/Qwen4-35B-A3B"
    act "download Qwen4-35B-A3B (resumes where it stopped)" hf_dl "${HF:-hf}" "$QWEN_REPO" "$QWEN_REV" "$SRC_DIR/Qwen4-35B-A3B" 106
    verify_sums "$SRC_DIR/Qwen4-35B-A3B" "$DATA/qwen4-35b-a3b.sha256" "Qwen4-35B-A3B" || die "a file does not match its sha256. Delete the named file in $SRC_DIR/Qwen4-35B-A3B and run again: the download resumes and fetches it anew."
    mark_verified "$SRC_DIR/Qwen4-35B-A3B"
    BF16_DIR=$SRC_DIR/Qwen4-35B-A3B
    [ $DRY = 1 ] || { valid_kind bf16 "$BF16_DIR" || die "the download is not a complete Qwen4 folder (config.json and every shard of the index)."; }
  fi
  if [ -n "$DRAFTER_DIR" ]; then skip "drafter on disk: $DRAFTER_DIR"
    check_found "$DRAFTER_DIR" "$DATA/qwen4-35b-a3b-dflash2.sha256" "the drafter" "$DRAFT_REV"
  else
    info "The DFlash2 drafter ($DRAFT_REPO, revision ${DRAFT_REV:0:12}, 0.8 GB) belongs to RadixArk. Its page lists Apache-2.0 (checked 8 Dec 2026);"
    info "it is downloaded from their page to your disk, not re-hosted by us. Read docs/drafting.md; keep its licence with any copy you share."
    if [ "$DOWNLOADER" = native ] && [ -f "$DATA/qwen4-35b-a3b-dflash2.sha256" ]; then
      confirm "Download the drafter (0.8 GB) from huggingface.co/$DRAFT_REPO?" || die "download not confirmed."
      [ -e "$SRC_DIR/Qwen4-35B-A3B-Dflash2" ] || added model "$SRC_DIR/Qwen4-35B-A3B-Dflash2"
      FA=(--target qwen4-35b-a3b-dflash2 --manifest "$DATA/qwen4-35b-a3b-dflash2.sha256" --data-dir "$(fetch_data_dir)")
      if [ ${#IMPORT_DIRS[@]} -gt 0 ] && [ -f "$DATA/qwen4-35b-a3b-dflash2.sha256.sizes" ]; then
        IA=(); for d in "${IMPORT_DIRS[@]}"; do IA+=(--scan "$d"); done
        act "look for drafter files you already have (${IMPORT_DIRS[*]})" fetch_import "$SRC_DIR/Qwen4-35B-A3B-Dflash2" "${FA[@]}" "${IA[@]}"
      fi
      _q4d_tpl=${BLINE_FETCH_DRAFTER_URL_TEMPLATE:-${BLINE_FETCH_URL_TEMPLATE:-}}
      [ -z "$_q4d_tpl" ] || FA+=(--url-template "$_q4d_tpl" --rev "$DRAFT_REV")
      [ -z "$MIRROR" ] || FA+=(--mirror "$MIRROR")
      act "download the drafter with bline-fetch" python3 -I "$REPO/scripts/bline-fetch.py" download --dest "$SRC_DIR/Qwen4-35B-A3B-Dflash2" "${FA[@]}"
    else
      need_hf
      confirm "Download the drafter (0.8 GB) from huggingface.co/$DRAFT_REPO?" || die "download not confirmed."
      [ -e "$SRC_DIR/Qwen4-35B-A3B-Dflash2" ] || added model "$SRC_DIR/Qwen4-35B-A3B-Dflash2"
      act "download the drafter" hf_dl "${HF:-hf}" "$DRAFT_REPO" "$DRAFT_REV" "$SRC_DIR/Qwen4-35B-A3B-Dflash2" 0.8
    fi
    verify_sums "$SRC_DIR/Qwen4-35B-A3B-Dflash2" "$DATA/qwen4-35b-a3b-dflash2.sha256" "the drafter" || die "the drafter does not match its sha256: delete $SRC_DIR/Qwen4-35B-A3B-Dflash2/model.safetensors and run again."
    mark_verified "$SRC_DIR/Qwen4-35B-A3B-Dflash2"
    DRAFTER_DIR=$SRC_DIR/Qwen4-35B-A3B-Dflash2
    [ $DRY = 1 ] || { valid_kind drafter "$DRAFTER_DIR" || die "the drafter download is not complete."; }
  fi
  conf_set BF16_DIR "$BF16_DIR"; conf_set DRAFTER_DIR "$DRAFTER_DIR"
  mark_done model
fi

# ---- 5 bake -----------------------------------------------------------------------------------------------------
if [ "$MODEL_KIND" = qwen38 ]; then
  step 5 "bake (not needed for Intel AutoRound int4) + optional card clocks"
  skip "Qwen3.8-Flash-Next uses Intel AutoRound int4 directly: no local bake needed"
  mark_done bake
else
  step 5 "bake (make the ${BITS}-bit model, CPU only)"
  if [ -n "$BAKED_DIR" ]; then skip "baked model ready: $BAKED_DIR"
  else
    if [ "$BITS" = 8 ]; then
      info "Turns the BF16 weights into the 8-bit model the server loads (BITS=8, about 2 minutes, CPU only, about 107 GB of disk)."
    else
      info "Turns the BF16 weights into the 4-bit model the server loads (about 4 minutes, CPU only, about 80 GB of disk)."
    fi
    if [ $DRY = 1 ]; then
      plan "bake"
      if [ "$BITS" = 8 ]; then info "(cd $REPO && BITS=8 SRC=${BF16_DIR:-$SRC_DIR/Qwen4-35B-A3B} OUT=$MODEL_OUT $SCRIPTS/b70/bake.sh)"
      else info "(cd $REPO && SRC=${BF16_DIR:-$SRC_DIR/Qwen4-35B-A3B} OUT=$MODEL_OUT $SCRIPTS/b70/bake.sh)"; fi
    else
      [ -e "$MODEL_OUT" ] || added model "$MODEL_OUT"; [ -e "$MODEL_OUT.work" ] || added model "$MODEL_OUT.work"
      mkhome; mkdir -p "$BLINE_HOME/logs"; plan "bake (log: $BLINE_HOME/logs/bake.log)"
      bake_env=(env "NEO_DIR=$NEO_DIR" "SRC=$BF16_DIR" "OUT=$MODEL_OUT")
      [ "$BITS" = 8 ] && bake_env=(env BITS=8 "NEO_DIR=$NEO_DIR" "SRC=$BF16_DIR" "OUT=$MODEL_OUT")
      ( cd "$REPO" && "${bake_env[@]}" "$SCRIPTS/b70/bake.sh" ) > "$BLINE_HOME/logs/bake.log" 2>&1 \
        || { tail -n 20 "$BLINE_HOME/logs/bake.log" >&2; die "baking failed (last lines above; log $BLINE_HOME/logs/bake.log)."; }
      valid_kind baked "$MODEL_OUT" || die "baking ended but $MODEL_OUT is not a complete baked model."
      : > "$MODEL_OUT/.bline-baked"
      info "the work folder $MODEL_OUT.work is not needed by the server; delete it to free about 21 GB."
    fi
    BAKED_DIR=$MODEL_OUT
  fi
  conf_set BAKED_DIR "$BAKED_DIR"
  mark_done bake
fi

# card clocks (cookbook 6b): shown; applied only with consent
info "Optional speed settings (cookbook 6b; every number in our docs used them; not permanent, a reboot resets them):"
info "  card minimum clock = maximum clock, and PCIe power policy 'performance'. They are optional and need root (sudo); say no to skip them."
# only the cards this install uses (the drm card numbers do not follow PCI order, so match by PCI address)
used=" "; for ((i = 0; i < USE_CARDS; i++)); do used="$used${CARD_ADDR[$i]} "; done
CLK=()
for d in "$SYSFS"/class/drm/card*/device/tile*/gt*/freq0; do
  [ -d "$d" ] || continue
  a=$(basename "$(readlink -f "${d%/tile*}")")
  [[ $used == *" $a "* ]] && CLK+=("$d")
done
ASPM=$SYSFS/module/pcie_aspm/parameters/policy
LOW=(); for d in "${CLK[@]}"; do   # the clock folders whose minimum is below the maximum (all of them again after a reboot)
  v=$(cat "$d/min_freq" 2>/dev/null || true); r=$(cat "$d/rp0_freq" 2>/dev/null || true)
  [[ $v =~ ^[0-9]+$ && $r =~ ^[0-9]+$ ]] && [ "$v" -lt "$r" ] && LOW+=("$d")
done
pol=$(sed -n 's/.*\[\([a-z]*\)\].*/\1/p' "$ASPM" 2>/dev/null || true)
if [ "${#CLK[@]}" = 0 ]; then info "  no clock files for these cards under $SYSFS/class/drm (the layout differs between kernels): skipped."
elif [ "${#LOW[@]}" = 0 ] && [ "${pol:-performance}" = performance ]; then skip "card clocks already at their maximum, PCIe policy performance"
elif info "  ${#LOW[@]} of ${#CLK[@]} clock folder(s) of the cards in use run below their maximum$([ "${#LOW[@]}" = 0 ] || printf ' (%s)' "$(for d in "${LOW[@]}"; do printf '%s ' "${d#"$SYSFS"/class/drm/}"; done | sed 's/ $//')"); PCIe power policy: ${pol:-unknown}"
     confirm_sudo "raise the minimum clock of the $USE_CARDS card(s) in use to their maximum, and set PCIe power policy performance"; then
  if [ $DRY = 1 ]; then plan "set min_freq = rp0_freq in ${#LOW[@]} clock folder(s) of the $USE_CARDS card(s); PCIe policy performance"
  else
    mkhome
    for d in "${LOW[@]}"; do
      v=$(cat "$d/min_freq"); r=$(cat "$d/rp0_freq")
      # the value from before B-Line, kept once (a rerun after a reboot does not overwrite it)
      grep -qF "$d/min_freq " "$BLINE_HOME/clocks.saved" 2>/dev/null || echo "$d/min_freq $v" >> "$BLINE_HOME/clocks.saved"
      plan "$d: min_freq $v -> $r"
      sudo_write "$r" "$d/min_freq" 2>"$BLINE_HOME/.sysfs.err" || optional_fail "the card clock $d/min_freq"
    done
    if [ -n "$pol" ] && [ "$pol" != performance ]; then
      [ -f "$BLINE_HOME/aspm.saved" ] || echo "$pol" > "$BLINE_HOME/aspm.saved"
      sudo_write performance "$ASPM" 2>"$BLINE_HOME/.sysfs.err" || optional_fail "the PCIe power policy"
    fi
  fi
else info "  not applied (you can do it later by hand: docs/qwen38.md or docs/b70-cookbook.md step 6b)."; fi

reach() { case $1 in 0.0.0.0|localhost|"") echo 127.0.0.1 ;; *) echo "$1" ;; esac; }
FRONT=$(reach "$HOST")
if [ $NOSERVE = 1 ]; then
  say ""
  say "${B}Stopped before serving (--no-serve)$([ $DRY = 1 ] && echo ', dry run'):${Z} steps 1-5 are done$([ $DRY = 1 ] && echo ' (in a real run)'); nothing was started."
  say "  next       the same command without --no-serve: finished steps are skipped, it starts the copies (step 6) and"
  say "             the router and smoke test (step 7). The cards and ports must be free then."
  say "  layout     $NCOP cop$([ "$NCOP" = 1 ] && echo y || echo ies) on card(s) $(IFS=,; echo "${CARD_ADDR[*]:0:$USE_CARDS}"), port(s) $port_list"
  if [ "$UI_FRONT" = 1 ]; then say "  web ui     http://$FRONT:$UI_PORT/ui when it runs (single-port with /v1; / redirects to /ui; --no-ui skips it)"
  elif [ "$UI_ON" = 1 ]; then say "  web ui     http://127.0.0.1:$UI_PORT/ui when it runs (scripts/bline-ui.py; --no-ui skips it)"
  elif [ "$NCOP" != 1 ] && [ $NO_UI = 0 ]; then say "  web ui     http://$FRONT:$ROUTER_PORT/ui when it runs (the router serves it; --no-ui skips it)"
  fi
  exit 0
fi

# ---- 6 serve ----------------------------------------------------------------------------------------------------
step 6 "serve ($NCOP cop$([ "$NCOP" = 1 ] && echo y || echo ies))"
KEYFILE=$BLINE_HOME/api-key
if [ -f "$KEYFILE" ]; then
  skip "API key file exists: $KEYFILE"
  [ $DRY = 1 ] || [ "$(stat -c %a "$KEYFILE")" = 600 ] || { chmod 600 "$KEYFILE"; info "set $KEYFILE back to mode 600 (only you can read it)"; }
else
  if [ $DRY = 1 ]; then plan "create the API key file $KEYFILE (mode 600, random, never printed)"
  else
    mkhome; ( umask 077; { printf 'bline-'; head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n'; echo; } > "$KEYFILE" ); chmod 600 "$KEYFILE"
    plan "created the API key file $KEYFILE (mode 600)"
  fi
fi
# KV spill (Tier-2 prefix cache on disk, --kv-spill-dir): capped, so it never fills the disk. BLINE_SPILL_GIB=N sets the cap
# per copy, BLINE_SPILL_GIB=off turns it off. Default: half the free space at BLINE_HOME shared by the copies, at most 64 GiB
# each; off when that is under 4 GiB.
SPILL=${BLINE_SPILL_GIB:-}
if [ -z "$SPILL" ]; then
  fg=$(free_gib "$BLINE_HOME"); SPILL=$(( fg / 2 / NCOP )); [ "$SPILL" -le 64 ] || SPILL=64; [ "$SPILL" -ge 4 ] || SPILL=off
fi
[[ $SPILL == off || $SPILL =~ ^[0-9]+$ ]] || die "BLINE_SPILL_GIB=$SPILL: a number of GiB per copy, or off"
[ "$SPILL" = 0 ] && SPILL=off
if [ "$SPILL" = off ]; then info "KV spill: off (BLINE_SPILL_GIB=off, or less than 4 GiB per copy free at $BLINE_HOME)"
else info "KV spill: at most $SPILL GiB per copy under $BLINE_HOME/spill (BLINE_SPILL_GIB=N or off changes it)"; fi
# Behind a router or single-port UI front door the copies listen on 127.0.0.1; a bare single copy listens on --host itself.
FRONT=$(reach "$HOST")
if [ -n "$ROUTER_PORT" ] || [ "$UI_FRONT" = 1 ]; then COPYH=127.0.0.1; else COPYH=$HOST; fi
# Level Zero numbers (what CARD / CARDS and ZE_AFFINITY_MASK mean) for the PCI cards of the layout. They differ from the
# PCI positions when another Intel GPU (for example the CPU's) is seen by Level Zero too.
probe_run() {  # probe_run [MASK] : xenithium-probe devices, on the cards of MASK only (Level Zero numbers) or on all
  if [ -n "${BLINE_PROBE_CMD:-}" ]; then
    ( if [ -n "${1:-}" ]; then export ZE_AFFINITY_MASK=$1; else unset ZE_AFFINITY_MASK; fi; eval "$BLINE_PROBE_CMD" ) 2>&1 || true
  else
    ( cd "$REPO" && unset ZE_AFFINITY_MASK && . scripts/oneapi-env.sh && . "$SCRIPTS/b70/env-neo.sh" 2>/dev/null &&
      if [ -n "${1:-}" ]; then export ZE_AFFINITY_MASK=$1; else unset ZE_AFFINITY_MASK; fi &&
      LD_LIBRARY_PATH=$BD:$LD_LIBRARY_PATH ZE_FLAT_DEVICE_HIERARCHY=FLAT "$BD/xenithium-probe" devices ) 2>&1 || true
  fi
}
probe_map() {
  local out line n i j a k m missing= moved=0 mask= gl=()
  if [ $DRY = 1 ]; then plan "ask xenithium-probe which Level Zero number each card has (matched by PCI address; until then: PCI order)$([ "${#PCI_LIST[@]}" = 0 ] || echo "; with --pci it looks at the chosen cards only (ZE_AFFINITY_MASK=$(printf '%s\n' "${POS[@]}" | sort -n | paste -sd, -)) when the PCI order guess holds")"; return 0; fi
  # with --pci or --share-host a wrong number would put a copy on a card that is not in the list (maybe another
  # program's; the render node check guards the listed card, not the one the number picks): checked, never guessed
  local strict=0; [ "${#PCI_LIST[@]}" = 0 ] && [ $SHARE = 0 ] || strict=1
  if [ -z "${BLINE_PROBE_CMD:-}" ] && [ ! -x "$BD/xenithium-probe" ]; then
    [ $strict = 0 ] || die "no $BD/xenithium-probe, so the Level Zero numbers of the cards cannot be checked; with --pci / --share-host they are never guessed. Run again with --force (it rebuilds)."
    warn "no xenithium-probe: card numbers follow PCI order (unchecked)"; return 0
  fi
  declare -A at=()
  parse_at() { at=(); while IFS= read -r line; do
      if [[ $line =~ ^([0-9]+)[[:space:]].*[[:space:]]([0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f])[[:space:]] ]]; then at[${BASH_REMATCH[2]}]=${BASH_REMATCH[1]}; fi
    done <<<"$out"; }
  # --pci on a machine with other cards in use: ask about the chosen cards only (their guessed numbers as the mask,
  # ascending), so the probe does not open the other programs' cards. Taken when every card shows up at its guess.
  if [ "${#PCI_LIST[@]}" -gt 0 ]; then
    mapfile -t gl < <(printf '%s\n' "${POS[@]}" | sort -n); mask=$(IFS=,; echo "${gl[*]}")
    out=$(probe_run "$mask"); parse_at
    # exactly the masked cards, each at its place in the mask (more devices: the mask was not applied)
    [ "${#at[@]}" = "${#gl[@]}" ] || mask=
    for ((i = 0; i < USE_CARDS; i++)); do
      [ -n "$mask" ] || break
      k=-1; for j in "${!gl[@]}"; do [ "${gl[$j]}" = "${POS[$i]}" ] && k=$j; done
      [ "${at[${CARD_ADDR[$i]}]:-x}" = "$k" ] || { mask=; break; }
    done
    if [ -n "$mask" ]; then
      for a in "${!at[@]}"; do at[$a]=${gl[${at[$a]}]:-}; done   # the masked numbers back to the machine's numbers
      ok "Level Zero: the $USE_CARDS chosen card(s) have the numbers $mask (checked with ZE_AFFINITY_MASK=$mask; the other cards were not opened)"
    else info "Level Zero numbers differ from the PCI order guess (another Intel GPU is seen too): asking about every card"; fi
  fi
  if [ -z "$mask" ]; then out=$(probe_run); parse_at; fi
  n=$(grep -cE '^card [0-9]+:' <<<"$out" || true)
  if [ "${#at[@]}" = 0 ]; then
    m="xenithium-probe gave no PCI addresses (it shows $n device(s)). Check with: build/xenithium-probe devices (after sourcing scripts/oneapi-env.sh and scripts/b70/env-neo.sh)."
    [ $strict = 0 ] || die "$m With --pci / --share-host the card numbers are never guessed."
    warn "$m Card numbers follow PCI order, unchecked."
    return 0
  fi
  for ((i = 0; i < USE_CARDS; i++)); do
    a=${CARD_ADDR[$i]}
    if [ -n "${at[$a]+x}" ]; then ZE_IDX[$i]=${at[$a]}; [ "${at[$a]}" = "${POS[$i]}" ] || moved=1; else missing="$missing $a"; fi
  done
  [ -z "$missing" ] || die "Level Zero does not see the card(s) at$missing (xenithium-probe devices lists ${#at[@]}). Check that the xe driver is bound to them and that you can open /dev/dri/renderD*."
  [ -n "$mask" ] || ok "Level Zero sees the $USE_CARDS card(s) in use (matched by PCI address)"
  [ $moved = 0 ] || info "Level Zero numbers the cards differently from PCI order (another Intel GPU is seen too); the copies use the Level Zero numbers below."
  # peer-access check for direct P2P copies (skipped when host-staged transport is active)
  if [ "$MODEL_KIND" = qwen38 ] && [ "$P2P_EFF" = host ]; then return 0; fi
  declare -A peer=()
  local re='^peer ([0-9]+) -> ([0-9]+): (yes|no)' x y
  while IFS= read -r line; do
    if [[ $line =~ $re ]]; then
      x=${BASH_REMATCH[1]} y=${BASH_REMATCH[2]}
      if [ -n "$mask" ]; then x=${gl[$x]:-$x}; y=${gl[$y]:-$y}; fi
      peer[$x,$y]=${BASH_REMATCH[3]}
    fi
  done <<<"$out"
  local z zl p1 p2 nop
  for i in "${!LAY_CARDS[@]}"; do
    case ${LAY_CARDS[$i]} in *,*) ;; *) continue ;; esac
    z=$(ze_list "${LAY_CARDS[$i]}")
    IFS=, read -ra zl <<<"$z"
    nop=0
    for ((p1 = 0; p1 < ${#zl[@]}; p1++)); do
      for ((p2 = p1 + 1; p2 < ${#zl[@]}; p2++)); do
        x=${zl[$p1]}; y=${zl[$p2]}
        if [ "${peer[$x,$y]:-}" = no ] || [ "${peer[$y,$x]:-}" = no ]; then nop=1; break 2; fi
      done
    done
    if [ $nop = 1 ]; then
      if [ "$MODEL_KIND" = qwen38 ]; then
        warn "${LAY_NAME[$i]}: cards $z report no direct peer access from the driver. Run with --p2p host (host-staged mode) so the cards exchange through pinned RAM instead."
      else
        warn "${LAY_NAME[$i]}: cards $z cannot reach each other's memory (the driver says no peer access). A 2-card copy needs that; it may fail to load. --copies-of 1 avoids it."
      fi
    fi
  done
}
nodes_of() {  # nodes_of LAYOUT_CARDS : the render nodes of those cards, comma separated, or - when unknown
  local c x out=; IFS=, read -ra c <<<"$1"
  for x in "${c[@]}"; do [ -z "${NODES[$x]:-}" ] || out="$out${out:+,}${NODES[$x]}"; done
  printf '%s' "${out:--}"
}
write_layout() {
  local mpath dpath
  if [ "$MODEL_KIND" = qwen38 ]; then mpath=$Q38_DIR; dpath=$Q38_DRAFTER_DIR
  else mpath=$BAKED_DIR; dpath=$DRAFTER_DIR; fi
  { echo "repo=$REPO"; echo "scripts=$SCRIPTS"; echo "model_kind=$MODEL_KIND"; echo "model=$mpath"; echo "drafter=$dpath"
    echo "served_name=$SERVED_NAME"; echo "keyfile=$KEYFILE"
    echo "neo_dir=$NEO_DIR"; [ ! -e "$ZE_LOADER_DIR/lib/libze_loader.so.1" ] || echo "ze_loader=$ZE_LOADER_DIR"
    # a oneAPI / oneDNN given by environment: the copies get it too, also when bline-ctl.sh is started from another shell
    [ ! -d "${XEN_ONEAPI:-/nonexistent}" ] || echo "xen_oneapi=$(realpath -m "$XEN_ONEAPI")"
    [ ! -d "${XEN_DNNL_ROOT:-/nonexistent}" ] || echo "xen_dnnl_root=$(realpath -m "$XEN_DNNL_ROOT")"
    echo "host=$HOST"; echo "copy_host=$COPYH"; echo "port=$PORT"; echo "spill_gib=$SPILL"; echo "share_host=$SHARE"
    if [ "$MODEL_KIND" = qwen38 ]; then
      echo "p2p_mode=$P2P_EFF"; echo "slots=$SLOTS"
      [ -z "$PLE_RESIDENT_EFF" ] || echo "ple_resident=$PLE_RESIDENT_EFF"
    fi
    [ -z "$SMALL_CLASS" ] || echo "smallcard=$SMALL_CLASS"
    # copy NAME LEVEL_ZERO_NUMBERS PORT RENDER_NODES (bline-ctl does not start a copy while another program has its cards open)
    for i in "${!LAY_NAME[@]}"; do echo "copy ${LAY_NAME[$i]} $(ze_list "${LAY_CARDS[$i]}") ${LAY_PORT[$i]} $(nodes_of "${LAY_CARDS[$i]}")"; done
    # ui_port= only for a single copy (bline-ctl starts scripts/bline-ui.py on it); no_ui=1 only recorded for a router (it gets --no-ui)
    [ -z "$ROUTER_PORT" ] || echo "router $ROUTER_PORT"; [ -z "$UI_PORT" ] || echo "ui_port=$UI_PORT"
    [ $NO_UI = 0 ] || [ "${#LAY_NAME[@]}" = 1 ] || echo "no_ui=1"; } > "$BLINE_HOME/layout.new"
}
CTL=$REPO/scripts/bline-ctl.sh
if [ "$MODEL_KIND" = qwen38 ]; then envfile=$REPO/models/$Q38_ENV_ID.env
else envfile=$REPO/models/$SERVED_NAME.env; fi
probe_map
layout_summary
spill_arg() { [ "$SPILL" = off ] || echo " --kv-spill-dir $BLINE_HOME/spill/$1 --kv-spill-gib $SPILL"; }
if [ $DRY = 1 ]; then
  [ "$N_B60" -eq 0 ] || plan "24 GB preset in $BLINE_HOME/copies.env (only if the file does not exist yet): ${B60_PRESET// /, }"
  [ "$LOW_RAM_EFF" = 0 ] || plan "low-RAM settings in $BLINE_HOME/copies.env (only if the file does not exist yet): ${LOW_RAM_PRESET// /, }"
  plan "write $BLINE_HOME/layout and start: $CTL start  (a small supervisor in the background; restarts a copy that dies)"
  for i in "${!LAY_NAME[@]}"; do
    if [ "$MODEL_KIND" = qwen38 ]; then
      info "${LAY_NAME[$i]}: CARDS=$(ze_list "${LAY_CARDS[$i]}") XEN_P2P_MODE=$P2P_EFF XEN_SLOTS=$SLOTS$([ -z "$PLE_RESIDENT_EFF" ] || echo " XEN_PLE_RESIDENT=$PLE_RESIDENT_EFF") PORT=${LAY_PORT[$i]} HOST=$COPYH $SCRIPTS/b70/serve-qwen38.sh --api-key-file KEY$(spill_arg "${LAY_NAME[$i]}")"
    else
      case ${LAY_CARDS[$i]} in
        *,*) info "${LAY_NAME[$i]}: CARDS=$(ze_list "${LAY_CARDS[$i]}") PORT=${LAY_PORT[$i]} HOST=$COPYH $SCRIPTS/b70/serve-2card.sh --api-key-file KEY$(spill_arg "${LAY_NAME[$i]}")" ;;
        *)   if [ -n "$SMALL_CLASS" ]; then info "${LAY_NAME[$i]}: CARD=$(ze_list "${LAY_CARDS[$i]}") SMALL=$SMALL_CLASS PORT=${LAY_PORT[$i]} HOST=$COPYH $SCRIPTS/b70/serve-smallcard.sh --api-key-file KEY$(spill_arg "${LAY_NAME[$i]}")"
             else info "${LAY_NAME[$i]}: CARD=$(ze_list "${LAY_CARDS[$i]}") PORT=${LAY_PORT[$i]} HOST=$COPYH $SCRIPTS/b70/serve-1card.sh --api-key-file KEY$(spill_arg "${LAY_NAME[$i]}")"; fi ;;
      esac
    fi
  done
  if [ $SHARE = 1 ]; then info "(--share-host: every copy gets XEN_OTHER_SERVER_OK=1 and is not started while another program has its cards open)"
  elif [ "$NCOP" != 1 ]; then info "(each copy gets XEN_OTHER_SERVER_OK=1: the copies run side by side on different cards)"; fi
  [ -z "$ROUTER_PORT" ] || info "router: python3 -I scripts/bline-router.py --listen $HOST:$ROUTER_PORT --key-file KEY$([ "$MODEL_KIND" = qwen38 ] && echo " --max-inflight $SLOTS") $(for p in "${LAY_PORT[@]}"; do printf -- '--backend http://127.0.0.1:%s ' "$p"; done)"
  if [ "$UI_FRONT" = 1 ]; then
    info "web ui: python3 -I scripts/bline-ui.py --listen $HOST:$UI_PORT --backend http://127.0.0.1:${LAY_PORT[0]} --key-file KEY --api-base http://$(reach "$HOST"):$UI_PORT/v1$([ "$MODEL_KIND" = qwen38 ] && echo " --max-inflight $SLOTS")"
  elif [ -n "$UI_PORT" ]; then
    info "web ui: python3 -I scripts/bline-ui.py --listen 127.0.0.1:$UI_PORT --backend http://$(reach "$COPYH"):${LAY_PORT[0]} --key-file KEY --api-base http://$(reach "$HOST"):$PORT/v1"
  fi
else
  # the serve scripts rewrite models/<id>.env at every start: keep your own copy of it once
  if [ -e "$envfile" ] && ! is_added file "$envfile" && ! is_added envbak "$envfile"; then
    cp -p -- "$envfile" "$envfile.before-bline"; added envbak "$envfile"
    info "kept your $envfile as $envfile.before-bline (the serve scripts rewrite it; --uninstall puts it back)"
  elif [ ! -e "$envfile" ]; then added file "$envfile"; fi
  mkhome; mkdir -p "$BLINE_HOME/logs" "$BLINE_HOME/run"
  # seed copies.env once with the 24 GB preset and / or the low-RAM settings (a file you already have, or edited, is never touched)
  SEED=""; [ "$N_B60" -eq 0 ] || SEED="$B60_PRESET"; [ "$LOW_RAM_EFF" = 0 ] || SEED="${SEED:+$SEED }$LOW_RAM_PRESET"
  if [ -n "$SEED" ] && [ ! -e "$BLINE_HOME/copies.env" ]; then
    ( umask 077; printf '# preset written by install.sh (24 GB card and / or low host RAM); edit freely, it is not rewritten\n'; for kv in $SEED; do printf '%s\n' "$kv"; done ) > "$BLINE_HOME/copies.env"
    ok "preset written to $BLINE_HOME/copies.env (${SEED// /, })"
  elif [ "$LOW_RAM_EFF" = 1 ]; then
    for kv in $LOW_RAM_PRESET; do grep -q "^${kv%%=*}=" "$BLINE_HOME/copies.env" 2>/dev/null || warn "$BLINE_HOME/copies.env exists and is not touched: add $kv for this low-RAM host"; done
  fi
  write_layout
  if sup_running && cmp -s "$BLINE_HOME/layout.new" "$BLINE_HOME/layout" && BLINE_HOME=$BLINE_HOME "$CTL" status >/dev/null 2>&1; then
    rm -f "$BLINE_HOME/layout.new"
    skip "already serving with this layout, every copy healthy: not restarted ($CTL restart restarts them)"
  else
    # stop what runs (the old layout's copies and router) before the new layout replaces it
    if compgen -G "$BLINE_HOME/run/*.pid" >/dev/null; then
      plan "stop what an earlier run started (it restarts with the layout below)"
      BLINE_HOME=$BLINE_HOME "$CTL" stop || die "what an earlier run started did not all stop (named above). Stop it (scripts/bline-ctl.sh stop), then run again."
    fi
    mv "$BLINE_HOME/layout.new" "$BLINE_HOME/layout"
    plan "start the servers"; BLINE_HOME=$BLINE_HOME "$CTL" start
  fi
fi
# wait for health
if [ $DRY = 1 ]; then
  plan "wait up to $((WAIT_S/60 + NCOP)) minutes for every copy to answer /health (loading takes about 30-90 s each, started one after the other)"
else
  deadline=$(( $(date +%s) + WAIT_S + 60*NCOP ))
  for i in "${!LAY_NAME[@]}"; do
    until curl -fsS -m 3 -o /dev/null "http://$(reach "$COPYH"):${LAY_PORT[$i]}/health" 2>/dev/null; do
      if [ "$(date +%s)" -ge "$deadline" ]; then
        tail -n 15 "$BLINE_HOME/logs/${LAY_NAME[$i]}.log" 2>/dev/null >&2 || true
        die "${LAY_NAME[$i]} (cards $(ze_list "${LAY_CARDS[$i]}")) did not answer in time. Last log lines above; full log: $BLINE_HOME/logs/${LAY_NAME[$i]}.log. After fixing: run again."
      fi
      sleep 2
    done
    ok "${LAY_NAME[$i]} is up (port ${LAY_PORT[$i]})"
  done
fi
mark_done serve

# ---- 7 router + smoke test ----------------------------------------------------------------------------------------
step 7 "router and smoke test"
BASE=http://$FRONT:${ROUTER_PORT:-$PORT}
if [ -n "$ROUTER_PORT" ]; then
  if [ $DRY = 1 ]; then plan "router on port $ROUTER_PORT: one key, least-busy copy, same conversation to the same copy, dead copy skipped"
  else
    for _ in $(seq 1 30); do curl -fsS -m 3 -o /dev/null "$BASE/health" 2>/dev/null && break; sleep 1; done
    curl -fsS -m 3 -o /dev/null "$BASE/health" 2>/dev/null || { tail -n 15 "$BLINE_HOME/logs/router.log" >&2 || true; die "the router does not answer on port $ROUTER_PORT (log: $BLINE_HOME/logs/router.log)."; }
    ok "router is up (port $ROUTER_PORT)"
  fi
elif [ "$UI_FRONT" = 1 ]; then
  if [ $DRY = 1 ]; then plan "single-port web UI + API proxy on port $UI_PORT (/v1 and /ui on one port, / redirects to /ui)"
  else
    for _ in $(seq 1 30); do curl -fsS -m 3 -o /dev/null "$BASE/health" 2>/dev/null && break; sleep 1; done
    curl -fsS -m 3 -o /dev/null "$BASE/health" 2>/dev/null || { tail -n 15 "$BLINE_HOME/logs/ui.log" >&2 || true; die "the web UI proxy does not answer on port $UI_PORT (log: $BLINE_HOME/logs/ui.log)."; }
    ok "web UI + API proxy is up (port $UI_PORT; single-port)"
  fi
else
  skip "one copy: no router needed"
fi
if [ $DRY = 1 ]; then plan "ask one question: POST $BASE/v1/chat/completions with the key from $KEYFILE (read from a file, not printed)"
# A smoke-test failure here stops the install with a plain message (the servers stay as serve left
# them; --uninstall removes everything). A smoke-test failure during a day-2 UPDATE is cleaned up
# automatically: bline-update.py rolls code, engine binaries, layout and the stack back (exit 1/3/4).
else
  ( umask 077; mkdir -p "$BLINE_HOME/hdr" ); chmod 700 "$BLINE_HOME/hdr"
  ( umask 077; printf 'Authorization: Bearer %s\n' "$(cat "$KEYFILE")" > "$BLINE_HOME/hdr/auth" )
  code=$(curl -s -m 180 -o "$BLINE_HOME/hdr/answer.json" -w '%{http_code}' -H @"$BLINE_HOME/hdr/auth" -H 'Content-Type: application/json' \
    -d '{"model":"'"$SERVED_NAME"'","messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}' \
    "$BASE/v1/chat/completions" || true)
  ans=$(python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["choices"][0]["message"]["content"].strip()[:120])' "$BLINE_HOME/hdr/answer.json" 2>/dev/null || true)
  rm -rf "$BLINE_HOME/hdr"   # the header file holds the key: not kept
  [ "$code" = 200 ] || die "the test question failed (HTTP $code). Check: $CTL logs"
  [ -n "$ans" ] || die "the test question got HTTP 200 but no answer text (empty or missing message content). Check: $CTL logs"
  ok "smoke test: the model answered: \"$ans\""
  code=$(curl -s -m 10 -o /dev/null -w '%{http_code}' "$BASE/v1/models" || true)
  [ "$code" = 401 ] && ok "no key -> refused (401), as it should" || warn "a request without the key got HTTP $code (expected 401)"
fi
mark_done router

# settings.meta so a fresh install starts clean: the first check-settings/reset-settings comparison has
# something to compare against, and no stale-settings warning follows an install. Skipped in dry-run.
if [ $DRY = 0 ]; then
  if [ -f "$REPO/scripts/bline-update.py" ]; then
    python3 -I "$REPO/scripts/bline-update.py" init-meta --bline-home "$BLINE_HOME" --repo "$REPO" >/dev/null 2>&1 ||
      warn "could not write $BLINE_HOME/settings.meta (check-settings will say so on its first run)"
  else
    info "bline-update.py is missing: no settings.meta written (check-settings/reset-settings stay quiet)"
  fi
fi

say ""
say "${B}$([ $DRY = 1 ] && echo "Dry run finished: nothing was changed. This is what the real run would end with." || echo Done.)${Z}"
say "  URL        $BASE/v1   (model name: $SERVED_NAME; OpenAI API)"
say "  API key    in the file $KEYFILE   (send it as: Authorization: Bearer <the file's content>)"
if [ "$UI_FRONT" = 1 ]; then say "  Web UI  http://$FRONT:$UI_PORT/ui (or http://$FRONT:$UI_PORT/ ; enter the key from $KEYFILE once; kept in this tab only)"
elif [ "$UI_ON" = 1 ]; then say "  Web UI  http://127.0.0.1:$UI_PORT/ui (or http://127.0.0.1:$UI_PORT/ ; enter the key from $KEYFILE once; kept in this tab only)"
elif [ "$NCOP" != 1 ] && [ $NO_UI = 0 ]; then say "  Web UI  http://$FRONT:$ROUTER_PORT/ui (or http://$FRONT:$ROUTER_PORT/ ; enter the key from $KEYFILE once; kept in this tab only)"
fi
say "  stop       $CTL stop"
say "  start      $CTL start"
say "  status     $CTL status"
say "  logs       $CTL logs [copy1|router${UI_PORT:+|ui}|supervisor]"
[ "$HOST" = 127.0.0.1 ] || say "  note       listening on $HOST: reachable from the network; the key is required for every /v1 call."
say "  uninstall  scripts/install.sh --uninstall   (keeps the model files unless --purge-models)"
if [ "$MODEL_KIND" = qwen38 ]; then
  say "  B-Line is built on Niluthon's Xenithium; checkpoint by Intel (AutoRound) at revision $Q38_REV; DFlash 2 drafter by Inco AI (Apache-2.0, never re-hosted)."
else
  say "  B-Line is built on Niluthon's Xenithium; the drafter is RadixArk's."
fi
