#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#
# build-release.sh - the prebuilt-engine release scripts/install.sh + scripts/bline-engine-fetch.py consume:
# verify the build's 8 artifacts, stage the flat bline-engine/ folder, write the inner manifest.json and
# SHA256SUMS, pack a byte-reproducible .tar.gz, then the sibling .sha256 and .manifest.json. Intel's own
# oneAPI runtime .so files (libsycl*, libdnnl*, libur_*) are never bundled: the host supplies oneAPI 2026.2+
# and scripts/b70/get-neo-26.44.sh supplies compute-runtime 26.44. Run --help for flags and env.
# One run packs one variant: --variant names the tarball (default bmg, the unified B70/B65/B60 build) and
# --pci-ids lists the GPU device ids the manifest targets (default e223,e222,e211). Every tarball left in
# --out-dir is listed in <out-dir>/SHA256SUMS, so running it again for another variant adds to that list.
# Exit: 0 ok, 1 build or verification failure (naming the file), 2 bad args or a dirty tree.
set -euo pipefail
umask 022                              # the packed tree never depends on the caller's umask

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TAG=''
OUT_DIR=dist; URL_BASE=''; BUILD_DIR=build
VARIANT=bmg; PCI_IDS='e223,e222,e211'; PCI_LIST=(); PCI_CSV=; PCI_JSON='[]'
SKIP_BUILD=0; ALLOW_DIRTY=0; SKIP_LDD=0; DRY_RUN=0
GIT_COMMIT=unknown; GIT_DESCRIBE=unknown
TARGET_ARCH=x86_64
PRODUCT=bline-engine
CREDIT="B-Line, built on Niluthon's Xenithium"
NEO_SERIES=26.44                      # the compute-runtime series the tarball name carries
BINARIES=(xenithium-server xenithium-bake xenithium-inspect xenithium-probe xenithium-bench \
          xenithium-render-tokens xenithium-launch)
SHARED=libxenithium_kernels_xl.so
TAG_RE='^v?[0-9]+\.[0-9]+\.[0-9]+([.-][A-Za-z0-9]+)*$'

log() { printf '%s\n' "$*" >&2; }
warn() { printf 'warn: %s\n' "$*" >&2; }
die() { printf 'error: %s\n' "$1" >&2; exit "${2:-1}"; }

usage() {
  cat <<'EOF'
usage: scripts/b70/build-release.sh --tag <TAG> [--out-dir dist] [--url-base URL] [--build-dir build]
                                   [--variant NAME] [--pci-ids CSV]
                                   [--skip-build] [--allow-dirty] [--skip-ldd] [--dry-run]
  --tag <TAG>      release tag, ^v?[0-9]+\.[0-9]+\.[0-9]+([.-][A-Za-z0-9]+)*$ (e.g. v0.2.0-bline.1)
  --out-dir DIR    .tar.gz / .tar.gz.sha256 / .tar.gz.manifest.json destination (default: dist)
  --url-base URL   download base for the manifest's tarball.url (default: GitHub releases page for TAG)
  --build-dir DIR  the cmake build dir holding the artifacts (default: build)
  --variant NAME   the tarball's variant name, and the manifest's target.variant (default: bmg, the unified
                   B70/B65/B60 build; e.g. b60 for an e211-only tarball, or b70-b65)
  --pci-ids CSV    the GPU device ids the manifest targets, comma separated, 3-4 hex digits with an
                   optional 0x (default: e223,e222,e211 = Arc Pro B70, B65 and B60, all Battlemage bmg)
  --skip-build     pack what is already in --build-dir instead of running the build
  --allow-dirty    proceed with a dirty git tree (git_describe then says so)
  --skip-ldd       skip the ldd check (TEST ONLY - never for a published release)
  --dry-run        run every check and print the plan; write nothing
Output: one .tar.gz, its .sha256 and its .manifest.json, plus <out-dir>/SHA256SUMS listing every .tar.gz in
the out dir (sha256sum format). Run it once per variant into the same --out-dir to pack them together.
Exit: 0 ok, 1 build or verification failure, 2 bad args or a dirty tree.
Env: SOURCE_DATE_EPOCH (default HEAD's commit time; no git -> now + a warning), NEO_DIR, ZE_LOADER_DIR and
JOBS (all three passed to the build), BLINE_BUILD_SH (default scripts/b70/build.sh), BLINE_LDD_CMD
(default ldd), BLINE_ICPX_CMD (default icpx).
BLINE_GIT_DESCRIBE overrides the recorded git_describe (a local test build marks itself that way); the dirty-tree
check still runs.
EOF
}

# parse_pci_ids: PCI_IDS -> PCI_LIST (lower case, de-duplicated, order kept), PCI_CSV and PCI_JSON
parse_pci_ids() {
  local p raw=()
  IFS=, read -r -a raw <<<"$PCI_IDS"
  PCI_LIST=()
  for p in "${raw[@]}"; do
    p=${p// /}; p=${p,,}; p=${p#0x}
    [ -n "$p" ] || { usage >&2; die "--pci-ids has an empty entry (got: '$PCI_IDS')" 2; }
    [[ $p =~ ^[0-9a-f]{3,4}$ ]] || { usage >&2
      die "--pci-ids entries must be 3 or 4 hex digits, an optional 0x is allowed (got: '$p' in '$PCI_IDS')" 2; }
    case " ${PCI_LIST[*]} " in *" $p "*) continue ;; esac
    PCI_LIST+=("$p")
  done
  [ "${#PCI_LIST[@]}" -gt 0 ] || { usage >&2; die "--pci-ids needs at least one device id (got: '$PCI_IDS')" 2; }
  PCI_CSV=$(printf '%s,' "${PCI_LIST[@]}"); PCI_CSV=${PCI_CSV%,}
  PCI_JSON=$(printf '%s\n' "${PCI_LIST[@]}" | python3 -c 'import json,sys
ids = [x.strip() for x in sys.stdin if x.strip()]
print(json.dumps(ids))')
}

parse_args() {
  while [ $# -gt 0 ]; do
    case "$1" in
      --tag)         [ $# -ge 2 ] || die "--tag needs a value" 2; TAG=$2; shift 2 ;;
      --out-dir)     [ $# -ge 2 ] || die "--out-dir needs a value" 2; OUT_DIR=$2; shift 2 ;;
      --url-base)    [ $# -ge 2 ] || die "--url-base needs a value" 2; URL_BASE=$2; shift 2 ;;
      --build-dir)   [ $# -ge 2 ] || die "--build-dir needs a value" 2; BUILD_DIR=$2; shift 2 ;;
      --variant)     [ $# -ge 2 ] || die "--variant needs a value" 2; VARIANT=$2; shift 2 ;;
      --pci-ids)     [ $# -ge 2 ] || die "--pci-ids needs a value" 2; PCI_IDS=$2; shift 2 ;;
      --skip-build)  SKIP_BUILD=1; shift ;;
      --allow-dirty) ALLOW_DIRTY=1; shift ;;
      --skip-ldd)    SKIP_LDD=1; shift ;;
      --dry-run)     DRY_RUN=1; shift ;;
      -h|--help)     usage; exit 0 ;;
      *) printf 'error: unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
  done
  [ -z "$URL_BASE" ] || [[ $URL_BASE == https://* ]] || die "--url-base must start with https:// (got: '$URL_BASE')" 2
  [[ $VARIANT =~ ^[A-Za-z0-9][A-Za-z0-9._+-]*$ ]] || { usage >&2
    die "--variant must be a plain name for a file name (got: '$VARIANT')" 2; }
  parse_pci_ids
  [[ $TAG =~ $TAG_RE ]] || { usage >&2; die "--tag is required and must match $TAG_RE (got: '$TAG')" 2; }
}

check_git_clean() {
  if ! git -C "$REPO" rev-parse --verify HEAD >/dev/null 2>&1; then
    warn "not a git checkout: recording git_commit=unknown"
    if [ -n "${BLINE_GIT_DESCRIBE:-}" ]; then GIT_DESCRIBE=$BLINE_GIT_DESCRIBE; fi
    return 0
  fi
  GIT_COMMIT=$(git -C "$REPO" rev-parse HEAD)
  if [ -n "$(git -C "$REPO" status --porcelain)" ]; then
    [ "$ALLOW_DIRTY" = 1 ] || { git -C "$REPO" status --porcelain >&2
      die "dirty working tree: commit or stash first, or pass --allow-dirty" 2; }
    warn "dirty working tree accepted (--allow-dirty)"
  fi
  # BLINE_GIT_DESCRIBE records a build that is not the published tag's own (a local test build, for instance): the
  # tarball's inner manifest.json and the outer manifest then carry the same mark, so a pin made from one matches the other.
  if [ -n "${BLINE_GIT_DESCRIBE:-}" ]; then GIT_DESCRIBE=$BLINE_GIT_DESCRIBE
  else GIT_DESCRIBE=$(git -C "$REPO" describe --tags --always --dirty 2>/dev/null || printf '%s\n' "$GIT_COMMIT"); fi
}

resolve_source_date() {
  if [ -z "${SOURCE_DATE_EPOCH:-}" ]; then
    if git -C "$REPO" rev-parse --verify HEAD >/dev/null 2>&1; then
      SOURCE_DATE_EPOCH=$(git -C "$REPO" log -1 --format=%ct HEAD)
    else
      SOURCE_DATE_EPOCH=$(date -u +%s)
      warn "SOURCE_DATE_EPOCH unset and no git checkout: using now, the pack will NOT be reproducible"
    fi
  fi
  [[ $SOURCE_DATE_EPOCH =~ ^[0-9]+$ ]] || \
    die "SOURCE_DATE_EPOCH must be a non-negative integer (got: '$SOURCE_DATE_EPOCH')" 2
  BUILT_UTC=$(date -u -d "@$SOURCE_DATE_EPOCH" +%Y-%m-%dT%H:%M:%SZ)
  export SOURCE_DATE_EPOCH BUILT_UTC
}

version_of() { # <cmd...> -> first dotted number of its first output line, else unknown
  local v; v=$( { "$@" 2>&1 || true; } | head -1 | grep -oE '[0-9]+(\.[0-9]+)+' | head -1) || true
  printf '%s' "${v:-unknown}"
}

detect_toolchain() { # best-effort probes: --skip-build on a test host must still work
  local icpx=${BLINE_ICPX_CMD:-icpx} ocloc
  if command -v "$icpx" >/dev/null 2>&1; then ICPX_VERSION=$(version_of "$icpx" --version)
  else ICPX_VERSION=unknown; warn "$icpx not found: recording icpx_version=unknown"; fi
  ocloc=${NEO_DIR:-$HOME/neo-26.44.40734.8}/root/usr/bin/ocloc-26.44.1
  if [ -x "$ocloc" ]; then OCLOC_VERSION=$(version_of "$ocloc" --version)
  elif command -v ocloc >/dev/null 2>&1; then OCLOC_VERSION=$(version_of ocloc --version)
  else OCLOC_VERSION=unknown; warn "ocloc not found (set NEO_DIR): recording ocloc_version=unknown"; fi
  ZE_LOADER_BUILT=$(printf '%s\n' "${ZE_LOADER_DIR:-$HOME/ze-loader-1.34.0}" \
    | grep -oE '[0-9]+(\.[0-9]+)+$' | head -1) || true; ZE_LOADER_BUILT=${ZE_LOADER_BUILT:-unknown}
  CMAKE_VERSION=$(version_of cmake --version)
  NINJA_VERSION=$(version_of ninja --version)
  GLIBC_BUILD=$(version_of ldd --version)
  if [ -f "$REPO/docker/deps.lock" ]; then DEPS_LOCK_SHA256=$(sha256sum "$REPO/docker/deps.lock" | cut -d' ' -f1)
  else DEPS_LOCK_SHA256=$(printf '0%.0s' $(seq 1 64))
    warn "docker/deps.lock not found: recording deps_lock_sha256 as 64 zeros"; fi
}

run_build() {
  local build_sh=${BLINE_BUILD_SH:-$REPO/scripts/b70/build.sh}
  [ -f "$build_sh" ] || die "build script not found: $build_sh (set BLINE_BUILD_SH or pass --skip-build)" 1
  log "build: bash $build_sh --test"
  bash "$build_sh" --test
  # build.sh stops at the six tools; the release also needs xenithium-launch
  command -v cmake >/dev/null 2>&1 || die "cmake not found: needed to build the xenithium-launch target" 1
  log "build: cmake --build $BUILD_DIR --target xenithium-launch"
  cmake --build "$BUILD_DIR" -j "${JOBS:-$(nproc)}" --target xenithium-launch
}

verify_binaries() {
  local f
  for f in "${BINARIES[@]}" "$SHARED"; do
    [ -f "$BUILD_DIR/$f" ] || die "missing artifact: $BUILD_DIR/$f" 1
    [ -s "$BUILD_DIR/$f" ] || die "empty artifact: $BUILD_DIR/$f" 1
    # the shared object is not an executable; every other artifact must be runnable
    [[ $f == *.so || -x "$BUILD_DIR/$f" ]] || die "not executable: $BUILD_DIR/$f" 1
  done
}

check_ldd() {
  if [ "$SKIP_LDD" = 1 ]; then warn "ldd check skipped (TEST ONLY)"; return 0; fi
  local ldd_cmd=${BLINE_LDD_CMD:-ldd} f out missing
  command -v "$ldd_cmd" >/dev/null 2>&1 || die "ldd not found ($ldd_cmd): install it or pass --skip-ldd" 1
  for f in "${BINARIES[@]}" "$SHARED"; do
    out=$("$ldd_cmd" "$BUILD_DIR/$f" 2>&1) || die "ldd failed on $BUILD_DIR/$f" 1
    if printf '%s\n' "$out" | grep -q 'liboneccl'; then
      die "$BUILD_DIR/$f links liboneccl; the release must not (build without oneCCL)" 1
    fi
    if printf '%s\n' "$out" | grep -q 'not found'; then
      missing=$(printf '%s\n' "$out" | grep 'not found' | tr -s ' ' | paste -sd ';' -)
      die "$BUILD_DIR/$f has unresolved shared libraries: $missing" 1
    fi
  done
}

stage_release() {
  STAGE_ROOT=$(mktemp -d "${TMPDIR:-/tmp}/bline-stage.XXXXXX")
  trap 'rm -rf "${STAGE_ROOT:-}"' EXIT
  STAGE=$STAGE_ROOT/bline-engine
  mkdir -p "$STAGE"
  local f
  for f in "${BINARIES[@]}" "$SHARED"; do install -m 0755 "$BUILD_DIR/$f" "$STAGE/$f"; done
  for f in LICENSE NOTICE; do
    [ -f "$REPO/$f" ] || die "missing $REPO/$f: the Apache-2.0 license must ship inside the tarball" 1
    install -m 0644 "$REPO/$f" "$STAGE/$f"
  done
  # Intel's oneAPI runtime is excluded by construction: only the fixed file list below is ever staged
  # (tests/install/test-prebuilt.py asserts no libsycl/libdnnl/libur member in the tarball).
  find "$STAGE_ROOT" -type d -exec chmod 0755 {} +
}

build_files_tsv() {
  ( cd "$STAGE" &&
    printf '%s\n' "${BINARIES[@]}" "$SHARED" LICENSE NOTICE | LC_ALL=C sort |
    while IFS= read -r f; do
      printf '%s\t%s\t%s\t%s\n' "$f" "$(sha256sum "$f" | cut -d' ' -f1)" \
        "$(stat -c%s "$f")" "$(stat -c'%04a' "$f")"
    done ) > "$STAGE_ROOT/files.tsv"
}

emit_manifest_json() {
  # <files.tsv> <dest>: json.dumps(sort_keys=True, indent=2). The tarball object is added only when
  # TARBALL_JSON is set, so the inner manifest.json stays free of the circular tarball hash.
  python3 - "$1" > "$2.tmp" <<'PY'
import json, os, re, sys

def env(key, default="unknown"):
    return os.environ.get(key) or default

m_oa = re.search(r"(?:^|[^0-9])(20\d{2}\.\d+)", env("ICPX_VERSION", ""))
oneapi_rt = m_oa.group(1) if m_oa else "2026.2"

files = [{"path": p, "sha256": s, "size": int(n), "mode": m} for p, s, n, m in
         (line.rstrip("\n").split("\t") for line in open(sys.argv[1], encoding="utf-8") if line.strip())]

manifest = {
    "schema_version": 1, "product": env("PRODUCT"), "credit": env("CREDIT"),
    "release_tag": env("RELEASE_TAG"), "git_commit": env("GIT_COMMIT"), "git_describe": env("GIT_DESCRIBE"),
    "built_utc": env("BUILT_UTC"),
    "source_date_epoch": int(env("SOURCE_DATE_EPOCH", "0")),
    "target": {"arch": env("TARGET_ARCH"), "os": "linux", "sycl_target": "spir64_gen",
               "sycl_device": "bmg", "variant": env("VARIANT", "bmg"),
               "pci_ids": json.loads(os.environ.get("PCI_JSON") or "[]")},
    "requirements": {"os_id": "ubuntu", "os_version": "26.04", "kernel_min": "7.0", "glibc_min": "2.39",
                     "oneapi_runtime": oneapi_rt, "onednn_soname": "libdnnl.so.3",
                     "compute_runtime": "26.44.40734.8", "igc_version": "2.43.9",
                     "gmmlib_version": "22.10.2", "ze_loader_min": "1.32.0"},
    "toolchain": {"icpx_version": env("ICPX_VERSION"), "ocloc_version": env("OCLOC_VERSION"),
                  "ze_loader_built": env("ZE_LOADER_BUILT"), "cmake_version": env("CMAKE_VERSION"),
                  "ninja_version": env("NINJA_VERSION"), "glibc_build": env("GLIBC_BUILD"),
                  "deps_lock_sha256": env("DEPS_LOCK_SHA256")},
    "files": files,
}
if os.environ.get("TARBALL_JSON"):
    manifest["tarball"] = json.loads(os.environ["TARBALL_JSON"])
print(json.dumps(manifest, sort_keys=True, indent=2))
PY
  mv -f "$2.tmp" "$2"
  chmod 0644 "$2"
}

write_inner_manifest() {
  build_files_tsv
  export PRODUCT CREDIT RELEASE_TAG=$TAG TARGET_ARCH ICPX_VERSION OCLOC_VERSION ZE_LOADER_BUILT
  export CMAKE_VERSION NINJA_VERSION GLIBC_BUILD DEPS_LOCK_SHA256 GIT_COMMIT GIT_DESCRIBE
  export VARIANT PCI_JSON
  emit_manifest_json "$STAGE_ROOT/files.tsv" "$STAGE/manifest.json"
  ( cd "$STAGE" &&
    printf '%s\n' "${BINARIES[@]}" "$SHARED" LICENSE NOTICE manifest.json | LC_ALL=C sort |
    xargs sha256sum ) > "$STAGE_ROOT/SHA256SUMS.tmp"
  mv -f "$STAGE_ROOT/SHA256SUMS.tmp" "$STAGE/SHA256SUMS"
  chmod 0644 "$STAGE/SHA256SUMS"
}

check_tar_capability() {
  local probe; probe=$(mktemp -d "${TMPDIR:-/tmp}/bline-tarcheck.XXXXXX")
  printf 'x\n' > "$probe/f"
  tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner -cf - -C "$probe" f >/dev/null 2>&1 ||
    { rm -rf "$probe"; die "GNU tar with --sort=name is required for a reproducible pack (found: $(tar --version 2>&1 | head -1))" 1; }
  rm -rf "$probe"
}

pack_reproducible_tar() {
  check_tar_capability
  TARNAME=$PRODUCT-$TAG-linux-$TARGET_ARCH-$VARIANT-neo${NEO_SERIES}.tar.gz
  TARBALL=$OUT_DIR/$TARNAME
  mkdir -p "$OUT_DIR"
  tar --sort=name --mtime="@$SOURCE_DATE_EPOCH" --owner=0 --group=0 --numeric-owner \
      -C "$STAGE_ROOT" -cf - bline-engine | gzip -n > "$TARBALL"
}

verify_tar_members() {  # the tarball holds exactly the manifest's files + manifest.json + SHA256SUMS, nothing else
  local want got
  want=$( { printf 'bline-engine/\n'; printf 'bline-engine/%s\n' "${BINARIES[@]}" "$SHARED" LICENSE NOTICE manifest.json SHA256SUMS; } | LC_ALL=C sort)
  got=$(tar -tzf "$TARBALL" | LC_ALL=C sort)
  [ "$want" = "$got" ] || { diff <(printf '%s\n' "$want") <(printf '%s\n' "$got") >&2 || true
    die "the tarball members are not exactly the release file list" 1; }
}

write_outer_manifest() {
  local sha size
  sha=$(sha256sum "$TARBALL" | cut -d' ' -f1)
  size=$(stat -c%s "$TARBALL")
  printf '%s  %s\n' "$sha" "$TARNAME" > "$OUT_DIR/$TARNAME.sha256"
  chmod 0644 "$OUT_DIR/$TARNAME.sha256"
  TARBALL_JSON=$(python3 -c 'import json,sys; print(json.dumps({"name": sys.argv[1], "url": sys.argv[2],
    "sha256": sys.argv[3], "size": int(sys.argv[4])}))' "$TARNAME" "$URL_BASE/$TARNAME" "$sha" "$size")
  export TARBALL_JSON
  emit_manifest_json "$STAGE_ROOT/files.tsv" "$OUT_DIR/$TARNAME.manifest.json"
  log "wrote $TARBALL ($size bytes)"
  log "wrote $OUT_DIR/$TARNAME.sha256 and $OUT_DIR/$TARNAME.manifest.json"
}

# write_out_sha256sums: <out-dir>/SHA256SUMS, every .tar.gz in the out dir, sha256sum format, names sorted
write_out_sha256sums() {
  local name names=()
  mapfile -t names < <( { for name in "$OUT_DIR"/*.tar.gz; do
                           [ -e "$name" ] || continue
                           printf '%s\n' "${name##*/}"
                         done; } | LC_ALL=C sort )
  : > "$OUT_DIR/SHA256SUMS.tmp"
  for name in ${names[@]+"${names[@]}"}; do
    printf '%s  %s\n' "$(sha256sum "$OUT_DIR/$name" | cut -d' ' -f1)" "$name" >> "$OUT_DIR/SHA256SUMS.tmp"
  done
  mv -f "$OUT_DIR/SHA256SUMS.tmp" "$OUT_DIR/SHA256SUMS"
  chmod 0644 "$OUT_DIR/SHA256SUMS"
  log "wrote $OUT_DIR/SHA256SUMS ($(grep -c . "$OUT_DIR/SHA256SUMS") tarball(s))"
}

main() {
  parse_args "$@"
  cd "$REPO"
  TARGET_ARCH=$(uname -m)
  [ "$TARGET_ARCH" = x86_64 ] || warn "host arch is $TARGET_ARCH; this release targets x86_64 only"
  check_git_clean
  resolve_source_date
  detect_toolchain
  BUILD_DIR=$(realpath -m "$BUILD_DIR")
  if [ "$DRY_RUN" = 1 ]; then
    # a dry run builds nothing and writes nothing: it checks the arguments, the tree, the tools it can, and prints the plan
    if [ "$SKIP_BUILD" = 1 ]; then verify_binaries; check_ldd
    else
      local f missing=""
      for f in "${BINARIES[@]}" "$SHARED"; do [ -s "$BUILD_DIR/$f" ] || missing="$missing $f"; done
      [ -z "$missing" ] || warn "not built yet in $BUILD_DIR (a real run would build them):$missing"
    fi
    check_tar_capability
    log "dry-run: nothing built, nothing written. plan:"
    log "  tag=$TAG commit=$GIT_COMMIT built_utc=$BUILT_UTC source_date_epoch=$SOURCE_DATE_EPOCH"
    log "  target: variant=$VARIANT pci_ids=$PCI_CSV"
    log "  artifacts=$BUILD_DIR (${#BINARIES[@]} binaries + $SHARED + LICENSE + NOTICE) -> $OUT_DIR/$PRODUCT-$TAG-linux-$TARGET_ARCH-$VARIANT-neo${NEO_SERIES}.tar.gz"
    log "  url=${URL_BASE:-https://github.com/nxtlvlyt/b-line/releases/download/$TAG}/<tarball>"
    log "  also written: the .sha256, the .manifest.json and $OUT_DIR/SHA256SUMS (every tarball in the out dir)"
    return 0
  fi
  if [ "$SKIP_BUILD" != 1 ]; then
    export BUILD="$BUILD_DIR"      # build.sh reads BUILD, not BUILD_DIR
    run_build
  fi
  verify_binaries
  check_ldd
  [ -n "$URL_BASE" ] || URL_BASE=https://github.com/nxtlvlyt/b-line/releases/download/$TAG
  stage_release
  write_inner_manifest
  pack_reproducible_tar
  verify_tar_members
  write_outer_manifest
  write_out_sha256sums
}

main "$@"
