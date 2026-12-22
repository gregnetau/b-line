#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech
#
# Unit tests for oneAPI >= 2026.2 (2026.2+) version checks and auto-discovery across
# scripts/install.sh, scripts/oneapi-env.sh, scripts/b70/env-neo.sh, and scripts/bline-doctor.py.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/bline-oneapi-ver.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

PASS=0
FAIL=0
chk() {
  local name=$1
  shift
  if "$@"; then
    PASS=$((PASS + 1))
    printf '  PASS  %s\n' "$name"
  else
    FAIL=$((FAIL + 1))
    printf '  FAIL  %s\n' "$name" >&2
  fi
}

echo "== 1. install.sh oneapi_ver_ok()"
# Source only the oneapi_ver_ok function definition from scripts/install.sh
eval "$(sed -n '/^oneapi_ver_ok() {/,/^}/p' "$REPO/scripts/install.sh")"
chk "oneapi_ver_ok function extracted from scripts/install.sh" declare -F oneapi_ver_ok >/dev/null

for v in \
  "" \
  "unknown" \
  "2025.3" \
  "2025.3.0" \
  "2026.0" \
  "2026.1" \
  "2026.1.9" \
  "12026.3" \
  "Intel(R) oneAPI DPC++/C++ Compiler 2026.1.0 (2026.1.0.20260301)"; do
  chk "rejects '$v'" bash -c "$(declare -f oneapi_ver_ok); ! oneapi_ver_ok \"\$1\"" _ "$v"
done

for v in \
  "2026.2" \
  "2026.2.0" \
  "2026.3" \
  "2026.3.0" \
  "2026.08" \
  "2026.10" \
  "2027.0" \
  "Intel(R) oneAPI DPC++/C++ Compiler 2026.3.0 (2026.3.0.20261217)"; do
  chk "accepts '$v'" bash -c "$(declare -f oneapi_ver_ok); oneapi_ver_ok \"\$1\"" _ "$v"
done

echo "== 2. scripts/oneapi-env.sh discovery (bash and sh)"
# 2a. Umbrella layout with 2026.1, 2026.2, 2026.3 -> picks 2026.3
UMB=$TMP/umb
for v in 2026.1 2026.2 2026.3; do
  mkdir -p "$UMB/$v/bin" "$UMB/$v/lib"
  printf 'export PATH="%s/bin:$PATH"\nexport TEST_PICKED="%s"\n' "$UMB/$v" "$v" > "$UMB/$v/oneapi-vars.sh"
  printf '#!/bin/sh\necho "Intel(R) oneAPI DPC++/C++ Compiler %s.0"\n' "$v" > "$UMB/$v/bin/icpx"
  chmod +x "$UMB/$v/bin/icpx"
done

for shbin in bash sh; do
  out=$(env -i PATH="/usr/bin:/bin" ONEAPI_ROOT="$UMB" "$shbin" -c '
    . "$1/scripts/oneapi-env.sh"
    printf "%s|%s|%s\n" "${TEST_PICKED:-}" "$(command -v icpx || true)" "${_xen_oneapi:-clean}"
  ' _ "$REPO")
  chk "oneapi-env.sh ($shbin) umbrella picks newest 2026.3 over 2026.2/2026.1 & cleans vars" \
    test "$out" = "2026.3|$UMB/2026.3/bin/icpx|clean"
done

# 2b. Umbrella version sort: 2026.10 > 2026.9
UMB2=$TMP/umb2
for v in 2026.9 2026.10; do
  mkdir -p "$UMB2/$v/bin" "$UMB2/$v/lib"
  printf 'export PATH="%s/bin:$PATH"\nexport TEST_PICKED="%s"\n' "$UMB2/$v" "$v" > "$UMB2/$v/oneapi-vars.sh"
  printf '#!/bin/sh\necho "icpx %s"\n' "$v" > "$UMB2/$v/bin/icpx"
  chmod +x "$UMB2/$v/bin/icpx"
done
out=$(env -i PATH="/usr/bin:/bin" ONEAPI_ROOT="$UMB2" sh -c '
  . "$1/scripts/oneapi-env.sh"
  printf "%s\n" "${TEST_PICKED:-}"
' _ "$REPO")
chk "oneapi-env.sh (sh) umbrella picks 2026.10 over 2026.9" test "$out" = "2026.10"

# 2c. Umbrella with ONLY 2026.1 -> does NOT pick 2026.1
UMB_OLD=$TMP/umb-old
mkdir -p "$UMB_OLD/2026.1/bin"
printf 'export PATH="%s/2026.1/bin:$PATH"\nexport TEST_PICKED="2026.1"\n' "$UMB_OLD" > "$UMB_OLD/2026.1/oneapi-vars.sh"
printf '#!/bin/sh\necho "icpx 2026.1"\n' > "$UMB_OLD/2026.1/bin/icpx"
chmod +x "$UMB_OLD/2026.1/bin/icpx"
out=$(env -i PATH="/usr/bin:/bin" ONEAPI_ROOT="$UMB_OLD" sh -c '
  . "$1/scripts/oneapi-env.sh"
  printf "%s|%s\n" "${TEST_PICKED:-none}" "$(command -v icpx || echo none)"
' _ "$REPO")
chk "oneapi-env.sh (sh) ignores umbrella 2026.1" test "$out" = "none|none"

# 2d. Component layout: compiler/2026.1 + compiler/2026.2 + compiler/2026.3.0 + dnnl/2026.1 -> picks 2026.3.0 + dnnl/2026.1
COMP=$TMP/comp
for v in 2026.1 2026.2 2026.3.0; do
  mkdir -p "$COMP/compiler/$v/bin" "$COMP/compiler/$v/lib"
  printf '#!/bin/sh\necho "Intel(R) oneAPI DPC++/C++ Compiler %s"\n' "$v" > "$COMP/compiler/$v/bin/icpx"
  chmod +x "$COMP/compiler/$v/bin/icpx"
done
mkdir -p "$COMP/dnnl/2026.1/lib" "$COMP/dnnl/2026.1/include"
: > "$COMP/dnnl/2026.1/lib/libdnnl.so"
for shbin in bash sh; do
  out=$(env -i PATH="/usr/bin:/bin" ONEAPI_ROOT="$COMP" "$shbin" -c '
    . "$1/scripts/oneapi-env.sh"
    printf "%s|%s\n" "$(command -v icpx || true)" "${DNNLROOT:-}"
  ' _ "$REPO")
  chk "oneapi-env.sh ($shbin) component picks compiler/2026.3.0 + dnnl/2026.1" \
    test "$out" = "$COMP/compiler/2026.3.0/bin/icpx|$COMP/dnnl/2026.1"
done

echo "== 3. scripts/b70/env-neo.sh discovery (bash and sh)"
NEO=$TMP/neo
mkdir -p "$NEO/root/usr/lib/x86_64-linux-gnu" "$NEO/root/usr/local/lib" "$NEO/ocd"
: > "$NEO/root/usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"

# 3a. Umbrella 2026.2 + 2026.3 -> picks 2026.3/lib
: > "$UMB/2026.1/lib/libsycl.so.8"
: > "$UMB/2026.2/lib/libsycl.so.8"
: > "$UMB/2026.3/lib/libsycl.so.8"
: > "$UMB/2026.3/lib/libdnnl.so.3"
for shbin in bash sh; do
  out=$(env -i PATH="/usr/bin:/bin" HOME="$TMP" NEO_DIR="$NEO" ONEAPI_ROOT="$UMB" "$shbin" -c '
    . "$1/scripts/b70/env-neo.sh" 2>/dev/null
    printf "%s|%s\n" "$ONEAPI_LIB" "${_xen_root:-clean}"
  ' _ "$REPO")
  chk "env-neo.sh ($shbin) umbrella picks 2026.3/lib & cleans vars" \
    test "$out" = "$UMB/2026.3/lib|clean"
done

# 3b. Component compiler/2026.3.0 + dnnl/2026.1 -> picks both
: > "$COMP/compiler/2026.1/lib/libsycl.so.8"
: > "$COMP/compiler/2026.2/lib/libsycl.so.8"
: > "$COMP/compiler/2026.3.0/lib/libsycl.so.8"
for shbin in bash sh; do
  out=$(env -i PATH="/usr/bin:/bin" HOME="$TMP" NEO_DIR="$NEO" ONEAPI_ROOT="$COMP" "$shbin" -c '
    . "$1/scripts/b70/env-neo.sh" 2>/dev/null
    printf "%s|%s\n" "$ONEAPI_LIB" "$LD_LIBRARY_PATH"
  ' _ "$REPO")
  chk "env-neo.sh ($shbin) component picks compiler/2026.3.0/lib + dnnl/2026.1/lib" \
    bash -c '[[ "$1" == "$2|"* && "$1" == *"$3"* ]]' _ "$out" "$COMP/compiler/2026.3.0/lib" "$COMP/dnnl/2026.1/lib"
done

# 3c. Component with ONLY 2026.1 -> fails cleanly
COMP_OLD=$TMP/comp-old
mkdir -p "$COMP_OLD/compiler/2026.1/lib"
: > "$COMP_OLD/compiler/2026.1/lib/libsycl.so.8"
chk "env-neo.sh (sh) rejects component with only 2026.1" \
  bash -c '! env -i PATH="/usr/bin:/bin" HOME="$1" NEO_DIR="$2" ONEAPI_ROOT="$3" sh -c ". \"\$1/scripts/b70/env-neo.sh\"" _ "$4" 2>/dev/null' \
  _ "$TMP" "$NEO" "$COMP_OLD" "$REPO"

echo "== 4. scripts/bline-doctor.py _oneapi_ver_ok & _detect_oneapi"
chk "bline-doctor.py accepts 2026.2..2027.0, rejects <=2026.1, sorts 2026.10 > 2026.9" \
  python3 -I - "$REPO" "$UMB2" "$NEO" <<'PY'
import importlib.util, os, sys

repo, umb2, neo = sys.argv[1:4]
spec = importlib.util.spec_from_file_location("bline_doctor", os.path.join(repo, "scripts", "bline-doctor.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

for bad in ("", None, "unknown", "2025.3", "2026.0", "2026.1", "2026.1.9", "12026.3"):
    assert not mod._oneapi_ver_ok(bad), f"should reject {bad!r}"
for good in ("2026.2", "2026.2.0", "2026.3", "2026.3.0", "2026.08", "2026.10", "2027.0", "icpx 2026.3.0"):
    assert mod._oneapi_ver_ok(good), f"should accept {good!r}"

os.environ["ONEAPI_ROOT"] = umb2
os.environ.pop("BLINE_ONEAPI_VERSION", None)
os.environ.pop("XEN_ONEAPI", None)
ver, found, _ = mod._detect_oneapi({})
assert ver == "2026.10", f"expected 2026.10, got {ver!r} ({found!r})"

# Verify check_driver_runtime accepts 2026.3 and warns on 2026.1
ocloc = os.path.join(neo, "root", "usr", "bin", "ocloc-26.44.1")
os.makedirs(os.path.dirname(ocloc), exist_ok=True)
open(ocloc, "w").close()
ze = os.path.join(os.path.dirname(neo), "ze")
os.makedirs(os.path.join(ze, "lib"), exist_ok=True)
open(os.path.join(ze, "lib", "libze_loader.so.1"), "w").close()
dnnl_dir = os.path.join(os.path.dirname(neo), "dnnl")
os.makedirs(os.path.join(dnnl_dir, "lib"), exist_ok=True)
open(os.path.join(dnnl_dir, "lib", "libdnnl.so.3"), "w").close()
layout = {"neo_dir": neo, "ze_loader": ze, "xen_dnnl_root": dnnl_dir}

os.environ["BLINE_ONEAPI_VERSION"] = "2026.3"
res_ok = mod.check_driver_runtime(layout, False)
assert res_ok["status"] == "ok", f"expected ok for 2026.3, got {res_ok}"

os.environ["BLINE_ONEAPI_VERSION"] = "2026.1"
res_old = mod.check_driver_runtime(layout, False)
assert res_old["status"] == "warn" and "needs 2026.2+" in res_old["summary"], f"expected warn for 2026.1, got {res_old}"
PY

echo "Summary: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
