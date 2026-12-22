#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
# Tests for scripts/install.sh on fake machines (fake PCI tree, fake docker / hf / build / bake / serve; no GPU, no
# downloads, no sudo). Host only.   tests/install/test-install.sh WORKDIR
set -uo pipefail
export no_proxy=127.0.0.1,127.0.0.2,localhost NO_PROXY=127.0.0.1,127.0.0.2,localhost
export BLINE_HF_ESTIMATE=0   # no size / speed probe of huggingface.co in the tests (the probe has its own test below)
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
W=$(realpath -m "${1:?WORKDIR}"); [ -n "$W" ] && [ "$W" != / ] || exit 2; mkdir -p "$W"
# whatever this run started (fake servers, supervisors) is stopped on any exit; only processes that name this WORKDIR
cleanup() { pkill -f -- "--key-file $W/" 2>/dev/null; pkill -f -- "$W/repo/scripts/bline-" 2>/dev/null; [ ! -f "$W/busy.pid" ] || kill "$(cat "$W/busy.pid")" 2>/dev/null
  [ ! -f "$W/holders.pid" ] || kill $(cat "$W/holders.pid") 2>/dev/null
  [ ! -f "$W/fetchsrv.pid" ] || kill $(cat "$W/fetchsrv.pid") 2>/dev/null; true; }
trap cleanup EXIT INT TERM
# only processes this test started count as "another server": a pgrep that keeps pids this test listed (holders.pid) or whose
# environment names this WORKDIR (its own copies, tagged BLINE_TAG=$BLINE_HOME:...). A real xenithium-server of the machine or the
# fake ones of another job running the same test are invisible to the installer and bline-ctl here.
mkdir -p "$W/pbin"
cat > "$W/pbin/pgrep" <<PGREP
#!/usr/bin/env bash
out=\$(/usr/bin/pgrep "\$@") || exit 1
keep=""
while IFS= read -r line; do
  pid=\${line%% *}; [[ \$pid =~ ^[0-9]+\$ ]] || continue
  if { [ -f "$W/holders.pid" ] && grep -qx "\$pid" "$W/holders.pid"; } || tr '\\0' '\\n' < /proc/\$pid/environ 2>/dev/null | grep -qF -- "$W/"; then keep="\$keep\$line"\$'\\n'; fi
done <<<"\$out"
[ -n "\$keep" ] || exit 1
printf '%s' "\$keep"
PGREP
chmod +x "$W/pbin/pgrep"; export PATH="$W/pbin:$PATH"
PASS=0 FAIL=0
# the installer runs from a scratch copy of the repo's scripts (it writes models/*.env and reads server.env in its repo)
RR=$W/repo; rm -rf "$RR"; mkdir -p "$RR/models"; cp -r "$REPO/scripts" "$RR/"; cp -r "$REPO/docs" "$RR/"
chk() { local n=$1; shift; if "$@" >/dev/null 2>&1; then PASS=$((PASS+1)); echo "PASS  $n"; else FAIL=$((FAIL+1)); echo "FAIL  $n"
  # what the last installer run printed (and its exit code), so a failure can be read, not guessed at
  [ -z "${OUT:-}" ] || { echo "      (last inst: RC=${RC:-?}; load $(cut -d' ' -f1 /proc/loadavg); its last 15 lines:)"; printf '%s\n' "$OUT" | tail -n 15 | cut -c1-220 | sed 's/^/      | /'; }; fi; }
has() { grep -qF -- "$1" <<<"$OUT"; }           # OUT contains
hasnt() { ! grep -qF -- "$1" <<<"$OUT"; }
machine() {  # machine NAME N [RAM]  -> sets D
  D=$("$HERE/make-fake-machine.sh" "$W/$1" "$2" "${3:-256}")
  # sha manifests that match what the fake hf writes
  ( cd "$D/data" && mkdir t && cd t
    for i in 1 2; do head -c 4096 /dev/zero | tr '\0' "$i" > "model-0000$i-of-00002.safetensors"; done
    sha256sum model-0000*.safetensors > ../qwen4-35b-a3b.sha256
    printf '{"architectures":["DFlash2DraftModel"],"model_type":"qwen3"}' > config.json
    head -c 20000000 /dev/zero > model.safetensors
    sha256sum config.json model.safetensors > ../qwen4-35b-a3b-dflash2.sha256; cd .. && rm -rf t )
}
inst() {  # inst ARGS...   (runs install.sh on machine $D; output in OUT, status in RC)
  OUT=$(env HOME="$D/home" BLINE_HOME="$D/home/.bline" BLINE_SYSFS="$D/sys" BLINE_OS_RELEASE="$D/os-release" BLINE_MEMINFO="$D/meminfo" \
    BLINE_KERNEL="${KERNEL:-7.0.0-44-generic}" BLINE_SCRIPTS="$D/scripts" BLINE_DATA="$D/data" PATH="$D/bin:$PATH" ONEAPI_ROOT="${ONEAPI:-$D/oneapi}" \
    XEN_ONEAPI=/nonexistent FAKE_CALLS="$D/calls.log" BLINE_BUILD="$D/build" BUILD=/wrong/inherited/build BLINE_FAKE_LIBS="${LIBS-libze_loader.so.1 level_zero/ze_api.h}" \
    BLINE_FAKE_DISK_GB="${DISK:-500}" BLINE_FAKE_MEMLOCK_KB="${MEMLOCK:-unlimited}" BLINE_STAGGER=0 BLINE_TICK=1 BLINE_QUICK_DEATH=2 BLINE_WAIT="${WAIT:-60}" FAKE_FAIL_BUILD="${FAILB:-}" FAKE_CRASH="$D/crash" \
    FAKE_HF_FAIL="$D/hf-fail" FAKE_HF_BAD="$D/hf-bad" BLINE_BAKED_REV="${BREV-PLACEHOLDER}" BLINE_BAKED8_REV="${BREV8-PLACEHOLDER}" BLINE_PROBE_CMD="${BLINE_PROBE_CMD:-}" BLINE_SPILL_GIB="${SPILLG-}" BLINE_DEV_DRI="$D/dev/dri" \
    BLINE_Q38_REV="${Q38REV-UNPINNED}" BLINE_Q38_DRAFT_REV="${Q38DREV-UNPINNED}" FAKE_LSPCI_FILE="${LSPCI_FILE:-}" BLINE_LSPCI_FILE="${BLSPCI_FILE:-}" BLINE_NO_LSPCI="${NOLSPCI:-0}" \
    XEN_ONEAPI="${XONE:-/nonexistent}" XEN_DNNL_ROOT="${XDNNL:-}" "$RR/scripts/install.sh" "$@" 2>&1 </dev/null); RC=$?
}
inst_hf() { inst --downloader hf "$@"; }
calls() { [ -f "$D/calls.log" ] || { echo 0; return; }; grep -c "^$1" "$D/calls.log" || true; }
authfile() { ( umask 077; printf 'Authorization: Bearer %s\n' "$(cat "$D/home/.bline/api-key")" > "$W/auth" ); echo "$W/auth"; }   # for the checks below
probe_out() {  # probe_out "BDF..." : what xenithium-probe devices prints for these PCI addresses, in this order
  local i=0 a; echo "Level Zero API 1.13, $# device(s) after ZE_AFFINITY_MASK"; printf '%-4s %-34s %-13s %9s %5s %10s\n' dev name pci "VRAM GiB" EUs "clock MHz"
  for a in "$@"; do printf '%-4s %-34s %-13s %9.2f %5u %10u\n' $i "Intel(R) Graphics [0xe223]" "$a" 31.9 256 2800; i=$((i+1)); done
  i=0; for a in "$@"; do echo "card $i: pci id 0xe223: Arc Pro B70"; i=$((i+1)); done
  local j; for ((i = 0; i < $#; i++)); do for ((j = 0; j < $#; j++)); do [ $i = $j ] || echo "peer $i -> $j: ${PEER:-yes} (driver answer)"; done; done
}
probe_mask() {  # probe_mask BDF... : xenithium-probe devices for a machine whose Level Zero devices are BDF... in order,
  # honouring ZE_AFFINITY_MASK (the masked devices, renumbered from 0); each call's mask is logged to $PROBE_LOG
  local all=("$@") sel=() m x; echo "${ZE_AFFINITY_MASK:-all}" >> "$PROBE_LOG"
  if [ -n "${ZE_AFFINITY_MASK:-}" ]; then IFS=, read -ra m <<<"$ZE_AFFINITY_MASK"; for x in $(printf '%s\n' "${m[@]}" | sort -n); do sel+=("${all[$x]}"); done
  else sel=("${all[@]}"); fi
  probe_out "${sel[@]}"
}
hold() {  # hold FILE [TAG] : a process that keeps FILE open (as a program keeps a card's render node open); pid in HP
  if [ -n "${2:-}" ]; then ( export BLINE_TAG=$2; exec 3<"$1"; exec sleep 300 ) & else ( exec 3<"$1"; exec sleep 300 ) & fi
  HP=$!; echo "$HP" >> "$W/holders.pid"; for _ in $(seq 1 30); do [ -e "/proc/$HP/fd/3" ] && break; sleep 0.1; done
}
# the test's base port: BLINE_TEST_PORT, else a random window of 200 ports that are all free on 127.0.0.1 right now (other jobs
# on this machine run the same test; a fixed base made two runs share ports and fail in a cascade)
free_window() { python3 -I - <<'PY'
import random, socket
# The window must lie OUTSIDE the kernel's ephemeral port range (/proc/sys/net/ipv4/ip_local_port_range, 32768-60999 by
# default): any outgoing connection on this machine (the tests' own curl calls, ssh, other programs) takes its source port from
# there, and one that lands on a port the test is about to bind fails a real-server check at random (seen on rc6 and rc7).
try:
    lo, hi = (int(x) for x in open("/proc/sys/net/ipv4/ip_local_port_range").read().split())
except (OSError, ValueError):
    lo, hi = 32768, 60999
spans = [(15000, lo - 200)] if lo - 200 > 15200 else []
if hi + 1 < 65000 - 200:
    spans.append((hi + 1, 65000 - 200))
for _ in range(200):
    a, b = random.choice(spans) if spans else (20000, 60000)
    base = random.randrange(a, b)
    socks = []
    try:
        for p in range(base, base + 200):
            s = socket.socket(); s.bind(("127.0.0.1", p)); socks.append(s)
        print(base); break
    except OSError:
        pass
    finally:
        for s in socks: s.close()
else:
    print(28300)
PY
}
BP=${BLINE_TEST_PORT:-$(free_window)}
echo "test ports: $BP..$((BP+199))"

echo "== syntax"
for f in scripts/b70/build.sh scripts/b70/build-release.sh scripts/install.sh scripts/lib-hf-download.sh scripts/download-model.sh scripts/bline-ctl.sh scripts/b70/serve-qwen38.sh tests/install/make-fake-machine.sh tests/install/test-install.sh; do chk "bash -n $f" bash -n "$REPO/$f"; done
if command -v shellcheck >/dev/null 2>&1; then chk "shellcheck -S error install.sh bline-ctl.sh" shellcheck -S error "$REPO/scripts/install.sh" "$REPO/scripts/bline-ctl.sh"; fi
chk "py_compile router" python3 -I -c "import ast,sys; ast.parse(open('$REPO/scripts/bline-router.py').read())"
chk "py_compile check-pcie-topo" python3 -I -c "import ast; ast.parse(open('$REPO/scripts/b70/check-pcie-topo.py').read())"
for f in scripts/bline-update.py scripts/bline_update_lib.py scripts/bline_settings.py scripts/bline-fetch.py scripts/bline-engine-fetch.py scripts/bline-doctor.py tests/install/fakeserver.py tests/install/serve-fixture.py; do chk "python parses $f" python3 -I -c "import ast; ast.parse(open('$REPO/$f').read())"; done

echo "== update/settings wiring (bline-ctl.sh dispatch, guards, refusals) =="
W0=$W/wire; rm -rf "$W0"; mkdir -p "$W0"
OUT=$(BLINE_HOME="$W0" "$RR/scripts/bline-ctl.sh" check-settings 2>&1); RC=$?
chk "check-settings works without a layout (the repo is the script's folder) and says there is no settings.meta" \
  bash -c "[ $RC = 0 ] && grep -q 'no settings.meta' <<<\"\$1\"" _ "$OUT"
OUT=$(BLINE_HOME="$W0" BLINE_FAKE_DISK_GB=500 "$RR/scripts/bline-ctl.sh" update --yes 2>&1); RC=$?
chk "update on a folder that is not a git checkout refuses with exit 2, nothing changed" \
  bash -c "[ $RC = 2 ] && grep -q 'no upstream branch' <<<\"\$1\"" _ "$OUT"
OUT=$(BLINE_HOME="$W0" "$RR/scripts/bline-ctl.sh" --help 2>&1); RC=$?
chk "bline-ctl.sh --help works without a layout and lists models, agent and doctor" \
  bash -c "[ $RC = 0 ] && grep -q 'models|agent|doctor \[--live|--json\]' <<<\"\$1\"" _ "$OUT"
printf 'repo=%s\nscripts=%s\nmodel=x\ndrafter=\nkeyfile=%s\nhost=127.0.0.1\ncopy_host=127.0.0.1\nport=1\nspill_gib=off\nshare_host=0\nbuild=%s\n' "$RR" "$RR/scripts" "$W0/api-key" "$W0/build" > "$W0/layout"
: > "$W0/api-key"
OUT=$(BLINE_HOME="$W0" "$RR/scripts/bline-ctl.sh" badcmd 2>&1); RC=$?
chk "bline-ctl.sh usage names models, agent, doctor, update, check-settings and reset-settings" \
  bash -c "[ $RC = 2 ] && grep -q 'models|agent|doctor \[--live|--json\]' <<<\"\$1\" && grep -q 'update|check-settings|reset-settings' <<<\"\$1\"" _ "$OUT"
mv "$RR/scripts/bline-update.py" "$W0/bu-moved"
OUT=$(BLINE_HOME="$W0" "$RR/scripts/bline-ctl.sh" status 2>&1); RC=$?
mv "$W0/bu-moved" "$RR/scripts/bline-update.py"
chk "status still works when bline-update.py is missing (the settings hook is guarded; no python error)" \
  bash -c "[ $RC != 2 ] && ! grep -q Traceback <<<\"\$1\"" _ "$OUT"
OUT=$(BLINE_HOME="$W0" "$RR/scripts/bline-ctl.sh" status 2>&1); RC=$?
chk "status still works with bline-update.py back (the hook runs, silent when clean)" \
  bash -c "[ $RC != 2 ] && ! grep -q Traceback <<<\"\$1\" && ! grep -q 'not a setting this version knows' <<<\"\$1\"" _ "$OUT"

echo "== dry-run plans (nothing may be written)"
for n in 1 2 3 5 8; do
  machine "dry$n" "$n"; inst --dry-run --port $BP
  chk "dry-run $n cards: exit 0" test $RC = 0
  chk "dry-run $n cards: $n card(s) listed" has "cards: $n found"
  chk "dry-run $n cards: writes nothing (home, build folder, repo models/)" test -z "$(find "$D/home" "$D/build" "$RR/models" -mindepth 1 2>/dev/null)"
  echo "$OUT" > "$W/plan-$n.txt"
done
machine dry1 1; inst --dry-run --port $BP
chk "1 card: one copy on card 0 behind single-port UI on $BP, no router" bash -c "grep -q 'copy1: card(s) 0  port $((BP+1))' <<<\"\$1\" && grep -q 'web ui + api: port $BP' <<<\"\$1\" && ! grep -q 'router: port' <<<\"\$1\"" _ "$OUT"
chk "1 card: serve-1card plan" has "serve-1card.sh --api-key-file KEY"
chk "1 card: measured speed shown (334)" has "1 user 334 tok/s"
machine dry2 2; inst --dry-run --port $BP
chk "2 cards: one 2-card copy 0,1 behind single-port UI on $BP, no router" bash -c "grep -q 'copy1: card(s) 0,1  port $((BP+1))' <<<\"\$1\" && grep -q 'web ui + api: port $BP' <<<\"\$1\" && ! grep -q 'router: port' <<<\"\$1\"" _ "$OUT"
chk "2 cards: serve-2card plan" has "serve-2card.sh --api-key-file KEY"
machine dry3 3; inst --dry-run --port $BP
chk "3 cards: copy1 0,1 + copy2 card 2, router on $BP" bash -c "grep -q 'copy1: card(s) 0,1  port $((BP+1))' <<<\"\$1\" && grep -q 'copy2: card(s) 2  port $((BP+2))' <<<\"\$1\" && grep -q 'router: port $BP' <<<\"\$1\"" _ "$OUT"
chk "3 cards: each copy has its own log and KV spill folder" bash -c "grep -q 'copy1: .*logs/copy1.log  KV spill .*spill/copy1' <<<\"\$1\" && grep -q 'copy2: .*logs/copy2.log  KV spill .*spill/copy2' <<<\"\$1\"" _ "$OUT"
chk "3 cards: estimate marked unmeasured" has "ESTIMATE ONLY, not measured"
chk "3 cards: router command lists both copies" has "--backend http://127.0.0.1:$((BP+1)) --backend http://127.0.0.1:$((BP+2))"
machine dry5 5; inst --dry-run --port $BP
chk "5 cards: 2+2+1 copies" bash -c "for l in 'copy1: card(s) 0,1' 'copy2: card(s) 2,3' 'copy3: card(s) 4  '; do grep -q \"\$l\" <<<\"\$1\" || exit 1; done" _ "$OUT"
machine dry8 8; inst --dry-run --port $BP
chk "8 cards: four 2-card copies" bash -c "for l in 'copy1: card(s) 0,1' 'copy2: card(s) 2,3' 'copy3: card(s) 4,5' 'copy4: card(s) 6,7'; do grep -q \"\$l\" <<<\"\$1\" || exit 1; done; ! grep -q 'copy5' <<<\"\$1\"" _ "$OUT"
chk "8 cards: 4 x 2 estimate about 4,488" has "about 4488 tok/s"
inst --dry-run --port $BP --copies-of 1
singles() { local i; for i in 0 1 2 3 4 5 6 7; do grep -q "copy$((i+1)): card(s) $i  port $((BP+i+1))" <<<"$OUT" || return 1; done; }
chk "8 cards --copies-of 1: eight 1-card copies" singles
chk "8 cards --copies-of 1: estimate about 6,184" has "about 6184 tok/s"
machine dry3 3; inst --dry-run --port $BP --copies-of 1
chk "3 cards --copies-of 1: three 1-card copies" bash -c "grep -q 'copy3: card(s) 2  port $((BP+3))' <<<\"\$1\"" _ "$OUT"
machine dry8 8; inst --dry-run --port $BP --cards 4
chk "--cards 4 of 8: two copies" bash -c "grep -q 'copy2: card(s) 2,3' <<<\"\$1\" && ! grep -q 'copy3' <<<\"\$1\"" _ "$OUT"
machine dry12 12; inst --dry-run --port $BP
chk "12 cards: default uses the first 8, says so" bash -c "grep -q 'using the first 8' <<<\"\$1\" && grep -q 'copy4: card(s) 6,7' <<<\"\$1\" && ! grep -q 'copy5' <<<\"\$1\"" _ "$OUT"
inst --dry-run --port $BP --cards 12
chk "12 cards with --cards 12: six 2-card copies" bash -c "grep -q 'copy6: card(s) 10,11' <<<\"\$1\"" _ "$OUT"
machine dry8ram 8 70; inst --dry-run --port $BP
chk "8 cards, 70 GiB RAM: only 2 copies fit (21 GB table each), warned" bash -c "grep -q 'room for 2 server copies' <<<\"\$1\" && grep -q 'RAM allows only 2 copies' <<<\"\$1\"" _ "$OUT"
chk "dry-run explains the downloads (model, drafter licence note)" bash -c "grep -q 'lists Apache-2.0' <<<\"\$1\" && grep -q '849378c8db0d' <<<\"\$1\" && grep -q 'cb9d9b218715' <<<\"\$1\"" _ "$OUT"

echo "== checks that stop with a plain message"
machine bad "1"; KERNEL=6.8.0-31-generic inst --dry-run
chk "old kernel stops" bash -c "[ $RC != 0 ] && grep -q 'kernel 6.8.0-31-generic is too old' <<<\"\$1\"" _ "$OUT"
machine bad0 0; inst --dry-run
chk "no card stops, names the PCI id to look for" bash -c "[ $RC != 0 ] && grep -q 'no Arc Pro B70' <<<\"\$1\"" _ "$OUT"
machine badram 2 24; inst --dry-run --low-ram off
chk "too little RAM (--low-ram off) in a dry run: reported (needs 29 GiB) as a warning, the dry run goes on (exit 0)" bash -c "[ $RC = 0 ] && grep -q 'warn  RAM: 24 GiB available' <<<\"\$1\" && grep -q 'at least 29 GiB' <<<\"\$1\"" _ "$OUT"
machine baddisk 2; DISK=50 inst --dry-run
chk "too little disk stops with the numbers" bash -c "[ $RC != 0 ] && grep -q 'GiB are needed' <<<\"\$1\"" _ "$OUT"
CUR_W=4 machine badw 2; inst --dry-run
chk "slot x4 is explained" has "runs at x4"
SWITCHED=1 machine sw 2; inst --dry-run --port $BP
chk "card behind its own switch: slot link read at the root port (x8 16 GT/s), no false x1 warning" bash -c "grep -q 'slot link x8 (up to x8, 16.0 GT/s PCIe)' <<<\"\$1\" && ! grep -q 'runs at x1' <<<\"\$1\"" _ "$OUT"
EXTRA_B60=1 machine mix60 1; inst --dry-run --port $BP
chk "mixed B70 + 24 GB Arc Pro B60: both accepted with B60 note and mixed-card warning" bash -c "[ $RC = 0 ] && grep -q 'cards: 2 found' <<<\"\$1\" && grep -q 'Arc Pro B60 (24 GB)' <<<\"\$1\" && grep -q 'smaller KV pool' <<<\"\$1\" && grep -q 'mixed 24 GB (B60) and 32 GB' <<<\"\$1\"" _ "$OUT"
machine busy 1; ( python3 -I -m http.server $BP --bind 127.0.0.1 >/dev/null 2>&1 & echo $! > "$W/busy.pid" )
for _ in $(seq 1 50); do (exec 3<>"/dev/tcp/127.0.0.1/$BP") 2>/dev/null && break; sleep 0.1; done; inst --dry-run --port $BP
chk "busy port stops" bash -c "[ $RC != 0 ] && grep -q \"port $BP is already in use\" <<<\"\$1\"" _ "$OUT"; kill "$(cat "$W/busy.pid")" 2>/dev/null; rm -f "$W/busy.pid"
machine noone 1; ONEAPI=$W/empty-oneapi inst --dry-run --port $BP
chk "oneAPI missing: explains the official apt route and asks before sudo" bash -c "grep -q 'oneAPI 2026.2+ (Intel' <<<\"\$1\" && grep -q 'apt.repos.intel.com/oneapi' <<<\"\$1\" && grep -q 'intel-oneapi-compiler-dpcpp-cpp-2026.2' <<<\"\$1\" && grep -q 'would ask before sudo' <<<\"\$1\"" _ "$OUT"
ONEAPI=$W/empty-oneapi inst --yes --port $BP
chk "oneAPI missing, no terminal, no --sudo: stops before any sudo" bash -c "[ $RC != 0 ] && grep -q 'No terminal to ask on' <<<\"\$1\" && grep -q 'resumes here' <<<\"\$1\" && [ '$(calls sudo)' = 0 ]" _ "$OUT"
chk "oneAPI missing: the finished runtime steps are remembered" grep -qx 'done:checks' "$D/home/.bline/state"
machine noloader 1; LIBS="" inst --dry-run --port $BP
chk "no Level Zero loader: plans a build from source, no sudo" bash -c "grep -q 'builds Intel' <<<\"\$1\" && grep -q 'build-ze-loader.sh' <<<\"\$1\" && ! grep -q 'would ask before sudo' <<<\"\$1\"" _ "$OUT"

echo "== files already on disk (--model-dir, found by content)"
machine md 2
mkdir -p "$D/home/my/files/foo" "$D/home/my/files/bar" "$D/home/my/files/junk" "$D/home/my/files/half"
( cd "$D/home/my/files"
  PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B --local-dir foo; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B-Dflash2 --local-dir bar
  echo '{"architectures":["LlamaForCausalLM"]}' > junk/config.json
  PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B --local-dir half; rm half/model-00002-of-00002.safetensors )
inst --dry-run --port $BP --model-dir "$D/home/my/files"
chk "finds the BF16 source and the drafter by content, in any folder name" bash -c "grep -q 'BF16 source found: .*/foo' <<<\"\$1\" && grep -q 'drafter: found .*/bar' <<<\"\$1\" && ! grep -q 'will download' <<<\"\$1\"" _ "$OUT"
chk "an incomplete copy is reported and not used" has "half: looks like a partial-bf16"
chk "no download planned when files are given" hasnt "plan: hf"
chk "--model-dir: checksums compared (warns, not stops, on other revisions)" has "sha256"
# a baked folder as xenithium-bake assemble writes it: no index file; experts-LNN, trunk-NN, ple-int8-*
mkdir -p "$D/home/my/baked"; ( cd "$D/home/my/baked"; OUT=$PWD FAKE_CALLS=/dev/null "$D/scripts/b70/bake.sh" )
inst --dry-run --port $BP --model-dir "$D/home/my/baked"
chk "a baked folder (the real bake layout, no index file): no download, no bake" bash -c "grep -q 'baked 4-bit model found' <<<\"\$1\" && grep -q 'baked model ready' <<<\"\$1\"" _ "$OUT"
rm "$D/home/my/baked/experts-L01.safetensors"; inst --dry-run --port $BP --model-dir "$D/home/my/baked"
chk "a baked folder missing a layer's experts: reported as partial, not used" bash -c "grep -q 'looks like a partial-baked' <<<\"\$1\" && ! grep -q 'baked 4-bit model found' <<<\"\$1\"" _ "$OUT"
mkdir -p "$D/home/my/aq"; printf '{"architectures":["Qwen4MoeForConditionalGeneration"],"quantization_config":{"quant_method":"auto-round","bits":4}}' > "$D/home/my/aq/config.json"
inst --dry-run --port $BP --model-dir "$D/home/my/aq"
chk "someone else's AutoRound quant is not taken for this port's bake" has "not this port's baked format"

echo "== real run on a fake 3-card machine: resume, restart, stop, uninstall"
machine e2e 3; K=$D/home/.bline/api-key; FAILB=$D/fail-once; touch "$FAILB"
inst_hf --yes --port $((BP+10))
chk "first run fails in the build step and says how to resume" bash -c "[ $RC != 0 ] && grep -q 'the build failed' <<<\"\$1\" && grep -q 'stopped in step' <<<\"\$1\"" _ "$OUT"
chk "driver was fetched once before the failure" test "$(calls get-neo)" = 1
inst_hf --yes --port $((BP+10)); echo "$OUT" > "$W/e2e-run2.txt"
chk "second run completes" test $RC = 0
chk "install writes settings.meta (a fresh install starts clean)" test -f "$D/home/.bline/settings.meta"
SOUT=$(BLINE_HOME="$D/home/.bline" "$RR/scripts/bline-ctl.sh" status 2>&1) || true
chk "bline-ctl.sh status after a fresh install: clean, no stale-settings warnings" \
  bash -c "! grep -qE 'not a setting this version knows|no recorded hash|changed since' <<<\"\$1\"" _ "$SOUT"
chk "resume: driver not fetched again" test "$(calls get-neo)" = 1
chk "resume: 'driver already unpacked' shown" has "driver already unpacked"
chk "build ran twice in all (failed once, then ok)" test "$(calls build)" = 2
chk "build was called with --test" grep -q "^build --test" "$D/calls.log"
chk "model downloaded at the pinned revisions (one call each)" bash -c "grep -c '^hf download Qwen/Qwen4-35B-A3B --revision 849378c8db0d4537b7c6731738147378729d8920 ' '$D/calls.log' | grep -qx 1 && grep -c '^hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7' '$D/calls.log' | grep -qx 1"
chk "downloads use parallel workers (--max-workers 16) at the pinned revision" bash -c "grep -c '^hf download .* --revision [0-9a-f]\{40\} --local-dir .* --max-workers 16\$' '$D/calls.log' | grep -qE '^[2-9]'"
chk "hf_dl: hf_xet high-performance mode and no hub telemetry are set, the worker count is changeable" bash -c "cd '$REPO' && mkdir -p '$W/hfdl' && printf '#!/bin/sh\necho \"\$*|XET=\$HF_XET_HIGH_PERFORMANCE|TEL=\$HF_HUB_DISABLE_TELEMETRY\"\n' > '$W/hfdl/hf' && chmod +x '$W/hfdl/hf' && out=\$(BLINE_HF_WORKERS=4 bash -c '. scripts/lib-hf-download.sh; hf_dl $W/hfdl/hf a/b abc123 /x/y 1' 2>/dev/null) && [ \"\$out\" = 'download a/b --revision abc123 --local-dir /x/y --max-workers 4|XET=1|TEL=1' ]"
chk "hf-estimate.py: prints nothing and exits 0 when the hub cannot be reached" bash -c "cd '$REPO' && [ -z \"\$(HF_ENDPOINT=http://127.0.0.1:9 python3 -I scripts/hf-estimate.py a/b rev)\" ]"
chk "bake ran once, on the downloaded files" test "$(calls bake)" = 1
chk "copy1 on cards 0,1 (serve-2card) port $((BP+11)), key file and spill dir passed" grep -q "^serve-2card CARDS=0,1 PORT=$((BP+11)) .*--api-key-file $K --kv-spill-dir $D/home/.bline/spill/copy1" "$D/calls.log"
chk "KV spill on: the background writer is on for the Qwen4 copies (async, batched, 2048 MiB staging)" bash -c "grep -q '^serve-2card .* SPILL=async1/batch1/stage2048 ' '$D/calls.log' && grep -q '^serve-1card .* SPILL=async1/batch1/stage2048 ' '$D/calls.log'"
chk "copy2 on card 2 (serve-1card) port $((BP+12))" grep -q "^serve-1card CARD=2 PORT=$((BP+12)) " "$D/calls.log"
chk "the copies got the baked model and the drafter" grep -q "MODEL=$D/home/models/qwen4-35b-a3b-w4 DRAFTER=$D/home/models-src/Qwen4-35B-A3B-Dflash2" "$D/calls.log"
chk "several copies: each gets XEN_OTHER_SERVER_OK=1 (start-server.sh refuses a second server otherwise)" bash -c "grep '^serve-2card CARDS=0,1 ' '$D/calls.log' | grep -q ' OK=1 ' && grep '^serve-1card CARD=2 ' '$D/calls.log' | grep -q ' OK=1 '"
chk "several copies: each saves its expert ranking to its own file" bash -c "grep -q '^serve-2card CARDS=0,1 .* HOT=$D/home/.bline/experts/copy1.xrc ' '$D/calls.log' && grep -q '^serve-1card CARD=2 .* HOT=$D/home/.bline/experts/copy2.xrc ' '$D/calls.log'"
chk "the copies read BLINE_HOME/copies.env, not the repo's server.env" grep -q "SERVE_ENV=$D/home/.bline/copies.env " "$D/calls.log"
chk "behind the router the copies listen on 127.0.0.1" bash -c "! grep '^serve-' '$D/calls.log' | grep -qv ' HOST=127.0.0.1 '"
chk "NEO_DIR is exported to the copies" grep -q "NEO_DIR=$D/home/neo-26.44.40734.8 " "$D/calls.log"
chk "build and bake use the repo build folder, not an inherited BUILD" grep -q "^bake .* BUILD=$D/build$" "$D/calls.log"
chk "KV spill is capped per copy" grep -q -- "--kv-spill-dir $D/home/.bline/spill/copy1 --kv-spill-gib 64" "$D/calls.log"
chk "key file is mode 600" test "$(stat -c %a "$K")" = 600
chk "the key is never printed" hasnt "$(cat "$K")"
chk "final text: URL, key path, stop/start" bash -c "grep -q 'http://127.0.0.1:$((BP+10))/v1' <<<\"\$1\" && grep -q 'in the file $K' <<<\"\$1\" && grep -q 'bline-ctl.sh stop' <<<\"\$1\" && grep -q 'bline-ctl.sh start' <<<\"\$1\"" _ "$OUT"
chk "smoke test answered through the router" has "smoke test: the model answered"
chk "no key -> refused at the router" has "no key -> refused (401)"
chk "no key -> 401, checked here too" bash -c "[ \$(curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:$((BP+10))/v1/models) = 401 ]"
chk "no sudo used on a run that needs none" test "$(calls sudo)" = 0
chk "the header file with the key is not left behind" test ! -e "$D/home/.bline/hdr"
chk "BLINE_HOME is private (700)" test "$(stat -c %a "$D/home/.bline")" = 700
A=$(authfile)
chk "router serves /v1/models with the key" bash -c "curl -fsS -m 5 -H @'$A' http://127.0.0.1:$((BP+10))/v1/models | grep -q qwen4-35b-a3b"
CTL="env BLINE_HOME=$D/home/.bline BLINE_TICK=1 BLINE_STAGGER=0 BLINE_STOP_WAIT=3 $RR/scripts/bline-ctl.sh"
chk "ctl status: all healthy" $CTL status
# kill copy2 hard: the supervisor must bring it back
pid=$(cat "$D/home/.bline/run/copy2.pid"); kill -9 -- "-$pid" 2>/dev/null || kill -9 "$pid"; sleep 0.5
chk "copy2 is down after kill" bash -c "! curl -fsS -m 2 http://127.0.0.1:$((BP+12))/health"
for _ in $(seq 1 15); do curl -fsS -m 2 http://127.0.0.1:$((BP+12))/health >/dev/null 2>&1 && break; sleep 1; done
chk "supervisor restarted copy2" curl -fsS -m 2 http://127.0.0.1:$((BP+12))/health
chk "router still answers after the restart" bash -c "curl -fsS -m 5 -H @'$A' http://127.0.0.1:$((BP+10))/v1/models"

# --- the web UI, router-served: several copies here, so /ui lives on the router's own port ---
for _ in $(seq 1 20); do curl -s -m 5 -H @"$A" -o "$W/e2e-ui.json" "http://127.0.0.1:$((BP+10))/ui/api/status" 2>/dev/null && python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if len(d.get("copies",[]))==2 and all(c.get("up") for c in d["copies"]) else 1)' "$W/e2e-ui.json" 2>/dev/null && break; sleep 1; done
chk "router /ui serves the dashboard shell: 200, the title, the security headers" bash -c "curl -s -m 5 -D '$W/e2e-ui.head' -o '$W/e2e-ui.body' 'http://127.0.0.1:$((BP+10))/ui' && head -1 '$W/e2e-ui.head' | grep -qE '^HTTP/[0-9.]+ 200' && grep -q '<title>B-Line' '$W/e2e-ui.body' && grep -qi '^content-security-policy:' '$W/e2e-ui.head' && grep -qi '^x-content-type-options: nosniff' '$W/e2e-ui.head' && grep -qi '^cache-control: no-store' '$W/e2e-ui.head'"
chk "router GET / redirects 302 to /ui" bash -c "curl -s -m 5 -D '$W/e2e-root.head' -o /dev/null 'http://127.0.0.1:$((BP+10))/' && head -1 '$W/e2e-root.head' | grep -qE '^HTTP/[0-9.]+ 302' && grep -qi '^location: /ui' '$W/e2e-root.head'"
chk "ctl ui prints router dashboard URL and key file path, never the key" bash -c "uout=\$($CTL ui) && grep -q 'http://127.0.0.1:$((BP+10))/ui' <<<\"\$uout\" && grep -q 'key file: $K' <<<\"\$uout\" && ! grep -qF \"\$(cat '$K')\" <<<\"\$uout\""
chk "router /ui/api/status without the key: 401 with a Bearer challenge" bash -c "code=\$(curl -s -m 5 -D '$W/e2e-ui401.head' -o /dev/null -w '%{http_code}' 'http://127.0.0.1:$((BP+10))/ui/api/status'); [ \$code = 401 ] && grep -qi '^www-authenticate: bearer' '$W/e2e-ui401.head'"
chk "router /ui/api/status with the key: schema 1, mode router, copy1 and copy2 up" bash -c "python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d[\"schema_version\"]==1 and d[\"mode\"]==\"router\" and {x[\"name\"]:x[\"up\"] for x in d[\"copies\"]}=={\"copy1\":True,\"copy2\":True} else 1)' '$W/e2e-ui.json'"
chk "router /ui/api/status: names the key file and the api base, never the key itself" bash -c "python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d[\"key_file_path\"]==sys.argv[2] and d[\"api_base_url\"]==\"http://127.0.0.1:%s/v1\" % sys.argv[3] else 1)' '$W/e2e-ui.json' '$K' $((BP+10))"
chk "the /ui shell and the status JSON never contain the key" bash -c "! grep -qF \"\$(cat '$K')\" '$W/e2e-ui.body' && ! grep -qF \"\$(cat '$K')\" '$W/e2e-ui.json'"
chk "the multi-copy layout: router line, no ui port, no UI process" bash -c "grep -q '^router $((BP+10))$' '$D/home/.bline/layout' && ! grep -q '^ui_port=' '$D/home/.bline/layout' && [ ! -e '$D/home/.bline/run/ui.pid' ]"
chk "the finished run says where the web UI is (the router's port)" has "Web UI  http://127.0.0.1:$((BP+10))/ui (or http://127.0.0.1:$((BP+10))/ ; enter the key from $D/home/.bline/api-key once; kept in this tab only)"
chk "the logs hint lists ui only when a UI process exists (none here)" hasnt '|ui|'

# a copy that dies right at its start: retried after a growing pause, not in a tight loop
touch "$D/crash"; pid=$(cat "$D/home/.bline/run/copy2.pid"); kill -9 -- "-$pid" 2>/dev/null || kill -9 "$pid"
for _ in $(seq 1 10); do grep -q 'copy2 is down (died within' "$D/home/.bline/logs/supervisor.log" && break; sleep 1; done
chk "a copy that dies at its start is retried after a pause (15 s, growing), not in a loop" grep -q "copy2 is down (died within 2s of its start, 1 time(s) in a row; next try in 15s" "$D/home/.bline/logs/supervisor.log"
rm -f "$D/crash"
inst_hf --yes --port $((BP+10))
chk "third run is idempotent: nothing fetched, built, baked again" bash -c "[ $RC = 0 ] && [ '$(calls get-neo)' = 1 ] && [ '$(calls bake)' = 1 ] && [ '$(calls build)' = 2 ] && [ \$(grep -c '^hf ' '$D/calls.log') = 2 ]"
chk "third run: copies kept answering (restarted with the same layout)" curl -fsS -m 2 http://127.0.0.1:$((BP+11))/health
$CTL stop >/dev/null 2>&1
chk "ctl stop: ports closed" bash -c "! curl -fsS -m 2 http://127.0.0.1:$((BP+10))/health && ! curl -fsS -m 2 http://127.0.0.1:$((BP+11))/health && ! curl -fsS -m 2 http://127.0.0.1:$((BP+12))/health"
$CTL start >/dev/null 2>&1; for _ in $(seq 1 20); do $CTL status >/dev/null 2>&1 && break; sleep 1; done
chk "ctl start brings everything back" $CTL status
n0=$(calls serve-); inst_hf --yes --port $((BP+10))
chk "rerun with nothing changed and every copy healthy: nothing restarted" bash -c "[ $RC = 0 ] && grep -q 'not restarted' <<<\"\$1\" && [ '$(calls serve-)' = '$n0' ]" _ "$OUT"
# a new layout on a rerun: the old copies and router are stopped first
inst_hf --yes --port $((BP+10)) --copies-of 1
chk "rerun with --copies-of 1: three 1-card copies run" bash -c "[ $RC = 0 ] && tail -n 3 '$D/calls.log' | grep -q '^serve-1card CARD=2 PORT=$((BP+13)) ' && curl -fsS -m 2 http://127.0.0.1:$((BP+13))/health"
WAIT=5 inst_hf --yes --port $((BP+10)) --cards 1
chk "rerun with --cards 1: the old router is stopped, single-port UI takes $BP+10 and copy1 takes $BP+11" bash -c "[ $RC = 0 ] && tail -n 1 '$D/calls.log' | grep -q '^serve-1card CARD=0 PORT=$((BP+11)) ' && curl -fsS -m 2 http://127.0.0.1:$((BP+10))/health && curl -fsS -m 2 http://127.0.0.1:$((BP+11))/health"
chk "rerun with --cards 1: copies of the old layout are gone" bash -c "! curl -fsS -m 2 http://127.0.0.1:$((BP+12))/health && ! curl -fsS -m 2 http://127.0.0.1:$((BP+13))/health && [ ! -e '$D/home/.bline/run/router.pid' ]"
chk "a single copy gets no XEN_OTHER_SERVER_OK" bash -c "tail -n 1 '$D/calls.log' | grep -q ' OK= '"
inst_hf --yes --port $((BP+10))
inst --uninstall --dry-run
chk "uninstall --dry-run lists what goes and keeps the models" bash -c "grep -q 'keep model files' <<<\"\$1\" && grep -q 'remove $D/neo-26.44.40734.8\|remove $D/home/neo-26.44.40734.8' <<<\"\$1\"" _ "$OUT"
chk "uninstall --dry-run changed nothing" bash -c "test -e '$D/home/.bline/layout' && test -e '$D/home/neo-26.44.40734.8'"
sup=$(cat "$D/home/.bline/run/supervisor.pid")
inst --uninstall --yes
chk "uninstall: servers stopped (router, both copies, supervisor)" bash -c "! curl -fsS -m 2 http://127.0.0.1:$((BP+10))/health && ! curl -fsS -m 2 http://127.0.0.1:$((BP+11))/health && ! curl -fsS -m 2 http://127.0.0.1:$((BP+12))/health && (! kill -0 $sup 2>/dev/null || grep -q '^State:[[:space:]]*Z' /proc/$sup/status 2>/dev/null)"
chk "uninstall: added driver folder, build dir, state, key removed" bash -c "[ ! -e '$D/home/neo-26.44.40734.8' ] && [ ! -e '$D/build' ] && [ ! -e '$D/home/.bline' ]"
chk "uninstall: model files kept (baked, source, drafter)" bash -c "[ -f '$D/home/models/qwen4-35b-a3b-w4/config.json' ] && [ -f '$D/home/models-src/Qwen4-35B-A3B/config.json' ] && [ -f '$D/home/models-src/Qwen4-35B-A3B-Dflash2/model.safetensors' ]"

echo "== the web UI: single-port default; --ui-port split override; --no-ui starts none; uninstall stops it"
machine ui1 1; K=$D/home/.bline/api-key; inst_hf --yes --port $((BP+140))
chk "single copy: the run completes" bash -c "[ $RC = 0 ]"
chk "single copy: the summary points at the single-port UI on --port" has "Web UI  http://127.0.0.1:$((BP+140))/ui (or http://127.0.0.1:$((BP+140))/ ; enter the key from $D/home/.bline/api-key once; kept in this tab only)"
chk "single copy: the layout records single-port ui_port=--port, copy1 on --port+1, and no router line" bash -c "grep -q '^ui_port=$((BP+140))$' '$D/home/.bline/layout' && grep -q '^copy copy1 0 $((BP+141))' '$D/home/.bline/layout' && ! grep -q '^router ' '$D/home/.bline/layout'"
chk "single copy: the logs hint lists ui" has '|ui|'
A2=$(authfile)
code=000; for _ in $(seq 1 30); do code=$(curl -s -m 3 -o "$W/ui1.body" -w '%{http_code}' "http://127.0.0.1:$((BP+140))/ui"); [ "$code" = 200 ] && break; sleep 1; done
chk "single copy: GET / redirects 302 to /ui on --port" bash -c "curl -s -m 5 -D '$W/ui1-root.head' -o /dev/null 'http://127.0.0.1:$((BP+140))/' && head -1 '$W/ui1-root.head' | grep -qE '^HTTP/[0-9.]+ 302' && grep -qi '^location: /ui' '$W/ui1-root.head'"
chk "single copy: /ui answers on --port (200, the title)" bash -c "[ $code = 200 ] && grep -q '<title>B-Line' '$W/ui1.body'"
chk "single copy: /v1/models works on the same port as /ui" bash -c "curl -fsS -m 5 -H @'$A2' 'http://127.0.0.1:$((BP+140))/v1/models' | grep -q qwen4-35b-a3b"
chk "single copy: /ui/api/status is 401 without the key, 200 with it, mode single, api_base on --port" bash -c "[ \$(curl -s -m 5 -o /dev/null -w '%{http_code}' 'http://127.0.0.1:$((BP+140))/ui/api/status') = 401 ] && [ \$(curl -s -m 5 -H @'$A2' -o '$W/ui1.json' -w '%{http_code}' 'http://127.0.0.1:$((BP+140))/ui/api/status') = 200 ] && python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d[\"mode\"]==\"single\" and d[\"api_base_url\"]==\"http://127.0.0.1:%s/v1\" % sys.argv[2] else 1)' '$W/ui1.json' $((BP+140))"
chk "single copy: the supervisor runs the UI (pid file, log line, ui.log)" bash -c "[ -s '$D/home/.bline/run/ui.pid' ] && kill -0 \$(cat '$D/home/.bline/run/ui.pid') 2>/dev/null && grep -q 'started ui (port' '$D/home/.bline/logs/supervisor.log' && [ -e '$D/home/.bline/logs/ui.log' ]"
chk "single copy: ctl status points at the single-port API + dashboard" bash -c "env BLINE_HOME='$D/home/.bline' BLINE_TICK=1 BLINE_STAGGER=0 '$RR/scripts/bline-ctl.sh' status | grep -q 'the one to use (API + web dashboard: http://127.0.0.1:$((BP+140))/ui)'"
chk "single copy: ctl ui prints single-port URL and key file path, never the key" bash -c "uout=\$(env BLINE_HOME='$D/home/.bline' '$RR/scripts/bline-ctl.sh' ui) && grep -q 'http://127.0.0.1:$((BP+140))/ui' <<<\"\$uout\" && grep -q 'key file: $K' <<<\"\$uout\" && ! grep -qF \"\$(cat '$K')\" <<<\"\$uout\""
chk "single copy: the UI shell and the status JSON never contain the key" bash -c "! grep -qF \"\$(cat '$K')\" '$W/ui1.body' && ! grep -qF \"\$(cat '$K')\" '$W/ui1.json'"
inst --uninstall --yes
chk "uninstall stops the UI too: its port closes and .bline is gone" bash -c "! curl -fsS -m 2 'http://127.0.0.1:$((BP+140))/ui' && ! curl -fsS -m 2 'http://127.0.0.1:$((BP+141))/health' && [ ! -e '$D/home/.bline' ]"
machine uisplit 1; K=$D/home/.bline/api-key; inst_hf --yes --port $((BP+144)) --ui-port $((BP+146))
chk "explicit --ui-port override: copy1 keeps --port, UI listens on loopback --ui-port" bash -c "[ $RC = 0 ] && grep -q '^ui_port=$((BP+146))$' '$D/home/.bline/layout' && grep -q '^copy copy1 0 $((BP+144))' '$D/home/.bline/layout' && env BLINE_HOME='$D/home/.bline' '$RR/scripts/bline-ctl.sh' status | grep -q 'the web dashboard: http://127.0.0.1:$((BP+146))/ui (loopback only)'"
code=000; for _ in $(seq 1 30); do code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$((BP+146))/ui"); [ "$code" = 200 ] && break; sleep 1; done
chk "explicit --ui-port override: /ui answers 200 on --ui-port" test "$code" = 200
inst --uninstall --yes
machine uino 1; inst_hf --yes --port $((BP+142)) --no-ui
chk "--no-ui single copy: RC 0, the copy serves directly on --port, no UI process, no ui_port and no no_ui line" bash -c "[ $RC = 0 ] && curl -fsS -m 5 'http://127.0.0.1:$((BP+142))/health' >/dev/null && [ ! -e '$D/home/.bline/run/ui.pid' ] && ! grep -q '^ui_port=' '$D/home/.bline/layout' && ! grep -q '^no_ui=1' '$D/home/.bline/layout'"
chk "--no-ui: nothing listens where a UI would be, and ctl ui exits non-zero" bash -c "! curl -fsS -m 2 'http://127.0.0.1:$((BP+143))/ui' && ! env BLINE_HOME='$D/home/.bline' '$RR/scripts/bline-ctl.sh' ui >/dev/null 2>&1"
chk "--no-ui: neither the summary nor the logs hint mention the web UI" bash -c "! grep -qF 'Web UI' <<<\"\$1\" && ! grep -qF '|ui|' <<<\"\$1\"" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1

machine pr 2; BLINE_PROBE_CMD="printf 'card 0: x\n'" inst_hf --yes --port $((BP+50))
chk "probe without PCI addresses: warned, PCI order used, still serves" bash -c "[ $RC = 0 ] && grep -q 'xenithium-probe gave no PCI addresses (it shows 1 device(s))' <<<\"\$1\"" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
echo "== sha mismatch stops; --purge-models; existing files are not removed"
machine sha 1; echo "0000000000000000000000000000000000000000000000000000000000000000  model-00001-of-00002.safetensors" > "$D/data/qwen4-35b-a3b.sha256"
inst_hf --yes --port $((BP+20))
chk "wrong sha256 stops with what to do" bash -c "[ $RC != 0 ] && grep -q 'does not match its sha256\|do(es)\? not match\|a file does not match its sha256' <<<\"\$1\"" _ "$OUT"
machine one 1; inst_hf --yes --port $((BP+30))
chk "1-card real run: single copy behind single-port UI, smoke test ok" bash -c "[ $RC = 0 ] && grep -q 'web UI + API proxy is up (port $((BP+30)); single-port)' <<<\"\$1\" && grep -q 'smoke test: the model answered' <<<\"\$1\"" _ "$OUT"
chk "1-card run: serve-1card CARD=0 on internal port $((BP+31))" grep -q "^serve-1card CARD=0 PORT=$((BP+31)) " "$D/calls.log"
mkdir -p "$D/home/keepme"; : > "$D/home/keepme/mine"
inst --uninstall --yes --purge-models
chk "purge: downloaded and baked model files removed" bash -c "[ ! -e '$D/home/models-src/Qwen4-35B-A3B' ] && [ ! -e '$D/home/models/qwen4-35b-a3b-w4' ] && [ ! -e '$D/home/models-src/Qwen4-35B-A3B-Dflash2' ]"
chk "purge: nothing else of the user's touched" test -e "$D/home/keepme/mine"
machine own 1; mkdir -p "$D/home/my"; ( cd "$D/home/my"; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B --local-dir bf; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B-Dflash2 --local-dir dr )
inst --yes --port $((BP+40)) --model-dir "$D/home/my"; inst --uninstall --yes --purge-models
chk "files given with --model-dir are never deleted, even with --purge-models" bash -c "[ -f '$D/home/my/bf/config.json' ] && [ -f '$D/home/my/dr/model.safetensors' ]"
chk "own files: the BF16 source was baked, not downloaded" bash -c "[ \$(grep -c '^hf ' '$D/calls.log') = 0 ] && grep -q '^bake SRC=$D/home/my/bf ' '$D/calls.log'"
machine sha2 1; echo "0000000000000000000000000000000000000000000000000000000000000000  model-00001-of-00002.safetensors" > "$D/data/qwen4-35b-a3b.sha256"
inst_hf --yes --port $((BP+20)); inst_hf --yes --port $((BP+20))
chk "wrong sha256, run again without fixing: stops again, nothing baked" bash -c "[ $RC != 0 ] && grep -q 'does not match its sha256' <<<\"\$1\" && [ '$(calls bake)' = 0 ]" _ "$OUT"

echo "== card numbers, hosts, pid files, clocks, disk, guards"
# another Intel GPU first in Level Zero order: the copies must get the Level Zero numbers of the B70s
machine igpu 3
BLINE_PROBE_CMD="$(declare -f probe_out); probe_out 0000:00:02.0 0000:03:00.0 0000:04:00.0 0000:05:00.0" inst_hf --yes --port $((BP+60))
chk "iGPU seen by Level Zero first: copies use Level Zero numbers 1,2 and 3 (matched by PCI address)" bash -c "[ $RC = 0 ] && grep -q '^serve-2card CARDS=1,2 PORT=$((BP+61)) ' '$D/calls.log' && grep -q '^serve-1card CARD=3 PORT=$((BP+62)) ' '$D/calls.log' && grep -q 'numbers the cards differently' <<<\"\$1\"" _ "$OUT"
chk "cards with peer access: no warning" hasnt "cannot reach each other"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
machine nopeer 2
BLINE_PROBE_CMD="PEER=no; $(declare -f probe_out); probe_out 0000:03:00.0 0000:04:00.0" inst_hf --yes --port $((BP+66))
chk "a 2-card copy whose cards have no peer access: warned, with the way out" bash -c "grep -q 'copy1: cards 0,1 cannot reach each other' <<<\"\$1\" && grep -q -- '--copies-of 1 avoids it' <<<\"\$1\"" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
machine nol0 2
BLINE_PROBE_CMD="$(declare -f probe_out); probe_out 0000:03:00.0" WAIT=5 inst_hf --yes --port $((BP+64))
chk "a card Level Zero does not see: stops before serving, names its PCI address" bash -c "[ $RC != 0 ] && grep -q 'Level Zero does not see the card(s) at 0000:04:00.0' <<<\"\$1\" && ! grep -q '^serve-' '$D/calls.log'" _ "$OUT"
# --host: behind a router the copies stay on 127.0.0.1; a single copy listens on the host itself
machine host3 3; inst_hf --yes --port $((BP+70)) --host 127.0.0.2
chk "--host 127.0.0.2, 3 cards: router on 127.0.0.2, copies on 127.0.0.1, smoke test ok" bash -c "[ $RC = 0 ] && curl -fsS -m 2 http://127.0.0.2:$((BP+70))/health && ! grep '^serve-' '$D/calls.log' | grep -qv ' HOST=127.0.0.1 ' && grep -q 'smoke test: the model answered' <<<\"\$1\"" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
machine host1 1; inst_hf --yes --port $((BP+74)) --host 127.0.0.2
chk "--host 127.0.0.2, 1 card: single-port UI listens on 127.0.0.2 and copy1 stays on 127.0.0.1" bash -c "[ $RC = 0 ] && curl -fsS -m 2 http://127.0.0.2:$((BP+74))/health && grep -q '^serve-1card CARD=0 PORT=$((BP+75)) HOST=127.0.0.1 ' '$D/calls.log'" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
machine hostany1 1; inst --dry-run --port $((BP+78)) --host 0.0.0.0
chk "--host 0.0.0.0, 1 card (dry-run): single-port UI listens on 0.0.0.0 and copy1 stays on 127.0.0.1" bash -c "[ $RC = 0 ] && grep -q 'copy1: CARD=0 PORT=$((BP+79)) HOST=127.0.0.1 ' <<<\"\$1\" && grep -q 'bline-ui.py --listen 0.0.0.0:$((BP+78)) --backend http://127.0.0.1:$((BP+79)) ' <<<\"\$1\"" _ "$OUT"
inst --dry-run --port $((BP+78)) --host 0.0.0.0 --ui-port $((BP+79))
chk "--host 0.0.0.0, 1 card with explicit --ui-port (dry-run): copy1 on 0.0.0.0, UI on 127.0.0.1" bash -c "[ $RC = 0 ] && grep -q 'copy1: CARD=0 PORT=$((BP+78)) HOST=0.0.0.0 ' <<<\"\$1\" && grep -q 'bline-ui.py --listen 127.0.0.1:$((BP+79)) --backend http://127.0.0.1:$((BP+78)) ' <<<\"\$1\"" _ "$OUT"
# pid files that name someone else's process (after a reboot pids are reused): never signalled
machine stale 1; inst_hf --yes --port $((BP+76)); BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
setsid sleep 300 </dev/null >/dev/null 2>&1 & other=$!; sleep 0.3
echo "$other" > "$D/home/.bline/run/supervisor.pid"; echo "$other" > "$D/home/.bline/run/copy1.pid"
BLINE_HOME=$D/home/.bline BLINE_STOP_WAIT=2 "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
chk "bline-ctl stop never signals a process that is not ours (stale pid files)" kill -0 "$other"
echo "$other" > "$D/home/.bline/run/supervisor.pid"
chk "a stale supervisor pid file does not count as running" bash -c "env BLINE_HOME='$D/home/.bline' '$RR/scripts/bline-ctl.sh' status | grep -q 'supervisor: not running'"
inst_hf --yes --port $((BP+76))
chk "install with a stale pid file: not mistaken for running, the unrelated process lives" bash -c "[ $RC = 0 ] && kill -0 $other"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1; kill "$other" 2>/dev/null
# card clocks: only the cards in use (drm numbers do not follow PCI order)
CLOCKS=1 machine clk 3; inst --dry-run --port $BP --cards 2
chk "clocks: planned for the 2 cards in use only (4 clock folders), not all 3" has "in 4 clock folder(s) of the 2 card(s)"
mkdir -p "$D/home/.bline"; echo "done:checks" > "$D/home/.bline/state"
printf '%s\n' "$D/sys/class/drm/card1/device/tile0/gt0/freq0/min_freq 1200" '/tmp/evil/min_freq 1200' "$D/sys/a/min_freq 12;reboot" "$D/sys/../etc/x/min_freq 1" > "$D/home/.bline/clocks.saved"
echo powersave > "$D/home/.bline/aspm.saved"
inst --uninstall --dry-run
chk "uninstall: clocks restored only from valid lines (sysfs min_freq, a number), via sudo tee" bash -c "grep -q 'restore $D/sys/class/drm/card1/device/tile0/gt0/freq0/min_freq to 1200' <<<\"\$1\" && [ \$(grep -c 'skipped a bad line' <<<\"\$1\") = 3 ] && grep -q 'restore the PCIe power policy to powersave' <<<\"\$1\"" _ "$OUT"
# disk: a download that stopped half way counts what it already has
machine dsk 2; DISK=193 inst --dry-run --port $BP
chk "disk: 193 GiB free and nothing downloaded yet: stops (needs about 194)" bash -c "[ $RC != 0 ] && grep -q 'GiB are needed' <<<\"\$1\"" _ "$OUT"
mkdir -p "$D/home/models-src/Qwen4-35B-A3B"; fallocate -l 1G "$D/home/models-src/Qwen4-35B-A3B/model-00001-of-00033.safetensors" 2>/dev/null || head -c 1073741824 /dev/zero > "$D/home/models-src/Qwen4-35B-A3B/model-00001-of-00033.safetensors"
DISK=193 inst --dry-run --port $BP
chk "disk: the same with 1 GiB already downloaded: resumes (the part on disk is counted)" bash -c "[ $RC = 0 ] && grep -q 'disk: enough room' <<<\"\$1\"" _ "$OUT"
rm -rf "$D/home/models-src"
# the bake never writes into a folder that holds another model
machine mo 1; mkdir -p "$D/home/models/qwen4-35b-a3b-w4"; echo '{"architectures":["LlamaForCausalLM"]}' > "$D/home/models/qwen4-35b-a3b-w4/config.json"
inst --dry-run --port $BP
chk "the bake target holds another model: stops before anything" bash -c "[ $RC != 0 ] && grep -q 'holds another model' <<<\"\$1\"" _ "$OUT"
# a download cut half way is still removed by --uninstall --purge-models
machine part 1; touch "$D/hf-fail"; inst_hf --yes --port $((BP+78))
chk "a download cut half way stops the run" bash -c "[ $RC != 0 ] && [ -e '$D/home/models-src/Qwen4-35B-A3B/part.incomplete' ]"
inst --uninstall --yes --purge-models
chk "...and --uninstall --purge-models removes the half-done download too" test ! -e "$D/home/models-src/Qwen4-35B-A3B"
# your own models/qwen4-35b-a3b.env: kept before the first start, put back by --uninstall
machine envb 1; echo "MINE=1" > "$RR/models/qwen4-35b-a3b.env"; inst_hf --yes --port $((BP+80))
chk "your models/qwen4-35b-a3b.env is kept as .before-bline" bash -c "[ $RC = 0 ] && grep -qx MINE=1 '$RR/models/qwen4-35b-a3b.env.before-bline'"
echo "SERVE=1" > "$RR/models/qwen4-35b-a3b.env"   # what a serve script writes
inst --uninstall --yes
chk "--uninstall puts your models/qwen4-35b-a3b.env back" bash -c "grep -qx MINE=1 '$RR/models/qwen4-35b-a3b.env' && [ ! -e '$RR/models/qwen4-35b-a3b.env.before-bline' ]"
rm -f "$RR/models/qwen4-35b-a3b.env"
# guards
machine root 1; printf '#!/bin/sh\n[ "$1" = -u ] && echo 0 || /usr/bin/id "$@"\n' > "$D/bin/id"; chmod +x "$D/bin/id"; inst --dry-run --port $BP
chk "run as root: refused (it asks for sudo itself)" bash -c "[ $RC = 2 ] && grep -q 'not as root' <<<\"\$1\"" _ "$OUT"
rm -f "$D/bin/id"
OUT=$(env HOME="$D/home" BLINE_HOME="$D/home" "$RR/scripts/install.sh" --dry-run 2>&1 </dev/null); RC=$?
chk "BLINE_HOME=\$HOME: refused" bash -c "[ $RC = 2 ] && grep -q 'use a folder of its own' <<<\"\$1\"" _ "$OUT"
mkdir -p "$D/home/notours/logs"; : > "$D/home/notours/logs/keep"
OUT=$(env HOME="$D/home" BLINE_HOME="$D/home/notours" "$RR/scripts/install.sh" --uninstall --yes 2>&1 </dev/null); RC=$?
chk "uninstall with a BLINE_HOME that holds no B-Line state: removes nothing" bash -c "[ $RC = 0 ] && [ -e '$D/home/notours/logs/keep' ]"
machine srvenv 1; echo "XEN_PORT=1" > "$RR/server.env"; inst --dry-run --port $BP; rm -f "$RR/server.env"
chk "a server.env in the repo: said that the copies do not use it" has "server.env is not used by the B-Line copies"
SPILLG=off machine sp 1; SPILLG=off inst --dry-run --port $BP
chk "BLINE_SPILL_GIB=off: no KV spill flags" bash -c "grep -q 'KV spill: off' <<<\"\$1\" && ! grep -q -- '--kv-spill-dir' <<<\"\$1\"" _ "$OUT"
machine nohdr 1; LIBS="libze_loader.so.1" inst --dry-run --port $BP
chk "system Level Zero loader without its headers (no libze-dev): the loader is built" has "build-ze-loader.sh"
# clocks for real on the fake sysfs (the fake sudo carries out "tee" into the fake machine only)
CLOCKS=1 machine clk2 2; inst_hf --yes --sudo --port $((BP+84))
mins() { cat "$D"/sys/bus/pci/devices/*/tile0/gt*/freq0/min_freq | sort -u | tr '\n' ' '; }
chk "--sudo: min clock = max clock on both cards, old values kept, PCIe policy performance" bash -c "[ $RC = 0 ] && [ '$(mins)' = '2800 ' ] && [ \$(wc -l < '$D/home/.bline/clocks.saved') = 4 ] && ! grep -qv ' 1200$' '$D/home/.bline/clocks.saved' && grep -qx performance '$D/sys/module/pcie_aspm/parameters/policy' && grep -qx default '$D/home/.bline/aspm.saved'"
inst_hf --yes --sudo --port $((BP+84))
chk "rerun: clocks already at maximum, nothing written" bash -c "grep -q 'already at their maximum' <<<\"\$1\" && [ \$(grep -c '^sudo tee' '$D/calls.log') = 5 ]" _ "$OUT"
for f in "$D"/sys/bus/pci/devices/*/tile0/gt*/freq0/min_freq; do echo 1200 > "$f"; done   # a reboot
inst_hf --yes --sudo --port $((BP+84))
chk "after a reboot: clocks set again, the saved old values not overwritten" bash -c "[ '$(mins)' = '2800 ' ] && [ \$(wc -l < '$D/home/.bline/clocks.saved') = 4 ] && ! grep -qv ' 1200$' '$D/home/.bline/clocks.saved'"
# bline-ctl stop / restore-clocks (issue 6): a plain stop keeps the clocks raised and says so; --restore-clocks puts them back
ctl() { OUT=$(env HOME="$D/home" BLINE_HOME="$D/home/.bline" BLINE_SYSFS="$D/sys" BLINE_STOP_WAIT=2 PATH="$D/bin:$PATH" FAKE_CALLS="$D/calls.log" "$RR/scripts/bline-ctl.sh" "$@" 2>&1 </dev/null); RC=$?; }
mkdir -p "$D/home/.bline/run"
ctl stop
chk "ctl stop: clocks still raised, and it says how to put them back" bash -c "[ $RC = 0 ] && [ '$(mins)' = '2800 ' ] && grep -q 'minimum clocks are still raised' <<<\"\$1\" && grep -q 'restore-clocks' <<<\"\$1\"" _ "$OUT"
ctl stop --restore-clocks
chk "ctl stop --restore-clocks: min clocks and PCIe policy back, saved files used up" bash -c "[ $RC = 0 ] && [ '$(mins)' = '1200 ' ] && grep -qx default '$D/sys/module/pcie_aspm/parameters/policy' && [ ! -e '$D/home/.bline/clocks.saved' ] && [ ! -e '$D/home/.bline/aspm.saved' ]"
ctl restore-clocks
chk "ctl restore-clocks with nothing saved: says so, exit 0" bash -c "[ $RC = 0 ] && grep -q 'nothing to restore' <<<\"\$1\"" _ "$OUT"
printf '%s\n' '/tmp/evil/min_freq 1200' > "$D/home/.bline/clocks.saved"; ctl restore-clocks
chk "ctl restore-clocks: a line outside sysfs is skipped, never written" bash -c "grep -q 'skipped a bad line' <<<\"\$1\" && ! grep -q '/tmp/evil' '$D/calls.log'" _ "$OUT"
rm -f "$D/home/.bline/clocks.saved"
inst --uninstall --yes --sudo
chk "uninstall --sudo: clocks and PCIe policy back to the old values" bash -c "[ '$(mins)' = '1200 ' ] && grep -qx default '$D/sys/module/pcie_aspm/parameters/policy'"
# --model-dir files of another revision: a warning, the install goes on
machine rev 1; mkdir -p "$D/home/my"; ( cd "$D/home/my"; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B --local-dir bf; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B-Dflash2 --local-dir dr )
echo "x" >> "$D/home/my/bf/model-00002-of-00002.safetensors"
inst --yes --port $((BP+86)) --model-dir "$D/home/my"
chk "--model-dir files that differ from the pinned revision: warned, the install goes on" bash -c "[ $RC = 0 ] && grep -q 'differ from revision 849378c8db0d' <<<\"\$1\"" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
# the PCIe policy write refused (no kernel permission): clear message, optional, the install goes on
FAKE_SYSFS_EPERM=1 CLOCKS=1 machine clk3 2; FAKE_SYSFS_EPERM=1 inst_hf --yes --sudo --port $((BP+85))
chk "PCIe policy write refused: says what it needs (root) and that it is optional, install continues" bash -c "[ $RC = 0 ] && grep -q 'could not set the PCIe power policy (tee: .*Operation not permitted)' <<<\"\$1\" && grep -q 'This setting is optional: it needs root write access' <<<\"\$1\" && grep -q 'serves without it' <<<\"\$1\"" _ "$OUT"
# bline-ctl refuses to start a server without its key; stop works without a layout
machine nokey 1; inst_hf --yes --port $((BP+88)); BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
: > "$D/home/.bline/api-key"; OUT=$(BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" start 2>&1); RC=$?
chk "bline-ctl start with an empty key file: refused (a server must never run without the key)" bash -c "[ $RC != 0 ] && grep -q 'missing or empty' <<<\"\$1\"" _ "$OUT"
rm -f "$D/home/.bline/layout"; OUT=$(BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop 2>&1); RC=$?
chk "bline-ctl stop without a layout: works from the pid files" bash -c "[ $RC = 0 ] && grep -q stopped <<<\"\$1\"" _ "$OUT"
chk "the fake sudo was never asked for anything but tee into a fake machine" bash -c "! grep -rh '^sudo ' '$W'/*/calls.log 2>/dev/null | grep -qv '^sudo tee '"

echo "== --pci, busy cards, --share-host, --no-serve, several --model-dir"
machine pci4 4; inst --dry-run --port $BP --pci 05:00.0,0000:03:00.0
chk "--pci: exactly the cards given, in that order (PCI places 2,0: one 2-card copy behind single-port UI)" bash -c "grep -q 'using 2 of the 4 cards (--pci, in this order): 0000:05:00.0 0000:03:00.0' <<<\"\$1\" && grep -q 'copy1: card(s) 2,0  port $((BP+1))' <<<\"\$1\" && grep -q 'web ui + api: port $BP' <<<\"\$1\" && ! grep -q 'copy2' <<<\"\$1\"" _ "$OUT"
inst --dry-run --port $BP --pci 06:00.0,04:00.0 --copies-of 1
chk "--pci --copies-of 1: two 1-card copies on the given cards behind the router" bash -c "grep -q 'copy1: card(s) 3  port $((BP+1))' <<<\"\$1\" && grep -q 'copy2: card(s) 1  port $((BP+2))' <<<\"\$1\" && grep -q 'router: port $BP' <<<\"\$1\"" _ "$OUT"
inst --dry-run --port $BP --pci 09:00.0
chk "--pci with an address that is not a B70 / B65 / B60: stops, names it" bash -c "[ $RC != 0 ] && grep -q -- '--pci 0000:09:00.0: no Arc Pro B70 / B65 / B60 at that address' <<<\"\$1\"" _ "$OUT"
inst --dry-run --pci c3
chk "--pci with something that is not a PCI address: refused" bash -c "[ $RC = 2 ] && grep -q 'is not a PCI address' <<<\"\$1\"" _ "$OUT"
inst --dry-run --pci 03:00.0,03:00.0
chk "--pci with a card twice: refused" bash -c "[ $RC = 2 ] && grep -q 'listed twice' <<<\"\$1\"" _ "$OUT"
inst --dry-run --pci 03:00.0 --cards 1
chk "--pci with --cards: refused" bash -c "[ $RC = 2 ] && grep -q 'not both' <<<\"\$1\"" _ "$OUT"
# render nodes (reverse PCI order): 03 -> renderD131, 04 -> 130, 05 -> 129, 06 -> 128
# with --pci / --share-host the card numbers must come from the probe (never guessed): a fake probe of this machine
BLINE_PROBE_CMD="PROBE_LOG=/dev/null; $(declare -f probe_out probe_mask); probe_mask 0000:03:00.0 0000:04:00.0 0000:05:00.0 0000:06:00.0"
RENDER=1 machine busy4 4; hold "$D/dev/dri/renderD130"; H1=$HP
inst_hf --yes --port $((BP+90)) --pci 04:00.0,05:00.0
chk "a card another program has open: stops in the checks, names the card and the pid, nothing fetched" bash -c "[ $RC != 0 ] && grep -q 'card(s) in use by another program: 0000:04:00.0 (pid $H1 sleep)' <<<\"\$1\" && [ '$(calls get-neo)' = 0 ]" _ "$OUT"
inst_hf --yes --port $((BP+90)) --pci 04:00.0,05:00.0 --no-serve
chk "--no-serve: a busy card is only warned about; steps 1-5 run; nothing is started" bash -c "[ $RC = 0 ] && grep -q 'it has to be sorted out before you serve' <<<\"\$1\" && grep -q 'Stopped before serving (--no-serve)' <<<\"\$1\" && grep -qx done:bake '$D/home/.bline/state' && ! grep -q '^serve-' '$D/calls.log' && [ ! -e '$D/home/.bline/layout' ]" _ "$OUT"
chk "--no-serve: built, model found or fetched, baked (one call each)" bash -c "[ '$(calls build)' = 1 ] && [ '$(calls bake)' = 1 ] && [ '$(calls get-neo)' = 1 ]"
inst_hf --yes --port $((BP+90)) --pci 04:00.0,05:00.0
chk "serving while the card is still busy: stops again" bash -c "[ $RC != 0 ] && grep -q 'in use by another program' <<<\"\$1\" && ! grep -q '^serve-' '$D/calls.log'" _ "$OUT"
kill "$H1"; wait "$H1" 2>/dev/null
inst_hf --yes --port $((BP+90)) --pci 04:00.0,05:00.0
chk "card free again: serves on the given cards, nothing built or baked again" bash -c "[ $RC = 0 ] && grep -q '^serve-2card CARDS=1,2 PORT=$((BP+91)) ' '$D/calls.log' && [ '$(calls build)' = 1 ] && [ '$(calls bake)' = 1 ] && grep -q 'smoke test: the model answered' <<<\"\$1\"" _ "$OUT"
chk "the layout names each copy's render nodes" grep -qxF "copy copy1 1,2 $((BP+91)) $D/dev/dri/renderD130,$D/dev/dri/renderD129" "$D/home/.bline/layout"
hold "$D/dev/dri/renderD130" "$D/home/.bline:copy1"; inst_hf --yes --port $((BP+90)) --pci 04:00.0,05:00.0
chk "a card open in one of our own copies is not 'busy' (rerun with the copies up)" bash -c "[ $RC = 0 ] && ! grep -q 'in use by another program' <<<\"\$1\"" _ "$OUT"
kill "$HP"; BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
# another program on another card: needs --share-host
hold "$D/dev/dri/renderD128"; H2=$HP
inst_hf --yes --port $((BP+92)) --pci 04:00.0,05:00.0
chk "another program on another card, no --share-host: stops and points to --share-host" bash -c "[ $RC != 0 ] && grep -q 'other GPU programs run on this machine (pid $H2 (sleep))' <<<\"\$1\" && grep -q 'pass --share-host' <<<\"\$1\"" _ "$OUT"
inst_hf --yes --port $((BP+92)) --pci 04:00.0,05:00.0 --share-host
chk "--share-host: warned (what is shared, what can happen), serves on its own cards" bash -c "[ $RC = 0 ] && grep -q -- '--share-host: other GPU programs run on this machine (pid $H2 (sleep))' <<<\"\$1\" && grep -q 'a card or PCIe fault can stop every program' <<<\"\$1\" && grep -q 'smoke test: the model answered' <<<\"\$1\"" _ "$OUT"
chk "--share-host: the single copy starts with XEN_OTHER_SERVER_OK=1, the layout says share_host=1" bash -c "tail -n 1 '$D/calls.log' | grep -q '^serve-2card CARDS=1,2 PORT=$((BP+93)) .* OK=1 ' && grep -qx share_host=1 '$D/home/.bline/layout'"
CTLB="env BLINE_HOME=$D/home/.bline BLINE_TICK=1 BLINE_STAGGER=0 BLINE_QUICK_DEATH=2 BLINE_STOP_WAIT=3 $RR/scripts/bline-ctl.sh"
$CTLB stop >/dev/null 2>&1; hold "$D/dev/dri/renderD129"; H3=$HP; $CTLB start >/dev/null 2>&1
for _ in $(seq 1 10); do grep -q 'copy1 not started' "$D/home/.bline/logs/supervisor.log" 2>/dev/null && break; sleep 0.5; done
chk "bline-ctl: a copy is not started while another program has its card open (supervisor log names the pid)" bash -c "grep -q 'copy1 not started: its card(s) are open in another program (pid $H3 sleep' '$D/home/.bline/logs/supervisor.log' && ! curl -fsS -m 2 http://127.0.0.1:$((BP+93))/health"
$CTLB stop >/dev/null 2>&1; kill "$H2" "$H3" 2>/dev/null
# a xenithium-server B-Line did not start (a process named xenithium-serve)
RENDER=1 machine xs 3; mkdir -p "$W/xs-bin"; cp "$(command -v sleep)" "$W/xs-bin/xenithium-serve"; "$W/xs-bin/xenithium-serve" 300 & XS=$!; echo "$XS" >> "$W/holders.pid"; sleep 0.3
inst_hf --yes --port $((BP+94))
chk "another xenithium-server, no --share-host: stops before anything" bash -c "[ $RC != 0 ] && grep -q 'other GPU programs run on this machine (pid $XS (xenithium-serve))' <<<\"\$1\" && [ '$(calls get-neo)' = 0 ]" _ "$OUT"
BLINE_PROBE_CMD="PROBE_LOG=/dev/null; $(declare -f probe_out probe_mask); probe_mask 0000:03:00.0 0000:04:00.0 0000:05:00.0" inst_hf --yes --port $((BP+94)) --share-host
chk "another xenithium-server with --share-host: both copies start with XEN_OTHER_SERVER_OK=1" bash -c "[ $RC = 0 ] && grep '^serve-2card CARDS=0,1 ' '$D/calls.log' | grep -q ' OK=1 ' && grep '^serve-1card CARD=2 ' '$D/calls.log' | grep -q ' OK=1 '" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1; kill "$XS" 2>/dev/null
# --no-serve: a busy port is a warning
unset BLINE_PROBE_CMD
machine nsp 1; ( python3 -I -m http.server $BP --bind 127.0.0.1 >/dev/null 2>&1 & echo $! > "$W/busy.pid" )
for _ in $(seq 1 50); do (exec 3<>"/dev/tcp/127.0.0.1/$BP") 2>/dev/null && break; sleep 0.1; done; inst_hf --yes --no-serve --port $BP
chk "--no-serve: a busy port is only warned about" bash -c "[ $RC = 0 ] && grep -q 'port(s) $BP already in use' <<<\"\$1\" && grep -q 'Stopped before serving' <<<\"\$1\"" _ "$OUT"
kill "$(cat "$W/busy.pid")" 2>/dev/null; rm -f "$W/busy.pid"
# --model-dir more than once
machine md2 2; mkdir -p "$D/home/a" "$D/home/b"
( cd "$D/home/a"; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B --local-dir bf ); ( cd "$D/home/b"; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B-Dflash2 --local-dir dr )
inst --dry-run --port $BP --model-dir "$D/home/a" --model-dir "$D/home/b"
chk "--model-dir twice: the source in one folder, the drafter in the other, no download" bash -c "grep -q 'BF16 source found: $D/home/a/bf' <<<\"\$1\" && grep -q 'drafter: found $D/home/b/dr' <<<\"\$1\" && ! grep -q 'will download' <<<\"\$1\"" _ "$OUT"
# --pci: the probe looks at the chosen cards only when the PCI order guess holds; else at every card
machine pm 4; PROBE_LOG=$D/probe.log
BLINE_PROBE_CMD="PROBE_LOG=$PROBE_LOG; $(declare -f probe_out probe_mask); probe_mask 0000:03:00.0 0000:04:00.0 0000:05:00.0 0000:06:00.0" inst_hf --yes --port $((BP+96)) --pci 06:00.0,04:00.0
chk "--pci: probe run with ZE_AFFINITY_MASK=1,3 only (the other cards not opened), copy on Level Zero 3,1" bash -c "[ $RC = 0 ] && [ \"\$(cat '$PROBE_LOG')\" = 1,3 ] && grep -q '^serve-2card CARDS=3,1 PORT=$((BP+97)) ' '$D/calls.log' && grep -q 'the other cards were not opened' <<<\"\$1\"" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
machine pm2 4; PROBE_LOG=$D/probe.log
BLINE_PROBE_CMD="PROBE_LOG=$PROBE_LOG; $(declare -f probe_out probe_mask); probe_mask 0000:00:02.0 0000:03:00.0 0000:04:00.0 0000:05:00.0 0000:06:00.0" inst_hf --yes --port $((BP+96)) --pci 06:00.0,04:00.0
chk "--pci with an iGPU first in Level Zero: the masked guess is caught, every card asked, copy on 4,2" bash -c "[ $RC = 0 ] && [ \"\$(paste -sd' ' '$PROBE_LOG')\" = '1,3 all' ] && grep -q '^serve-2card CARDS=4,2 PORT=$((BP+97)) ' '$D/calls.log' && grep -q 'asking about every card' <<<\"\$1\"" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
# a oneAPI in a conda environment (bin/icpx, lib/libdnnl.so, no oneDNN headers): XEN_ONEAPI finds it, XEN_DNNL_ROOT the headers
machine cond 1; mkdir -p "$D/conda/bin" "$D/conda/lib" "$D/dnnl/lib" "$D/dnnl/include/oneapi/dnnl"
cp "$D/oneapi/compiler/2026.2.0/bin/icpx" "$D/conda/bin/icpx"; : > "$D/conda/lib/libdnnl.so"; : > "$D/dnnl/lib/libdnnl.so"; : > "$D/dnnl/include/oneapi/dnnl/dnnl.hpp"
ONEAPI=$W/empty-oneapi XONE=$D/conda inst_hf --yes --port $((BP+98))
chk "oneAPI via XEN_ONEAPI=<conda env>: found; oneDNN without headers stops before the build, names XEN_DNNL_ROOT" bash -c "[ $RC != 0 ] && grep -q 'oneAPI 2026.2+ found' <<<\"\$1\" && grep -q 'has libdnnl.so but not its headers' <<<\"\$1\" && grep -q XEN_DNNL_ROOT <<<\"\$1\" && [ '$(calls build)' = 0 ]" _ "$OUT"
ONEAPI=$W/empty-oneapi XONE=$D/conda XDNNL=$D/dnnl inst_hf --yes --port $((BP+98))
chk "...with XEN_DNNL_ROOT: builds and serves; the layout keeps both for later starts" bash -c "[ $RC = 0 ] && grep -q 'oneDNN found ($D/dnnl/lib' <<<\"\$1\" && grep -qxF 'xen_oneapi=$D/conda' '$D/home/.bline/layout' && grep -qxF 'xen_dnnl_root=$D/dnnl' '$D/home/.bline/layout'" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
# bline-ctl stop with BLINE_STOP_KILL=0: a copy that ignores SIGTERM is reported, never killed
machine nk 1; inst_hf --yes --port $((BP+99)); BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
( export BLINE_TAG="$D/home/.bline:copy1"; trap '' TERM; exec setsid sleep 300 ) & TP=$!; echo "$TP" >> "$W/holders.pid"; echo "$TP" > "$D/home/.bline/run/copy1.pid"; sleep 0.3
OUT=$(BLINE_HOME=$D/home/.bline BLINE_STOP_WAIT=2 BLINE_STOP_KILL=0 "$RR/scripts/bline-ctl.sh" stop 2>&1); RC=$?
chk "bline-ctl stop, BLINE_STOP_KILL=0: a copy that outlives SIGTERM is named, not killed, exit 1" bash -c "[ $RC = 1 ] && grep -q 'copy1 (pid $TP) still runs 2 s after SIGTERM; not killed' <<<\"\$1\" && kill -0 $TP" _ "$OUT"
kill -9 "$TP" 2>/dev/null; wait "$TP" 2>/dev/null
# BLINE_RETRY_MIN: a copy that ran a while and died is started again only after that many seconds
CTLR="env BLINE_HOME=$D/home/.bline BLINE_TICK=1 BLINE_STAGGER=0 BLINE_QUICK_DEATH=2 BLINE_RETRY_MIN=4 BLINE_STOP_WAIT=3 $RR/scripts/bline-ctl.sh"
rm -f "$D/home/.bline/logs/supervisor.log"; $CTLR start >/dev/null 2>&1
for _ in $(seq 1 20); do curl -fsS -m 2 http://127.0.0.1:$((BP+100))/health >/dev/null 2>&1 && break; sleep 0.5; done; sleep 3
pid=$(cat "$D/home/.bline/run/copy1.pid"); kill -9 -- "-$pid" 2>/dev/null || kill -9 "$pid"; t0=$(date +%s)
for _ in $(seq 1 30); do [ "$(grep -c 'started copy1' "$D/home/.bline/logs/supervisor.log")" = 2 ] && break; sleep 0.5; done; t1=$(date +%s)
chk "BLINE_RETRY_MIN=4: a copy that died after running is started again only after 4 s, and says why" bash -c "grep -q 'copy1 is down (next try in 4s: BLINE_RETRY_MIN' '$D/home/.bline/logs/supervisor.log' && [ $((t1 - t0)) -ge 3 ] && [ \$(grep -c 'started copy1' '$D/home/.bline/logs/supervisor.log') = 2 ]"
$CTLR stop >/dev/null 2>&1
# BLINE_STAGGER: a pause between two copy starts, none after the last one (the router starts right after it; it used to
# wait one more stagger, and the installer's 30 s wait for the router ran out with BLINE_STAGGER=60)
machine stg 2; inst_hf --yes --port $((BP+100)) --copies-of 1
chk "first run: no 'stop what an earlier run started' (nothing ran before)" bash -c "[ $RC = 0 ] && ! grep -q 'stop what an earlier run started' <<<\"\$1\"" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
CTLS="env BLINE_HOME=$D/home/.bline BLINE_TICK=1 BLINE_STAGGER=3 BLINE_STOP_WAIT=3 $RR/scripts/bline-ctl.sh"
rm -f "$D/home/.bline/logs/supervisor.log"; $CTLS start >/dev/null 2>&1
for _ in $(seq 1 30); do grep -q 'started router' "$D/home/.bline/logs/supervisor.log" 2>/dev/null && break; sleep 0.5; done
st() { local l; l=$(grep -m1 "started $1" "$D/home/.bline/logs/supervisor.log" 2>/dev/null | cut -c1-19); [ -n "$l" ] && date -d "$l" +%s || echo 0; }
t1=$(st copy1); t2=$(st copy2); t3=$(st router)
chk "BLINE_STAGGER=3: copy2 starts >= 3 s after copy1, the router at once after copy2" bash -c "[ $t1 -gt 0 ] && [ $((t2 - t1)) -ge 3 ] && [ $t3 -gt 0 ] && [ $((t3 - t2)) -le 1 ]"
inst_hf --yes --port $((BP+100)) --copies-of 1
chk "rerun while serving: not restarted, router smoke test passes" bash -c "[ $RC = 0 ] && grep -q 'already serving with this layout' <<<\"\$1\" && grep -q 'smoke test: the model answered' <<<\"\$1\"" _ "$OUT"
$CTLS stop >/dev/null 2>&1

echo "== review fixes: card numbers never guessed with --pci / --share-host, --model-dir never written, stop that fails"
# --pci or --share-host: a probe that cannot tell the card numbers stops (a guess could pick another program's card)
machine prs 4; BLINE_PROBE_CMD="printf 'card 0: x\n'" inst_hf --yes --port $((BP+102)) --pci 05:00.0,06:00.0
chk "--pci, probe without PCI addresses: stops before serving (numbers never guessed)" bash -c "[ $RC != 0 ] && grep -q 'never guessed' <<<\"\$1\" && ! grep -q '^serve-' '$D/calls.log'" _ "$OUT"
RENDER=1 machine prs2 2; BLINE_PROBE_CMD="printf 'card 0: x\n'" inst_hf --yes --port $((BP+102)) --share-host
chk "--share-host, probe without PCI addresses: stops before serving" bash -c "[ $RC != 0 ] && grep -q 'never guessed' <<<\"\$1\" && ! grep -q '^serve-' '$D/calls.log'" _ "$OUT"
# a probe that ignores ZE_AFFINITY_MASK (prints every card): the masked check must not pass by chance
machine pig 4; PROBE_LOG=$D/probe.log
BLINE_PROBE_CMD="PROBE_LOG=$PROBE_LOG; $(declare -f probe_out); echo \${ZE_AFFINITY_MASK:-all} >> $PROBE_LOG; probe_out 0000:05:00.0 0000:06:00.0 0000:03:00.0 0000:04:00.0" inst_hf --yes --port $((BP+102)) --pci 05:00.0,06:00.0
chk "--pci, probe that ignores the mask: not taken as checked, every card asked, copy on Level Zero 0,1" bash -c "[ $RC = 0 ] && [ \"\$(paste -sd' ' '$PROBE_LOG')\" = '2,3 all' ] && grep -q '^serve-2card CARDS=0,1 PORT=$((BP+103)) ' '$D/calls.log'" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
# --share-host needs each card's render node (the only guard of B-Line's cards beside other programs)
machine nrn 2; inst --dry-run --port $BP --share-host
chk "--share-host, a card with no render node: named (a stop in a real run)" bash -c "grep -q 'no render node found for card(s) 0000:03:00.0 0000:04:00.0' <<<\"\$1\"" _ "$OUT"
inst --yes --port $BP --share-host
chk "...real run: stops before anything is fetched" bash -c "[ $RC != 0 ] && grep -q 'no render node found' <<<\"\$1\" && [ '$(calls get-neo)' = 0 ]" _ "$OUT"
# --model-dir is only read: the bake never redoes a partial bake inside it, a download never resumes inside it
machine mdw 1; MO=$D/home/models/qwen4-35b-a3b-w4; mkdir -p "$MO" "$D/home/a"
( cd "$MO"; OUT=$PWD FAKE_CALLS=/dev/null "$D/scripts/b70/bake.sh" ); rm "$MO/experts-L01.safetensors"
( cd "$D/home/a"; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B --local-dir bf; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B-Dflash2 --local-dir dr )
before=$(cd "$MO" && find . -type f -printf '%p %s %T@\n' | sort | sha256sum)
inst --yes --port $((BP+104)) --model-dir "$MO" --model-dir "$D/home/a"
after=$(cd "$MO" && find . -type f -printf '%p %s %T@\n' | sort | sha256sum)
chk "--model-dir = the bake target with a partial bake in it: stops, nothing baked, its files unchanged" bash -c "[ $RC != 0 ] && grep -q -- '--model-dir $MO is only read, but the installer would write $MO' <<<\"\$1\" && [ '$(calls bake)' = 0 ] && [ '$before' = '$after' ]" _ "$OUT"
inst --dry-run --port $((BP+104)) --model-dir "$D/home"
chk "--model-dir above the bake target, a partial bake of yours in it: named (not redone in place)" bash -c "grep -q -- '--model-dir $D/home is only read, but the installer would write $MO' <<<\"\$1\"" _ "$OUT"
rm -rf "$MO" "$MO.work"; inst --dry-run --port $((BP+104)) --model-dir "$D/home"
chk "--model-dir above a new bake target: allowed (a new folder of the installer's own; your files untouched)" bash -c "[ $RC = 0 ] && ! grep -q 'is only read' <<<\"\$1\"" _ "$OUT"
mkdir -p "$D/home/src/Qwen4-35B-A3B"; : > "$D/home/src/Qwen4-35B-A3B/part.incomplete"
inst --dry-run --port $((BP+104)) --model-dir "$D/home/src" --models-dir "$D/home"
chk "--model-dir with a half download where the installer would download: named, not resumed into" bash -c "grep -q -- '--model-dir $D/home/src is only read, but the installer would write $D/home/src/Qwen4-35B-A3B' <<<\"\$1\"" _ "$OUT"
# a copy that outlives SIGTERM with BLINE_STOP_KILL=0: --uninstall and a rerun stop and remove nothing
machine unk 1; inst_hf --yes --port $((BP+106)); BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
( export BLINE_TAG="$D/home/.bline:copy1"; trap '' TERM; exec setsid sleep 300 ) & TP=$!; echo "$TP" >> "$W/holders.pid"; echo "$TP" > "$D/home/.bline/run/copy1.pid"; sleep 0.3
BLINE_STOP_KILL=0 BLINE_STOP_WAIT=2 inst_hf --yes --port $((BP+106))
chk "rerun, an earlier copy does not stop (BLINE_STOP_KILL=0): stops, the layout is not replaced, nothing started" bash -c "[ $RC != 0 ] && grep -q 'did not all stop' <<<\"\$1\" && [ -e '$D/home/.bline/layout.new' ] && kill -0 $TP && [ \$(grep -c '^serve-' '$D/calls.log') = 1 ]" _ "$OUT"
BLINE_STOP_KILL=0 BLINE_STOP_WAIT=2 inst --uninstall --yes
chk "--uninstall, a copy does not stop (BLINE_STOP_KILL=0): stops, removes nothing (pid file, key, driver kept)" bash -c "[ $RC != 0 ] && grep -q 'nothing was removed' <<<\"\$1\" && [ -f '$D/home/.bline/run/copy1.pid' ] && [ -f '$D/home/.bline/api-key' ] && [ -e '$D/home/neo-26.44.40734.8' ] && kill -0 $TP" _ "$OUT"
kill -9 "$TP" 2>/dev/null; wait "$TP" 2>/dev/null
inst --uninstall --yes
chk "...once it is gone: --uninstall removes everything it added" bash -c "[ $RC = 0 ] && [ ! -e '$D/home/.bline' ] && [ ! -e '$D/home/neo-26.44.40734.8' ]" _ "$OUT"
# the one multi-copy layout we measured is labelled measured, the others stay estimates
machine m21 2; inst --dry-run --port $BP --copies-of 1
chk "2 cards as 2 x 1: the measured total, not an estimate" bash -c "grep -q '1,557-1,570 tok/s at 16 users per copy (measured' <<<\"\$1\" && ! grep -q 'ESTIMATE ONLY' <<<\"\$1\"" _ "$OUT"

echo "== pre-baked download (default once a revision is pinned), --from-source"
REV=0123456789abcdef0123456789abcdef01234567
machine pb0 2; inst_hf --yes --no-serve --port $((BP+120))
chk "placeholder revision: plain message, falls back to the from-source path (Qwen download + bake)" bash -c "[ $RC = 0 ] && grep -q 'pre-baked model download is not available in this version yet' <<<\"\$1\" && grep -q 'hf download Qwen/Qwen4-35B-A3B --revision' '$D/calls.log' && ! grep -q 'B-Line-int4' '$D/calls.log' && [ '$(calls bake)' = 1 ]" _ "$OUT"
machine pb1 2; BREV=not-a-commit inst --dry-run --port $((BP+120))
chk "a revision that is not 40 hex digits counts as not set (falls back)" has "not available in this version yet"
machine pb2 2; BREV=$REV inst --dry-run --port $((BP+120))
chk "dry-run with a revision (default native): plans bline-fetch for pre-baked model and drafter, no BF16 download, no bake, writes nothing" bash -c "[ $RC = 0 ] && grep -q 'will download the pre-baked 4-bit model nxtlvltech/Qwen4-35B-A3B-B-Line-int4' <<<\"\$1\" && grep -q 'revision 0123456789ab' <<<\"\$1\" && grep -q 'bline-fetch.py download --dest .*qwen4-35b-a3b-w4.part' <<<\"\$1\" && grep -q 'bline-fetch.py download --dest .*Qwen4-35B-A3B-Dflash2' <<<\"\$1\" && ! grep -q 'download Qwen4-35B-A3B' <<<\"\$1\" && ! grep -q 'plan.*bake\|+ bake' <<<\"\$1\" && [ -z \"\$(find '$D/home' -mindepth 1 2>/dev/null)\" ]" _ "$OUT"
BREV=$REV inst_hf --dry-run --port $((BP+120))
chk "dry-run with a revision (--downloader hf): plans hf download, no BF16 download, no bake, writes nothing" bash -c "[ $RC = 0 ] && grep -q 'hf download nxtlvltech/Qwen4-35B-A3B-B-Line-int4 --revision $REV --local-dir .*qwen4-35b-a3b-w4.part' <<<\"\$1\" && ! grep -q 'download Qwen4-35B-A3B' <<<\"\$1\" && [ -z \"\$(find '$D/home' -mindepth 1 2>/dev/null)\" ]" _ "$OUT"
chk "dry-run with a revision: the checks are announced (sha256, listed files only, rename)" bash -c "grep -q 'check sha256 of the pre-baked model files against qwen4-35b-a3b-bline-int4.sha256' <<<\"\$1\" || grep -q 'sha256 of every file' <<<\"\$1\"" _ "$OUT"
DISK=65 BREV=$REV inst --dry-run --port $((BP+120))
chk "disk, pre-baked: 65 GiB free is too little (60 for the model + 1 drafter + 5 spare), numbers named" bash -c "[ $RC != 0 ] && grep -q 'about 61 GiB are needed (pre-baked model 60 GiB, drafter 1 GiB)' <<<\"\$1\"" _ "$OUT"
DISK=66 BREV=$REV inst --dry-run --port $((BP+120))
chk "disk, pre-baked: 66 GiB free is enough (not the 194 of the from-source path)" bash -c "[ $RC = 0 ] && grep -q 'disk: enough room (need about 1 GiB for downloads and 60 GiB for the pre-baked model' <<<\"\$1\"" _ "$OUT"
DISK=193 BREV=$REV inst --dry-run --port $((BP+120)) --from-source
chk "disk, --from-source: unchanged (193 GiB is too little)" bash -c "[ $RC != 0 ] && grep -q 'BF16 source 109 GiB, baking 80 GiB' <<<\"\$1\"" _ "$OUT"
BREV=$REV inst_hf --yes --no-serve --port $((BP+120))
chk "pre-baked: model downloaded at the pinned revision, checked, in place; no BF16 download, no bake" bash -c "[ $RC = 0 ] && grep -q 'hf download nxtlvltech/Qwen4-35B-A3B-B-Line-int4 --revision $REV --local-dir $D/home/models/qwen4-35b-a3b-w4.part' '$D/calls.log' && ! grep -q 'hf download Qwen/' '$D/calls.log' && [ '$(calls bake)' = 0 ] && [ -f '$D/home/models/qwen4-35b-a3b-w4/.bline-baked' ] && [ -f '$D/home/models/qwen4-35b-a3b-w4/experts-L01.safetensors' ] && [ ! -e '$D/home/models/qwen4-35b-a3b-w4.part' ] && [ ! -e '$D/home/models/qwen4-35b-a3b-w4/.cache' ] && [ ! -e '$D/home/models/qwen4-35b-a3b-w4/.gitattributes' ] && grep -qx done:bake '$D/home/.bline/state'" _ "$OUT"
chk "pre-baked: the drafter still comes from RadixArk at its pinned revision" grep -q 'hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7' "$D/calls.log"
chk "pre-baked: step 5 is skipped" has "baked model ready"
n0=$(calls "hf download nxtlvltech"); BREV=$REV inst_hf --yes --no-serve --port $((BP+120)); n1=$(calls "hf download nxtlvltech")
chk "pre-baked: a rerun finds the model and downloads nothing" bash -c "[ $RC = 0 ] && [ '$n0' = 1 ] && [ '$n1' = 1 ]"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
# files that must stop the install: nothing is renamed into place, nothing is baked, and a fixed rerun finishes
for mode in bad:"does not match its sha256" extra:"files that are not in the checksum list: evil.safetensors" link:"not a plain file: link.safetensors" sums:"differs from the one shipped" format:"not this installer's 4-bit format"; do
  k=${mode%%:*}; want=${mode#*:}
  machine "pbx$k" 2; echo "$k" > "$D/hf-bad"
  BREV=$REV inst_hf --yes --no-serve --port $((BP+121))
  chk "pre-baked, $k: stops with the reason ($want); nothing in place, no bake, the part folder kept" bash -c "[ $RC != 0 ] && grep -qF -- \"\$2\" <<<\"\$1\" && grep -q 'Nothing was used' <<<\"\$1\" && [ ! -e '$D/home/models/qwen4-35b-a3b-w4' ] && [ -d '$D/home/models/qwen4-35b-a3b-w4.part' ] && [ '$(calls bake)' = 0 ] && ! grep -qx done:bake '$D/home/.bline/state'" _ "$OUT" "$want"
  rm -f "$D/hf-bad"; case $k in extra|link) rm -rf "$D/home/models/qwen4-35b-a3b-w4.part" ;; esac   # a stray file stays until you delete the part folder, as the message says
  BREV=$REV inst_hf --yes --no-serve --port $((BP+121))
  chk "pre-baked, $k: after the cause is gone, the same command finishes (resumes in the part folder)" bash -c "[ $RC = 0 ] && [ -f '$D/home/models/qwen4-35b-a3b-w4/.bline-baked' ] && [ ! -e '$D/home/models/qwen4-35b-a3b-w4.part' ]" _ "$OUT"
done
# ...and a stray file left in the part folder keeps stopping the install (it is never deleted for you)
machine pbstray 2; echo extra > "$D/hf-bad"; BREV=$REV inst_hf --yes --no-serve --port $((BP+121)); rm -f "$D/hf-bad"; BREV=$REV inst_hf --yes --no-serve --port $((BP+121))
chk "pre-baked, a stray file in the part folder: still stops after the cause is gone (delete the folder, as told)" bash -c "[ $RC != 0 ] && grep -q 'evil.safetensors' <<<\"\$1\" && [ ! -e '$D/home/models/qwen4-35b-a3b-w4' ]" _ "$OUT"
machine pbcut 2; touch "$D/hf-fail"; BREV=$REV inst_hf --yes --no-serve --port $((BP+122))
chk "pre-baked, connection cut half way: stops, the half download is not taken for a model" bash -c "[ $RC != 0 ] && [ ! -e '$D/home/models/qwen4-35b-a3b-w4' ] && [ -d '$D/home/models/qwen4-35b-a3b-w4.part' ]" _ "$OUT"
BREV=$REV inst --dry-run --port $((BP+122))
chk "...a dry run then still plans the download (the part folder is not a model)" has "will download the pre-baked 4-bit model"
BREV=$REV inst_hf --yes --no-serve --port $((BP+122))
chk "...the rerun finishes it (hf resumes)" bash -c "[ $RC = 0 ] && [ -f '$D/home/models/qwen4-35b-a3b-w4/.bline-baked' ]" _ "$OUT"
machine pbfs 2; BREV=$REV inst_hf --yes --no-serve --port $((BP+123)) --from-source
chk "--from-source with a revision pinned: today's path (Qwen BF16 download + bake), no pre-baked download" bash -c "[ $RC = 0 ] && grep -q 'hf download Qwen/Qwen4-35B-A3B --revision 849378c8db0d4537b7c6731738147378729d8920' '$D/calls.log' && ! grep -q 'B-Line-int4' '$D/calls.log' && [ '$(calls bake)' = 1 ] && ! grep -q 'pre-baked model download is not available' <<<\"\$1\"" _ "$OUT"
machine pbmine 2; mkdir -p "$D/home/a"; ( cd "$D/home/a"; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B --local-dir bf )
BREV=$REV inst_hf --yes --no-serve --port $((BP+124)) --model-dir "$D/home/a"
chk "pre-baked default, BF16 files already on disk: baked from them, nothing downloaded for the model" bash -c "[ $RC = 0 ] && [ '$(calls bake)' = 1 ] && ! grep -q 'B-Line-int4' '$D/calls.log' && ! grep -q 'hf download Qwen/' '$D/calls.log'" _ "$OUT"
machine pbown 2; mkdir -p "$D/home/models/qwen4-35b-a3b-w4"; echo x > "$D/home/models/qwen4-35b-a3b-w4/mine.txt"
BREV=$REV inst_hf --yes --no-serve --port $((BP+125))
chk "pre-baked, a folder of yours at the target: stops, nothing deleted or downloaded" bash -c "[ $RC != 0 ] && [ -f '$D/home/models/qwen4-35b-a3b-w4/mine.txt' ] && ! grep -q 'B-Line-int4' '$D/calls.log'" _ "$OUT"
machine pbhave 2; mkdir -p "$D/home/b"; ( cd "$D/home/b"; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B-B-Line-int4 --local-dir m; cd m && rm -rf .cache .gitattributes && : )
BREV=$REV inst_hf --yes --no-serve --port $((BP+126)) --model-dir "$D/home/b"
chk "a baked model given with --model-dir is used as before: no download, no bake" bash -c "[ $RC = 0 ] && ! grep -q 'B-Line-int4' '$D/calls.log' && [ '$(calls bake)' = 0 ]" _ "$OUT"
# the checkout must contain the commit that added the format (a git checkout is asked; the fake git answers for the test)
machine pbgit 2; mkdir -p "$RR/.git"; printf '#!/bin/sh\n[ "$3" = cat-file ] && exit 1\nexit 0\n' > "$D/bin/git"; chmod +x "$D/bin/git"
BREV=$REV inst_hf --yes --no-serve --port $((BP+127))
chk "pre-baked, a checkout without the format's commit: stops before any download, names --from-source" bash -c "[ $RC != 0 ] && grep -q 'does not contain commit ca440bc' <<<\"\$1\" && grep -q -- '--from-source' <<<\"\$1\" && ! grep -q 'B-Line-int4' '$D/calls.log'" _ "$OUT"
printf '#!/bin/sh\nexit 0\n' > "$D/bin/git"; BREV=$REV inst_hf --yes --no-serve --port $((BP+127)); rmdir "$RR/.git"
chk "pre-baked, a checkout that has the commit: goes on" bash -c "[ $RC = 0 ] && grep -q 'B-Line-int4' '$D/calls.log'" _ "$OUT"
# an unfinished bake of ours at the target is removed only after the yes to the download
machine pbstale 2; MO=$D/home/models/qwen4-35b-a3b-w4; mkdir -p "$D/home/.bline"; ( cd "$D/home" && mkdir -p models && cd models && OUT=$MO FAKE_CALLS=/dev/null "$D/scripts/b70/bake.sh" ); rm -f "$MO/experts-L01.safetensors"
printf 'model\t%s\n' "$MO" > "$D/home/.bline/added.list"
BREV=$REV inst_hf --port $((BP+128))
chk "pre-baked, our unfinished bake at the target, no yes given (no terminal, no --yes): stops, the bake is kept" bash -c "[ $RC != 0 ] && [ -f '$MO/config.json' ] && ! grep -q 'B-Line-int4' '$D/calls.log'" _ "$OUT"
BREV=$REV inst_hf --yes --no-serve --port $((BP+128))
chk "pre-baked, our unfinished bake at the target, with the yes: replaced by the download" bash -c "[ $RC = 0 ] && [ -f '$MO/.bline-baked' ] && [ -f '$MO/SHA256SUMS' ] && [ ! -e '$MO.work' ]" _ "$OUT"
chk "--help lists --from-source" bash -c "'$RR/scripts/install.sh' --help | grep -q -- '--from-source'"
if [ -f "$REPO/scripts/data/qwen4-35b-a3b-bline-int4.sha256" ]; then
  chk "the shipped checksum list has 63 entries and no path with .. or a leading /" bash -c "[ \$(wc -l < '$REPO/scripts/data/qwen4-35b-a3b-bline-int4.sha256') = 63 ] && ! awk '{print \$2}' '$REPO/scripts/data/qwen4-35b-a3b-bline-int4.sha256' | grep -E '(^/|\.\.)'"
fi

echo "== 8-bit experts (--bits 8)"
chk "--help lists --bits" bash -c "'$RR/scripts/install.sh' --help | grep -q -- '--bits 4|8'"
if [ -f "$REPO/scripts/data/qwen4-35b-a3b-bline-int8.sha256" ]; then
  chk "the shipped int8 checksum list has 60 entries and no path with .. or a leading /" bash -c "[ \$(wc -l < '$REPO/scripts/data/qwen4-35b-a3b-bline-int8.sha256') = 60 ] && ! awk '{print \$2}' '$REPO/scripts/data/qwen4-35b-a3b-bline-int8.sha256' | grep -E '(^/|\.\.)'"
fi
chk "install.sh pins both pre-baked models to a 40-hex revision" bash -c "grep -Eq '^BAKED_REV=\\\$\\{BLINE_BAKED_REV:-[0-9a-f]{40}\\}$' '$REPO/scripts/install.sh' && grep -Eq '^BAKED8_REV=\\\$\\{BLINE_BAKED8_REV:-[0-9a-f]{40}\\}$' '$REPO/scripts/install.sh'"
machine b8bad 2
inst --dry-run --bits 16
chk "--bits 16: refused (exit 2)" bash -c "[ $RC = 2 ] && grep -q -- '--bits must be 4 or 8' <<<\"\$1\"" _ "$OUT"
machine b8c1x 2; inst --dry-run --bits 8 --copies-of 1 --port $BP
chk "--bits 8 --copies-of 1 on 2 cards: two 1-card copies (cards 0 and 1), serve-1card, the measured one-card speeds in a warning, writes nothing" bash -c "[ $RC = 0 ] && grep -q 'copy1: card(s) 0 ' <<<\"\$1\" && grep -q 'copy2: card(s) 1 ' <<<\"\$1\" && grep -q 'serve-1card.sh' <<<\"\$1\" && ! grep -q 'serve-2card.sh' <<<\"\$1\" && grep -q 'warn.*8-bit on one card per copy: about 152 tok/s' <<<\"\$1\" && grep -q '186 tok/s together for 4 users' <<<\"\$1\" && [ -z \"\$(find '$D/home' '$D/build' -mindepth 1 2>/dev/null)\" ]" _ "$OUT"
# --bits 4 is byte-for-byte unchanged from the default (1, 2 and 3 cards; both placeholder and pinned revision)
for n in 1 2 3; do
  machine "b4cmp$n" "$n"
  inst --dry-run --port $BP; out_def=$OUT; rc_def=$RC
  inst --dry-run --port $BP --bits 4; out_b4=$OUT; rc_b4=$RC
  chk "--bits 4 dry-run ($n cards, fallback): byte-for-byte identical to default" bash -c "[ '$rc_def' = 0 ] && [ '$rc_b4' = 0 ] && [ \"\$1\" = \"\$2\" ]" _ "$out_def" "$out_b4"
  BREV=$REV inst --dry-run --port $BP; out_def=$OUT; rc_def=$RC
  BREV=$REV inst --dry-run --port $BP --bits 4; out_b4=$OUT; rc_b4=$RC
  chk "--bits 4 dry-run ($n cards, pre-baked): byte-for-byte identical to default" bash -c "[ '$rc_def' = 0 ] && [ '$rc_b4' = 0 ] && [ \"\$1\" = \"\$2\" ]" _ "$out_def" "$out_b4"
done
machine b4run 2; inst_hf --yes --no-serve --bits 4 --port $((BP+130))
chk "--bits 4 run: bakes into -w4 without BITS=8" bash -c "[ $RC = 0 ] && grep -q '^bake SRC=$D/home/models-src/Qwen4-35B-A3B OUT=$D/home/models/qwen4-35b-a3b-w4 BUILD=$D/build$' '$D/calls.log'"
# --bits 8 on one card: allowed, one 1-card copy with XEN_W8_ONE_CARD=1 and the -w8 name
machine b8one 1; inst --dry-run --bits 8 --port $BP
chk "--bits 8 on 1 card (dry-run): plans one 1-card copy, warns with the measured speeds (152 / 186, 171 for 16 users), writes nothing" bash -c "[ $RC = 0 ] && grep -q 'copy1: card(s) 0 ' <<<\"\$1\" && ! grep -q 'copy2' <<<\"\$1\" && grep -q 'about 152 tok/s for one user' <<<\"\$1\" && grep -q '171 for 16 users' <<<\"\$1\" && [ -z \"\$(find '$D/home' '$D/build' -mindepth 1 2>/dev/null)\" ]" _ "$OUT"
inst_hf --yes --bits 8 --port $((BP+136))
chk "--bits 8 on 1 card (real run): serve-1card with XEN_W8_ONE_CARD=1 on the w8 model, the smoke test and summary use qwen4-35b-a3b-w8" bash -c "[ $RC = 0 ] && grep -q '^serve-1card CARD=0 PORT=$((BP+137)) .* MODEL=$D/home/models/qwen4-35b-a3b-w8 .*W8ONE=1 ' '$D/calls.log' && ! grep -q '^serve-2card' '$D/calls.log' && grep -q 'smoke test: the model answered: \"hello from 1c-0-' <<<\"\$1\" && grep -q 'model name: qwen4-35b-a3b-w8;' <<<\"\$1\" && grep -q 'models/qwen4-35b-a3b-w8.env' '$D/home/.bline/added.list'" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
machine b8c1 2; inst --dry-run --bits 8 --cards 1 --port $BP
chk "--bits 8 --cards 1 on a 2-card machine: one 1-card copy" bash -c "[ $RC = 0 ] && grep -q 'copy1: card(s) 0 ' <<<\"\$1\" && grep -q 'serve-1card.sh' <<<\"\$1\"" _ "$OUT"
inst --dry-run --bits 8 --pci 03:00.0 --port $BP
chk "--bits 8 --pci with 1 card: one 1-card copy" bash -c "[ $RC = 0 ] && grep -q 'copy1: card(s) 0 ' <<<\"\$1\" && grep -q 'serve-1card.sh' <<<\"\$1\"" _ "$OUT"
# the RAM check for a 1-card 8-bit copy: 30 GB of experts + the 21 GB table + 8 GiB spare = 59 GiB
machine b8ram1 1 58; inst --dry-run --bits 8 --port $BP
chk "--bits 8 on 1 card with 58 GiB RAM: refused, plain message (about 30 GB of experts in RAM + 21 GB table, needs 59 GiB)" bash -c "[ $RC != 0 ] && grep -q 'keeps about 30 GB of experts in RAM' <<<\"\$1\" && grep -q 'at least 59 GiB free' <<<\"\$1\" && grep -q 'use 2 cards per copy' <<<\"\$1\"" _ "$OUT"
machine b8ram2 1 59; inst --dry-run --bits 8 --port $BP
chk "--bits 8 on 1 card with 59 GiB RAM: enough" bash -c "[ $RC = 0 ] && grep -q 'enough for a 1-card 8-bit copy' <<<\"\$1\"" _ "$OUT"
machine b8ram3 2 58; inst --dry-run --bits 8 --copies-of 1 --port $BP
chk "--bits 8 --copies-of 1 on 2 cards with 58 GiB RAM: refused (each 1-card copy needs the experts in RAM)" bash -c "[ $RC != 0 ] && grep -q 'at least 59 GiB free' <<<\"\$1\"" _ "$OUT"
machine b8ram4 2 100; inst --dry-run --bits 8 --copies-of 1 --port $BP
chk "--bits 8 --copies-of 1 on 2 cards with 100 GiB RAM: only one 1-card copy fits (59 + 51 = 110 needed for two), the rest said plainly" bash -c "[ $RC = 0 ] && grep -q 'copy1: card(s) 0 ' <<<\"\$1\" && ! grep -q 'copy2' <<<\"\$1\" && grep -q 'RAM allows only 1 of 2 copies' <<<\"\$1\"" _ "$OUT"
machine b8ram5 2 30; inst --dry-run --bits 8 --port $BP
chk "--bits 8 on 2 cards with 30 GiB RAM: the 2-card copy needs only the table (21 + 8 = 29 GiB): enough" bash -c "[ $RC = 0 ] && grep -q 'copy1: card(s) 0,1' <<<\"\$1\"" _ "$OUT"
# --bits 8 dry-run writes nothing (2, 3 and 4 cards)
for n in 2 3 4; do
  machine "b8dry$n" "$n"; inst --dry-run --bits 8 --port $BP
  chk "--bits 8 dry-run $n cards: exit 0, writes nothing" bash -c "[ $RC = 0 ] && [ -z \"\$(find '$D/home' '$D/build' '$RR/models' -mindepth 1 2>/dev/null)\" ]"
done
machine b8dry2check 2; inst --dry-run --bits 8 --port $BP
chk "--bits 8 dry-run: shows BITS=8 bake into qwen4-35b-a3b-w8 and 8-bit measured speeds (364 / 801)" bash -c "grep -q 'BITS=8 SRC=.* OUT=.*/qwen4-35b-a3b-w8 .*bake.sh' <<<\"\$1\" && grep -q '1 user 364 tok/s' <<<\"\$1\" && grep -q '801 tok/s' <<<\"\$1\"" _ "$OUT"
machine b8dry3check 3; inst --dry-run --bits 8 --port $BP
chk "--bits 8 on 3 cards: a 2-card copy (cards 0,1) plus a 1-card copy (card 2), one router, both speeds shown" bash -c "[ $RC = 0 ] && grep -q 'copy1: card(s) 0,1' <<<\"\$1\" && grep -q 'copy2: card(s) 2 ' <<<\"\$1\" && grep -q 'router: port' <<<\"\$1\" && grep -q 'serve-2card.sh' <<<\"\$1\" && grep -q 'serve-1card.sh' <<<\"\$1\" && grep -q 'one user 364 tok/s' <<<\"\$1\" && grep -q 'about 152 tok/s' <<<\"\$1\"" _ "$OUT"
machine b8ram6 3 79; inst --dry-run --bits 8 --port $BP
chk "--bits 8 on 3 cards with 79 GiB RAM: the 2-card copy fits, the 1-card copy (needs 51 more) does not: said plainly" bash -c "[ $RC = 0 ] && grep -q 'copy1: card(s) 0,1' <<<\"\$1\" && ! grep -q 'copy2' <<<\"\$1\" && grep -q 'RAM allows only 1 of 2 copies' <<<\"\$1\"" _ "$OUT"
# --bits 8 with a placeholder BAKED8_REV (BREV8 unset in these tests) falls back to from-source with BITS=8
machine b8fb 2; inst_hf --yes --bits 8 --port $((BP+132))
chk "--bits 8 with placeholder BAKED8_REV: plain message, falls back to from-source with BITS=8, serves -w8" bash -c "[ $RC = 0 ] && grep -q 'pre-baked model download is not available in this version yet' <<<\"\$1\" && grep -q 'hf download Qwen/Qwen4-35B-A3B --revision 849378c8db0d4537b7c6731738147378729d8920' '$D/calls.log' && ! grep -q 'B-Line-int8' '$D/calls.log' && grep -q '^bake BITS=8 SRC=$D/home/models-src/Qwen4-35B-A3B OUT=$D/home/models/qwen4-35b-a3b-w8 BUILD=$D/build$' '$D/calls.log' && grep -q '^serve-2card CARDS=0,1 PORT=$((BP+133)) .* MODEL=$D/home/models/qwen4-35b-a3b-w8 ' '$D/calls.log' && grep -q 'smoke test: the model answered' <<<\"\$1\"" _ "$OUT"
chk "--bits 8: the smoke test and the summary use the -w8 preset's served name (qwen4-35b-a3b-w8)" bash -c "grep -q 'smoke test: the model answered: \"hello from 2c-0,1-' <<<\"\$1\" && grep -q 'model name: qwen4-35b-a3b-w8;' <<<\"\$1\" && grep -q 'models/qwen4-35b-a3b-w8.env' '$D/home/.bline/added.list'" _ "$OUT"
inst_hf --yes --bits 8 --port $((BP+132))
chk "--bits 8 rerun: idempotent (no second download or bake, server kept running)" bash -c "[ $RC = 0 ] && [ '$(calls bake)' = 1 ] && [ \$(grep -c '^hf ' '$D/calls.log') = 2 ] && grep -q 'already serving with this layout' <<<\"\$1\"" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
# disk checks for --bits 8: ~65 GB pre-baked, ~215 GB from source
machine b8dsk 2
DISK=220 inst --dry-run --bits 8 --from-source --port $BP
chk "--bits 8 --from-source disk: 220 GiB free is too little (109 + 107 + 5 spare)" bash -c "[ $RC != 0 ] && grep -q 'about 216 GiB are needed (BF16 source 109 GiB, baking 107 GiB)' <<<\"\$1\"" _ "$OUT"
DISK=221 inst --dry-run --bits 8 --from-source --port $BP
chk "--bits 8 --from-source disk: 221 GiB free is enough" bash -c "[ $RC = 0 ] && grep -q 'disk: enough room' <<<\"\$1\"" _ "$OUT"
DISK=70 BREV8=$REV inst --dry-run --bits 8 --port $BP
chk "--bits 8 pre-baked disk: 70 GiB free is too little (~65 GB + 1 drafter + 5 spare)" bash -c "[ $RC != 0 ] && grep -q 'about 66 GiB are needed (pre-baked model 65 GiB, drafter 1 GiB)' <<<\"\$1\"" _ "$OUT"
DISK=71 BREV8=$REV inst --dry-run --bits 8 --port $BP
chk "--bits 8 pre-baked disk: 71 GiB free is enough, writes nothing" bash -c "[ $RC = 0 ] && grep -q 'will download the pre-baked 8-bit model nxtlvltech/Qwen4-35B-A3B-B-Line-int8' <<<\"\$1\" && [ -z \"\$(find '$D/home' -mindepth 1 2>/dev/null)\" ]" _ "$OUT"
# with BAKED8_REV pinned: an empty list is refused; the download is checked as the 4-bit one; --from-source bakes BITS=8
machine b8emp 2; : > "$D/data/qwen4-35b-a3b-bline-int8.sha256"
BREV8=$REV inst --dry-run --bits 8 --port $BP
chk "--bits 8 with pinned rev but empty int8 manifest: stops cleanly and suggests --from-source" bash -c "[ $RC != 0 ] && grep -q 'qwen4-35b-a3b-bline-int8.sha256 is empty' <<<\"\$1\" && grep -q -- '--from-source' <<<\"\$1\"" _ "$OUT"
machine b8pb 2; BREV8=$REV inst_hf --yes --no-serve --bits 8 --port $((BP+134))
chk "--bits 8 with pinned rev: downloads B-Line-int8, verifies sha256 + rtn8 format, skips bake" bash -c "[ $RC = 0 ] && grep -q 'hf download nxtlvltech/Qwen4-35B-A3B-B-Line-int8 --revision $REV --local-dir $D/home/models/qwen4-35b-a3b-w8.part' '$D/calls.log' && [ '$(calls bake)' = 0 ] && [ -f '$D/home/models/qwen4-35b-a3b-w8/.bline-baked' ]" _ "$OUT"
for mode in bad:"does not match its sha256" sums:"differs from the one shipped" format:"not this installer's 8-bit format"; do
  k=${mode%%:*}; want=${mode#*:}
  machine "b8x$k" 2; echo "$k" > "$D/hf-bad"
  BREV8=$REV inst_hf --yes --no-serve --bits 8 --port $((BP+134))
  chk "--bits 8 pre-baked, $k: stops with the reason ($want); nothing in place, no bake" bash -c "[ $RC != 0 ] && grep -qF -- \"\$2\" <<<\"\$1\" && grep -q 'Nothing was used' <<<\"\$1\" && [ ! -e '$D/home/models/qwen4-35b-a3b-w8' ] && [ '$(calls bake)' = 0 ]" _ "$OUT" "$want"
done
machine b8git 2; mkdir -p "$RR/.git"; printf '#!/bin/sh\n[ "$3" = cat-file ] && exit 1\nexit 0\n' > "$D/bin/git"; chmod +x "$D/bin/git"
BREV8=$REV inst_hf --yes --no-serve --bits 8 --port $((BP+134)); rmdir "$RR/.git"
chk "--bits 8 pre-baked, a checkout without the int8 commit: stops before any download, names 0b52ab5" bash -c "[ $RC != 0 ] && grep -q 'does not contain commit 0b52ab5' <<<\"\$1\" && ! grep -q 'B-Line-int8' '$D/calls.log'" _ "$OUT"
machine b8fs 2; BREV8=$REV inst_hf --yes --no-serve --from-source --bits 8 --port $((BP+135))
chk "--from-source --bits 8 with pinned rev: runs BITS=8 bake.sh, no pre-baked download" bash -c "[ $RC = 0 ] && ! grep -q 'B-Line-int8' '$D/calls.log' && grep -q '^bake BITS=8 SRC=$D/home/models-src/Qwen4-35B-A3B OUT=$D/home/models/qwen4-35b-a3b-w8 BUILD=$D/build$' '$D/calls.log'" _ "$OUT"
# --model-dir with a 4-bit baked model is not mistaken for an 8-bit model under --bits 8
machine b8mix 2; mkdir -p "$D/home/m4"; ( cd "$D/home/m4"; OUT=$PWD FAKE_CALLS=/dev/null "$D/scripts/b70/bake.sh" )
inst --dry-run --bits 8 --model-dir "$D/home/m4" --port $BP
chk "--bits 8 with a 4-bit model in --model-dir: skips the 4-bit model and plans an 8-bit build" bash -c "[ $RC = 0 ] && grep -q '4-bit baked model; not used with --bits 8' <<<\"\$1\" && ! grep -q 'baked 8-bit model found' <<<\"\$1\"" _ "$OUT"

echo "== memlock limits (PLE resident table)"
machine memlk 1
MEMLOCK=65536 inst --dry-run --port $BP
chk "low RLIMIT_MEMLOCK hard limit warns plainly without stopping" bash -c "[ $RC = 0 ] && grep -q 'memlock hard limit is 64 MiB' <<<\"\$1\" && grep -q '99-bline-memlock.conf' <<<\"\$1\"" _ "$OUT"
mkdir -p "$D/home/.bline"; printf 'repo=%s\n' "$RR" > "$D/home/.bline/layout"
UNIT_OUT=$(BLINE_HOME="$D/home/.bline" "$RR/scripts/bline-ctl.sh" unit 2>&1)
chk "bline-ctl unit sets LimitMEMLOCK=infinity" bash -c "grep -qx 'LimitMEMLOCK=infinity' <<<\"\$1\"" _ "$UNIT_OUT"

echo "== Arc Pro B60 (24 GB) and B65 (32 GB)"
CARD_DEV_ID=0xe211 machine b60_1 1
inst --dry-run --port $BP
chk "1x B60 dry-run: exit 0, accepted as Arc Pro B60 (24 GB), writes nothing" bash -c "[ $RC = 0 ] && grep -q 'cards: 1 found' <<<\"\$1\" && grep -q 'Arc Pro B60 (24 GB)' <<<\"\$1\" && [ -z \"\$(find '$D/home' '$D/build' '$RR/models' -mindepth 1 2>/dev/null)\" ]" _ "$OUT"
chk "1x B60 dry-run: plain note (smaller KV pool, fewer hot experts) and measured speeds (201 / 273 / 332)" bash -c "grep -q 'smaller KV pool' <<<\"\$1\" && grep -q 'fewer hot experts' <<<\"\$1\" && grep -q '1x B60 201 tok/s' <<<\"\$1\" && grep -q '2x B60 332 tok/s' <<<\"\$1\" && grep -q '1 user 201 tok/s; 16 users together 273 tok/s' <<<\"\$1\" && grep -q 'serve-1card.sh --api-key-file KEY' <<<\"\$1\"" _ "$OUT"
chk "1x B60 dry-run: warns and names the 24 GB preset" bash -c "grep -q 'Arc Pro B60 (24 GB) found' <<<\"\$1\" && grep -q 'XEN_CONTEXT=131072, XEN_SLOTS=4, XEN_KV_POOL_TOKENS=262144, XEN_RESERVE=1.6, XEN_VISION=0' <<<\"\$1\"" _ "$OUT"
inst_hf --yes --port $((BP+130))
chk "1x B60 real run: serves with serve-1card CARD=0, smoke test ok" bash -c "[ $RC = 0 ] && grep -q '^serve-1card CARD=0 PORT=$((BP+131)) ' '$D/calls.log' && grep -q 'smoke test: the model answered' <<<\"\$1\"" _ "$OUT"
chk "1x B60 real run: copies.env holds the 24 GB preset" bash -c "grep -qx 'XEN_CONTEXT=131072' '$D/home/.bline/copies.env' && grep -qx 'XEN_SLOTS=4' '$D/home/.bline/copies.env' && grep -qx 'XEN_KV_POOL_TOKENS=262144' '$D/home/.bline/copies.env' && grep -qx 'XEN_RESERVE=1.6' '$D/home/.bline/copies.env' && grep -qx 'XEN_VISION=0' '$D/home/.bline/copies.env'"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1

CARD_DEV_ID=0xe211 machine b60_2 2
inst --dry-run --port $BP
chk "2x B60 dry-run: exit 0, one 2-card copy behind single-port UI, measured speed (332), writes nothing" bash -c "[ $RC = 0 ] && grep -q 'cards: 2 found' <<<\"\$1\" && grep -q 'copy1: card(s) 0,1  port $((BP+1))' <<<\"\$1\" && grep -q 'web ui + api: port $BP' <<<\"\$1\" && grep -q 'serve-2card.sh --api-key-file KEY' <<<\"\$1\" && grep -q '1 user 332 tok/s' <<<\"\$1\" && [ -z \"\$(find '$D/home' '$D/build' '$RR/models' -mindepth 1 2>/dev/null)\" ]" _ "$OUT"
inst --dry-run --port $BP --copies-of 1
chk "2x B60 --copies-of 1 dry-run: two 1-card copies behind router" bash -c "[ $RC = 0 ] && grep -q 'copy1: card(s) 0  port $((BP+1))' <<<\"\$1\" && grep -q 'copy2: card(s) 1  port $((BP+2))' <<<\"\$1\" && grep -q 'router: port $BP' <<<\"\$1\"" _ "$OUT"
inst_hf --yes --port $((BP+132))
chk "2x B60 real run: serves with serve-2card CARDS=0,1, smoke test ok" bash -c "[ $RC = 0 ] && grep -q '^serve-2card CARDS=0,1 PORT=$((BP+133)) ' '$D/calls.log' && grep -q 'smoke test: the model answered' <<<\"\$1\"" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1

CARD_DEV_ID=0xe222 machine b65_1 1
inst --dry-run --port $BP
chk "1x B65 dry-run: accepted with B65 note and measured speed (263)" bash -c "[ $RC = 0 ] && grep -q 'Arc Pro B65 (32 GB)' <<<\"\$1\" && grep -q '1 user 263 tok/s' <<<\"\$1\"" _ "$OUT"
CARD_DEV_ID=0xe222 machine b65_2 2
inst --dry-run --port $BP
chk "2x B65 dry-run: accepted with B65 note and measured speeds (328 / 931)" bash -c "[ $RC = 0 ] && grep -q 'Arc Pro B65 (32 GB)' <<<\"\$1\" && grep -q '1 user 328 tok/s; 16 users together 931 tok/s' <<<\"\$1\"" _ "$OUT"

echo "== the model table: what fits, the measured speed with its source, the default, a pick (scripts/bline-recommend.py)"
CARD_DEV_ID=0xe211 machine rec_b60 1
inst --dry-run --port $BP
chk "1x B60 dry-run: the table shows the testers' 201-264 tok/s with its source, 8-bit not measured, Qwen3.8 needs 32 GB cards" bash -c "[ $RC = 0 ] && grep -q 'Speeds are measured (the source is named), never estimated' <<<\"\$1\" && grep -q '201-264 tok/s' <<<\"\$1\" && grep -q 'README.md tester table' <<<\"\$1\" && grep -q 'Qwen4-35B-A3B 8-bit .*not measured' <<<\"\$1\" && grep -q 'needs 32 GB cards' <<<\"\$1\"" _ "$OUT"
chk "1x B60 dry-run: the default is #1, Qwen4 4-bit on one card (what the installer did before)" bash -c "grep -q 'model: #1, Qwen4-35B-A3B 4-bit, 1 card(s) per copy (the default: the fastest measured that fits)' <<<\"\$1\" && grep -q 'serve-1card.sh --api-key-file KEY' <<<\"\$1\"" _ "$OUT"
machine rec_2b70 2
inst --dry-run --port $BP
chk "2x B70 dry-run: 439-443 tok/s on the 2-card row, the default; the other presets listed" bash -c "[ $RC = 0 ] && grep -q '439-443 tok/s' <<<\"\$1\" && grep -q 'model: #1, Qwen4-35B-A3B 4-bit, 2 card(s) per copy (the default' <<<\"\$1\" && grep -q 'Recursive Flint INT4' <<<\"\$1\"" _ "$OUT"
export BLINE_PICK=3; inst --dry-run --port $BP; unset BLINE_PICK
chk "2x B70, answer #3: the 8-bit model on 2 cards is installed instead (its repo and folder)" bash -c "[ $RC = 0 ] && grep -q 'model: #3, Qwen4-35B-A3B 8-bit, 2 card(s) per copy (your choice)' <<<\"\$1\" && grep -q 'qwen4-35b-a3b-w8' <<<\"\$1\"" _ "$OUT"
export BLINE_PICK=5; inst --dry-run --port $BP; unset BLINE_PICK
chk "2x B70, answer #5: Qwen3.8-Flash-Next on 2 cards (its checkpoint, the 2-card warning)" bash -c "[ $RC = 0 ] && grep -q 'model: #5, Qwen3.8-Flash-Next 4-bit, 2 card(s) per copy (your choice)' <<<\"\$1\" && grep -q 'Qwen3.8-Flash-Next on 2 cards per copy' <<<\"\$1\" && grep -q 'qwen38-w4a16-intel' <<<\"\$1\"" _ "$OUT"
export BLINE_PICK=42; inst --dry-run --port $BP; unset BLINE_PICK
chk "2x B70, answer #42: no such row, the default is taken" bash -c "[ $RC = 0 ] && grep -q 'no model #42 in the table: taking #1' <<<\"\$1\" && grep -q 'model: #1, Qwen4-35B-A3B 4-bit' <<<\"\$1\"" _ "$OUT"
export BLINE_PICK=2; inst --dry-run --port $BP --bits 8; unset BLINE_PICK
chk "2x B70 --bits 8: your flags decide, no question (#3), the table is shown" bash -c "[ $RC = 0 ] && grep -q 'model: #3, Qwen4-35B-A3B 8-bit, 2 card(s) per copy (your flags)' <<<\"\$1\" && grep -q '364 tok/s' <<<\"\$1\"" _ "$OUT"
mkdir -p "$W/wslroot/proc" "$W/wslroot/dev"; echo "Linux version 6.6.87.2-microsoft-standard-WSL2" > "$W/wslroot/proc/version"; : > "$W/wslroot/dev/dxg"
export BLINE_WSL_ROOT=$W/wslroot; inst --dry-run --port $BP; unset BLINE_WSL_ROOT
chk "WSL2 (/dev/dxg, Microsoft kernel): stops with a plain pointer to the Docker route (docs/wsl.md)" bash -c "[ $RC != 0 ] && grep -q \"this is Windows' WSL2\" <<<\"\$1\" && grep -q 'docs/wsl.md' <<<\"\$1\" && grep -q 'compose.wsl.yaml' <<<\"\$1\"" _ "$OUT"

echo "== Qwen3.8-Flash-Next (--model qwen38, 4-card preset, PCIe root-complex safety checks, 2/1-card RAM modes)"
chk "--help lists --model qwen38 and --p2p" bash -c "'$RR/scripts/install.sh' --help | grep -q -- '--model qwen4|qwen38' && '$RR/scripts/install.sh' --help | grep -q -- '--p2p MODE'"
# 1) 4 cards on ONE PCIe root complex (shared switch) -> direct P2P safe, 1 x 4-card copy, 64 slots, no router, measured numbers shown
PCI_RCS=00,00,00,00 SHARED_SW=1 machine q38_same 4
inst --model qwen38 --dry-run --port $BP
chk "qwen38 4 cards same RC: exit 0, peer P2P, 64 slots, no router, writes nothing" bash -c "[ $RC = 0 ] && grep -q 'all 4 cards share one root complex (pci0000:00; shared-switch) -> direct P2P safe' <<<\"\$1\" && grep -q 'XEN_P2P_MODE=peer XEN_SLOTS=64' <<<\"\$1\" && grep -q 'serve-qwen38.sh' <<<\"\$1\" && ! grep -q 'router: port' <<<\"\$1\" && [ -z \"\$(find '$D/home' '$D/build' '$RR/models' -mindepth 1 2>/dev/null)\" ]" _ "$OUT"
chk "qwen38 4 cards same RC: measured ~250/746/935 speeds + Intel AutoRound + third-party drafter credit" bash -c "grep -q '1 user ~250 tok/s on normal answers (busy box, 8 Dec; 298 on a quiet box, earlier build, 7 Dec); 16 users together 746 tok/s; 64 users together 935 tok/s' <<<\"\$1\" && grep -q 'Intel/Qwen3.8-Flash-Next-W4A16-AutoRound' <<<\"\$1\" && grep -q 'NEVER re-hosted by B-Line' <<<\"\$1\"" _ "$OUT"
# direct check-pcie-topo.py exit codes: 0 (same-RC), 3 (cross-RC), 4 (unknown), 2 (bad arg)
chk "check-pcie-topo.py exit 0 on same-RC 4 cards" python3 -I "$REPO/scripts/b70/check-pcie-topo.py" --sysfs "$D/sys" --no-lspci --pci 03:00.0,04:00.0,05:00.0,06:00.0
chk "check-pcie-topo.py exit 2 on invalid PCI address" bash -c "python3 -I '$REPO/scripts/b70/check-pcie-topo.py' --pci not-a-bdf >/dev/null 2>&1; [ \$? = 2 ]"

# 2) 4 cards across TWO PCIe root complexes -> auto selects host-staged mode + XEN_PLE_RESIDENT=1 (when >= 96 GiB RAM)
PCI_RCS=00,00,40,40 machine q38_cross 4 256
chk "check-pcie-topo.py exit 3 on cross-RC 4 cards" bash -c "python3 -I '$REPO/scripts/b70/check-pcie-topo.py' --sysfs '$D/sys' --no-lspci --pci 03:00.0,04:00.0,05:00.0,06:00.0 >/dev/null 2>&1; [ \$? = 3 ]"
inst --model qwen38 --dry-run --port $BP
chk "qwen38 4 cards cross-RC (--p2p auto): warns, auto-selects XEN_P2P_MODE=host and XEN_PLE_RESIDENT=1" bash -c "[ $RC = 0 ] && grep -q 'cards span multiple PCIe root complexes (pci0000:00,pci0000:40)' <<<\"\$1\" && grep -q 'auto-selecting host-staged transport (XEN_P2P_MODE=host)' <<<\"\$1\" && grep -q 'XEN_P2P_MODE=host XEN_SLOTS=64 XEN_PLE_RESIDENT=1' <<<\"\$1\"" _ "$OUT"
# 64 GiB RAM in host-staged mode -> XEN_PLE_RESIDENT=0 (needs >= 96 GiB)
PCI_RCS=00,00,40,40 machine q38_cross64 4 64
inst --model qwen38 --dry-run --port $BP
chk "qwen38 4 cards cross-RC with 64 GiB RAM: XEN_PLE_RESIDENT=0 (page cache)" bash -c "[ $RC = 0 ] && grep -q 'XEN_P2P_MODE=host XEN_SLOTS=64 XEN_PLE_RESIDENT=0' <<<\"\$1\"" _ "$OUT"

# 3) --p2p peer across root complexes: refused in real run, warned in dry-run; --unsafe-cross-rc overrides
PCI_RCS=00,00,40,40 machine q38_peer_x 4 256
inst --model qwen38 --dry-run --p2p peer --port $BP
chk "qwen38 cross-RC --p2p peer (dry-run): warns refusal" bash -c "[ $RC = 0 ] && grep -q -- '--p2p peer refused because cards span multiple PCIe root complexes' <<<\"\$1\"" _ "$OUT"
inst --model qwen38 --yes --no-serve --p2p peer --port $BP
chk "qwen38 cross-RC --p2p peer (real run): STOPs before fetching anything" bash -c "[ $RC != 0 ] && grep -q -- '--p2p peer refused because cards span multiple PCIe root complexes' <<<\"\$1\" && [ '$(calls get-neo)' = 0 ]" _ "$OUT"
inst --model qwen38 --dry-run --p2p peer --unsafe-cross-rc --port $BP
chk "qwen38 cross-RC --p2p peer --unsafe-cross-rc: allowed with reset-risk warning" bash -c "[ $RC = 0 ] && grep -q -- '--p2p peer forced across multiple root complexes' <<<\"\$1\" && grep -q 'XEN_P2P_MODE=peer XEN_SLOTS=64' <<<\"\$1\"" _ "$OUT"
inst --model qwen38 --dry-run --p2p topo --port $BP
chk "qwen38 cross-RC --p2p topo: sets XEN_P2P_MODE=topo" bash -c "[ $RC = 0 ] && grep -q 'XEN_P2P_MODE=topo XEN_SLOTS=64' <<<\"\$1\"" _ "$OUT"

# 4) lspci -Dtv fallback (no sysfs pciDDDD:BB path) + unknown topology fallback
machine q38_lspci 4 256
chk "check-pcie-topo.py exit 4 on unknown topology (no sysfs RC, no lspci)" bash -c "python3 -I '$REPO/scripts/b70/check-pcie-topo.py' --sysfs '$D/sys' --no-lspci --pci 03:00.0,04:00.0,05:00.0,06:00.0 >/dev/null 2>&1; [ \$? = 4 ]"
inst --model qwen38 --dry-run --port $BP
chk "qwen38 unknown topology (no sysfs RC, empty lspci): safely defaults to XEN_P2P_MODE=host" bash -c "[ $RC = 0 ] && grep -q 'defaulting safely to host-staged transport (XEN_P2P_MODE=host)' <<<\"\$1\" && grep -q 'XEN_P2P_MODE=host XEN_SLOTS=64' <<<\"\$1\"" _ "$OUT"
cat > "$D/lspci-cross.txt" <<'LT'
+-[0000:00]-+-01.1-[03]----00.0  Intel Corporation Device e223
|           \-01.2-[04]----00.0  Intel Corporation Device e223
\-[0000:40]-+-01.1-[05]----00.0  Intel Corporation Device e223
            \-01.2-[06]----00.0  Intel Corporation Device e223
LT
LSPCI_FILE=$D/lspci-cross.txt inst --model qwen38 --dry-run --port $BP
chk "qwen38 lspci -Dtv fallback (cross-RC): detects pci0000:00,pci0000:40 via lspci and picks host mode" bash -c "[ $RC = 0 ] && grep -q '(pci0000:00, lspci)' <<<\"\$1\" && grep -q 'cards span multiple PCIe root complexes (pci0000:00,pci0000:40)' <<<\"\$1\" && grep -q 'XEN_P2P_MODE=host' <<<\"\$1\"" _ "$OUT"
cat > "$D/lspci-same.txt" <<'LT'
+-[0000:80]-+-01.1-[03]----00.0  Intel Corporation Device e223
            +-01.2-[04]----00.0  Intel Corporation Device e223
            +-01.3-[05]----00.0  Intel Corporation Device e223
            \-01.4-[06]----00.0  Intel Corporation Device e223
LT
LSPCI_FILE=$D/lspci-same.txt inst --model qwen38 --dry-run --port $BP
chk "qwen38 lspci -Dtv fallback (same-RC): detects pci0000:80 via lspci and enables direct P2P" bash -c "[ $RC = 0 ] && grep -q '(pci0000:80, lspci)' <<<\"\$1\" && grep -q 'all 4 cards share one root complex (pci0000:80; same-root-complex) -> direct P2P safe' <<<\"\$1\" && grep -q 'XEN_P2P_MODE=peer' <<<\"\$1\"" _ "$OUT"

# 5) 8 cards (2 x 4-card copies on 2 separate RCs -> both copies same-RC -> peer + router --max-inflight 64) & interleaved --pci tip
PCI_RCS=00,00,00,00,40,40,40,40 machine q38_8same 8 256
inst --model qwen38 --dry-run --port $BP
chk "qwen38 8 cards (4 on RC 00, 4 on RC 40): 2 x 4-card copies, both direct-P2P, router --max-inflight 64, ESTIMATE ONLY" bash -c "[ $RC = 0 ] && grep -q 'copy1: card(s) 0,1,2,3' <<<\"\$1\" && grep -q 'copy2: card(s) 4,5,6,7' <<<\"\$1\" && grep -q 'XEN_P2P_MODE=peer' <<<\"\$1\" && grep -q -- '--max-inflight 64' <<<\"\$1\" && grep -q 'ESTIMATE ONLY' <<<\"\$1\"" _ "$OUT"
PCI_RCS=00,40,00,40,00,40,00,40 machine q38_8mix 8 256
inst --model qwen38 --dry-run --port $BP
chk "qwen38 8 cards interleaved across RCs: auto host mode + --pci tip naming 4 same-RC cards" bash -c "[ $RC = 0 ] && grep -q 'XEN_P2P_MODE=host' <<<\"\$1\" && grep -q -- 'tip: 4 cards on this machine share one PCIe root complex; for full direct-P2P speed use: --pci 0000:03:00.0,0000:05:00.0,0000:07:00.0,0000:09:00.0' <<<\"\$1\"" _ "$OUT"

# 6) 5 cards -> 1 x 4-card copy + leftover warning; 2-card & 1-card RAM-expert modes + RAM refusals
PCI_RCS=00,00,00,00,00 machine q38_5 5 256
inst --model qwen38 --dry-run --port $BP
chk "qwen38 5 cards: 1 x 4-card copy, warns 1 leftover card unused" bash -c "[ $RC = 0 ] && grep -q 'copy1: card(s) 0,1,2,3' <<<\"\$1\" && ! grep -q 'copy2' <<<\"\$1\" && grep -q 'leaves 1 leftover card(s) unused' <<<\"\$1\"" _ "$OUT"
PCI_RCS=00,00 machine q38_2 2 64
inst --model qwen38 --dry-run --port $BP
chk "qwen38 2 cards (64 GiB RAM): TP2, 16 slots, warns cold experts in RAM, upstream 145/214 reference" bash -c "[ $RC = 0 ] && grep -q 'Qwen3.8-Flash-Next on 2 cards per copy (TP2)' <<<\"\$1\" && grep -q 'XEN_SLOTS=16' <<<\"\$1\" && grep -q '145 tok/s (1 user) / ~214 tok/s (16 users)' <<<\"\$1\"" _ "$OUT"
PCI_RCS=00,00 machine q38_2low 2 40
inst --model qwen38 --dry-run --port $BP
chk "qwen38 2 cards with 40 GiB RAM: in a dry run: reported, goes on (needs at least 48 GiB)" bash -c "[ $RC = 0 ] && grep -q 'needs at least 48 GiB free host RAM' <<<\"\$1\"" _ "$OUT"
machine q38_1 1 80
inst --model qwen38 --dry-run --port $BP
chk "qwen38 1 card (80 GiB RAM): TP1, 4 slots, warns experts in RAM, no inter-card P2P" bash -c "[ $RC = 0 ] && grep -q 'Qwen3.8-Flash-Next on 1 card per copy (TP1)' <<<\"\$1\" && grep -q 'XEN_SLOTS=4' <<<\"\$1\" && grep -q '1-card mode (TP1), no inter-card P2P' <<<\"\$1\"" _ "$OUT"
machine q38_1low 1 56
inst --model qwen38 --dry-run --port $BP
chk "qwen38 1 card with 56 GiB RAM: in a dry run: reported, goes on (needs at least 64 GiB)" bash -c "[ $RC = 0 ] && grep -q 'needs at least 64 GiB free host RAM' <<<\"\$1\"" _ "$OUT"

# 7) Flag guards, --no-drafter, and --model-dir content matching (incl. rejecting Qwen4 2048-hidden drafter)
PCI_RCS=00,00,00,00 machine q38_flags 4 256
inst --model qwen38 --bits 8 --dry-run --port $BP
chk "qwen38 --bits 8: refused (exit 2)" bash -c "[ $RC = 2 ] && grep -q -- '--bits 8 is for --model qwen4' <<<\"\$1\"" _ "$OUT"
inst --model qwen38 --copies-of 2 --slots 32 --dry-run --port $BP
chk "qwen38 TP2 --slots 32: stops (16-slot cap on <4 cards)" bash -c "[ $RC != 0 ] && grep -q 'exceeds the 16-slot limit' <<<\"\$1\"" _ "$OUT"
inst --model qwen38 --no-drafter --dry-run --port $BP
chk "qwen38 --no-drafter: skips drafter download" bash -c "[ $RC = 0 ] && grep -q 'drafter: disabled (--no-drafter)' <<<\"\$1\" && grep -q 'drafter skipped (--no-drafter)' <<<\"\$1\" && ! grep -q 'DFlash2' <<<\"\$1\"" _ "$OUT"
mkdir -p "$D/home/existing/m" "$D/home/existing/d38" "$D/home/existing/d4"
( cd "$D/home/existing"
  PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download Intel/Qwen3.8-Flash-Next-W4A16-AutoRound --local-dir m
  PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download incoai/Qwen3.8-Flash-Next-DFlash2 --local-dir d38
  printf '{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","hidden_size":2048}' > d4/config.json
  head -c 20000000 /dev/zero > d4/model.safetensors )
inst --model qwen38 --dry-run --model-dir "$D/home/existing" --port $BP
chk "qwen38 --model-dir: finds q38-int4 + 2560-hidden drafter by content, rejects 2048-hidden Qwen4 drafter, no download" bash -c "[ $RC = 0 ] && grep -q 'Qwen3.8-Flash-Next int4 found: .*/m' <<<\"\$1\" && grep -q 'drafter: found .*/d38' <<<\"\$1\" && grep -q 'd4: a DFlash 2 drafter for another model size' <<<\"\$1\" && ! grep -q 'will download' <<<\"\$1\"" _ "$OUT"

# 7b) our own checkpoint layout (nxtlvltech/Qwen3.8-Flash-Next-B-Line-int4: experts-LNN + trunk-* + ple-int8-*, no index file) via --model-dir
mkdir -p "$D/home/ours/ck"
( cd "$D/home/ours/ck"
  printf '{"architectures":["Qwen4ExpForCausalLM"],"model_type":"qwen4_exp","text_config":{"num_hidden_layers":48},"quantization_config":{"quant_method":"xenithium","bits":4,"group_size":128,"sym":true,"xenithium_bake":"rtn"}}' > config.json
  for l in $(seq 0 47); do head -c 4096 /dev/zero > "experts-L$(printf %02d $l).safetensors"; done
  head -c 4096 /dev/zero > trunk-00.safetensors; head -c 4096 /dev/zero > ple-int8-00.safetensors )
inst --model qwen38 --dry-run --model-dir "$D/home/ours" --port $BP
chk "qwen38 --model-dir with B-Line's own checkpoint layout (experts-LNN, trunk-, ple-int8-): found by content, nothing downloaded" bash -c "[ $RC = 0 ] && grep -q 'Qwen3.8-Flash-Next int4 found: .*/ours/ck' <<<\"\$1\" && ! grep -q 'hf download Intel/Qwen3.8-Flash-Next-W4A16-AutoRound' <<<\"\$1\"" _ "$OUT"
rm -f "$D/home/ours/ck/experts-L47.safetensors"
inst --model qwen38 --dry-run --model-dir "$D/home/ours" --port $BP
chk "qwen38 --model-dir with a B-Line checkpoint missing one experts file: not taken for a finished model" bash -c "! grep -q 'Qwen3.8-Flash-Next int4 found: .*/ours/ck' <<<\"\$1\"" _ "$OUT"

# 8) End-to-end real run on 4 same-RC cards: download Intel AutoRound + drafter, sha256 check, no bake, serve-qwen38,
#    smoke test, 401 check, idempotent rerun, models/qwen38-w4a16-intel.env backup/restore, --uninstall & --purge-models
QREV=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
QDREV=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
PCI_RCS=00,00,00,00 SHARED_SW=1 machine q38_e2e 4 256
echo "USER_Q38=1" > "$RR/models/qwen38-w4a16-intel.env"
Q38REV=$QREV Q38DREV=$QDREV inst_hf --model qwen38 --yes --port $((BP+150))
chk "qwen38 e2e 4-card real run: exit 0, downloads at pinned rev, no bake, serves on 4 cards" bash -c "[ $RC = 0 ] && grep -q 'hf download Intel/Qwen3.8-Flash-Next-W4A16-AutoRound --revision $QREV --local-dir $D/home/models/qwen38-w4a16-intel.part' '$D/calls.log' && grep -q 'hf download incoai/Qwen3.8-Flash-Next-DFlash2 --revision $QDREV --local-dir $D/home/models/qwen38-flash-next-dflash2' '$D/calls.log' && [ '$(calls bake)' = 0 ] && grep -q '^serve-qwen38 CARDS=0,1,2,3 P2P=peer SLOTS=64 .* PORT=$((BP+151)) .* MODEL=$D/home/models/qwen38-w4a16-intel DRAFTER=$D/home/models/qwen38-flash-next-dflash2 ' '$D/calls.log'" _ "$OUT"
chk "qwen38 e2e: .part renamed, .cache cleaned, smoke test + 401 pass, served name qwen38-flash-next-w4a16-intel" bash -c "[ -f '$D/home/models/qwen38-w4a16-intel/config.json' ] && [ ! -e '$D/home/models/qwen38-w4a16-intel.part' ] && [ ! -e '$D/home/models/qwen38-w4a16-intel/.cache' ] && grep -q 'smoke test: the model answered: \"hello from q38-0,1,2,3-' <<<\"\$1\" && grep -q 'no key -> refused (401)' <<<\"\$1\" && grep -q 'model name: qwen38-flash-next-w4a16-intel;' <<<\"\$1\"" _ "$OUT"
chk "qwen38 e2e: layout records model_kind=qwen38, p2p_mode=peer, slots=64, and user models/qwen38-w4a16-intel.env backed up" bash -c "grep -qx 'model_kind=qwen38' '$D/home/.bline/layout' && grep -qx 'p2p_mode=peer' '$D/home/.bline/layout' && grep -qx 'slots=64' '$D/home/.bline/layout' && grep -qx 'USER_Q38=1' '$RR/models/qwen38-w4a16-intel.env.before-bline'"
n0=$(calls serve-qwen38)
Q38REV=$QREV Q38DREV=$QDREV inst_hf --model qwen38 --yes --port $((BP+150))
chk "qwen38 e2e rerun: idempotent (already serving, no second download/serve)" bash -c "[ $RC = 0 ] && grep -q 'already serving with this layout' <<<\"\$1\" && [ '$(calls serve-qwen38)' = '$n0' ] && [ \$(grep -c '^hf ' '$D/calls.log') = 2 ]" _ "$OUT"
echo "SERVE_WROTE=1" > "$RR/models/qwen38-w4a16-intel.env"
inst --uninstall --yes
chk "qwen38 uninstall: stops server, restores user env file, keeps downloaded models" bash -c "[ $RC = 0 ] && ! curl -fsS -m 2 http://127.0.0.1:$((BP+150))/health && grep -qx 'USER_Q38=1' '$RR/models/qwen38-w4a16-intel.env' && [ ! -e '$RR/models/qwen38-w4a16-intel.env.before-bline' ] && [ -f '$D/home/models/qwen38-w4a16-intel/config.json' ] && [ -f '$D/home/models/qwen38-flash-next-dflash2/model.safetensors' ]"
rm -f "$RR/models/qwen38-w4a16-intel.env"
# bad sha256 on Qwen3.8 download stops and never renames .part into place
PCI_RCS=00,00,00,00 machine q38_badsha 4 256; echo bad > "$D/hf-bad"
Q38REV=$QREV Q38DREV=$QDREV inst_hf --model qwen38 --yes --no-serve --port $((BP+152))
chk "qwen38 bad sha256: stops, .part never renamed into place" bash -c "[ $RC != 0 ] && grep -q 'does not match its sha256' <<<\"\$1\" && [ ! -e '$D/home/models/qwen38-w4a16-intel' ] && [ -d '$D/home/models/qwen38-w4a16-intel.part' ]" _ "$OUT"
# --purge-models deletes Qwen3.8 downloaded model + drafter
rm -f "$D/hf-bad"
Q38REV=$QREV Q38DREV=$QDREV inst_hf --model qwen38 --yes --no-serve --port $((BP+152))
inst --uninstall --yes --purge-models
chk "qwen38 --uninstall --purge-models: removes downloaded Qwen3.8 checkpoint and drafter" bash -c "[ $RC = 0 ] && [ ! -e '$D/home/models/qwen38-w4a16-intel' ] && [ ! -e '$D/home/models/qwen38-flash-next-dflash2' ]"

# the pinned checksum lists: shipped lists are well formed; an older checkout's list name still works; no list = refused
chk "shipped qwen38 checksum lists: 19 + 2 sha256sum lines, 64 hex, no path with .. or a leading /" bash -c "[ \$(grep -vc '^#' '$REPO/scripts/data/qwen38-model.sha256') = 19 ] && [ \$(grep -vc '^#' '$REPO/scripts/data/qwen38-drafter.sha256') = 2 ] && ! grep -v '^#' '$REPO/scripts/data/qwen38-model.sha256' '$REPO/scripts/data/qwen38-drafter.sha256' | grep -Evq ':[0-9a-f]{64}  [A-Za-z0-9_./-]+\$' && ! grep -v '^#' '$REPO/scripts/data/qwen38-model.sha256' | awk '{print \$2}' | grep -E '(^/|\.\.)'"
chk "shipped qwen38 installer pins both revisions to the 40-hex commits of this release" bash -c "grep -q '^Q38_REV=\\\${BLINE_Q38_REV:-4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897}\$' '$REPO/scripts/install.sh' && grep -q '^Q38_DRAFT_REV=\\\${BLINE_Q38_DRAFT_REV:-a22a1744e85c17364dcc54a6a420af7135d4c7f6}\$' '$REPO/scripts/install.sh'"
PCI_RCS=00,00,00,00 machine q38_oldname 4 256; mv "$D/data/qwen38-model.sha256" "$D/data/qwen38-w4a16-intel.sha256"; mv "$D/data/qwen38-drafter.sha256" "$D/data/qwen38-flash-next-dflash2.sha256"
Q38REV=$QREV Q38DREV=$QDREV inst_hf --model qwen38 --yes --no-serve --port $((BP+154))
chk "qwen38 list under the old file names: still checked, install completes" bash -c "[ $RC = 0 ] && grep -q 'matches its sha256' <<<\"\$1\" && [ -f '$D/home/models/qwen38-w4a16-intel/config.json' ]" _ "$OUT"
PCI_RCS=00,00,00,00 machine q38_nolist 4 256; rm -f "$D/data/qwen38-model.sha256" "$D/data/qwen38-drafter.sha256"
Q38REV=$QREV Q38DREV=$QDREV inst_hf --model qwen38 --yes --no-serve --port $((BP+156))
chk "qwen38 pinned revision without a checksum list: refused before any download" bash -c "[ $RC != 0 ] && grep -q 'no checksum list for Intel/Qwen3.8-Flash-Next-W4A16-AutoRound' <<<\"\$1\" && ! grep -q '^hf ' '$D/calls.log'" _ "$OUT"


echo "== 10-16 GB cards (--small-cards, docs/SMALLCARD.md)"
CARD_DEV_ID=0xe20b machine sc12 1
inst --dry-run --port $BP
chk "1x B580 without --small-cards: not used, says how to turn it on, stops (no supported card)" bash -c "[ $RC != 0 ] && grep -q 'Arc B580 (12 GB)' <<<\"\$1\" && grep -q -- '--small-cards' <<<\"\$1\" && grep -q 'no Arc Pro B70 / B65 / B60 card found' <<<\"\$1\"" _ "$OUT"
inst --dry-run --small-cards --port $BP
chk "1x B580 --small-cards dry-run: accepted as Arc B580 (12 GB), experimental warning, DFlash 2 drafter on, 12 GB preset, no files written" bash -c "[ $RC = 0 ] && grep -q 'cards: 1 found' <<<\"\$1\" && grep -q 'Arc B580 (12 GB)' <<<\"\$1\" && grep -q 'EXPERIMENTAL' <<<\"\$1\" && grep -q 'the 12 GB preset' <<<\"\$1\" && grep -q 'DFlash 2 drafter on' <<<\"\$1\" && ! grep -q 'no drafter' <<<\"\$1\" && grep -q 'not measured on a native 12 GB card' <<<\"\$1\" && grep -q 'speeds were measured on a capped 32 GB B70' <<<\"\$1\" && [ -z \"\$(find '$D/home' '$D/build' '$RR/models' -mindepth 1 2>/dev/null)\" ]" _ "$OUT"
chk "1x B580 --small-cards dry-run: the plan runs serve-smallcard.sh with SMALL=12, not serve-1card.sh" bash -c "grep -q 'SMALL=12 PORT=$((BP+1)) .*serve-smallcard.sh --api-key-file KEY' <<<\"\$1\" && ! grep -q 'serve-1card.sh' <<<\"\$1\"" _ "$OUT"
inst --dry-run --small-cards --bits 8 --port $BP
chk "--small-cards --bits 8: refused plainly" bash -c "[ $RC != 0 ] && grep -q '4-bit model only' <<<\"\$1\"" _ "$OUT"
inst_hf --yes --small-cards --port $((BP+140))
chk "1x B580 --small-cards real run: serves with serve-smallcard SMALL=12 CARD=0, smoke test ok" bash -c "[ $RC = 0 ] && grep -q '^serve-smallcard CARD=0 SMALL=12 PORT=$((BP+141)) ' '$D/calls.log' && ! grep -q '^serve-1card' '$D/calls.log' && grep -q 'smoke test: the model answered' <<<\"\$1\"" _ "$OUT"
chk "1x B580 real run: the layout names the class; the 24 GB copies.env preset is not written" bash -c "grep -qx 'smallcard=12' '$D/home/.bline/layout' && ! grep -q 'XEN_RESERVE=1.6' '$D/home/.bline/copies.env'"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
CARD_DEV_ID=0xe212 machine sc16 2
inst --dry-run --small-cards --port $BP
chk "2x Pro B50 --small-cards dry-run: 16 GB preset, one card per copy (two copies behind the router)" bash -c "[ $RC = 0 ] && grep -q 'Arc Pro B50 (16 GB)' <<<\"\$1\" && grep -q 'the 16 GB preset' <<<\"\$1\" && grep -q 'copy1: card(s) 0  port $((BP+1))' <<<\"\$1\" && grep -q 'copy2: card(s) 1  port $((BP+2))' <<<\"\$1\" && grep -q 'SMALL=16' <<<\"\$1\" && ! grep -q 'serve-2card' <<<\"\$1\"" _ "$OUT"
CARD_DEV_ID=0xe20c machine sc10 1
inst --dry-run --small-cards --port $BP
chk "1x B570 (10 GB) --small-cards dry-run: accepted with the below-budget warning" bash -c "[ $RC = 0 ] && grep -q 'Arc B570 (10 GB)' <<<\"\$1\" && grep -q 'below the 12 GB preset' <<<\"\$1\"" _ "$OUT"
CARD_DEV_ID=0x56a0 machine a770 1
inst --dry-run --small-cards --port $BP
chk "1x Arc A770 (Alchemist): named as not supported, never used, even with --small-cards" bash -c "[ $RC != 0 ] && grep -q 'Alchemist' <<<\"\$1\" && grep -q 'not supported' <<<\"\$1\" && grep -q 'no Arc Pro B70 / B65 / B60 card found' <<<\"\$1\"" _ "$OUT"
EXTRA_B60=1 CARD_DEV_ID=0xe20b machine scmix 1
inst --dry-run --small-cards --port $BP
chk "a B580 beside a 24 GB B60 (--small-cards): refused, the mix named" bash -c "[ $RC != 0 ] && grep -q '10-16 GB cards and 24-32 GB cards are both selected' <<<\"\$1\"" _ "$OUT"
echo "== kernel < 7.2 guard for XEN_UNCOMPRESSED=all (bodogfoo, issue #15)"
machine kguard 1
KERNEL=7.0.0-34-generic XEN_UNCOMPRESSED=all inst --dry-run --port $BP
chk "installer: kernel 7.0 + XEN_UNCOMPRESSED=all: warns about UR_RESULT_ERROR_DEVICE_LOST" bash -c "grep -q 'XEN_UNCOMPRESSED=all is set and the kernel is 7.0.0-34-generic' <<<\"\$1\" && grep -q 'UR_RESULT_ERROR_DEVICE_LOST' <<<\"\$1\"" _ "$OUT"
KERNEL=7.0.0-34-generic inst --dry-run --port $BP
chk "installer: kernel 7.0 without XEN_UNCOMPRESSED: no warning" bash -c "! grep -q 'XEN_UNCOMPRESSED' <<<\"\$1\"" _ "$OUT"
KERNEL=7.3.7 XEN_UNCOMPRESSED=all inst --dry-run --port $BP
chk "installer: kernel 7.3 + XEN_UNCOMPRESSED=all: no warning" bash -c "! grep -q 'XEN_UNCOMPRESSED' <<<\"\$1\"" _ "$OUT"
KERNEL=7.0.0-34-generic XEN_UNCOMPRESSED=all XEN_UNCOMPRESSED_ALL_OLD_KERNEL=1 inst --dry-run --port $BP
chk "installer: override XEN_UNCOMPRESSED_ALL_OLD_KERNEL=1: no warning" bash -c "! grep -q 'XEN_UNCOMPRESSED' <<<\"\$1\"" _ "$OUT"
ss() { env -i PATH="$PATH" HOME="$D/home" SERVE_DRY_RUN=1 XEN_MODEL=/tmp "$@" bash "$REPO/scripts/start-server.sh" 2>&1; }
SO=$(ss XEN_UNCOMPRESSED=all BLINE_KERNEL=7.0.0-34-generic)
chk "start-server.sh: kernel 7.0 + all: warns and falls back to peer" bash -c "grep -q 'WARNING: XEN_UNCOMPRESSED=all on kernel 7.0.0-34-generic' <<<\"\$1\" && grep -q 'using peer instead' <<<\"\$1\"" _ "$SO"
SO=$(ss XEN_UNCOMPRESSED=all BLINE_KERNEL=7.2.15-1)
chk "start-server.sh: kernel 7.2 + all: no warning" bash -c "! grep -q 'WARNING' <<<\"\$1\"" _ "$SO"
SO=$(ss XEN_UNCOMPRESSED=all XEN_UNCOMPRESSED_ALL_OLD_KERNEL=1 BLINE_KERNEL=7.0.0-34-generic)
chk "start-server.sh: override keeps all on kernel 7.0 (no warning)" bash -c "! grep -q 'WARNING' <<<\"\$1\"" _ "$SO"
SO=$(ss XEN_UNCOMPRESSED=peer BLINE_KERNEL=7.0.0-34-generic)
chk "start-server.sh: peer (the default) on kernel 7.0: no warning" bash -c "! grep -q 'WARNING' <<<\"\$1\"" _ "$SO"
echo "== installer picks the low-RAM settings from the RAM size (issues #11, #12)"
machine lr32 1 32
inst --dry-run --port $BP
chk "32 GB host: low-RAM settings chosen and printed, with the reason and how to turn them off" bash -c "[ $RC = 0 ] && grep -q 'low-RAM settings: ON, chosen for you (32 GiB RAM is under 40 GiB): XEN_PLE_RESIDENT=0, XEN_PREFIX_CACHE_GIB=3' <<<\"\$1\" && grep -q -- '--low-ram off' <<<\"\$1\" && grep -q 'low-RAM settings in .*copies.env' <<<\"\$1\"" _ "$OUT"
chk "32 GB host dry-run: nothing written" bash -c "[ ! -e '$D/home/.bline/copies.env' ]"
inst --dry-run --low-ram off --port $BP
chk "32 GB host, --low-ram off: says off, no plan line" bash -c "grep -q 'low-RAM settings: off (--low-ram off)' <<<\"\$1\" && ! grep -q 'low-RAM settings in' <<<\"\$1\"" _ "$OUT"
inst --low-ram maybe --dry-run
chk "--low-ram with a bad value: refused" bash -c "[ $RC = 2 ] && grep -q -- '--low-ram must be auto, on or off' <<<\"\$1\"" _ "$OUT"
inst_hf --yes --port $((BP+170))
chk "32 GB host real run: copies.env holds both low-RAM settings" bash -c "[ $RC = 0 ] && grep -qx 'XEN_PLE_RESIDENT=0' '$D/home/.bline/copies.env' && grep -qx 'XEN_PREFIX_CACHE_GIB=3' '$D/home/.bline/copies.env' && grep -q 'preset written to' <<<\"\$1\"" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
machine lrmem 1 32
printf 'MemTotal: 31472492 kB\nMemAvailable: 12582912 kB\n' > "$D/meminfo"   # dzbodula's 32 GB desktop: 30 GiB total, 12 GiB available
MEMLOCK=8192 inst --dry-run --port $BP
chk "32 GB host, 12 GiB free, low-RAM auto: the RAM check passes (table not counted), reads 30 GiB" bash -c "[ $RC = 0 ] && grep -q 'RAM: 30 GiB (12 available): room for 1 server copies with the low-RAM settings' <<<\"\$1\" && ! grep -q 'STOP\|at least 29' <<<\"\$1\"" _ "$OUT"
chk "low-RAM on: no memlock warning for the table" hasnt "memlock hard limit"
inst_hf --yes --low-ram off --port $((BP+171))
chk "same host, --low-ram off, real run: stops as before (needs 29 GiB)" bash -c "[ $RC != 0 ] && grep -q 'at least 29 GiB free' <<<\"\$1\" && grep -q -- '--low-ram off' <<<\"\$1\"" _ "$OUT"
MEMLOCK=8192 inst --dry-run --low-ram off --port $BP
chk "same host, --low-ram off, dry run: the warning, then the rest of the dry run (exit 0), memlock warned" bash -c "[ $RC = 0 ] && grep -q 'warn  RAM: 12 GiB available' <<<\"\$1\" && grep -q 'memlock hard limit' <<<\"\$1\"" _ "$OUT"
machine lr64 1 64
inst --dry-run --port $BP
chk "64 GB host: unchanged (counts the table, no low-RAM settings)" bash -c "[ $RC = 0 ] && grep -q 'room for 2 server copies (each holds a 21 GB table in RAM, plus 8 GiB spare)' <<<\"\$1\" && grep -q 'low-RAM settings: not needed' <<<\"\$1\"" _ "$OUT"
machine lr256 1 256
inst --dry-run --port $BP
chk "256 GB host: not needed, no plan line" bash -c "grep -q 'low-RAM settings: not needed' <<<\"\$1\" && ! grep -q 'low-RAM settings in' <<<\"\$1\"" _ "$OUT"
inst --dry-run --low-ram on --port $BP
chk "256 GB host, --low-ram on: forced, plan line" bash -c "grep -q 'low-RAM settings: ON (--low-ram on)' <<<\"\$1\" && grep -q 'low-RAM settings in' <<<\"\$1\"" _ "$OUT"
machine lr32b 1 32
mkdir -p "$D/home/.bline"; printf 'XEN_RESERVE=1.0\n' > "$D/home/.bline/copies.env"
inst_hf --yes --port $((BP+171))
chk "32 GB host with your own copies.env: left alone, the missing settings named in a warning" bash -c "[ $RC = 0 ] && [ \"\$(cat '$D/home/.bline/copies.env')\" = 'XEN_RESERVE=1.0' ] && grep -q 'add XEN_PLE_RESIDENT=0' <<<\"\$1\" && grep -q 'add XEN_PREFIX_CACHE_GIB=3' <<<\"\$1\"" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
machine lr32q 1 32
inst --dry-run --model qwen38 --port $BP
chk "qwen38 on a 32 GB host: no low-RAM line (qwen4 settings only)" bash -c "! grep -q 'low-RAM settings' <<<\"\$1\"" _ "$OUT"
echo "== PCIe link check: slot width and chipset warnings (check-pcie-topo.py, start-server.sh)"
mktopo() {  # mktopo NAME DEVICE ROOTPORT RP_CUR RP_MAX [EXTRA_BRIDGE_COUNT] -> sets TS (a fake sysfs root): the card at 0000:30:00.0 behind ROOTPORT, a switch pair of its own and EXTRA bridges
  TS=$W/topo-$1; [ -n "${KEEP:-}" ] || rm -rf "$TS"; local cb=${CARDBDF:-0000:30:00.0} dev=$2 rp=$3 chain="" b i bd
  mkdir -p "$TS/bus/pci/devices"
  chain="$TS/devices/pci0000:00/$rp"; mkdir -p "$chain"
  echo 0x8086 > "$chain/vendor"; echo "$4" > "$chain/current_link_width"; echo "$5" > "$chain/max_link_width"; echo "16.0 GT/s PCIe" > "$chain/current_link_speed"
  ln -s "../../../devices/pci0000:00/$rp" "$TS/bus/pci/devices/$rp"
  rel="$rp"
  for i in $(seq 1 $((${6:-0} + 2))); do
    bd="0000:$(printf '%02x' $((10+${BROFF:-0}+i))):00.0"; chain="$chain/$bd"; rel="$rel/$bd"; mkdir -p "$chain"; echo 0x8086 > "$chain/vendor"
    ln -s "../../../devices/pci0000:00/$rel" "$TS/bus/pci/devices/$bd"
  done
  chain="$chain/$cb"; rel="$rel/$cb"; mkdir -p "$chain"
  echo 0x8086 > "$chain/vendor"; echo "$dev" > "$chain/device"; echo 0x030000 > "$chain/class"
  ln -s "../../../devices/pci0000:00/$rel" "$TS/bus/pci/devices/$cb"
}
topo() { OUT=$(python3 -I "$REPO/scripts/b70/check-pcie-topo.py" --sysfs "$TS" --no-lspci "$@" 2>&1); RC=$?; }
mktopo x16 0xe223 0000:00:01.1 16 16;  topo --warn-only
chk "link check: B70 in a x16 slot: no warning, exit 0" bash -c "[ $RC = 0 ] && [ -z \"\$1\" ]" _ "$OUT"
mktopo x8 0xe223 0000:00:01.1 8 8;  topo --warn-only
chk "link check: B70 in a x8 (bifurcated) slot: warns, names the slot width and tensor parallel, exit 0" bash -c "[ $RC = 0 ] && grep -q 'slot is x8 at 16.0 GT/s' <<<\"\$1\" && grep -q 'tensor-parallel' <<<\"\$1\" && grep -q '0000:30:00.0' <<<\"\$1\"" _ "$OUT"
topo
chk "link check: the full report shows the slot width, the warning, and keeps the exit code of the topology (0 for one card)" bash -c "[ $RC = 0 ] && grep -q 'slot x8' <<<\"\$1\" && grep -q 'warning: PCIe link' <<<\"\$1\"" _ "$OUT"
topo --json
chk "link check: --json carries link_warnings and per-card slot widths" bash -c "python3 -I -c 'import json,sys; d=json.loads(sys.argv[1]); assert len(d[\"link_warnings\"])==1 and d[\"cards\"][0][\"slot_max_width\"]==8' \"\$1\"" _ "$OUT"
KEEP=1 CARDBDF=0000:31:00.0 BROFF=20 mktopo x8 0xe223 0000:00:01.3 8 8; topo --warn-only
chk "link check: 2 cards in x8 slots: ONE warning naming both and the speed (not one per card)" bash -c "[ \$(grep -c 'warning: PCIe link' <<<\"\$1\") = 1 ] && grep -q '2 cards (0000:30:00.0, 0000:31:00.0)' <<<\"\$1\" && grep -q 'expected: nothing to change' <<<\"\$1\"" _ "$OUT"
mktopo idle 0xe223 0000:00:01.1 4 16;  topo --warn-only
chk "link check: a root port idling at x4 but set up for x16: no warning" bash -c "[ -z \"\$1\" ]" _ "$OUT"
mktopo pch 0xe223 0000:00:1c.0 16 16;  topo --warn-only
chk "link check: a card on an Intel chipset root port (00:1c.0): chipset warning" bash -c "grep -q 'hang off the chipset' <<<\"\$1\" && grep -q 'Intel chipset (PCH)' <<<\"\$1\"" _ "$OUT"
mktopo deep 0xe223 0000:00:01.2 16 16 1;  topo --warn-only
chk "link check: 4 bridges between root port and card (an extra switch): chipset warning" bash -c "grep -q 'hang off the chipset' <<<\"\$1\" && grep -q '4 bridges' <<<\"\$1\"" _ "$OUT"
mktopo b60 0xe211 0000:00:01.1 8 8;  topo --warn-only
chk "link check: a B60 (a x8 card) in a x8 slot: no warning" bash -c "[ -z \"\$1\" ]" _ "$OUT"
mktopo x8 0xe223 0000:00:01.1 8 8
ss2() { env -i PATH="$PATH" HOME="$D/home" SERVE_DRY_RUN=1 XEN_MODEL=/tmp BLINE_SYSFS="$TS" "$@" bash "$REPO/scripts/start-server.sh" 2>&1; }
SO=$(ss2)
chk "start-server.sh: warns about the x8 slot, still builds the command (a warning only)" bash -c "grep -q 'start-server: warning: PCIe link' <<<\"\$1\" && grep -q 'xenithium-server --model /tmp' <<<\"\$1\"" _ "$SO"
SO=$(ss2 XEN_TOPO_CHECK=0)
chk "start-server.sh: XEN_TOPO_CHECK=0 skips the check" bash -c "! grep -q 'PCIe link' <<<\"\$1\" && grep -q 'xenithium-server --model /tmp' <<<\"\$1\"" _ "$SO"
mktopo x16 0xe223 0000:00:01.1 16 16
SO=$(ss2)
chk "start-server.sh: a x16 slot: silent" bash -c "! grep -q 'PCIe link' <<<\"\$1\"" _ "$SO"

echo "== prebuilt engine (step 3) and the native downloader (--downloader native, --import-dir)"
FX=$W/fx; rm -rf "$FX"; mkdir -p "$FX"
fixture() {  # fixture NAME ARGS... : start serve-fixture.py, wait for its info file, print the port
  local n=$1; shift
  python3 -I "$HERE/serve-fixture.py" --work "$FX/$n" --info "$FX/$n.json" "$@" >"$FX/$n.log" 2>&1 & echo $! >> "$W/fetchsrv.pid"
  local i; for i in $(seq 1 100); do [ -f "$FX/$n.json" ] && break; sleep 0.3; done
  python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['port'])" "$FX/$n.json"
}
jget() { python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$FX/$1.json" "$2"; }
EP=$(fixture eng --engine 1)
chk "fixture: the fake https release server is up" test -n "$EP"
EN=$(jget eng name); export SSL_CERT_FILE=$FX/eng/cert.pem
export BLINE_ENGINE_MANIFEST=$FX/eng/pin.json BLINE_ENGINE_URL=https://127.0.0.1:$EP/ok/$EN
machine pe1 1
inst --dry-run --no-serve --port $((BP+190))
chk "prebuilt: dry run on a machine that fits plans the download and verify, runs no build, writes nothing" bash -c "[ $RC = 0 ] && grep -q 'download and verify the prebuilt engine' <<<\"\$1\" && ! grep -q '^build ' '$D/calls.log' 2>/dev/null && [ ! -e '$D/build/xenithium-server' ]" _ "$OUT"
inst_hf --yes --no-serve --port $((BP+190))
chk "prebuilt: a real run installs the pinned release: no build.sh call, the server is in place, no sudo" bash -c "[ $RC = 0 ] && [ \$(grep -c '^build ' '$D/calls.log') = 0 ] && [ -x '$D/build/xenithium-server' ] && [ -f '$D/build/.bline-prebuilt.json' ] && grep -q 'prebuilt engine installed' <<<\"\$1\" && ! grep -q '^sudo' '$D/calls.log'" _ "$OUT"
chk "prebuilt: the installed files are the release's (manifest hashes), the libraries of oneAPI are not in it" bash -c "python3 -I -c \"
import json,hashlib,os,sys
m=json.load(open('$FX/eng/pin.json')); b='$D/build'
assert all(hashlib.sha256(open(os.path.join(b,f['path']),'rb').read()).hexdigest()==f['sha256'] for f in m['files'])
assert not any(n.startswith(('libsycl','libdnnl','libur')) for n in os.listdir(b))\""
inst_hf --yes --no-serve --port $((BP+190))
chk "prebuilt: a rerun skips step 3 and says it is the prebuilt release" bash -c "[ $RC = 0 ] && grep -q 'already built' <<<\"\$1\" && grep -q 'prebuilt release' <<<\"\$1\" && [ \$(grep -c '^build ' '$D/calls.log') = 0 ]" _ "$OUT"
inst_hf --yes --no-serve --build-from-source --port $((BP+190))
chk "prebuilt: --build-from-source over a prebuilt tree compiles (build.sh runs) and the prebuilt marker is gone" bash -c "[ $RC = 0 ] && [ \$(grep -c '^build ' '$D/calls.log') -ge 1 ] && [ ! -e '$D/build/.bline-prebuilt.json' ] && [ -x '$D/build/xenithium-server' ]" _ "$OUT"
machine pe2 1
inst_hf --yes --no-serve --build-from-source --port $((BP+191))
chk "prebuilt: --build-from-source on a fresh machine builds and never touches the release server" bash -c "[ $RC = 0 ] && [ \$(grep -c '^build ' '$D/calls.log') -ge 1 ] && grep -q -- '--build-from-source: the engine is compiled here' <<<\"\$1\" && [ ! -e '$D/build/.bline-prebuilt.json' ]" _ "$OUT"
machine pe3 1
NEO_DIR=$D/home/neo-26.35.1 inst_hf --yes --no-serve --port $((BP+192))
chk "prebuilt: another NEO compute runtime than the pin: builds from source and says why" bash -c "[ $RC = 0 ] && grep -q 'no usable prebuilt engine' <<<\"\$1\" && grep -q 'NEO' <<<\"\$1\" && [ \$(grep -c '^build ' '$D/calls.log') -ge 1 ] && [ ! -e '$D/build/.bline-prebuilt.json' ]" _ "$OUT"
machine pe5 1
python3 -I -c "import json,sys; m=json.load(open(sys.argv[1])); m['release_tag']='PLACEHOLDER'; json.dump(m,open(sys.argv[2],'w'))" "$REPO/scripts/data/engine-release.json" "$D/data/engine-release.json"; BLINE_ENGINE_MANIFEST= inst_hf --yes --no-serve --port $((BP+193))
chk "prebuilt: a PLACEHOLDER pin (nothing published) builds from source and says why" bash -c "[ $RC = 0 ] && grep -q 'PLACEHOLDER' <<<\"\$1\" && [ \$(grep -c '^build ' '$D/calls.log') -ge 1 ]" _ "$OUT"
# F2: nothing is published yet, so a missing pin, a PLACEHOLDER pin and a pin whose git_describe says it was never
# published must all say "no prebuilt engine published yet" and compile here, instead of a download that 404s.
machine pf1 1
rm -f "$D/data/engine-release.json"
BLINE_ENGINE_MANIFEST= inst --dry-run --no-serve --port $((BP+202))
chk "F2: a missing manifest says 'no prebuilt engine published yet' and plans a source build, no prebuilt download" bash -c "[ $RC = 0 ] && grep -q 'no prebuilt engine published yet' <<<\"\$1\" && grep -q 'Compiles the server with oneAPI' <<<\"\$1\" && ! grep -q 'download and verify the prebuilt engine' <<<\"\$1\"" _ "$OUT"
BLINE_ENGINE_MANIFEST= inst_hf --yes --no-serve --port $((BP+202))
chk "F2: a missing manifest compiles from source (build.sh runs) and never pretends a release was installed" bash -c "[ $RC = 0 ] && [ \$(grep -c '^build ' '$D/calls.log') -ge 1 ] && grep -q 'no prebuilt engine published yet' <<<\"\$1\" && ! grep -q 'prebuilt engine installed' <<<\"\$1\"" _ "$OUT"
machine pf2 1
python3 -I -c "import json,sys; m=json.load(open(sys.argv[1])); m['git_describe']='v1.0.0-pc-local-test-not-published'; json.dump(m,open(sys.argv[2],'w'))" "$REPO/tests/install/engine-release-rc7.json" "$D/data/engine-release.json"
BLINE_ENGINE_MANIFEST= inst_hf --yes --no-serve --port $((BP+203))
chk "F2: a pin whose git_describe says not-published is rejected: 'no prebuilt engine published yet', source build, no download" bash -c "[ $RC = 0 ] && grep -q 'no prebuilt engine published yet' <<<\"\$1\" && grep -q 'not-published' <<<\"\$1\" && [ \$(grep -c '^build ' '$D/calls.log') -ge 1 ] && ! grep -q 'prebuilt engine installed' <<<\"\$1\"" _ "$OUT"
machine pf3 1
cp "$REPO/scripts/data/engine-release.json" "$D/data/engine-release.json"
BLINE_ENGINE_MANIFEST= inst --dry-run --no-serve --port $((BP+204))
chk "F2: the pin this repository ships (PLACEHOLDER, nothing published) plans a source build and says so, with no doomed fetch" bash -c "[ $RC = 0 ] && grep -q 'no prebuilt engine published yet' <<<\"\$1\" && grep -q 'PLACEHOLDER' <<<\"\$1\" && ! grep -q 'download and verify the prebuilt engine' <<<\"\$1\"" _ "$OUT"
BLINE_ENGINE_MANIFEST= inst_hf --yes --no-serve --port $((BP+204))
chk "F2: the shipped PLACEHOLDER pin compiles from source and names PLACEHOLDER as the reason" bash -c "[ $RC = 0 ] && grep -q 'PLACEHOLDER' <<<\"\$1\" && grep -q 'no prebuilt engine published yet' <<<\"\$1\" && [ \$(grep -c '^build ' '$D/calls.log') -ge 1 ]" _ "$OUT"
machine pe5b 1
cp "$REPO/tests/install/engine-release-rc7.json" "$D/data/engine-release.json"; BLINE_ENGINE_MANIFEST= inst --dry-run --no-serve --port $((BP+193))
chk "prebuilt: a real pin (the rc7 one, a test fixture) fits the fake matching machine: the dry run plans the download (no network, nothing written), no build" bash -c "[ $RC = 0 ] && grep -q 'download and verify the prebuilt engine' <<<\"\$1\" && grep -q 'github.com/nxtlvlyt/b-line/releases/download/bline-rc7' <<<\"\$1\" || grep -q 'bline-engine-fetch.py fetch' <<<\"\$1\"; [ ! -e '$D/build/xenithium-server' ]" _ "$OUT"
machine pe6 1
BLINE_ENGINE_URL=https://127.0.0.1:$EP/bad/$EN inst_hf --yes --no-serve --port $((BP+194))
chk "prebuilt: a tampered tarball stops step 3 with a plain message and the way out, build dir untouched" bash -c "[ $RC != 0 ] && grep -q 'sha256 mismatch' <<<\"\$1\" && grep -q -- '--build-from-source' <<<\"\$1\" && [ ! -e '$D/build/xenithium-server' ]" _ "$OUT"
inst_hf --yes --no-serve --port $((BP+194))
chk "prebuilt: after the bad tarball, the same command with the good URL finishes" bash -c "[ $RC = 0 ] && [ -f '$D/build/.bline-prebuilt.json' ]" _ "$OUT"
machine pe7 1
BLINE_ENGINE_URL=http://127.0.0.1:$EP/ok/$EN inst_hf --yes --no-serve --port $((BP+195))
chk "prebuilt: a plain http:// engine URL is refused (https only); nothing installed" bash -c "[ $RC != 0 ] && grep -q 'https' <<<\"\$1\" && [ ! -e '$D/build/xenithium-server' ]" _ "$OUT"
machine pe8 1
inst_hf --uninstall --yes --port $((BP+195)) >/dev/null; inst_hf --yes --no-serve --port $((BP+195)) >/dev/null
inst --uninstall --yes --port $((BP+195))
chk "prebuilt: uninstall removes the build dir and the download cache this installer made" bash -c "[ ! -e '$D/build' ] && [ ! -e '$D/home/.bline/cache' ]" _ "$OUT"
# a host with only the oneAPI runtime libraries: no icpx, no cmake, no ninja, no g++ (all the prebuilt path needs)
machine pnc1 1
rm -rf "$D/oneapi/compiler" "$D/bin/cmake" "$D/bin/ninja" "$D/bin/g++"
inst --dry-run --no-serve --port $((BP+190))
chk "prebuilt without a compiler: a B70 (0xe223) host that fits the pin plans the download and asks for no compiler, no build tool and no sudo" bash -c "[ $RC = 0 ] && grep -q 'runtime libraries only' <<<\"\$1\" && grep -q 'download and verify the prebuilt engine' <<<\"\$1\" && ! grep -q 'apt-get install' <<<\"\$1\" && ! grep -q 'would ask before sudo' <<<\"\$1\"" _ "$OUT"
inst_hf --yes --no-serve --port $((BP+190))
chk "prebuilt without a compiler: the run installs the pinned release with zero sudo calls and zero build.sh calls" bash -c "[ $RC = 0 ] && [ \$(grep -c '^sudo' '$D/calls.log') = 0 ] && [ \$(grep -c '^build ' '$D/calls.log') = 0 ] && [ -x '$D/build/xenithium-server' ] && [ -f '$D/build/.bline-prebuilt.json' ] && grep -q 'prebuilt engine installed' <<<\"\$1\"" _ "$OUT"
chk "prebuilt without a compiler: step 2 named the oneAPI runtime it found and installed no oneAPI package and no build tools" bash -c "grep -q 'oneAPI runtime 2026.2.0 found' <<<\"\$1\" && ! grep -q 'install oneAPI and build tools' '$D/calls.log' && ! grep -q 'install build tools' '$D/calls.log'" _ "$OUT"
CARD_DEV_ID=0xe211 machine pnc2 1
rm -rf "$D/oneapi/compiler" "$D/bin/cmake" "$D/bin/ninja" "$D/bin/g++"
inst_hf --yes --no-serve --port $((BP+191))
chk "prebuilt without a compiler: a B60 (0xe211) host, also in the pin's device list, installs the prebuilt engine the same way" bash -c "[ $RC = 0 ] && grep -q 'Arc Pro B60 (24 GB)' <<<\"\$1\" && grep -q 'runtime libraries only' <<<\"\$1\" && [ \$(grep -c '^sudo' '$D/calls.log') = 0 ] && [ \$(grep -c '^build ' '$D/calls.log') = 0 ] && [ -f '$D/build/.bline-prebuilt.json' ]" _ "$OUT"
# the umbrella oneAPI layout: one release folder straight under ONEAPI_ROOT, no <component>/<version> below it
machine pnc3 1
rm -rf "$D/oneapi/compiler" "$D/oneapi/dnnl" "$D/bin/cmake" "$D/bin/ninja" "$D/bin/g++"
mkdir -p "$D/oneapi/2026.2/lib"; : > "$D/oneapi/2026.2/lib/libdnnl.so.3"
inst --dry-run --no-serve --port $((BP+200))
chk "prebuilt, umbrella oneAPI layout (ONEAPI_ROOT/2026.2/lib/libdnnl.so.3, one level down): the runtime is found and the plan needs no compiler, no build tool, no sudo" bash -c "[ $RC = 0 ] && grep -q 'oneAPI runtime 2026.2 found' <<<\"\$1\" && grep -q 'runtime libraries only' <<<\"\$1\" && grep -q 'download and verify the prebuilt engine' <<<\"\$1\" && ! grep -q 'apt-get install' <<<\"\$1\" && ! grep -q 'would ask before sudo' <<<\"\$1\"" _ "$OUT"
inst_hf --yes --no-serve --port $((BP+200))
chk "prebuilt, umbrella oneAPI layout: the run installs the pinned engine with zero sudo and zero build.sh calls" bash -c "[ $RC = 0 ] && [ \$(grep -c '^sudo' '$D/calls.log') = 0 ] && [ \$(grep -c '^build ' '$D/calls.log') = 0 ] && [ -x '$D/build/xenithium-server' ] && [ -f '$D/build/.bline-prebuilt.json' ] && grep -q 'prebuilt engine installed' <<<\"\$1\"" _ "$OUT"
# the apt component layout scripts/install-deps.sh --runtime leaves behind: the SYCL runtime is the compiler's 2026.2,
# oneDNN is its own 2026.1, and there is no icpx and no build tool (the runtime-only host)
machine pnc4 1
rm -rf "$D/oneapi/compiler/2026.2.0" "$D/oneapi/dnnl/2026.2.0" "$D/bin/cmake" "$D/bin/ninja" "$D/bin/g++"
mkdir -p "$D/oneapi/compiler/2026.2/lib" "$D/oneapi/dnnl/2026.1/lib"
: > "$D/oneapi/compiler/2026.2/lib/libsycl.so.8"; : > "$D/oneapi/dnnl/2026.1/lib/libdnnl.so.3"
inst --dry-run --no-serve --port $((BP+201))
chk "prebuilt, apt split runtime layout (compiler/2026.2 libsycl + dnnl/2026.1 libdnnl): reports 2026.2, not oneDNN's 2026.1, so a valid 2026.2 runtime host is not rejected" bash -c "[ $RC = 0 ] && grep -q 'oneAPI runtime 2026.2 found' <<<\"\$1\" && ! grep -q 'oneAPI runtime 2026.1' <<<\"\$1\" && grep -q 'runtime libraries only' <<<\"\$1\"" _ "$OUT"
inst_hf --yes --no-serve --port $((BP+201))
chk "prebuilt, apt split runtime layout: the run installs the pinned engine with zero sudo and zero build.sh calls" bash -c "[ $RC = 0 ] && [ \$(grep -c '^sudo' '$D/calls.log') = 0 ] && [ \$(grep -c '^build ' '$D/calls.log') = 0 ] && [ -x '$D/build/xenithium-server' ] && [ -f '$D/build/.bline-prebuilt.json' ]" _ "$OUT"
# F3: a fresh Ubuntu 26.04 host with a REAL published pin and no oneAPI at all (no icpx, no runtime libraries, no
# build tools, no Level Zero loader). Strict check-compat cannot know a oneAPI version that is not installed yet, so
# step 2 must install the runtime libraries only (scripts/install-deps.sh --runtime) instead of the 4 GB compiler and
# the build tools, and step 3 then downloads the prebuilt engine.
machine pf5 1
rm -rf "$D/oneapi" "$D/bin/cmake" "$D/bin/ninja" "$D/bin/g++"
cat > "$D/bin/sudo" <<X
#!/bin/sh
echo "sudo \$*" >> "\$FAKE_CALLS"
case "\$*" in
  *install-deps.sh*--runtime*)
    mkdir -p "$D/oneapi/compiler/2026.2/lib" "$D/oneapi/dnnl/2026.1/lib" "$D/home/ze-loader-1.34.0/lib"
    : > "$D/oneapi/compiler/2026.2/lib/libsycl.so.8"; : > "$D/oneapi/dnnl/2026.1/lib/libdnnl.so.3"
    : > "$D/home/ze-loader-1.34.0/lib/libze_loader.so.1"; exit 0 ;;
esac
echo "fake sudo: refused" >&2; exit 1
X
chmod +x "$D/bin/sudo"
LIBS= inst --dry-run --no-serve --port $((BP+205))
chk "F3: a fresh host (published pin, no oneAPI, no build tools, no loader) plans install-deps.sh --runtime and no build tools, no loader build" bash -c "[ $RC = 0 ] && grep -q 'install-deps.sh --runtime' <<<\"\$1\" && grep -q 'runtime libraries only' <<<\"\$1\" && ! grep -q 'apt-get install' <<<\"\$1\" && ! grep -q 'build-ze-loader.sh' <<<\"\$1\" && ! grep -q 'install oneAPI and build tools' <<<\"\$1\"" _ "$OUT"
LIBS= inst_hf --yes --sudo --no-serve --port $((BP+205))
unset LIBS
chk "F3: the fresh-host run calls install-deps.sh --runtime (never the full install-deps.sh), no build tools, no loader build, no source build" bash -c "[ $RC = 0 ] && grep -q 'install-deps.sh --runtime' '$D/calls.log' && ! grep -qE 'install-deps\.sh *$' '$D/calls.log' && ! grep -q 'install build tools' '$D/calls.log' && ! grep -q 'build-ze-loader' '$D/calls.log' && ! grep -q '^build ' '$D/calls.log'" _ "$OUT"
chk "F3: after the runtime install step 3 downloads and installs the prebuilt engine (the runtime it just installed fits the pin)" bash -c "[ -x '$D/build/xenithium-server' ] && [ -f '$D/build/.bline-prebuilt.json' ] && grep -q 'prebuilt engine installed' <<<\"\$1\" && grep -q 'oneAPI runtime 2026.2 found' <<<\"\$1\"" _ "$OUT"
unset BLINE_ENGINE_MANIFEST BLINE_ENGINE_URL
chk "prebuilt: the shipped install.sh --help describes the prebuilt default" bash -c "'$RR/scripts/install.sh' --help | grep -q 'downloads and verifies it instead of compiling'"

# ---- native downloader (default in 1.0: models + drafters via bline-fetch.py, no hf or pipx required)
REVN=0123456789abcdef0123456789abcdef01234567
REV8N=1123456789abcdef0123456789abcdef01234567
DREV_Q4=cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
QREVN=2223456789abcdef0123456789abcdef01234567
QDREVN=3323456789abcdef0123456789abcdef01234567
machine nd1 2
cp "$REPO/scripts/data/mirrors.json" "$D/data/"
MT=$W/modelsrc; rm -rf "$MT"; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null "$D/bin/hf" download x/Qwen4-35B-A3B-B-Line-int4 --local-dir "$MT" >/dev/null 2>&1; rm -rf "$MT/.cache" "$MT/.gitattributes"
MT8=$W/modelsrc8; rm -rf "$MT8"; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null "$D/bin/hf" download x/Qwen4-35B-A3B-B-Line-int8 --local-dir "$MT8" >/dev/null 2>&1; rm -rf "$MT8/.cache" "$MT8/.gitattributes"
DT=$W/draftsrc; rm -rf "$DT"; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null "$D/bin/hf" download x/Qwen4-35B-A3B-Dflash2 --local-dir "$DT" >/dev/null 2>&1
QMT=$W/q38src; rm -rf "$QMT"; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null "$D/bin/hf" download Intel/Qwen3.8-Flash-Next-W4A16-AutoRound --local-dir "$QMT" >/dev/null 2>&1; rm -rf "$QMT/.cache"
QDT=$W/q38dsrc; rm -rf "$QDT"; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null "$D/bin/hf" download incoai/Qwen3.8-Flash-Next-DFlash2 --local-dir "$QDT" >/dev/null 2>&1
MP=$(fixture mdl --model "$MT" --rev "$REVN" --extra "$REV8N=$MT8" --extra "$DREV_Q4=$DT" --extra "$QREVN=$QMT" --extra "$QDREVN=$QDT"); export SSL_CERT_FILE=$FX/mdl/cert.pem
python3 -I "$RR/scripts/bline-fetch.py" make-sizes --manifest "$D/data/qwen4-35b-a3b-bline-int4.sha256" --dir "$MT" --out "$D/data/qwen4-35b-a3b-bline-int4.sha256.sizes" >/dev/null 2>&1
python3 -I "$RR/scripts/bline-fetch.py" make-sizes --manifest "$D/data/qwen4-35b-a3b-dflash2.sha256" --dir "$DT" --out "$D/data/qwen4-35b-a3b-dflash2.sha256.sizes" >/dev/null 2>&1
export BLINE_FETCH_URL_TEMPLATE=https://127.0.0.1:$MP/{rev}/{path}
# strip hf, huggingface-cli and pipx from PATH completely for default native tests
rm -f "$D/bin/hf"
NOHF_BIN=$W/nohf-bin; rm -rf "$NOHF_BIN"; mkdir -p "$NOHF_BIN"
for _p in /usr/bin /bin; do
  [ -d "$_p" ] || continue
  for _b in "$_p"/*; do
    _bn=$(basename "$_b")
    case $_bn in hf|huggingface-cli|pipx) continue ;; esac
    [ -L "$NOHF_BIN/$_bn" ] || [ -e "$NOHF_BIN/$_bn" ] || ln -s "$_b" "$NOHF_BIN/$_bn"
  done
done
NOHF_PATH="$D/bin:$W/pbin:$NOHF_BIN"
chk "nohf test env has no hf, huggingface-cli, or pipx on PATH" bash -c "PATH='$NOHF_PATH'; ! command -v hf && ! command -v huggingface-cli && ! command -v pipx"
OUT=$(env HOME="$D/home" BLINE_HOME="$D/home/.bline" BLINE_SYSFS="$D/sys" BLINE_OS_RELEASE="$D/os-release" BLINE_MEMINFO="$D/meminfo" \
  BLINE_KERNEL="7.0.0-44-generic" BLINE_SCRIPTS="$D/scripts" BLINE_DATA="$D/data" PATH="$NOHF_PATH" ONEAPI_ROOT="$D/oneapi" \
  XEN_ONEAPI=/nonexistent FAKE_CALLS="$D/calls.log" BLINE_BUILD="$D/build" BUILD=/wrong/inherited/build BLINE_FAKE_LIBS="libze_loader.so.1 level_zero/ze_api.h" \
  BLINE_FAKE_DISK_GB=500 BLINE_FAKE_MEMLOCK_KB=unlimited BLINE_STAGGER=0 BLINE_TICK=1 BLINE_QUICK_DEATH=2 BLINE_WAIT=60 \
  BLINE_BAKED_REV="$REVN" BLINE_DEV_DRI="$D/dev/dri" SSL_CERT_FILE="$SSL_CERT_FILE" BLINE_FETCH_URL_TEMPLATE="$BLINE_FETCH_URL_TEMPLATE" \
  "$RR/scripts/install.sh" --yes --no-serve --port $((BP+196)) 2>&1 </dev/null); RC=$?
chk "native default (no --downloader flag, no hf/pipx on PATH): pre-baked Qwen4 int4 + DFlash2 drafter both fetched via bline-fetch, ETA + sha256 ok, zero hf calls" bash -c "[ $RC = 0 ] && ! grep -q '^hf ' '$D/calls.log' && ! grep -qi 'pipx' <<<\"\$1\" && grep -q 'ETA' <<<\"\$1\" && grep -q 'sha256 ok' <<<\"\$1\" && [ -f '$D/home/models/qwen4-35b-a3b-w4/.bline-baked' ] && [ -f '$D/home/models/qwen4-35b-a3b-w4/experts-L01.safetensors' ] && [ ! -e '$D/home/models/qwen4-35b-a3b-w4.part' ] && [ -f '$D/home/models-src/Qwen4-35B-A3B-Dflash2/model.safetensors' ] && [ -f '$D/home/models-src/Qwen4-35B-A3B-Dflash2/config.json' ]" _ "$OUT"
# default native: Qwen4 int8 + drafter without hf/pipx
machine nd1_w8 2; cp "$REPO/scripts/data/mirrors.json" "$D/data/"; rm -f "$D/bin/hf"
python3 -I "$RR/scripts/bline-fetch.py" make-sizes --manifest "$D/data/qwen4-35b-a3b-bline-int8.sha256" --dir "$MT8" --out "$D/data/qwen4-35b-a3b-bline-int8.sha256.sizes" >/dev/null 2>&1
python3 -I "$RR/scripts/bline-fetch.py" make-sizes --manifest "$D/data/qwen4-35b-a3b-dflash2.sha256" --dir "$DT" --out "$D/data/qwen4-35b-a3b-dflash2.sha256.sizes" >/dev/null 2>&1
OUT=$(env HOME="$D/home" BLINE_HOME="$D/home/.bline" BLINE_SYSFS="$D/sys" BLINE_OS_RELEASE="$D/os-release" BLINE_MEMINFO="$D/meminfo" \
  BLINE_KERNEL="7.0.0-44-generic" BLINE_SCRIPTS="$D/scripts" BLINE_DATA="$D/data" PATH="$D/bin:$W/pbin:$NOHF_BIN" ONEAPI_ROOT="$D/oneapi" \
  XEN_ONEAPI=/nonexistent FAKE_CALLS="$D/calls.log" BLINE_BUILD="$D/build" BUILD=/wrong/inherited/build BLINE_FAKE_LIBS="libze_loader.so.1 level_zero/ze_api.h" \
  BLINE_FAKE_DISK_GB=500 BLINE_FAKE_MEMLOCK_KB=unlimited BLINE_STAGGER=0 BLINE_TICK=1 BLINE_QUICK_DEATH=2 BLINE_WAIT=60 \
  BLINE_BAKED8_REV="$REV8N" BLINE_DEV_DRI="$D/dev/dri" SSL_CERT_FILE="$SSL_CERT_FILE" BLINE_FETCH_URL_TEMPLATE="$BLINE_FETCH_URL_TEMPLATE" \
  "$RR/scripts/install.sh" --yes --no-serve --bits 8 --port $((BP+196)) 2>&1 </dev/null); RC=$?
chk "native default (no hf/pipx): pre-baked Qwen4 int8 + drafter both fetched via bline-fetch, zero hf calls" bash -c "[ $RC = 0 ] && ! grep -q '^hf ' '$D/calls.log' && [ -f '$D/home/models/qwen4-35b-a3b-w8/.bline-baked' ] && [ -f '$D/home/models-src/Qwen4-35B-A3B-Dflash2/model.safetensors' ]" _ "$OUT"
# default native: pinned Qwen3.8 + drafter (with # blob git-sha1 lines) without hf/pipx
PCI_RCS=00,00,00,00 SHARED_SW=1 machine nd1_q38 4 256; cp "$REPO/scripts/data/mirrors.json" "$D/data/"; rm -f "$D/bin/hf"
python3 -I "$RR/scripts/bline-fetch.py" make-sizes --manifest "$D/data/qwen38-model.sha256" --dir "$QMT" --out "$D/data/qwen38-model.sha256.sizes" >/dev/null 2>&1
python3 -I "$RR/scripts/bline-fetch.py" make-sizes --manifest "$D/data/qwen38-drafter.sha256" --dir "$QDT" --out "$D/data/qwen38-drafter.sha256.sizes" >/dev/null 2>&1
OUT=$(env HOME="$D/home" BLINE_HOME="$D/home/.bline" BLINE_SYSFS="$D/sys" BLINE_OS_RELEASE="$D/os-release" BLINE_MEMINFO="$D/meminfo" \
  BLINE_KERNEL="7.0.0-44-generic" BLINE_SCRIPTS="$D/scripts" BLINE_DATA="$D/data" PATH="$D/bin:$W/pbin:$NOHF_BIN" ONEAPI_ROOT="$D/oneapi" \
  XEN_ONEAPI=/nonexistent FAKE_CALLS="$D/calls.log" BLINE_BUILD="$D/build" BUILD=/wrong/inherited/build BLINE_FAKE_LIBS="libze_loader.so.1 level_zero/ze_api.h" \
  BLINE_FAKE_DISK_GB=500 BLINE_FAKE_MEMLOCK_KB=unlimited BLINE_STAGGER=0 BLINE_TICK=1 BLINE_QUICK_DEATH=2 BLINE_WAIT=60 \
  BLINE_Q38_REV="$QREVN" BLINE_Q38_DRAFT_REV="$QDREVN" BLINE_DEV_DRI="$D/dev/dri" SSL_CERT_FILE="$SSL_CERT_FILE" BLINE_FETCH_URL_TEMPLATE="$BLINE_FETCH_URL_TEMPLATE" \
  "$RR/scripts/install.sh" --model qwen38 --yes --no-serve --port $((BP+196)) 2>&1 </dev/null); RC=$?
chk "native default (no hf/pipx): pinned Qwen3.8 + drafter (# blob git-sha1 + sha256) both fetched via bline-fetch, zero hf calls" bash -c "[ $RC = 0 ] && ! grep -q '^hf ' '$D/calls.log' && [ -f '$D/home/models/qwen38-w4a16-intel/config.json' ] && [ -f '$D/home/models/qwen38-w4a16-intel/model.safetensors.index.json' ] && [ -f '$D/home/models/qwen38-flash-next-dflash2/config.json' ] && [ -f '$D/home/models/qwen38-flash-next-dflash2/model.safetensors' ]" _ "$OUT"
machine nd0 2; cp "$REPO/scripts/data/mirrors.json" "$D/data/"; rm -f "$D/bin/hf"
OUT=$(env HOME="$D/home" BLINE_HOME="$D/home/.bline" BLINE_SYSFS="$D/sys" BLINE_OS_RELEASE="$D/os-release" BLINE_MEMINFO="$D/meminfo" \
  BLINE_KERNEL="7.0.0-44-generic" BLINE_SCRIPTS="$D/scripts" BLINE_DATA="$D/data" PATH="$D/bin:$W/pbin:$NOHF_BIN" ONEAPI_ROOT="$D/oneapi" \
  XEN_ONEAPI=/nonexistent FAKE_CALLS="$D/calls.log" BLINE_BUILD="$D/build" BUILD=/wrong/inherited/build BLINE_FAKE_LIBS="libze_loader.so.1 level_zero/ze_api.h" \
  BLINE_FAKE_DISK_GB=500 BLINE_FAKE_MEMLOCK_KB=unlimited BLINE_BAKED_REV="$REVN" BLINE_DEV_DRI="$D/dev/dri" \
  "$RR/scripts/install.sh" --dry-run --port $((BP+196)) 2>&1 </dev/null); RC=$?
chk "native default: --dry-run plans bline-fetch (no hf/pipx needed)" bash -c "[ $RC = 0 ] && grep -q 'bline-fetch' <<<\"\$1\" && ! grep -qi 'pipx' <<<\"\$1\"" _ "$OUT"
BLINE_TEST_INSECURE=1 BLINE_FETCH_URL_TEMPLATE='https://user:pw@127.0.0.1:1/{rev}/{path}?token=SECRETVALUE123' BREV=$REVN inst --dry-run --downloader native --port $((BP+196))
chk "dry-run plan line: a token or password in the mirror URL is masked; the installer never passes --test-allow-insecure even with BLINE_TEST_INSECURE=1" bash -c "grep -q 'bline-fetch' <<<\"\$1\" && ! grep -q 'SECRETVALUE123' <<<\"\$1\" && ! grep -q 'pw@' <<<\"\$1\" && ! grep -q 'test-allow-insecure' <<<\"\$1\"" _ "$OUT"
# --import-dir: files already on disk under other names; the template points nowhere, so a download would fail
machine nd2 2
cp "$REPO/scripts/data/mirrors.json" "$D/data/"
python3 -I "$RR/scripts/bline-fetch.py" make-sizes --manifest "$D/data/qwen4-35b-a3b-bline-int4.sha256" --dir "$MT" --out "$D/data/qwen4-35b-a3b-bline-int4.sha256.sizes" >/dev/null 2>&1
python3 -I "$RR/scripts/bline-fetch.py" make-sizes --manifest "$D/data/qwen4-35b-a3b-dflash2.sha256" --dir "$DT" --out "$D/data/qwen4-35b-a3b-dflash2.sha256.sizes" >/dev/null 2>&1
IMP=$W/usbdisk; rm -rf "$IMP"; mkdir -p "$IMP/a/b" "$IMP/d"; i=0
while IFS= read -r f; do i=$((i+1)); cp "$MT/$f" "$IMP/a/b/blob$i.bin"; done < <(cd "$MT" && find . -type f -printf '%P\n')
cp "$DT/model.safetensors" "$IMP/d/draft-weights.bin"; cp "$DT/config.json" "$IMP/d/draft-cfg.bin"
for j in 1 2 3; do head -c $((1000 + j)) /dev/urandom > "$IMP/noise$j"; done
BLINE_FETCH_URL_TEMPLATE=https://127.0.0.1:1/{rev}/{path} BREV=$REVN inst --yes --no-serve --import-dir "$IMP" --port $((BP+197))
chk "import-dir: every model + drafter file is found by size then sha256 under another name; nothing is downloaded; installed and verified" bash -c "[ $RC = 0 ] && grep -q 'skipped by size' <<<\"\$1\" && ! grep -q '^hf ' '$D/calls.log' && [ -f '$D/home/models/qwen4-35b-a3b-w4/.bline-baked' ] && [ -f '$D/home/models-src/Qwen4-35B-A3B-Dflash2/model.safetensors' ]" _ "$OUT"
chk "import-dir: the scanned folder is left as it was" bash -c "[ \$(ls '$IMP/a/b' | wc -l) = $i ] && [ -f '$IMP/noise1' ]"
machine nd3 2
cp "$REPO/scripts/data/mirrors.json" "$D/data/"
python3 -I "$RR/scripts/bline-fetch.py" make-sizes --manifest "$D/data/qwen4-35b-a3b-bline-int4.sha256" --dir "$MT" --out "$D/data/qwen4-35b-a3b-bline-int4.sha256.sizes" >/dev/null 2>&1
python3 -I "$RR/scripts/bline-fetch.py" make-sizes --manifest "$D/data/qwen4-35b-a3b-dflash2.sha256" --dir "$DT" --out "$D/data/qwen4-35b-a3b-dflash2.sha256.sizes" >/dev/null 2>&1
IMP2=$W/usbdisk2; rm -rf "$IMP2"; mkdir -p "$IMP2"; cp "$MT/experts-L00.safetensors" "$IMP2/one.bin"
BREV=$REVN inst --yes --no-serve --import-dir "$IMP2" --port $((BP+198))
chk "import-dir: part of the model on disk -> that part is reused, the rest + drafter fetched from the mirror, installed" bash -c "[ $RC = 0 ] && grep -q 'not found on this machine' <<<\"\$1\" && [ -f '$D/home/models/qwen4-35b-a3b-w4/.bline-baked' ] && [ -f '$D/home/models-src/Qwen4-35B-A3B-Dflash2/model.safetensors' ]" _ "$OUT"
machine nd4 2
cp "$REPO/scripts/data/mirrors.json" "$D/data/"
BREV=$REVN inst --yes --no-serve --import-dir "$IMP2" --port $((BP+199))
chk "import-dir without a sizes list: stops with the plain 'pre-filter is mandatory' message, nothing downloaded" bash -c "[ $RC != 0 ] && grep -q 'mandatory' <<<\"\$1\" && ! grep -q 'hf download nxtlvltech' '$D/calls.log' && [ ! -f '$D/home/models/qwen4-35b-a3b-w4/.bline-baked' ]" _ "$OUT"
unset BLINE_FETCH_URL_TEMPLATE SSL_CERT_FILE
chk "native downloader: --downloader with a bad value is refused (exit 2)" bash -c "'$RR/scripts/install.sh' --downloader curl >/dev/null 2>&1; [ \$? = 2 ]"
chk "--help lists --downloader (native default), --import-dir and --mirror" bash -c "'$RR/scripts/install.sh' --help | grep -q -- '--downloader hf|native' && '$RR/scripts/install.sh' --help | grep -q 'native (default)' && '$RR/scripts/install.sh' --help | grep -q -- '--import-dir DIR'"

echo "== --build-from-source and stale-warning regressions"
machine bfs 1
inst --dry-run --build-from-source --port $BP
chk "--build-from-source: accepted, dry run builds nothing and downloads nothing" bash -c "[ $RC = 0 ] && grep -q 'cards: 1 found' <<<\"\$1\" && [ ! -e '$D/build/xenithium-server' ]" _ "$OUT"
inst_hf --yes --no-serve --build-from-source --port $((BP+180))
chk "--build-from-source real run: says the engine is compiled here, build.sh runs once, exit 0" bash -c "[ $RC = 0 ] && grep -q -- '--build-from-source: the engine is compiled here' <<<\"\$1\" && [ \$(grep -c '^build ' '$D/calls.log') -ge 1 ]" _ "$OUT"
chk "install.sh build step has no stale thinking-budget-host / launch-host failure note" bash -c "! grep -qE 'thinking-budget-host|launch-host' <<<\"\$1\" && ! grep -qE 'thinking-budget-host|launch-host' '$REPO/scripts/install.sh'" _ "$OUT"
chk "build.sh builds xenithium-launch by default and does not ignore ctest failure" bash -c "grep -q 'xenithium-launch' '$REPO/scripts/b70/build.sh' && ! grep -q 'ctest.*|| true' '$REPO/scripts/b70/build.sh' && ! grep -q 'thinking-budget-host' '$REPO/scripts/b70/build.sh'"
chk "Dockerfile runs full ctest without stale thinking-budget-host / launch exclusions" bash -c "! grep -qE 'thinking-budget-host|-E.*launch' '$REPO/docker/Dockerfile'"
chk "--help lists --build-from-source and tells it from --from-source" bash -c "'$RR/scripts/install.sh' --help | grep -q -- '--build-from-source   compile the engine' && '$RR/scripts/install.sh' --help | grep -q -- '--from-source '"
echo
echo "$PASS passed, $FAIL failed"
[ $FAIL = 0 ]
