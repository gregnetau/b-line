# Troubleshooting

<sub>Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).</sub>

**Credit:** B-Line is our modified copy of Niluthon's Xenithium (Apache-2.0): the engine is Niluthon's, the Qwen4 port and
the patches on it are ours. Not endorsed by Niluthon. The DFlash2 drafter is RadixArk's; Qwen4-35B-A3B is Qwen's.

Each entry: what you see, the likely cause, a command that checks it, the fix. Every setting, default and message below
was checked against this tree. Some causes are labelled **not reproduced**: the repository has no run that proves them, so
use the check before you act. Speed numbers here are only ones our docs already measured; they are not promises for your box.

Related: [install.md](install.md) (the installer), [server-env.md](server-env.md) (every setting),
[qwen38.md](qwen38.md) ("PCIe link check"), [b70-cookbook.md](b70-cookbook.md) (the manual path and every result).

Contents: [many users are slow](#many-users-are-slow) - [slow first token](#slow-first-token-with-many-users) -
[one user slower than the README](#one-user-is-slower-than-the-readme) - [two cards slow, x1 in lspci, chipset slot](#two-cards-are-slow-or-lspci-shows-x1) -
[peer mailbox error](#the-server-stops-with-zecontextmakememoryresident-failed) - [clock and ASPM step](#clock-and-aspm-step-does-nothing-or-is-refused) -
[kernel](#kernel-problems) - [device lost on kernel 7.0](#device_lost-after-tens-of-minutes-on-kernel-70) - [containers](#start-refused-because-of-a-container) - [one-card crash on a long prompt](#one-card-server-crashes-on-a-long-prompt) -
[answers from another conversation, KV spill on](#answers-from-another-conversation-or-minutes-at-a-quarter-of-the-speed-kv-spill-on-rc8-and-older) -
[low RAM](#install-stops-on-ram-or-the-machine-swaps) - [replies of "!!!!!", WSL2](#replies-of--or-a-keep-alive-warning-windows-wsl2) - [setup and installer](#setup-and-installer-problems)

## Many users are slow

**Symptom.** One user is fast, but with several users at once each one is slower, or some requests wait.

**Likely cause.** `XEN_SLOTS` is how many requests are decoded at the same time; more requests wait in a queue, and the
streams share every step, so each single stream gets slower as more run. That is how it works, not a fault. The default
depends on how you started: `scripts/start-server.sh` uses 4; `scripts/b70/serve-1card.sh` and `serve-2card.sh` use 16.
Our own measure on one card (4 Dec 2026, cookbook "1 card (TP1)"): 334 tok/s for 1 user, 153 each at 4 users, 103 each at
8, 56 each at 16 (773 in total).

**Check.**

```bash
curl -s http://127.0.0.1:8000/metrics | grep -E 'vllm:num_requests_(running|waiting)|vllm:request_queue_time_seconds'
```

(8000 is the default `XEN_PORT`; use your port.) `num_requests_waiting` above 0 for long means requests are queued for a
slot; `request_queue_time_seconds` is how long they waited. With the router (several copies), each copy takes at most
`--max-inflight` requests (default 16, set it to the server's slots); `GET /router/status` (needs your key; do not paste it
anywhere) shows each copy.

**Fix.** Raise `XEN_SLOTS` if your cards have room (each slot has a cost in VRAM: [server-env.md](server-env.md) `XEN_SLOTS`
lists the limits), or run more, smaller copies behind the router (`--copies-of 1` = one card per copy; [install.md](install.md) "The router"). If waiting requests should give up,
`XEN_QUEUE_TIMEOUT=SECONDS` turns them away with HTTP 503 ("The request waited longer than the queue deadline; retry later.");
`XEN_MAX_QUEUE=N` answers HTTP 429 when N are already waiting. Both default to 0 (wait forever, no limit).

## Slow first token with many users

**Symptom.** The first token takes seconds when many requests arrive at once.

**Likely cause.** A request that waits for a free slot waits before its first token. Another cause, **not reproduced** here:
a long prompt ahead of yours has to be read first.

**Check.** The same `/metrics` lines as above (`vllm:request_queue_time_seconds`). With `XEN_REQ_LOG=1` the server prints one
`REQ_DONE` line per finished request with its time to first token, decode time and speed. To measure it, the bench's
`concurrency` and `prefill` scenarios report TTFT ([bench-guide.md](bench-guide.md)).

**Fix.** As above: more slots, more copies, or a queue timeout so callers can retry.

## One user is slower than the README

**Symptom.** Your single request decodes slower than 439-443 tok/s (2 cards) or 334 tok/s (1 card).

**Likely cause.** Those are our measures on our setup. Speed depends on the text, because the drafter keeps a different share
of its guesses. On one card with the drafter on (`proof/PROOF.md`): code and maths 377-426 tok/s (4.6-5.1 tokens per step),
chat 249-267 (about 2.7 per step), free prose 186 (1.8 per step); the median of all 18 runs is 322, and 141 with the drafter
off. Sampling matters too: the proof ran at temperature 0.6 or greedy; `xenithium-bench` defaults to 0.7 and
`--temperature 0` makes every scenario greedy ([bench.md](bench.md)). A request's own temperature wins over `XEN_TEMPERATURE`.
Also, the headline is a weighted mix of categories (`benchmark` suite: code 30 %, reasoning 20 %, prose, json, edit,
summary lower), so a custom `--suite` or `--set` is not comparable.

**Check.** Compare against the per-prompt table in `proof/PROOF.md`, not only the headline. Run `proof/reproduce.sh` against
your server (needs the same engine build, quant and drafter to match). `XEN_REQ_LOG=1` shows tokens per step on your own
requests. In the bench's compare output a change is marked better or WORSE only when it is over 0.5 % and larger than the
run's own spread; unmarked is noise.

**Fix.** Usually none: chat and prose are slower than code by design. If your run is far under the table for the same prompt
type, check the next entries (slots, link width, clocks).

## Two cards are slow, or lspci shows x1

**Symptom.** Two cards are slower than expected, or the installer or `lspci` shows a card at "x1 2.5 GT/s".

**Likely cause.** Two different things.

1. The x1 2.5 GT/s reading is normal and says nothing about your slot. Each B70 has its own PCIe switch on the board between
   the slot and the GPU, and `lspci -vv` on the GPU function reports that internal link. The slot link is the one at the
   host's root port. The installer prints `slot link x<now> (up to x<max>, <speed>)` from the root port.
2. A real narrow slot: a x16 card (B70, B65) in a slot that is x8 or narrower (a bifurcated x8/x8 board, a riser) or a card
   on the chipset. The chipset's link to the CPU (usually x4) is shared with everything else on it. One card still works;
   tensor parallel across cards and the model load are slower. `scripts/start-server.sh` prints a warning in this case and
   never stops the start. Cards lower their link when idle, so the check uses the root port's maximum.

**Check.**

```bash
python3 -I scripts/b70/check-pcie-topo.py
lspci -vv -s <root port>     # read LnkCap (what the slot is wired for) and LnkSta (now; an idle card lowers it)
```

To find the root port, run `readlink -f /sys/bus/pci/devices/<card address>`: it is the first bridge above the card in the
printed path. A tester's 2-card board read x1 2.5 GT/s on both GPUs while the root ports read x16 (CPU slot) and x4 at
8 GT/s (chipset slot): see [qwen38.md](qwen38.md) "PCIe link check". If your board shares lanes between slots and other
parts, your board manual says which; the repository has no data on specific boards, so we do not.

**Fix.** Put the cards in CPU slots wired x16 (or x8/x8 and accept the slower tensor parallel). With a card on the chipset,
`check-pcie-topo.py` gives no `XEN_P2P_MODE` recommendation: we have not tested tensor parallel across a chipset card. The
safe layout is one server per card; if you try tensor parallel and it fails or is slow, set `XEN_P2P_MODE=host`
([transport.md](transport.md)). To silence the start-up check: `XEN_TOPO_CHECK=0`.

## The server stops with "zeContextMakeMemoryResident failed"

**Symptom.** The log says `fabric: zeContextMakeMemoryResident failed for ...` for a peer mailbox, on two or more cards.

**Likely cause.** The two cards do not share a PCIe switch (separate root ports, or the chipset), and the kernel allows
peer-to-peer DMA between such cards only when the host bridge is allowed for it. The message now says so and names the cards
and their link.

**Check.** `dmesg | grep -i p2pdma` (the message points at it).

**Fix.** Set `XEN_P2P_MODE=host` (inter-card data goes through host RAM, no card touches another's memory), or serve one
card per server.

Related, fixed in rc6: on two cards with `XEN_P2P_MODE=host` and `XEN_PF_SEL_OWNER_TP2=1`, the first long prompt could throw
`pair_split_share: rows / buffer sets` and take the server down. Update; the fix has a host test but was not run on two real cards.

## Clock and ASPM step does nothing, or is refused

**Symptom.** Cookbook step 6b (card minimum clock, PCIe policy) changed nothing, or the installer says it skipped it or
could not set it.

**Likely cause.**
- The card is already at its maximum: the installer prints "card clocks already at their maximum, PCIe policy performance" and
  skips. The write sets each card's `min_freq` to its `rp0_freq`, so there is nothing to change.
- The write was refused: it needs root write access to the kernel's sysfs files (sudo, outside a container); a locked-down
  kernel refuses even root ("Operation not permitted"). The installer then warns that the setting is optional, installs and
  serves without it, and tells you to set it by hand.
- The paths differ: the cookbook loop skips a `min_freq` that is not writable, so a different sysfs layout (it differs between
  kernel and driver versions) is a silent no-op by hand.
- The settings do not survive a reboot.

**Check (no root needed).**

```bash
for d in /sys/class/drm/card*/device/tile*/gt*/freq0; do echo "$d min=$(cat $d/min_freq) rp0=$(cat $d/rp0_freq)"; done
cat /sys/module/pcie_aspm/parameters/policy      # the active policy is in [brackets]
```

**Fix.** Re-run step 6b after a reboot, or answer yes when the installer asks. The installer saves the old values in
`clocks.saved` and `aspm.saved` under its home folder, and `--uninstall` puts them back. We did not measure these two settings
on their own, so we cannot say how much each adds (cookbook step 6b).

## Kernel problems

**Symptom.** The installer says "kernel ... is too old"; or, on kernel 7.2.7 and later, a multi-card server crashed about 30 s
after launch; or `XEN_UNCOMPRESSED=all` ended in `UR_RESULT_ERROR_DEVICE_LOST`.

**Likely cause.**
- The cards need the `xe` driver of Linux 7.0 or newer (the installer stops on older ones).
- With runtime 26.35 or 26.44 the driver can compress device memory on cards with peer access (kernel 7.2.7 and later).
  Our first multi-card servers on 7.3.7 crashed because the peer mailboxes were compressed. The default
  `XEN_UNCOMPRESSED=peer` keeps them uncompressed; on stock kernel 7.0 it does nothing.
- `XEN_UNCOMPRESSED=all` on a kernel older than 7.2 ends in `UR_RESULT_ERROR_DEVICE_LOST`.

**Check.** `uname -r`. `echo "$XEN_UNCOMPRESSED"` (empty means `peer`).

**Fix.** Leave `XEN_UNCOMPRESSED` unset. Only `peer` (also when empty), `all` or `none` are accepted; anything else makes
`start-server.sh` exit 1 before anything loads. For `all` on a kernel older than 7.2, `start-server.sh` and the engine warn and
use `peer` instead; `XEN_UNCOMPRESSED_ALL_OLD_KERNEL=1` keeps `all`. Our numbers ran on 7.3.7; two replications ran clean on
Ubuntu's stock 7.0.0-44 (cookbook "Kernel").

## DEVICE_LOST after tens of minutes on kernel 7.0

**Symptom.** One card under sustained serving load, tens of minutes in (about 29 in the report, on bline-rc7.1
`26f7499`, single Arc Pro B70), the log ends with `server: level_zero backend failed with error: 20
(UR_RESULT_ERROR_DEVICE_LOST)`. The kernel log at the crash shows a `ccs` engine timeout and reset, a `bcs` reset, and
a GPU page fault (`Fault response: Unsuccessful -ENOENT`), then a `TD flush timeout`.

**Likely cause.** The 7.0 `xe` driver, not a B-Line setting. On one card the peer mailboxes are not used, and the
driver compresses device memory only on kernel 7.2.7 and later, so `XEN_UNCOMPRESSED=peer` (the default) is not the
trigger. The `ccs` timeout plus `bcs` reset plus `-ENOENT` fault matches the signature tracked upstream in
[intel/compute-runtime#948](https://github.com/intel/compute-runtime/issues/948) (`[GSD-13010]`) on BMG under sustained
Level-Zero inference load. A kernel-only A/B on one box confirmed it: the same build and settings reset on
7.0.0-34-generic and ran clean on 7.3.8-070308-generic. (The `XEN_UNCOMPRESSED=all` failure above is a different,
immediate failure; the guard there already covers it.)

**Check.** `uname -r` (7.0.x is the affected line in the report). In `dmesg` (or `journalctl -k`, as the launcher
reads it): the `Engine reset: engine_class=ccs` and `Fault response: Unsuccessful -ENOENT` lines at the crash time.
The A/B kept `XEN_KV_LEND=off`, `XEN_EXPERT_EXCHANGE=off` and `XEN_PREFIX_CACHE_GIB=2` on both kernels; only the
kernel changed.

**Fix.** Move the box off kernel 7.0. The tested fix is Ubuntu Mainline `7.3.8-070308-generic`, by the reporter
(bodogfoo, #15) on the same Ubuntu 24.04.5 box, same build and settings - a kernel-only A/B: 35+ minutes of heavy
load (9.87M prompt tokens, 94.1 % prefix-cache hit, KV pool to 261,248 of 262,144 tokens, 0 preemptions) with zero
`UR_RESULT_ERROR_DEVICE_LOST`, zero `xe` resets or faults. Our own numbers ran on 7.3.7 and 7.3.8; one Qwen4 copy has
been up over 30 hours of long sessions without it. There is no B-Line setting that avoids this on 7.0.

## Start refused because of a container

**Symptom.** `containers that can reach the cards are running (...); stop them first, or set XEN_OTHER_CONTAINERS_OK=1`.

**Likely cause.** Another docker or podman container can reach the cards. A container counts if it is privileged, has a
`/dev/dri` device, has a device cgroup rule for DRM major 226 or for every major, has an Intel CDI device, or bind-mounts
`/dev` or `/dev/dri`. Containers that map no card do not count, nor B-Line's own.

**Check.** `docker ps` (or `podman ps`), then `docker inspect <name>` for those settings.

**Fix.** Stop that container, or if it does not use the cards, start with `XEN_OTHER_CONTAINERS_OK=1`.

## One-card server crashes on a long prompt

**Symptom.** One card, vision on; the first 64K-token prompt crashes the server with `UR_RESULT_ERROR_OUT_OF_RESOURCES`.

**Likely cause.** `XEN_RESERVE` is the VRAM kept free after loading. With the generic default 0.25 GiB, the KV cache, experts
and vision tower left 0.04 GiB free in our test. The one-card serve script sets 1.6, which is required with vision on.

**Check.** `echo "$XEN_RESERVE"`; with `start-server.sh` the default is 0.25.

**Fix.** `XEN_RESERVE=1.6` on one card (we tested up to 192K-token prompts), or `XEN_VISION=0`. Do not copy the two-card value
(0.9 in `serve-2card.sh`) to a one-card box. Raise `XEN_RESERVE` also if another program needs GPU memory.

## Answers from another conversation, or minutes at a quarter of the speed (KV spill on, rc8 and older)

**Symptom.** With KV spill on (the installer's copies, or `--kv-spill-dir`): now and then an answer ignores the
conversation or draws on another one; for minutes every user runs at about a quarter of the usual speed while the KV pool
fills; the log shows `the prompt outgrew the KV capacity` (rc7.1 and older: the server exits), `runs again from token 0`
(rc8), or the server crashes (SIGSEGV) during a prompt read.

**Cause.** Fixed in rc9: a conversation reloaded from the spill folder could get the saved state of the record next to the
one chosen for it, once the folder held `--kv-spill-records` conversations (64 by default). Every release from rc2 to
rc8 has it (CHANGES.md, rc9).

**Check.** `grep -cE 'runs again from token 0|outgrew the KV capacity' ~/.local/share/bline/logs/*.log` (or your server's
log). On rc9 and later, `curl -s http://127.0.0.1:8000/metrics | grep kv_spill_index_moved` (use your port) counts the reloads that
older releases would have done on the wrong record.

**Fix.** Update to the latest release (rc9 or later) with `scripts/bline-ctl.sh update`. Until then, turn the spill off: `spill_gib=off` in
`~/.local/share/bline/layout`, then `scripts/bline-ctl.sh stop` and `start`; with your own launch, drop `--kv-spill-dir`
(and `XEN_KV_SPILL_DIR`), or add `--kv-spill-records 0`, which stops the bound that moves the records (the list of saved
conversations then grows without a bound).

## Replies of "!!!!!", or a keep-alive WARNING (Windows, WSL2)

**Symptom.** Under Windows 11 + WSL2 the first reply after some idle minutes is garbage (`!!!!!`), and every reply after it
too, until a restart. The log may show `server: WARNING: a reply is N x token ... in a row: garbage output` or
`server: WARNING the idle keep-alive's check answered token ..., not ... as before`.

**Likely cause.** Windows paged the idle card's memory out and it came back wrong (a Reddit r/IntelArc user's WSL2 report:
after about 4 minutes idle; a 1-token request every 45 s prevented it). **Not reproduced** by us: we have no Arc card on
Windows.

**Check.** `grep -E "WSL2 mode|keep-alive|garbage" <the server log>`: is WSL2 mode on, is the keep-alive on (`every 30 s
idle`), did a check fail? `curl -s http://127.0.0.1:8000/metrics | grep -E "idle_keepalive|garbage_replies"`.

**Fix.** Restart the server. Keep the keep-alive on (`XEN_WSL_KEEPALIVE_S` unset or 30; `0` turns it off), and if WSL2
mode was not detected, set `XEN_WSL=1`. Keep the distro alive too (`.wslconfig` `instanceIdleTimeout=-1`). All of it:
[wsl.md](wsl.md).

## Install stops on RAM, or the machine swaps

**Symptom.** The installer stops in step 1 with "RAM: ... GiB available ...", or a 32 GB desktop goes into swap.

**Likely cause.** Each 4-bit server copy copies a 21 GB table into RAM and wants 8 GiB spare. If RAM allows fewer copies than
cards, the installer says so and leaves the last cards unused. The default prefix cache pins 8 GiB more.

**Check.** `free -g`; `scripts/install.sh --dry-run` prints the RAM verdict and changes nothing (a failing RAM check in a dry
run is a warning).

**Fix.** On a host under 40 GiB the installer picks the low-RAM settings itself (`--low-ram auto`, the default):
`XEN_PLE_RESIDENT=0` (the table is read from disk) and `XEN_PREFIX_CACHE_GIB=3`, written into `copies.env` only if that file
does not exist yet; an existing file is never touched, and the installer names the missing lines in a warning. `--low-ram off`
skips them, `--low-ram on` forces them. For a hand-started server set the two variables yourself. See
[install.md](install.md) "Low-RAM hosts". Also close programs or add memory.

## Setup and installer problems

- **Driver folder not found** (`env-neo.sh: no unpacked driver under NEO_DIR=...`). `NEO_DIR` defaults to
  `$HOME/neo-26.44.40734.8`. If your driver is elsewhere, `export NEO_DIR=...`: a plain `NEO_DIR=...` line in your shell is
  not seen by the scripts you start. Or run `scripts/b70/get-neo-26.44.sh` first.
- **Another oneAPI.** `XEN_ONEAPI=DIR` picks another oneAPI (default: newest `>= 2026.2` under `$ONEAPI_ROOT` or `/opt/intel/oneapi`); `XEN_DNNL_ROOT=DIR` picks
  another oneDNN. A folder with `bin/icpx` and `lib` is put on `PATH` and `LD_LIBRARY_PATH`.
- **`dpkg-deb is missing`.** The driver step unpacks Intel's `.deb` files with it, so it needs Debian or Ubuntu. The repository
  documents no Fedora or other rpm-based path; whether it can work there is **not reproduced** and untested.
- **install-deps fails or hangs on a locked package.** `scripts/install-deps.sh` keeps a newer installed GPU runtime (for
  example 26.44 against the lock's 26.35): it is not fetched, pinned back or downgraded; `--allow-downgrade` (or
  `XEN_DEPS_DOWNGRADE=1`) replaces it on purpose. Fetching locked `.deb` files from Launchpad is bounded: if it does not
  answer, the script stops after about 2 minutes (`XEN_DEPS_FETCH_BUDGET` seconds, default 120) and names the apt route
  ([install.md](install.md)).
- **Drafter folder or config missing.** The server now says which: "no such folder" (often a path not mounted into a
  container), "no config.json in this folder", or "config.json names no block drafter". Fix the `--drafter-model` path.
- **Cards found.** The installer finds cards by PCI id: B70 `e223`, B65 `e222`, B60 `e211` (24 GB, accepted with a note about
  the smaller KV pool). Check: `lspci -D | grep -iE 'e223|e222|e211'`. `--pci` picks exact cards.
- **Disk.** About 60 GB for the pre-baked 4-bit model (45 GB download plus room for the rename) plus 1 GB for the drafter.
- **The API cannot be reached from another computer.** Everything listens on 127.0.0.1 by default, and `bline-ctl.sh`
  takes the address from the layout file (`~/.local/share/bline/layout`, line `host=`), not from the defaults in the
  script: [Reach the API from another computer](install.md#reach-the-api-from-another-computer).
- **Not sure what the installer will do.** `scripts/install.sh --dry-run` shows every step and changes nothing.
