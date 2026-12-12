# Qwen4-35B-A3B on 2x Arc Pro B60 (TP2): fast-path log

Fork notes for the `titan-fastpath` branch. Base: nxtlvlyt/b-line `a7e4885` (rc9), the build in the `xenithium:beta`
image. Box: 4x Arc Pro B60 (BMG-G21, 20 Xe cores, 22.7 GiB, 456 GB/s) behind a Broadcom PCIe Gen4 switch, x8 links,
Ryzen 9 9950X, Linux 7.4.0-rc6, compute runtime 26.35.39758.17 / IGC 2.41.15 (the image's). Served as two TP2 copies
(cards 0,1 and 2,3) behind a router; every leg here runs one TP2 copy on cards 2,3 while the other copy serves.

Settings common to every leg (`prod-b.env`): `int4` checkpoint, 16 slots x 262,144 tokens, `XEN_KV=int8-v4`, vision on,
DFlash 2 drafter (RadixArk Qwen4-35B-A3B-Dflash2), `XEN_DRAFTER_CUT=0`, `XEN_QWEN38_MROPE=1`, `XEN_PF_*_TP2` owner
prefill, `XEN_PREFILL_CHUNK=8192`, `XEN_RESERVE=0.9`, `XEN_PLE_RESIDENT=0`. KV pool 1,825,984 tokens in every leg.

## How a leg is measured

`fp-leg.sh` (titan, not in this repo): start the server on cards 2,3 with the leg's flags / env, then
- `micro.py`: pp4096 (tok/s), chat at 1 / 4 / 16 concurrent streams (aggregate tok/s, 256-token replies, usage-counted),
  codeedit (re-emit a ~2k-token Python file with one rename, greedy; validated), drafter acceptance per phase;
- `parity.py`: 8 fixed greedy prompts (thinking off, 200 tokens), texts compared byte for byte across legs;
- decode-step medians from the server's own log.

One rep per point. Run-to-run noise: c1 about +-5 %, c4 / c16 / codeedit about +-2 %. Claims below are from at least two
alternating repeats.

## Round 1: flags and code fast paths

| Leg | pp4096 | c1 | c4 | c16 | codeedit | greedy text vs base |
|---|---:|---:|---:|---:|---:|---|
| base (stock settings) | 8032 | 198 | 383 | 559 | 396 | - |
| base + `--drafter-feat-tap 1 --step-rows 32 --decode-wire bf16` | 8047 | 226 | 465 | 677 | 582 | 2/8 same |
| r1 build + the same flags | 8064 | 238 | 465 | 676 | 604 | identical to the row above |
| r1 + `XEN_HC_PAIR_NORM=1` | 8052 | 217 | 472 | 678 | 602 | identical |
| r1 + W4A8 prefill | 8518 | 239 | 471 | 671 | 605 | 2/8 same |

The r1 build (commit `1f1988a`) adds the code paths Qwen4's shapes missed (256 experts = 16 route keys per lane,
hidden 2048, 256 columns per card):
- `moe.cpp`: a 16-key decode route instance (`exact16`);
- `moe_rows.cpp`: prefill top-k / top-k+SwiGLU at 16 keys per lane;
- `gdn_core.hpp`: the a/b projection's unrolled ABI-4 instance for hidden 2048;
- `moe_rows_gu.cpp`: W4A8 prefill blocks for 256 columns per card (gate/up 16 tiles, down 8 tiles);
- `tests/test_moe.cpp`: route-record layouts at 256 experts (97/97 pass).

Result: the r1 code paths are speed-neutral within noise and output-identical. The flags are the win.

## Round 2: what each flag gives, and uncompressed device memory

| Leg (r1 build unless noted) | c1 | c4 | c16 | codeedit | greedy text |
|---|---:|---:|---:|---:|---|
| `--step-rows 32 --decode-wire bf16` (tap 0) | 206 | 406 | 633 | 403 | (bf16) |
| `--drafter-feat-tap 1 --step-rows 32` (fp32 wire) | 222 | 455 | 660 | 600 | **identical to base** |
| tap 1 + rows 32 + bf16 wire | 232-238 | 462-465 | 670-676 | 604-608 | 2/8 same as base |
| tap 1 + rows 32 + bf16 + `XEN_UNCOMPRESSED=all` | 229-261 | 520-521 | 819-829 | 627-629 | identical to bf16 |
| stock image, tap 1 + rows 32, fp32 wire | 215-230 | 445-462 | 653-660 | 587-594 | identical to base |
| stock image, tap 1 + rows 32, fp32 wire + `XEN_UNCOMPRESSED=all` | 228-237 | 496-505 | 798-804 | 615-617 | identical to base |

- **`--drafter-feat-tap 1`** is the drafter win: chat acceptance 34.6 % -> 42.6 %, codeedit 3.87 -> 7.67 tokens per
  step. The RadixArk drafter was trained on the next layer's attention input, not the stream mean.
- **`--step-rows 32`**: +4 / +6 / +13 % at c1 / c4 / c16 over 16-row steps. Output unchanged.
- **`--decode-wire bf16`**: +2-3 %, and it is the only flag that changes greedy text (6 of 8 prompts differ from base).
- **`XEN_UNCOMPRESSED=all`**: +3 / +10 / +22 / +4 % at c1 / c4 / c16 / codeedit, output bit-identical, same KV pool.
  On this kernel (7.4-rc6) the runtime compresses device memory for cards with peer access; keeping the GDN state,
  KV and activations uncompressed is what multi-stream steps want. Upstream calls `all` a test switch; their numbers ran
  on 7.3.7 with the default (`peer`).

## Round 3: drafter settings on the exact candidate

Candidate = r1 build + `--drafter-feat-tap 1 --step-rows 32` + `XEN_UNCOMPRESSED=all` (fp32 wire). Each row changes one
setting; tokens per step in brackets (c1 / c4 / codeedit).

| Leg | c1 | c4 | c16 | codeedit | verdict |
|---|---:|---:|---:|---:|---|
| candidate (run 1 / run 2) | 235 / 250 (2.37 / 2.50) | 519 / 505 | 809 / 813 | 616 / 624 (7.5 / 7.6) | - |
| `XEN_DRAFTER_TREE=0` (chains) | 234 (2.34) | 500 (2.26) | 798 | 624 | trees help c4 a little: keep 7 |
| `XEN_DRAFTER_TREE_SEQS=4` | 245 | 505 | 794 | 620 | neutral |
| `--rows32-from 3` | 243 | **449** (1.84) | 805 | 628 | c4 -13 %: keep the default |
| `XEN_DRAFT_VOCAB=65536` | 238 | 507 | 801 | **580** (6.72) | code tokens live past id 65k: keep 98,304 |
| `XEN_DRAFT_VOCAB=0` (full 248k) | 230 | 489 | 794 | 607 | the bigger draft head costs more than it finds |
| `XEN_LOOKUP=0` | 232 | 512 | 804 | 627 | neutral on this mix (helps re-emission in theory) |
| `XEN_ADAPTIVE_DEPTH=0` | 245 (2.98, accept 28 %) | 523 | **772** | 631 | c16 -5 %: keep adaptive |

No drafter setting beats the defaults; the tap was the only drafter lever. Further drafter gains need a better drafter
(or one trained on the served traffic), not settings.

## Re-profile of the candidate (`XEN_DEC_PROFILE=1 XEN_STEP_TIMERS=1`)

ms per decode step, card 0 (512 replayed steps each):

| | c1, before (tap 1, rows 32, bf16, compressed) | c1, candidate | c16, before | c16, candidate |
|---|---:|---:|---:|---:|
| hyper-connection mixers | 1.50 | 1.46-1.49 | 2.27 | 1.79 |
| QSA attention | 0.86 | 0.85-0.87 | 1.07 | 0.96 |
| GDN | 3.15 | 2.57-2.66 | **7.06** | **3.28** |
| MoE | 2.97 | 2.72-2.93 | 5.56 | 3.88 |
| lm_head + pick | 0.64 | 0.64 | 0.72 | 0.66 |
| GPU span | 9.21 | 8.32-8.69 | 16.80 | 10.67 |

One stream, host side: total 9.8-10.5 ms = verify wait 8.4 + drafter pass 0.96 + between steps 0.3 (0.9 while requests
start) + candidates 0.1. Host `perf` during c1: 95 % of the server's CPU samples are the waiting thread's
`sched_yield` in `queueFinish`; the engine's own code is 0.3 %. The host is not a bottleneck.

Compression was costing GDN most: its per-sequence fp32 state (1 MiB per layer per card, read and written every step)
and the step's activations. At 16 streams GDN went from 7.06 to 3.28 ms per step.

### Stage split (commit `4e51f4d`: GDN stage stamps, and the MoE split upstream collects but never printed)

ms per step on the candidate, card 0, one stream (4.0-4.5 rows) / 16 streams:
- GDN: qkvz 1.19 / 1.24 (40 us a layer: 12.6 MB of int8 at ~320 GB/s, 70 % of the card), core 0.75 / 1.75, out 0.42 / 0.43,
  cross-card sum 0.23-0.31 / 0.46-0.51.
- MoE: router 0.19 / 0.20, route 0.20 / 0.21, experts 1.88-2.10 / 3.47, combine + all-reduce 0.42-0.61 / 0.79-0.88.
- QSA: projections 0.32, prep 0.15, attention 0.15 / 0.21, o_proj + sum 0.23 / 0.31.
- The three cross-card sums together: ~0.9 ms of the one-stream step; the 81 hyper-connection mixers (3 launches each):
  1.47 ms.

### Tried and dropped: a 64-item GDN core for few sequences

`7fb682d` (reverted in `7fb3a36`): 2 value rows per item, 64 items per head, the a | b partials kept on 32 items so the
bits stay the same (GPU gate: the same 2 pre-existing failures as the 32-item core). `xenithium-probe gdn` on
uncompressed memory: core 10.8 / 17.4 us at 1 / 4 rows with 32 items, 12.2 / 19.3 us with 64. The core's 29 us in the
first probe was the compressed state store, not idle threads.

### Stability of the candidate

`soak-leg.sh`, stock image, tap 1 + rows 32 + fp32 wire + `XEN_UNCOMPRESSED=all`, 15 minutes of chat at 16 streams:
61 rounds x 48 requests, 801-845 tok/s (no drift), 0 dropped, no `xe` lines in the kernel log, the greedy texts after
the soak identical to base (8/8).

### The layer mixers (commit `acf5fea`)

The 80 layer mixers read `input_mix_weight_down` (260 x 8192) and `_up` (8192 x 256) as int8, replicated on both cards:
4.2 MB each, ~340 MB a step, a 0.75 ms floor. ms per step, card 0, one stream / 16 streams: norm 0.20 / 0.23,
down 0.69 / 0.82, up + owner share 0.68 / 1.20. Each 2.1 MB GEMM takes ~8.6 us at one stream: 4.6 us of reads and ~4 us
of a launch's fixed cost. Fusing the norm into the down GEMM would save at most ~0.2 ms; the fixed cost of ~600 launches
a step is the larger, shared overhead.

## Prompt reading (round 8)

`ppsweep.py` (random ids, unique per call): TTFT 29 / 50 / 129 / 505 / 2,142 ms at 64 / 256 / 1,024 / 4,096 / 16,384
tokens on the candidate, the same as production settings within 1 % (prefill is compute-bound; compression does not
touch it). `XEN_PREFILL_GRAPHS=1`: no gain (the 64-token call records on its second sighting). `XEN_PREFILL_CHUNK=16384`
(vs 8,192): 16k prompts 3.5 % slower. Turns resumed from the prefix cache (60-400 new tokens on a 16k+ prefix) take
80-350 ms, noise-dominated between identical legs.

## Long context (round 7)

`longctx.py`: a prompt of N tokens of unique code modules (no prefix reuse), then a 256-token greedy answer, two
alternating repeats each:

| | prefill 29k | decode at 29k | prefill 87k | decode at 87k |
|---|---:|---:|---:|---:|
| production settings | 7,382-7,384 | 211-213 | 7,231-7,233 | 200-203 |
| candidate | 7,451-7,455 | 256-258 (+21 %) | 7,299-7,304 | 271 (+35 %) |

Draft trees past 7 nodes are refused (`--drafter-tree 0..7`); `XEN_SEG_ROWS=8` is neutral (c1 247, c4 507, c16 805,
codeedit 613) and frees no KV (the pool stays 1,825,984 tokens).

## Rounds 9-15: what else was tried

| Change | Result | Output |
|---|---|---|
| Compute runtime 26.40 + IGC 2.42 (the host's, mounted over the image's 26.35 / 2.41) | c4 500-513 vs 513, c16 807-817 vs 795-796, c1 / codeedit noise: neutral | identical |
| Auto k split aiming at 1,024 / 2,048 items (max split 32; reverted switch `070a2bd`) | qkvz -0.07 ms a step, QSA projections and mixer GEMMs slower; c4 466-509 vs 507-514 | differs (sum order) |
| `XEN_HC_PAIR_NORM=1` (GDN / QSA sums in the MLP mixer's norm) | codeedit 603-607 vs 617-626, c16 785-795 vs 794-808 | identical |
| `XEN_PREFILL_MOE=w4a8` | prefill +5.6 % (8,518 vs 8,064 at 4k) | KL 0.021, top-1 93.8 %, ppl 3.011 -> 3.046 |
| `XEN_PREFILL_WIRE=bf16` | prefill +0.7 % | KL 0.020, top-1 93.7 %, ppl -> 3.050 |
| The candidate (tap 1, rows 32, uncompressed) | - | KL 0, every one of 11,392 prompt rows identical |

KL: `kl_dump.py` / `kl_cmp.py` (titan) take the top-20 prompt log-probs of four fixed texts (11,392 positions: C++, two
docs, C++ engine code) from each leg and compare them with the production settings: mean KL(prod || leg) on prod's top 20
plus the tail mass, top-1 agreement, ppl of the texts' own next tokens. Two runs of the production settings give KL 0
(deterministic). The bf16 prompt wire's KL is a stand-in for the bf16 decode wire's (+2-3 % decode), which these dumps
cannot see.

## The proposed production change

Three lines in each copy's settings file (`prod-a.env`, `prod-b.env`) and a restart, no image or command change:

```
XEN_DRAFTER_FEAT_TAP=1
XEN_STEP_ROWS=32
XEN_UNCOMPRESSED=all
```

Checked as env lines alone (no CLI flags) on the stock image: the log shows the attention-input tap, 32-row steps and
uncompressed allocations; greedy texts identical to base. Alternating legs, one TP2 copy:

| | c1 | c4 | c16 | codeedit | pp4096 |
|---|---:|---:|---:|---:|---:|
| production settings (2 runs) | 192-197 | 399-406 | 558-562 | 396-397 | 8,030 |
| the three lines (2 runs) | 222-242 | 503-516 | 794-796 | 617-620 | 8,111 |
| | +13-25 % | +26 % | +42 % | +56 % | +1 % |

Long context (round 7): decode +21 % at 29k tokens, +35 % at 87k.

Agent-traffic replay (round 16; `replay_bline.py`: 4 agents, 75k -> 118k-token conversations resent each turn with
~4.2k new tokens, up to 1,536 reply tokens with reasoning at temperature 0.6, 10 minutes, byte-identical prompts in both
legs; the shape measured from the production OpenHands traffic):

| | requests | agg tok/s | per-request tok/s | accept | tokens per step | TTFT mean / p90 | prefix hit |
|---|---:|---:|---:|---:|---:|---:|---:|
| production settings | 123 | 275.4 | 107.5 | 38.6 % | 2.26 | 1.30 / 1.95 s | 94.9 % |
| the three lines | 152 | 335.1 (+22 %) | 150.1 (+40 %) | 49.9 % | 3.14 | 1.30 / 1.85 s | 94.9 % |

`apply-fastpath.sh` / `revert-fastpath.sh` (titan,
`/mnt/ai_data/bline/fastpath`) back up the env files and restart copy B, then copy A once it is idle (the router skips a
copy that is down).

## Drafter research (no download yet)

Other DFlash 2 drafters for Qwen4-35B-A3B on Hugging Face, same shape as RadixArk's (5 layers, block 8, 395M, BF16):
- `incoai/Qwen4-35B-A3B-DFlash2`: RadixArk's fine-tuned on long-context data.
- `OceanZ/Qwen4-35B-A3B-DFlash2`: continued from incoai on agentic traces (repo audit / fix turns); its card reports
  per-position acceptance .830/.694/.580/.482/.399/.326/.265 vs incoai's .821/.680/.567/.472/.393/.321/.264. Its
  `config.json` adds `aux_hidden_state`, which this loader may refuse (it accepts unknown keys only at neutral values).
- `dymoo/Qwen4-35B-A3B-DFlash2`: own training, block 16 (up to 15 drafts) with an `attn_mix` (= tap 1) and an `hc_mean`
  (= tap 0) track. At 7 drafts its attn_mix track ties RadixArk / incoai (3.74 vs 3.69 / 3.72 tokens per step on
  their 12-prompt A100 bench); block 16 needs loader work here.
The same card's attn_mix table also shows the tap matters more than the checkpoint (RadixArk 2.70 tokens per step on
the hc_mean tap vs 3.69 on attn_mix), matching round 2 here.
