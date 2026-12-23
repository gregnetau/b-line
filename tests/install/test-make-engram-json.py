#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
"""Unit tests for scripts/make-engram-json.py (host only, zero GPUs, zero downloads)."""
from __future__ import annotations

import importlib.util
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "make-engram-json.py"

spec = importlib.util.spec_from_file_location("make_engram_json", str(SCRIPT))
assert spec is not None and spec.loader is not None
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

PASS = 0
FAIL = 0


def check(cond: bool, msg: str) -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print(f"FAIL  {msg}", file=sys.stderr)


def write_synthetic_adapter(
    path: Path,
    *,
    d_model: int = 3072,
    d_engram: int = 64,
    license_str: str = "apache-2.0",
    provenance: str = "clean-room",
    fmt: str = "bline-engram-graft-v1",
    insertion_layer: int = 1,
    mhc_target_stream: int = 2,
    tau: float = 0.40,
    alpha: float = 1.0,
) -> None:
    tensors: list[tuple[str, str, list[int], bytes]] = [
        ("layer1.engram_graft.w_val.weight", "BF16", [d_model, d_engram], b"\x00\x3f" * (d_model * d_engram)),
        ("layer1.engram_graft.w_key.weight", "BF16", [d_model, d_engram], b"\x00\x3f" * (d_model * d_engram)),
        ("layer1.engram_graft.norm_e.weight", "F32", [d_engram], struct.pack("<f", 1.0) * d_engram),
        ("layer1.engram_graft.norm_h.weight", "F32", [d_model], struct.pack("<f", 1.0) * d_model),
        ("layer1.engram_graft.norm_k.weight", "F32", [d_model], struct.pack("<f", 1.0) * d_model),
        ("layer1.engram_graft.gate_bias", "F32", [1], struct.pack("<f", -0.25)),
        ("layer1.engram_graft.gamma", "F32", [1], struct.pack("<f", 0.5)),
    ]
    hdr: dict[str, object] = {
        "__metadata__": {
            "license": license_str,
            "provenance": provenance,
            "format": fmt,
            "insertion_layer": str(insertion_layer),
            "mhc_target_stream": str(mhc_target_stream),
            "calibrated_tau": str(tau),
            "alpha": str(alpha),
            "eps": "1e-6",
            "donor": "deepseek-v4.1-l1",
            "recipient": "nemochonk-95b" if mhc_target_stream >= 0 else "muse-30b",
        }
    }
    off = 0
    payload = bytearray()
    for name, dtype, shape, raw in tensors:
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(raw)]}
        payload.extend(raw)
        off += len(raw)
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(payload))


def write_synthetic_table(path: Path, rows: int, w_dtype: str = "F8_E4M3") -> None:
    w_len = rows * 256
    s_len = rows * 8
    hdr = {
        "__metadata__": {"format": "ds41-engram-v1"},
        "layers.1.engram.embed.weight": {"dtype": w_dtype, "shape": [rows, 256], "data_offsets": [0, w_len]},
        "layers.1.engram.embed.scale": {"dtype": "F8_E8M0", "shape": [rows, 8], "data_offsets": [w_len, w_len + s_len]},
    }
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(w_len) + (b"\x7f" * s_len))


def write_minimal_tokenizer(path: Path) -> None:
    tok = {
        "version": "1.0",
        "model": {
            "type": "WordLevel",
            "vocab": {
                "<unk>": 0, "<bos>": 1, "<pad>": 2,
                "The": 3, "the": 4, "THE": 5, " ": 6, "cadquery": 7, "chamfer": 8,
            },
            "unk_token": "<unk>",
        },
        "added_tokens": [],
    }
    path.write_text(json.dumps(tok), encoding="utf-8")


def run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT)] + args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def main() -> int:
    # 1. Primality & canonical Layer-1 primes/multipliers
    primes_ds41 = mod.compute_layer_primes(layer_id=1, bucket_base=16_000_000)
    check(len(primes_ds41) == 24, "canonical Layer-1 has 24 primes")
    check(len(set(primes_ds41)) == 24, "canonical Layer-1 primes are distinct")
    check(sum(primes_ds41) == 384_006_168, f"canonical Layer-1 prime sum == 384,006,168 (got {sum(primes_ds41)})")
    check(primes_ds41[0] == 16_000_057 and primes_ds41[-1] == 16_000_463, "canonical Layer-1 prime endpoints exact")
    mults_ds41 = mod.compute_layer_multipliers(99_092, layer_id=1)
    check(mults_ds41 == mod.CANONICAL_DS41_L1_MULTIPLIERS, "canonical DS4.1 Layer-1 multipliers exact")
    check(all((m & 1) == 1 for m in mults_ds41), "all multipliers are odd")

    with tempfile.TemporaryDirectory(prefix="test-make-engram-") as td:
        root = Path(td)

        # 2. Mode 1: Existing safetensors table + tokenizer + valid Muse & NemoChonk adapters
        tdir = root / "donor"
        tdir.mkdir()
        small_primes = mod.compute_layer_primes(layer_id=1, bucket_base=32)
        small_rows = sum(small_primes)
        write_synthetic_table(tdir / "engram-table.safetensors", small_rows)
        write_minimal_tokenizer(tdir / "tokenizer.json")
        ad_nemo = root / "nemo_graft.safetensors"
        write_synthetic_adapter(ad_nemo, d_model=3072, d_engram=64, mhc_target_stream=2, tau=0.35, alpha=1.0)
        ad_muse = root / "muse_graft.safetensors"
        write_synthetic_adapter(ad_muse, d_model=6656, d_engram=64, mhc_target_stream=-1, tau=0.40, alpha=0.8)

        cp = run_cli([
            "--tables-dir", str(tdir),
            "--adapter", str(ad_nemo),
            "--bucket-base", "32",
            "--alpha", "1.0",
            "--json-report",
        ])
        check(cp.returncode == 0, f"Mode 1 NemoChonk CLI succeeds: {cp.stderr}")
        rep = json.loads(cp.stdout)
        check(rep["table"]["rows"] == small_rows, "Mode 1 rows match sum(primes)")
        check(rep["table"]["compressed_vocab_size"] < rep["table"]["raw_vocab_size"],
              "Mode 1 tokenizer canonicalizer collapses The/the/THE")
        check(len(rep["tokenizer_sha256"]) == 64, "Mode 1 records 64-hex tokenizer_sha256")
        check(len(rep["adapter"]["sha256"]) == 64, "Mode 1 records 64-hex adapter sha256")
        check(rep["adapter"]["arch_guess"] == "nemochonk", "Mode 1 detects nemochonk arch")
        check("--engram-graft" in rep["bline_command"] and "--kv int4" in rep["bline_command"],
              "Mode 1 prints nemochonk bline-server command")
        check("run_engram_pytorch.py" in rep["pytorch_command"] and "--alpha 1" in rep["pytorch_command"],
              "Mode 1 prints run_engram_pytorch.py command")
        check((tdir / "engram-L1.json").is_file(), "Mode 1 wrote engram-L1.json")

        # 3. Mode 3: --verify-only with Muse adapter & human-readable output
        cp_v = run_cli([
            "--tables-dir", str(tdir),
            "--adapter", str(ad_muse),
            "--alpha", "0.75",
            "--verify-only",
        ])
        check(cp_v.returncode == 0, f"Mode 3 --verify-only succeeds: {cp_v.stderr}")
        check("XEN_MUSE_TP2_ROW=0" in cp_v.stdout and "--engram-graft-alpha 0.75" in cp_v.stdout,
              "Mode 3 prints Muse bline-server command with alpha=0.75")
        check("run_engram_pytorch.py" in cp_v.stdout and "--alpha 0.75" in cp_v.stdout,
              "Mode 3 prints PyTorch command with alpha=0.75")

        # 4. Mode 2: Custom docs / code / JSONL folder -> builds engram-table.safetensors + engram-L1.json
        docs_dir = root / "my_docs"
        docs_dir.mkdir()
        (docs_dir / "guide.md").write_text("# CadQuery Notes\nUse `.chamfer(0.5)` on selected edges.\n", encoding="utf-8")
        (docs_dir / "helper.py").write_text("def bevel(workplane, dist):\n    return workplane.edges().chamfer(dist)\n", encoding="utf-8")
        (docs_dir / "qa.jsonl").write_text(
            json.dumps({"messages": [{"role": "user", "content": "How to chamfer?"}, {"role": "assistant", "content": "Call .chamfer()"}]}) + "\n",
            encoding="utf-8",
        )
        out_custom = root / "custom_engram"
        cp_d = run_cli([
            "--docs-dir", str(docs_dir),
            "--tables-dir", str(out_custom),
            "--adapter", str(ad_muse),
            "--bucket-base", "32",
            "--json-report",
        ])
        check(cp_d.returncode == 0, f"Mode 2 --docs-dir succeeds: {cp_d.stderr}")
        rep_d = json.loads(cp_d.stdout)
        check(rep_d["corpus"]["files_count"] == 3, "Mode 2 scanned all 3 docs/code/jsonl files")
        check(rep_d["custom_table_stats"]["active_rows"] > 0, "Mode 2 populated active n-gram buckets")
        check((out_custom / "engram-table.safetensors").is_file(), "Mode 2 wrote engram-table.safetensors")
        check((out_custom / "engram-L1.json").is_file(), "Mode 2 wrote validated engram-L1.json")
        # Round-trip verify Mode 2 output
        cp_dv = run_cli(["--tables-dir", str(out_custom), "--verify-only"])
        check(cp_dv.returncode == 0, f"Mode 2 round-trip --verify-only succeeds: {cp_dv.stderr}")

        # 5. Negative rejection tests (security & schema hygiene)
        bad_lic = root / "bad_lic.safetensors"
        write_synthetic_adapter(bad_lic, license_str="mit")
        cp_bad = run_cli(["--tables-dir", str(tdir), "--adapter", str(bad_lic), "--verify-only"])
        check(cp_bad.returncode == 2 and "apache-2.0" in cp_bad.stderr, "Rejects non-Apache-2.0 adapter")

        bad_prov = root / "bad_prov.safetensors"
        write_synthetic_adapter(bad_prov, provenance="copied")
        cp_bad = run_cli(["--tables-dir", str(tdir), "--adapter", str(bad_prov), "--verify-only"])
        check(cp_bad.returncode == 2 and "clean-room" in cp_bad.stderr, "Rejects non-clean-room adapter")

        bad_layer = root / "bad_layer.safetensors"
        write_synthetic_adapter(bad_layer, insertion_layer=14)
        cp_bad = run_cli(["--tables-dir", str(tdir), "--adapter", str(bad_layer), "--verify-only"])
        check(cp_bad.returncode == 2 and "insertion_layer" in cp_bad.stderr, "Rejects insertion_layer != 1")

        bad_dims = root / "bad_dims.safetensors"
        write_synthetic_adapter(bad_dims, d_engram=30)
        cp_bad = run_cli(["--tables-dir", str(tdir), "--adapter", str(bad_dims), "--verify-only"])
        check(cp_bad.returncode == 2 and "d_engram % 32" in cp_bad.stderr, "Rejects d_engram not multiple of 32")

        cp_bad_l = run_cli(["--tables-dir", str(tdir), "--layer-id", "14", "--verify-only"])
        check(cp_bad_l.returncode == 2 and "--layer-id 1" in cp_bad_l.stderr, "Rejects --layer-id != 1")

        cp_bad_a = run_cli(["--tables-dir", str(tdir), "--alpha", "nan", "--verify-only"])
        check(cp_bad_a.returncode == 2 and "finite" in cp_bad_a.stderr, "Rejects non-finite --alpha")

        bad_tab_dir = root / "bad_tab"
        bad_tab_dir.mkdir()
        write_synthetic_table(bad_tab_dir / "engram-table.safetensors", small_rows + 5)
        write_minimal_tokenizer(bad_tab_dir / "tokenizer.json")
        cp_bad_r = run_cli(["--tables-dir", str(bad_tab_dir), "--bucket-base", "32"])
        check(cp_bad_r.returncode == 2 and "sum(primes" in cp_bad_r.stderr, "Rejects table row count mismatch")

        bad_dtype_dir = root / "bad_dtype"
        bad_dtype_dir.mkdir()
        write_synthetic_table(bad_dtype_dir / "engram-table.safetensors", small_rows, w_dtype="BF16")
        write_minimal_tokenizer(bad_dtype_dir / "tokenizer.json")
        cp_bad_dt = run_cli(["--tables-dir", str(bad_dtype_dir), "--bucket-base", "32"])
        check(cp_bad_dt.returncode == 2 and "F8_E4M3" in cp_bad_dt.stderr, "Rejects non-F8_E4M3 table dtype")

        # 6. --from-engram-json reuse works even without 'tokenizers', and ByteLevel BPE without 'tokenizers' fails loudly
        bpe_dir = root / "bpe_only"
        bpe_dir.mkdir()
        write_synthetic_table(bpe_dir / "engram-table.safetensors", small_rows)
        (bpe_dir / "tokenizer.json").write_text(json.dumps({
            "version": "1.0",
            "model": {"type": "BPE", "vocab": {"<unk>": 0, "<bos>": 1, "<pad>": 2, "Ġthe": 3}, "merges": []},
            "decoder": {"type": "ByteLevel"},
        }), encoding="utf-8")
        cp_reuse = run_cli([
            "--tables-dir", str(bpe_dir),
            "--from-engram-json", str(tdir / "engram-L1.json"),
            "--out", str(bpe_dir / "reused.json"),
        ])
        check(cp_reuse.returncode == 0 and (bpe_dir / "reused.json").is_file(),
              f"--from-engram-json reuses exact token_map/primes cleanly: {cp_reuse.stderr}")
        try:
            import tokenizers as _tok  # noqa: F401
            has_tok = True
        except ImportError:
            has_tok = False
        if not has_tok:
            cp_bpe_fail = run_cli(["--tables-dir", str(bpe_dir), "--bucket-base", "32", "--out", str(bpe_dir / "fail.json")])
            check(cp_bpe_fail.returncode == 2 and "pip install tokenizers" in cp_bpe_fail.stderr,
                  "Refuses ByteLevel BPE tokenizer without 'tokenizers' installed (prevents silent hash mismatch)")

        # 7. Inkling-2-Mini Coda L18 adapter (layer18.engram_graft.*, d_model=2304, insertion_layer=18)
        ink_ad = root / "inkling2_coda18.safetensors"
        tensors_l18 = [
            ("layer18.engram_graft.w_val.weight", "BF16", [2304, 64], b"\x00\x3f" * (2304 * 64)),
            ("layer18.engram_graft.w_key.weight", "BF16", [2304, 64], b"\x00\x3f" * (2304 * 64)),
            ("layer18.engram_graft.norm_e.weight", "F32", [64], struct.pack("<f", 1.0) * 64),
            ("layer18.engram_graft.norm_h.weight", "F32", [2304], struct.pack("<f", 1.0) * 2304),
            ("layer18.engram_graft.norm_k.weight", "F32", [2304], struct.pack("<f", 1.0) * 2304),
            ("layer18.engram_graft.gate_bias", "F32", [1], struct.pack("<f", -0.024)),
            ("layer18.engram_graft.gamma", "F32", [1], struct.pack("<f", 0.388)),
        ]
        hdr_l18 = {
            "__metadata__": {
                "license": "apache-2.0",
                "provenance": "clean-room",
                "format": "bline-engram-graft-v1",
                "donor": "DeepSeek-V4.1-Flash-1214-Layer1",
                "recipient": "Inkling-2-Mini",
                "insertion_layer": "18",
                "calibrated_tau": "0.1",
            }
        }
        off_l18 = 0
        body_l18 = bytearray()
        for nm, dt, sh, raw in tensors_l18:
            hdr_l18[nm] = {"dtype": dt, "shape": sh, "data_offsets": [off_l18, off_l18 + len(raw)]}
            body_l18.extend(raw)
            off_l18 += len(raw)
        hb_l18 = json.dumps(hdr_l18, separators=(",", ":")).encode("utf-8")
        ink_ad.write_bytes(struct.pack("<Q", len(hb_l18)) + hb_l18 + bytes(body_l18))
        cp_l18 = run_cli([
            "--tables-dir", str(tdir),
            "--from-engram-json", str(tdir / "engram-L1.json"),
            "--adapter", str(ink_ad),
            "--verify-only",
        ])
        check(cp_l18.returncode == 0 and "layer=18" in cp_l18.stdout and "--tp 1" in cp_l18.stdout and "XEN_MUSE_" not in cp_l18.stdout,
              f"Coda L18 Inkling2 adapter validates cleanly in make-engram-json.py: rc={cp_l18.returncode} err={cp_l18.stderr}")

    print(f"test-make-engram-json: {PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
