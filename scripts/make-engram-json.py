#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
"""1-command UX helper to build & validate Layer-1 `engram-L1.json` / `engram.json` manifests.

Supports three workflows:
  1. Local donor Layer-1 safetensors directory (`--tables-dir` / `--table-file`):
     Inspects the safetensors header in O(1) (no copying of 100+ GiB tables), derives or
     validates the compressed `token_map`, 24 prime bucket sizes, 4 odd hash multipliers,
     and exact `tables_in_place` byte offsets, then writes a validated `engram-L1.json`
     (or `engram.json`) ready for `bline-server --engram-graft` and `run_engram_pytorch.py`.
  2. Custom docs / code / JSONL folder (`--docs-dir`):
     Recursively scans a folder of text/code/JSONL files, computes deterministic corpus
     digests and Layer-1 bucket coverage, and optionally emits a compact custom FP8
     E4M3 + UE8M0 `engram-table.safetensors` alongside its validated `engram-L1.json`.
  3. Adapter & manifest verification (`--adapter`, `--verify-only`):
     Validates adapter SHA256, Apache-2.0 clean-room metadata, dims (`d_model`, `d_engram`),
     layer ID (`insertion_layer == 1`), `tau`, `alpha`, tokenizer hash, and table geometry,
     and prints exact copy-paste `bline-server` and `run_engram_pytorch.py` commands.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import struct
import sys
import unicodedata
from pathlib import Path
from typing import Any

FORMAT_TAG = "ds41-engram-v1"
ENCODING_TAG = "e4m3_e8m0_32_row264"
ROW_BYTES = 264
WEIGHT_COLS = 256
SCALE_COLS = 8
NUM_HEADS = 8
MAX_NGRAM_SIZE = 4
PRIMES_PER_LAYER = (MAX_NGRAM_SIZE - 1) * NUM_HEADS  # 24
MULTS_PER_LAYER = MAX_NGRAM_SIZE  # 4
DEFAULT_LAYER_ID = 1
DEFAULT_BUCKET_BASE = 16_000_000
DEFAULT_PAD_ID = 2

# Exact canonical Layer-1 multipliers for DeepSeek-V4.1's 99,092-token compressed vocab
# (numpy.random.default_rng(10007 * 1), bound = (INT64_MAX // 99092) // 2, vals * 2 + 1).
CANONICAL_DS41_L1_COMPRESSED_VOCAB = 99_092
CANONICAL_DS41_L1_MULTIPLIERS = [
    76632096046245,
    4839876093313,
    35959672319349,
    73987337458391,
]

ALLOWED_DOC_EXTS = {
    ".md", ".txt", ".rst", ".py", ".c", ".cc", ".cpp", ".h", ".hpp",
    ".rs", ".go", ".js", ".ts", ".tsx", ".jsx", ".java", ".sh",
    ".json", ".jsonl", ".yaml", ".yml", ".toml", ".sql", ".csv",
}

ADAPTER_TENSOR_ALIASES: dict[str, tuple[str, ...]] = {
    "w_val": ("layer1.engram_graft.w_val.weight", "layer18.engram_graft.w_val.weight", "W_val", "W_proj"),
    "w_key": ("layer1.engram_graft.w_key.weight", "layer18.engram_graft.w_key.weight", "W_key", "W_k"),
    "norm_e": ("layer1.engram_graft.norm_e.weight", "layer18.engram_graft.norm_e.weight", "norm_e"),
    "norm_h": ("layer1.engram_graft.norm_h.weight", "layer18.engram_graft.norm_h.weight", "norm_h", "W_q"),
    "norm_k": ("layer1.engram_graft.norm_k.weight", "layer18.engram_graft.norm_k.weight", "norm_k"),
    "gate_bias": ("layer1.engram_graft.gate_bias", "layer18.engram_graft.gate_bias", "gate_bias", "b_g"),
    "gamma": ("layer1.engram_graft.gamma", "layer18.engram_graft.gamma", "gamma", "gamma_0"),
}

TABLE_CANDIDATE_RELPATHS = (
    "engram-tables/engram-L1.safetensors",
    "engram-layers.1/engram-L1.safetensors",
    "engram-L1.safetensors",
    "engram-table.safetensors",
    "model-00047-of-00048.safetensors",
)


# ---------- Math & Hashing Primitives (stdlib-only, deterministic) ----------

def is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin primality check valid for all 64-bit integers."""
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n % p == 0:
            return n == p
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in small:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def compute_layer_primes(
    layer_id: int = DEFAULT_LAYER_ID,
    bucket_base: int = DEFAULT_BUCKET_BASE,
    n_heads: int = NUM_HEADS,
    max_ngram_size: int = MAX_NGRAM_SIZE,
) -> list[int]:
    """Compute the 24 distinct prime bucket sizes above `bucket_base` for Layer 1."""
    if layer_id != 1:
        raise ValueError(f"Only insertion/table layer_id == 1 is supported (got {layer_id})")
    if bucket_base < 2:
        raise ValueError(f"bucket_base must be >= 2 (got {bucket_base})")
    seen: set[int] = set()
    primes: list[int] = []
    for _ in range(max_ngram_size - 1):
        cur = bucket_base - 1
        for _ in range(n_heads):
            cand = cur + 1
            while not is_prime(cand) or cand in seen:
                cand += 1
            cur = cand
            seen.add(cand)
            primes.append(cand)
    return primes


def compute_layer_multipliers(
    compressed_vocab_size: int,
    layer_id: int = DEFAULT_LAYER_ID,
    max_ngram_size: int = MAX_NGRAM_SIZE,
) -> list[int]:
    """Compute odd 64-bit multipliers matching DeepSeek's PCG64 RNG (`10007 * layer_id`)."""
    if compressed_vocab_size < 1:
        raise ValueError(f"compressed_vocab_size must be >= 1 (got {compressed_vocab_size})")
    if layer_id == 1 and max_ngram_size == 4 and compressed_vocab_size == CANONICAL_DS41_L1_COMPRESSED_VOCAB:
        return list(CANONICAL_DS41_L1_MULTIPLIERS)
    max_i64 = (1 << 63) - 1
    bound = max(1, (max_i64 // compressed_vocab_size) // 2)
    try:
        import numpy as np  # type: ignore
        rng = np.random.default_rng(10007 * layer_id)
        vals = rng.integers(0, bound, size=(max_ngram_size,), dtype=np.int64)
        return [int(v) * 2 + 1 for v in vals]
    except ImportError:
        # Pure-stdlib deterministic fallback when numpy is absent (non-DS41 custom vocabs).
        out: list[int] = []
        for k in range(max_ngram_size):
            digest = hashlib.sha256(f"ds41-engram-mult:{layer_id}:{compressed_vocab_size}:{k}".encode()).digest()
            raw = int.from_bytes(digest[:8], "little") % bound
            out.append(raw * 2 + 1)
        return out


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> tuple[str, int]:
    """Stream SHA-256 hex digest and exact file byte size."""
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
            total += len(buf)
    return h.hexdigest(), total


# ---------- Safetensors Header Reader (O(1), stdlib-only) ----------

def read_safetensors_header(path: Path) -> tuple[int, dict[str, Any], int]:
    """Read `(header_bytes_total, header_json, file_size_bytes)` without loading tensor payloads."""
    size_bytes = path.stat().st_size
    if size_bytes < 8:
        raise ValueError(f"Safetensors file too small ({size_bytes} bytes): {path}")
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        if hdr_len == 0 or hdr_len > 256 * 1024 * 1024 or 8 + hdr_len > size_bytes:
            raise ValueError(f"Invalid safetensors header length ({hdr_len}) in {path}")
        raw = f.read(hdr_len)
    if len(raw) != hdr_len:
        raise ValueError(f"Truncated safetensors header in {path}")
    header = json.loads(raw.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Safetensors header is not a JSON object: {path}")
    return 8 + hdr_len, header, size_bytes


# ---------- Tokenizer Canonicalizer -> Compressed `token_map` ----------

_WS_RE = re.compile(r"[ \t\r\n]+")


def _stdlib_normalize_token(text: str) -> str:
    """Pure-stdlib NFKC -> NFD -> strip combining accents -> lower -> collapse ws -> strip (preserving single space)."""
    s = unicodedata.normalize("NFKC", text)
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.lower()
    s = _WS_RE.sub(" ", s)
    if s == " ":
        return " "
    return s.strip()


def build_token_map_from_tokenizer(tokenizer_path: Path) -> tuple[list[int], int, int]:
    """Derive `(token_map, compressed_vocab_size, raw_vocab_size)` from HuggingFace `tokenizer.json`.

    Uses `tokenizers` (Rust backend) when installed for 100% bit-exact parity with DeepSeek-V4.1's
    reference normalizer; falls back to pure-stdlib `unicodedata` + JSON vocab parsing otherwise.
    """
    try:
        from tokenizers import Regex, Tokenizer, normalizers  # type: ignore

        tok = Tokenizer.from_file(str(tokenizer_path))
        vocab_size = tok.get_vocab_size(with_added_tokens=True)
        sentinel = "\ue000"
        norm = normalizers.Sequence([
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ])
        key_to_new: dict[str, int] = {}
        lookup = [0] * vocab_size
        for tid in range(vocab_size):
            text = tok.decode([tid], skip_special_tokens=False)
            if "\ufffd" in text:
                key = tok.id_to_token(tid) or ""
            else:
                normalized = norm.normalize_str(text)
                key = normalized if normalized else text
            nid = key_to_new.get(key)
            if nid is None:
                nid = len(key_to_new)
                key_to_new[key] = nid
            lookup[tid] = nid
        return lookup, len(key_to_new), vocab_size
    except ImportError:
        raw = json.loads(tokenizer_path.read_text(encoding="utf-8"))
        dec_type = ((raw.get("decoder") or {}).get("type") or "") if isinstance(raw.get("decoder"), dict) else ""
        mdl_type = ((raw.get("model") or {}).get("type") or "") if isinstance(raw.get("model"), dict) else ""
        if dec_type in ("ByteLevel", "Metaspace", "BPEDecoder") or mdl_type == "BPE":
            raise RuntimeError(
                f"Tokenizer {tokenizer_path} uses {mdl_type or dec_type} encoding, which requires the "
                f"'tokenizers' package for bit-exact DeepSeek-V4.1 hashing "
                f"(install with: pip install tokenizers, or pass --from-engram-json <existing engram.json>)."
            )
        vocab_map: dict[int, str] = {}
        model_vocab = (raw.get("model") or {}).get("vocab")
        if isinstance(model_vocab, dict):
            for tok_s, tid in model_vocab.items():
                if isinstance(tid, int) and tid >= 0:
                    vocab_map[tid] = tok_s
        for added in raw.get("added_tokens") or []:
            if isinstance(added, dict) and isinstance(added.get("id"), int) and isinstance(added.get("content"), str):
                vocab_map[added["id"]] = added["content"]
        if not vocab_map:
            raise ValueError(f"Could not extract vocabulary from {tokenizer_path}")
        vocab_size = max(vocab_map.keys()) + 1
        key_to_new = {}
        lookup = [0] * vocab_size
        for tid in range(vocab_size):
            text = vocab_map.get(tid, f"<unk_{tid}>")
            if "\ufffd" in text:
                key = text
            else:
                normalized = _stdlib_normalize_token(text)
                key = normalized if normalized else text
            nid = key_to_new.get(key)
            if nid is None:
                nid = len(key_to_new)
                key_to_new[key] = nid
            lookup[tid] = nid
        return lookup, len(key_to_new), vocab_size


# ---------- Table Inspection & Custom Docs/Code/JSONL Builder ----------

def find_layer1_table_file(tables_dir: Path, explicit_file: Path | None) -> Path:
    if explicit_file is not None:
        if not explicit_file.is_file():
            raise FileNotFoundError(f"Layer-1 table safetensors not found: {explicit_file}")
        return explicit_file.resolve()
    for rel in TABLE_CANDIDATE_RELPATHS:
        cand = tables_dir / rel
        if cand.is_file():
            return cand.resolve()
    # Fallback: scan top-level *.safetensors for `layers.1.engram.embed.weight`
    if tables_dir.is_dir():
        for cand in sorted(tables_dir.glob("*.safetensors")):
            try:
                _, hdr, _ = read_safetensors_header(cand)
            except Exception:
                continue
            if "layers.1.engram.embed.weight" in hdr and "layers.1.engram.embed.scale" in hdr:
                return cand.resolve()
    raise FileNotFoundError(
        f"No Layer-1 Engram safetensors found under {tables_dir} "
        f"(checked {', '.join(TABLE_CANDIDATE_RELPATHS)} and *.safetensors)"
    )


def inspect_layer1_table(table_path: Path, layer_id: int = DEFAULT_LAYER_ID) -> dict[str, Any]:
    """Validate Layer-1 FP8 E4M3 weight + UE8M0 scale tensors and return `tables_in_place['1']` entry."""
    header_bytes, hdr, size_bytes = read_safetensors_header(table_path)
    w_name = f"layers.{layer_id}.engram.embed.weight"
    s_name = f"layers.{layer_id}.engram.embed.scale"
    if w_name not in hdr or s_name not in hdr:
        raise ValueError(
            f"Table {table_path} is missing required tensors '{w_name}' and/or '{s_name}'"
        )
    tw = hdr[w_name]
    ts = hdr[s_name]
    w_dtype = tw.get("dtype")
    s_dtype = ts.get("dtype")
    if w_dtype != "F8_E4M3":
        raise ValueError(f"{w_name} dtype must be F8_E4M3 (got {w_dtype!r})")
    if s_dtype not in ("F8_E8M0", "U8"):
        raise ValueError(f"{s_name} dtype must be F8_E8M0 or U8 (got {s_dtype!r})")
    w_shape = tw.get("shape")
    s_shape = ts.get("shape")
    if not (isinstance(w_shape, list) and len(w_shape) == 2 and w_shape[1] == WEIGHT_COLS):
        raise ValueError(f"{w_name} shape must be [rows, {WEIGHT_COLS}] (got {w_shape!r})")
    if not (isinstance(s_shape, list) and len(s_shape) == 2 and s_shape[1] == SCALE_COLS):
        raise ValueError(f"{s_name} shape must be [rows, {SCALE_COLS}] (got {s_shape!r})")
    rows = int(w_shape[0])
    if rows <= 0 or int(s_shape[0]) != rows:
        raise ValueError(f"Row count mismatch between weight ({w_shape[0]}) and scale ({s_shape[0]})")

    for name, info, cols in ((w_name, tw, WEIGHT_COLS), (s_name, ts, SCALE_COLS)):
        offs = info.get("data_offsets")
        if not (isinstance(offs, list) and len(offs) == 2):
            raise ValueError(f"{name} missing valid data_offsets")
        lo, hi = int(offs[0]), int(offs[1])
        expected = rows * cols
        if hi - lo != expected:
            raise ValueError(f"{name} byte span {hi - lo} != rows*{cols} ({expected})")
        if lo < 0 or header_bytes + hi > size_bytes:
            raise ValueError(f"{name} offsets [{lo}, {hi}] exceed file size {size_bytes}")

    return {
        "path": str(table_path.resolve()),
        "rows": rows,
        "header_bytes": header_bytes,
        "size_bytes": size_bytes,
        "tensors": {
            s_name: {
                "dtype": s_dtype,
                "shape": [rows, SCALE_COLS],
                "data_offsets": [int(ts["data_offsets"][0]), int(ts["data_offsets"][1])],
            },
            w_name: {
                "dtype": w_dtype,
                "shape": [rows, WEIGHT_COLS],
                "data_offsets": [int(tw["data_offsets"][0]), int(tw["data_offsets"][1])],
            },
        },
    }


def _extract_text_from_jsonl(path: Path) -> str:
    chunks: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                chunks.append(line)
                continue
            if isinstance(obj, dict):
                for key in ("text", "content", "prompt", "completion", "output", "body"):
                    val = obj.get(key)
                    if isinstance(val, str) and val:
                        chunks.append(val)
                msgs = obj.get("messages")
                if isinstance(msgs, list):
                    for m in msgs:
                        if isinstance(m, dict) and isinstance(m.get("content"), str):
                            chunks.append(m["content"])
            elif isinstance(obj, str):
                chunks.append(obj)
    return "\n".join(chunks)


def scan_docs_folder(docs_dir: Path) -> dict[str, Any]:
    """Deterministically scan a folder of docs/code/JSONL files and extract corpus stats + tokens."""
    if not docs_dir.is_dir():
        raise FileNotFoundError(f"Docs directory not found: {docs_dir}")
    files = sorted(
        p for p in docs_dir.rglob("*")
        if p.is_file() and (p.suffix.lower() in ALLOWED_DOC_EXTS or p.suffix == "")
    )
    if not files:
        raise ValueError(f"No readable docs/code/JSONL files found under {docs_dir}")
    corpus_hash = hashlib.sha256()
    total_bytes = 0
    total_words = 0
    vocab: dict[str, int] = {"<pad>": 0, "<unk>": 1, "<bos>": 2}
    token_stream: list[int] = []
    for p in files:
        rel = p.relative_to(docs_dir).as_posix()
        raw = p.read_bytes()
        total_bytes += len(raw)
        corpus_hash.update(rel.encode("utf-8") + b"\x00" + raw + b"\x00")
        text = _extract_text_from_jsonl(p) if p.suffix.lower() == ".jsonl" else raw.decode("utf-8", errors="replace")
        words = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text)
        total_words += len(words)
        for w in words:
            norm = _stdlib_normalize_token(w) or w
            tid = vocab.get(norm)
            if tid is None:
                tid = len(vocab)
                vocab[norm] = tid
            token_stream.append(tid)
    return {
        "files_count": len(files),
        "total_bytes": total_bytes,
        "total_words": total_words,
        "unique_tokens": len(vocab),
        "corpus_sha256": corpus_hash.hexdigest(),
        "vocab": vocab,
        "token_stream": token_stream,
    }


def write_custom_engram_table(
    out_path: Path,
    rows: int,
    token_stream: list[int],
    primes: list[int],
    multipliers: list[int],
    pad_id: int = DEFAULT_PAD_ID,
    layer_id: int = DEFAULT_LAYER_ID,
) -> dict[str, Any]:
    """Create a compact, schema-valid Layer-1 FP8 E4M3 + UE8M0 `engram-table.safetensors` from a corpus."""
    if rows <= 0 or rows != sum(primes):
        raise ValueError(f"rows ({rows}) must equal sum(primes) ({sum(primes)})")
    # Hash 2..4-grams from corpus into Layer-1 bucket rows; populate active rows deterministically.
    offsets = []
    run = 0
    for p in primes:
        offsets.append(run)
        run += p
    active_counts: dict[int, int] = {}
    u64_mask = (1 << 64) - 1
    m0, m1, m2, m3 = [m & u64_mask for m in multipliers[:4]]
    n = len(token_stream)
    for i in range(n):
        t0 = token_stream[i]
        t1 = token_stream[i - 1] if i >= 1 else pad_id
        t2 = token_stream[i - 2] if i >= 2 else pad_id
        t3 = token_stream[i - 3] if i >= 3 else pad_id
        u0 = (t0 * m0) & u64_mask
        u1 = u0 ^ ((t1 * m1) & u64_mask)
        u2 = u1 ^ ((t2 * m2) & u64_mask)
        u3 = u2 ^ ((t3 * m3) & u64_mask)
        for oidx, uval in enumerate((u1, u2, u3)):
            # Match C++ signed int64 positive modulo
            sval = uval - (1 << 64) if (uval & (1 << 63)) else uval
            for h in range(NUM_HEADS):
                col = oidx * NUM_HEADS + h
                p = primes[col]
                rem = sval % p
                if rem < 0:
                    rem += p
                rid = offsets[col] + rem
                active_counts[rid] = active_counts.get(rid, 0) + 1

    w_bytes = bytearray(rows * WEIGHT_COLS)
    s_bytes = bytearray(b"\x7f" * (rows * SCALE_COLS))  # UE8M0 127 == 2^0 == 1.0
    # Deterministic small non-zero FP8 E4M3 pattern (0x30 == 0.5, 0xB0 == -0.5) on active rows
    for rid, cnt in active_counts.items():
        base = rid * WEIGHT_COLS
        seed = hashlib.blake2b(struct.pack("<QQ", rid, cnt), digest_size=32).digest()
        for b in range(WEIGHT_COLS):
            byte = seed[b & 31]
            # Map to bounded FP8 E4M3 values in {0x28 (0.25), 0x30 (0.5), 0xA8 (-0.25), 0xB0 (-0.5)}
            w_bytes[base + b] = (0x28, 0x30, 0xA8, 0xB0)[(byte + b) & 3]

    w_name = f"layers.{layer_id}.engram.embed.weight"
    s_name = f"layers.{layer_id}.engram.embed.scale"
    w_len = len(w_bytes)
    s_len = len(s_bytes)
    hdr_obj = {
        "__metadata__": {
            "format": FORMAT_TAG,
            "encoding": ENCODING_TAG,
            "license": "apache-2.0",
            "provenance": "clean-room",
            "active_rows": str(len(active_counts)),
        },
        w_name: {"dtype": "F8_E4M3", "shape": [rows, WEIGHT_COLS], "data_offsets": [0, w_len]},
        s_name: {"dtype": "F8_E8M0", "shape": [rows, SCALE_COLS], "data_offsets": [w_len, w_len + s_len]},
    }
    hdr_raw = json.dumps(hdr_obj, separators=(",", ":")).encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_raw)))
        f.write(hdr_raw)
        f.write(w_bytes)
        f.write(s_bytes)
    return {"active_rows": len(active_counts), "total_rows": rows}


# ---------- Adapter Validation (matches src/engram_graft/graft_adapter.cpp) ----------

def validate_adapter(adapter_path: Path, alpha_override: float | None = None) -> dict[str, Any]:
    """Validate a clean-room Apache-2.0 Layer-1 Engram graft adapter `.safetensors`."""
    if not adapter_path.is_file():
        raise FileNotFoundError(f"Adapter file not found: {adapter_path}")
    header_bytes, hdr, size_bytes = read_safetensors_header(adapter_path)
    meta = hdr.get("__metadata__")
    if not isinstance(meta, dict):
        raise ValueError(f"Adapter missing required __metadata__ header: {adapter_path}")

    for req_k, req_v in (("license", "apache-2.0"), ("provenance", "clean-room"), ("format", "bline-engram-graft-v1")):
        got = meta.get(req_k)
        if got != req_v:
            raise ValueError(f"Adapter __metadata__.{req_k} must be {req_v!r} (got {got!r})")

    ins_layer = int(meta.get("insertion_layer", "1"))
    if ins_layer not in (1, 18):
        raise ValueError(f"Adapter insertion_layer must be 1 or 18 (got {ins_layer})")

    mhc_stream = int(meta.get("mhc_target_stream", "-1"))
    if mhc_stream < -1 or mhc_stream > 16:
        raise ValueError(f"Adapter mhc_target_stream out of range [-1, 16]: {mhc_stream}")

    tau_str = meta.get("calibrated_tau", meta.get("tau", "0.0"))
    tau = float(tau_str)
    if not math.isfinite(tau) or tau < 0.0 or tau > 1.0:
        raise ValueError(f"Adapter tau must be finite in [0, 1] (got {tau_str!r})")

    default_alpha = float(meta.get("alpha", "1.0"))
    if not math.isfinite(default_alpha):
        raise ValueError(f"Adapter default alpha must be finite (got {meta.get('alpha')!r})")
    eff_alpha = default_alpha if alpha_override is None else float(alpha_override)
    if not math.isfinite(eff_alpha):
        raise ValueError(f"alpha must be finite (got {eff_alpha!r})")

    eps = float(meta.get("eps", "1e-6"))
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"Adapter eps must be > 0 (got {eps!r})")

    found: dict[str, tuple[str, dict[str, Any]]] = {}
    for canonical, aliases in ADAPTER_TENSOR_ALIASES.items():
        match = None
        for nm in aliases:
            if nm in hdr:
                match = (nm, hdr[nm])
                break
        if match is None:
            raise ValueError(f"Adapter missing required tensor for '{canonical}' (tried {', '.join(aliases)})")
        found[canonical] = match

    _, wv = found["w_val"]
    _, wk = found["w_key"]
    if len(wv.get("shape", [])) != 2 or len(wk.get("shape", [])) != 2:
        raise ValueError("Adapter w_val and w_key must be rank-2 [d_model, d_engram]")
    d_model, d_engram = int(wv["shape"][0]), int(wv["shape"][1])
    if [int(wk["shape"][0]), int(wk["shape"][1])] != [d_model, d_engram]:
        raise ValueError(f"Adapter w_key shape {wk['shape']} != w_val shape {[d_model, d_engram]}")
    if d_model <= 0 or d_engram <= 0 or (d_engram % 32) != 0:
        raise ValueError(f"Invalid adapter dims d_model={d_model}, d_engram={d_engram} (d_engram % 32 != 0)")

    for key, exp_numel in (("norm_e", d_engram), ("norm_h", d_model), ("norm_k", d_model), ("gate_bias", 1), ("gamma", 1)):
        nm, info = found[key]
        shape = info.get("shape", [])
        numel = 1
        for dim in shape:
            numel *= int(dim)
        if numel != exp_numel:
            raise ValueError(f"Adapter tensor '{nm}' numel {numel} != expected {exp_numel}")
        if info.get("dtype") not in ("F32", "BF16"):
            raise ValueError(f"Adapter tensor '{nm}' dtype must be F32 or BF16 (got {info.get('dtype')!r})")

    for key, (nm, info) in found.items():
        offs = info.get("data_offsets")
        if not (isinstance(offs, list) and len(offs) == 2) or int(offs[0]) < 0 or int(offs[0]) > int(offs[1]) or header_bytes + int(offs[1]) > size_bytes:
            raise ValueError(f"Adapter tensor '{nm}' has out-of-bounds data_offsets")

    digest, fbytes = sha256_file(adapter_path)
    recipient = meta.get("recipient", "")
    arch_guess = "inkling2" if ("inkling" in recipient.lower() or d_model == 2304) else ("nemochonk" if (mhc_stream >= 0 or d_model == 3072 or "nemo" in recipient.lower()) else "muse")
    return {
        "path": str(adapter_path.resolve()),
        "sha256": digest,
        "file_bytes": fbytes,
        "license": meta["license"],
        "provenance": meta["provenance"],
        "format": meta["format"],
        "donor": meta.get("donor", ""),
        "recipient": recipient,
        "arch_guess": arch_guess,
        "insertion_layer": ins_layer,
        "mhc_target_stream": mhc_stream,
        "d_model": d_model,
        "d_engram": d_engram,
        "tau": tau,
        "default_alpha": default_alpha,
        "alpha": eff_alpha,
        "eps": eps,
    }


# ---------- Manifest Validation (mirrors ds41::engram::Plan::load(layer1_only=true)) ----------

def validate_engram_json(manifest: dict[str, Any], check_file_exists: bool = True) -> dict[str, Any]:
    """Validate an `engram.json` / `engram-L1.json` dict against B-Line's exact C++ loader rules."""
    if manifest.get("format") != FORMAT_TAG:
        raise ValueError(f"format must be {FORMAT_TAG!r} (got {manifest.get('format')!r})")
    if int(manifest.get("row_bytes", -1)) != ROW_BYTES:
        raise ValueError(f"row_bytes must be {ROW_BYTES} (got {manifest.get('row_bytes')!r})")
    layer_ids = manifest.get("layer_ids")
    rows_list = manifest.get("rows")
    if not isinstance(layer_ids, list) or 1 not in layer_ids:
        raise ValueError(f"layer_ids must contain layer 1 (got {layer_ids!r})")
    if not isinstance(rows_list, list) or len(rows_list) != len(layer_ids):
        raise ValueError("rows length must match layer_ids length")
    l1_idx = layer_ids.index(1)
    l1_rows = int(rows_list[l1_idx])
    if l1_rows <= 0:
        raise ValueError(f"Layer-1 row count must be > 0 (got {l1_rows})")

    nl = len(layer_ids)
    primes = manifest.get("primes")
    mults = manifest.get("multipliers")
    if not isinstance(primes, list) or len(primes) != nl * PRIMES_PER_LAYER:
        raise ValueError(f"primes must have {nl * PRIMES_PER_LAYER} entries (got {len(primes) if isinstance(primes, list) else type(primes)})")
    if not isinstance(mults, list) or len(mults) != nl * MULTS_PER_LAYER:
        raise ValueError(f"multipliers must have {nl * MULTS_PER_LAYER} entries")
    l1_primes = [int(p) for p in primes[l1_idx * PRIMES_PER_LAYER : (l1_idx + 1) * PRIMES_PER_LAYER]]
    if sum(l1_primes) != l1_rows:
        raise ValueError(f"sum(Layer-1 primes) = {sum(l1_primes)} != rows[L1] = {l1_rows}")

    comp_vocab = int(manifest.get("compressed_vocab_size", -1))
    pad_id = int(manifest.get("pad_id", -1))
    tmap = manifest.get("token_map")
    if comp_vocab <= 0 or not isinstance(tmap, list) or not tmap:
        raise ValueError("compressed_vocab_size and non-empty token_map are required")
    if pad_id < 0 or pad_id >= comp_vocab:
        raise ValueError(f"pad_id {pad_id} outside [0, {comp_vocab})")
    bad = [x for x in tmap if not isinstance(x, int) or x < -1 or x >= comp_vocab]
    if bad:
        raise ValueError(f"token_map contains {len(bad)} out-of-range id(s), e.g. {bad[0]}")

    tabs = manifest.get("tables_in_place")
    if not isinstance(tabs, dict) or "1" not in tabs:
        raise ValueError("tables_in_place['1'] is required")
    t1 = tabs["1"]
    if t1.get("missing"):
        raise ValueError("tables_in_place['1'] is marked missing=true")
    tpath = Path(t1["path"])
    if check_file_exists:
        if not tpath.is_file():
            raise FileNotFoundError(f"tables_in_place['1'].path does not exist: {tpath}")
        re_inspected = inspect_layer1_table(tpath, layer_id=1)
        if re_inspected["rows"] != l1_rows:
            raise ValueError(f"Table file rows ({re_inspected['rows']}) != manifest rows ({l1_rows})")

    return {
        "layer_ids": [1],
        "rows": l1_rows,
        "compressed_vocab_size": comp_vocab,
        "raw_vocab_size": len(tmap),
        "pad_id": pad_id,
        "table_path": str(tpath),
    }


# ---------- Command Printer ----------

def format_launch_commands(
    tables_dir: Path,
    adapter_info: dict[str, Any] | None,
    alpha: float,
    model_path: str | None = None,
) -> tuple[str, str]:
    """Build exact copy-paste `bline-server` and `run_engram_pytorch.py` commands."""
    tdir_q = shlex.quote(str(tables_dir.resolve()))
    adapter_str = adapter_info["path"] if adapter_info else "/path/to/engram_l1_graft.safetensors"
    adapter_q = shlex.quote(adapter_str)
    arch = adapter_info["arch_guess"] if adapter_info else "muse"
    if model_path:
        mdl_q = shlex.quote(model_path)
    elif arch == "inkling2":
        mdl_q = "/path/to/Inkling-2-Mini"
    elif arch == "nemochonk":
        mdl_q = "/path/to/NemoChonk-Nano-95B-A7B-B-Line-MXFP4-Q8"
    else:
        mdl_q = "/path/to/muse-text-w4g32"

    if arch == "nemochonk":
        bline_cmd = (
            f"./build/bline-server \\\n"
            f"  --model {mdl_q} \\\n"
            f"  --tp 2 --kv int4 --context 262144 --slots 1 --graphs 1 \\\n"
            f"  --engram-graft {adapter_q} \\\n"
            f"  --engram-tables {tdir_q} \\\n"
            f"  --engram-graft-alpha {alpha:.4g}"
        )
    elif arch == "inkling2":
        bline_cmd = (
            f"XEN_DS41_ENGRAM_CACHE_PREFAULT=1 \\\n"
            f"./build/bline-server \\\n"
            f"  --model {mdl_q} \\\n"
            f"  --tp 1 --kv int8 --context 32768 --slots 1 --drafter 1 \\\n"
            f"  --engram-graft {adapter_q} \\\n"
            f"  --engram-tables {tdir_q} \\\n"
            f"  --engram-graft-alpha {alpha:.4g}"
        )
    else:
        bline_cmd = (
            f"XEN_MUSE_TP2_ROW=0 XEN_MUSE_WIRE_I8=1 XEN_MUSE_GRAPHS=1 \\\n"
            f"XEN_MUSE_QAT_FULL=1 XEN_MUSE_QAT_HEAD=1 XEN_DS41_ENGRAM_CACHE_PREFAULT=1 \\\n"
            f"./build/bline-server \\\n"
            f"  --model {mdl_q} \\\n"
            f"  --tp 2 --kv int8 --context 16384 --slots 1 \\\n"
            f"  --engram-graft {adapter_q} \\\n"
            f"  --engram-tables {tdir_q} \\\n"
            f"  --engram-graft-alpha {alpha:.4g}"
        )

    py_cmd = (
        f"python3 run_engram_pytorch.py \\\n"
        f"  --model {mdl_q} \\\n"
        f"  --adapter {adapter_q} \\\n"
        f"  --engram-tables {tdir_q} \\\n"
        f"  --alpha {alpha:.4g}"
    )
    return bline_cmd, py_cmd


# ---------- Main CLI ----------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build and validate a B-Line v1.5 Layer-1 engram-L1.json / engram.json manifest."
    )
    ap.add_argument("--tables-dir", type=Path, default=None,
                    help="Directory containing Layer-1 Engram safetensors and donor tokenizer.json (or output dir for --docs-dir).")
    ap.add_argument("--table-file", type=Path, default=None,
                    help="Explicit path to Layer-1 FP8 E4M3+UE8M0 safetensors (overrides auto-discovery in --tables-dir).")
    ap.add_argument("--tokenizer", type=Path, default=None,
                    help="Explicit path to donor tokenizer.json (default: <tables-dir>/tokenizer.json).")
    ap.add_argument("--from-engram-json", type=Path, default=None,
                    help="Optional existing engram.json to reuse exact token_map/primes/multipliers without requiring 'tokenizers'.")
    ap.add_argument("--docs-dir", type=Path, default=None,
                    help="Optional folder of docs/code/JSONL files to hash into a custom Layer-1 engram-table.safetensors + manifest.")
    ap.add_argument("--adapter", type=Path, default=None,
                    help="Optional clean-room Apache-2.0 Layer-1 graft adapter (.safetensors) to validate.")
    ap.add_argument("--model", type=str, default=None,
                    help="Optional recipient model path/ID to substitute into printed launch commands.")
    ap.add_argument("--out", type=Path, default=None,
                    help="Output JSON path (default: <tables-dir>/engram-L1.json).")
    ap.add_argument("--layer-id", type=int, default=DEFAULT_LAYER_ID,
                    help="Engram table layer ID (must be 1 for B-Line v1.5 Layer-1 grafting).")
    ap.add_argument("--alpha", type=float, default=1.0,
                    help="Graft residual injection scale (0.0 = bit-exact off-switch, default 1.0).")
    ap.add_argument("--bucket-base", type=int, default=DEFAULT_BUCKET_BASE,
                    help="Prime bucket floor per head (default 16000000 for DeepSeek-V4.1; use smaller e.g. 64 for --docs-dir).")
    ap.add_argument("--pad-id", type=int, default=DEFAULT_PAD_ID,
                    help="Compressed vocab pad ID (default 2).")
    ap.add_argument("--verify-only", action="store_true",
                    help="Validate an existing engram-L1.json / engram.json (and optional --adapter) without writing.")
    ap.add_argument("--json-report", action="store_true",
                    help="Print machine-readable JSON validation report to stdout.")
    return ap.parse_args(argv)


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.layer_id != 1:
        raise ValueError(f"B-Line v1.5 Layer-1 grafting requires --layer-id 1 (got {args.layer_id})")
    if not math.isfinite(args.alpha):
        raise ValueError(f"--alpha must be finite (got {args.alpha!r})")

    if args.tables_dir is None and args.table_file is None and args.docs_dir is None and args.out is None:
        raise ValueError("Provide at least one of --tables-dir, --table-file, or --docs-dir")

    tables_dir = args.tables_dir
    if tables_dir is None:
        if args.table_file is not None:
            tables_dir = args.table_file.resolve().parent
        elif args.out is not None:
            tables_dir = args.out.resolve().parent
        else:
            tables_dir = args.docs_dir.resolve() / "engram-out"
    tables_dir = tables_dir.resolve()

    out_path = args.out.resolve() if args.out is not None else (tables_dir / "engram-L1.json")

    adapter_info: dict[str, Any] | None = None
    if args.adapter is not None:
        adapter_info = validate_adapter(args.adapter, alpha_override=args.alpha)

    if args.verify_only:
        src = args.out
        if src is None:
            cand_l1 = tables_dir / "engram-L1.json"
            cand_full = tables_dir / "engram.json"
            src = cand_l1 if cand_l1.is_file() else cand_full
        if not src.is_file():
            raise FileNotFoundError(f"No engram-L1.json or engram.json found to verify at {src}")
        manifest = json.loads(src.read_text(encoding="utf-8"))
        vinfo = validate_engram_json(manifest, check_file_exists=True)
        tok_path = args.tokenizer or (tables_dir / "tokenizer.json")
        tok_sha = sha256_file(tok_path)[0] if tok_path.is_file() else manifest.get("tokenizer_sha256", "")
        eff_alpha = adapter_info["alpha"] if adapter_info else args.alpha
        bline_cmd, py_cmd = format_launch_commands(tables_dir, adapter_info, eff_alpha, args.model)
        return {
            "mode": "verify-only",
            "manifest_path": str(src.resolve()),
            "manifest_sha256": sha256_file(src)[0],
            "tokenizer_sha256": tok_sha,
            "table": vinfo,
            "adapter": adapter_info,
            "alpha": eff_alpha,
            "bline_command": bline_cmd,
            "pytorch_command": py_cmd,
        }

    tables_dir.mkdir(parents=True, exist_ok=True)
    corpus_info: dict[str, Any] | None = None
    custom_table_stats: dict[str, Any] | None = None
    tok_sha = ""

    if args.docs_dir is not None and args.table_file is None:
        # Custom docs/code/JSONL folder -> build compact Layer-1 engram-table.safetensors + tokenizer.json
        corpus_info = scan_docs_folder(args.docs_dir.resolve())
        bucket_base = args.bucket_base if args.bucket_base != DEFAULT_BUCKET_BASE else 64
        primes = compute_layer_primes(layer_id=1, bucket_base=bucket_base)
        rows = sum(primes)
        vocab = corpus_info["vocab"]
        comp_vocab = len(vocab)
        pad_id = min(args.pad_id, comp_vocab - 1)
        token_map = list(range(comp_vocab))
        mults = compute_layer_multipliers(comp_vocab, layer_id=1)

        tok_out = args.tokenizer or (tables_dir / "tokenizer.json")
        if not tok_out.is_file():
            minimal_tok = {
                "version": "1.0",
                "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"},
                "added_tokens": [],
            }
            tok_out.write_text(json.dumps(minimal_tok, indent=2), encoding="utf-8")
        tok_sha, _ = sha256_file(tok_out)

        table_path = tables_dir / "engram-table.safetensors"
        custom_table_stats = write_custom_engram_table(
            table_path, rows, corpus_info["token_stream"], primes, mults, pad_id=pad_id, layer_id=1
        )
        t1_entry = inspect_layer1_table(table_path, layer_id=1)
        source_desc = (
            f"Custom clean-room Layer-1 Engram table built from {corpus_info['files_count']} files "
            f"under {args.docs_dir.resolve().name} (corpus_sha256={corpus_info['corpus_sha256'][:16]})"
        )
    else:
        # Existing Layer-1 safetensors table (DeepSeek-V4.1 or user-supplied)
        table_path = find_layer1_table_file(tables_dir, args.table_file)
        t1_entry = inspect_layer1_table(table_path, layer_id=1)
        rows = int(t1_entry["rows"])
        if args.docs_dir is not None:
            corpus_info = scan_docs_folder(args.docs_dir.resolve())

        # Resolve token_map / primes / multipliers from tokenizer.json or existing engram.json
        tok_path = args.tokenizer
        if tok_path is None:
            for cand in (tables_dir / "tokenizer.json", table_path.parent / "tokenizer.json"):
                if cand.is_file():
                    tok_path = cand
                    break

        existing_src = None
        if args.from_engram_json is not None:
            if not args.from_engram_json.is_file():
                raise FileNotFoundError(f"--from-engram-json not found: {args.from_engram_json}")
            existing_src = json.loads(args.from_engram_json.read_text(encoding="utf-8"))
        else:
            for cand in (tables_dir / "engram.json", tables_dir / "engram-L1.json"):
                if cand.is_file() and cand.resolve() != out_path:
                    try:
                        existing_src = json.loads(cand.read_text(encoding="utf-8"))
                        break
                    except Exception:
                        pass

        def _reuse_from_existing(src_obj: dict[str, Any]) -> tuple[list[int], int, int, list[int], list[int]]:
            lids = src_obj.get("layer_ids", [1])
            if 1 not in lids:
                raise ValueError("Existing engram.json does not contain layer 1 in layer_ids")
            l1_i = lids.index(1)
            tm = [int(x) for x in src_obj["token_map"]]
            cv = int(src_obj["compressed_vocab_size"])
            pd = int(src_obj["pad_id"])
            pr = [int(p) for p in src_obj["primes"][l1_i * PRIMES_PER_LAYER : (l1_i + 1) * PRIMES_PER_LAYER]]
            ml = [int(m) for m in src_obj["multipliers"][l1_i * MULTS_PER_LAYER : (l1_i + 1) * MULTS_PER_LAYER]]
            if sum(pr) != rows:
                raise ValueError(f"Table rows ({rows}) != sum(existing Layer-1 primes) ({sum(pr)})")
            return tm, cv, pd, pr, ml

        if args.from_engram_json is not None:
            if tok_path is not None and tok_path.is_file():
                tok_sha, _ = sha256_file(tok_path)
            else:
                tok_sha = existing_src.get("tokenizer_sha256", "")
            token_map, comp_vocab, pad_id, primes, mults = _reuse_from_existing(existing_src)
        elif tok_path is not None and tok_path.is_file():
            tok_sha, _ = sha256_file(tok_path)
            try:
                token_map, comp_vocab, _ = build_token_map_from_tokenizer(tok_path)
                pad_id = args.pad_id
                if pad_id >= comp_vocab:
                    raise ValueError(f"pad_id ({pad_id}) >= compressed_vocab_size ({comp_vocab})")
                primes = compute_layer_primes(layer_id=1, bucket_base=args.bucket_base)
                if sum(primes) != rows:
                    if existing_src and "primes" in existing_src:
                        p_cand = [int(p) for p in existing_src["primes"][:PRIMES_PER_LAYER]]
                        if sum(p_cand) == rows:
                            primes = p_cand
                        else:
                            raise ValueError(
                                f"Table rows ({rows}) != sum(primes for bucket_base={args.bucket_base}) ({sum(primes)}); "
                                f"pass matching --bucket-base"
                            )
                    else:
                        raise ValueError(
                            f"Table rows ({rows}) != sum(primes for bucket_base={args.bucket_base}) ({sum(primes)}); "
                            f"pass matching --bucket-base"
                        )
                mults = compute_layer_multipliers(comp_vocab, layer_id=1)
            except RuntimeError:
                if existing_src is not None:
                    token_map, comp_vocab, pad_id, primes, mults = _reuse_from_existing(existing_src)
                else:
                    raise
        elif existing_src is not None:
            tok_sha = existing_src.get("tokenizer_sha256", "")
            token_map, comp_vocab, pad_id, primes, mults = _reuse_from_existing(existing_src)
        else:
            raise FileNotFoundError(
                f"Neither tokenizer.json nor existing engram.json found under {tables_dir}; pass --tokenizer <path>"
            )

        source_desc = f"Layer-1-only clean-room manifest for {table_path.name}"

    manifest: dict[str, Any] = {
        "format": FORMAT_TAG,
        "encoding": ENCODING_TAG,
        "layer_ids": [1],
        "rows": [rows],
        "row_bytes": ROW_BYTES,
        "compressed_vocab_size": comp_vocab,
        "pad_id": pad_id,
        "token_map": token_map,
        "primes": primes,
        "multipliers": mults,
        "tables_in_place": {"1": t1_entry},
        "source": source_desc,
    }
    if tok_sha:
        manifest["tokenizer_sha256"] = tok_sha
    if corpus_info is not None:
        manifest["corpus_sha256"] = corpus_info["corpus_sha256"]
        manifest["corpus_files"] = corpus_info["files_count"]
    if adapter_info is not None:
        manifest["adapter_sha256"] = adapter_info["sha256"]
        manifest["adapter_alpha"] = adapter_info["alpha"]
        manifest["adapter_d_model"] = adapter_info["d_model"]
        manifest["adapter_d_engram"] = adapter_info["d_engram"]

    vinfo = validate_engram_json(manifest, check_file_exists=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(manifest), encoding="utf-8")
    os.replace(tmp_path, out_path)
    man_sha, _ = sha256_file(out_path)

    eff_alpha = adapter_info["alpha"] if adapter_info else args.alpha
    bline_cmd, py_cmd = format_launch_commands(tables_dir, adapter_info, eff_alpha, args.model)
    return {
        "mode": "build",
        "manifest_path": str(out_path),
        "manifest_sha256": man_sha,
        "tokenizer_sha256": tok_sha,
        "table": vinfo,
        "custom_table_stats": custom_table_stats,
        "corpus": {k: corpus_info[k] for k in ("files_count", "total_bytes", "total_words", "unique_tokens", "corpus_sha256")}
        if corpus_info else None,
        "adapter": adapter_info,
        "alpha": eff_alpha,
        "bline_command": bline_cmd,
        "pytorch_command": py_cmd,
    }


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        report = run(args)
    except Exception as exc:
        print(f"make-engram-json: error: {exc}", file=sys.stderr)
        return 2

    if args.json_report:
        print(json.dumps(report, indent=2))
        return 0

    t = report["table"]
    print(f"OK  manifest       : {report['manifest_path']}")
    print(f"    manifest_sha256: {report['manifest_sha256']}")
    print(f"    layer_ids      : {t['layer_ids']}  rows={t['rows']:,}  row_bytes={ROW_BYTES}")
    print(f"    vocab          : raw={t['raw_vocab_size']:,} -> compressed={t['compressed_vocab_size']:,}  pad_id={t['pad_id']}")
    if report["tokenizer_sha256"]:
        print(f"    tokenizer_sha  : {report['tokenizer_sha256']}")
    print(f"    table_file     : {t['table_path']}")
    if report.get("custom_table_stats"):
        cs = report["custom_table_stats"]
        print(f"    custom_table   : active_rows={cs['active_rows']:,} / {cs['total_rows']:,}")
    if report.get("adapter"):
        ad = report["adapter"]
        print(
            f"OK  adapter        : {ad['path']} ({ad['file_bytes'] / (1024 * 1024):.2f} MiB, "
            f"sha256={ad['sha256'][:16]}...)"
        )
        print(
            f"    dims/gate      : d_model={ad['d_model']} d_engram={ad['d_engram']} "
            f"layer={ad['insertion_layer']} mhc_stream={ad['mhc_target_stream']} "
            f"tau={ad['tau']} alpha={ad['alpha']} ({ad['license']}/{ad['provenance']})"
        )
    print("\n--- B-Line Server Command ---")
    print(report["bline_command"])
    print("\n--- PyTorch Runner Command ---")
    print(report["pytorch_command"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
