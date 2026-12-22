#!/usr/bin/env python3
"""Generates the grid-HEIF fixtures the video gate composites (tests/test_video_host.cpp, heic_cases).

Every fixture is a 2x2 mosaic of 64x48 flat-colour tiles (row-major: red, green, blue, yellow) wrapped
the way a phone writes a tiled still: pitm -> item 5 (subtype 'grid'), a 'dimg' reference item 5 ->
[1,2,3,4], and the grid item carrying the ISO grid payload. The payload is the part that matters:
ffmpeg's mov demuxer (tile-HEIF support, 7.1+) reads the composite geometry from the grid item's
*iloc extent* -- it seeks there and parses [version u8][flags u8][rows_minus_one u8]
[cols_minus_one u8][output_width u16|u32][output_height u16|u32] -- so each fixture appends those
eight bytes to mdat and points the grid item's extent at them. A degenerate extent (what the real
captures alias onto the file header) makes ffmpeg parse garbage and refuse the whole file, which is
exactly how the pre-fix fixtures failed.

What ffmpeg then reports (and the compositor consumes): every tile as its own video stream (none
flagged default), plus a "Tile Grid" stream group whose JSON carries the canvas (coded_width x
coded_height = cols*tile_w x rows*tile_h), the declared output (width x height, a crop window when
smaller than the canvas) and one subcomponent per tile with its placement offset. The group's irot
is *not* in that JSON -- ffmpeg ignores the rotation property -- so the fixtures also carry an irot
on the grid item (as a conformant FullBox; the real captures' boxes are truncated to a bare angle
byte, which the C++ reader tolerates by taking the last payload byte) and the compositor applies the
rotation itself. Ground truth for the angles is ImageMagick/libheif, which honours irot.

Fixtures:
  heic_mosaic.heic           2x2, output == canvas (128x96), irot 0: the plain composite.
  heic_mosaic_rot90.heic     irot 1 (90 deg): the output turns on its side.
  heic_mosaic_rot180.heic    irot 2 (180 deg): what the real Samsung capture declares.
  heic_mosaic_rot270.heic    irot 3 (270 deg).
  heic_mosaic_crop.heic      output 100x80 inside the 128x96 canvas: the crop window.
  heic_mosaic_badgeom.heic   the payload declares 3x3 cells for four tiles: inconsistent metadata
                             ffmpeg drops the group for, so the gate must see the old refusal.

Needs ffmpeg with libx265 on PATH. The container conventions are cloned from the existing fixtures
(heic_single.heic / heic_grid.heic) and, for the parts they do not have, from a real Samsung Ultra
HDR capture: iloc = '44 40' + u16 entry-count + v0 entries (item_ID u16, data_reference_index u16,
base_offset u32, extent_count u16, then offset u32 + length u32 per extent); infe v2 (item_ID u16,
protection u16, type 4cc, NUL name); ipma = ver/flags + u32 entry-count + entries
(entity_ID u16, association-count u8, one association byte per property, high bit = essential);
iref = FullBox whose payload is a sequence of reference boxes ([size][type 4cc][from u16]
[count u16][targets u16*]); media samples are HVCC (u32 length + NAL, no in-band parameter sets --
those live in the hvcC box, extracted here by muxing the encoder output to MP4 and slicing the box
out).
"""
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TILE_W, TILE_H = 64, 48
# Row-major assembly order; the colours the gate samples (with the same margins as the quads checks).
TILES = [(b"red", (255, 0, 0)), (b"green", (0, 255, 0)), (b"blue", (0, 0, 255)), (b"yellow", (255, 255, 0))]


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, **kw)


def encode_tile(rgb):
    """One 64x48 flat-colour frame -> (hvcC box bytes, HVCC sample bytes)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        sys.exit("gen_mosaic_fixture: ffmpeg not found on PATH")
    raw = bytes(rgb) * (TILE_W * TILE_H)
    with tempfile.TemporaryDirectory() as td:
        hevc, mp4 = Path(td) / "t.hevc", Path(td) / "t.mp4"
        run([ffmpeg, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{TILE_W}x{TILE_H}",
             "-i", "-", "-c:v", "libx265", "-x265-params", "log-level=none", "-f", "hevc", str(hevc)],
            input=raw)
        run([ffmpeg, "-v", "error", "-i", str(hevc), "-c", "copy", str(mp4)])
        blob = mp4.read_bytes()
        i = blob.find(b"hvcC")
        if i < 0:
            sys.exit("gen_mosaic_fixture: the MP4 mux produced no hvcC box")
        start = i - 4
        hvcC = blob[start:start + struct.unpack(">I", blob[start:start + 4])[0]]
        # annex-B -> HVCC: every NAL behind a u32 length (start codes dropped).
        annexb = hevc.read_bytes()
        nals, out = [], bytearray()
        starts = [m.start() for m in re.finditer(b"\x00\x00\x01", annexb)]
        adj = [s - 1 if s > 0 and annexb[s - 1] == 0 else s for s in starts]
        for k, s in enumerate(adj):
            e = adj[k + 1] if k + 1 < len(adj) else len(annexb)
            nal = annexb[s:e]
            if nal:
                nals.append(nal)
        for nal in nals:
            out += struct.pack(">I", len(nal)) + nal
        if not out:
            sys.exit("gen_mosaic_fixture: the encoder produced no NALs")
        return hvcC, bytes(out)


def box(typ, payload):
    return struct.pack(">I", 8 + len(payload)) + typ + payload


def fullbox(typ, ver, payload):
    return box(typ, bytes([ver, 0, 0, 0]) + payload)


def clone_boxes(path):
    """The ftyp and hdlr of an existing fixture, verbatim (conventions, not guesses)."""
    b = path.read_bytes()
    ftyp = b[: struct.unpack(">I", b[:4])[0]]
    i = b.find(b"meta")
    j = b.find(b"hdlr", i)
    hdlr = b[j - 4: j - 4 + struct.unpack(">I", b[j - 4:j])[0]]
    return ftyp, hdlr


def grid_payload(rows, cols, out_w, out_h):
    """The ISO grid property body ffmpeg's read_image_grid parses from the grid item's extent."""
    return bytes([0, 0, (rows - 1) & 0xFF, (cols - 1) & 0xFF]) + struct.pack(">HH", out_w, out_h)


def build(out_name, rows, cols, out_w, out_h, angle):
    ftyp, hdlr = clone_boxes(HERE / "heic_single.heic")
    hvcCs, samples = [], []
    for _, rgb in TILES:
        h, s = encode_tile(rgb)
        if h not in hvcCs:
            hvcCs.append(h)
        samples.append(s)
    payload = grid_payload(rows, cols, out_w, out_h)
    # ipco: one hvcC per distinct parameter set, then the tile ispe, the grid item's output ispe,
    # the irot. The output ispe mirrors the payload (the real captures keep the two consistent);
    # ffmpeg reads the geometry from the payload, never from the ispe.
    tile_ispe_idx = len(hvcCs) + 1
    decl_ispe_idx = tile_ispe_idx + 1
    irot_idx = decl_ispe_idx + 1
    ipco = b"".join(hvcCs)
    ipco += fullbox(b"ispe", 0, struct.pack(">II", TILE_W, TILE_H))
    ipco += fullbox(b"ispe", 0, struct.pack(">II", out_w, out_h))
    ipco += fullbox(b"irot", 0, bytes([angle & 3]))
    # ipma: items 1-4 -> (hvcC..., tile ispe); item 5 (the grid) -> (output ispe, irot).
    ipma = struct.pack(">I", 5)
    for iid in range(1, 5):
        assoc = bytes([i | 0x80 for i in range(1, len(hvcCs) + 1)]) + bytes([tile_ispe_idx])
        ipma += struct.pack(">HB", iid, len(assoc)) + assoc
    ipma += struct.pack(">HB", 5, 2) + bytes([decl_ispe_idx, irot_idx])
    iprp = box(b"iprp", box(b"ipco", ipco) + fullbox(b"ipma", 0, ipma))
    # iinf: four hvc1 tiles + the grid item.
    iinf = struct.pack(">H", 5)
    for iid in range(1, 5):
        iinf += fullbox(b"infe", 2, struct.pack(">HH", iid, 0) + b"hvc1" + b"\0")
    iinf += fullbox(b"infe", 2, struct.pack(">HH", 5, 0) + b"grid" + b"\0")
    iinf = fullbox(b"iinf", 0, iinf)
    # iref: a dimg reference box (the real captures' layout), grid item -> tiles in display order.
    iref = fullbox(b"iref", 0, box(b"dimg", struct.pack(">HH", 5, 4) + struct.pack(">4H", 1, 2, 3, 4)))
    # mdat holds the tiles and, after them, the grid payload the grid item's extent names.
    samples_blob = b"".join(samples)
    mdat = box(b"mdat", samples_blob + payload)
    flen, mlen = len(ftyp), len(mdat)
    meta_head = len(ftyp)  # ftyp, then meta, then mdat (the fixtures' order)
    # meta's size depends on the iloc, whose offsets depend on meta's size: solve by iteration
    # (the file is small; two passes always converge because sizes only grow monotonically).
    meta_size_guess = 0
    for _ in range(4):
        mdat_payload = meta_head + meta_size_guess + 8
        off, cur = mdat_payload, 0
        iloc_entries = b""
        for iid, s in enumerate(samples, start=1):
            iloc_entries += struct.pack(">HHIH", iid, 0, 0, 1) + struct.pack(">II", off, len(s))
            off += len(s)
        # the grid item: its extent names the grid payload at the tail of mdat.
        iloc_entries += struct.pack(">HHIH", 5, 0, 0, 1) + struct.pack(">II", off, len(payload))
        iloc = fullbox(b"iloc", 0, b"\x44\x40" + struct.pack(">H", 5) + iloc_entries)
        pitm = fullbox(b"pitm", 0, struct.pack(">H", 5))
        meta = fullbox(b"meta", 0, hdlr + pitm + iinf + iloc + iprp + iref)
        new_size = len(meta)
        if new_size == meta_size_guess:
            break
        meta_size_guess = new_size
    else:
        sys.exit("gen_mosaic_fixture: box sizes did not converge")
    (HERE / out_name).write_bytes(ftyp + meta + mdat)
    print(f"{out_name}: {len(ftyp) + len(meta) + len(mdat)} B "
          f"(tiles {TILE_W}x{TILE_H}, payload {rows}x{cols} -> {out_w}x{out_h}, irot {angle * 90} deg)")


if __name__ == "__main__":
    build("heic_mosaic.heic", 2, 2, 128, 96, 0)        # the plain composite: output == canvas
    build("heic_mosaic_rot90.heic", 2, 2, 128, 96, 1)  # 90 deg
    build("heic_mosaic_rot180.heic", 2, 2, 128, 96, 2)  # 180 deg: what the real capture declares
    build("heic_mosaic_rot270.heic", 2, 2, 128, 96, 3)  # 270 deg
    build("heic_mosaic_crop.heic", 2, 2, 100, 80, 0)   # a crop window inside the canvas
    build("heic_mosaic_badgeom.heic", 3, 3, 192, 144, 0)  # 3x3 cells cannot hold 4 tiles