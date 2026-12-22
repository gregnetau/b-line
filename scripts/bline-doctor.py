#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
"""bline-doctor.py - single read-only diagnostic command behind `scripts/bline-ctl.sh doctor [--live|--json]`.

Aggregates OS/kernel (including the Linux 7.0 xe driver advisory), Intel Arc cards & VRAM,
/dev/dri/renderD* permissions, PCIe topology (check-pcie-topo.py), NEO/oneAPI/Level Zero/oneDNN
runtime, RAM/memlock/disk, layout & API key file checks, port availability/conflicts,
saved-settings drift (bline_settings), server /health, and (with --live) xenithium-probe devices
plus authenticated /v1/models + keyless 401 checks.

Read-only, Python 3 standard library only, no bytecode written. The API key is read into memory
only in --live mode and is NEVER printed, logged, put in URLs/argv, or emitted in JSON.
Exit codes: 0 ok/warn (no failures) | 1 one or more checks failed | 2 bad arguments.
"""
import argparse
import glob
import http.client
import importlib.util
import json
import os
import platform
import re
import resource
import shutil
import socket
import stat
import subprocess
import sys
import urllib.error
import urllib.request

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REPO = os.path.dirname(HERE)
CREDIT = "B-Line, built on Niluthon's Xenithium"
SCHEMA_VERSION = 1

ALCHEMIST_PCIS = frozenset((
    "56a0", "56a1", "56a2", "56a5", "56a6",
    "5690", "5691", "5692", "5693", "5694", "5695", "5696", "5697",
    "56b0", "56b1", "56b2", "56b3",
))
MEMLOCK_MIN_KIB = (21 + 3) * 1024 * 1024   # 24 GiB (install.sh ENGRAM_GIB + 3)
PCI_ROOT_RE = re.compile(r"^(.*/pci[0-9a-f]{4,8}:[0-9a-f]{2})/([^/]+)")
PROBE_ROW_RE = re.compile(
    r"^(\d+)\s+(.+?)\s+([0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7])\s+([0-9.]+)\s+(\d+)\s+(\d+)"
)
PEER_ROW_RE = re.compile(r"^peer\s+(\d+)\s*->\s*(\d+):\s*(yes|no)")


def _load_sibling(name):
    path = os.path.join(HERE, name + ".py")
    if not os.path.isfile(path):
        return None
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read_text(path, default=""):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read().strip()
    except OSError:
        return default


def _reach(host):
    return "127.0.0.1" if host in ("0.0.0.0", "localhost", "", None) else host


def _url_host(host):
    """An IPv6 host needs [brackets] inside a URL, or "http://::1:8123/health" is not a parseable URL."""
    host = host or ""
    return "[%s]" % host if (":" in host and not host.startswith("[")) else host


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse every 3xx instead of following it: a redirect target is never this B-Line, and following one
    would carry the Authorization header to whatever server the redirect names."""

    def _refuse(self, req, fp, code, msg, headers):
        raise urllib.error.HTTPError(req.full_url, code, msg, headers, fp)

    http_error_301 = http_error_302 = http_error_303 = http_error_307 = http_error_308 = _refuse


# No proxy (HTTP_PROXY/http_proxy/HTTPS_PROXY/https_proxy are ignored) and no redirects.
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())


def _is_ui_front(layout):
    return (
        not layout.get("router_port")
        and bool(layout.get("ui_port"))
        and str(layout["ui_port"]).isdigit()
        and str(layout["ui_port"]) == str(layout.get("port") or "")
    )


def _check_item(cid, status, summary, details=None, fix=None):
    return {
        "id": cid,
        "status": status,
        "summary": summary,
        "details": details if isinstance(details, dict) else {},
        "fix": fix or None,
    }


def _parse_os_release(path):
    kv = {}
    for line in _read_text(path).splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        kv[k.strip()] = v.strip().strip('"').strip("'")
    return kv


def check_os_kernel(os_release_path):
    kv = _parse_os_release(os_release_path)
    os_id = (kv.get("ID") or "").lower()
    os_ver = kv.get("VERSION_ID") or ""
    pretty = kv.get("PRETTY_NAME") or (("%s %s" % (os_id, os_ver)).strip() or "unknown OS")
    kernel = os.environ.get("BLINE_KERNEL") or platform.release()
    wsl_root = os.environ.get("BLINE_WSL_ROOT") or ""
    dxg_path = os.path.join(wsl_root, "dev", "dxg") if wsl_root else "/dev/dxg"
    proc_ver = _read_text(os.path.join(wsl_root, "proc", "version") if wsl_root else "/proc/version").lower()
    xe_mod = os.path.join(wsl_root, "sys", "module", "xe") if wsl_root else "/sys/module/xe"
    is_wsl = os.path.exists(dxg_path) and ("microsoft" in proc_ver or "wsl" in proc_ver or not os.path.exists(xe_mod))

    km = re.match(r"^(\d+)\.(\d+)", kernel or "")
    kmaj, kmin = (int(km.group(1)), int(km.group(2))) if km else (0, 0)
    uncomp = os.environ.get("XEN_UNCOMPRESSED", "")
    details = {
        "os_id": os_id or "unknown",
        "os_version": os_ver or "unknown",
        "pretty_name": pretty,
        "kernel": kernel,
        "wsl2": is_wsl,
    }
    if is_wsl:
        return _check_item(
            "os_kernel", "fail",
            "WSL2 detected (%s, kernel %s): native host install requires Linux xe driver" % (pretty, kernel),
            details,
            "Under WSL2 run B-Line with Docker (scripts/docker.sh adds compose.wsl.yaml; see docs/wsl.md).",
        )
    if kmaj < 7:
        return _check_item(
            "os_kernel", "fail",
            "%s, kernel %s is too old (Arc Pro B-series needs Linux 7.0+ xe driver)" % (pretty, kernel),
            details,
            "Upgrade to Linux 7.0+ (7.3.8+ recommended for sustained serving; see docs/troubleshooting.md).",
        )
    warns = []
    fixes = []
    if kmaj == 7 and kmin == 0:
        warns.append("kernel 7.0 xe driver can hit UR_RESULT_ERROR_DEVICE_LOST under sustained load (intel/compute-runtime#948)")
        fixes.append("Upgrade kernel to 7.3.8+ (see docs/troubleshooting.md 'DEVICE_LOST after tens of minutes on kernel 7.0').")
    if uncomp == "all" and os.environ.get("XEN_UNCOMPRESSED_ALL_OLD_KERNEL") != "1" and kmaj == 7 and kmin < 2:
        warns.append("XEN_UNCOMPRESSED=all on kernel < 7.2 causes UR_RESULT_ERROR_DEVICE_LOST")
        fixes.append("Unset XEN_UNCOMPRESSED (leave default peer).")
    if not (os_id == "ubuntu" and os_ver == "26.04"):
        warns.append("distro is %s (tested on Ubuntu 26.04)" % pretty)
    if warns:
        return _check_item(
            "os_kernel", "warn",
            "%s, kernel %s: %s" % (pretty, kernel, "; ".join(warns)),
            details,
            " ".join(fixes) if fixes else None,
        )
    return _check_item("os_kernel", "ok", "%s, kernel %s" % (pretty, kernel), details)


def _slot_link(sysfs, addr):
    dev_path = os.path.join(sysfs, "bus", "pci", "devices", addr)
    real = os.path.realpath(dev_path)
    rpd = dev_path
    m = PCI_ROOT_RE.match(real)
    if m:
        rpd = os.path.join(m.group(1), m.group(2))
    cur = _read_text(os.path.join(rpd, "current_link_width"), "?")
    mx = _read_text(os.path.join(rpd, "max_link_width"), "?")
    spd = _read_text(os.path.join(rpd, "current_link_speed"), "?")
    return cur, mx, spd


def check_cards(sysfs, models_lib):
    cards = []
    alchemist = []
    root = os.path.join(sysfs, "bus", "pci", "devices")
    table = getattr(models_lib, "CARD_TABLE", {
        "e223": ("Arc Pro B70", 32), "e222": ("Arc Pro B65", 32), "e211": ("Arc Pro B60", 24),
        "e212": ("Arc Pro B50", 16), "e20b": ("Arc B580", 12), "e20c": ("Arc B570", 10),
    })
    small_pcis = getattr(models_lib, "SMALL_CARD_PCIS", frozenset(("e212", "e20b", "e20c")))
    try:
        addrs = sorted(os.listdir(root))
    except OSError:
        addrs = []
    for addr in addrs:
        d = os.path.join(root, addr)
        vendor = _read_text(os.path.join(d, "vendor")).lower()
        klass = _read_text(os.path.join(d, "class")).lower()
        dev = _read_text(os.path.join(d, "device")).lower().removeprefix("0x")
        if vendor != "0x8086" or not klass.startswith("0x03"):
            continue
        if dev in table:
            model, vram = table[dev]
            link = os.path.join(d, "driver")
            drv = os.path.basename(os.path.realpath(link)) if os.path.islink(link) else "none"
            cur_w, max_w, spd = _slot_link(sysfs, addr)
            cards.append({
                "addr": addr, "pci": dev, "model": model, "vram_gib": vram,
                "driver": drv, "slot_width": cur_w, "slot_max_width": max_w, "slot_speed": spd,
                "small_card": dev in small_pcis,
            })
        elif dev in ALCHEMIST_PCIS:
            alchemist.append({"addr": addr, "pci": dev})
    total_vram = sum(c["vram_gib"] for c in cards)
    details = {"cards": cards, "card_count": len(cards), "total_vram_gib": total_vram, "unsupported_alchemist": alchemist}
    if not cards:
        extra = (" (found %d unsupported Arc Alchemist card(s))" % len(alchemist)) if alchemist else ""
        return _check_item(
            "cards", "fail",
            "no supported Intel Arc Battlemage card found%s" % extra,
            details,
            "Check card seating/power and xe driver: lspci -nn | grep -iE 'e223|e222|e211|e212|e20b|e20c'",
        )
    bad_drv = [c for c in cards if c["driver"] != "xe"]
    if bad_drv:
        desc = ", ".join("%s (%s)" % (c["addr"], c["driver"]) for c in bad_drv)
        return _check_item(
            "cards", "fail",
            "%d card(s) (%d GB VRAM total), but not bound to xe driver: %s" % (len(cards), total_vram, desc),
            details,
            "Ensure Linux 7.0+ kernel xe driver is bound (check dmesg | grep -i xe; avoid i915 force_probe).",
        )
    counts = {}
    order = []
    for c in cards:
        k = "%s (%d GB)" % (c["model"], c["vram_gib"])
        if k not in counts:
            counts[k] = 0
            order.append(k)
        counts[k] += 1
    card_desc = ", ".join("%d x %s" % (counts[k], k) for k in order)
    warns = []
    fixes = []
    if all(c["small_card"] for c in cards):
        warns.append("10-16 GB small card(s) need --small-cards (experimental)")
        fixes.append("Pass --small-cards to scripts/install.sh (see docs/SMALLCARD.md).")
    narrow = [c["addr"] for c in cards if c["slot_width"].isdigit() and int(c["slot_width"]) < 8]
    if narrow:
        warns.append("narrow PCIe slot (<x8) on %s" % ", ".join(narrow))
        fixes.append("Move card(s) to an x8/x16 CPU slot for faster loads and multi-card/RAM traffic.")
    if warns:
        return _check_item(
            "cards", "warn",
            "%s (%d GB VRAM total, xe): %s" % (card_desc, total_vram, "; ".join(warns)),
            details,
            " ".join(fixes) if fixes else None,
        )
    return _check_item("cards", "ok", "%s (%d GB VRAM total, xe driver)" % (card_desc, total_vram), details)


def check_render_nodes(dev_dri):
    paths = sorted(glob.glob(os.path.join(dev_dri, "renderD*")))
    nodes = []
    for p in paths:
        rw = os.access(p, os.R_OK | os.W_OK)
        nodes.append({"name": os.path.basename(p), "rw": rw})
    ok_n = sum(1 for n in nodes if n["rw"])
    details = {"dir": dev_dri, "total": len(nodes), "accessible": ok_n, "nodes": nodes}
    if not nodes:
        return _check_item(
            "render_nodes", "fail",
            "no renderD* devices under %s" % dev_dri,
            details,
            "Check that the xe kernel driver is loaded (dmesg | grep -i xe) and /dev/dri exists.",
        )
    if ok_n == 0:
        return _check_item(
            "render_nodes", "fail",
            "cannot read/write any of %d renderD* node(s) in %s" % (len(nodes), dev_dri),
            details,
            "Add your user to the render and video groups: sudo usermod -aG render,video $USER, then log out and in.",
        )
    if ok_n < len(nodes):
        denied = [n["name"] for n in nodes if not n["rw"]]
        return _check_item(
            "render_nodes", "warn",
            "%d/%d renderD* nodes accessible (no access to %s)" % (ok_n, len(nodes), ", ".join(denied)),
            details,
            "Check group permissions on %s (sudo usermod -aG render,video $USER, then re-login)." % dev_dri,
        )
    return _check_item("render_nodes", "ok", "%d/%d renderD* node(s) readable and writable" % (ok_n, len(nodes)), details)


def check_pcie_topo(repo, sysfs, cards):
    if len(cards) < 2:
        return _check_item(
            "pcie_topo", "ok",
            "single card (or none): no inter-card PCIe topology needed",
            {"card_count": len(cards), "status": "single-card"},
        )
    topo_py = os.path.join(repo, "scripts", "b70", "check-pcie-topo.py")
    if not os.path.isfile(topo_py):
        return _check_item("pcie_topo", "skip", "scripts/b70/check-pcie-topo.py not found", {})
    bdfs = ",".join(c["addr"] for c in cards)
    cmd = [sys.executable, "-I", topo_py, "--json", "--sysfs", sysfs, "--pci", bdfs]
    if os.environ.get("BLINE_LSPCI_FILE"):
        cmd += ["--lspci-file", os.environ["BLINE_LSPCI_FILE"]]
    if os.environ.get("BLINE_NO_LSPCI") == "1":
        cmd += ["--no-lspci"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        data = json.loads(p.stdout) if p.stdout.strip() else {}
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        return _check_item("pcie_topo", "warn", "could not run check-pcie-topo.py: %s" % e, {})
    st = data.get("status") or "unknown"
    rcs = sorted((data.get("by_root_complex") or {}).keys())
    link_warns = list(data.get("link_warnings") or data.get("warnings") or [])
    details = {"status": st, "root_complexes": rcs, "link_warnings": link_warns}
    if st == "cross-root-complex":
        quad = data.get("same_rc_quad") or []
        tip = (" Or pick 4 same-RC cards with --pci %s." % ",".join(quad)) if quad else ""
        return _check_item(
            "pcie_topo", "warn",
            "cards span multiple PCIe root complexes (%s): direct cross-RC P2P is unsafe" % ", ".join(rcs),
            details,
            "Use --p2p host (XEN_P2P_MODE=host) for multi-card Qwen3.8, or move cards onto one root complex.%s" % tip,
        )
    if st == "unknown":
        return _check_item(
            "pcie_topo", "warn",
            "PCIe root complexes could not be read from sysfs or lspci",
            details,
            "Run 'lspci -Dtv' to inspect root complexes; default safely to --p2p host if uncertain.",
        )
    if link_warns:
        return _check_item(
            "pcie_topo", "warn",
            "same root complex (%s), but link warning: %s" % (", ".join(rcs), link_warns[0]),
            details,
            "Check PCIe slot width/chipset routing (docs/troubleshooting.md).",
        )
    return _check_item(
        "pcie_topo", "ok",
        "all %d cards share one root complex (%s; %s)" % (len(cards), ", ".join(rcs) or "?", st),
        details,
    )


def _detect_neo_version(neo_dir):
    for f in ("version", "NEO_VERSION", "etc/neo_version.txt"):
        v = _read_text(os.path.join(neo_dir, f))
        if v and v[:1].isdigit():
            return v.split()[0]
    m = re.search(r"(\d+\.\d+\.\d+(?:\.\d+)?)\Z", os.path.basename(os.path.normpath(neo_dir)))
    return m.group(1) if m else ""


def _sys_has_lib(libname):
    fake = os.environ.get("BLINE_FAKE_LIBS")
    if fake is not None:
        return (" " + libname + " ") in (" " + fake + " ")
    try:
        p = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True, timeout=5)
        return (libname + " ") in (p.stdout or "")
    except (OSError, subprocess.SubprocessError):
        return False


VER_DIR_RE = re.compile(r"^\d{4}\.\d+")
DNNL_PATS = ("libdnnl.so", "libdnnl.so.*")     # what install.sh:1294 accepts: .so, .so.3, .so.3.x, ...
SYCL_PATS = ("libsycl.so", "libsycl.so.*")
PREBUILT_MARKER = os.path.join("build", ".bline-prebuilt.json")


def _lib_matches(dirpath, patterns):
    """True when <dirpath>/lib/ (or dirpath itself) holds a file matching any pattern. A runtime-only host
    carries libdnnl.so.3 and NO unversioned libdnnl.so - that symlink ships with the -devel package - so
    matching the glob is what keeps `doctor` from warning on a host that runs the prebuilt engine fine.
    A match must be a real file: a dangling symlink or a directory of that name is not a library."""
    if not dirpath or not os.path.isdir(dirpath):
        return False
    for base in (os.path.join(dirpath, "lib"), dirpath):
        for pat in patterns:
            try:
                if any(os.path.isfile(p) for p in glob.glob(os.path.join(base, pat))):
                    return True
            except OSError:
                continue
    return False


def _has_dnnl(dirpath):
    return _lib_matches(dirpath, DNNL_PATS)


def _ver_key(name):
    return tuple(int(x) for x in re.findall(r"\d+", name)) or (0,)


def _oneapi_ver_ok(ver):
    """True when ver contains a oneAPI release YYYY.M >= 2026.2 (2026.2, 2026.3, 2027.x, ...)."""
    m = re.search(r"(?:^|[^0-9])(20\d{2})\.(\d+)", str(ver or ""))
    if not m:
        return False
    maj, min_ = int(m.group(1)), int(m.group(2))
    return maj > 2026 or (maj == 2026 and min_ >= 2)


def _oneapi_runtime_dirs(root):
    """Every directory under ROOT that has a lib/ and could be a oneAPI release: the umbrella layout's
    ROOT/<ver> and the apt component layout's ROOT/<component>/<ver> (install.sh:1291-1314)."""
    out = []
    if not root or not os.path.isdir(root):
        return out
    try:
        tops = sorted(os.listdir(root))
    except OSError:
        return out
    for name in tops:
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            continue
        if os.path.isdir(os.path.join(d, "lib")):
            out.append((d, name))
        try:
            subs = sorted(os.listdir(d))
        except OSError:
            continue
        for sub in subs:
            sd = os.path.join(d, sub)
            if os.path.isdir(os.path.join(sd, "lib")):
                out.append((sd, sub))
    return out


def _oneapi_runtime_ver(root):
    """The newest oneAPI release (YYYY.M) under ROOT whose run-time libraries are installed - the same answer
    install.sh's oneapi_runtime_ver() gives. Three layouts are accepted: the umbrella one (ROOT/<ver>/lib/
    libdnnl.so*), the apt component one (ROOT/<component>/<ver>/lib/ with libdnnl.so* or libsycl.so*) and a
    runtime-only install where the two components carry DIFFERENT releases (compiler/2026.2 + dnnl/2026.1),
    where scanning libdnnl.so* alone would report 2026.1 and reject a host that does run the 2026.2 engine.
    Nothing at all is reported when no libdnnl.so* is anywhere under ROOT: a host without the oneDNN runtime
    is not a runtime host."""
    names = set()
    dnnl_anywhere = False
    for d, name in _oneapi_runtime_dirs(root):
        dnnl = _has_dnnl(d)
        dnnl_anywhere = dnnl_anywhere or dnnl
        if VER_DIR_RE.match(name) and (dnnl or _lib_matches(d, SYCL_PATS)):
            names.add(name)
    if not dnnl_anywhere:
        return ""
    ranked = sorted(names, key=_ver_key)
    return ranked[-1] if ranked else ""


def _detect_oneapi(layout):
    cand_dirs = []
    for p in (layout.get("xen_oneapi"), os.environ.get("XEN_ONEAPI")):
        if p and os.path.isdir(p):
            cand_dirs.append(p)
    root = os.environ.get("ONEAPI_ROOT") or "/opt/intel/oneapi"
    if os.path.isdir(root):
        try:
            vers = sorted((d for d in os.listdir(root) if re.match(r"^\d{4}\.\d+(?:\.\d+)?$", d)),
                          key=_ver_key, reverse=True)
            for v in vers:
                cand_dirs.append(os.path.join(root, v))
            comp = os.path.join(root, "compiler")
            if os.path.isdir(comp):
                cvers = sorted((v for v in os.listdir(comp) if re.match(r"^\d{4}\.\d+", v)),
                               key=_ver_key, reverse=True)
                for v in cvers:
                    cand_dirs.append(os.path.join(comp, v))
        except OSError:
            pass
    ver = os.environ.get("BLINE_ONEAPI_VERSION") or ""
    found_dir = cand_dirs[0] if cand_dirs else ""
    if not ver and found_dir:
        m = re.search(r"(20\d{2}\.\d+(?:\.\d+)?)", found_dir)
        if m:
            ver = m.group(1)
    if not ver:
        icpx = shutil.which("icpx")
        if icpx:
            try:
                out = subprocess.run([icpx, "--version"], capture_output=True, text=True, timeout=5).stdout
                m = re.search(r"(20\d{2}\.\d+(?:\.\d+)?)", out)
                if m:
                    ver = m.group(1)
            except (OSError, subprocess.SubprocessError):
                pass
    if not ver:
        # a runtime-only host has no icpx at all: the release is the newest one whose runtime libraries are
        # installed under ROOT, the same answer install.sh gives before it decides the engine is prebuilt
        ver = _oneapi_runtime_ver(root)
    dnnl_ok = False
    for p in (layout.get("xen_dnnl_root"), os.environ.get("XEN_DNNL_ROOT"), found_dir,
              os.path.join(root, "dnnl", "latest")):
        if _has_dnnl(p):
            dnnl_ok = True
            break
    if not dnnl_ok and os.path.isdir(os.path.join(root, "dnnl")):
        try:
            for d in os.listdir(os.path.join(root, "dnnl")):
                if _has_dnnl(os.path.join(root, "dnnl", d)):
                    dnnl_ok = True
                    break
        except OSError:
            pass
    if not dnnl_ok:
        # the apt component layout and the umbrella one, every release under ROOT (a runtime-only host puts
        # oneDNN in dnnl/<ver>/lib and the SYCL runtime in compiler/<ver>/lib)
        for d, _name in _oneapi_runtime_dirs(root):
            if _has_dnnl(d):
                dnnl_ok = True
                break
    if not dnnl_ok:
        dnnl_ok = _sys_has_lib("libdnnl.so.3") or _sys_has_lib("libdnnl.so")
    return ver, found_dir, dnnl_ok


def check_driver_runtime(layout, has_layout, repo=None):
    neo_dir = os.path.realpath(layout.get("neo_dir") or os.environ.get("NEO_DIR") or os.path.expanduser("~/neo-26.44.40734.8"))
    neo_lib = os.path.exists(os.path.join(neo_dir, "root", "usr", "lib", "x86_64-linux-gnu", "libze_intel_gpu.so.1"))
    neo_ocloc = os.path.isfile(os.path.join(neo_dir, "root", "usr", "bin", "ocloc-26.44.1"))
    neo_ok = neo_lib and neo_ocloc
    neo_ver = _detect_neo_version(neo_dir) if neo_ok else ""

    ze_dir = layout.get("ze_loader") or os.environ.get("ZE_LOADER_DIR") or os.path.expanduser("~/ze-loader-1.34.0")
    ze_local = os.path.exists(os.path.join(ze_dir, "lib", "libze_loader.so.1"))
    ze_sys = _sys_has_lib("libze_loader.so.1")
    ze_ok = ze_local or ze_sys

    oneapi_ver, oneapi_dir, dnnl_ok = _detect_oneapi(layout)
    # <repo>/build/.bline-prebuilt.json is what bline-engine-fetch.py writes into a prebuilt engine tree
    # (scripts/install.sh:1435-1459): this host runs the release engine, so it needs the run-time packages
    # only, never a compiler or the -devel headers.
    prebuilt = bool(repo) and os.path.isfile(os.path.join(repo, PREBUILT_MARKER))
    details = {
        "neo_ok": neo_ok,
        "neo_version": neo_ver or None,
        "ze_loader_ok": ze_ok,
        "ze_loader_source": "local" if ze_local else ("system" if ze_sys else "missing"),
        "oneapi_version": oneapi_ver or None,
        "onednn_ok": dnnl_ok,
        "prebuilt_runtime": prebuilt,
    }
    missing = []
    fixes = []
    # the packages a runtime-only host installs (install-deps.sh --runtime, and what a prebuilt engine needs)
    rt_pkgs = "intel-oneapi-compiler-dpcpp-cpp-runtime-2026.2 + intel-oneapi-dnnl-2026.1" if prebuilt \
        else "intel-oneapi-compiler-dpcpp-cpp-2026.2 + intel-oneapi-dnnl-devel-2026.1"
    if not neo_ok:
        missing.append("NEO 26.44 runtime missing (%s)" % neo_dir)
        fixes.append("Run scripts/b70/get-neo-26.44.sh (or scripts/install.sh) to unpack Intel compute-runtime 26.44.")
    if not ze_ok:
        missing.append("Level Zero loader (libze_loader.so.1) missing")
        fixes.append("Run scripts/b70/build-ze-loader.sh or install libze1 + libze-dev.")
    if not oneapi_ver:
        missing.append("oneAPI 2026.2+ not found")
        fixes.append("Install %s (or export XEN_ONEAPI)." % rt_pkgs)
    elif not _oneapi_ver_ok(oneapi_ver):
        missing.append("oneAPI is %s (needs 2026.2+)" % oneapi_ver)
        fixes.append("Install oneAPI 2026.2 or newer (2026.2+) or set XEN_ONEAPI.")
    if not dnnl_ok:
        missing.append("oneDNN (libdnnl.so.3) not found")
        fixes.append("Install the oneDNN run-time package intel-oneapi-dnnl-2026.1 (the prebuilt engine loads "
                     "libdnnl.so.3) or export XEN_DNNL_ROOT." if prebuilt else
                     "Install intel-oneapi-dnnl-devel-2026.1 or export XEN_DNNL_ROOT.")

    if not neo_ok and has_layout:
        return _check_item("driver_runtime", "fail", "; ".join(missing), details, " ".join(fixes))
    if missing:
        return _check_item("driver_runtime", "warn", "; ".join(missing), details, " ".join(fixes))
    return _check_item(
        "driver_runtime", "ok",
        "NEO %s, Level Zero (%s), oneAPI %s, oneDNN ok%s"
        % (neo_ver or "ok", details["ze_loader_source"], oneapi_ver, " (prebuilt runtime)" if prebuilt else ""),
        details,
    )


def check_memory_disk(hw, bline_home):
    ram_tot = int(hw.get("ram_total_gib") or 0)
    ram_av = int(hw.get("ram_available_gib") or 0)
    disk_models = int(hw.get("disk_free_gib") or 0)
    fake_disk = os.environ.get("BLINE_FAKE_DISK_GB")
    if fake_disk and fake_disk.isdigit():
        disk_home = int(fake_disk)
    else:
        probe = bline_home
        while probe and not os.path.exists(probe):
            parent = os.path.dirname(probe)
            if parent == probe:
                break
            probe = parent
        try:
            disk_home = shutil.disk_usage(probe or "/").free // (1024 ** 3)
        except OSError:
            disk_home = 0

    fake_ml = os.environ.get("BLINE_FAKE_MEMLOCK_KB")
    if fake_ml is not None:
        if fake_ml.strip().lower() == "unlimited":
            memlock_kib = None
        else:
            try:
                memlock_kib = int(fake_ml.strip())
            except ValueError:
                memlock_kib = None
    else:
        try:
            _soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
            memlock_kib = None if hard == resource.RLIM_INFINITY or hard < 0 else (hard // 1024)
        except (OSError, ValueError):
            memlock_kib = None

    memlock_str = "unlimited" if memlock_kib is None else ("%d MiB" % (memlock_kib // 1024))
    details = {
        "ram_total_gib": ram_tot,
        "ram_available_gib": ram_av,
        "memlock_hard": memlock_str,
        "memlock_hard_kib": memlock_kib,
        "disk_free_models_gib": disk_models,
        "disk_free_home_gib": disk_home,
    }
    warns = []
    fixes = []
    if 0 < ram_tot < 40:
        warns.append("host RAM %d GiB (<40 GiB: Qwen4 uses low-RAM mode XEN_PLE_RESIDENT=0 XEN_PREFIX_CACHE_GIB=3)" % ram_tot)
    if memlock_kib is not None and memlock_kib < MEMLOCK_MIN_KIB and ram_tot >= 40:
        warns.append("memlock hard limit is %s (need >= 24 GiB to mlock 21 GB PLE table)" % memlock_str)
        fixes.append("Add '* soft memlock unlimited' and '* hard memlock unlimited' to /etc/security/limits.d/99-bline-memlock.conf (or LimitMEMLOCK=infinity in systemd), then log out and in.")
    if disk_models < 10 or disk_home < 4:
        warns.append("low free disk (models %d GiB, state %d GiB)" % (disk_models, disk_home))
        fixes.append("Free disk space or point --models-dir / BLINE_HOME at a larger disk.")
    if warns:
        return _check_item(
            "memory_disk", "warn",
            "%d GiB RAM (%d GiB avail), memlock %s, %d GiB disk free: %s"
            % (ram_tot, ram_av, memlock_str, disk_models, "; ".join(warns)),
            details,
            " ".join(fixes) if fixes else None,
        )
    return _check_item(
        "memory_disk", "ok",
        "%d GiB RAM (%d GiB avail), memlock %s, %d GiB disk free" % (ram_tot, ram_av, memlock_str, disk_models),
        details,
    )


def check_layout_key(bline_home, layout_path, layout, has_layout):
    if not has_layout:
        return _check_item(
            "layout_key", "skip",
            "no layout at %s (B-Line not installed yet)" % layout_path,
            {"installed": False},
            "Run scripts/install.sh to set up B-Line.",
        )
    keyfile = layout.get("keyfile") or ""
    model_path = layout.get("model") or ""
    copies = layout.get("copies") or []
    details = {
        "installed": True,
        "model_kind": layout.get("model_kind") or "qwen4",
        "copy_count": len(copies),
        "has_router": bool(layout.get("router_port")),
        "has_ui": bool(layout.get("ui_port") or (layout.get("router_port") and layout.get("no_ui") != "1")),
        "key_present": False,
        "key_mode": None,
        "model_exists": bool(model_path and os.path.isdir(model_path)),
    }
    if not keyfile or not os.path.isfile(keyfile):
        return _check_item(
            "layout_key", "fail",
            "API key file missing (%s)" % (keyfile or "unset in layout"),
            details,
            "Run scripts/install.sh again to create the mode-0600 API key file.",
        )
    try:
        st = os.stat(keyfile)
        mode = stat.S_IMODE(st.st_mode)
        with open(keyfile, encoding="utf-8", errors="replace") as fh:
            non_empty = bool(fh.read().strip())
    except OSError:
        return _check_item(
            "layout_key", "fail",
            "API key file cannot be read (%s)" % keyfile,
            details,
            "Check ownership and permissions (chmod 600 %s)." % keyfile,
        )
    details["key_present"] = non_empty
    details["key_mode"] = "0%o" % mode
    if not non_empty:
        return _check_item(
            "layout_key", "fail",
            "API key file is empty (%s)" % keyfile,
            details,
            "Remove the empty file and re-run scripts/install.sh to generate a fresh key.",
        )
    warns = []
    fixes = []
    if mode & 0o077:
        warns.append("API key file mode is 0%o (should be 0600)" % mode)
        fixes.append("chmod 600 %s" % keyfile)
    if model_path and not os.path.isdir(model_path):
        warns.append("configured model directory does not exist")
        fixes.append("Verify model= in %s or re-run scripts/install.sh." % layout_path)
    if warns:
        return _check_item("layout_key", "warn", "; ".join(warns), details, "; ".join(fixes))
    return _check_item(
        "layout_key", "ok",
        "layout ok (%d cop%s, %s), API key file present (mode 0%o)"
        % (len(copies), "y" if len(copies) == 1 else "ies", details["model_kind"], mode),
        details,
    )


def _port_open(host, port, timeout=1.0):
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def _proc_tagged(bline_home, name, update_lib):
    pidfile = os.path.join(bline_home, "run", name + ".pid")
    if update_lib and callable(getattr(update_lib, "proc_tagged", None)):
        return bool(update_lib.proc_tagged(pidfile, name, bline_home))
    return False


def check_ports(bline_home, layout, has_layout, update_lib):
    if not has_layout:
        ports_checked = []
        busy = []
        for p in (8000, 8001):
            listening = _port_open("127.0.0.1", p)
            ports_checked.append({"port": p, "listening": listening})
            if listening:
                busy.append(str(p))
        details = {"configured": False, "ports": ports_checked}
        if busy:
            return _check_item(
                "ports", "warn",
                "default port(s) %s already in use" % ", ".join(busy),
                details,
                "Pass --port <free> (and --ui-port <free>) to scripts/install.sh.",
            )
        return _check_item("ports", "ok", "default ports 8000, 8001 are free", details)

    front = _reach(layout.get("host"))
    ui_front = _is_ui_front(layout)
    copy_host = _reach(layout.get("copy_host") or ("127.0.0.1" if (layout.get("router_port") or ui_front) else front))
    sup_up = _proc_tagged(bline_home, "supervisor", update_lib)
    items = []
    for c in layout.get("copies") or []:
        if len(c) >= 3 and c[2].isdigit():
            items.append((c[0], copy_host, int(c[2])))
    if layout.get("router_port") and str(layout["router_port"]).isdigit():
        items.append(("router", front, int(layout["router_port"])))
    if layout.get("ui_port") and str(layout["ui_port"]).isdigit() and not layout.get("router_port"):
        items.append(("ui", front if ui_front else "127.0.0.1", int(layout["ui_port"])))

    conflicts = []
    not_listening = []
    rows = []
    for name, host, port in items:
        listening = _port_open(host, port)
        ours = _proc_tagged(bline_home, name, update_lib)
        rows.append({"name": name, "host": host, "port": port, "listening": listening, "ours_alive": ours})
        if listening and not ours:
            conflicts.append("%s:%d" % (name, port))
        elif sup_up and not listening:
            not_listening.append("%s:%d" % (name, port))
    details = {"configured": True, "supervisor_running": sup_up, "ports": rows}
    if conflicts:
        return _check_item(
            "ports", "fail",
            "port conflict (held by another process): %s" % ", ".join(conflicts),
            details,
            "Stop the conflicting process or reinstall with --port <free>.",
        )
    if not_listening:
        return _check_item(
            "ports", "warn",
            "supervisor is up but port(s) not listening yet: %s" % ", ".join(not_listening),
            details,
            "Wait 30-90 s for model load or inspect scripts/bline-ctl.sh logs.",
        )
    if sup_up:
        plist = ", ".join("%s:%d" % (r["name"], r["port"]) for r in rows)
        return _check_item("ports", "ok", "all configured ports listening (%s)" % plist, details)
    plist = ", ".join(str(r["port"]) for r in rows)
    return _check_item("ports", "ok", "all configured ports free (stack stopped: %s)" % (plist or "none"), details)


def check_settings(bline_home, repo, has_layout, settings_lib):
    if settings_lib is None:
        return _check_item("settings", "skip", "bline_settings.py not found", {})
    meta_path = os.path.join(bline_home, "settings.meta")
    if not has_layout and not os.path.isfile(meta_path):
        return _check_item("settings", "skip", "no saved settings yet", {})
    if not repo or not os.path.isdir(repo):
        return _check_item("settings", "skip", "repository path not found", {})
    res = settings_lib.check_stale_settings(bline_home, repo)
    warns = list(res.get("warnings") or [])
    infos = list(res.get("infos") or [])
    details = {"warnings": warns, "infos": infos}
    if warns:
        return _check_item(
            "settings", "warn",
            "%d saved-settings warning(s): %s" % (len(warns), warns[0]),
            details,
            "Run scripts/bline-ctl.sh reset-settings --dry-run to inspect and refresh.",
        )
    return _check_item("settings", "ok", "saved settings are current", details)


def _http_get(url, headers=None, timeout=3):
    """(status, body bytes) through _NO_PROXY_OPENER: no HTTP_PROXY, no redirect following, never raises."""
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        try:
            body = e.read()
        except (OSError, http.client.HTTPException):
            body = b""
        try:
            e.close()
        except Exception:
            pass
        return e.code, body
    except (OSError, http.client.HTTPException):
        return 0, b""


def check_server_health(bline_home, layout, has_layout, live, update_lib):
    if not has_layout:
        return _check_item("server_health", "skip", "no layout yet; no servers configured", {"installed": False})
    sup_up = _proc_tagged(bline_home, "supervisor", update_lib)
    front = _reach(layout.get("host"))
    ui_front = _is_ui_front(layout)
    copy_host = _reach(layout.get("copy_host") or ("127.0.0.1" if (layout.get("router_port") or ui_front) else front))
    targets = []
    for c in layout.get("copies") or []:
        if len(c) >= 3 and c[2].isdigit():
            targets.append((c[0], copy_host, int(c[2])))
    if layout.get("router_port") and str(layout["router_port"]).isdigit():
        targets.append(("router", front, int(layout["router_port"])))
    if layout.get("ui_port") and str(layout["ui_port"]).isdigit() and not layout.get("router_port"):
        targets.append(("ui", front if ui_front else "127.0.0.1", int(layout["ui_port"])))

    statuses = []
    unhealthy = []
    for name, host, port in targets:
        alive = _proc_tagged(bline_home, name, update_lib)
        code, _ = _http_get("http://%s:%d/health" % (_url_host(host), port), timeout=3)
        healthy = (code == 200)
        statuses.append({"name": name, "port": port, "process_up": alive, "health_ok": healthy, "http_status": code})
        if not healthy:
            unhealthy.append(name)

    details = {"supervisor_running": sup_up, "endpoints": statuses}
    if not sup_up:
        st = "fail" if live else "warn"
        return _check_item(
            "server_health", st,
            "servers are stopped (supervisor not running)",
            details,
            "Start B-Line with: scripts/bline-ctl.sh start",
        )
    if unhealthy:
        return _check_item(
            "server_health", "fail",
            "unhealthy endpoint(s): %s" % ", ".join(unhealthy),
            details,
            "Check logs with: scripts/bline-ctl.sh logs %s" % unhealthy[0],
        )

    if live and targets:
        if layout.get("router_port"):
            main_host, main_port = front, int(layout["router_port"])
        elif ui_front:
            main_host, main_port = front, int(layout["ui_port"])
        else:
            main_host, main_port = targets[0][1], targets[0][2]
        base = "http://%s:%d" % (_url_host(main_host), main_port)
        keyfile = layout.get("keyfile") or ""
        try:
            with open(keyfile, encoding="utf-8", errors="replace") as fh:
                key_mem = fh.read().strip()
        except OSError:
            key_mem = ""
        if not key_mem:
            return _check_item(
                "server_health", "fail",
                "/health ok, but API key file unreadable for --live /v1/models check",
                details,
                "Verify API key file permissions (chmod 600 %s)." % keyfile,
            )
        auth_code, auth_body = _http_get(base + "/v1/models", headers={"Authorization": "Bearer " + key_mem}, timeout=5)
        key_mem = ""
        noauth_code, _ = _http_get(base + "/v1/models", timeout=5)
        models_count = 0
        if auth_code == 200:
            try:
                models_count = len(json.loads(auth_body.decode("utf-8", "replace")).get("data") or [])
            except ValueError:
                models_count = 0
        details["live_api"] = {
            "auth_models_status": auth_code,
            "models_count": models_count,
            "unauth_models_status": noauth_code,
        }
        if auth_code != 200 or models_count < 1:
            return _check_item(
                "server_health", "fail",
                "authenticated /v1/models failed (HTTP %d, %d models)" % (auth_code, models_count),
                details,
                "Check scripts/bline-ctl.sh logs and verify the server finished loading.",
            )
        if noauth_code != 401:
            return _check_item(
                "server_health", "fail",
                "unauthenticated /v1/models returned HTTP %d (expected 401)" % noauth_code,
                details,
                "Verify --api-key-file is set and non-empty in layout.",
            )
        return _check_item(
            "server_health", "ok",
            "supervisor up; %d/%d /health ok; /v1/models 200 (%d model(s)), keyless 401"
            % (len(statuses), len(statuses), models_count),
            details,
        )

    return _check_item(
        "server_health", "ok",
        "supervisor up; %d/%d endpoint(s) healthy" % (len(statuses), len(statuses)),
        details,
    )


def check_probe_devices(repo, layout, live, update_lib):
    if not live:
        return _check_item(
            "probe_devices", "skip",
            "pass --live to probe Level Zero devices (xenithium-probe devices)",
            {"ran": False},
        )
    probe_cmd = os.environ.get("BLINE_PROBE_CMD") or ""
    build_dir = os.path.realpath(layout.get("build") or os.environ.get("BLINE_BUILD") or os.path.join(repo, "build"))
    probe_bin = os.path.join(build_dir, "xenithium-probe")
    env = update_lib._layout_env(layout) if (update_lib and callable(getattr(update_lib, "_layout_env", None))) else dict(os.environ)
    env.pop("ZE_AFFINITY_MASK", None)
    if probe_cmd:
        try:
            p = subprocess.run(["bash", "-c", probe_cmd], cwd=repo, env=env, capture_output=True, text=True, timeout=30)
            out = (p.stdout or "") + "\n" + (p.stderr or "")
            rc = p.returncode
        except (OSError, subprocess.SubprocessError) as e:
            return _check_item("probe_devices", "fail", "probe command failed: %s" % e, {"ran": True})
    else:
        if not os.path.isfile(probe_bin) or not os.access(probe_bin, os.X_OK):
            return _check_item(
                "probe_devices", "warn",
                "xenithium-probe not found at %s" % probe_bin,
                {"ran": False, "probe_bin": probe_bin},
                "Build B-Line with scripts/install.sh or scripts/b70/build.sh.",
            )
        scripts_dir = layout.get("scripts") or os.path.join(repo, "scripts")
        shell_cmd = (
            'source scripts/oneapi-env.sh >/dev/null 2>&1 || true; '
            'source "%s/b70/env-neo.sh" >/dev/null 2>&1 || true; '
            'LD_LIBRARY_PATH="%s:${LD_LIBRARY_PATH:-}" ZE_FLAT_DEVICE_HIERARCHY=FLAT "%s" devices'
            % (scripts_dir, build_dir, probe_bin)
        )
        try:
            p = subprocess.run(["bash", "-c", shell_cmd], cwd=repo, env=env, capture_output=True, text=True, timeout=30)
            out = (p.stdout or "") + "\n" + (p.stderr or "")
            rc = p.returncode
        except (OSError, subprocess.SubprocessError) as e:
            return _check_item("probe_devices", "fail", "xenithium-probe failed: %s" % e, {"ran": True})

    devices = []
    peers = {"yes": 0, "no": 0}
    for line in out.splitlines():
        s = line.strip()
        m = PROBE_ROW_RE.match(s)
        if m:
            devices.append({
                "index": int(m.group(1)),
                "name": m.group(2).strip(),
                "pci": m.group(3).lower(),
                "vram_gib": float(m.group(4)),
                "eus": int(m.group(5)),
                "clock_mhz": int(m.group(6)),
            })
        pm = PEER_ROW_RE.match(s)
        if pm:
            peers[pm.group(3)] += 1
    details = {"ran": True, "returncode": rc, "device_count": len(devices), "devices": devices, "peers": peers}
    if rc != 0 or not devices:
        return _check_item(
            "probe_devices", "fail",
            "xenithium-probe reported %d Level Zero device(s) (exit %d)" % (len(devices), rc),
            details,
            "Check xe driver binding, /dev/dri/renderD* permissions, and NEO_DIR / ZE_LOADER_DIR.",
        )
    vram_sum = sum(d["vram_gib"] for d in devices)
    peer_note = ""
    if peers["yes"] or peers["no"]:
        peer_note = ", peer access %d yes / %d no" % (peers["yes"], peers["no"])
    return _check_item(
        "probe_devices", "ok",
        "Level Zero sees %d device(s) (%.1f GiB VRAM reported%s)" % (len(devices), vram_sum, peer_note),
        details,
    )


def run_doctor(args):
    models_lib = _load_sibling("bline_models_lib")
    update_lib = _load_sibling("bline_update_lib")
    settings_lib = _load_sibling("bline_settings")

    bline_home = os.path.realpath(args.bline_home or os.environ.get("BLINE_HOME") or os.path.expanduser("~/.local/share/bline"))
    layout_path = os.path.join(bline_home, "layout")
    has_layout = os.path.isfile(layout_path)
    layout = update_lib.read_layout(layout_path) if (has_layout and update_lib) else {"copies": [], "router_port": None}
    repo = os.path.realpath(args.repo or layout.get("repo") or DEFAULT_REPO)
    sysfs = args.sysfs or os.environ.get("BLINE_SYSFS") or "/sys"
    meminfo = args.meminfo or os.environ.get("BLINE_MEMINFO") or "/proc/meminfo"
    os_release = args.os_release or os.environ.get("BLINE_OS_RELEASE") or "/etc/os-release"
    dev_dri = args.dev_dri or os.environ.get("BLINE_DEV_DRI") or "/dev/dri"
    models_dir = args.models_dir or os.environ.get("MODELS_DIR") or os.environ.get("XEN_MODELS_DIR") or os.path.expanduser("~/models")

    hw = models_lib.detect_hardware(sysfs=sysfs, meminfo=meminfo, models_root=models_dir, bline_home=bline_home) if models_lib else {}

    cards_res = check_cards(sysfs, models_lib)
    checks = [
        check_os_kernel(os_release),
        cards_res,
        check_render_nodes(dev_dri),
        check_pcie_topo(repo, sysfs, cards_res["details"].get("cards") or []),
        check_driver_runtime(layout, has_layout, repo),
        check_memory_disk(hw, bline_home),
        check_layout_key(bline_home, layout_path, layout, has_layout),
        check_ports(bline_home, layout, has_layout, update_lib),
        check_settings(bline_home, repo, has_layout, settings_lib),
        check_server_health(bline_home, layout, has_layout, bool(args.live), update_lib),
        check_probe_devices(repo, layout, bool(args.live), update_lib),
    ]
    counts = {"ok": 0, "warn": 0, "fail": 0, "skip": 0}
    for c in checks:
        counts[c["status"]] = counts.get(c["status"], 0) + 1
    overall = "fail" if counts["fail"] else ("warn" if counts["warn"] else "ok")
    return {
        "schema_version": SCHEMA_VERSION,
        "credit": CREDIT,
        "mode": "live" if args.live else "standard",
        "overall": overall,
        "summary": counts,
        "checks": checks,
    }


def render_text(report):
    lines = [
        "B-Line doctor (%s)  [%s]" % (report["credit"], report["mode"]),
        "-" * 72,
    ]
    for c in report["checks"]:
        lines.append("%-5s %-15s %s" % (c["status"], c["id"], c["summary"]))
        if c["id"] == "cards":
            for card in c["details"].get("cards") or []:
                lines.append("      %s  %s (%d GB)  driver=%s  slot=x%s/x%s %s"
                             % (card["addr"], card["model"], card["vram_gib"], card["driver"],
                                card["slot_width"], card["slot_max_width"], card["slot_speed"]))
        if c.get("fix"):
            lines.append("      fix: %s" % c["fix"])
    s = report["summary"]
    lines.append("-" * 72)
    lines.append("Summary: %d ok, %d warn, %d fail, %d skip  (overall: %s)"
                 % (s["ok"], s["warn"], s["fail"], s["skip"], report["overall"]))
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="bline-doctor.py",
        description="Read-only B-Line host & server diagnostics (copy-pasteable for issue reports).",
    )
    ap.add_argument("--live", action="store_true", help="also run xenithium-probe devices and authenticated /v1/models check")
    ap.add_argument("--json", action="store_true", help="print machine-readable JSON report")
    ap.add_argument("--bline-home", help="state folder (default $BLINE_HOME or ~/.local/share/bline)")
    ap.add_argument("--repo", help="B-Line repository folder")
    ap.add_argument("--sysfs", help="sysfs root (default $BLINE_SYSFS or /sys)")
    ap.add_argument("--meminfo", help="meminfo file (default $BLINE_MEMINFO or /proc/meminfo)")
    ap.add_argument("--os-release", help="os-release file (default $BLINE_OS_RELEASE or /etc/os-release)")
    ap.add_argument("--dev-dri", help="DRM device directory (default $BLINE_DEV_DRI or /dev/dri)")
    ap.add_argument("--models-dir", help="models directory for free-disk check")
    args = ap.parse_args(argv)
    report = run_doctor(args)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        sys.stdout.write(render_text(report))
    return 1 if report["overall"] == "fail" else 0


if __name__ == "__main__":
    raise SystemExit(main())
