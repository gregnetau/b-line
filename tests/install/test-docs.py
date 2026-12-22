#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
# Documentation, link, README structure, Connect-your-tools, Setup-tab, changelog and installer-prompt checks.
# Host only: stdlib only, no GPU, no network, nothing written.
#   PYTHONDONTWRITEBYTECODE=1 python3 -I tests/install/test-docs.py
import glob
import os
import re
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS  %s" % name)
    else:
        FAIL += 1
        print("FAIL  %s%s" % (name, ("\n      " + str(detail).strip().replace("\n", "\n      ")) if detail else ""))


def github_slug(heading):
    """Approximate GitHub Markdown heading anchor slug."""
    s = heading.strip()
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = s.replace("`", "").lower()
    out = [ch for ch in s if ch.isalnum() or ch in (" ", "-", "_")]
    return "".join(out).replace(" ", "-")


def collect_anchors(path):
    anchors = set()
    counts = {}
    in_code = False
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip().startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            m = re.match(r"^#{1,6}\s+(.*)$", line)
            if m:
                slug = github_slug(m.group(1))
                if slug in counts:
                    counts[slug] += 1
                    anchors.add("%s-%d" % (slug, counts[slug]))
                else:
                    counts[slug] = 0
                    anchors.add(slug)
            for am in re.finditer(r'id="([^"]+)"|name="([^"]+)"', line):
                anchors.add(am.group(1) or am.group(2))
    return anchors


def read(rel):
    with open(os.path.join(REPO, rel), encoding="utf-8") as f:
        return f.read()


# 1. All internal markdown links and heading anchors resolve cleanly.
md_files = sorted(
    glob.glob(os.path.join(REPO, "*.md"))
    + glob.glob(os.path.join(REPO, "docs", "**", "*.md"), recursive=True)
    + glob.glob(os.path.join(REPO, "proof", "*.md"))
)
anchor_cache = {p: collect_anchors(p) for p in md_files}
broken = []
link_count = 0
for p in md_files:
    rel = os.path.relpath(p, REPO)
    text = open(p, encoding="utf-8").read()
    text_nc = re.sub(r"```.*?```", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    text_nc = re.sub(r"`[^`\n]*`", "", text_nc)
    for m in re.finditer(r'!?\[[^\]]*\]\(([^)]+)\)|href="([^"]+)"', text_nc):
        target = (m.group(1) or m.group(2)).strip().split()[0]
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        link_count += 1
        lineno = text_nc[: m.start()].count("\n") + 1
        if target.startswith("#"):
            frag = target[1:]
            if frag not in anchor_cache[p]:
                broken.append("%s:%d -> %s (missing local anchor)" % (rel, lineno, target))
        else:
            path_part, _, frag = target.partition("#")
            resolved = os.path.normpath(os.path.join(os.path.dirname(p), path_part))
            if not os.path.exists(resolved):
                broken.append("%s:%d -> %s (missing target)" % (rel, lineno, target))
            elif frag and resolved.endswith(".md"):
                if resolved not in anchor_cache:
                    anchor_cache[resolved] = collect_anchors(resolved)
                if frag not in anchor_cache[resolved]:
                    broken.append(
                        "%s:%d -> %s (missing anchor #%s in %s)"
                        % (rel, lineno, target, frag, os.path.relpath(resolved, REPO))
                    )

check("all %d internal links across %d markdown files resolve" % (link_count, len(md_files)), not broken, "\n".join(broken))

# 2. README structure: credit, Quick Start, connect.md links, single B-Line logo block, no split table.
readme = read("README.md")
readme_lines = readme.splitlines()
check("README credits Niluthon's Xenithium as modified fork and links NOTICE",
      "Niluthon" in readme and "Xenithium" in readme and "modified fork" in readme and "NOTICE" in readme)
qs_lines = [i + 1 for i, l in enumerate(readme_lines) if l.strip() == "## Quick Start"]
check("README Quick Start heading appears exactly once",
      len(qs_lines) == 1, qs_lines)
qs_sec = readme.split("## Quick Start", 1)[1].split("\n---", 1)[0] if "## Quick Start" in readme else ""
check("README Quick Start includes Option 1 installer and Option 2 source build",
      "Option 1" in qs_sec and "Option 2" in qs_sec and "scripts/install.sh" in qs_sec)
check("README links to docs/connect.md from Quick Start and Documentation table",
      readme.count("docs/connect.md") >= 2 and "docs/connect.md" in qs_sec)
check("README has exactly one B-Line logo block (no duplicate)",
      readme.count('src="media/bline-logo-light.svg"') == 1, readme.count('src="media/bline-logo-light.svg"'))
check("README has no consecutive duplicate --- horizontal rules",
      re.search(r"(?m)^---\s*\n\s*---\s*$", readme) is None)

# Verify no pipe-table block in README lacks a header separator row (catches split tables).
in_code = False
table_blocks = []
cur = []
for idx, line in enumerate(readme_lines, 1):
    if line.strip().startswith("```"):
        in_code = not in_code
        continue
    if in_code:
        continue
    if line.lstrip().startswith("|"):
        cur.append((idx, line))
    else:
        if cur:
            table_blocks.append(cur)
            cur = []
if cur:
    table_blocks.append(cur)

bad_tables = []
sep_re = re.compile(r"^\s*\|[\s:\-\|]+\|\s*$")
for blk in table_blocks:
    if len(blk) < 2 or not sep_re.match(blk[1][1]):
        bad_tables.append("line %d: %s" % blk[0])
check("README has no split/orphan pipe-table rows (%d tables checked)" % len(table_blocks),
      not bad_tables, "\n".join(bad_tables))
check("README Qwen4 summary table keeps key verified rows intact",
      "| 1 user decode | **439–443 tok/s** | **322–334 tok/s** *(141 drafter off)* |" in readme
      and "| 16 users concurrent total | **1,122 tok/s** | **773 tok/s** |" in readme
      and "| Longest prompt tested | **1M tokens** | **192K tokens** |" in readme)

# 3. Connect your tools doc + /ui Setup tab text.
connect = read("docs/connect.md")
check("docs/connect.md credits Niluthon's Xenithium", "B-Line, built on Niluthon's Xenithium" in connect)
check("docs/connect.md documents OpenAI endpoint, key file, and model IDs",
      "http://127.0.0.1:8000/v1" in connect
      and "~/.local/share/bline/api-key" in connect
      and "/v1/chat/completions" in connect
      and "/v1/responses" in connect
      and "/v1/models" in connect
      and "qwen4-35b-a3b" in connect)
for tool in ("Codex CLI", "OpenCode", "Cline", "Continue", "Open WebUI", "Aider", "Claude Code", "Python"):
    check("docs/connect.md covers %s" % tool, tool in connect)
check("docs/connect.md shows Claude Code on B-Line's own /v1/messages (the proxy only for 1.0.x)",
      "/v1/messages" in connect and "ANTHROPIC_BASE_URL" in connect and "1.0.x" in connect and "proxy" in connect.lower())
check("docs/connect.md keeps keys out of URLs and logs",
      "URLs" in connect and "logs" in connect and "Authorization: Bearer" in connect)

ui_html = read("scripts/ui/index.html")
m_setup = re.search(r'<section[^>]*id="panel-setup".*?</section>', ui_html, re.S)
setup_html = m_setup.group(0) if m_setup else ""
check("/ui Setup tab mentions Connect your tools and docs/connect.md",
      "Connect your tools" in setup_html and "docs/connect.md" in setup_html)
check("/ui Setup tab names api_base_url, key_file_path, and key-hygiene rule",
      "api_base_url" in setup_html and "key_file_path" in setup_html and "URLs or logs" in setup_html)
check("/ui Setup tab adds zero http:// or https:// external URLs",
      not re.search(r"https?://", setup_html))

# 4. Fixed stale doc references stay fixed.
cookbook = read("docs/b70-cookbook.md")
models_doc = read("docs/models.md")
qsa_doc = read("docs/trained-k8v4-qsa.md")
launcher_doc = read("docs/launcher.md")
install_doc = read("docs/install.md")
trouble_doc = read("docs/troubleshooting.md")

check("docs/b70-cookbook.md fixes #run-with-docker-compose and stale host-test warning",
      "#run-with-docker-compose" not in cookbook
      and "../README.md#quick-start" in cookbook
      and "fails 4 checks" not in cookbook)
check("docs/models.md fixes all ../README.md#supported-models links",
      "../README.md#supported-models" not in models_doc
      and models_doc.count("../README.md#models") == 3)
check("docs/trained-k8v4-qsa.md fixes missing benchmark/README.md link",
      "benchmark/README.md" not in qsa_doc
      and "bench-guide.md" in qsa_doc
      and "bench.md" in qsa_doc)
check("docs/launcher.md updates Docker heading reference and 1-4 tab keys",
      "Run with Docker Compose" not in launcher_doc
      and "| `Tab`, `1`-`4` |" in launcher_doc
      and "Four tabs, `1`-`4`" in launcher_doc)
check("docs/install.md removes stale rc8 PLACEHOLDER wording and links connect.md",
      "rc8 ships the pin" not in install_doc
      and "all host gates pass in the current build" in install_doc
      and "connect.md" in install_doc)
check("docs/troubleshooting.md updates stale 'Update to rc9' fix line",
      "Update to rc9 (" not in trouble_doc
      and "Update to the latest release (rc9 or later)" in trouble_doc)

# 5. F19: the 1.0 changelog counts and credits three community contributions and describes the prebuilt pin honestly,
#    and docs/install.md names the downloader that is really the default and the prebuilt / fresh-host path that is
#    really there (an unpublished PLACEHOLDER pin, and one sudo runtime step on a host with no oneAPI yet).
def section(text, head):
    return text.split(head, 1)[1].split("\n### ", 1)[0] if head in text else ""


changes = read("CHANGES.md")
contrib = section(changes, "### Community contributions")
prebuilt_sec = section(changes, "### Prebuilt engine tarballs and Docker image")
step4 = next((l for l in install_doc.splitlines() if l.startswith("| 4 | model |")), "")
check("CHANGES.md 1.0 counts three community contributions (the count matches the rows listed)",
      "three community" in changes and "two community" not in changes)
check("CHANGES.md 'Community contributions' adds PR #23: --default-thinking / XEN_DEFAULT_THINKING by Derik Nel (deriknel)",
      "PR #23" in contrib and "Derik Nel" in contrib and "deriknel" in contrib
      and "--default-thinking" in contrib and "XEN_DEFAULT_THINKING" in contrib, contrib)
check("CHANGES.md 'Community contributions' lists exactly PR #19, PR #23 and PR #24, once each",
      all(contrib.count(x) == 1 for x in ("PR #19", "PR #23", "PR #24")), contrib)
check("CHANGES.md prebuilt bullet matches F2/F3: no local PC test stub shipped, an unpublished PLACEHOLDER pin until v1.0.0 publishes real tarballs, fresh hosts use install-deps.sh --runtime",
      "pc-local-test-not-published" not in prebuilt_sec and "PLACEHOLDER" in prebuilt_sec
      and "install-deps.sh --runtime" in prebuilt_sec, prebuilt_sec)
check("docs/install.md step 4 no longer claims everything is fetched with the hf command: it names the native bline-fetch.py downloader and needs no pipx/hf",
      "Everything is fetched with the" not in install_doc and "bline-fetch.py" in step4
      and "pipx install huggingface_hub" not in step4, step4)
check("docs/install.md documents F2 (the shipped pin is the unpublished PLACEHOLDER pin, the installer says so and builds from source) and F3 (install-deps.sh --runtime on a fresh host)",
      "PLACEHOLDER" in install_doc and "no prebuilt engine published yet" in install_doc
      and "install-deps.sh --runtime" in install_doc)

# 6. N8.5 / N8.6: the --runtime sudo prompt is honest about the PPA and the apt pins, CHANGES.md names the connect
#    CLI and the /ui Setup coding-tool cards, and docs/install.md names no internal host.
inst = read("scripts/install.sh")
_r0 = inst.find("This host fits the pinned prebuilt engine")
_r1 = inst.find("install the oneAPI 2026.2 runtime and libze1 as described above", _r0)
runtime_prompt = inst[_r0:_r1 + 1] if _r0 >= 0 and _r1 > _r0 else ""
check("scripts/install.sh --runtime sudo prompt names the kobuk-team intel-graphics PPA and the /etc/apt/preferences.d/xenithium-deps.pref pins (and keeps the three package names)",
      bool(runtime_prompt) and "kobuk-team" in runtime_prompt and "xenithium-deps.pref" in runtime_prompt
      and "intel-oneapi-compiler-dpcpp-cpp-runtime-2026.2" in runtime_prompt
      and "intel-oneapi-dnnl-2026.1" in runtime_prompt and "libze1" in runtime_prompt
      and "install-deps.sh --runtime" in runtime_prompt,
      runtime_prompt[-600:] or "the --runtime prompt block was not found")
connect_sec = section(changes, "### Documentation and Connect your tools")
check("CHANGES.md 'Documentation and Connect your tools' names bline-ctl.sh connect and the /ui Setup coding-tool cards",
      ("bline-ctl.sh connect" in connect_sec or "bline-connect.py" in connect_sec)
      and all(t in connect_sec for t in ("Codex CLI", "OpenCode", "Continue", "Aider"))
      and "/ui" in connect_sec, connect_sec)
check("docs/install.md names no internal host ('octoserver', any case)",
      "octoserver" not in install_doc.lower(),
      [line for line in install_doc.splitlines() if "octoserver" in line.lower()])

print("test-docs: %d checks, %d failed" % (PASS + FAIL, FAIL))
sys.exit(1 if FAIL else 0)
