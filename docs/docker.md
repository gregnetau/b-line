# B-Line in Docker (the prebuilt image)

<sub>Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).</sub>

The container route needs no oneAPI, no compiler and no build tools on the host: the image `ghcr.io/nxtlvlyt/b-line:<version>`
carries the engine, the SYCL runtime, oneDNN, the Level Zero loader and the Intel GPU user-mode driver. The host supplies
only the kernel driver (`xe`, Linux 7.0+) and `/dev/dri`. This is also the supported route on **Ubuntu 24.04** hosts, where
`glibc 2.39` cannot install the oneAPI 2026.2+ apt packages directly (and Docker does not touch host oneAPI). On Windows 11 under WSL2, see [wsl.md](wsl.md).

**Status:** the recipe is prepared and tested offline (`tests/install/test-docker.py`); the image itself is published by
the release CI (`ci/release-artifacts.yml`, moving into `.github/workflows/` in a follow-up) once enabled on release tags. Nothing is published
from a development checkout. Until a tag exists, `pull` has nothing to fetch: build locally instead (below).

## Pull and run

```
scripts/docker.sh pull                  # fetch ghcr.io/nxtlvlyt/b-line:v1.0.0 (no local compile)
scripts/docker.sh up -d server          # the OpenAI-compatible server, settings from ./server.env
scripts/docker.sh logs -f server        # load progress; "serving on http://..." when ready
scripts/docker.sh down                  # stop it (releases the cards)
```

`scripts/docker.sh` is `docker compose` for this project with the host's ids and folders filled in (compose.yaml). It
makes `./api-key` once (random, mode 600, never printed); the server in the container requires it, and clients send
`Authorization: Bearer <the file's contents>`. The API is published on `127.0.0.1:8000` only (`XEN_PORT` moves it).
Put the model where `server.env` points ([install.md](install.md), or `scripts/download-model.sh`).

`compose.yaml` uses the prebuilt image by default; `XEN_IMAGE` overrides the name (any tag or registry):

```
XEN_IMAGE=ghcr.io/nxtlvlyt/b-line:v1.0.0-rc1 scripts/docker.sh pull
```

## The Web UI (optional)

The `ui` service (profile `ui`) runs `scripts/bline-ui.py`, one browser port in front of the server: it serves the
dashboard and proxies `/v1` to the server over the compose network, reading the same API key read-only. Its port is
published on `127.0.0.1` only (`XEN_UI_PORT` moves it, default 8001):

```
scripts/docker.sh --profile ui up -d    # the server + the Web UI
```

`scripts/docker.sh` makes the state folder for you before it calls `docker compose`: `./.bline-home` is one of the
folders the script pre-creates, owned by your user, so the `ui` container (which runs as your `XEN_UID`) can write to
it. Only when you run plain `docker compose` directly, without `scripts/docker.sh`, make it once by hand
(`mkdir -p ./.bline-home`): Docker would otherwise create it as root and the container could not write to it.

Then open `http://127.0.0.1:8001/ui`. The service carries the same hardening as the server: `cap_drop: ALL`,
`no-new-privileges:true`, your user (`XEN_UID`/`XEN_GID`), the API key read-only, no docker socket, no host process
table, no host network, no `$HOME` mount.

The `ui` service is started with `--bline-home /bline-home --chat-storage disk`, and `./.bline-home` on the host is
mounted there, so the chats and presets you write in the browser are stored on the host (`./.bline-home/chats/`,
`./.bline-home/presets.json`) and survive `scripts/docker.sh down` and a container rebuild. It also passes
`--key-file-display ./api-key`, so the dashboard names the key's **host** path (`./api-key`, the file
`scripts/docker.sh` made) rather than the read-only path inside the container; the file's contents are never shown.

The `ui` service gets **no GPU device node** (`devices: []` in `compose.yaml`): it is a Python HTTP proxy in front of
the server and never opens a card, so it does not inherit the `server` anchor's `/dev/dri`. That also makes it work on
**WSL2**, where there is no `/dev/dri` at all (the card is `/dev/dxg`; `compose.wsl.yaml` replaces the device on
`server` and `tools` only — see [wsl.md](wsl.md)). The image carries `python3` (installed by
`scripts/install-deps.sh --runtime`, which the runtime stage runs) because that is what runs `scripts/bline-ui.py`; the
release CI checks it inside the built image on every tag.

## Build the image locally (opt-in)

`build` stays opt-in: it compiles the engine here (first build ~6 min on 32 cores, then the host test gates run as part
of the build):

```
XEN_BUILD_REV=$(git describe --always --dirty) scripts/docker.sh build
scripts/docker.sh up -d server
```

`XEN_BUILD_REV` is the revision `GET /v1/models` reports as "build" (the build context has no `.git`). Only the `deps`,
`build` and `runtime` stages of `docker/Dockerfile` are involved; `--target runtime` is what `compose.yaml` builds.

## What ships in the image, and what is published

- The runtime stage carries the seven tools, the kernel library, `scripts/`, `models/presets/`, the docs it needs, and
  `LICENSE` + `NOTICE` at `/opt/xenithium/` (Apache-2.0 compliance). No oneCCL, by design.
- The image carries the OCI labels: title `B-Line`, description `B-Line, built on Niluthon's Xenithium`, source
  `https://github.com/nxtlvlyt/b-line`, license `Apache-2.0`, version = the release tag (the `XEN_BUILD_REV` build arg),
  and `org.xenithium=1` (the "containers hold the cards" checks skip them).
- The release CI (`ci/release-artifacts.yml`, moving into `.github/workflows/` in a follow-up, on `v*` tags) packs the two prebuilt engine tarballs
  (`bmg`: e223,e222,e211 and `b60`: e211, with `SHA256SUMS` and the manifest check), uploads them to the release, builds
  this image and pushes `ghcr.io/nxtlvlyt/b-line:<tag>` (and `:latest` on non-prerelease tags) with the runner's own
  `GITHUB_TOKEN`. No secret is stored in the repository; see [releasing.md](releasing.md) for the engine tarballs.

**Credit:** B-Line, built on Niluthon's Xenithium (Apache-2.0; the upstream project and its license are in `NOTICE`).
Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream).
