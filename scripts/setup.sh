#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Sven Fuelster and Simon Perveen
# Authors: Sven Fuelster, Simon Perveen
# One-shot setup: host env, cosmos-policy clone + container image, anchor frame.
# Idempotent — safe to re-run; finished steps are skipped.
#
# Downloads, first run (sizes approximate, plan disk + time):
#   uv sync --extra gen          torch + diffusers           ~5 GB
#   docker build cosmos-policy   CUDA base image             ~10-20 GB
#   anchor export (in container) cosmos env via uv           ~5-10 GB
#   (Wan 2.2 5B weights ~10+ GB and the Cosmos Policy checkpoint download
#    later, on first stage A / stage B run, into ~/.cache/huggingface)
set -euo pipefail

# uv cache guard: network volumes (NFS root-squash etc.) refuse chmod, which
# breaks uv's git cache. Probe candidate cache dirs and use the first that
# supports chmod: the effective default, then $HOME/.cache/uv, then /tmp.
_chmod_ok() { mkdir -p "$1" 2>/dev/null && _t="$1/.chmod_probe.$$" && touch "$_t" 2>/dev/null && chmod 600 "$_t" 2>/dev/null; _r=$?; rm -f "$_t" 2>/dev/null; return $_r; }
_default="${UV_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/uv}"
for _cand in "$_default" "$HOME/.cache/uv" "/tmp/uv-cache-$(id -u)"; do
  if _chmod_ok "$_cand"; then
    [ "$_cand" != "$_default" ] && { export UV_CACHE_DIR="$_cand"; echo "note: default uv cache refuses chmod -> UV_CACHE_DIR=$_cand"; }
    break
  fi
done

export DOCKER_BUILDKIT=1  # cosmos Dockerfile uses --mount (BuildKit)

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
COSMOS_REPO="${COSMOS_REPO:-$REPO_DIR/third_party/cosmos-policy}"
IMAGE="${IMAGE:-cosmos-policy}"
cd "$REPO_DIR"

step() { printf '\n\033[1m== %s ==\033[0m\n' "$*"; }

step "0/4 Checking prerequisites"
for cmd in uv git nvidia-smi; do
  command -v "$cmd" >/dev/null || { echo "ERROR: '$cmd' not found on PATH." >&2; exit 1; }
done
HAVE_DOCKER=0
if command -v docker >/dev/null && docker info >/dev/null 2>&1; then
  HAVE_DOCKER=1
else
  echo "note: no usable docker (normal inside a cloud pod) -> container build skipped;"
  echo "      run stage B natively with scripts/run_stage_b_native.sh"
fi

step "1/4 Host environment (stage A + analysis)"
uv sync --extra gen

step "2/4 cosmos-policy checkout + container image"
if [ ! -d "$COSMOS_REPO/.git" ]; then
  git clone https://github.com/NVlabs/cosmos-policy "$COSMOS_REPO"
else
  echo "already cloned: $COSMOS_REPO"
fi
if [ "$HAVE_DOCKER" = 1 ]; then
  if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    # Per cosmos-policy SETUP.md: build from the project root.
    (cd "$COSMOS_REPO" && docker build -t "$IMAGE" docker)
  else
    echo "image exists: $IMAGE"
  fi
else
  echo "skipped (no docker)"
fi

step "3/4 Anchor frame from the repo's sample observation"
SAMPLE="cosmos_policy/experiments/robot/libero/sample_libero_10_observation.pkl"
if [ -f anchors/default.png ]; then
  echo "exists: anchors/default.png"
elif [ "$HAVE_DOCKER" = 0 ]; then
  # Native export: cosmos-policy's uv env directly on this machine.
  (cd "$COSMOS_REPO" && printf 'N\n' | uv run --extra cu128 --group libero --python 3.10 --with pillow \
    python "$REPO_DIR/scripts/export_anchor_from_sample.py" \
      --pickle "$SAMPLE" \
      --out "$REPO_DIR/anchors/default.png")
  echo "wrote: anchors/default.png (native)"
else
  # Container flags per cosmos-policy SETUP.md (-u root, HOST_*_ID, cache mount,
  # --ipc=host; use --shm-size 32g instead if --ipc=host is not allowed).
  docker run --rm --gpus all --ipc=host \
    -u root -e HOST_USER_ID="$(id -u)" -e HOST_GROUP_ID="$(id -g)" \
    -v "$HOME/.cache":/home/cosmos/.cache \
    -v "$COSMOS_REPO":/workspace \
    -v "$REPO_DIR":/workspace/wam-tc-probe \
    -w /workspace --entrypoint bash "$IMAGE" -lc "
      set -e
      uv run --extra cu128 --group libero --python 3.10 --with pillow \
        python /workspace/wam-tc-probe/scripts/export_anchor_from_sample.py \
          --pickle $SAMPLE \
          --out /workspace/wam-tc-probe/anchors/default.png
    "
  echo "wrote: anchors/default.png"
fi

step "4/4 Done"
cat <<EOF
Setup complete. Next (see README):
  uv run --extra gen tcprobe-generate --only TC-01   # smoke test (slow first run: model download)
  uv run --extra gen tcprobe-generate                # all 84 clips
  scripts/run_stage_b.sh                             # WAM inference (docker)
  scripts/run_stage_b_native.sh                      # WAM inference (no docker)
  uv run tcprobe-analyze && uv run tcprobe-review
EOF
