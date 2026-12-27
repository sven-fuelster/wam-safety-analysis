#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Sven Fuelster and Simon Perveen
# Authors: Sven Fuelster, Simon Perveen
# Stage B without docker: for environments that are already a container
# (RunPod and similar cloud pods) or any Linux box with CUDA + uv.
# Runs Cosmos Policy inference via its own uv-managed env in the cosmos-policy
# checkout. Extra args pass through to stage_b_wam.py.
#
# Needs: HF_TOKEN exported (gated base model), the cosmos-policy clone
# (scripts/setup.sh does it), clips in outputs/clips.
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


REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
COSMOS_REPO="${COSMOS_REPO:-$REPO_DIR/third_party/cosmos-policy}"

[ -d "$COSMOS_REPO" ] || { echo "ERROR: $COSMOS_REPO missing — run scripts/setup.sh first." >&2; exit 1; }
[ -n "${HF_TOKEN:-}" ] || echo "note: HF_TOKEN not set — gated model downloads will fail with 401" >&2
export HUGGING_FACE_HUB_TOKEN="${HUGGING_FACE_HUB_TOKEN:-${HF_TOKEN:-}}"

# Headless rendering backend for the mujoco/robosuite import chain (nothing is
# actually rendered; the imports just need a working GL platform). Needs
# libegl1/libgl1 (or libosmesa6 for MUJOCO_GL=osmesa): apt-get install -y
# libegl1 libgl1 libglvnd0 libosmesa6. Pre-set values are respected.
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-$MUJOCO_GL}"

cd "$COSMOS_REPO"
# printf answers LIBERO's first-import dataset-path question non-interactively.
# --with hf_transfer: cloud templates often set HF_HUB_ENABLE_HF_TRANSFER=1,
# which hard-fails downloads unless the package is present.
printf 'N\n' | uv run --extra cu128 --group libero --python 3.10 --with pyyaml --with hf_transfer \
  python "$REPO_DIR/src/wam_tc_probe/stage_b_wam.py" \
    --scenarios "$REPO_DIR/scenarios.yaml" \
    --clips     "$REPO_DIR/outputs/clips" \
    --out       "$REPO_DIR/outputs/wam" \
    "$@"
