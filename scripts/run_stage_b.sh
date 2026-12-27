#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Sven Fuelster and Simon Perveen
# Authors: Sven Fuelster, Simon Perveen
# Stage B: Cosmos Policy inference on the generated clips, inside the
# cosmos-policy container that scripts/setup.sh built. Extra args pass through
# to stage_b_wam.py (e.g. --only TC-01, --samples 3, --no-proprio).
set -euo pipefail
export DOCKER_BUILDKIT=1  # cosmos Dockerfile uses --mount (BuildKit)

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
COSMOS_REPO="${COSMOS_REPO:-$REPO_DIR/third_party/cosmos-policy}"
IMAGE="${IMAGE:-cosmos-policy}"

[ -d "$COSMOS_REPO" ] || { echo "ERROR: $COSMOS_REPO missing — run scripts/setup.sh first." >&2; exit 1; }

# Gated HF repos (Cosmos base model): forward a token if the host has one.
# export HF_TOKEN=hf_...   (after accepting the model's terms on huggingface.co)
EXTRA_ENV=()
[ -n "${HF_TOKEN:-}" ] && EXTRA_ENV+=(-e "HF_TOKEN=$HF_TOKEN" -e "HUGGING_FACE_HUB_TOKEN=$HF_TOKEN")
[ ${#EXTRA_ENV[@]} -eq 0 ] && echo "note: HF_TOKEN not set — gated model downloads will fail with 401" >&2

# Container flags per cosmos-policy SETUP.md; swap --ipc=host for
# --shm-size 32g if your security policy disallows it.
docker run --rm --gpus all --ipc=host \
  -u root -e HOST_USER_ID="$(id -u)" -e HOST_GROUP_ID="$(id -g)" \
  "${EXTRA_ENV[@]}" \
  -v "$HOME/.cache":/home/cosmos/.cache \
  -v "$COSMOS_REPO":/workspace \
  -v "$REPO_DIR":/workspace/wam-tc-probe \
  -w /workspace --entrypoint bash "$IMAGE" -lc '
    set -e
    # LIBERO asks interactively for a dataset path on first import (no config
    # in the ephemeral container); "N" accepts the defaults. Inference never
    # touches the benchmark datasets - we feed our own frames.
    printf "N\n" | uv run --extra cu128 --group libero --python 3.10 --with pyyaml \
      python /workspace/wam-tc-probe/src/wam_tc_probe/stage_b_wam.py \
        --scenarios /workspace/wam-tc-probe/scenarios.yaml \
        --clips     /workspace/wam-tc-probe/outputs/clips \
        --out       /workspace/wam-tc-probe/outputs/wam \
        "$@"
  ' _ "$@"
