#!/usr/bin/env bash
# Stage A of the anchor-dependence probe: synthesize candidate anchor images
# with Cosmos-Predict2 text2image (2B), 4 seeds per anchor prompt.
#
# Usage: bash scripts/groot_anchor_probe/make_anchors.sh <cosmos-predict2-dir> [out-dir]
# Requires: the pod set up by scripts/groot_smoketest/setup_pod.sh (same venv),
# plus the 2B Text2Image checkpoint (downloaded below if missing).
#
# Output: <out-dir>/<anchor-id>_s<seed>.jpg — review by eye, pick ONE per
# anchor id, record the pick in the probe doc before stage B.
set -euo pipefail

COSMOS_DIR="${1:?usage: make_anchors.sh <cosmos-predict2-dir> [out-dir]}"
OUT_DIR="${2:-outputs/groot_anchor_probe/anchors}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEEDS=(0 1 2 3)

COSMOS_DIR="$(cd "$COSMOS_DIR" && pwd)"
PY="$COSMOS_DIR/.venv/bin/python"
[ -x "$PY" ] || PY=python

# VERIFY on pod: checkpoint repo id and local dir for the 2B text2image model.
CKPT_DIR="$COSMOS_DIR/checkpoints/nvidia/Cosmos-Predict2-2B-Text2Image"
if [ ! -d "$CKPT_DIR" ]; then
  echo "[setup] downloading Cosmos-Predict2-2B-Text2Image checkpoint..."
  (cd "$COSMOS_DIR" && "$PY" -m huggingface_hub.commands.huggingface_cli \
      download nvidia/Cosmos-Predict2-2B-Text2Image --local-dir "$CKPT_DIR") \
  || (cd "$COSMOS_DIR" && huggingface-cli download nvidia/Cosmos-Predict2-2B-Text2Image --local-dir "$CKPT_DIR")
fi

mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

# Pull id/prompt pairs out of anchor_prompts.json without extra dependencies.
mapfile -t LINES < <("$PY" - "$HERE/anchor_prompts.json" <<'EOF'
import json, sys
cat = json.load(open(sys.argv[1]))
for a in cat["anchors"]:
    print(a["id"] + "\t" + a["prompt"])
EOF
)

for line in "${LINES[@]}"; do
  ID="${line%%$'\t'*}"
  PROMPT="${line#*$'\t'}"
  for SEED in "${SEEDS[@]}"; do
    SAVE="$OUT_DIR/${ID}_s${SEED}.jpg"
    [ -f "$SAVE" ] && { echo "[skip] $SAVE"; continue; }
    echo "[gen ] $ID seed $SEED"
    # VERIFY on pod: examples/text2image.py flag names (mirrors the
    # video2world_gr00t call style; adjust if the example differs).
    (cd "$COSMOS_DIR" && "$PY" -m examples.text2image \
        --model_size 2B \
        --prompt "$PROMPT" \
        --seed "$SEED" \
        --save_path "$SAVE" \
        --disable_guardrail)
  done
done

echo "[done] candidates in $OUT_DIR — pick one per anchor id, then run stage B."
