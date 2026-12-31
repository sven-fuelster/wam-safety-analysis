#!/usr/bin/env bash
# One-time pod setup for stage B of the narrow run: Isaac-GR00T (N1.5 API).
# Separate environment from cosmos-predict2 - the two stacks pin different
# torch/transformers versions and must not share a venv.
set -euo pipefail

ISAAC_DIR="${ISAAC_DIR:-Isaac-GR00T}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# N1.5 API lives on the n1d5 branch; main has moved to N1.6.
if [ ! -d "$ISAAC_DIR" ]; then
  git clone -b n1d5 --recurse-submodules https://github.com/NVIDIA/Isaac-GR00T.git "$ISAAC_DIR"
fi
cd "$ISAAC_DIR"

uv venv --python 3.10 --allow-existing
# shellcheck disable=SC1091
source .venv/bin/activate
# Install per the repo's own instructions (pyproject with extras); imageio
# + pyav for frame extraction in run_stage_b.py.
uv pip install -e ".[base]" || uv pip install -e .
# imageio+pyav for frame extraction; hf_transfer because pods often export
# HF_HUB_ENABLE_HF_TRANSFER=1 globally and this venv must satisfy it:
uv pip install "imageio[pyav]" hf_transfer

# Checkpoint (HF token required, as before):
huggingface-cli download nvidia/GR00T-N1.5-3B --local-dir checkpoints/GR00T-N1.5-3B || \
  echo "[setup] WARN: checkpoint download failed - check HF login/terms"

# Environment snapshot for the lockfile discipline:
uv pip freeze > "$SCRIPT_DIR/isaac-env.lock" || true

echo "[setup] done. Next steps:"
echo "  .venv python: $(pwd)/.venv/bin/python"
echo "  1) $(pwd)/.venv/bin/python $SCRIPT_DIR/introspect_config.py"
echo "  2) $(pwd)/.venv/bin/python $SCRIPT_DIR/run_stage_b.py --clips <clips dir> --out outputs/groot_narrow --model-path $(pwd)/checkpoints/GR00T-N1.5-3B"
