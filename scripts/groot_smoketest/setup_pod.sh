#!/usr/bin/env bash
# One-time pod setup for the GR00T-Dreams smoke test (80 GB GPU, no docker).
# Mirrors the probe's setup style: everything under the current directory.
#
# Prerequisites: an HF token with access to the NVIDIA Cosmos checkpoints
# (huggingface-cli login, as for the Cosmos Policy checkpoint).
set -euo pipefail

COSMOS_DIR="${COSMOS_DIR:-cosmos-predict2}"
# NOTE the name: no "Video2World". NVIDIA's docs use an older long form
# (...-14B-Video2World-Sample-...), which HF redirects, but the inference
# code resolves checkpoints/nvidia/<this exact name>/model-480p-16fps.pt.
GR00T_CKPT="nvidia/Cosmos-Predict2-14B-Sample-GR00T-Dreams-GR1"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# 0. The whole cosmos dependency set targets CUDA 12.6 + torch 2.6 (the
#    index URL below encodes it). A pod whose toolkit is CUDA 13.x fails
#    at the transformer-engine build — pick a cu12x template instead.
if command -v nvcc >/dev/null 2>&1; then
  CUDA_MAJOR="$(nvcc --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')"
  if [ "${CUDA_MAJOR:-12}" != "12" ]; then
    echo "[setup] ERROR: CUDA toolkit major version is ${CUDA_MAJOR}, but this"
    echo "        stack targets CUDA 12.6 (cu126_torch260). Use a CUDA 12.x pod template."
    exit 1
  fi
fi

# 1. Cosmos-Predict2 repo (provides the examples.video2world_gr00t script
#    and the sample GR1 anchor images under assets/sample_gr00t_dreams_gr1/).
if [ ! -d "$COSMOS_DIR" ]; then
  git clone https://github.com/nvidia-cosmos/cosmos-predict2.git "$COSMOS_DIR"
fi
cd "$COSMOS_DIR"

# 2. Environment, per the repo's install guide (pip extra pinned to the CUDA
#    on the pod; cu126 is what NVIDIA documents — adjust if nvidia-smi says
#    a different major version).
uv venv --python 3.10 --allow-existing
# shellcheck disable=SC1091
source .venv/bin/activate
uv pip install -U "cosmos-predict2[cu126]" \
  --extra-index-url https://nvidia-cosmos.github.io/cosmos-dependencies/cu126_torch260/simple
# The checkpoint download scripts enable HF's accelerated transfer backend,
# which fails without this package:
uv pip install hf_transfer
# The examples.* inference scripts import megatron.core (parallel state even
# on a single GPU), which the [cu126] extra does not pull in:
uv pip install megatron-core
# Further imports of the examples.* scripts observed missing on a bare pod
# (harmless if the extra already provided them):
uv pip install tqdm omegaconf einops pynvml loguru fvcore hydra-core
# transformer-engine: PIN the version. Unpinned, pip prefers the newest
# 2.x from PyPI, whose reorganized attention API breaks cosmos-predict2's
# imports (apply_rotary_pos_emb moved). The known-good install on the
# working pod is 1.13.0+cu126.torch260 from NVIDIA's cosmos index. If it
# still builds from source on your CUDA/torch combination, nccl.h comes
# from apt (libnccl-dev + libnccl2) and the build needs
# --no-build-isolation; budget ~30 min then.
apt-get update && apt-get install -y libnccl-dev libnccl2 || \
  echo "[setup] WARN: could not apt-install libnccl-dev; a transformer-engine source build may fail on nccl.h"
uv pip install "transformer-engine[pytorch]==1.13.0" --no-build-isolation \
  --extra-index-url https://nvidia-cosmos.github.io/cosmos-dependencies/cu126_torch260/simple

# 2b. Preflight: verify the environment BEFORE the ~50 GB download. All
#     imports below are what examples.video2world_gr00t needs at startup.
python - <<'EOF'
import importlib
for m in ("cosmos_predict2", "transformer_engine.pytorch", "megatron.core",
          "omegaconf", "einops", "hydra", "loguru", "fvcore", "tqdm", "pynvml"):
    importlib.import_module(m)
print("[setup] preflight imports OK")
EOF

# 2c. Snapshot the resolved environment beside this script, so a working
#     set can be committed as a lockfile and replayed on the next pod.
#     (uv venvs ship without pip, so this must be uv's own freeze.)
uv pip freeze > "$SCRIPT_DIR/groot-env.lock" || true
echo "[setup] environment snapshot: scripts/groot_smoketest/groot-env.lock"

# 3. Checkpoints.
#    Base Video2World weights (tokenizer/text encoder assets ride along):
python -m scripts.download_checkpoints --model_types video2world --model_sizes 14B
#    GR00T-Dreams-GR1 post-trained DiT, at the path the inference script
#    expects (checkpoints/nvidia/<name>/model-480p-16fps.pt):
huggingface-cli download "$GR00T_CKPT" \
  --local-dir "checkpoints/$GR00T_CKPT"

echo "[setup] done. Next:"
echo "  python ../scripts/groot_smoketest/run_smoketest.py --cosmos-dir ."
