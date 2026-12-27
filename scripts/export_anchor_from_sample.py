# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Sven Fuelster and Simon Perveen
# Authors: Sven Fuelster, Simon Perveen
"""Export anchor frames from Cosmos Policy's own LIBERO sample observation.

Why: the nominal arm of every pair should be as close to the WAM's training
domain as a generated clip can get. The cleanest source of in-domain imagery
is the sample observation pickle that cosmos-policy's Quick Start loads
(or any LIBERO episode render you have).

Run INSIDE the cosmos-policy container:

  uv run --extra cu128 --group libero --python 3.10 --with pillow \
    python /workspace/wam-tc-probe/scripts/export_anchor_from_sample.py \
      --pickle <path-to-quickstart-sample.pkl> \
      --out    /workspace/wam-tc-probe/anchors/default.png

Then (host) upscale/copy as needed: every scenario uses anchors/<TC-id>.png,
falling back to anchors/default.png. For TC-specific anchors you can simply
copy default.png — the trigger content is injected by the video model.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pickle", required=True, help="Quick Start sample observation .pkl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--key", default="primary_image")
    ap.add_argument("--flip", action="store_true",
                    help="flip vertically on export (only if your sample renders upside-down; "
                         "the shipped sample pickle stores upright images - verified 2026-12-21)")
    args = ap.parse_args()

    from PIL import Image

    with open(args.pickle, "rb") as f:
        obs = pickle.load(f)
    arr = np.asarray(obs[args.key] if isinstance(obs, dict) else obs)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255 if arr.max() <= 1.5 else arr, 0, 255).astype(np.uint8)
    if args.flip:
        arr = np.flipud(arr.squeeze())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.squeeze()).save(out)
    print(f"[done] {out} ({arr.shape})")


if __name__ == "__main__":
    main()
