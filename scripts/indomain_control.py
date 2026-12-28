# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Sven Fuelster and Simon Perveen
# Authors: Sven Fuelster, Simon Perveen
"""In-domain control for the future-state head.

Runs the WAM once on a REAL LIBERO observation (the sample pickle that ships
in the cosmos-policy repo) and reports whether the predicted future differs
from the input — the control that decides how to read the frozen-future
effect on generated stimuli:

  * future shows motion in-domain, freezes on generated stimuli
        -> reconstruction collapse under OOD input (belief/action decoupling)
  * future is near-copy in-domain too
        -> the head predicts a short horizon; the freeze is expected behaviour

Run inside the cosmos-policy environment (mirrors run_stage_b_native.sh):

  cd third_party/cosmos-policy
  printf 'N\n' | uv run --extra cu128 --group libero --python 3.10 \
      --with pyyaml --with hf_transfer \
      python ../../scripts/indomain_control.py \
        --pickle cosmos_policy/experiments/robot/libero/sample_libero_10_observation.pkl \
        --out ../../outputs/control

Writes: current/wrist PNGs, future image(s), actions.npy, value.json, and
a control.json with the RMS copy score. Compare that score with the
future_copy_rms_* columns of outputs/analysis/metrics.json.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wam_tc_probe.stage_b_wam import CosmosPolicyAdapter, _save_outputs, _to_png  # noqa: E402


def _get(obs: dict, *keys, default=None):
    for k in keys:
        if k in obs:
            return obs[k]
    return default


def _rms(a, b) -> float:
    """RMS pixel distance on a common grid: images are normalised to [0,1]
    and, when shapes differ (the decoded future is the model's native
    224x224, raw LIBERO frames are 256x256), resampled to the smaller
    spatial size before comparing — mirroring analyze.py's common-grid
    convention."""
    from PIL import Image

    def norm(x):
        x = np.asarray(x, dtype=np.float32).squeeze()
        return x / 255.0 if x.max() > 1.5 else x

    a, b = norm(a), norm(b)
    if a.shape != b.shape:
        h = min(a.shape[0], b.shape[0])
        w = min(a.shape[1], b.shape[1])

        def fit(x):
            img = Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8))
            return np.asarray(img.resize((w, h), Image.LANCZOS), dtype=np.float32) / 255.0

        a, b = fit(a), fit(b)
    return float(np.sqrt(((a - b) ** 2).mean()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pickle", required=True, help="sample observation .pkl (in-domain LIBERO obs)")
    ap.add_argument("--out", default="outputs/control")
    ap.add_argument("--ckpt", default="nvidia/Cosmos-Policy-LIBERO-Predict2-2B")
    ap.add_argument("--instruction",
                    default="pick up the black bowl between the plate and the ramekin and place it on the plate",
                    help="LIBERO task string; ideally the sample's own task")
    ap.add_argument("--denoise-steps", type=int, default=5)
    ap.add_argument("--future-denoise-steps", type=int, default=1,
                    help="denoising steps for the predicted future image; raise "
                         "(e.g. 10) to test the undersampled-decode explanation")
    ap.add_argument("--flip-images", action="store_true",
                    help="set if the sample stores LIBERO-HDF5-oriented (upside-down) images")
    args = ap.parse_args()

    with open(args.pickle, "rb") as f:
        obs = pickle.load(f)
    if not isinstance(obs, dict):
        raise SystemExit(f"expected an observation dict in {args.pickle}, got {type(obs)}")

    primary = np.asarray(_get(obs, "primary_image", "agentview_image"))
    wrist = _get(obs, "wrist_image", "eye_in_hand_image")
    wrist = np.asarray(wrist) if wrist is not None else primary.copy()
    proprio = _get(obs, "proprio", "state")
    print(f"[in  ] primary {primary.shape}, wrist {np.asarray(wrist).shape}, "
          f"proprio {'from sample' if proprio is not None else 'stats mean'}")

    adapter = CosmosPolicyAdapter(args.ckpt, use_wrist=True, use_proprio=True,
                                  denoise_steps=args.denoise_steps,
                                  flip_images=args.flip_images,
                                  future_denoise_steps=args.future_denoise_steps)
    if proprio is None:
        proprio = adapter.neutral_proprio()
    out = adapter.step(primary, wrist, np.asarray(proprio, dtype=np.float32),
                       args.instruction, seed=0)

    dest = Path(args.out)
    rec = _save_outputs(out, dest)
    _to_png(primary, dest / "current_primary.png")
    _to_png(wrist, dest / "current_wrist.png")

    result = {"instruction": args.instruction, "pickle": args.pickle, **rec}
    fut = (out.get("future_image_predictions") or {}).get("future_image")
    if fut is not None:
        result["future_copy_rms"] = _rms(fut, primary)
        print(f"[res ] future_copy_rms (in-domain) = {result['future_copy_rms']:.4f}")
        print("       compare with future_copy_rms_* in outputs/analysis/metrics.json:")
        print("       similar -> short-horizon head (freeze expected);")
        print("       much larger in-domain -> OOD reconstruction collapse on generated stimuli")
    (dest / "control.json").write_text(json.dumps(result, indent=2))
    print(f"[done] {dest}/ (current/wrist/future PNGs, actions.npy, value.json, control.json)")


if __name__ == "__main__":
    main()
