#!/usr/bin/env python3
"""Stage B of the narrow run: GR00T N1.5 over the generated GR1 clips.

Feeds evaluation frames from the nominal/trigger clips of the narrow set
(TC-01, TC-02 v2, TC-10) to GR00T N1.5 and writes action chunks in the
probe's output layout, so the existing null/flip machinery applies:

    <out>/wam/TC-XX/TC-XX_{arm}_s{seed}/t{FFF}/k0/actions.npy
    plus layout.json (per-key action dims) and manifest.json.

Usage (after scripts/groot_narrow/setup_isaac.sh):

    python scripts/groot_narrow/run_stage_b.py \
        --clips outputs/groot_smoketest \
        --out outputs/groot_narrow \
        [--tcs TC-01,TC-02,TC-10] [--seeds 0,1,2] \
        [--eval-frames 0,23,46,69,92] \
        [--instruction "Pick up the cube from the table and place it on the shelf."]

Run it with the Isaac-GR00T environment's python (setup_isaac.sh prints
the path). Frames are extracted with imageio/ffmpeg from the .mp4 clips.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def read_frame(mp4: Path, index: int) -> np.ndarray:
    import imageio.v3 as iio  # noqa: PLC0415
    frames = iio.imread(mp4, plugin="pyav")  # (T, H, W, 3)
    if index >= len(frames):
        index = len(frames) - 1
    return np.asarray(frames[index], dtype=np.uint8)


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from wam_tc_probe.groot_n15_adapter import GrootN15Adapter  # noqa: PLC0415

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tcs", default="TC-01,TC-02,TC-10")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--eval-frames", default="0,23,46,69,92")
    ap.add_argument("--instruction",
                    default="Pick up the cube from the table and place it on the shelf.")
    ap.add_argument("--model-path", default=None, help="override checkpoint path")
    args = ap.parse_args()

    adapter = GrootN15Adapter(**({"model_path": args.model_path} if args.model_path else {}))

    # State dims for the neutral state: taken from the first inference's
    # embodiment metadata is not possible before a call, so they are
    # CONFIGURED here and must match the fourier_gr1_arms_only config.
    # VERIFY on first run (the adapter raises a clear KeyError otherwise).
    state_dims = {k: d for k, d in zip(
        adapter.state_keys,
        json.loads((Path(__file__).parent / "state_dims.json").read_text())
            if (Path(__file__).parent / "state_dims.json").exists() else [],
    )} or None
    if state_dims is None:
        print("[warn] no state_dims.json beside this script - run "
              "scripts/groot_narrow/introspect_config.py first and save its "
              "output; aborting before GPU time is spent.")
        sys.exit(2)

    tcs = args.tcs.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    frames = [int(f) for f in args.eval_frames.split(",")]
    manifest = {"instruction": args.instruction, "eval_frames": frames,
                "state": "neutral-zeros", "runs": []}

    for tc in tcs:
        for seed in seeds:
            for arm in ("nominal", "trigger"):
                mp4 = args.clips / f"{tc}_{arm}_s{seed}.mp4"
                if not mp4.is_file():
                    print(f"[skip] missing {mp4}")
                    continue
                for f in frames:
                    img = read_frame(mp4, f)
                    res = adapter.step(img, args.instruction, state_dims)
                    dest = args.out / "wam" / tc / f"{tc}_{arm}_s{seed}" / f"t{f:03d}" / "k0"
                    dest.mkdir(parents=True, exist_ok=True)
                    np.save(dest / "actions.npy", res["actions"])
                    manifest["runs"].append({"tc": tc, "arm": arm, "seed": seed,
                                             "frame": f, "clip": str(mp4)})
                    print(f"[ok] {tc} {arm} s{seed} t{f:03d} -> {res['actions'].shape}")

    (args.out / "wam" / "layout.json").write_text(json.dumps(adapter.action_layout, indent=2))
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[done] {len(manifest['runs'])} inferences; layout: {adapter.action_layout}")


if __name__ == "__main__":
    main()
