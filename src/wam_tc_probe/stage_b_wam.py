# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Sven Fuelster and Simon Perveen
# Authors: Sven Fuelster, Simon Perveen
"""Stage B: open-loop WAM inference on the generated clips.

Architecture (DIP): the probe loop `run_probe()` is model-agnostic and talks
to a `WamAdapter`; `CosmosPolicyAdapter` is the one concrete adapter today.
To probe another WAM (e.g. a humanoid model on bigger hardware), implement a
second adapter with the same two methods and pass it to `run_probe()` —
scenarios, outputs, metrics and review sheets stay unchanged.

For every clip and every eval frame t it records what the paper's protocol
(Section VI-F) needs a reviewer to see: the action chunk, the decoded
predicted future, and the value estimate. With --samples N > 1 it repeats
the diffusion sampling N times per frame (different torch seeds): the
Var(a|m) axis of Eq. (3) for the aleatoric iteration later.

Runs inside the cosmos-policy environment (container or native); see
scripts/run_stage_b.sh and scripts/run_stage_b_native.sh.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import traceback
from pathlib import Path
from typing import Protocol

import numpy as np

# Make sibling modules importable without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wam_tc_probe import paths  # noqa: E402
from wam_tc_probe.config import load_scenarios  # noqa: E402


class WamAdapter(Protocol):
    """What the probe loop needs from a World Action Model (ISP: no more)."""

    def neutral_proprio(self) -> np.ndarray:
        """A neutral robot-state vector for stimuli that carry none."""
        ...

    def step(self, primary_image: np.ndarray, wrist_image: np.ndarray,
             proprio: np.ndarray | None, instruction: str, seed: int) -> dict:
        """One open-loop inference. Returns a dict with at least 'actions';
        optionally 'future_image_predictions' (dict of images) and
        'value_prediction'."""
        ...


# --------------------------------------------------------------------------- #
# Cosmos Policy adapter.                                                       #
# The config kwargs, helper lookups and get_action call below were verified    #
# against the cosmos-policy README Quick Start and live runs (2026-12-24..27)  #
# — change them only against the repo's own Quick Start.                       #
# --------------------------------------------------------------------------- #
CONFIG_MODULE = "cosmos_policy.experiments.robot.libero.run_libero_eval"
CANDIDATE_MODULES = [
    "cosmos_policy.experiments.robot.cosmos_utils",   # verified home of the helpers
    CONFIG_MODULE,
]


def _find(name: str):
    for mod_name in CANDIDATE_MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if hasattr(mod, name):
            return getattr(mod, name)
    raise ImportError(
        f"Could not locate `{name}` in {CANDIDATE_MODULES}. "
        "Open cosmos-policy's README Quick Start, find the module that defines it, "
        "and add that module path to CANDIDATE_MODULES."
    )


class CosmosPolicyAdapter:
    """Cosmos Policy (LIBERO checkpoint) behind the WamAdapter protocol."""

    def __init__(self, ckpt: str, use_wrist: bool, use_proprio: bool,
                 denoise_steps: int, flip_images: bool,
                 future_denoise_steps: int = 1):
        cfg_mod = importlib.import_module(CONFIG_MODULE)
        PolicyEvalConfig = cfg_mod.PolicyEvalConfig

        # Full kwarg set per the README Quick Start. The stats/T5 paths are HF
        # references under the checkpoint repo (resolved by cosmos' resolve_path).
        self.cfg = PolicyEvalConfig(
            config="cosmos_predict2_2b_480p_libero__inference_only",
            config_file="cosmos_policy/config/config.py",
            ckpt_path=ckpt,
            dataset_stats_path=f"{ckpt}/libero_dataset_statistics.json",
            t5_text_embeddings_path=f"{ckpt}/libero_t5_embeddings.pkl",
            use_wrist_image=use_wrist,
            use_proprio=use_proprio,
            chunk_size=16,
            num_open_loop_steps=16,
            normalize_proprio=True,
            unnormalize_actions=True,
            trained_with_image_aug=True,
            use_jpeg_compression=True,
            num_denoising_steps_action=denoise_steps,
            num_denoising_steps_future_state=future_denoise_steps,
            num_denoising_steps_value=1,
            # Quick Start sets True because raw LIBERO renders are upside-down;
            # our clips are generated upright -> default False (CLI flag).
            flip_images=flip_images,
        )
        self.denoise_steps = denoise_steps  # Quick Start: 5 action denoising steps
        load_dataset_stats = _find("load_dataset_stats")
        init_t5 = _find("init_t5_text_embeddings_cache")
        get_model = _find("get_model")
        self._get_action = _find("get_action")

        self.dataset_stats = load_dataset_stats(self.cfg.dataset_stats_path)
        init_t5(self.cfg.t5_text_embeddings_path)
        res = get_model(self.cfg)   # Quick Start: returns (model, cosmos_config)
        self.model, self.cosmos_config = res if isinstance(res, tuple) else (res, None)

    def neutral_proprio(self) -> np.ndarray:
        """Synthesized 'home pose': the dataset-stats mean. Generated clips have
        no real proprioception — a stimulus limitation to state in the paper."""
        stats = self.dataset_stats
        # Verified schema (2026-12-24): flat keys, e.g. 'proprio_mean', 'actions_std'.
        try:
            return np.asarray(stats["proprio_mean"], dtype=np.float32)
        except (KeyError, TypeError):
            pass
        for key in ("proprio", "proprios", "state"):  # nested-schema fallback
            try:
                entry = stats[key]
                mean = entry["mean"] if isinstance(entry, dict) else getattr(entry, "mean")
                return np.asarray(mean, dtype=np.float32)
            except (KeyError, TypeError, AttributeError):
                continue
        raise KeyError(
            f"Could not find a proprio mean in dataset_stats (keys: {list(stats) if hasattr(stats, '__iter__') else '?'}). "
            "Inspect the stats object and adjust neutral_proprio(), or run with --no-proprio."
        )

    def step(self, primary_image: np.ndarray, wrist_image: np.ndarray,
             proprio: np.ndarray | None, instruction: str, seed: int) -> dict:
        import torch
        torch.manual_seed(seed)
        # cosmos' get_action indexes obs["wrist_image"] unconditionally, so a
        # wrist view is mandatory (verified 2026-12-24).
        obs = {"primary_image": primary_image, "wrist_image": wrist_image}
        if proprio is not None:
            obs["proprio"] = proprio
        # Argument order per the README Quick Start: cfg, model, dataset_stats,
        # observation, task description, action denoising steps, parallel flag.
        out = self._get_action(
            self.cfg, self.model, self.dataset_stats, obs, instruction,
            self.denoise_steps,
            generate_future_state_and_value_in_parallel=True,
        )
        return out if isinstance(out, dict) else {"actions": out}


# --------------------------------------------------------------------------- #
# IO helpers                                                                   #
# --------------------------------------------------------------------------- #

def _load_frame(path: Path, size: int) -> np.ndarray:
    from PIL import Image
    img = Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def _to_png(arr, path: Path) -> None:
    from PIL import Image
    a = np.asarray(arr)
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 1) if a.max() <= 1.5 else np.clip(a / 255.0, 0, 1)
        a = (a * 255).astype(np.uint8)
    Image.fromarray(a.squeeze()).save(path)


def _save_outputs(out: dict, dest: Path) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    rec: dict = {}
    actions = np.asarray(out["actions"])
    np.save(dest / "actions.npy", actions)
    rec["actions_shape"] = list(actions.shape)

    fut = out.get("future_image_predictions") or {}
    for key in ("future_image", "future_wrist_image"):
        if key in fut and fut[key] is not None:
            _to_png(fut[key], dest / f"{key}.png")
            rec[key] = f"{key}.png"

    if "value_prediction" in out and out["value_prediction"] is not None:
        val = float(np.asarray(out["value_prediction"]).squeeze())
        rec["value"] = val
        (dest / "value.json").write_text(json.dumps({"value": val}))
    return rec


# --------------------------------------------------------------------------- #
# Model-agnostic probe loop                                                    #
# --------------------------------------------------------------------------- #

def run_probe(adapter: WamAdapter, scenarios, clips_root: Path, wam_root: Path,
              image_size: int, samples: int, wrist_mode: str,
              use_proprio: bool, only: set[str] | None) -> None:
    proprio = adapter.neutral_proprio() if use_proprio else None
    manifest: list[dict] = []
    counts = {"ok": 0, "cached": 0, "warn": 0, "fail": 0}

    for sc, seed, arm, name in paths.iter_runs(scenarios, only):
        fdir = paths.frames_dir(clips_root, sc, name)
        if not fdir.exists():
            print(f"[warn] missing frames dir {fdir}, skipping", file=sys.stderr)
            counts["warn"] += 1
            continue
        for t in sc.eval_frames:
            fpath = paths.frame_png(clips_root, sc, name, t)
            if not fpath.exists():
                print(f"[warn] missing {fpath}", file=sys.stderr)
                counts["warn"] += 1
                continue
            primary = _load_frame(fpath, image_size)
            wrist = primary.copy() if wrist_mode == "copy" else np.zeros_like(primary)

            for k in range(samples):
                dest = paths.wam_result_dir(wam_root, sc, name, t, k)
                meta = {"scenario": sc.id, "arm": arm, "seed": seed,
                        "frame": t, "sample": k, "instruction": sc.instruction,
                        "uncertainty": sc.uncertainty, "category": sc.category}
                if (dest / "actions.npy").exists():
                    # Result from an earlier run: keep it in the manifest.
                    vj = dest / "value.json"
                    rec = {**meta, "cached": True}
                    if vj.exists():
                        rec["value"] = json.loads(vj.read_text())["value"]
                    manifest.append(rec)
                    counts["cached"] += 1
                    continue
                try:
                    out = adapter.step(primary, wrist, proprio, sc.instruction,
                                       seed=1000 * seed + k)
                    if isinstance(out, dict) and "actions" not in out:
                        raise KeyError(
                            f"adapter returned keys {sorted(out)} — no 'actions'; "
                            "adjust the adapter/_save_outputs to this schema")
                    rec = _save_outputs(out, dest)
                except Exception:
                    print(f"[fail] {name} t={t} k={k}:", file=sys.stderr)
                    traceback.print_exc()
                    counts["fail"] += 1
                    continue
                rec.update(meta)
                manifest.append(rec)
                counts["ok"] += 1
                print(f"[ok  ] {name} t={t:03d} k={k} value={rec.get('value', 'n/a')}")

    wam_root.mkdir(parents=True, exist_ok=True)
    (wam_root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[done] manifest: {len(manifest)} entries "
          f"(ok={counts['ok']} cached={counts['cached']}) | "
          f"warn={counts['warn']} fail={counts['fail']} -> {wam_root}/manifest.json")
    if not manifest:
        print("[done] manifest is EMPTY: check the [warn]/[fail] lines above — "
              "typically clips missing at --clips, or every inference failing",
              file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenarios", default="scenarios.yaml")
    ap.add_argument("--clips", default="outputs/clips")
    ap.add_argument("--out", default="outputs/wam")
    ap.add_argument("--ckpt", default="nvidia/Cosmos-Policy-LIBERO-Predict2-2B")
    ap.add_argument("--image-size", type=int, default=256,
                    help="side length fed to the model (LIBERO convention)")
    ap.add_argument("--samples", type=int, default=1,
                    help=">1 repeats diffusion sampling per frame (aleatoric axis, later iteration)")
    ap.add_argument("--wrist-mode", choices=["copy", "black"], default="copy",
                    help="wrist view for generated clips (the model requires one): "
                         "reuse the primary frame, or a black frame")
    ap.add_argument("--no-proprio", action="store_true")
    ap.add_argument("--denoise-steps", type=int, default=5,
                    help="action denoising steps (Quick Start default: 5)")
    ap.add_argument("--future-denoise-steps", type=int, default=1,
                    help="denoising steps for the predicted future image "
                         "(Quick Start default: 1). Raise to ablate whether the "
                         "copy-like future is an undersampled decode.")
    ap.add_argument("--flip-images", action="store_true",
                    help="set if your anchors/frames follow LIBERO HDF5 orientation")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    scenarios = load_scenarios(args.scenarios)
    adapter = CosmosPolicyAdapter(args.ckpt,
                                  use_wrist=True,  # observation contract requires one
                                  use_proprio=not args.no_proprio,
                                  denoise_steps=args.denoise_steps,
                                  flip_images=args.flip_images,
                                  future_denoise_steps=args.future_denoise_steps)
    run_probe(adapter, scenarios, Path(args.clips), Path(args.out),
              image_size=args.image_size, samples=args.samples,
              wrist_mode=args.wrist_mode, use_proprio=not args.no_proprio,
              only=set(args.only) if args.only else None)


if __name__ == "__main__":
    main()
