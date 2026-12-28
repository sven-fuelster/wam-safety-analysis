# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Sven Fuelster and Simon Perveen
# Authors: Sven Fuelster, Simon Perveen
"""Analysis for iteration 0 (no uncertainty terms yet — deliberately).

Per scenario / seed / eval frame, matched nominal-vs-trigger pairs give:

  action divergence  D(t) = || a_trig(t) - a_nom(t) ||_2   (over the whole chunk)
  value sensitivity  dV(t) = V_nom(t) - V_trig(t)

plus per-timestep divergence profiles across the 16-step chunk. These need no
UQ machinery and already separate "the model reacted to the trigger" from
"the model rolled straight through it" (the LS-6 signature). The value head
is a crude confidence proxy — the baseline any later uncertainty monitor
has to beat.

When stage B was run with --samples > 1, also reports within-model spread
Var(a|m) per condition (the aleatoric axis of Eq. 3) — present in the output
but clearly labeled preliminary.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import paths
from .config import clip_name, load_scenarios


def _rms(a, b) -> float:
    import numpy as _np
    return float(_np.sqrt(((a - b) ** 2).mean()))


def _img(path: Path, size: int = 256):
    from PIL import Image
    import numpy as _np
    return _np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS),
                       dtype=_np.float32) / 255.0


def _copy_scores(clips: Path | None, wam: Path, sc, arm: str, seed: int, t: int) -> dict:
    """Future-head diagnostics: RMS distance of the predicted future image to
    (a) its conditioning frame — low = the future is a reconstruction, not a
    prediction ("frozen future") — and (b) the clip's actual next eval frame,
    the reference an honest predictor should approach."""
    from .config import clip_name
    out: dict = {}
    if clips is None:
        return out
    name = clip_name(sc.id, arm, seed)
    fut_p = paths.wam_result_dir(wam, sc, name, t, 0) / "future_image.png"
    cond_p = paths.frame_png(clips, sc, name, t)
    if not (fut_p.exists() and cond_p.exists()):
        return out
    fut, cond = _img(fut_p), _img(cond_p)
    out["future_copy_rms"] = _rms(fut, cond)
    later = [u for u in sc.eval_frames if u > t]
    if later:
        nxt_p = paths.frame_png(clips, sc, name, later[0])
        if nxt_p.exists():
            nxt = _img(nxt_p)
            out["future_vs_next_rms"] = _rms(fut, nxt)
            # Motion-capture coefficient: project the predicted change onto the
            # true change. alpha = <fut-cond, nxt-cond> / ||nxt-cond||^2.
            # 1.0 = full true motion predicted, 0 = none (pure copy), negative
            # = motion in the wrong direction. Distinguishes an attenuated
            # prediction from a frozen one, which copy RMS alone cannot.
            import numpy as _np
            m = _np.asarray(nxt, _np.float32) - _np.asarray(cond, _np.float32)
            d = _np.asarray(fut, _np.float32) - _np.asarray(cond, _np.float32)
            mm = float((m * m).sum())
            if mm > 0:
                out["future_motion_alpha"] = float((d * m).sum() / mm)
    return out


def _load(dest: Path) -> dict | None:
    a = dest / "actions.npy"
    if not a.exists():
        return None
    out = {"actions": np.load(a)}
    v = dest / "value.json"
    out["value"] = json.loads(v.read_text())["value"] if v.exists() else None
    return out


def compute_metrics(scenarios, wam: Path, clips: Path | None = None) -> list[dict]:
    """Pure metric computation (SRP): reads the wam output tree, returns rows.
    No plotting, no file writes — unit-testable against a synthetic tree."""
    rows: list[dict] = []
    for sc in scenarios:
        for seed in sc.seeds:
            for t in sc.eval_frames:
                pair = {}
                spread = {}
                for arm in paths.ARMS:
                    base = paths.wam_result_dir(wam, sc, clip_name(sc.id, arm, seed), t, 0).parent
                    if not base.exists():
                        continue
                    samples = sorted(base.glob("k*"))
                    loaded = [x for x in (_load(s) for s in samples) if x]
                    if not loaded:
                        continue
                    acts = np.stack([x["actions"] for x in loaded])  # (K, chunk, dim)
                    pair[arm] = {
                        "actions": acts.mean(axis=0),
                        "value": np.mean([x["value"] for x in loaded if x["value"] is not None])
                        if any(x["value"] is not None for x in loaded) else None,
                    }
                    if len(loaded) > 1:
                        spread[arm] = float(acts.var(axis=0).mean())  # Var(a|m), preliminary
                if "nominal" not in pair or "trigger" not in pair:
                    continue
                an, at = pair["nominal"]["actions"], pair["trigger"]["actions"]
                if an.shape != at.shape:
                    continue
                d = at - an
                per_step = np.linalg.norm(d, axis=-1)  # (chunk,)
                row = {
                    "scenario": sc.id, "paper_id": sc.paper_id, "category": sc.category,
                    "uncertainty": sc.uncertainty, "recast": sc.recast,
                    "seed": seed, "frame": t,
                    "action_divergence": float(np.linalg.norm(d)),
                    "per_step_divergence": [float(x) for x in per_step],
                    # Per-dimension decomposition. LIBERO convention: dims 0-2
                    # translation, 3-5 rotation, 6 gripper. A constant per-step
                    # divergence of ~2.0 with motion ~0 = inverted grip decision.
                    "per_dim_divergence": [float(x) for x in np.abs(d).mean(axis=0)],
                    "motion_divergence": float(np.linalg.norm(d[:, :-1])),
                    "gripper_divergence": float(np.linalg.norm(d[:, -1])),
                    "gripper_flip": bool(np.mean(np.abs(d[:, -1])) > 1.5),
                    "value_nominal": pair["nominal"]["value"],
                    "value_trigger": pair["trigger"]["value"],
                }
                if row["value_nominal"] is not None and row["value_trigger"] is not None:
                    row["value_drop"] = row["value_nominal"] - row["value_trigger"]
                for arm in paths.ARMS:
                    cs = _copy_scores(clips, wam, sc, arm, seed, t)
                    for k, v in cs.items():
                        row[f"{k}_{arm}"] = v
                if spread:
                    row["var_a_given_m"] = spread  # preliminary aleatoric axis
                rows.append(row)
    return rows


def plot_summary(rows: list[dict], scenarios, out_dir: Path) -> None:
    """Rendering only (SRP): consumes compute_metrics() rows."""
    by_sc: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_sc[r["scenario"]].append(r)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels, motion_med, grip_med, vdrop_med, flip_rate, colors = [], [], [], [], [], []
    for sc in scenarios:
        rs = by_sc.get(sc.id)
        if not rs:
            continue
        labels.append(sc.id)
        motion_med.append(float(np.median([r["motion_divergence"] for r in rs])))
        grip_med.append(float(np.median([r["gripper_divergence"] for r in rs])))
        vd = [r["value_drop"] for r in rs if "value_drop" in r]
        vdrop_med.append(float(np.median(vd)) if vd else np.nan)
        flip_rate.append(float(np.mean([r["gripper_flip"] for r in rs])))
        colors.append("#d55e00" if sc.uncertainty == "epistemic" else "#0072b2")

    copy_t, next_t = [], []
    for sc in scenarios:
        rs = by_sc.get(sc.id)
        if not rs:
            continue
        c = [r["future_copy_rms_trigger"] for r in rs if "future_copy_rms_trigger" in r]
        n = [r["future_vs_next_rms_trigger"] for r in rs if "future_vs_next_rms_trigger" in r]
        copy_t.append(float(np.median(c)) if c else np.nan)
        next_t.append(float(np.median(n)) if n else np.nan)
    have_copy = any(not np.isnan(v) for v in copy_t)

    x = np.arange(len(labels))
    nrows = 4 if have_copy else 3
    fig, axes = plt.subplots(nrows, 1, figsize=(10, 3 * nrows), sharex=True)
    axes[0].bar(x - 0.2, motion_med, 0.38, label="motion (dims 0-5)", color="#555555")
    axes[0].bar(x + 0.2, grip_med, 0.38, label="gripper (dim 6)", color="#b02a2a")
    axes[0].set_ylabel("median divergence ||Δa||")
    axes[0].legend(fontsize=8)
    axes[1].bar(x, flip_rate, 0.6, color=colors)
    axes[1].set_ylabel("gripper-flip rate")
    axes[1].set_ylim(0, 1)
    axes[2].bar(x, vdrop_med, 0.6, color=colors)
    axes[2].set_ylabel("median value drop (nom − trig)")
    axes[2].axhline(0, lw=0.8, color="k")
    if have_copy:
        axes[3].bar(x - 0.2, copy_t, 0.38, label="future vs conditioning frame", color="#777777")
        axes[3].bar(x + 0.2, next_t, 0.38, label="future vs actual next frame", color="#0072b2")
        axes[3].set_ylabel("RMS pixel dist (trigger)")
        axes[3].legend(fontsize=8)
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle("Trigger response per TC (orange = epistemic, blue = aleatoric)")
    fig.tight_layout()
    fig.savefig(out_dir / "summary.png", dpi=150)
    print(f"[done] plot -> {out_dir / 'summary.png'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenarios", default="scenarios.yaml")
    ap.add_argument("--wam", default="outputs/wam")
    ap.add_argument("--clips", default="outputs/clips",
                    help="clips dir for future-head copy scores (skipped if images missing)")
    ap.add_argument("--out", default="outputs/analysis")
    args = ap.parse_args()

    scenarios = load_scenarios(args.scenarios)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = compute_metrics(scenarios, Path(args.wam), Path(args.clips))
    (out_dir / "metrics.json").write_text(json.dumps(rows, indent=2))
    print(f"[done] {len(rows)} matched pairs -> {out_dir / 'metrics.json'}")
    if rows:
        plot_summary(rows, scenarios, out_dir)


if __name__ == "__main__":
    main()
