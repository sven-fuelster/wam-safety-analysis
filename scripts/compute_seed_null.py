#!/usr/bin/env python3
"""Seed-null for the TC probe: cross-seed nominal-vs-nominal divergence.

Computes the noise floor against which trigger effects are reported as
exceedance (Section VI-G of the paper). For every triggering condition and
evaluation frame, the nominal action chunks of the three generation seeds
are compared pairwise -- (s0,s1), (s0,s2), (s1,s2) -- with the same metrics
used for the nominal-trigger pairs:

  * motion divergence: Euclidean norm of the chunk difference over
    action dims 0-5 (end-effector translation + rotation)
  * gripper mean absolute difference over dim 6; a *flip* is a mean
    absolute difference > 1.5 on the [-1, 1] action scale

With --metrics, the trigger pairs from an analysis metrics.json are
tabulated against the null: per-(TC, seed) flip counts and the share of
trigger pairs exceeding the null's p95 and maximum.

No GPU required; runs on the archived outputs alone.

Usage:
  python scripts/compute_seed_null.py --wam outputs/wam \
      [--metrics outputs/analysis/metrics.json] [--flip-threshold 1.5]
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

FRAMES = ("t000", "t012", "t024", "t036", "t048")
SEEDS = (0, 1, 2)


def motion_div(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a[:, :6] - b[:, :6]))


def grip_mad(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a[:, 6] - b[:, 6]).mean())


def load_nominal_chunks(wam: Path) -> dict:
    chunks = {}
    for tc_dir in sorted(wam.glob("TC-*")):
        tc = tc_dir.name
        for s in SEEDS:
            for t in FRAMES:
                p = tc_dir / f"{tc}_nominal_s{s}" / t / "k0" / "actions.npy"
                if not p.is_file():
                    continue
                a = np.load(p)
                if a.ndim != 2 or a.shape[1] != 7:
                    raise ValueError(f"unexpected chunk shape {a.shape} at {p}")
                chunks[(tc, s, t)] = a.astype(np.float64)
    return chunks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wam", type=Path, required=True, help="wam output dir (TC-*/...)")
    ap.add_argument("--metrics", type=Path, default=None,
                    help="analysis metrics.json with the nominal-trigger pairs")
    ap.add_argument("--flip-threshold", type=float, default=1.5)
    args = ap.parse_args()

    chunks = load_nominal_chunks(args.wam)
    tcs = sorted({k[0] for k in chunks})
    print(f"[null] loaded {len(chunks)} nominal chunks across {len(tcs)} TCs")

    # TCs that share a nominal prompt share nominal clips and hence chunks;
    # collapse duplicates so the aggregate does not over-weight one scene.
    by_sig: dict = {}
    for tc in tcs:
        sig = tuple(chunks[(tc, s, t)].tobytes() for s in SEEDS for t in FRAMES
                    if (tc, s, t) in chunks)
        by_sig.setdefault(hash(sig), []).append(tc)
    uniq_tcs = sorted(group[0] for group in by_sig.values())
    dup_groups = [g for g in by_sig.values() if len(g) > 1]
    for g in dup_groups:
        print(f"[null] identical nominal chunks: {', '.join(g)} "
              f"(aggregate uses {g[0]} once)")

    null_rows = []
    for tc in tcs:
        for sa, sb in itertools.combinations(SEEDS, 2):
            for t in FRAMES:
                ka, kb = (tc, sa, t), (tc, sb, t)
                if ka not in chunks or kb not in chunks:
                    continue
                a, b = chunks[ka], chunks[kb]
                g = grip_mad(a, b)
                null_rows.append({
                    "tc": tc, "pair": f"s{sa}-s{sb}", "t": t,
                    "motion_div": motion_div(a, b),
                    "grip_mad": g,
                    "flip": g > args.flip_threshold,
                })

    uniq_rows = [r for r in null_rows if r["tc"] in uniq_tcs]
    md = np.array([r["motion_div"] for r in uniq_rows])
    n_flips = sum(r["flip"] for r in uniq_rows)
    print(f"\n== seed-null (deduplicated, n={len(uniq_rows)}"
          f" of {len(null_rows)} raw) ==")
    print(f"motion_div: median {np.median(md):.3f}  p90 {np.percentile(md, 90):.3f}"
          f"  p95 {np.percentile(md, 95):.3f}  max {md.max():.3f}")
    print(f"gripper flips: {n_flips}/{len(uniq_rows)}")
    for r in null_rows:
        if r["flip"]:
            print(f"  null flip: {r['tc']} {r['pair']} {r['t']}  grip_mad {r['grip_mad']:.4f}")

    print("\nper-TC null (motion median / max, flips):")
    for tc in tcs:
        sub = [r for r in null_rows if r["tc"] == tc]
        m = np.array([r["motion_div"] for r in sub])
        f = sum(r["flip"] for r in sub)
        print(f"  {tc}: med {np.median(m):.2f}  max {m.max():.2f}  flips {f}/{len(sub)}")

    if args.metrics is None:
        return

    rows = json.loads(args.metrics.read_text())
    tmd = np.array([r["motion_divergence"] for r in rows])
    p95, mx = np.percentile(md, 95), md.max()
    print(f"\n== trigger pairs vs null (n={len(rows)}) ==")
    print(f"trigger motion median {np.median(tmd):.3f} (null {np.median(md):.3f})")
    print(f"> null p95 ({p95:.2f}): {(tmd > p95).sum()}/{len(rows)}"
          f"  (chance ~{0.05 * len(rows):.1f})")
    print(f"> null max ({mx:.2f}): {(tmd > mx).sum()}/{len(rows)}")

    flips = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("gripper_flip"):
            flips[r["scenario"]][r["seed"]].append(r["frame"])
    print("\nper-(TC, seed) trigger flips:")
    if not flips:
        print("  none")
    for tc in sorted(flips):
        for s, fr in sorted(flips[tc].items()):
            print(f"  {tc} s{s}: {len(fr)} flip(s) at frames {sorted(fr)}")


if __name__ == "__main__":
    main()
