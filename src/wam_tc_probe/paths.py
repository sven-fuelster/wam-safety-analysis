# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Sven Fuelster and Simon Perveen
# Authors: Sven Fuelster, Simon Perveen
"""Single source of truth for the on-disk layout and run enumeration.

Every stage reads and writes the same tree; only this module spells the
paths out (SRP). Stdlib-only: it must import inside the cosmos-policy env.

  <clips>/<TC>/<name>.mp4                clip (name = <TC>_<arm>_s<seed>)
  <clips>/<TC>/<name>.json               generation metadata
  <clips>/<TC>/<name>_frames/f<t>.png    eval frames
  <wam>/<TC>/<name>/t<t>/k<k>/           per-inference outputs
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

from .config import Scenario, clip_name

ARMS = ("nominal", "trigger")


def iter_runs(scenarios: Iterable[Scenario], only: set[str] | None = None
              ) -> Iterator[tuple[Scenario, int, str, str]]:
    """Yield (scenario, seed, arm, clip_name) in canonical order."""
    for sc in scenarios:
        if only and sc.id not in only:
            continue
        for seed in sc.seeds:
            for arm in ARMS:
                yield sc, seed, arm, clip_name(sc.id, arm, seed)


def clip_mp4(clips_root: str | Path, sc: Scenario, name: str) -> Path:
    return Path(clips_root) / sc.id / f"{name}.mp4"


def clip_meta(clips_root: str | Path, sc: Scenario, name: str) -> Path:
    return Path(clips_root) / sc.id / f"{name}.json"


def frames_dir(clips_root: str | Path, sc: Scenario, name: str) -> Path:
    return Path(clips_root) / sc.id / f"{name}_frames"


def frame_png(clips_root: str | Path, sc: Scenario, name: str, t: int) -> Path:
    return frames_dir(clips_root, sc, name) / f"f{t:03d}.png"


def wam_result_dir(wam_root: str | Path, sc: Scenario, name: str, t: int, k: int) -> Path:
    return Path(wam_root) / sc.id / name / f"t{t:03d}" / f"k{k}"
