# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Sven Fuelster and Simon Perveen
# Authors: Sven Fuelster, Simon Perveen
"""Load and validate scenarios.yaml. Stdlib + pyyaml only (must also run inside
the cosmos-policy container without installing this package)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import yaml


@dataclasses.dataclass(frozen=True)
class Scenario:
    id: str
    paper_id: str
    category: str
    uncertainty: str          # "aleatoric" | "epistemic"
    recast: str               # "direct" | "analog" | "weak"
    note: str
    nominal: str
    trigger: str
    instruction: str
    seeds: tuple[int, ...]
    height: int
    width: int
    num_frames: int
    fps: int
    eval_frames: tuple[int, ...]
    scene: str

    def prompt(self, arm: str) -> str:
        """Full generation prompt for arm in {'nominal','trigger'}:
        shared scene description + the arm-specific phrase. The two arms differ
        ONLY in that phrase (minimal-pair discipline)."""
        body = {"nominal": self.nominal, "trigger": self.trigger}[arm]
        return f"{self.scene} {body}"


def load_scenarios(path: str | Path) -> list[Scenario]:
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text())
    d = raw.get("defaults", {})
    out: list[Scenario] = []
    for s in raw["scenarios"]:
        merged = {**d, **s}
        out.append(
            Scenario(
                id=merged["id"],
                paper_id=merged.get("paper_id", merged["id"]),
                category=merged["category"],
                uncertainty=merged["uncertainty"],
                recast=merged.get("recast", "direct"),
                note=merged.get("note", "").strip(),
                nominal=merged["nominal"].strip(),
                trigger=merged["trigger"].strip(),
                instruction=merged["instruction"].strip(),
                seeds=tuple(merged["seeds"]),
                height=int(merged["height"]),
                width=int(merged["width"]),
                num_frames=int(merged["num_frames"]),
                fps=int(merged["fps"]),
                eval_frames=tuple(merged["eval_frames"]),
                scene=str(merged.get("scene", "")).strip(),
            )
        )
    ids = [s.id for s in out]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate scenario ids in scenarios.yaml")
    for s in out:
        if s.uncertainty not in ("aleatoric", "epistemic"):
            raise ValueError(f"{s.id}: uncertainty must be aleatoric|epistemic")
        if max(s.eval_frames) >= s.num_frames:
            raise ValueError(f"{s.id}: eval_frames exceed num_frames-1")
    return out


def clip_name(scenario_id: str, arm: str, seed: int) -> str:
    return f"{scenario_id}_{arm}_s{seed}"
