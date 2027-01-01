#!/usr/bin/env python3
"""Print the fourier_gr1_arms_only modality layout and write state_dims.json.

Run once in the Isaac-GR00T environment before stage B. It needs no GPU
and no checkpoint: it only reads the data config, prints the state and
action keys with their dimensions, and writes state_dims.json beside
this script, which run_stage_b.py requires. If key names or shapes
differ from what the adapter expects, this is where it shows up first.
"""

from __future__ import annotations

import json
from pathlib import Path

from gr00t.experiment.data_config import DATA_CONFIG_MAP  # VERIFY: n1d5 branch

cfg = DATA_CONFIG_MAP["fourier_gr1_arms_only"]
mc = cfg.modality_config()

print("state keys: ", list(mc["state"].modality_keys))
print("action keys:", list(mc["action"].modality_keys))
print("video keys: ", list(mc["video"].modality_keys))
print("language:   ", list(mc["language"].modality_keys))

# State dims per key. The modality config does not expose them (verified
# 2026-12-31: all None), so read them from the GR1 demo dataset's
# modality.json, which ships with the Isaac-GR00T repo and carries exact
# start/end indices per key.
import gr00t  # noqa: E402

repo_root = Path(gr00t.__file__).resolve().parents[1]
modality_json = repo_root / "demo_data" / "robot_sim.PickNPlace" / "meta" / "modality.json"

dims = []
if modality_json.is_file():
    meta = json.loads(modality_json.read_text())
    for key in mc["state"].modality_keys:
        short = key.split(".", 1)[1]  # state.left_arm -> left_arm
        entry = meta.get("state", {}).get(short)
        dims.append(entry["end"] - entry["start"] if entry else None)
    print(f"state dims from {modality_json}:", dims)
else:
    dims = [None] * len(mc["state"].modality_keys)
    print(f"[warn] {modality_json} not found - fill state_dims.json by hand.")

print("state dims per key:", dims)
out = Path(__file__).parent / "state_dims.json"
out.write_text(json.dumps(dims) + "\n")
print(f"wrote {out}" + (" - EDIT BY HAND, entries are null." if None in dims else " - ready for run_stage_b.py."))
