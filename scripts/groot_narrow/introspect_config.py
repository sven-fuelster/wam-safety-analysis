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

# State dims per key: read from the config where it carries them; the
# attribute names below are the n1d5 conventions - adjust here if the
# branch differs, this file is the single place that knows them.
dims = []
for key in mc["state"].modality_keys:
    # VERIFY: some configs expose per-key dims via the transform's
    # normalization metadata rather than the modality config itself.
    d = getattr(mc["state"], "dims", {}).get(key) if hasattr(mc["state"], "dims") else None
    dims.append(d)
print("state dims per key (None = not exposed here, fill by hand from "
      "the embodiment metadata):", dims)

out = Path(__file__).parent / "state_dims.json"
out.write_text(json.dumps(dims) + "\n")
print(f"wrote {out} - edit by hand if any entry is null.")
