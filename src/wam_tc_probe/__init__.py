# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Sven Fuelster and Simon Perveen
# Authors: Sven Fuelster, Simon Perveen
"""wam-tc-probe: triggering-condition probe for pretrained World Action Models.

Pipeline (sequential stages, never co-resident on the GPU):
  Stage A  (host, uv env):      scenarios.yaml -> paired clips via Wan 2.2 TI2V-5B
  Stage B  (cosmos-policy ctr): clips -> predicted futures, action chunks, values
  Analysis (host, uv env):      action divergence, value sensitivity, HTML review
"""

__version__ = "0.1.0"
