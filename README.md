# wam-tc-probe

**Triggering-condition probe for pretrained World Action Models.**

Authors: Sven Fuelster, Simon Perveen
License: [PolyForm Noncommercial 1.0.0](LICENSE) — free for research and any
other noncommercial use; commercial use reserved.

## Context

This is the experimental harness for the empirical part (Section VI-F) of the
paper *Failure Modes or Unsafe Control? A Comparative FMEA and STPA-SOTIF
Analysis of World Action Models for Humanoid Robots* (Perveen & Fuelster).
The paper derives, from a paired FMEA and STPA/SOTIF analysis of a
human-robot handover, a catalog of triggering conditions (TCs) under which a
World Action Model (WAM) — a model that consumes observations and an
instruction and produces action chunks — may behave unsafely without any
component failing. The protocol here probes a *pretrained* WAM with
minimal-pair video stimuli, one pair per TC, and packages the model's
reactions for human review.

**Iteration 0 scope (deliberate):** no training, no ensemble → no epistemic
uncertainty estimate; aleatoric estimation deferred. What this iteration
measures instead:

- **Hallucination screening** — does the model's predicted future track the
  triggering condition, or roll straight through it (the paper's LS-6
  signature)?
- **Behavioral divergence** — nominal-vs-trigger action-chunk distance,
  decomposed per action dimension (see Analysis below).
- **Value sensitivity** — whether the model's own value head reacts to the
  trigger; the crude confidence baseline any dedicated uncertainty monitor
  must beat.

The `--samples` axis (repeated diffusion sampling per observation) is already
wired for the later aleatoric iteration (Var(a|m)), unused by default.

## Experimental setup

```
scenarios.yaml ──> Stage A (Wan 2.2 TI2V-5B) ──> paired clips
                                                     │
anchors/default.png (in-domain LIBERO render) ───────┘
                                                     ▼
                   Stage B (Cosmos Policy 2B) ──> action chunks,
                                                  predicted futures,
                                                  value estimates
                                                     ▼
                   analyze + review ──> metrics.json, summary.png,
                                        per-TC HTML contact sheets
```

- **Stimulus generation:** each TC from the paper's Table XII is recast into
  the WAM's training domain (LIBERO tabletop manipulation) and realized as a
  *minimal pair*: nominal and trigger clips share the same anchor frame
  (image-to-video) and the same seed; the prompts differ only in the trigger
  phrase. A behavioral difference is then attributable to the TC.
- **WAM under test:** open-loop inference at 5 fixed frames per clip; per
  frame the model returns a 16-step action chunk, a decoded predicted future
  image, and a value estimate — all three human-reviewable.

### Choice of models

- **WAM: NVIDIA Cosmos Policy (2B), LIBERO checkpoint**
  (`nvidia/Cosmos-Policy-LIBERO-Predict2-2B`). Chosen because it (a) runs on
  a single consumer GPU (documented 6.8 GB for LIBERO inference), (b) emits
  human-reviewable outputs natively — predicted future images and a value
  head, not just actions — and (c) uses few-step diffusion sampling, which
  provides the repeated-sampling handle for the later aleatoric iteration.
  Alternatives considered and rejected for the 8-24 GB envelope: DreamZero
  (14B), FLUX 3 Action (7B, ~14 GB bf16), Cosmos 3 Nano (79 GiB per NVIDIA's
  support matrix).
- **Video generator: Wan 2.2 TI2V-5B** (`Wan-AI/Wan2.2-TI2V-5B-Diffusers`,
  Apache 2.0). Chosen for its unified text+image-to-video interface — the
  image conditioning is what makes shared-anchor minimal pairs possible — and
  for fitting an 8 GB GPU with weight streaming.

### Known stimulus limitations (state these with any results)

1. The video generator renders a generic cobot rather than LIBERO's Franka,
   so even nominal clips are out-of-domain; claims must be phrased as the
   *marginal* effect of the trigger under an already-shifted stimulus, which
   the pairing isolates.
2. Proprioception is synthesized (dataset-stats mean "home pose").
3. The wrist view is a copy of the primary view (`--wrist-mode copy`), since
   the model's observation contract requires one and the generator produces
   one view.
4. The human TCs (TC-1..5) test epistemic novelty of human presence, not
   human-motion prediction. Each scenario carries a `recast` grade
   (`direct`/`analog`/`weak`) recording what survives the domain recast.
5. This is a *manipulator* WAM; no humanoid WAM fits the GPU envelope today.
   Phrase results as "manipulator WAM; humanoid replication pending".

## Prerequisites

- Linux x86-64, NVIDIA GPU, drivers working (`nvidia-smi`); 24 GB VRAM
  recommended (8 GB possible for stage A with `--offload group`; stage B
  proved too tight on 8 GB alongside a desktop)
- `uv`, `git`; Docker + NVIDIA container toolkit **optional** — without
  docker (e.g. inside a cloud pod) everything runs natively
- Disk: ~50 GB free (model downloads, env caches)
- The two models never share the GPU — stages run strictly sequentially

## Quick start (copy-paste, in order)

```bash
# 1. Setup — idempotent; host env, cosmos-policy clone, anchor frame.
#    Uses docker for the cosmos container when available, otherwise runs
#    natively and says so. First run downloads tens of GB.
bash scripts/setup.sh
```

```bash
# 2. Smoke test — one scenario, nominal + trigger, 3 seeds = 6 clips.
#    Default --offload model needs ~12+ GB VRAM; on 8 GB add --offload group.
uv run --extra gen tcprobe-generate --only TC-01
```

```bash
# 3. Stage A, full run — 14 TC x 2 arms x 3 seeds = 84 clips. Resumable.
uv run --extra gen tcprobe-generate
```

```bash
# 4. Stage B — WAM inference at 5 eval frames per clip.
export HF_TOKEN=hf_...        # after accepting the gated-model terms, see below
bash scripts/run_stage_b.sh          # with docker
bash scripts/run_stage_b_native.sh   # without docker (cloud pods)
```

```bash
# 5. Metrics + review sheets, then open in a browser.
uv run tcprobe-analyze
uv run tcprobe-review
xdg-open outputs/review/index.html
```

Useful variations:

```bash
uv run --extra gen tcprobe-generate --offload group      # 8 GB GPUs
uv run --extra gen tcprobe-generate --only TC-01 --t2v   # no anchor conditioning (fallback)
bash scripts/run_stage_b_native.sh --only TC-01          # subset stage B
bash scripts/run_stage_b_native.sh --wrist-mode black    # wrist-view ablation
bash scripts/run_stage_b_native.sh --samples 3           # aleatoric Var(a|m) axis (later)
COSMOS_REPO=/elsewhere/cosmos-policy bash scripts/setup.sh
```

## Analysis outputs

`tcprobe-analyze` writes `outputs/analysis/metrics.json` (one row per matched
nominal/trigger pair per seed per frame) and `summary.png` (three panels:
motion-vs-gripper divergence, gripper-flip rate, value drop; orange =
epistemic TCs, blue = aleatoric). Per row:

- `action_divergence`, `per_step_divergence` — overall chunk distance
- `motion_divergence` (dims 0-5) vs `gripper_divergence` (dim 6), plus
  `per_dim_divergence` — a constant per-step divergence of ~2.0 with motion
  ~0 means the grasp decision inverted while the trajectory stayed put
  (`gripper_flip: true`); a pure flip on a 16x7 chunk gives exactly 8.0
- `value_nominal`, `value_trigger`, `value_drop`

`tcprobe-review` writes one HTML contact sheet per TC: paired input clips,
conditioning frames, decoded predicted futures, end-effector path plots and
values side by side, with the two reviewer questions from the protocol.

## Layout

```
scenarios.yaml                  # the 14 TCs from Table XII, recast to LIBERO
anchors/                        # in-domain anchor frames (written by setup.sh)
third_party/cosmos-policy/      # cloned by setup.sh
src/wam_tc_probe/
  config.py                     # scenario loading, minimal-pair prompts
  stage_a_generate.py           # Wan 2.2 paired clip generation (host env)
  stage_b_wam.py                # Cosmos Policy open-loop inference
  analyze.py                    # divergence/value metrics + summary plot
  review_sheet.py               # per-TC HTML contact sheets
scripts/
  setup.sh                      # one-shot setup (docker optional)
  run_stage_b.sh                # stage B in the cosmos container
  run_stage_b_native.sh         # stage B without docker (cloud pods)
  export_anchor_from_sample.py  # anchor from cosmos' sample observation
outputs/                        # clips/, wam/, analysis/, review/  (gitignored)
```

## Extending the framework

The pipeline has exactly two model seams, both small Protocols:

- **Another WAM** — implement `WamAdapter` (`src/wam_tc_probe/stage_b_wam.py`):
  `neutral_proprio()` and `step(primary_image, wrist_image, proprio,
  instruction, seed) -> {"actions", "future_image_predictions"?,
  "value_prediction"?}`, then pass your adapter to `run_probe()`.
  `CosmosPolicyAdapter` is the reference implementation.
- **Another stimulus generator** — implement `VideoGenerator`
  (`src/wam_tc_probe/stage_a_generate.py`): one method
  `generate(prompt, negative, anchor, seed, height, width, num_frames,
  steps) -> frames`, then pass it to `generate_clips()`. The minimal-pair
  discipline (shared anchor, shared seed, trigger-phrase-only prompt delta)
  lives in the loop, not the generator, so it holds for any model.
  `WanTI2VGenerator` is the reference implementation.

Scenario catalogs are plain YAML (`scenarios.yaml`); a different domain
recast or a different TC table is a new catalog file, no code change. The
on-disk layout is owned by `src/wam_tc_probe/paths.py` alone; metrics and
review sheets work for any adapter that writes through it. Each clip's
metadata records which generator produced it.

## Citing

See [CITATION.cff](CITATION.cff) — cite the software together with the
accompanying paper (Perveen & Fuelster, *Failure Modes or Unsafe Control?*).

## Troubleshooting

- **401 GatedRepoError in stage B**: accept the terms on the
  `nvidia/Cosmos-Predict2-2B-Video2World` model page (and the policy
  checkpoint page if gated), create a Read token at hf.co/settings/tokens,
  then `export HF_TOKEN=hf_...`.
- **CUDA OOM with an apparently free GPU**: leftover processes hold CUDA
  contexts. `nvidia-smi --query-compute-apps=pid,used_memory --format=csv`,
  `kill` (then `kill -9`) the PIDs.
- **`eglQueryString` AttributeError (native stage B)**: the mujoco import
  chain needs a GL platform even though nothing renders.
  `apt-get install -y libegl1 libgl1 libglvnd0 libosmesa6`; if EGL still
  fails, `export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa`.
- **`No module named 'hf_transfer'`**: the environment sets
  `HF_HUB_ENABLE_HF_TRANSFER=1` (cloud templates do); the native wrapper
  passes `--with hf_transfer`, or `export HF_HUB_ENABLE_HF_TRANSFER=0`.
- **`chmod ... Operation not permitted` (even as root)**: the path is on a
  network volume with root squash. Scripts relocate the uv cache
  automatically; for your own shell: `export UV_CACHE_DIR=$HOME/.cache/uv`
  (or any container-local path), and invoke scripts as `bash scripts/...`
  so the execute bit is never needed.
- **LIBERO asks for a dataset path / EOFError**: both wrappers pipe the
  answer in; if you invoke stage B by hand, prepend `printf 'N\n' |`.

## License and attribution

Source files carry `SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0`;
the full text is in [LICENSE](LICENSE). Copyright (c) 2026 Sven Fuelster and
Simon Perveen. The Wan 2.2 and Cosmos Policy models retain their own licenses
(Apache 2.0 and NVIDIA's terms respectively) — this license covers only the
harness. For commercial licensing, contact the authors.

## AI contribution statement

This framework was developed in collaboration with Claude (Anthropic). Claude
contributed to the harness architecture, the recasting of the paper's
triggering conditions into the LIBERO domain, the analysis tooling (including
the per-dimension action-divergence decomposition), and this documentation.
All design decisions, experiments and results were reviewed, run and
validated by the human authors, who take full responsibility for the
published content.
