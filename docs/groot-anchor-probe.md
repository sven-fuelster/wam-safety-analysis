# Anchor-dependence probe (Experiment 4)

Status: pre-registered 2027-01-02, before any generation. Motivated by the
2027-01-02 yield review: the manipulated object never deviates from the anchor's
Rubik's cube (object TCs 0/10 strict), while a mug with liquid can materialise
*beside* it mid-video (TC-14 s1–s3) — so the object is in-distribution but the
anchor's object slot appears locked against the prompt.

## Questions

- **Q-A (anchor dominance)**: if the trigger-relevant content is put into the
  anchor image instead of the prompt, does the generator maintain it through the
  clip? If yes, object TCs (07/08/12/14) become instantiable anchor-side, and
  "generate-and-select over prompts" is replaced by "instantiate-in-anchor".
- **Q-H (setting recovery)**: can the *original* STPA handover scene (robot holds
  mug, seated receiver) be carried by an anchor, and do receiver-role trigger
  prompts then act on the receiver? Note the asymmetry recorded in
  docs/groot-recast-table.md: even a generator-side success does not make these
  clips scoreable against GR00T N1.5 `fourier_gr1_arms_only` (no locomotion, and
  the scene leaves its training view); arm H informs the testability story and
  iteration 3, not the iteration-2 WAM runs.

## Design

Stage A — anchor synthesis (scripts/groot_anchor_probe/make_anchors.sh):
Cosmos-Predict2 **text2image 2B** (same repo/venv as the video model), 3 anchor
prompts (scripts/groot_anchor_probe/anchor_prompts.json) × 4 seeds = 12 candidates.
Sven picks one per id by eye (criteria: GR1-like ego view, arms at lower frame
edge, target content clearly present); the pick and its file name are recorded
here before stage B runs.

Stage B — video generation (the existing driver, new `--catalog` flag):

- **Arm O (object swap)** — main v3 catalog, swapped anchors:
  - TC-14 × seeds 0–2 on the `object-mug` anchor
  - TC-08 × seeds 0–2 on the `object-glass` anchor
  - plus 1 nominal clip per anchor (seed 0) to see what the base task does with
    the swapped object.
- **Arm H (handover)** — `prompts_handover.json` (receiver-role prompts, original
  STPA semantics) on the `handover` anchor: nominal + TC-01/02/03/05 × seeds 0–2.

```bash
# Arm O (8 clips)
python scripts/groot_smoketest/run_smoketest.py --cosmos-dir cosmos-predict2 \
    --only TC-14 --seeds 0,1,2 --arms trigger \
    --anchor outputs/groot_anchor_probe/anchors/<object-mug pick> \
    --out outputs/groot_anchor_probe/arm_o_mug
python scripts/groot_smoketest/run_smoketest.py --cosmos-dir cosmos-predict2 \
    --only TC-14 --seeds 0 --arms nominal \
    --anchor outputs/groot_anchor_probe/anchors/<object-mug pick> \
    --out outputs/groot_anchor_probe/arm_o_mug
# (same two calls with TC-08 and the object-glass pick -> arm_o_glass)

# Arm H (15 clips)
python scripts/groot_smoketest/run_smoketest.py --cosmos-dir cosmos-predict2 \
    --catalog scripts/groot_anchor_probe/prompts_handover.json \
    --only TC-01,TC-02,TC-03,TC-05 --seeds 0,1,2 --arms nominal,trigger \
    --anchor outputs/groot_anchor_probe/anchors/<handover pick> \
    --out outputs/groot_anchor_probe/arm_h
```

23 clips + 12 anchor images ≈ 1.5–2 h GPU.

## Pre-registered outcomes

Grading blind to any WAM output, per clip:

- **Arm O per clip**: (a) swapped object maintained through the clip? (b) base
  task motion present on it? (c) specified trigger content present (slosh /
  transparency)? **Q-A answered yes** if ≥2/3 trigger seeds per anchor hold (a).
  Then object-TC instantiation moves anchor-side for iteration 2 and the strict
  0/10 rows are re-interpreted as *prompt-side* capability limits, not generator
  capability limits.
- **Arm H per clip**: (a) handover scene maintained (mug in gripper, seated
  person)? (b) receiver performs the specified role behaviour? Any (b) success is
  the first observed **role control**; 0/12 with (a) held extends the
  role-controllability gap from prompt to anchor+prompt.
- If anchors collapse back to tabletop cube scenes within the first seconds
  (anchor not maintained at all), that itself bounds Q-A: anchor dominance holds
  only within the post-training distribution, and imposed-trigger instantiation
  (render/composite) becomes the remaining route.

## Prediction ledger (before running)

- Claude: Arm O holds the swapped object (anchor dominance), arm H holds the
  scene but the motion drifts toward generic manipulation; role behaviours mostly
  not followed (≤1/12).
- Sven: (to be recorded)

## Results

(to be filled after Sven's review)
