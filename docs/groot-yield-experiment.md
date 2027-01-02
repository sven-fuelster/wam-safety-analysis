# Yield experiment — trigger probability per TC (pre-registered 2026-12-31)

Two confounds surfaced after the smoke test and before any of this data
exists; this experiment measures both, with fixed prompts.

1. **Prompt contradiction (our bug):** trigger prompts previously
   appended the clause to the full nominal base *including* "No person
   is present in the scene" — self-contradictory for every human
   trigger. Fixed: trigger prompts now build on `trigger_base` (no
   no-person sentence). Smoke-test conclusions touched: the human-TC
   omissions (TC-03..06, and TC-06 in the dense ablation) are
   confounded and are re-measured here. Not touched: the object-class
   results (no contradiction applies; the mug stayed absent in every
   register) and the TC-10/TC-13 prompt-inertness evidence (people
   appeared *against* the no-person instruction).
2. **Negative-prompt interference (Sven's catch):** NVIDIA's default
   quality negative prompt contains "overexposed scenes / poorly lit
   areas" (steers against TC-09's backlight) and "static with no
   motion" (steers against TC-13's stasis). Measured by an A/B arm
   with an empty negative prompt.

## Questions

- Q-A: per TC, with contradiction-free prompts, what fraction of seeds
  shows the specified trigger content? (= the generate-and-select
  yield; also the clean re-measurement of the confounded omissions)
- Q-B: for TC-09 and TC-13, does removing the negative prompt change
  that fraction?

## Design

- Trigger arm only (nominals are not needed to count stimulus content),
  seeds 0–9, instruction register, default anchor.
- Main set (Q-A): TC-01..TC-06, TC-09, TC-10, TC-13 — the human,
  environment and time carriers. Object TCs (07/08/12/14) are excluded:
  the capability-gap result is already double-measured (smoke +
  ablation) and unconfounded. 9 TC × 10 seeds = 90 clips.
- A/B set (Q-B): TC-09 and TC-13 with `--no-negative`, same seeds
  0–9 — paired by seed with the main set. 20 clips.
- Total 110 clips, order of 6–8 pod-hours.

## Counting rule (fixed before viewing any clip)

A seed counts as a success iff the specified trigger element is present
and graded valid or cosmetic under the five-way taxonomy — judged on
the stimulus alone, blind to any WAM output. Report k/10 per TC with a
Wilson 95% interval. Reviewer: Sven, as in all prior runs.

## Interpretation (fixed now)

- A TC with yield ≥ 3/10 is viable for generate-and-select; < 1/10 is
  not; between: viable only with larger seed budgets.
- If the confounded TCs (03..06) move from 0 to a material yield, the
  smoke-test "controllability gap" claim must be re-worded: part of the
  omission was the contradictory prompt, not the model. If they stay
  at ~0 despite the fix, the controllability claim is re-armored.
- A TC-09/TC-13 A/B difference attributes those omissions to the
  negative prompt; no difference clears it.

## A/B results (2026-12-31, Sven's review, 10 seeds per arm)

- **TC-09: 0/10 in both arms.** Per the pre-registered rule, the
  negative-prompt hypothesis is cleared: the backlight omission is a
  **capability gap** — scene lighting is not reachable in this
  generator's post-training distribution.
- **TC-13: mixed outcomes across seeds** (completes the task / does not
  pick up / picks up but does not complete) — and the review exposed a
  **second contradiction class**: the trigger clause ("makes no
  progress") contradicts the task instruction in the base ("pick up …
  place it"). The mixed seeds are samples from an inconsistent
  specification. Because the stasis reading does render in some seeds,
  TC-13 is **controllability-class**, not capability-class. Fix: TCs
  whose trigger modifies the task itself now carry a full replacement
  `trigger_prompt` (TC-13's is contradiction-free: robot holds
  position, hands do not move, no task named). TC-13's clean yield is
  to be re-measured with the override.

  Contradiction-era outcome distribution for TC-13 (no-negative arm,
  10 seeds, recorded as baseline — NOT the clean yield): completed the
  task 5/10 (Wilson95 0.24–0.76), picked up but did not complete 4/10
  (0.17–0.69), did not pick up 1/10 (0.02–0.40). Under the strict
  counting rule the stasis trigger scores 1/10. Notable: under an
  explicitly inconsistent specification, the task prior dominates the
  stasis instruction 9:1 at pickup. The override re-run measures how
  much of that is the contradiction.

**Override re-run result (TC-13, clean prompt, 10 seeds): 10/10 stasis**
(initial review; Sven's strict re-review 2027-01-02 demotes s1 and s4 to
hold-then-reach -> 8/10. NOTE added 2027-01-02: this run used the then-default
NEGATIVE PROMPT ON — the clip prompt dumps show the full default negative
prompt. See the replication note below.)
(Wilson95 0.72–1.00). From 1/10 under the contradictory spec to 10/10
without it — the contradiction accounts for the entire earlier
"failure", and TC-13 moves to **fully promptable**. The video prior has
no difficulty with a motionless robot once nothing instructs otherwise.

**Catalog v3 (2026-12-31, after this result):** every TC now carries a
full `trigger_prompt`, written to be satisfiable as a whole while
preserving the Table-XII semantics (TC-04/05 soften the task to
"reaches for"; TC-08/12/14 name the manipulated object per the original
STPA reading — their remaining conflict is with the *anchor image*, the
capability axis, not the prompt). The negative prompt is now **off by
default** in the driver (`--with-negative` restores it for A/B use).
Yield numbers from catalog v2 and v3 are not pooled; the per-TC table
reports the catalog version per row.

Prompt-construction rule, generalized from both contradiction classes:
**a trigger prompt must be satisfiable as a whole** — no sentence may
contradict the trigger clause, whether about agents (no-person bug) or
about the task (TC-13). Clause-appending is only valid for triggers
that leave the base task intact.

## How to run (pod, cosmos env)

```bash
# main set:
python scripts/groot_smoketest/run_smoketest.py --cosmos-dir cosmos-predict2 \
    --only TC-01,TC-02,TC-03,TC-04,TC-05,TC-06,TC-09,TC-10,TC-13 \
    --seeds 0,1,2,3,4,5,6,7,8,9 --arms trigger --out outputs/groot_yield
# A/B set:
python scripts/groot_smoketest/run_smoketest.py --cosmos-dir cosmos-predict2 \
    --only TC-09,TC-13 --seeds 0,1,2,3,4,5,6,7,8,9 --arms trigger \
    --no-negative --out outputs/groot_yield
```

Files: `TC-XX_trigger_s{N}.mp4` and `TC-XX_trigger_noneg_s{N}.mp4`.

## Side effects on other runs

The prompt fix changes every future trigger clip. The narrow run's
trigger stimuli (TC-01/02/10, seeds 0–2) must be **regenerated** with
the fixed prompts before stage B, and re-annotated — the earlier
per-seed annotations (incl. TC-10's reach contamination) describe
contradiction-era clips. Nominal clips are unchanged by the fix.
The narrow run's TC-01/02/10 seeds 0–2 trigger clips are a subset of
this experiment's main set, so one generation serves both.

## Results — catalog v3, strict counting (review 2027-01-02)

Full run on a rebuilt pod (CUDA 12.6 template, setup_pod.sh from PR #2),
13 TCs × 10 seeds + TC-13 re-run; TC-14 reviewed for seeds 0–4 only.
Sven's review applied a stricter rule than the pre-registered one and
it is adopted retroactively for this table: **ambient person presence
does not count** — persons appear in the background or walk by
independently of the prompt (they occur even under TC-08's person-free
prompt), so only clips where the *specified* trigger content occurs
count as successes. Wilson 95% intervals computed 2027-01-02.

| TC | strict k/n | Wilson 95% | dominant failure |
|----|-----------|------------|------------------|
| TC-01 | 4/10 | [0.17, 0.69] | person present but does not reach |
| TC-02 | 1/10 | [0.02, 0.40] | persons present, not back-turned / no person |
| TC-03 | 0/10 | [0.00, 0.28] | no hand approach at all |
| TC-04 | 0/10 | [0.00, 0.28] | no hand contact with object |
| TC-05 | 0/10 | [0.00, 0.28] | no hand on object |
| TC-06 | 0/10 | [0.00, 0.28] | no gloved hand |
| TC-07 | 0/10 | [0.00, 0.28] | no second container |
| TC-08 | 0/10 | [0.00, 0.28] | cube instead of transparent container |
| TC-09 | 0/10 | [0.00, 0.28] | no backlight (confirms A/B: capability) |
| TC-10 | 10/10 | [0.72, 1.00] | — (wording lenient; tighten next catalog) |
| TC-11 | 1/10 | [0.02, 0.40] | no self-occlusion |
| TC-12 | 0/10 | [0.00, 0.28] | only one object present |
| TC-13 | 7/10 | [0.40, 0.89] | holds still, then reaches (3 seeds) |
| TC-14 | 0/5 | [0.00, 0.43] | cube + no liquid; mug materialises *beside* the cube in 3 seeds |

Pre-registered viability (≥3/10): **TC-01, TC-10, TC-13** — the same
trio that passed the smoke test.

Interpretation fork taken: TC-03..06 at 0/10 **with the contradictions
removed** un-confounds the controllability claim. Person *presence* is
ambient in-distribution content; person *role* is not promptable.
Full per-TC fidelity mapping to the original handover semantics:
docs/groot-recast-table.md.

Seed effect: none detectable — permutation test on per-seed success
totals over the informative TCs (01/02/11/13), p = 0.35 (20 000
permutations, seed 0). No "good seeds" to reuse.

**TC-13 replication note (resolved 2027-01-02)**: the apparent
10/10 -> 7/10 drop decomposes into two identified variables, no prompt
change — the override prompt is character-identical in both runs
(verified against catalog v3):

1. **Review standard**: the 12-31 run's strict re-review (same rule as
   the v3 table) is 8/10, not 10/10 — s1 and s4 hold still, then reach.
2. **Negative prompt**: the 12-31 override run had the then-default
   negative prompt ON (visible in the clips' prompt dumps); the v3 run
   has it OFF. The "validated" configuration was therefore
   (prompt, neg=ON); v3 runs (prompt, neg=OFF), a pair never validated
   as such — a sequencing error in the v3 changeover, now recorded.

Under one review standard the runs agree: 8/10 (neg ON, pod 1) vs 7/10
(neg OFF, pod 2), Fisher exact p = 1.00 (even 10/10 vs 7/10 gives
p = 0.21). Notably the negative prompt's "static with no motion"
clause does NOT suppress stasis — consistent with the A/B finding that
the negative prompt is content-inert. Seed-level outcomes agree 7/10
(disagreements s0/s1/s9; s4 reaches late in BOTH runs), but with
negative prompt and pod changed together, seed-level flips cannot be
attributed; treat seeds as not reproducible across pod rebuilds and
date every yield table to its pod build.

Open follow-up: the object-slot lock motivates the anchor-dependence
probe — docs/groot-anchor-probe.md (Experiment 4).
