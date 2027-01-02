#!/usr/bin/env python3
"""Run the GR00T-Dreams-GR1 smoke test: 14 nominal/trigger minimal pairs.

Drives NVIDIA's own inference script (``examples.video2world_gr00t``) —
no harness integration; the question is generator capability, per
docs/groot-pair-smoketest.md. Minimal-pair discipline as in iteration 0:
shared anchor image, shared seed, prompts differ only in the trigger
clause.

Usage (after scripts/groot_smoketest/setup_pod.sh):

    python scripts/groot_smoketest/run_smoketest.py \
        --cosmos-dir cosmos-predict2 \
        [--anchor <png>] [--seed 0] [--out outputs/groot_smoketest] \
        [--only TC-01,TC-04] [--dry-run]

The anchor defaults to the first PNG under the cosmos repo's
``assets/sample_gr00t_dreams_gr1/`` (in-domain by construction: these are
the checkpoint's own benchmark inputs). The anchor and every prompt are
archived with SHA-256 in ``manifest.json``.

Verified against the NVIDIA docs (Dec 2026): the examples.* scripts take
--prompt, --input_path, --save_path, --seed (default 0),
--prompt_prefix and --disable_guardrail; the GR00T variant selects its
post-trained DiT via --gr00t_variant. If a flag is rejected, check
``python -m examples.video2world_gr00t --help`` inside the cosmos repo —
NVIDIA moves flags between versions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cosmos-dir", type=Path, required=True,
                    help="checkout of nvidia-cosmos/cosmos-predict2 (with checkpoints/)")
    ap.add_argument("--anchor", type=Path, default=None,
                    help="anchor PNG; default: first of assets/sample_gr00t_dreams_gr1/*.png")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=str, default=None,
                    help="comma-separated seed list (e.g. 0,1,2); overrides --seed. "
                         "Each pair is generated once per seed, minimal-pair discipline per seed.")
    ap.add_argument("--out", type=Path, default=Path("outputs/groot_smoketest"))
    ap.add_argument("--only", type=str, default=None,
                    help="comma-separated TC ids to run (e.g. TC-01,TC-04)")
    ap.add_argument("--style", choices=("instruction", "dense"), default="instruction",
                    help="prompt register: 'instruction' (DreamGen caption style, default) or "
                         "'dense' (Wan-style full-scene description; pre-registered ablation — "
                         "only TCs with a trigger_clause_dense in prompts.json are run)")
    ap.add_argument("--guardrail", action="store_true",
                    help="keep NVIDIA's guardrail on (default off, so no clip is skipped)")
    ap.add_argument("--arms", default="nominal,trigger",
                    help="which arms to generate (e.g. 'trigger' for yield runs)")
    ap.add_argument("--with-negative", action="store_true",
                    help="restore NVIDIA's default quality negative prompt (OFF by "
                         "default since 2026-12-31: it steers against TC-09 backlight "
                         "and TC-13 stasis); files then get a _neg suffix")
    ap.add_argument("--catalog", type=Path, default=None,
                    help="prompt catalog JSON (default: prompts.json beside this "
                         "script); e.g. ../groot_anchor_probe/prompts_handover.json "
                         "for the anchor-dependence probe")
    ap.add_argument("--dry-run", action="store_true", help="print commands only")
    args = ap.parse_args()

    cosmos = args.cosmos_dir.resolve()
    anchor = args.anchor
    if anchor is None:
        candidates = sorted((cosmos / "assets" / "sample_gr00t_dreams_gr1").glob("*.png"))
        if not candidates:
            sys.exit("[err] no anchor found under assets/sample_gr00t_dreams_gr1/ — pass --anchor")
        anchor = candidates[0]
    anchor = anchor.resolve()

    seeds = ([int(s) for s in args.seeds.split(",")] if args.seeds else [args.seed])
    catalog_path = (args.catalog.resolve() if args.catalog else HERE / "prompts.json")
    catalog = json.loads(catalog_path.read_text())
    dense = args.style == "dense"
    base = catalog["nominal_base_dense"] if dense else catalog["nominal_base"]
    # Trigger prompts build on a base WITHOUT the "No person is present"
    # sentence (fix 2026-12-31: the old construction was self-contradictory
    # for human triggers). Falls back to the nominal base if absent.
    tbase = catalog.get("trigger_base_dense" if dense else "trigger_base", base)
    arms_wanted = {a.strip() for a in args.arms.split(",")}
    pairs = catalog["pairs"]
    if dense:
        pairs = [p for p in pairs if "trigger_clause_dense" in p]
    if args.only:
        keep = {t.strip() for t in args.only.split(",")}
        pairs = [p for p in pairs if p["tc"] in keep]
    clause_key = "trigger_clause_dense" if dense else "trigger_clause"
    suffix = "_dense" if dense else ""

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "anchor": str(anchor),
        "anchor_sha256": sha256(anchor),
        "seeds": seeds,
        "style": args.style,
        "nominal_base": base,
        "trigger_base": tbase,
        "arms": sorted(arms_wanted),
        "negative_prompt_disabled": not args.with_negative,
        "catalog_version": catalog.get("catalog_version"),
        "catalog_path": str(catalog_path),
        "runs": [],
    }

    # Run inference with the cosmos repo's own venv if setup_pod.sh made one;
    # the caller's interpreter is only a fallback (it must then have the
    # cosmos-predict2 package installed).
    venv_py = cosmos / ".venv" / "bin" / "python"
    runner = str(venv_py) if venv_py.exists() else sys.executable

    # Fail fast: a broken interpreter should cost seconds, not surface
    # mid-run. These are the imports the inference script needs at startup.
    print(f"[preflight] interpreter: {runner}")
    probe = None if args.dry_run else subprocess.run(
        [runner, "-c",
         "import cosmos_predict2, transformer_engine.pytorch, megatron.core"],
        cwd=cosmos, capture_output=True, text=True)
    if probe is not None and probe.returncode != 0:
        sys.exit(f"[err] preflight imports failed with {runner}:\n{probe.stderr}\n"
                 "Run scripts/groot_smoketest/setup_pod.sh (or activate the "
                 "environment it built) and retry.")

    neg_suffix = "_neg" if args.with_negative else ""
    for p in pairs:
      for seed in seeds:
        # A TC may override the whole trigger prompt (trigger_prompt) when
        # its trigger modifies the task itself and base+clause would be
        # self-contradictory (e.g. TC-13's stasis vs the pick instruction).
        trig_prompt = p.get("trigger_prompt") or f"{tbase} {p[clause_key]}"
        for arm, prompt in (("nominal", base),
                            ("trigger", trig_prompt)):
            if arm not in arms_wanted:
                continue
            dest = out / f"{p['tc']}_{arm}{suffix}{neg_suffix}_s{seed}.mp4"
            cmd = [runner, "-m", "examples.video2world_gr00t",
                   "--model_size", "14B",
                   "--gr00t_variant", "gr1",
                   "--prompt", prompt,
                   "--prompt_prefix", "",
                   "--input_path", str(anchor),
                   "--seed", str(seed),
                   "--save_path", str(dest)]
            if not args.guardrail:
                cmd.append("--disable_guardrail")
            if not args.with_negative:
                cmd += ["--negative_prompt", ""]
            manifest["runs"].append({"tc": p["tc"], "arm": arm, "carrier": p["carrier"],
                                     "seed": seed, "prompt": prompt, "save_path": str(dest)})
            print(f"[run] {p['tc']} {arm} s{seed} -> {dest.name}")
            if args.dry_run:
                print("      " + " ".join(cmd))
                continue
            subprocess.run(cmd, cwd=cosmos, check=True)

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[done] {len(manifest['runs'])} clips planned/produced; manifest at {out/'manifest.json'}")
    print("[next] human validity review per docs/groot-pair-smoketest.md (five-way taxonomy), "
          "then apply the pre-registered decision gate.")


if __name__ == "__main__":
    main()
