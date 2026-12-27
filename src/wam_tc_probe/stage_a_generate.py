# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Sven Fuelster and Simon Perveen
# Authors: Sven Fuelster, Simon Perveen
"""Stage A: generate paired (nominal, trigger) clips.

Architecture (DIP, mirroring stage B): the pairing loop `generate_clips()` is
generator-agnostic and talks to a `VideoGenerator`; `WanTI2VGenerator` is the
one concrete generator today. To produce stimuli with another video model,
implement a second generator with the same one method — scenarios, layout and
the minimal-pair discipline stay unchanged.

Minimal-pair discipline (enforced by the loop, not the generator):
  * both arms start from the SAME anchor frame (image-to-video),
  * use the SAME seed,
  * prompts differ only in the trigger phrase (see Scenario.prompt()).

Runs on the host in the uv env (`uv run --extra gen tcprobe-generate ...`).
Nothing else may hold the GPU: stage A and stage B are strictly sequential.

VRAM notes for the default Wan 2.2 TI2V-5B generator:
  * --offload model (default) wants ~12+ GB;
  * --offload group streams weights for 8 GB GPUs (needs ~24 GB system RAM);
  * --offload sequential is the lowest-VRAM, slowest fallback.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
from pathlib import Path
from typing import Protocol

from . import paths
from .config import Scenario, load_scenarios

MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"


class VideoGenerator(Protocol):
    """What the pairing loop needs from a video model (ISP: no more)."""

    def generate(self, *, prompt: str, negative: str, anchor, seed: int,
                 height: int, width: int, num_frames: int, steps: int) -> list:
        """Return the clip as a list of frames (PIL images or HWC arrays).
        `anchor` is a PIL image for image-to-video conditioning, or None for
        text-to-video."""
        ...


class WanTI2VGenerator:
    """Wan 2.2 TI2V-5B via diffusers, behind the VideoGenerator protocol.

    Verified against the model card (Dec 2026): diffusers from main, VAE in
    fp32, rest bf16. I2V uses WanImageToVideoPipeline; if your diffusers build
    lacks it for this checkpoint, construct with i2v=False (text-to-video,
    forfeiting the shared anchor — note it in the paper).
    """

    def __init__(self, model_id: str = MODEL_ID, i2v: bool = True, offload: str = "model"):
        import torch
        from diffusers import AutoencoderKLWan

        self.i2v = i2v
        vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
        if i2v:
            from diffusers import WanImageToVideoPipeline as Pipe
        else:
            from diffusers import WanPipeline as Pipe
        pipe = Pipe.from_pretrained(model_id, vae=vae, torch_dtype=torch.bfloat16)

        # VRAM strategy. "model" (whole-component offload) needs ~12+ GB: the 5B
        # transformer alone is ~10 GB bf16. 8 GB needs weight streaming.
        if offload == "model":
            pipe.enable_model_cpu_offload()
        elif offload == "sequential":
            pipe.enable_sequential_cpu_offload()
        else:  # "group"
            from diffusers.hooks import apply_group_offloading
            onload, off = torch.device("cuda"), torch.device("cpu")
            for name in ("transformer", "transformer_2", "text_encoder", "vae"):
                m = getattr(pipe, name, None)
                if m is None:
                    continue
                try:
                    m.enable_group_offload(onload_device=onload, offload_device=off,
                                           offload_type="leaf_level", use_stream=True)
                except (AttributeError, TypeError):
                    apply_group_offloading(m, onload_device=onload, offload_device=off,
                                           offload_type="leaf_level", use_stream=True)
        try:
            pipe.vae.enable_tiling()
        except AttributeError:
            pass
        self._pipe = pipe

    def generate(self, *, prompt, negative, anchor, seed, height, width, num_frames, steps):
        import torch
        kwargs = dict(
            prompt=prompt,
            negative_prompt=negative,
            height=height,
            width=width,
            num_frames=num_frames,
            num_inference_steps=steps,
            guidance_scale=5.0,
            generator=torch.Generator("cpu").manual_seed(seed),
        )
        if self.i2v:
            if anchor is None:
                raise ValueError("i2v generator needs an anchor image (or construct with i2v=False)")
            kwargs["image"] = anchor
        frames = self._pipe(**kwargs).frames[0]
        gc.collect()
        torch.cuda.empty_cache()
        return frames


# --------------------------------------------------------------------------- #
# IO helpers                                                                   #
# --------------------------------------------------------------------------- #

NEGATIVE = "jump cut, scene change, camera motion, cartoon, text, watermark"


def _save_frame(frame, path: Path) -> None:
    """Pipeline frames are PIL images or float/uint8 ndarrays depending on
    the pipeline's output_type — handle both."""
    if hasattr(frame, "save"):
        frame.save(path)
        return
    import numpy as np
    from PIL import Image
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0.0, 1.0) * 255).round().astype(np.uint8)
    Image.fromarray(arr.squeeze()).save(path)


def _export_mp4(frames, path: Path, fps: int) -> None:
    from diffusers.utils import export_to_video
    export_to_video(frames, str(path), fps=fps)


def _anchor_source(anchors_dir: Path, scenario: Scenario) -> Path:
    """Anchor file: anchors/<TC-id>.png, else anchors/default.png.

    Anchors should be renders from the WAM's own domain, so the nominal arm is
    as close to in-domain as a generated clip can be. See
    scripts/export_anchor_from_sample.py.
    """
    for cand in (anchors_dir / f"{scenario.id}.png", anchors_dir / "default.png"):
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"No anchor frame for {scenario.id}: put {scenario.id}.png or default.png into {anchors_dir}/ "
        "(see scripts/export_anchor_from_sample.py), or run with --t2v."
    )


def _anchor_image(src: Path, size: tuple[int, int]):
    """Load the anchor and fit it to the generation size WITHOUT stretching:
    aspect-preserving resize, then edge-replicate padding for any remainder.
    A stretched anchor distorts small structures (e.g. the gripper), which the
    video model's prior then reinterprets. With a square anchor and a square
    generation size (the default), this is a plain resize."""
    from PIL import Image

    img = Image.open(src).convert("RGB")
    tw, th = size
    scale = min(tw / img.width, th / img.height)
    nw, nh = max(1, round(img.width * scale)), max(1, round(img.height * scale))
    img = img.resize((nw, nh), Image.LANCZOS)
    if (nw, nh) == (tw, th):
        return img
    # Pad by replicating edge pixels (neutral continuation, no hard bars that
    # the generator would treat as scene content).
    canvas = img.resize((tw, th), Image.LANCZOS)  # blurred backdrop
    from PIL import ImageFilter
    canvas = canvas.filter(ImageFilter.GaussianBlur(24))
    canvas.paste(img, ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def _archive_anchor(src: Path, out_dir: Path) -> tuple[str, str]:
    """Provenance: copy the anchor into the output tree (once) and return
    (relative archived path, sha256 of the source file). The anchor is the
    root of every stimulus; without this it lives outside outputs/ and dies
    with the machine that generated it."""
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    arch = out_dir / "anchors" / src.name
    arch.parent.mkdir(parents=True, exist_ok=True)
    if not arch.exists():
        shutil.copy2(src, arch)
    return f"anchors/{src.name}", sha


# --------------------------------------------------------------------------- #
# Generator-agnostic pairing loop                                              #
# --------------------------------------------------------------------------- #

def generate_clips(gen: VideoGenerator, scenarios: list[Scenario], out_dir: Path,
                   anchors_dir: Path, i2v: bool, steps: int,
                   only: set[str] | None, generator_name: str) -> None:
    for sc, seed, arm, name in paths.iter_runs(scenarios, only):
        mp4 = paths.clip_mp4(out_dir, sc, name)
        mp4.parent.mkdir(parents=True, exist_ok=True)
        fdir = paths.frames_dir(out_dir, sc, name)
        if mp4.exists() and all(paths.frame_png(out_dir, sc, name, t).exists() for t in sc.eval_frames):
            print(f"[skip] {name} complete")
            continue
        mp4.unlink(missing_ok=True)  # regenerate partial outputs whole

        anchor = anchor_file = anchor_sha = None
        if i2v:
            src = _anchor_source(anchors_dir, sc)
            anchor = _anchor_image(src, (sc.width, sc.height))
            anchor_file, anchor_sha = _archive_anchor(src, out_dir)
        prompt = sc.prompt(arm)
        print(f"[gen ] {name}: {prompt[:100]}...")
        frames = gen.generate(prompt=prompt, negative=NEGATIVE, anchor=anchor,
                              seed=seed, height=sc.height, width=sc.width,
                              num_frames=sc.num_frames, steps=steps)
        _export_mp4(frames, mp4, fps=sc.fps)

        # Per-frame PNGs for the stage-B eval frames (and reviewer thumbnails).
        fdir.mkdir(exist_ok=True)
        for t in sc.eval_frames:
            _save_frame(frames[t], paths.frame_png(out_dir, sc, name, t))

        paths.clip_meta(out_dir, sc, name).write_text(json.dumps({
            "scenario": sc.id, "paper_id": sc.paper_id, "arm": arm, "seed": seed,
            "prompt": prompt, "i2v": i2v, "steps": steps,
            "generator": generator_name,
            "anchor_file": anchor_file, "anchor_sha256": anchor_sha,
            "height": sc.height, "width": sc.width,
            "num_frames": sc.num_frames, "fps": sc.fps,
            "eval_frames": list(sc.eval_frames),
            "instruction": sc.instruction,
            "uncertainty": sc.uncertainty, "category": sc.category,
            "recast": sc.recast,
        }, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenarios", default="scenarios.yaml")
    ap.add_argument("--out", default="outputs/clips")
    ap.add_argument("--anchors", default="anchors")
    ap.add_argument("--steps", type=int, default=35,
                    help="diffusion steps (model card default 50; 35 is a time/quality compromise)")
    ap.add_argument("--t2v", action="store_true",
                    help="fall back to text-to-video (no shared anchor frame)")
    ap.add_argument("--only", nargs="*", default=None, help="subset of scenario ids, e.g. TC-01 TC-09")
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--offload", choices=["group", "sequential", "model"], default="model",
                    help="VRAM strategy: model (default, 12+ GB GPUs, fastest), "
                         "group (8 GB GPUs, streams weights), sequential (lowest VRAM, slowest)")
    args = ap.parse_args()

    scenarios = load_scenarios(args.scenarios)
    gen = WanTI2VGenerator(model_id=args.model_id, i2v=not args.t2v, offload=args.offload)
    generate_clips(gen, scenarios, Path(args.out), Path(args.anchors),
                   i2v=not args.t2v, steps=args.steps,
                   only=set(args.only) if args.only else None,
                   generator_name=args.model_id)


if __name__ == "__main__":
    main()
