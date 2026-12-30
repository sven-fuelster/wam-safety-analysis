"""GR00T-Dreams stimulus generator (STUB — iteration-2 candidate pair).

Wraps NVIDIA's robot-post-trained video world model behind the
``VideoGenerator`` protocol of ``stage_a_generate``:

    nvidia/Cosmos-Predict2-14B-Video2World-Sample-GR00T-Dreams-GR1
    (variant: ...-Sample-GR00T-Dreams-DROID for a real Franka arm)

Why this generator: GR00T N1.5 was trained in part on synthetic videos
produced by exactly these checkpoints (NVIDIA DreamGen pipeline), so the
generator's output distribution lies inside the WAM's training
distribution — carrier-ODD overlap by construction, with no finetuning on
our side. See docs/groot-pair-smoketest.md for the decision gate before
this pair is adopted.

Status: STUB. The class documents the intended construction and raises
NotImplementedError from generate(). Filling it in is the smoke-test
task; the call signatures below were written against the cosmos-predict2
docs (Dec 2026) but MUST be re-verified against the repo's own inference
example before first use — NVIDIA moves these APIs between minor
versions.
"""

from __future__ import annotations

GR1_MODEL_ID = "nvidia/Cosmos-Predict2-14B-Video2World-Sample-GR00T-Dreams-GR1"
DROID_MODEL_ID = "nvidia/Cosmos-Predict2-14B-Video2World-Sample-GR00T-Dreams-DROID"


class GrootDreamsGenerator:
    """Cosmos-Predict2 14B GR00T-Dreams checkpoint behind VideoGenerator.

    Differences from WanTI2VGenerator that the pairing loop must respect:

    * Conditioning is image(+text)-to-video like Wan, so the minimal-pair
      discipline (shared anchor + shared seed, prompts differ only in the
      trigger phrase) carries over unchanged.
    * The anchor must come from the generator's own carrier domain: a
      frame from the GR1 teleop scenes (e.g. the nvidia/GR1-100 dataset)
      for the GR1 checkpoint, or a DROID frame for the DROID checkpoint.
      A LIBERO render is NOT in this generator's carrier domain.
    * Native resolution/length differ from Wan's 480x480x49; the probe's
      Scenario fields (height, width, num_frames, fps, eval_frames) must
      be set per checkpoint, not inherited from the Wan catalog.
    * 14B bf16 inference fits a single 80 GB GPU; it does not fit 24 GB
      even with offload strategies that worked for Wan 5B.
    """

    def __init__(self, model_id: str = GR1_MODEL_ID, offload: str = "none"):
        self.model_id = model_id
        self.offload = offload
        # Intended construction (verify against cosmos-predict2 before use):
        #   from cosmos_predict2.pipelines.video2world import Video2WorldPipeline
        #   from cosmos_predict2.configs.base.config_video2world import (
        #       get_cosmos_predict2_video2world_pipeline)
        #   pipe = Video2WorldPipeline.from_config(
        #       config=get_cosmos_predict2_video2world_pipeline(model_size="14B"),
        #       dit_path=<downloaded GR00T-Dreams .pt>,
        #   )
        raise NotImplementedError(
            "GrootDreamsGenerator is a stub: fill in construction against the "
            "cosmos-predict2 inference example, then delete this raise."
        )

    def generate(self, *, prompt: str, negative: str, anchor, seed: int,
                 height: int, width: int, num_frames: int, steps: int) -> list:
        raise NotImplementedError
