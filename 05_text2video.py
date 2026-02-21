"""
Text-to-Video generation with AnimateDiff.

AnimateDiff injects a motion module into Stable Diffusion, enabling video
generation from text prompts. It generates a sequence of frames that are
temporally coherent (smooth motion between frames).

Output is saved as an animated GIF.

Usage:
  python 05_text2video.py
  python 05_text2video.py "a rocket launching into space, cinematic"
"""
import sys
import torch
from diffusers import AnimateDiffPipeline, DDIMScheduler, MotionAdapter
from diffusers.utils import export_to_gif
from config import DEVICE, DTYPE, HF_TOKEN, OUTPUT_DIR

BASE_MODEL_ID = "emilianJR/epiCRealism"
MOTION_ADAPTER_ID = "guoyww/animatediff-motion-adapter-v1-5-3"

prompt = (
    "A beautiful woman walking through a sunlit garden, "
    "soft breeze moving her hair, cinematic lighting, "
    "smooth slow motion, photorealistic"
)
if len(sys.argv) > 1:
    prompt = " ".join(sys.argv[1:])

negative_prompt = (
    "blurry, low quality, distorted, watermark, static, "
    "no motion, deformed, ugly"
)

# Load motion adapter and inject into SD pipeline
adapter = MotionAdapter.from_pretrained(MOTION_ADAPTER_ID, torch_dtype=DTYPE)
pipe = AnimateDiffPipeline.from_pretrained(
    BASE_MODEL_ID, motion_adapter=adapter, torch_dtype=DTYPE, token=HF_TOKEN
)
pipe.scheduler = DDIMScheduler.from_config(
    pipe.scheduler.config,
    clip_sample=False,
    timestep_spacing="linspace",
    beta_schedule="linear",
    steps_offset=1,
)
pipe = pipe.to(DEVICE)

if DEVICE == "cuda":
    pipe.enable_model_cpu_offload()

output = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    num_frames=16,
    num_inference_steps=25,
    guidance_scale=7.5,
)

frames = output.frames[0]
out_path = f"{OUTPUT_DIR}/text2video.gif"
export_to_gif(frames, out_path)
print(f"Saved ({len(frames)} frames): {out_path}")
