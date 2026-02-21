"""
Scheduler (sampler) comparison for diffusion models.

The scheduler controls how noise is added/removed during the diffusion process.
Different schedulers produce different results and have different speed/quality
tradeoffs. This script generates the same image with multiple schedulers so
you can compare them side by side.

Common schedulers:
  - DDPM:  The original denoising diffusion, slow but high quality
  - DDIM:  Deterministic variant of DDPM, faster (fewer steps needed)
  - Euler: Fast, good quality, popular default choice
  - EulerAncestral: Adds stochasticity, more creative/varied outputs
  - DPM++2M Karras: High quality with fewer steps, popular in community
  - UniPC: Multi-step solver, very fast convergence

Usage:
  python 07_scheduler_comparison.py
"""
import torch
from diffusers import (
    StableDiffusionXLPipeline,
    DDIMScheduler,
    EulerDiscreteScheduler,
    EulerAncestralDiscreteScheduler,
    DPMSolverMultistepScheduler,
    UniPCMultistepScheduler,
)
from config import DEVICE, DTYPE, HF_TOKEN, OUTPUT_DIR

MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"

prompt = "a majestic dragon flying over a medieval castle, fantasy art, detailed"
negative_prompt = "blurry, low quality, deformed"
SEED = 42
STEPS = 25

schedulers = {
    "ddim": DDIMScheduler,
    "euler": EulerDiscreteScheduler,
    "euler_ancestral": EulerAncestralDiscreteScheduler,
    "dpmpp_2m_karras": lambda cfg: DPMSolverMultistepScheduler.from_config(
        cfg, use_karras_sigmas=True
    ),
    "unipc": UniPCMultistepScheduler,
}

pipe = StableDiffusionXLPipeline.from_pretrained(
    MODEL_ID, torch_dtype=DTYPE, token=HF_TOKEN
)
pipe = pipe.to(DEVICE)

base_config = pipe.scheduler.config

for name, scheduler_cls in schedulers.items():
    if callable(scheduler_cls) and not isinstance(scheduler_cls, type):
        pipe.scheduler = scheduler_cls(base_config)
    else:
        pipe.scheduler = scheduler_cls.from_config(base_config)

    generator = torch.Generator(device=DEVICE).manual_seed(SEED)
    image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=STEPS,
        guidance_scale=7.5,
        generator=generator,
    ).images[0]

    out_path = f"{OUTPUT_DIR}/scheduler_{name}.png"
    image.save(out_path)
    print(f"Saved [{name}]: {out_path}")

print(f"\nAll scheduler outputs saved to {OUTPUT_DIR}/")
