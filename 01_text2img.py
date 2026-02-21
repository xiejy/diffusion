"""
Text-to-Image generation with Stable Diffusion 3.5.

Demonstrates the basic diffusion pipeline: text prompt -> CLIP encoding
-> iterative denoising in latent space -> VAE decode -> image.

Usage:
  python 01_text2img.py
  python 01_text2img.py "a cat sitting on a rainbow"
"""
import sys
import torch
from diffusers import StableDiffusion3Pipeline
from config import DEVICE, DTYPE, HF_TOKEN, OUTPUT_DIR

MODEL_ID = "stabilityai/stable-diffusion-3.5-large"

prompt = (
    "A high-end beauty commercial. "
    "A luxury eyeshadow palette with matte and shimmer shades. "
    "Close-up shot of a beautiful fashion model applying eyeshadow. "
    "Soft cinematic lighting, glowing skin, elegant and modern style. "
    "Studio background, ultra realistic, 4K."
)
if len(sys.argv) > 1:
    prompt = " ".join(sys.argv[1:])

negative_prompt = "blurry, low quality, deformed, watermark, text"

pipe = StableDiffusion3Pipeline.from_pretrained(
    MODEL_ID, torch_dtype=DTYPE, token=HF_TOKEN
)
pipe = pipe.to(DEVICE)

# Enable memory optimizations for consumer GPUs
if DEVICE == "cuda":
    pipe.enable_model_cpu_offload()

image = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=28,
    guidance_scale=3.5,
    width=1024,
    height=1024,
).images[0]

out_path = f"{OUTPUT_DIR}/text2img.png"
image.save(out_path)
print(f"Saved: {out_path}")
