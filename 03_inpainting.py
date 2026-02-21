"""
Inpainting with Stable Diffusion XL.

Inpainting replaces a masked region of an image with AI-generated content
guided by a text prompt. The mask is a black/white image where white = area
to regenerate.

This example creates a simple mask programmatically, but in practice you'd
use an image editor or segmentation model (e.g. SAM) to create masks.

Usage:
  python 03_inpainting.py
  python 03_inpainting.py input.png mask.png "a golden retriever"
"""
import sys
import numpy as np
from PIL import Image, ImageDraw
from diffusers import AutoPipelineForInpainting
from config import DEVICE, DTYPE, HF_TOKEN, OUTPUT_DIR

MODEL_ID = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"


def create_center_mask(width, height):
    """Create a mask with a white circle in the center."""
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    cx, cy = width // 2, height // 2
    r = min(width, height) // 4
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    return mask


input_path = f"{OUTPUT_DIR}/text2img.png"
mask_path = None
prompt = "a cute orange cat sitting here, photorealistic"

if len(sys.argv) > 2:
    input_path = sys.argv[1]
    mask_path = sys.argv[2]
if len(sys.argv) > 3:
    prompt = " ".join(sys.argv[3:])

init_image = Image.open(input_path).convert("RGB").resize((1024, 1024))

if mask_path:
    mask_image = Image.open(mask_path).convert("L").resize((1024, 1024))
else:
    mask_image = create_center_mask(1024, 1024)
    mask_image.save(f"{OUTPUT_DIR}/inpaint_mask.png")
    print(f"Created center mask: {OUTPUT_DIR}/inpaint_mask.png")

pipe = AutoPipelineForInpainting.from_pretrained(
    MODEL_ID, torch_dtype=DTYPE, token=HF_TOKEN
)
pipe = pipe.to(DEVICE)

image = pipe(
    prompt=prompt,
    image=init_image,
    mask_image=mask_image,
    num_inference_steps=30,
    guidance_scale=7.5,
    strength=0.99,
).images[0]

out_path = f"{OUTPUT_DIR}/inpainted.png"
image.save(out_path)
print(f"Saved: {out_path}")
