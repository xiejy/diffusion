"""
ControlNet with Canny edge detection.

ControlNet adds spatial conditioning to diffusion models. This example uses
Canny edge maps to guide image generation -- the output follows the structure
of the input image's edges while applying a new style/content via the prompt.

This demonstrates how diffusion models can be conditioned on more than just text.

Usage:
  python 04_controlnet_canny.py
  python 04_controlnet_canny.py input.png "anime style illustration"
"""
import sys
import cv2
import numpy as np
from PIL import Image
from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline
from config import DEVICE, DTYPE, HF_TOKEN, OUTPUT_DIR

CONTROLNET_ID = "diffusers/controlnet-canny-sdxl-1.0"
BASE_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"

input_path = f"{OUTPUT_DIR}/text2img.png"
prompt = "anime style illustration, vibrant colors, detailed linework"

if len(sys.argv) > 1:
    input_path = sys.argv[1]
if len(sys.argv) > 2:
    prompt = " ".join(sys.argv[2:])

# Load and extract canny edges
image = np.array(Image.open(input_path).convert("RGB").resize((1024, 1024)))
edges = cv2.Canny(image, 100, 200)
canny_image = Image.fromarray(np.stack([edges] * 3, axis=-1))
canny_image.save(f"{OUTPUT_DIR}/controlnet_canny_edges.png")
print(f"Saved edge map: {OUTPUT_DIR}/controlnet_canny_edges.png")

# Load ControlNet + base model
controlnet = ControlNetModel.from_pretrained(CONTROLNET_ID, torch_dtype=DTYPE)
pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
    BASE_MODEL_ID, controlnet=controlnet, torch_dtype=DTYPE, token=HF_TOKEN
)
pipe = pipe.to(DEVICE)

# controlnet_conditioning_scale: how strongly edges guide generation (0.0-1.0)
for scale in [0.5, 0.8]:
    result = pipe(
        prompt=prompt,
        negative_prompt="blurry, low quality, deformed",
        image=canny_image,
        num_inference_steps=30,
        guidance_scale=7.5,
        controlnet_conditioning_scale=scale,
    ).images[0]

    out_path = f"{OUTPUT_DIR}/controlnet_canny_scale_{scale}.png"
    result.save(out_path)
    print(f"Saved (scale={scale}): {out_path}")
