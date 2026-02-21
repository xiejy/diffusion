"""
Loading LoRA (Low-Rank Adaptation) weights into diffusion models.

LoRA is an efficient fine-tuning technique that adds small trainable matrices
to the model's attention layers. Instead of fine-tuning billions of parameters,
LoRA trains only ~0.1% of them, making it practical to customize models for
specific styles, characters, or concepts.

This example loads a LoRA from HuggingFace and generates images with/without
it to show the effect.

Usage:
  python 06_lora_loading.py
"""
import torch
from diffusers import StableDiffusionXLPipeline
from config import DEVICE, DTYPE, HF_TOKEN, OUTPUT_DIR

BASE_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
LORA_ID = "nerijs/pixel-art-xl"
LORA_WEIGHT_NAME = "pixel-art-xl.safetensors"

prompt = "a cozy cabin in the mountains, sunset, warm lighting"
negative_prompt = "blurry, low quality, deformed"

pipe = StableDiffusionXLPipeline.from_pretrained(
    BASE_MODEL_ID, torch_dtype=DTYPE, token=HF_TOKEN
)
pipe = pipe.to(DEVICE)

# Generate WITHOUT LoRA (baseline)
generator = torch.Generator(device=DEVICE).manual_seed(42)
image_base = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=30,
    guidance_scale=7.5,
    generator=generator,
).images[0]
image_base.save(f"{OUTPUT_DIR}/lora_without.png")
print(f"Saved baseline: {OUTPUT_DIR}/lora_without.png")

# Load LoRA weights
pipe.load_lora_weights(LORA_ID, weight_name=LORA_WEIGHT_NAME)

# Generate WITH LoRA (pixel art style)
generator = torch.Generator(device=DEVICE).manual_seed(42)
image_lora = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=30,
    guidance_scale=7.5,
    generator=generator,
).images[0]
image_lora.save(f"{OUTPUT_DIR}/lora_with_pixel_art.png")
print(f"Saved with LoRA: {OUTPUT_DIR}/lora_with_pixel_art.png")

# You can also adjust LoRA influence via cross_attention_kwargs
generator = torch.Generator(device=DEVICE).manual_seed(42)
image_half = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=30,
    guidance_scale=7.5,
    generator=generator,
    cross_attention_kwargs={"scale": 0.5},
).images[0]
image_half.save(f"{OUTPUT_DIR}/lora_half_strength.png")
print(f"Saved with LoRA at 0.5 scale: {OUTPUT_DIR}/lora_half_strength.png")
