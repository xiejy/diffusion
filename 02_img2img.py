"""
Image-to-Image generation with Stable Diffusion 3.5.

Takes an existing image and transforms it guided by a text prompt.
The 'strength' parameter controls how much the original image is altered:
  - 0.0 = no change (identical to input)
  - 1.0 = full regeneration (ignores input image)

Usage:
  python 02_img2img.py
  python 02_img2img.py input.png "a watercolor painting of the scene"
"""
import sys
from PIL import Image
from diffusers import StableDiffusion3Img2ImgPipeline
from config import DEVICE, DTYPE, HF_TOKEN, OUTPUT_DIR

MODEL_ID = "stabilityai/stable-diffusion-3.5-large"

input_path = f"{OUTPUT_DIR}/text2img.png"
prompt = "a girl riding a bike with umbrella above, oil painting style"

if len(sys.argv) > 1:
    input_path = sys.argv[1]
if len(sys.argv) > 2:
    prompt = " ".join(sys.argv[2:])

init_image = Image.open(input_path).convert("RGB").resize((1024, 1024))

pipe = StableDiffusion3Img2ImgPipeline.from_pretrained(
    MODEL_ID, torch_dtype=DTYPE, token=HF_TOKEN
)
pipe = pipe.to(DEVICE)

# Generate at multiple strengths to show the effect
for strength in [0.3, 0.5, 0.8]:
    image = pipe(
        prompt=prompt,
        image=init_image,
        strength=strength,
        num_inference_steps=28,
        guidance_scale=3.5,
    ).images[0]

    out_path = f"{OUTPUT_DIR}/img2img_strength_{strength}.png"
    image.save(out_path)
    print(f"Saved (strength={strength}): {out_path}")
