import os
import torch


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_dtype(device=None):
    if device is None:
        device = get_device()
    if device == "cuda":
        return torch.bfloat16
    if device == "mps":
        return torch.float16
    return torch.float32


def get_hf_token():
    """Read HF token from env var or ~/.huggingface/token file."""
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    token_path = os.path.expanduser("~/.huggingface/token")
    if os.path.exists(token_path):
        with open(token_path) as f:
            return f.read().strip()
    token_path = os.path.expanduser("~/.cache/huggingface/token")
    if os.path.exists(token_path):
        with open(token_path) as f:
            return f.read().strip()
    return None


DEVICE = get_device()
DTYPE = get_dtype(DEVICE)
HF_TOKEN = get_hf_token()
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
