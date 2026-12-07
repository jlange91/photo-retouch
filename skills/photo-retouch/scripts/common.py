"""Shared paths and device selection for the photo-retouch scripts.

Models live outside the skill, in PHOTO_RETOUCH_HOME (default: ~/.cache/photo-retouch):
  env/                                  Python virtual environment (created by install.py)
  models/sam_vit_h.pth | sam_vit_b.pth  Segment Anything checkpoints
  models/torch/hub/checkpoints/big-lama.pt
  models/hf/                            Hugging Face cache holding SDXL inpainting
  models/sam3/                          SAM 3 (optional, text prompts), from install.py --sam3
  models/flux2-klein-4b/                FLUX.2 [klein] 4B (optional generator), install.py --gen flux

PHOTO_RETOUCH_DEVICE=cpu|mps|cuda forces a device (for testing).
"""
import os
from pathlib import Path

HOME = Path(os.environ.get("PHOTO_RETOUCH_HOME", Path.home() / ".cache" / "photo-retouch")).expanduser()
MODELS = HOME / "models"

SDXL_REPO = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
SDXL_REVISION = "115134f363124c53c7d878647567d04daf26e41e"
SAM3_DIR = MODELS / "sam3"
FLUX_DIR = MODELS / "flux2-klein-4b"


def imread_or_exit(path, flags, name, usage):
    """cv2.imread, or exit naming the argument, the path and why it could not be read."""
    import cv2

    img = cv2.imread(str(path), flags)
    if img is not None:
        return img
    p = Path(path)
    why = ("no such file" if not p.exists() else "it is a folder, not an image" if p.is_dir()
           else "not a readable image")
    raise SystemExit(f"cannot read {name}: {path} ({why})\nexpected: {usage}")


def device():
    """Best available torch device: CUDA (Nvidia), then MPS (Apple Silicon), then CPU."""
    import torch

    if os.environ.get("PHOTO_RETOUCH_DEVICE"):
        return os.environ["PHOTO_RETOUCH_DEVICE"]
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def cuda_vram_gb():
    import torch

    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / 1024**3


def sam_checkpoint(prefer=None):
    """Return (model_type, path) of an installed SAM checkpoint: ViT-H if present, else ViT-B."""
    order = [prefer] if prefer else ["vit_h", "vit_b"]
    for kind in order:
        p = MODELS / f"sam_{kind}.pth"
        if p.exists():
            return kind, p
    raise SystemExit(f"No SAM checkpoint in {MODELS}. Run install.py first (see the skill's README).")
