"""Inpaint a mask with LaMa at a reduced scale, then composite into the full-resolution image.

usage: lama.py <image> <mask.png> <out_dir> [--protect protect.png] [--keep-green] [--feather 6]
               [--region x0,y0,x1,y1 ...] <scale> [<scale> ...]

- scale: 1/3 (0.333) for a big hole (a person), 1/6 (0.167) if 1/3 leaves a blob on a very big
  one; 0.5 for a thin or small object. Full resolution on a big hole gives a flat grey blob.
- --region: only process these crops (faster, more local context); default = whole image.
- --keep-green: drop green pixels (leaves) from the mask so foliage is kept.
Writes lama_s<N>.png per scale (N = round(1/scale)) and lama_s<N>_preview.jpg.
Runs on CUDA when available, otherwise on the CPU (LaMa does not run on Apple's MPS).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODELS, imread_or_exit  # noqa: E402

CKPT = MODELS / "torch" / "hub" / "checkpoints" / "big-lama.pt"
if not CKPT.exists():
    raise SystemExit(f"big-lama.pt missing in {CKPT.parent}. Run install.py first (see the skill's README).")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402


class LaMa:
    """big-lama TorchScript model (same pre/post-processing as IOPaint)."""

    def __init__(self, device):
        self.device = device
        self.model = torch.jit.load(str(CKPT), map_location="cpu").to(device).eval()

    @torch.no_grad()
    def __call__(self, rgb, mask):
        """rgb: HxWx3 uint8, mask: HxW uint8 (>0 = fill). Returns HxWx3 BGR uint8."""
        h, w = mask.shape
        ph, pw = -h % 8, -w % 8  # the network needs sides that are multiples of 8
        img = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="symmetric")
        m = np.pad(mask, ((0, ph), (0, pw)), mode="symmetric")
        img_t = torch.from_numpy(img.transpose(2, 0, 1).astype(np.float32) / 255)[None].to(self.device)
        m_t = torch.from_numpy((m > 0).astype(np.float32))[None, None].to(self.device)
        out = self.model(img_t, m_t)[0].permute(1, 2, 0).cpu().numpy()
        out = np.clip(out * 255, 0, 255).astype(np.uint8)[:h, :w]
        return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("mask")
ap.add_argument("out_dir")
ap.add_argument("scales", nargs="+", type=float)
ap.add_argument("--protect")
ap.add_argument("--keep-green", action="store_true")
ap.add_argument("--feather", type=float, default=6)
ap.add_argument("--region", action="append", default=[])
a = ap.parse_args()

USAGE = "lama.py <image> <mask.png> <out_dir> <scale> [<scale> ...]"
bgr = imread_or_exit(a.image, cv2.IMREAD_COLOR, "image", USAGE)
mask = imread_or_exit(a.mask, cv2.IMREAD_GRAYSCALE, "mask", USAGE)
H, W = mask.shape
protect = cv2.imread(a.protect, cv2.IMREAD_GRAYSCALE) if a.protect else np.zeros((H, W), np.uint8)
if a.keep_green:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    g = ((hsv[..., 0] >= 25) & (hsv[..., 0] <= 85) & (hsv[..., 1] >= 70)).astype(np.uint8)
    g = cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask[cv2.dilate(g, np.ones((7, 7), np.uint8)) > 0] = 0
mask[protect > 0] = 0
regions = [tuple(int(v) for v in r.split(",")) for r in a.region] or [(0, 0, W, H)]

dev = "cuda" if torch.cuda.is_available() else "cpu"
mm = LaMa(dev)
out_dir = Path(a.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
for s in a.scales:
    out = bgr.copy()
    for x0, y0, x1, y1 in regions:
        m = mask[y0:y1, x0:x1]
        if not m.any():
            continue
        crop = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        w, h = max(8, int((x1 - x0) * s)), max(8, int((y1 - y0) * s))
        small = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)
        ms = np.where(cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA) > 0, 255, 0).astype(np.uint8)
        res = mm(small, ms)  # returns BGR
        up = cv2.resize(res, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        al = cv2.GaussianBlur((m > 0).astype(np.float32), (0, 0), a.feather)[..., None]
        al[protect[y0:y1, x0:x1] > 0] = 0
        out[y0:y1, x0:x1] = np.clip(out[y0:y1, x0:x1] * (1 - al) + up * al, 0, 255).astype(np.uint8)
    tag = f"lama_s{round(1 / s)}"
    cv2.imwrite(str(out_dir / f"{tag}.png"), out)
    sc = min(1.0, 1200 / max(H, W))
    cv2.imwrite(str(out_dir / f"{tag}_preview.jpg"), cv2.resize(out, None, fx=sc, fy=sc),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("done", tag, f"({dev})", flush=True)
