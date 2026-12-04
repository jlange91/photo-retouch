"""Segment a target (to remove/edit) and optional subjects to protect, with Segment Anything.

usage: segment.py <image> <spec.json> <out_dir> [--model vit_h|vit_b]

spec.json (all coordinates in full-resolution pixels):
{
  "target":  {"box": [x0,y0,x1,y1], "pos": [[x,y],...], "neg": [[x,y],...]},
  "protect": [ {"box": [...], "pos": [...], "neg": [...]}, ... ],   # optional
  "close": 41,     # optional: closing kernel to fill holes in the target mask (px)
  "dilate": 45     # optional: grow the target mask so no halo/shadow remains (px)
}
--model: default is ViT-H if installed (most precise), else ViT-B (lighter).
Writes: mask.png (target, grown, minus protected), protect.png, mask_preview.jpg
(target red, protected blue). Always look at mask_preview.jpg before going further.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import device, sam_checkpoint  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from segment_anything import sam_model_registry, SamPredictor  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("spec")
ap.add_argument("out_dir")
ap.add_argument("--model", choices=["vit_h", "vit_b"])
a = ap.parse_args()

spec = json.load(open(a.spec))
bgr = cv2.imread(a.image, cv2.IMREAD_COLOR)
if bgr is None:
    sys.exit(f"cannot read {a.image}")
H, W = bgr.shape[:2]

kind, ckpt = sam_checkpoint(a.model)
dev = device()
sam = sam_model_registry[kind](checkpoint=str(ckpt))
sam.to(dev)
print(f"SAM {kind} on {dev}")
pred = SamPredictor(sam)
pred.set_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def seg(p):
    pos, neg = p.get("pos", []), p.get("neg", [])
    pts = np.array(pos + neg, dtype=np.float32) if pos or neg else None
    lab = np.array([1] * len(pos) + [0] * len(neg)) if pts is not None else None
    box = np.array(p["box"], dtype=np.float32) if "box" in p else None
    masks, scores, _ = pred.predict(point_coords=pts, point_labels=lab, box=box, multimask_output=True)
    i = int(np.argmax(scores))
    return masks[i].astype(np.uint8) * 255, float(scores[i])


target, s = seg(spec["target"])
print(f"target score {s:.3f}")
protect = np.zeros((H, W), np.uint8)
for p in spec.get("protect", []):
    m, s = seg(p)
    protect = np.maximum(protect, m)
    print(f"protect score {s:.3f}")

k = int(spec.get("close", 41))
if k:
    target = cv2.morphologyEx(target, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
d = int(spec.get("dilate", 45))
if d:
    target = cv2.dilate(target, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
mask = np.where(protect > 0, 0, target).astype(np.uint8)

out = Path(a.out_dir)
cv2.imwrite(str(out / "mask.png"), mask)
cv2.imwrite(str(out / "protect.png"), protect)
over = bgr.copy()
over[mask > 0] = (0.45 * over[mask > 0] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
over[protect > 0] = (0.6 * over[protect > 0] + 0.4 * np.array([255, 120, 0])).astype(np.uint8)
sc = min(1.0, 1200 / max(H, W))
cv2.imwrite(str(out / "mask_preview.jpg"), cv2.resize(over, None, fx=sc, fy=sc), [cv2.IMWRITE_JPEG_QUALITY, 85])
print(f"mask covers {100 * (mask > 0).mean():.1f}% of the image")
