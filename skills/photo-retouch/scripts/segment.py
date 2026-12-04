"""Segment a target (to remove/edit) and optional subjects to protect, with Segment Anything.

usage: segment.py <image> <spec.json> <out_dir> [--model vit_h|vit_b]

spec.json (all coordinates in full-resolution pixels). Each entry is either a box + points
(SAM 1) or a text description (SAM 3, if installed with install.py --sam3):
{
  "target":  {"box": [x0,y0,x1,y1], "pos": [[x,y],...], "neg": [[x,y],...]},
  "target":  {"text": "the woman"},                                  # or this, with SAM 3
  "target":  [{"text": "the woman"}, {"text": "her shadow"}],         # or a list: union
  "protect": [ {"box": [...], "pos": [...]}, {"text": "the bride"} ],  # optional
  "close": 41,     # optional: closing kernel to fill holes in the target mask (px)
  "dilate": 45     # optional: grow the target mask so no halo/shadow remains (px)
}
A text entry selects every instance that matches (all the birds, all the cables). Optional keys:
  "threshold": 0.4  minimum score of an instance (lower it if nothing is found)
  "box": [...]      keep only instances whose centre lies in this box (to pick one person)
--model: SAM 1 checkpoint for box/point entries; default ViT-H if installed, else ViT-B.
Writes: mask.png (target, grown, minus protected), protect.png, mask_preview.jpg
(target red, protected blue). Always look at mask_preview.jpg before going further.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SAM3_DIR, device, sam_checkpoint  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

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
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
dev = device()
_models = {}


def sam1():
    if "sam1" not in _models:
        from segment_anything import SamPredictor, sam_model_registry

        kind, ckpt = sam_checkpoint(a.model)
        sam = sam_model_registry[kind](checkpoint=str(ckpt))
        sam.to(dev)
        print(f"SAM {kind} on {dev}")
        pred = SamPredictor(sam)
        pred.set_image(rgb)
        _models["sam1"] = pred
    return _models["sam1"]


def sam3():
    if "sam3" not in _models:
        if not (SAM3_DIR / "model.safetensors").exists():
            sys.exit("a text prompt needs SAM 3, which is not installed (install.py --sam3). "
                     "Use a box and points instead.")
        import torch
        from PIL import Image
        from transformers import Sam3Model, Sam3Processor

        model = Sam3Model.from_pretrained(str(SAM3_DIR), torch_dtype=torch.float32).to(dev).eval()
        proc = Sam3Processor.from_pretrained(str(SAM3_DIR))
        with torch.no_grad():
            pix = proc(images=Image.fromarray(rgb), return_tensors="pt").pixel_values.to(dev)
            vision = model.get_vision_features(pixel_values=pix)
        print(f"SAM 3 on {dev}")
        _models["sam3"] = (model, proc, vision)
    return _models["sam3"]


def seg_points(p):
    pred = sam1()
    pos, neg = p.get("pos", []), p.get("neg", [])
    pts = np.array(pos + neg, dtype=np.float32) if pos or neg else None
    lab = np.array([1] * len(pos) + [0] * len(neg)) if pts is not None else None
    box = np.array(p["box"], dtype=np.float32) if "box" in p else None
    masks, scores, _ = pred.predict(point_coords=pts, point_labels=lab, box=box, multimask_output=True)
    i = int(np.argmax(scores))
    return masks[i].astype(np.uint8) * 255, f"score {scores[i]:.3f}"


def seg_text(p):
    import torch

    model, proc, vision = sam3()
    with torch.no_grad():
        t = proc(text=p["text"], return_tensors="pt").to(dev)
        out = model(vision_embeds=vision, input_ids=t.input_ids, attention_mask=t.attention_mask)
    r = proc.post_process_instance_segmentation(out, threshold=float(p.get("threshold", 0.4)),
                                                mask_threshold=0.5, target_sizes=[(H, W)])[0]
    mask = np.zeros((H, W), np.uint8)
    kept = []
    for m, box, score in zip(r["masks"].cpu().numpy(), r["boxes"].tolist(), r["scores"].tolist()):
        if "box" in p:
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            x0, y0, x1, y1 = p["box"]
            if not (x0 <= cx <= x1 and y0 <= cy <= y1):
                continue
        mask[m > 0] = 255
        kept.append(f"{score:.2f}@{[int(v) for v in box]}")
    if not kept:
        sys.exit(f'nothing matches "{p["text"]}": lower "threshold", reword it, or use a box and points.')
    return mask, f'"{p["text"]}": {len(kept)} instance(s), score@box ' + " ".join(kept)


def seg(p):
    return seg_text(p) if "text" in p else seg_points(p)


target = np.zeros((H, W), np.uint8)
for p in spec["target"] if isinstance(spec["target"], list) else [spec["target"]]:
    m, info = seg(p)
    target = np.maximum(target, m)
    print(f"target {info}")
protect = np.zeros((H, W), np.uint8)
for p in spec.get("protect", []):
    m, info = seg(p)
    protect = np.maximum(protect, m)
    print(f"protect {info}")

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
