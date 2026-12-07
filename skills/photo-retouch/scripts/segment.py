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
  "dilate": 45,    # optional: grow the target mask so no halo/shadow remains (px)
  "shadow": true   # optional: add each object's attached shadow (orange in the preview);
                   # or {"reach": 0.6, "dark": 0.8, "gap": 0.35}: how far it may run and how
                   # far from the object it may start (x the object's size), and how much
                   # darker than the ground around it must be (0.8 = 20% darker)
}
A text entry selects every instance that matches (all the birds, all the cables). Optional keys:
  "threshold": 0.4  minimum score of an instance (lower it if nothing is found)
  "box": [...]      keep only instances whose centre lies in this box (to pick one person)
  "touching": true  keep only instances that touch the other target entries: with "shadow",
                    the long shadows cast by the objects removed, not those of the railing
                    or the next bike ({"text": "shadow", "threshold": 0.4, "touching": true})
--model: SAM 1 checkpoint for box/point entries; default ViT-H if installed, else ViT-B.
Writes: mask.png (target, grown, minus protected), protect.png, shadow.png (with "shadow"),
mask_preview.jpg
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

# Reject unknown keys: a misspelt one ("points" for "pos") would otherwise be ignored silently
# and give a mask of something else.
TOP_KEYS = {"target", "protect", "close", "dilate", "shadow"}
ENTRY_KEYS = {"text", "threshold", "touching", "box", "pos", "neg"}
if "target" not in spec:
    sys.exit('spec.json needs a "target": {"target": [{"text": "the sailboat"}]}')
bad = sorted(set(spec) - TOP_KEYS)
if bad:
    sys.exit(f"unknown key(s) in spec.json: {bad}; valid: {sorted(TOP_KEYS)}")
for where in ("target", "protect"):
    items = spec.get(where, [])
    for p in items if isinstance(items, list) else [items]:
        bad = sorted(set(p) - ENTRY_KEYS)
        if bad:
            sys.exit(f"unknown key(s) in a {where} entry: {bad}; valid: {sorted(ENTRY_KEYS)} "
                     '(points are "pos": [[x, y], ...] and "neg": [[x, y], ...])')
        if not ({"text", "box", "pos"} & set(p)):
            sys.exit(f'a {where} entry needs "text", or a "box" and/or "pos" points: {p}')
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


def seg_text(p, near=None):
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
        if near is not None and not ((m > 0) & near).any():
            continue
        mask[m > 0] = 255
        kept.append(f"{score:.2f}@{[int(v) for v in box]}")
    if not kept and near is not None:
        return mask, f'"{p["text"]}": nothing touches the target (lower "threshold" to see more)'
    if not kept:
        sys.exit(f'nothing matches "{p["text"]}": the text must be in English; lower "threshold", '
                 'reword it, or use a box and points.')
    return mask, f'"{p["text"]}": {len(kept)} instance(s), score@box ' + " ".join(kept)


def seg(p, near=None):
    return seg_text(p, near) if "text" in p else seg_points(p)


target = np.zeros((H, W), np.uint8)
entries = spec["target"] if isinstance(spec["target"], list) else [spec["target"]]
for p in [p for p in entries if not p.get("touching")]:
    m, info = seg(p)
    target = np.maximum(target, m)
    print(f"target {info}")
# "touching" entries (a shadow) keep only the instances that reach the objects found above.
touching = [p for p in entries if p.get("touching")]
if touching:
    near = cv2.dilate(target, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))) > 0
    for p in touching:
        m, info = seg(p, near)
        target = np.maximum(target, m)
        print(f"target {info}")
protect = np.zeros((H, W), np.uint8)
for p in spec.get("protect", []):
    m, info = seg(p)
    protect = np.maximum(protect, m)
    print(f"protect {info}")



def add_shadows(target, reach, dark, gap):
    """Grow each object into the darker, same-hue region next to it (its shadow).

    For each blob of the target, the lit ground is the brighter half of the ring around it. A pixel
    is shadow if it is darker than dark x that ground and keeps its hue (unless near black). Dark
    pieces starting within gap x the blob's size are kept if they end within reach x that size;
    one that runs further (a shaded wall) only gives its part under the blob's lower half.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (0, 0), 2), cv2.COLOR_BGR2LAB).astype(np.float32)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats((target > 0).astype(np.uint8), connectivity=8)
    shadow = np.zeros((H, W), np.uint8)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 20:
            continue
        size = max(w, h)
        r = max(8, int(reach * size))
        X0, Y0, X1, Y1 = max(0, x - r), max(0, y - r), min(W, x + w + r), min(H, y + h + r)
        blob = lbl[Y0:Y1, X0:X1] == i
        others = (target[Y0:Y1, X0:X1] > 0) & ~blob
        dist = cv2.distanceTransform((~blob).astype(np.uint8), cv2.DIST_L2, 5)
        win = lab[Y0:Y1, X0:X1]
        ring = (dist > 3) & (dist < max(6, 0.35 * size)) & ~others
        if ring.sum() < 30:
            continue
        # The ring holds part of the shadow too: the brighter half is the lit background.
        ring_L = win[..., 0][ring]
        lit = ring & (win[..., 0] >= np.median(ring_L))
        ref = np.median(win[lit], axis=0)
        # A shadow keeps the ground's hue, except a deep one, which goes black whatever the ground.
        same_hue = np.abs(win[..., 1] - ref[1]) + np.abs(win[..., 2] - ref[2]) < 30
        cand = (win[..., 0] < dark * ref[0]) & (dist < r) & (same_hue | (win[..., 0] < 0.3 * ref[0]))
        # Drop texture specks (stains, joints) and cut thin links to unrelated dark areas.
        k = max(3, int(0.03 * size)) | 1
        cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
        # Split the candidates into pieces that start near the blob. A piece that runs past
        # reach (a shaded wall or pavement; the edge of the photo does not count) only gives its
        # part next to the blob, the contact shadow. A piece that starts away from the blob (a
        # parasol's shadow, seen from above) must be big enough not to be a stain.
        n_cc, cc, st, _ = cv2.connectedComponentsWithStats((cand & ~blob).astype(np.uint8), connectivity=8)
        near = (dist <= max(3, gap * size)) & ~others
        edge = dist >= r - 2
        if X0 > 0:
            edge[:, 0] = True
        if Y0 > 0:
            edge[0, :] = True
        if X1 < W:
            edge[:, -1] = True
        if Y1 < H:
            edge[-1, :] = True
        touching = set(np.unique(cc[dist <= 3]))
        open_ended = set(np.unique(cc[edge]))
        sel = np.zeros_like(blob)
        low = np.zeros_like(blob)
        low[y + h // 2 - Y0:, :] = True  # contact shadows lie under the object, not beside its top
        for c in set(np.unique(cc[near])) - {0}:
            piece = cc == c
            if c in open_ended:
                sel |= piece & (dist <= max(3, 0.1 * size)) & low
            elif c in touching or st[c, cv2.CC_STAT_AREA] >= 0.05 * area:
                sel |= piece
        shadow[Y0:Y1, X0:X1][sel] = 255
    return shadow


sh = spec.get("shadow")
if sh:
    sh = {} if sh is True else sh
    shadow = add_shadows(target, float(sh.get("reach", 0.6)), float(sh.get("dark", 0.8)),
                         float(sh.get("gap", 0.35)))
    shadow[protect > 0] = 0
    print(f"shadow adds {100 * (shadow > 0).sum() / max(1, (target > 0).sum()):.0f}% to the target")
    target = np.maximum(target, shadow)
else:
    shadow = None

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
if shadow is not None:
    cv2.imwrite(str(out / "shadow.png"), shadow)
over = bgr.copy()
over[mask > 0] = (0.45 * over[mask > 0] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
if shadow is not None:  # shadow part in orange, to check it
    sp = (shadow > 0) & (mask > 0)
    over[sp] = (0.45 * bgr[sp] + 0.55 * np.array([0, 160, 255])).astype(np.uint8)
over[protect > 0] = (0.6 * over[protect > 0] + 0.4 * np.array([255, 120, 0])).astype(np.uint8)
sc = min(1.0, 1200 / max(H, W))
cv2.imwrite(str(out / "mask_preview.jpg"), cv2.resize(over, None, fx=sc, fy=sc), [cv2.IMWRITE_JPEG_QUALITY, 85])
print(f"mask covers {100 * (mask > 0).mean():.1f}% of the image")
