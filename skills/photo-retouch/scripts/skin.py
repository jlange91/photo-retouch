"""Retouch skin without AI: remove spots, lighten dark circles, soften wrinkles. Keeps the skin grain.

usage: skin.py <image> <spec.json> <out_dir> [--strength 0.5 0.7 ...]

Generative and inpainting models are the wrong tool on skin: LaMa copies the redness or shadow
next to a spot back into it, and a generator changes the person. This script uses the
retoucher's frequency separation instead: it corrects the colour and the shading (low
frequencies) and keeps the fine texture (pores, hairs, grain), so the skin never looks smoothed.

spec.json (coordinates in full-resolution pixels; every key is optional):
{
  "spots":  [{"ellipse": [cx, cy, rx, ry, angle_deg]}, ...],
  "tone":   [{"polygon": [[x, y], ...], "ref": [x0, y0, x1, y1]}, ...],
  "lines":  [{"polygon": [[x, y], ...], "size": 2.5}, ...],
  "protect": [{"polyline": [[x, y], ...], "width": 2}, {"polygon": [...]}, {"ellipse": [...]}]
}
Each entry takes its shape from "ellipse", "polygon" or "mask" (a PNG, white = area), and may
set its own "strength" (0-1).

- spots: a pimple, a red mark, a small brown spot. Its colour is replaced by the colour of the
  skin around it, ignoring dark neighbours (nostril, lips, eye); its relief is reduced by
  "flatten" (default 0.3). Ellipse ~1.5x the visible spot. Always full strength.
- tone: dark circles, a red or purple patch. The area's colour and brightness are pulled toward
  those of the "ref" box: healthy skin of the same face, next to the area (the cheek below the
  eye, not the side of the face in shadow). Only lightens, never darkens. 0.6 = clearly lighter
  but still natural; 1.0 erases all shading and looks retouched.
- lines: neck lines, crow's feet, forehead lines, crepey skin. Smooths across the lines,
  following their local direction; the volume (shapes larger than ~2*size px) and the detail
  along the lines are kept. "size" = the width of a line in px (default 2.5; ~1.5 on a small
  face, 4+ on a 6000 px close-up). 0.5 = softened, 0.7 = nearly gone, 1.0 looks brushed.
- protect: jewellery (necklace chains, earrings), hair, glasses frames, eyelashes. Lines narrower
  than `size` crossing the wrinkles are already mostly kept; protect a chain that runs along the
  wrinkles, and any pendant.

--strength: one output per value, for every tone/lines entry without its own "strength"
(default 0.6). Writes skin_<NN>.png (NN = strength x 100), skin_preview.jpg (spots red,
tone blue, lines green, protect yellow) and skin_compare.jpg (original and each output, cropped
to the edited area, enlarged). Finalize with finalize.py as usual.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("image")
ap.add_argument("spec")
ap.add_argument("out_dir")
ap.add_argument("--strength", type=float, nargs="+", default=[0.6])
a = ap.parse_args()

img = cv2.imread(a.image, cv2.IMREAD_COLOR)
if img is None:
    raise SystemExit(f"cannot read {a.image}")
spec = json.loads(Path(a.spec).read_text())
unknown = set(spec) - {"spots", "tone", "lines", "protect"}
if unknown:
    raise SystemExit(f"unknown spec keys: {sorted(unknown)} (use spots, tone, lines, protect)")
out_dir = Path(a.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
H, W = img.shape[:2]


def G(x, s):
    return cv2.GaussianBlur(x, (0, 0), s)


def shape_mask(e):
    """uint8 HxW mask (0/255) from an entry's ellipse, polygon, polyline or mask."""
    m = np.zeros((H, W), np.uint8)
    if "ellipse" in e:
        cx, cy, rx, ry, *ang = e["ellipse"]
        cv2.ellipse(m, (round(cx), round(cy)), (max(1, round(rx)), max(1, round(ry))),
                    ang[0] if ang else 0, 0, 360, 255, -1)
    elif "polygon" in e:
        cv2.fillPoly(m, [np.round(np.array(e["polygon"])).astype(np.int32)], 255)
    elif "polyline" in e:
        cv2.polylines(m, [np.round(np.array(e["polyline"])).astype(np.int32)], False, 255,
                      max(1, round(e.get("width", 2))))
    elif "mask" in e:
        mm = cv2.imread(str(Path(a.spec).parent / e["mask"]), 0)
        if mm is None or mm.shape != (H, W):
            raise SystemExit(f"mask {e['mask']} missing or not {W}x{H}")
        m[mm > 127] = 255
    else:
        raise SystemExit(f"entry without ellipse/polygon/polyline/mask: {e}")
    if not m.any():
        raise SystemExit(f"entry is empty or outside the image: {e}")
    return m


def to_lab(bgr8):
    return cv2.cvtColor(bgr8.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def to_bgr8(lab):
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR) * 255 + 0.5, 0, 255).astype(np.uint8)


def extent(m):
    """Short side of the mask's bounding box, in px."""
    ys, xs = np.nonzero(m)
    return max(1, min(xs.max() - xs.min(), ys.max() - ys.min()) + 1)


protect = np.zeros((H, W), np.uint8)
for e in spec.get("protect", []):
    protect |= shape_mask(e)
keep = 1 - np.clip(G(cv2.dilate(protect, np.ones((3, 3))).astype(np.float32) / 255, 1.2) * 1.5, 0, 1)


def heal_spots(lab):
    """Each spot takes the low-frequency colour of the skin around it; its texture is kept."""
    for e in spec.get("spots", []):
        m = shape_mask(e)
        r = extent(m) / 2
        s = (m > 0).astype(np.float32)
        low = G(lab, max(1.0, 0.25 * r))
        ring = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (round(4 * r) | 1,) * 2)) & ~m
        ref_l = np.median(lab[..., 0][ring > 0])
        # skin around the spot, without dark neighbours (nostril, lips, lashes) that would grey it
        ok = (1 - s) * cv2.erode((low[..., 0] > ref_l - 20).astype(np.uint8), np.ones((5, 5))).astype(np.float32)
        sig = max(4.0, 0.9 * r)
        sur = G(low * ok[..., None], sig) / np.maximum(G(ok, sig), 1e-4)[..., None]
        ms = (G(cv2.dilate(s, np.ones((3, 3))), max(1.0, 0.25 * r)) * keep)[..., None]
        flat = e.get("flatten", 0.3)
        lab = sur * ms + low * (1 - ms) + (lab - low) * (1 - flat * ms)
    return lab


def even_tone(lab, strength):
    """Pull the area's low frequencies toward the reference skin (lighten only)."""
    for e in spec.get("tone", []):
        if "ref" not in e:
            raise SystemExit(f"tone entry needs a 'ref' box of healthy skin: {e}")
        m = shape_mask(e)
        k = strength if "strength" not in e else e["strength"]
        sig = max(2.0, 0.09 * extent(m))
        x0, y0, x1, y1 = (round(v) for v in e["ref"])
        ref = lab[max(0, y0):y1, max(0, x0):x1].reshape(-1, 3)
        if not len(ref):
            raise SystemExit(f"ref box is empty or outside the image: {e['ref']}")
        ref = ref.mean(0)
        low = G(lab, sig)
        d = ref - low
        d[..., 0] = np.maximum(d[..., 0], 0)
        mf = m.astype(np.float32) / 255
        d = G(d * mf[..., None], sig)
        w = G(cv2.dilate(mf, np.ones((5, 5))), 1.2 * sig) * keep * k
        lab = lab + w[..., None] * d
    return lab


def line_kernel(theta, sig):
    n = int(np.ceil(3 * sig))
    k = np.zeros((2 * n + 1, 2 * n + 1), np.float32)
    for t in np.linspace(-n, n, 8 * n + 1):
        k[round(n + t * np.sin(theta)), round(n + t * np.cos(theta))] += np.exp(-t * t / (2 * sig * sig))
    return k / k.sum()


def soften_lines(lab, strength):
    """Blur the detail band across the local line direction (structure tensor), not along it."""
    for e in spec.get("lines", []):
        m = shape_mask(e)
        k = strength if "strength" not in e else e["strength"]
        size = float(e.get("size", 2.5))
        low = G(lab, 2 * size)
        det = lab - low
        L = G(lab[..., 0], 0.4 * size)
        gx, gy = cv2.Sobel(L, cv2.CV_32F, 1, 0), cv2.Sobel(L, cv2.CV_32F, 0, 1)
        jxx, jyy, jxy = G(gx * gx, 1.6 * size), G(gy * gy, 1.6 * size), G(gx * gy, 1.6 * size)
        normal = 0.5 * np.arctan2(2 * jxy, jxx - jyy)        # gradient direction = across the lines
        coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)
        angles = np.deg2rad(np.arange(-90, 90, 15))
        dist = np.stack([np.abs((normal - t + np.pi / 2) % np.pi - np.pi / 2) for t in angles])
        pick = np.argmin(dist, 0)
        sm = np.empty_like(det)
        ys, xs = np.nonzero(cv2.dilate(m, np.ones((15, 15))))
        y0, y1, x0, x1 = max(0, ys.min() - 20), ys.max() + 21, max(0, xs.min() - 20), xs.max() + 21
        for i, t in enumerate(angles):
            b = cv2.filter2D(det[y0:y1, x0:x1], -1, line_kernel(t, size))
            sel = pick[y0:y1, x0:x1] == i
            sm[y0:y1, x0:x1][sel] = b[sel]
        w = G(m.astype(np.float32) / 255, 1.6 * size) * keep * k * np.clip(coh * 1.6, 0.3, 1)
        w = np.stack([w, 0.7 * w, 0.7 * w], -1)
        roi = (slice(y0, y1), slice(x0, x1))
        lab[roi] = lab[roi] - w[roi] * (det[roi] - sm[roi])
    return lab


if not any(spec.get(k) for k in ("spots", "tone", "lines")):
    raise SystemExit("nothing to do: give spots, tone or lines in the spec")

base = heal_spots(to_lab(img))
outs = []
for st in a.strength:
    out = to_bgr8(soften_lines(even_tone(base.copy(), st), st))
    name = f"skin_{round(st * 100):02d}.png"
    cv2.imwrite(str(out_dir / name), out)
    changed = (np.abs(out.astype(int) - img.astype(int)).max(2) > 2).mean() * 100
    print(f"wrote {name} (strength {st}, {changed:.2f}% of pixels changed)")
    outs.append((f"{st:g}", out))

# preview of the areas, and a before/after sheet of the edited region
prev = img.copy()
areas = np.zeros((H, W), np.uint8)
for key, col in (("lines", (0, 200, 0)), ("tone", (255, 120, 0)), ("spots", (0, 0, 255)), ("protect", (0, 230, 255))):
    for e in spec.get(key, []):
        m = shape_mask(e) > 0
        prev[m] = (prev[m] * 0.5 + np.array(col) * 0.5).astype(np.uint8)
        if key != "protect":
            areas |= m.astype(np.uint8)
    for e in spec.get(key, []) if key == "tone" else []:
        x0, y0, x1, y1 = (round(v) for v in e["ref"])
        cv2.rectangle(prev, (x0, y0), (x1, y1), (255, 255, 255), 1)
ys, xs = np.nonzero(areas)
pad = max(20, round(0.25 * max(np.ptp(xs), np.ptp(ys))))
y0, y1, x0, x1 = max(0, ys.min() - pad), min(H, ys.max() + pad), max(0, xs.min() - pad), min(W, xs.max() + pad)
f = min(4.0, max(1.0, 700 / max(1, x1 - x0)))


def tile(im, label):
    t = cv2.resize(im[y0:y1, x0:x1], None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    cv2.putText(t, label, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(t, label, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return t


cv2.imwrite(str(out_dir / "skin_preview.jpg"), tile(prev, "areas"), [cv2.IMWRITE_JPEG_QUALITY, 90])
tiles = [tile(img, "original")] + [tile(o, f"strength {s}") for s, o in outs]
cols = len(tiles) if len(tiles) <= 3 else 2
blank = [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
rows = [np.hstack((tiles + blank)[i:i + cols]) for i in range(0, len(tiles), cols)]
cv2.imwrite(str(out_dir / "skin_compare.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
print(f"wrote skin_preview.jpg and skin_compare.jpg (area {x0},{y0}-{x1},{y1}, x{f:.1f})")
