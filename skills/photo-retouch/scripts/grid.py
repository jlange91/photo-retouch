"""Crop a region of an image and draw a labelled coordinate grid (full-resolution pixels).

usage: grid.py <image> <out.jpg> <x0> <y0> <x1> <y1> [step=100] [display_width=1000]
Read the output image to locate things in real pixel coordinates.
"""
import sys
import cv2

src, out = sys.argv[1], sys.argv[2]
x0, y0, x1, y1 = (int(v) for v in sys.argv[3:7])
step = int(sys.argv[7]) if len(sys.argv) > 7 else 100
disp = int(sys.argv[8]) if len(sys.argv) > 8 else 1000

img = cv2.imread(src, cv2.IMREAD_COLOR)
if img is None:
    sys.exit(f"cannot read {src}")
H, W = img.shape[:2]
x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
c = img[y0:y1, x0:x1].copy()
f = disp / max(1, c.shape[1])
c = cv2.resize(c, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
fs = 0.5
for gx in range((x0 // step + 1) * step, x1, step):
    X = int((gx - x0) * f)
    cv2.line(c, (X, 0), (X, c.shape[0]), (0, 0, 255), 1)
    cv2.putText(c, str(gx), (X + 2, 14), 0, fs, (0, 0, 255), 1)
for gy in range((y0 // step + 1) * step, y1, step):
    Y = int((gy - y0) * f)
    cv2.line(c, (0, Y), (c.shape[1], Y), (0, 0, 255), 1)
    cv2.putText(c, str(gy), (2, Y - 3), 0, fs, (0, 0, 255), 1)
cv2.imwrite(out, c, [cv2.IMWRITE_JPEG_QUALITY, 88])
print(f"image {W}x{H}; crop ({x0},{y0})-({x1},{y1}) shown at x{f:.3f}")
