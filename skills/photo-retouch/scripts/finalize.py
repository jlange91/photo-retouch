"""Put an 8-bit edit back into the original file's bit depth, colour profile and metadata.

usage: finalize.py <original> <edited_8bit.png> <out_base>

The editing scripts read the original with OpenCV, which converts to 8 bits and DROPS the ICC
profile (Adobe RGB, Display P3...): an export straight from them looks duller. This script:
  - keeps the original's exact pixels (16-bit included) wherever the edit did not change them,
  - uses the edited pixels only where they differ,
  - re-embeds the original's ICC profile and EXIF (orientation reset, pixels are already upright),
  - writes <out_base>.png (original depth + profile: the master) and <out_base>-sRGB.jpg
    (converted to sRGB, quality 95, for sharing and apps that ignore profiles).
Works on macOS, Windows and Linux (Pillow + LittleCMS). Prints the mean difference outside the
edit as a check: it should be about 1-2/255 (JPEG noise).
"""
import io
import struct
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import imread_or_exit  # noqa: E402

USAGE = "finalize.py <original photo> <edited_8bit.png> <out_base>"

if len(sys.argv) != 4:
    sys.exit(__doc__)
orig_p, edit_p, base = sys.argv[1:4]

# IMREAD_COLOR applies the EXIF orientation like the editing scripts did; ANYDEPTH keeps 16 bits.
o = imread_or_exit(orig_p, cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH, "original", USAGE)
o8 = cv2.imread(orig_p, cv2.IMREAD_COLOR)  # the same 8-bit reading the edit started from
e = imread_or_exit(edit_p, cv2.IMREAD_COLOR, "edit", USAGE)
if o.shape[:2] != e.shape[:2]:
    sys.exit(f"size mismatch: original {o.shape[1]}x{o.shape[0]}, edit {e.shape[1]}x{e.shape[0]} "
             "(was the original cropped or rotated since?)")

changed = np.abs(e.astype(np.int32) - o8.astype(np.int32)).max(axis=2) > 0
if o.dtype == np.uint16:
    out = o.copy()
    out[changed] = e[changed].astype(np.uint16) * 257
else:
    o = o8
    out = o8.copy()
    out[changed] = e[changed]
print(f"edited pixels: {100 * changed.mean():.1f}%  depth: {o.dtype}")


def read_icc_and_exif(path):
    """ICC profile and EXIF of the original. Pillow cannot open every 16-bit TIFF, so fall back
    to reading the TIFF tags directly."""
    try:
        im = Image.open(path)
        exif = None
        if im.info.get("exif"):  # camera EXIF (JPEG, PNG, WebP); a TIFF's own tags are not EXIF
            exif = Image.Exif()
            exif.load(im.info["exif"])
        return im.info.get("icc_profile"), exif
    except Exception:
        pass
    with open(path, "rb") as f:
        data = f.read()
    if data[:2] not in (b"II", b"MM"):
        return None, None
    end = "<" if data[:2] == b"II" else ">"
    (ifd,) = struct.unpack(end + "I", data[4:8])
    (n,) = struct.unpack(end + "H", data[ifd:ifd + 2])
    for i in range(n):
        tag, typ, count, val = struct.unpack(end + "HHII", data[ifd + 2 + 12 * i: ifd + 14 + 12 * i])
        if tag == 34675:  # InterColorProfile
            raw = data[ifd + 10 + 12 * i: ifd + 14 + 12 * i]
            return (raw[:count] if count <= 4 else data[val:val + count]), None
    return None, None


icc, exif = read_icc_and_exif(orig_p)
exif_bytes = None
if exif:
    exif[0x0112] = 1  # Orientation: pixels are already upright
    exif_bytes = exif.tobytes()


def png_chunk(kind, payload):
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))


ok, png = cv2.imencode(".png", out)
if not ok:
    sys.exit("PNG encoding failed")
png = png.tobytes()
extra = b""
if icc:
    extra += png_chunk(b"iCCP", b"ICC Profile\x00\x00" + zlib.compress(icc))
if exif_bytes:
    extra += png_chunk(b"eXIf", exif_bytes[6:] if exif_bytes.startswith(b"Exif\x00\x00") else exif_bytes)
ihdr_end = 8 + 8 + 13 + 4  # signature + IHDR chunk; iCCP must come before IDAT
with open(base + ".png", "wb") as f:
    f.write(png[:ihdr_end] + extra + png[ihdr_end:])
print("embedded the original's ICC profile" if icc else "original has no ICC profile: treated as sRGB")

srgb = ImageCms.createProfile("sRGB")
src = ImageCms.ImageCmsProfile(io.BytesIO(icc)) if icc else None


def to_srgb(bgr8):
    im = Image.fromarray(cv2.cvtColor(bgr8, cv2.COLOR_BGR2RGB))
    if src is None:
        return im
    return ImageCms.profileToProfile(im, src, srgb, renderingIntent=1,  # relative colorimetric
                                     outputMode="RGB", flags=0x2000)  # 0x2000: black point compensation


out8 = out if out.dtype == np.uint8 else ((out.astype(np.uint32) + 128) // 257).astype(np.uint8)
jpg = to_srgb(out8)
kw = {"quality": 95, "icc_profile": ImageCms.ImageCmsProfile(srgb).tobytes()}
if exif_bytes:
    kw["exif"] = exif_bytes
jpg.save(base + "-sRGB.jpg", "JPEG", **kw)

# Check: original vs result, both converted to sRGB, outside the edited area.
a_ = np.asarray(to_srgb(o8)).astype(np.int32)
b_ = np.asarray(Image.open(base + "-sRGB.jpg").convert("RGB")).astype(np.int32)
keep = ~cv2.dilate(changed.astype(np.uint8), np.ones((61, 61), np.uint8)).astype(bool)
if keep.any():
    diff = np.abs(a_ - b_).max(axis=2)[keep]
    print(f"outside the edit: mean diff {diff.mean():.2f}/255, p99 {np.percentile(diff, 99):.0f} (JPEG noise ~1-2)")
print("wrote", base + ".png", "and", base + "-sRGB.jpg")
