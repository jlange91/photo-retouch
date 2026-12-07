"""End-to-end smoke test on synthetic images: grid, SAM, LaMa, finalize (+ SDXL, SAM 3 on demand).

usage: python tests/smoke_test.py [--home DIR] [--sdxl] [--flux] [--sam3]

Runs every script with the installed environment's Python (from install.py), exactly as the
skill does, and checks the results numerically. Needs a lite install at least
(install.py --lite --sam vit_b is enough). Exit code 0 = all checks passed.
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "skills" / "photo-retouch"
SCRIPTS = ROOT / "scripts"

ap = argparse.ArgumentParser()
ap.add_argument("--home", type=Path,
                default=Path(os.environ.get("PHOTO_RETOUCH_HOME", Path.home() / ".cache/photo-retouch")))
ap.add_argument("--sdxl", action="store_true", help="also run one SDXL generation (needs a full install)")
ap.add_argument("--flux", action="store_true", help="also run one FLUX.2 generation (install.py --gen flux)")
ap.add_argument("--sam3", action="store_true", help="also select by text with SAM 3 (install.py --sam3)")
a = ap.parse_args()
home = a.home.expanduser().resolve()
py = home / "env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
if not py.exists():
    sys.exit(f"no environment in {home}: run install.py first")
env = {**os.environ, "PHOTO_RETOUCH_HOME": str(home)}
failures = []


def run(*args):
    cmd = [str(py), "-I", *map(str, args)]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    out = (r.stdout + r.stderr).strip()
    print(f"$ {Path(str(args[0])).name} ... (exit {r.returncode})")
    print("  " + "\n  ".join(line for line in out.splitlines() if "warn" not in line.lower())[-1500:])
    if r.returncode:
        sys.exit(f"FAILED: {' '.join(map(str, args))}")
    return out


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        failures.append(name)


# The checks themselves run inside the environment (numpy, cv2, Pillow live there).
PROBE = r'''
import sys, json, cv2, numpy as np
from PIL import Image, ImageCms
d = sys.argv[1]; what = sys.argv[2]
if what == "make":
    H, W = 900, 1200
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    bg = np.dstack([90 + 80 * xx / W, 140 + 60 * yy / H, 200 - 70 * xx / W]).astype(np.uint8)  # BGR gradient
    cv2.imwrite(f"{d}/clean.png", bg)
    img = bg.copy()
    cv2.circle(img, (700, 450), 120, (30, 30, 160), -1)  # the "object" to remove
    cv2.imwrite(f"{d}/photo.png", img)
    img16 = img.astype(np.uint16) * 257 + 100
    cv2.imwrite(f"{d}/photo16.tif", img16)
    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    sideways = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).transpose(Image.Transpose.ROTATE_90) \
        if hasattr(Image, "Transpose") else Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).transpose(Image.ROTATE_90)
    ex = Image.Exif(); ex[0x0112] = 6; ex[0x010F] = "SmokeCam"
    sideways.save(f"{d}/rotated.jpg", quality=95, icc_profile=srgb, exif=ex.tobytes())
    json.dump({"target": {"box": [560, 310, 840, 590], "pos": [[700, 450]]}, "dilate": 15, "close": 0},
              open(f"{d}/spec.json", "w"))
    json.dump({"target": {"text": "red circle"}, "dilate": 15, "close": 0}, open(f"{d}/spec3.json", "w"))
elif what == "mask":
    m = cv2.imread(f"{d}/mask.png", 0) > 0
    gt = np.zeros_like(m); cv2.circle(gt.view(np.uint8), (700, 450), 120, 1, -1); gt = gt.astype(bool)
    print(json.dumps({"covers_object": float((m & gt).sum() / gt.sum()), "outside_extra": float((m & ~gt).sum() / gt.sum())}))
elif what == "lama":
    out = cv2.imread(f"{d}/lama_s2.png").astype(int); clean = cv2.imread(f"{d}/clean.png").astype(int)
    gt = np.zeros(out.shape[:2], np.uint8); cv2.circle(gt, (700, 450), 110, 1, -1); gt = gt.astype(bool)
    print(json.dumps({"err_in_hole": float(np.abs(out - clean)[gt].mean())}))
elif what == "final16":
    m = cv2.imread(f"{d}/f16.png", cv2.IMREAD_UNCHANGED)
    print(json.dumps({"dtype": str(m.dtype), "shape": list(m.shape)}))
elif what == "finaljpg":
    res = {}
    for f in ("rot.png", "rot-sRGB.jpg"):
        im = Image.open(f"{d}/{f}")
        res[f] = {"size": list(im.size), "icc": bool(im.info.get("icc_profile")),
                  "orientation": im.getexif().get(0x0112), "make": im.getexif().get(0x010F)}
    up = cv2.imread(f"{d}/rot.png"); src = cv2.imread(f"{d}/photo.png")
    res["upright_err"] = float(np.abs(up.astype(int) - src.astype(int))[:, :500].mean())
    print(json.dumps(res))
'''

import json  # noqa: E402

with tempfile.TemporaryDirectory() as d:
    probe = Path(d) / "probe.py"
    probe.write_text(PROBE)

    def p(what):
        return json.loads(run(probe, d, what).splitlines()[-1]) if what != "make" else run(probe, d, what)

    p("make")
    chk = subprocess.run([sys.executable, str(ROOT / "install.py"), "--check", "--home", str(home)],
                         capture_output=True, text=True).stdout
    print(chk)
    check("--check recommends an install for this machine",
          "recommended for this machine" in chk and "python3 install.py" in chk)

    run(SCRIPTS / "grid.py", f"{d}/photo.png", f"{d}/grid.jpg", 0, 0, 1200, 900, 100)
    check("grid image written", (Path(d) / "grid.jpg").stat().st_size > 10_000)

    run(SCRIPTS / "segment.py", f"{d}/photo.png", f"{d}/spec.json", d)
    r = p("mask")
    check("SAM selects the object", r["covers_object"] > 0.95, f"(covers {r['covers_object']:.1%})")
    check("SAM mask stays tight", r["outside_extra"] < 0.6, f"(extra {r['outside_extra']:.1%})")

    if a.sam3:
        Path(d, "sam3").mkdir()
        run(SCRIPTS / "segment.py", f"{d}/photo.png", f"{d}/spec3.json", f"{d}/sam3")
        r = json.loads(run(probe, f"{d}/sam3", "mask").splitlines()[-1])
        check("SAM 3 selects the object from text", r["covers_object"] > 0.95, f"(covers {r['covers_object']:.1%})")
        check("SAM 3 mask stays tight", r["outside_extra"] < 0.6, f"(extra {r['outside_extra']:.1%})")

    run(SCRIPTS / "lama.py", f"{d}/photo.png", f"{d}/mask.png", d, 0.5)
    r = p("lama")
    check("LaMa erases the object", r["err_in_hole"] < 25, f"(mean error vs clean background {r['err_in_hole']:.1f}/255)")

    out = run(SCRIPTS / "finalize.py", f"{d}/photo16.tif", f"{d}/lama_s2.png", f"{d}/f16")
    r = p("final16")
    check("finalize keeps 16 bits", r["dtype"] == "uint16", f"({r['dtype']})")
    diff = float(out.split("mean diff ")[1].split("/")[0])
    check("finalize leaves the rest untouched", diff < 3, f"(mean diff outside edit {diff}/255)")

    run(SCRIPTS / "finalize.py", f"{d}/rotated.jpg", f"{d}/photo.png", f"{d}/rot")
    r = p("finaljpg")
    for f in ("rot.png", "rot-sRGB.jpg"):
        check(f"{f}: ICC profile kept", r[f]["icc"])
        check(f"{f}: EXIF kept, orientation reset", r[f]["make"] == "SmokeCam" and r[f]["orientation"] == 1,
              f"(make={r[f]['make']}, orientation={r[f]['orientation']})")
    check("rotated JPEG comes out upright", r["upright_err"] < 6, f"(error {r['upright_err']:.1f}/255)")

    if a.sdxl:
        run(SCRIPTS / "sdxl_fill.py", f"{d}/photo.png", f"{d}/lama_s2.png", f"{d}/mask.png", d,
            "--prompt", "smooth colour gradient", "--seeds", "1", "--steps", "4")
        check("SDXL wrote a result", (Path(d) / "sdxl_st90_seed1.png").exists())
    if a.flux:
        run(SCRIPTS / "generate.py", f"{d}/photo.png", f"{d}/lama_s2.png", f"{d}/mask.png", d, "--model", "flux",
            "--prompt", "smooth colour gradient", "--seeds", "1", "--steps", "2", "--mp", "0.25")
        check("FLUX.2 wrote a result", (Path(d) / "flux_st100_seed1.png").exists())

print()
if failures:
    sys.exit(f"{len(failures)} check(s) failed: {', '.join(failures)}")
print("all checks passed")
