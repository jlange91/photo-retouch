"""End-to-end smoke test on synthetic images: grid, SAM, LaMa, skin, finalize (+ SDXL, SAM 3 on demand).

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
elif what == "skinmake":
    H, W = 400, 600
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    shade = 25 * np.cos((xx - 300) / 300 * np.pi / 2)                  # volume: must survive
    skin = np.dstack([150 + shade, 170 + shade, 215 + shade]) + np.random.default_rng(0).normal(0, 3, (H, W, 3))
    cv2.imwrite(f"{d}/skin_clean.png", np.clip(skin, 0, 255).astype(np.uint8))
    img = skin.copy()
    img[np.hypot(xx - 100, yy - 100) < 7] += (-25, -45, 20)            # red spot
    dark = (np.abs(xx - 300) < 50) & (np.abs(yy - 100) < 20)
    img[dark] -= (0, 25, 35)                                              # dark patch, purplish
    band = (xx > 400) & (xx < 560) & (yy > 220) & (yy < 360)
    img[band] -= (12 * (1 + np.sin(yy[band] * 2 * np.pi / 6)))[:, None]  # horizontal lines, 6 px apart
    img[(np.abs(xx - 480) < 1) & band] -= 60                             # a thin vertical chain
    cv2.imwrite(f"{d}/skin.png", np.clip(img, 0, 255).astype(np.uint8))
    json.dump({"spots": [{"ellipse": [100, 100, 11, 11]}],
               "tone": [{"polygon": [[245, 75], [355, 75], [355, 125], [245, 125]], "ref": [250, 150, 350, 190]}],
               "lines": [{"polygon": [[395, 215], [565, 215], [565, 365], [395, 365]]}],
               "protect": [{"polyline": [[480, 210], [480, 370]]}]}, open(f"{d}/skin.json", "w"))
elif what == "skincheck":
    c = cv2.imread(f"{d}/skin_clean.png").astype(np.float32); o = cv2.imread(f"{d}/skin.png").astype(np.float32)
    r = cv2.imread(f"{d}/skin_70.png").astype(np.float32)
    def err(a, ys, xs): return float(np.abs(cv2.GaussianBlur(a, (0, 0), 2) - cv2.GaussianBlur(c, (0, 0), 2))[ys, xs].mean())
    spot, patch = (slice(93, 108), slice(93, 108)), (slice(85, 116), slice(260, 341))
    lines = (slice(240, 340), slice(420, 470))
    def ripple(a): return float(a[lines].mean(2).mean(1).std())
    print(json.dumps({"spot": [err(o, *spot), err(r, *spot)], "patch": [err(o, *patch), err(r, *patch)],
                      "lines": [ripple(o), ripple(r)],
                      "chain": [float(o[240:340, 478:483].mean() - o[240:340, 470:475].mean()),
                                float(r[240:340, 478:483].mean() - r[240:340, 470:475].mean())],
                      "volume": float(np.abs(r[200:212, 5:595].mean((0, 2)) - o[200:212, 5:595].mean((0, 2))).max()),
                      "outside": float(np.abs(r - o)[380:, :].max())}))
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
        return json.loads(run(probe, d, what).splitlines()[-1]) if not what.endswith("make") else run(probe, d, what)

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

    p("skinmake")
    run(SCRIPTS / "skin.py", f"{d}/skin.png", f"{d}/skin.json", d, "--strength", 0.7)
    r = p("skincheck")
    check("skin: spot healed", r["spot"][1] < 0.3 * r["spot"][0], f"(error {r['spot'][0]:.1f} -> {r['spot'][1]:.1f})")
    check("skin: dark patch lightened", r["patch"][1] < 0.6 * r["patch"][0], f"(error {r['patch'][0]:.1f} -> {r['patch'][1]:.1f})")
    check("skin: lines softened", r["lines"][1] < 0.6 * r["lines"][0], f"(ripple {r['lines'][0]:.1f} -> {r['lines'][1]:.1f})")
    check("skin: protected chain kept", abs(r["chain"][1]) > 0.8 * abs(r["chain"][0]), f"(contrast {r['chain'][0]:.0f} -> {r['chain'][1]:.0f})")
    check("skin: volume and the rest untouched", r["volume"] < 1.5 and r["outside"] == 0,
          f"(volume shift {r['volume']:.2f}, max change outside {r['outside']:.0f})")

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
