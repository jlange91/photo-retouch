#!/usr/bin/env python3
"""Install or check the photo-retouch environment and models.

usage:
  python3 install.py --check            report hardware and what is installed (downloads nothing)
  python3 install.py                    full install: SAM ViT-H + LaMa + SDXL inpainting (~10 GB)
  python3 install.py --lite             no SDXL: small removals only (~3.5 GB)
  python3 install.py --sam vit_b        lighter SAM model (0.4 GB instead of 2.6 GB)
  python3 install.py --sam3             also install SAM 3 (3.4 GB): select by description ("the
                                        woman's shadow"). Needs a Hugging Face account that has
                                        accepted Meta's conditions on huggingface.co/facebook/sam3
  python3 install.py --torch-index URL   Windows + Nvidia: CUDA build of torch (URL from pytorch.org)
  python3 install.py --home DIR         install somewhere else (then set PHOTO_RETOUCH_HOME=DIR)

Everything goes in PHOTO_RETOUCH_HOME (default ~/.cache/photo-retouch). Downloads come only
from the models' official sources and are checked against SHA-256 checksums (SDXL is pinned
to a fixed commit). Running it again resumes or skips what is already there.
Needs Python 3.10-3.12, or uv (https://docs.astral.sh/uv/), which fetches Python 3.11 itself.
"""
import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SDXL_REPO = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
SDXL_REVISION = "115134f363124c53c7d878647567d04daf26e41e"
SDXL_PATTERNS = ["*.json", "*.txt", "*.fp16.safetensors"]
SDXL_GB = 6.5
ENV_GB = 2.0  # torch and dependencies (more on Linux, where torch bundles CUDA)

FILES = {
    "sam_vit_h": ("models/sam_vit_h.pth",
                  "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
                  "a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e", 2564550879),
    "sam_vit_b": ("models/sam_vit_b.pth",
                  "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
                  "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912", 375042383),
    "lama": ("models/torch/hub/checkpoints/big-lama.pt",
             "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt",
             "344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9", 205669692),
}


# Hugging Face repositories downloaded file by file, at a pinned revision, each file checked
# against its SHA-256 (same resumable downloader as the files above).
REPOS = {
    "sam3": {
        "dir": "models/sam3", "repo": "facebook/sam3", "gated": True,
        "revision": "3c879f39826c281e95690f02c7821c4de09afae7",
        "files": [
            ("LICENSE", "bec48f70bd37bf8280a9d1ebf01642d26086f6122ba735baa08fe03c5a6e7448", 7352),
            ("config.json", "4616385e4b21f2e5e22c875b65679185cbccfa95de42542b9166f7dc3d57160f", 25843),
            ("merges.txt", "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a", 524619),
            ("processor_config.json", "6420cf2671fa9309ea95bc0144a8b9861666d1c5f43c8db09e410dacda974fce", 1712),
            ("special_tokens_map.json", "2cdb3b8331a60c92fc1e55a13e9fd61fd2293c5a51275fdcccd62b780052530e", 588),
            ("tokenizer.json", "6d9109cc838977f3ca94a379eec36aecc7c807e1785cd729660ca2fc0171fb35", 3642073),
            ("tokenizer_config.json", "39670ad98457fe8f14ca59f6bb74591e9fc850974380a63993e5b8ffc865baa2", 799),
            ("vocab.json", "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363", 862328),
            ("model.safetensors", "6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a", 3439938512),
        ],
    },
}


def repo_gb(key):
    return sum(size for *_x, size in REPOS[key]["files"]) / 1024**3


def repo_present(home, key):
    return all((home / REPOS[key]["dir"] / f).exists() for f, *_x in REPOS[key]["files"])


def hf_token():
    """The user's own Hugging Face token (from `hf auth login` or HF_TOKEN), never our HF_HOME."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    base = Path(os.environ.get("HF_HOME") or Path.home() / ".cache/huggingface")
    f = Path(os.environ.get("HF_TOKEN_PATH") or base / "token")
    return f.read_text().strip() if f.exists() else None


def get_repo(home, key):
    r = REPOS[key]
    token = hf_token() if r["gated"] else None
    if r["gated"] and not token:
        sys.exit(f"{r['repo']} is gated: accept its conditions on https://huggingface.co/{r['repo']},\n"
                 f"then log in with `hf auth login` (or set HF_TOKEN) and run this again.")
    print(f"{key}: {len(r['files'])} files, {repo_gb(key):.1f} GB, "
          f"from huggingface.co/{r['repo']} at {r['revision'][:10]}", flush=True)
    for f, digest, size in r["files"]:
        url = f"https://huggingface.co/{r['repo']}/resolve/{r['revision']}/{f}"
        download(url, home / r["dir"] / f, digest, size, token=token, quiet=size < 50_000_000)


def env_python(home):
    return home / "env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def sdxl_present(home):
    snap = home / "models/hf/hub" / ("models--" + SDXL_REPO.replace("/", "--")) / "snapshots" / SDXL_REVISION
    return (snap / "unet/diffusion_pytorch_model.fp16.safetensors").exists()


def ram_gb():
    try:
        if sys.platform == "darwin":
            return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 1024**3
        if hasattr(os, "sysconf"):
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    except Exception:
        pass
    return None


def check(home):
    py = env_python(home)
    print(f"home: {home}")
    print(f"system: {platform.system()} {platform.machine()}, RAM: "
          + (f"{ram_gb():.0f} GB" if ram_gb() else "unknown"))
    probe_dir = next(p for p in (home, *home.parents) if p.exists())
    print(f"free disk: {shutil.disk_usage(probe_dir).free / 1024**3:.0f} GB")
    print(f"python env: {'OK' if py.exists() else 'missing'}")
    if py.exists():
        probe = ("import torch;c=torch.cuda.is_available();m=torch.backends.mps.is_available();"
                 "print('device:', 'cuda ('+torch.cuda.get_device_name(0)+', %.0f GB VRAM)' % "
                 "(torch.cuda.get_device_properties(0).total_memory/1024**3) if c else 'mps (Apple Silicon)' if m else "
                 "'cpu only (SDXL will be very slow)')")
        sys.stdout.flush()
        subprocess.run([str(py), "-I", "-c", probe])
    have = {k: (home / rel).exists() for k, (rel, *_r) in FILES.items()}
    for k, ok in have.items():
        print(f"{k}: {'OK' if ok else 'missing'}")
    sdxl = sdxl_present(home)
    print(f"sdxl_inpainting: {'OK' if sdxl else 'missing'}")
    print(f"sam3 (optional, text prompts): {'OK' if repo_present(home, 'sam3') else 'missing'}")
    ready = py.exists() and have["lama"] and (have["sam_vit_h"] or have["sam_vit_b"])
    print("status:", ("ready (full)" if sdxl else "ready (lite: no SDXL)") if ready else "not installed")
    return 0 if ready else 1


def _fetch(url, part, size, token, quiet):
    """Append the rest of `url` to `part` (resuming from its current size). True when complete."""
    done = part.stat().st_size if part.exists() else 0
    if done >= size:
        return True
    req = urllib.request.Request(url, headers={"User-Agent": "photo-retouch-installer",
                                               **({"Range": f"bytes={done}-"} if done else {})})
    if token:  # an unredirected header is sent to huggingface.co only, not to the CDN it redirects to
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        r = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            sys.exit(f"access refused ({e.code}) for {url.split('/resolve/')[0]}: accept the model's "
                     "conditions on its Hugging Face page with the account you are logged in with.")
        raise
    with r, open(part, "ab" if done and r.status == 206 else "wb") as f:
        if r.status != 206:
            done = 0
        last = int(10 * done / size)
        while block := r.read(1 << 20):
            f.write(block)
            done += len(block)
            if not quiet and int(10 * done / size) != last:
                last = int(10 * done / size)
                print(f"  {10 * last}%", flush=True)
    return done >= size


def download(url, dest, digest, size, token=None, quiet=False, attempts=20):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if not quiet:
            print(f"checking {dest.name}...", flush=True)
        if sha256(dest) == digest:
            if not quiet:
                print(f"{dest.name}: already installed")
            return
        sys.exit(f"{dest} exists but its checksum is wrong: delete it and run again.")
    part = dest.with_suffix(dest.suffix + ".part")
    if not quiet:
        print(f"downloading {dest.name} ({size / 1024**3:.2f} GB) from {url.split('/')[2]}", flush=True)
    for i in range(attempts):  # servers sometimes drop long downloads: resume where it stopped
        try:
            if _fetch(url, part, size, token, quiet):
                break
        except (urllib.error.URLError, OSError) as e:
            if i == attempts - 1:
                raise
            print(f"  connection lost ({e}), resuming...", flush=True)
            time.sleep(5)
    if sha256(part) != digest:
        part.unlink()
        sys.exit(f"checksum mismatch for {dest.name}: the download was deleted, nothing was installed.")
    part.rename(dest)
    if not quiet:
        print(f"{dest.name}: OK (checksum verified)")


def make_env(home, torch_index=None):
    py = env_python(home)
    req = str(HERE / "requirements.txt")
    uv = shutil.which("uv")
    if not py.exists():
        print("creating the Python environment...", flush=True)
        if uv:
            subprocess.run([uv, "venv", "--python", "3.11", str(home / "env")], check=True)
        else:
            if not (3, 10) <= sys.version_info[:2] <= (3, 12):
                sys.exit("Python 3.10-3.12 is needed (or install uv: https://docs.astral.sh/uv/).")
            subprocess.run([sys.executable, "-m", "venv", str(home / "env")], check=True)
    print(f"installing Python packages (~{ENV_GB:.0f} GB, a few minutes)...", flush=True)
    pip = [uv, "pip"] if uv else [str(py), "-m", "pip"]
    target = ["--python", str(py)] if uv else []
    if torch_index:  # e.g. a CUDA build for Windows, from the selector on pytorch.org
        subprocess.run(pip + ["install", *target, "torch", "torchvision", "--index-url", torch_index], check=True)
    # Upgrade from 1.0: drop iopaint and the GUI OpenCV it pulled (needs libGL, and shares the
    # cv2 folder with the headless build, so the headless one is reinstalled afterwards).
    probe = ("import importlib.metadata as m\n"
             "for p in ('iopaint', 'opencv-python'):\n"
             "    try: m.version(p); print(p)\n"
             "    except m.PackageNotFoundError: pass")
    old = subprocess.run([str(py), "-I", "-c", probe], capture_output=True, text=True).stdout.split()
    if old:
        print(f"removing {', '.join(old)} (no longer needed)...", flush=True)
        subprocess.run(pip + ["uninstall", *target, *([] if uv else ["-y"]), *old], check=True)
    subprocess.run(pip + ["install", *target, "-r", req], check=True)
    if "opencv-python" in old:
        subprocess.run(pip + ["install", *target, "--reinstall" if uv else "--force-reinstall",
                              "--no-deps", *[line.split("#")[0].strip() for line in open(req)
                                             if line.startswith("opencv-python-headless")]], check=True)


def get_sdxl(home):
    if sdxl_present(home):
        print("SDXL inpainting: already installed")
        return
    print(f"downloading SDXL inpainting ({SDXL_GB} GB) from Hugging Face, commit {SDXL_REVISION[:10]}...", flush=True)
    code = (f"from huggingface_hub import snapshot_download;"
            f"snapshot_download({SDXL_REPO!r}, revision={SDXL_REVISION!r}, allow_patterns={SDXL_PATTERNS!r})")
    env = {**os.environ, "HF_HOME": str(home / "models/hf"), "HF_HUB_DISABLE_TELEMETRY": "1"}
    env.pop("HF_HUB_OFFLINE", None)
    subprocess.run([str(env_python(home)), "-I", "-c", code], check=True, env=env)
    print("SDXL inpainting: OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--lite", action="store_true", help="skip SDXL (small removals only)")
    ap.add_argument("--sam", choices=["vit_h", "vit_b"], default="vit_h")
    ap.add_argument("--sam3", action="store_true",
                    help="also install SAM 3 for text prompts (3.4 GB, needs a Hugging Face account)")
    ap.add_argument("--torch-index", metavar="URL",
                    help="install torch from this index first (Windows + Nvidia: CUDA build URL from pytorch.org)")
    ap.add_argument("--home", type=Path,
                    default=Path(os.environ.get("PHOTO_RETOUCH_HOME", Path.home() / ".cache/photo-retouch")))
    a = ap.parse_args()
    home = a.home.expanduser().resolve()
    if a.check:
        sys.exit(check(home))

    if a.sam3 and not repo_present(home, "sam3") and not hf_token():
        sys.exit("SAM 3 is gated: accept its conditions on https://huggingface.co/facebook/sam3, log in\n"
                 "with `hf auth login` (or set HF_TOKEN), then run this again. Nothing was installed.")
    need = ENV_GB + FILES[f"sam_{a.sam}"][3] / 1024**3 + FILES["lama"][3] / 1024**3 + (0 if a.lite else SDXL_GB) \
        + (repo_gb("sam3") if a.sam3 else 0)
    home.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(home).free / 1024**3
    print(f"installing into {home}: up to {need:.1f} GB, {free:.0f} GB free")
    if free < need + 1:
        sys.exit("not enough free disk space.")
    make_env(home, a.torch_index)
    for key in (f"sam_{a.sam}", "lama"):
        rel, url, digest, size = FILES[key]
        download(url, home / rel, digest, size)
    if a.sam3:
        get_repo(home, "sam3")
    if not a.lite:
        get_sdxl(home)
    print()
    sys.exit(check(home))


if __name__ == "__main__":
    main()
