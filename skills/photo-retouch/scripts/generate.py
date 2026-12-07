"""Generate real detail inside a mask (FLUX.2 [klein] 4B or SDXL inpainting), around its bounding box.

usage: generate.py <image> <init.png> <mask.png> <out_dir> --prompt "..." [--model auto|flux|sdxl]
                   [--negative "..."] [--protect protect.png] [--strength S] [--seeds 11 22 33]
                   [--margin 160] [--clean-hue 90,135] [--feather 5] [--steps N] [--mp 1.0] [--low-vram]

- --model auto (default): FLUX.2 [klein] 4B if installed (install.py --gen flux), else SDXL.
  FLUX.2 keeps the photo's texture and builds coherent objects (a belt with one buckle) far more
  often than SDXL, in 4 steps (~30 s per seed on Apple Silicon). It ignores --negative (distilled
  model): describe only what should be visible. SDXL: 40 steps, ~1 min per seed, needs less memory.
- --strength: SDXL default 0.9; FLUX.2 default 1.0. With FLUX.2's 4 steps, any strength above
  0.75 gives exactly the 1.0 image, and 0.75 or less mostly returns the init (LaMa) unchanged:
  use 1.0, or LaMa alone.
- FLUX.2 also sees the init as a reference image and keeps what it shows: a grey blob left by
  LaMa can come back as a figure, a face or the shape of the removed object. Use the cleanest
  init (lama_s3.png: on a bench it removed the ghosts lama_s6.png gave FLUX.2, +0.7 to +3 dB)
  and look at it before generating.
- init: the image the model starts from inside the mask. For a big hole, use a LaMa result
  (lama_s3.png); for a small edit, the original itself with --strength 0.99.
- --clean-hue H0,H1: replace pixels of that OpenCV hue range (0-179) inside the mask of the
  init with the mask's mean colour first. Use it when a neighbouring garment's colour bleeds
  into the hole (blue suit: 90,135), otherwise the model extends the garment.
- Generation runs at about 1 megapixel (--mp, FLUX.2 only) close to the crop's aspect ratio,
  then is scaled back to the crop. A crop above 1 MP (a big hole in a 24 MP photo) then comes
  back soft at 100%: once model and prompt are settled, run 2-3 seeds with --mp 2 (bench:
  about twice the fine detail in windows, tiles, plaster; 3 to 5 min per seed instead of ~35 s
  on an M5; a seed gives a different picture at each size). --mp never exceeds the crop's own
  size; above 2 MP needs more than 24 GB (capped at 2 on Apple Silicon under 48 GB).
- Device: CUDA, Apple MPS or CPU (very slow: several minutes per seed). --low-vram (automatic
  on Nvidia GPUs under 10 GB for SDXL, 20 GB for FLUX.2) keeps parts of the model in RAM.
Writes <model>_st<strength>_seed<seed>.png and a _zone.png crop of the edited area.
"""
import argparse
import gc
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FLUX_DIR, MODELS, SDXL_REPO, SDXL_REVISION, cuda_vram_gb, device, imread_or_exit  # noqa: E402

# Must be set before importing diffusers/huggingface_hub, or the model is looked up elsewhere.
os.environ["HF_HOME"] = str(MODELS / "hf")
os.environ["HF_HUB_OFFLINE"] = "1"

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

USAGE = "generate.py <image> <init> <mask.png> <out_dir> --prompt ..."
ap = argparse.ArgumentParser()
ap.add_argument("image", help="the original photo")
ap.add_argument("init", help="the image to start from: LaMa's output (lama_s3.png) for a removal, "
                "or the original photo for clothing")
ap.add_argument("mask", help="mask.png from segment.py (white = area to regenerate)")
ap.add_argument("out_dir", help="folder for the variants (<model>_st<strength>_seed<N>.png)")
ap.add_argument("--prompt", required=True)
ap.add_argument("--model", choices=["auto", "flux", "sdxl"], default="auto")
ap.add_argument("--negative")
ap.add_argument("--protect")
ap.add_argument("--strength", type=float)
ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
ap.add_argument("--margin", type=int, default=160)
ap.add_argument("--clean-hue")
ap.add_argument("--feather", type=float, default=5)
ap.add_argument("--steps", type=int)
ap.add_argument("--mp", type=float, default=1.0, help="FLUX.2 generation size in megapixels")
ap.add_argument("--low-vram", action="store_true")
a = ap.parse_args()

flux_ok = (FLUX_DIR / "transformer/diffusion_pytorch_model.safetensors").exists()
model = a.model if a.model != "auto" else ("flux" if flux_ok else "sdxl")
if model == "flux" and not flux_ok:
    sys.exit("FLUX.2 [klein] is not installed: run install.py --gen flux, or use --model sdxl.")
if a.strength is None:
    a.strength = 1.0 if model == "flux" else 0.9

orig = imread_or_exit(a.image, cv2.IMREAD_COLOR, "image", USAGE)
init = imread_or_exit(a.init, cv2.IMREAD_COLOR, "init", USAGE)
mask = imread_or_exit(a.mask, cv2.IMREAD_GRAYSCALE, "mask", USAGE)
H, W = mask.shape
protect = cv2.imread(a.protect, cv2.IMREAD_GRAYSCALE) if a.protect else np.zeros((H, W), np.uint8)

if a.clean_hue:
    h0, h1 = (int(v) for v in a.clean_hue.split(","))
    hsv = cv2.cvtColor(init, cv2.COLOR_BGR2HSV)
    sel = (mask > 0) & (hsv[..., 0] >= h0) & (hsv[..., 0] <= h1) & (hsv[..., 1] >= 20)
    sel = cv2.dilate(sel.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool) & (mask > 0)
    rest = (mask > 0) & ~sel
    if rest.any():
        init = init.copy()
        init[sel] = init[rest].mean(axis=0).astype(np.uint8)
    print(f"cleaned {100 * sel.sum() / max(1, (mask > 0).sum()):.1f}% of the hole")

ys, xs = np.nonzero(mask)
if len(xs) == 0:
    raise SystemExit("empty mask")
x0, x1 = max(0, xs.min() - a.margin), min(W, xs.max() + a.margin)
y0, y1 = max(0, ys.min() - a.margin), min(H, ys.max() + a.margin)
cw, ch = x1 - x0, y1 - y0
if model == "sdxl":
    buckets = [(640, 1536), (704, 1408), (768, 1344), (832, 1216), (896, 1152), (1024, 1024),
               (1152, 896), (1216, 832), (1344, 768), (1408, 704), (1536, 640)]
    gw, gh = min(buckets, key=lambda b: abs(np.log((b[0] / b[1]) / (cw / ch))))
else:
    # Above 1 MP, never generate bigger than the crop itself: it would only be scaled back down.
    mp = a.mp if a.mp <= 1 else min(a.mp, max(1.0, cw * ch / 1e6))
    if mp > 2 and device() == "mps" and os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") < 48e9:
        # 4 MP asked Metal for one 15 GB buffer on a 24 GB Mac and aborted the process.
        print(f"note: --mp {a.mp} needs more than this Mac's memory; generating at 2 MP")
        mp = 2.0
    s = (mp * 1e6 / (cw * ch)) ** 0.5
    gw, gh = max(256, int(cw * s) // 16 * 16), max(256, int(ch * s) // 16 * 16)
print(f"crop ({x0},{y0}) {cw}x{ch} -> generate {gw}x{gh}")

# Thin or scattered holes (wires, many small people) shrink to a few pixels at generation size:
# SDXL fills them with flat grey and FLUX.2 copies the init. LaMa is better there.
gen_mask = cv2.resize(mask[y0:y1, x0:x1], (gw, gh), interpolation=cv2.INTER_AREA) > 0
solid = cv2.erode(gen_mask.astype(np.uint8), np.ones((9, 9), np.uint8)).sum() / max(1, gen_mask.sum())
if solid < 0.75:
    print(f"warning: the mask is thin or scattered at generation size ({100 * solid:.0f}% solid): "
          "expect grey or blurred strokes; prefer lama.py, or generate per group with a tighter crop")

interp = cv2.INTER_AREA if cw > gw else cv2.INTER_CUBIC
crop_init = cv2.resize(init[y0:y1, x0:x1], (gw, gh), interpolation=interp)
crop_mask = np.where(cv2.resize(mask[y0:y1, x0:x1], (gw, gh), interpolation=cv2.INTER_AREA) > 0,
                     255, 0).astype(np.uint8)

dev = device()
steps = a.steps or (4 if model == "flux" else 40)
if model == "flux" and a.strength < 1.0:
    # diffusers skips int(steps * (1 - strength)) steps: with 4 steps, 0.76-0.99 skip none.
    skipped = int(steps - steps * a.strength)
    print(f"note: strength {a.strength} runs {steps - skipped} of {steps} FLUX.2 steps"
          + (" (same image as 1.0)" if skipped == 0 else " (close to the init)"))
if model == "sdxl":
    from diffusers import StableDiffusionXLInpaintPipeline

    dtype = torch.float32 if dev == "cpu" else torch.float16
    try:
        pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            SDXL_REPO, revision=SDXL_REVISION, dtype=dtype, variant="fp16")
    except OSError as e:
        raise SystemExit(f"SDXL inpainting is not installed in {MODELS / 'hf'} ({e}). "
                         "Run install.py --gen sdxl.")
    low_vram = dev == "cuda" and (a.low_vram or cuda_vram_gb() < 10)
    if low_vram:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(dev)
    negative = a.negative or "person, people, face, hand, blurry, painting, text, watermark"
    extra = dict(prompt=a.prompt, negative_prompt=negative, guidance_scale=7.0)
else:
    from diffusers import Flux2KleinInpaintPipeline

    dtype = torch.bfloat16
    pipe = Flux2KleinInpaintPipeline.from_pretrained(str(FLUX_DIR), dtype=dtype)
    low_vram = dev == "cuda" and (a.low_vram or cuda_vram_gb() < 20)
    if low_vram:
        pipe.enable_model_cpu_offload()
        extra = dict(prompt=a.prompt)
    else:
        # Encode the prompt once, then free the 8 GB text encoder before denoising.
        pipe.text_encoder.to(dev)
        with torch.no_grad():
            emb = pipe.encode_prompt(a.prompt, device=dev)
        extra = dict(prompt_embeds=emb[0] if isinstance(emb, tuple) else emb)
        pipe.text_encoder = None
        gc.collect()
        if dev == "mps":
            torch.mps.empty_cache()
        elif dev == "cuda":
            torch.cuda.empty_cache()
        pipe.to(dev)
    extra["guidance_scale"] = 1.0
    if gw * gh > 1024 * 1024:
        # diffusers silently shrinks any init above 1 MP and generates at that size; the init is
        # already at gw x gh (multiples of 16), so skip its resize.
        pipe.image_processor.resize = lambda image, *args, **kwargs: image
    if a.negative:
        print("note: FLUX.2 [klein] ignores --negative; describe only what should be visible")
name = "FLUX.2 [klein] 4B" if model == "flux" else "SDXL"
print(f"{name} on {dev} ({str(dtype).split('.')[-1]}{', low-VRAM offload' if low_vram else ''}), {steps} steps")
if dev == "cpu":
    print("warning: no GPU found, expect several minutes per seed", flush=True)


alpha = cv2.GaussianBlur((mask > 0).astype(np.float32), (0, 0), a.feather)
alpha[protect > 0] = 0.0
alpha = alpha[..., None]
out_dir = Path(a.out_dir)
for seed in a.seeds:
    t = time.time()
    g = torch.Generator("cpu").manual_seed(seed)
    out = pipe(image=Image.fromarray(cv2.cvtColor(crop_init, cv2.COLOR_BGR2RGB)),
               mask_image=Image.fromarray(crop_mask), width=gw, height=gh, strength=a.strength,
               num_inference_steps=steps, generator=g, **extra).images[0]
    gen = cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)
    up = cv2.resize(gen, (cw, ch), interpolation=cv2.INTER_AREA if gw > cw else cv2.INTER_LANCZOS4)
    full = orig.astype(np.float32)
    al = alpha[y0:y1, x0:x1]
    full[y0:y1, x0:x1] = full[y0:y1, x0:x1] * (1 - al) + up.astype(np.float32) * al
    full = np.clip(full, 0, 255).astype(np.uint8)
    tag = f"{model}_st{int(a.strength * 100)}_seed{seed}"
    cv2.imwrite(str(out_dir / f"{tag}.png"), full)
    cv2.imwrite(str(out_dir / f"{tag}_zone.png"), full[y0:y1, x0:x1])
    print("done", tag, f"in {time.time() - t:.0f}s", flush=True)
