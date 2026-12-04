# photo-retouch: local AI photo retouching for Claude Code

[![test](https://github.com/jlange91/photo-retouch/actions/workflows/test.yml/badge.svg)](https://github.com/jlange91/photo-retouch/actions/workflows/test.yml)

A [Claude Code](https://claude.com/claude-code) skill that removes people and objects, erases
distractions, fixes clothing and rebuilds backgrounds in your photos. **The photo never leaves
your computer**: every model runs locally.

Ask Claude things like:

- "Remove the man on the left of `IMG_2041.jpg`"
- "Erase the power line in the sky"
- "His shirt is untucked on the right, fix it"
- "Clean up the branch in front of her face"

Claude selects the area, erases or regenerates it, shows you several variants, and then
writes a final file with the **same colour profile, bit depth and EXIF** as your original.

## How it works

| Step | Model | Role |
|---|---|---|
| Select | [Segment Anything](https://github.com/facebookresearch/segment-anything) (Meta) | Precise outline of the person or object from a box and a few points |
| Erase | [LaMa](https://github.com/advimman/lama) | Fills the hole with a coherent but smooth background |
| Generate | [SDXL Inpainting](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) | Paints real texture and detail from a text description |
| Finalize | Pillow + LittleCMS | Restores the original ICC profile, 16-bit depth and metadata; untouched pixels stay identical |

The idea of chaining Segment Anything with an inpainting model comes from
[Inpaint-Anything](https://github.com/geekyutao/Inpaint-Anything) (Yu et al., 2023), and the LaMa
weights and their pre-processing from [IOPaint](https://github.com/Sanster/IOPaint). This skill adds an
agent workflow on top (Claude locates, protects neighbours, compares variants and checks the
result) and a lossless final export.

Small distractions use LaMa alone. People and large areas use all three. Clothing fixes use
SDXL on the original.

## Requirements

| | Minimum | Comfortable |
|---|---|---|
| **Mac** | Apple Silicon (M1+) with 16 GB | M2 or newer, 16 GB+ |
| **PC, Nvidia GPU** | 8 GB VRAM, 16 GB RAM | 12 GB+ VRAM, 32 GB RAM |
| **PC, no GPU** | 16 GB RAM, `--lite` recommended | 32 GB RAM |
| **Disk** | 4 GB (`--lite`) | 11 GB (full) |

- With 6-8 GB of VRAM, SDXL automatically keeps parts of the model in RAM: it works, but slower.
- Without a GPU, small removals (LaMa) work well; SDXL takes several minutes or more per variant.
- Intel Macs are not supported: PyTorch no longer publishes builds for them.
- AMD and Intel GPUs are untested (the scripts fall back to the CPU).
- Python 3.10-3.12, or [uv](https://docs.astral.sh/uv/) (recommended: it fetches Python 3.11 itself).

## Install

**1. Add the skill to Claude Code**, as a plugin:

```
/plugin marketplace add jlange91/photo-retouch
/plugin install photo-retouch@photo-retouch
```

or manually: copy `skills/photo-retouch/` into `~/.claude/skills/`.

**2. Install the models.** Claude offers to do it the first time you ask for a retouch (it asks
before downloading anything). To do it yourself, from the skill folder:

```bash
python3 install.py --check      # what is installed, what your hardware can do
python3 install.py              # full: ~10 GB
python3 install.py --lite       # without SDXL: ~3.5 GB, small removals only
python3 install.py --sam vit_b  # lighter selection model (0.4 GB instead of 2.6 GB)
```

Everything goes in `~/.cache/photo-retouch` (change it with `--home DIR` and the
`PHOTO_RETOUCH_HOME` environment variable). Uninstall by deleting that folder.

**Windows + Nvidia:** pip installs a CPU-only PyTorch on Windows by default. Take the CUDA
index URL from the selector on [pytorch.org](https://pytorch.org/get-started/locally/) (the
`--index-url https://download.pytorch.org/whl/cu...` part) and pass it to the installer:
`python install.py --torch-index https://download.pytorch.org/whl/cuXXX`. On Linux the default
PyTorch already includes CUDA.

### What the installer downloads

Only from the official sources, each verified before use:

| File | Source | Size | Check |
|---|---|---|---|
| `sam_vit_h.pth` | dl.fbaipublicfiles.com (Meta) | 2.6 GB | SHA-256 |
| `sam_vit_b.pth` (optional) | dl.fbaipublicfiles.com (Meta) | 0.4 GB | SHA-256 |
| `big-lama.pt` | github.com/Sanster/models (IOPaint) | 0.2 GB | SHA-256 |
| SDXL inpainting fp16 | huggingface.co | 6.5 GB | pinned to commit `115134f` |
| Python packages | PyPI | 1-5 GB (Linux torch includes CUDA) | versions pinned in `requirements.txt` |

## Testing

`tests/smoke_test.py` runs the whole pipeline on synthetic images (selection, erasing, 16-bit
and colour-profile restoration, EXIF orientation) and checks the results numerically:

```bash
python3 skills/photo-retouch/install.py --lite --sam vit_b
python3 tests/smoke_test.py            # add --sdxl after a full install
```

GitHub Actions runs it on Linux, Windows and macOS on every push (CPU only: hosted runners have
no GPU). To test a clean Linux install locally:

```bash
docker build -f tests/docker/Dockerfile -t photo-retouch-test .
docker run --rm photo-retouch-test
```

## Privacy

No photo, mask or prompt leaves your machine. Network access is only used by `install.py` to
download the models; the scripts run with Hugging Face offline mode on.

## Limitations

- A very large generated area is slightly softer than the rest of the photo (generated at
  ~1 megapixel, then upscaled). Invisible on a blurred background, visible on a large print.
- SDXL sometimes invents details (a branch, a stain). Claude is instructed to inspect the result
  up close and remove them, but always check the final image yourself.
- Faces and hands are not regenerated well: the skill is meant to remove or fix things around
  people, not to alter people themselves.

## Responsible use

This tool is for retouching your own photos. Do not use it to fabricate evidence or documents,
alter identity photos, or present an edited image of real people as an authentic record.
Respect the image rights of the people in your photos, and mention the edit when a photo is
published as a factual record (news, contests that forbid compositing, legal use).

The SDXL model is distributed under the CreativeML Open RAIL++-M licence, whose use
restrictions apply to you as a user: read them on the
[model page](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1).

## Licence

The skill (instructions and scripts) is released under the [MIT licence](LICENSE).
The models are not included in this repository and keep their own licences: see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
