---
name: photo-retouch
description: Local AI photo retouching that never uploads the photo. Remove a person or an object, erase a small distraction (branch, stain, wire, dust, power line), fix clothing (untucked shirt, crease), or replace an area with a believable background. Uses Segment Anything for selection, LaMa for erasing, FLUX.2 [klein] or SDXL inpainting for generating detail, then restores the original colour profile, bit depth and metadata. Use whenever the user asks to remove, erase, clean up, fix or replace something in a photo, in any project.
---

# Local photo retouching (SAM + LaMa + FLUX.2 / SDXL)

Everything runs on the user's computer: the photo is never sent anywhere. The method was
validated on real event photos, including removing a person covering ~23% of the frame and
tucking in a shirt.

## Setup (first use)

Scripts are in `scripts/` next to this file. Models and the Python environment live in
`PHOTO_RETOUCH_HOME` (default `~/.cache/photo-retouch`).

1. Run `python3 install.py --check` (from this skill's directory). It downloads nothing and
   reports the hardware, which models are installed, and `status:`.
2. If the status is `not installed`, **ask the user before installing**: tell them the size and
   what it enables, then run the command they choose:
   - `python3 install.py`: full (~10 GB): all cases below.
   - `python3 install.py --gen flux`: FLUX.2 [klein] 4B instead of SDXL (~20 GB): clearly better
     detail and texture, 2x faster on a GPU, but needs ~16 GB of free memory while generating.
   - `python3 install.py --lite`: no generator (~3.5 GB): small removals only.
   - add `--sam vit_b` for a lighter, slightly less precise selection model (saves 2.2 GB).
   - add `--sam3` (3.4 GB, optional) to select by description. Its weights are gated: the user
     must accept Meta's conditions on https://huggingface.co/facebook/sam3 and run
     `hf auth login` first. Offer it, never require it: everything works without it.
   Recommend `--lite` if `--check` reports `cpu only` or less than 16 GB of RAM: generation would
   take many minutes per image there.
3. Run every script with the environment's Python and `-I`:
   `<PHOTO_RETOUCH_HOME>/env/bin/python -I scripts/<script>.py ...`
   (Windows: `<PHOTO_RETOUCH_HOME>\env\Scripts\python.exe`).
   Each script documents its parameters in its docstring: read it before first use.

## Choose the tool

| Case | Tool |
|---|---|
| Small thin element on a simple background (branch, stain, wire, dust) | LaMa only, scale 0.5, `--region` around it |
| A person or large area (more than ~5% of the image) | SAM → LaMa at 1/6 → generator (strength 0.9); LaMa alone if the background is simple (sand, sky, water) |
| Change clothing or recreate a detail (tuck in a shirt) | Generator only on the original, strength 0.99 (FLUX.2: 1.0), hand-drawn mask |

With a `lite` install, large areas are LaMa only: the fill is plausible but smooth. Say so
before starting, and offer the full install if the result matters.

Do NOT use patch-based "content-aware fill" (Photoshop, GIMP Resynthesizer, any PatchMatch tool)
for a large area: it copies pieces of the photo (suits, faces) back into the hole. Say this up
front rather than deliver a bad result.

## Workflow

Work in a dedicated folder next to the photo (e.g. `<photo folder>/retouch-<name>/`), copy the
original there, and never modify the original file.

1. **Inspect** the photo: size, colour profile (Adobe RGB, Display P3...) and bit depth
   (8 or 16). `finalize.py` restores the profile and depth at the end.
2. **Locate** in real pixels: `grid.py <photo> grid.jpg x0 y0 x1 y1 [step]`, then look at the
   image. Screenshots pasted by the user are downscaled: always convert to full-size coordinates.
3. **Mask**:
   - Describable target, if `--check` shows `sam3: OK`: give `segment.py` a text entry,
     `{"target": [{"text": "the man on the left"}, {"text": "his shadow"}]}`. It selects every
     matching instance (all the birds, all the cables): add `"box"` to keep only the instances
     centred in it, lower `"threshold"` (default 0.4) if nothing is found. Shadows, flocks and
     scattered small objects are where it beats box + points. Thin wires come out too thick:
     draw those by hand. Text and box/point entries can be mixed in one spec.
   - Person/object: `segment.py <photo> spec.json <folder>` with a box + positive points on
     the target, negative points on its neighbours, and a `protect` entry for every adjacent
     person who must not be touched. Look at `mask_preview.jpg` (target red, protected blue)
     before going further.
   - Small detail: draw a polygon with `cv2.fillPoly` (dilate by ~15 px).
4. **Fill**:
   - `lama.py <photo> mask.png <folder> 0.167 --protect protect.png` (large area) or
     `lama.py ... 0.5 --region x0,y0,x1,y1 --keep-green` (small detail, keeps foliage).
   - `generate.py <photo> lama_s6.png mask.png <folder> --protect protect.png --seeds 11 22 33 44
     --prompt "<expected background, detailed>"`. It uses FLUX.2 [klein] when installed, else
     SDXL (`--model flux|sdxl` to force one). FLUX.2 ignores `--negative`: describe only what
     should be visible. With SDXL, add `--negative "<what must not appear>"`.
     Add `--clean-hue H0,H1` if a neighbouring garment's colour bleeds into the hole
     (OpenCV hue 0-179: blue 90,135; red 0,10; green 35,85).
     Per seed on a recent Apple Silicon Mac or a mid-range Nvidia GPU: ~30 s (FLUX.2), ~1 min
     (SDXL); run 3 to 6 seeds. Without a GPU, FLUX.2 is unusable (over 10 min) and SDXL very slow.
     `sdxl_fill.py` still works: it is `generate.py --model sdxl`.
5. **Compare**: a contact sheet of the original + variants (crop of the area), then 100% close-ups
   of the edges next to protected people. Let the user choose; offer 2-3 versions when it is a
   matter of taste.
6. **Finalize**: `finalize.py <original> <variant.png> <output>` → `<output>.png` (original
   depth, profile and EXIF; untouched pixels identical) + `<output>-sRGB.jpg` (for sharing).
   Check that the reported difference outside the edit is ~1-2/255.

## Pitfalls (check every time)

- **Dull colours**: OpenCV drops the ICC profile and converts to 8 bits. Never deliver a file
  written directly by cv2: always go through `finalize.py`.
- **LaMa at full resolution on a big hole** → a grey blob shaped like the silhouette. Downscale (1/6).
- **The generator extends neighbouring clothes** when their colour halo is in the starting image:
  use `--clean-hue`, put the garment words in the negative prompt, and check the person's width
  to the pixel.
- **Prompt words create objects**: "belt loop" added a belt loop. Describe only what should be
  visible, and put unwanted objects in the negative prompt.
- **The generator invents details** (a branch crossing a wall, a stain on the floor): inspect the whole
  generated area up close and erase intruders with LaMa (`--region`, `--keep-green`).
- **Generated area slightly softer** than the rest when it is large (generated at ~1 MP, then
  upscaled): fine on a blurred background, mention it for a large print.
- The user may change the original in the meantime (crop, rotation): check size and date before
  comparing or overwriting, and never touch a file the user has modified.

## Responsible use

Retouching your own photos is the purpose. Decline to fabricate evidence or documents, to
alter identity photos, or to make a deceptive edit of a real person presented as authentic
(e.g. for news or legal use). Removing a person from a photo is fine for personal use; remind the
user to mention the edit when the photo is published as a factual record.
