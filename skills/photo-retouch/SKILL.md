---
name: photo-retouch
description: Photo retouching with AI models that run locally (the photo is never sent to an image service). Remove a person or an object, erase a small distraction (branch, stain, wire, dust, power line), fix clothing (untucked shirt, crease), retouch skin (spots, dark circles, neck or eye wrinkles), or replace an area with a believable background. Uses Segment Anything for selection, LaMa for erasing, FLUX.2 [klein] or SDXL inpainting for generating detail, skin.py (frequency separation, no AI) for skin, then restores the original colour profile, bit depth and metadata. Use whenever the user asks to remove, erase, clean up, fix or replace something in a photo, in any project.
---

# Local photo retouching (SAM + LaMa + FLUX.2 / SDXL)

**You do the retouch yourself.** Loading this skill runs nothing: it is the procedure you carry
out with your shell and file tools, one command after another, until the final file exists.
Never end your turn after loading the skill or announcing a plan: run the next command.

`SKILL_DIR` below is the directory that contains this file (`install.py`, `scripts/`). Always
call the scripts by their absolute path under `SKILL_DIR`, never relative to the photo's folder.
`PY` is the environment's Python: `~/.cache/photo-retouch/env/bin/python` (or
`<PHOTO_RETOUCH_HOME>/env/bin/python`; Windows: `env\Scripts\python.exe`).

To remove an object or a person, follow this quick path. The "Workflow" section further down is
for the other cases (clothing, skin, a busy scene) and for when a step here goes wrong.

1. `python3 SKILL_DIR/install.py --check`: what is installed.
2. `mkdir -p <photo folder>/retouch-<name>` (a folder: create it with `mkdir`, not by writing
   a file), and work there; never modify, move or delete the original. The photo is where the
   user said, usually the current directory (`pwd`), never in `SKILL_DIR`.
3. Write `spec.json` with `{"target": [{"text": "the sailboat"}]}` (SAM 3 reads English only,
   whatever the user's language; add
   `{"text": "shadow", "touching": true}` for a person or an object on the ground), then
   `PY -I SKILL_DIR/scripts/segment.py <photo> spec.json <work folder>`.
4. Open `<work folder>/mask_preview.jpg` and look at it before going on: the object, and its
   shadow, must be red, and nothing else. If you cannot view images, show it to the user.
5. `PY -I SKILL_DIR/scripts/lama.py <photo> <work folder>/mask.png <work folder> 0.333`.
   On a plain background (sky, sea, sand, a plain wall) this is the result: go to step 6, do
   not run `generate.py`. Only a busy background (crowd, foliage, facade) needs a generator:
   see "Choose the models".
6. `PY -I SKILL_DIR/scripts/finalize.py <photo> <work folder>/lama_s3.png <work folder>/<name>-retouched`
7. Look at the result, then tell the user where `<name>-retouched.png` and `-sRGB.jpg` are.

If a command fails, read the error and change the command: do not run the same one again.

Every retouching model runs on the user's computer, and the scripts send nothing over the
network. But every image you look at (grid, mask preview, init, contact sheet, close-ups) is
sent to the provider of your model (Anthropic, OpenAI, Google...) as part of the conversation,
and so are the prompts you write: never tell
the user that the photo stays private or never leaves their computer. If they ask for a photo
not to be sent at all, do not open any image derived from it: ask them for the target as
coordinates or a description (SAM 3), have them check `mask_preview.jpg` and choose between
the variants, and rely on the numbers the scripts print. The method was
validated on real event photos, including removing a person covering ~23% of the frame and
tucking in a shirt.

This workflow needs you to run shell commands on the user's machine and to view image files
(grid, mask preview, variants). If you cannot view images, say so before starting and use the
mode above: target from coordinates or a description, the user checks the mask and picks the
variant.

If you run on a small local vision model (around 8B parameters, e.g. Qwen3-VL 8B through
Ollama): use its native box output (Qwen-VL: `bbox_2d`, 0-1000 relative to the image, convert
to pixels) instead of reading `grid.py`, prefer SAM 3 text entries for the mask, and never pick
the variant yourself: show the contact sheet and let the user choose. Small models locate well
but do not see generation defects (a second buckle, a lighter band) and tend to report the
defects you were told to look for on every variant. In end-to-end tests they also skipped the
mask check and erased the wrong thing, or deleted the photo: show the user `mask_preview.jpg`
and wait for their go-ahead before filling, and never run `rm` or write over an image. Use an
instruct model, not a "thinking" one: those can spend their whole context on one decision
without answering.

## Setup (first use)

Scripts are in `scripts/` next to this file. Models and the Python environment live in
`PHOTO_RETOUCH_HOME` (default `~/.cache/photo-retouch`).

1. Run `python3 install.py --check` (from this skill's directory). It downloads nothing and
   reports the hardware, which models are installed, `status:`, and **what to install for this
   machine** (`recommended for this machine: ...`).
2. If the status is `not installed`, or a model that would clearly help the current request is
   missing (see "Choose the models"), **ask the user before installing anything**. Show the
   recommended command with its size and what it enables, the lighter alternative if there is
   one, and SAM 3 as an option; then run the command they choose. The options:
   - `python3 install.py --recommended`: what `--check` recommends.
   - `python3 install.py`: SAM ViT-H + LaMa + SDXL (~11 GB).
   - `python3 install.py --gen flux`: FLUX.2 [klein] 4B instead of SDXL (~19 GB): clearly better
     detail and texture, 2x faster, but needs ~16 GB of free memory while generating
     (Mac with 24 GB+, or Nvidia 16 GB+ VRAM, or 12 GB+ with 32 GB RAM).
   - `python3 install.py --lite --sam vit_b`: no generator (~3 GB): removals with LaMa only. The
     right choice without a GPU or under 16 GB of RAM, where generation takes many minutes.
   - add `--sam3` (+3.4 GB, optional) to select by description. Its weights are gated: the user
     must accept Meta's conditions on https://huggingface.co/facebook/sam3 and run
     `hf auth login` first. Offer it, never require it: everything works without it.
   Installing again with other options adds to what is there; nothing is downloaded twice.
3. Run every script with the environment's Python and `-I`:
   `<PHOTO_RETOUCH_HOME>/env/bin/python -I scripts/<script>.py ...`
   (Windows: `<PHOTO_RETOUCH_HOME>\env\Scripts\python.exe`).
   Each script documents its parameters in its docstring: read it before first use.

## Choose the models

Use the best model **installed** for each step (`install.py --check` lists them):

| Step | Best | Fallback |
|---|---|---|
| Select a target you can name ("her shadow", "the birds", "the man on the left") | SAM 3: `{"text": ...}` in the spec | SAM 1: box + points |
| Select a target that is hard to name, or a thin wire | SAM 1: box + points, or a drawn polygon | |
| Fill behind a removed object, plain or smooth background (sky, sea, lake, sand, plain wall, bricks, paving, a print on plain fabric) | LaMa | |
| Fill behind a removed object, architecture or a regular pattern (facade grid, house fronts, windows, tiles) | SDXL: `generate.py --model sdxl`, and FLUX.2 from `lama_s3.png`: compare | LaMa |
| Fill behind a removed object, a painted wall (graffiti, murals) | SDXL | LaMa |
| Fill behind a removed object, rich or organic scene (crowd, street, forest, foliage, lawn with people) | FLUX.2: `generate.py --model flux` | SDXL |
| Thin or scattered targets (wires, many small people) | LaMa: generators fill thin strokes with grey (`generate.py` warns) | |
| Recreate detail: clothing, a crease, a shirt to tuck in | FLUX.2 | SDXL |

The fill choice comes from a bench of 16 removals (7 with the hidden original as reference):
no model wins everywhere. On a plain background the generators add texture that reads as a
ghost of the removed shape, and LaMa's smoothness is invisible. On a regular grid, FLUX.2
breaks the pattern and SDXL continues it. On a busy scene, LaMa leaves a blur that FLUX.2
alone replaces with credible detail (a passer-by in a crowd). When the scene is between two
cases, run both and show them side by side.

If the request would clearly gain from a model that is not installed and that the machine can
run (`--check` recommends it), say so once, with its size, and carry on with what is installed
unless the user wants to install it. Never download without their consent.

## Choose the tool

| Case | Tool |
|---|---|
| Small thin element on a simple background (branch, stain, wire, dust) | LaMa only, scale 0.5, `--region` around it |
| A person or large area (more than ~5% of the image) | SAM → LaMa (0.333 and 0.167) → the generator for the scene type (table above); LaMa alone if the background is plain |
| Change clothing or recreate a detail (tuck in a shirt) | Generator only on the original, hand-drawn mask (SDXL: `--strength 0.99`; FLUX.2: default 1.0) |
| Skin: a pimple or mark, dark circles, wrinkles (neck, eyes, forehead) | `skin.py` only: never LaMa or a generator on skin |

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
     `{"target": [{"text": "the man on the left"}, {"text": "shadow", "touching": true}]}`. It selects every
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
   - `lama.py <photo> mask.png <folder> 0.333 0.167 --protect protect.png` (large area: 0.333
     is usually sharper and closer to the real background, 0.167 safer on a very big hole) or
     `lama.py ... 0.5 --region x0,y0,x1,y1 --keep-green` (small detail, keeps foliage).
   - `generate.py <photo> lama_s3.png mask.png <folder> --protect protect.png --seeds 11 22 33 44
     --prompt "<expected background, detailed>" --model flux|sdxl`, model chosen by scene
     (table above; without `--model`, FLUX.2 if installed, else SDXL). Keep the default
     strength: FLUX.2 runs 4 steps, so any `--strength` above 0.75 gives the 1.0 image and
     0.75 or less gives back the LaMa init. FLUX.2 ignores `--negative`: describe only what
     should be visible. With SDXL, add `--negative "<what must not appear>"`.
     Add `--clean-hue H0,H1` if a neighbouring garment's colour bleeds into the hole
     (OpenCV hue 0-179: blue 90,135; red 0,10; green 35,85).
     Per seed on a recent Apple Silicon Mac or a mid-range Nvidia GPU: ~30 s (FLUX.2), ~1 min
     (SDXL); run 3 to 6 seeds: from one seed to the next the result goes from clean to unusable. Without a GPU, FLUX.2 is unusable (over 10 min) and SDXL very slow.
     `sdxl_fill.py` still works: it is `generate.py --model sdxl`.
   - Skin: `skin.py <photo> skin.json <folder> --strength 0.5 0.7` with `spots` (ellipses
     ~1.5x the visible spot), `tone` (dark circles: a polygon under each eye, a `ref` box of
     cheek just below it), `lines` (wrinkles: a polygon over them) and `protect` (necklace chains,
     pendants, earrings, lashes, glasses: polylines or polygons). Look at `skin_preview.jpg`,
     then `skin_compare.jpg`. Keep it light: 0.5-0.7 for lines, ~0.6 for dark circles; at 1.0
     the skin looks brushed or the eye flat. Draw the tone polygon over the whole dark crescent,
     outer corner included, or a dark edge stays. The person must still look like themselves.
5. **Compare**: a contact sheet of the original + variants (crop of the area), then 100% close-ups
   of the edges next to protected people. Let the user choose; offer 2-3 versions when it is a
   matter of taste.
   **Full resolution**: if `generate.py` printed a crop above 1 MP (big hole in a large photo)
   and the FLUX.2 fill looks soft at 100%, generate 2 or 3 seeds again with `--mp 2` once the
   model and prompt are settled: about twice the fine detail (windows, tiles, plaster), 3 to 5
   min per seed instead of ~35 s. The image changes with the size: a seed does not give the
   same picture at 1 and 2 MP.
6. **Finalize**: `finalize.py <original> <variant.png> <output>` → `<output>.png` (original
   depth, profile and EXIF; untouched pixels identical) + `<output>-sRGB.jpg` (for sharing).
   Check that the reported difference outside the edit is ~1-2/255.

## Pitfalls (check every time)

- **Dull colours**: OpenCV drops the ICC profile and converts to 8 bits. Never deliver a file
  written directly by cv2: always go through `finalize.py`.
- **LaMa at full resolution on a big hole** → a grey blob shaped like the silhouette. Downscale
  (1/3, or 1/6 on a very big hole).
- **The generator extends neighbouring clothes** when their colour halo is in the starting image:
  use `--clean-hue`, put the garment words in the negative prompt, and check the person's width
  to the pixel.
- **Prompt words create objects**: "belt loop" added a belt loop. Describe only what should be
  visible, and put unwanted objects in the negative prompt.
- **Shadows are part of the object**: a car, an umbrella or a cyclist leaves a contact or cast
  shadow that SAM rarely includes. Left out, it comes back as a dark block (LaMa) or as a new
  object of the same shape (generators). Add it to the spec, then check the orange part of
  `mask_preview.jpg`:
  - `"shadow": true`: each object's attached shadow, found by darkness against the ground
    around it. For a short or overhead-sun shadow on an even ground: people and parasols on a
    beach, the black under a car. Not for backlight or a ground already full of other shadows.
  - `{"text": "shadow", "threshold": 0.4, "touching": true}` as a target entry (SAM 3): long
    cast shadows (low sun, backlight). It keeps only the shadows that reach the object, not
    those of a railing or of the next bike; raise `"close"` to 61 to fill the gaps left by
    cracks or joints. Lower the threshold to 0.3 if a shadow is missing, and check that no
    neighbour's shadow came with it.
  Fill a removed shadow on plain ground with LaMa: FLUX.2 redrew the cyclist's shadow as paler
  bands of the same shape, and painted the wall behind a car a shade off, in the car's outline.
- **Skin is not a background**: LaMa copies the redness or shadow next to a spot into it (a
  pimple on the nose barely changed; a dark circle came back darker, copied from the shadowed
  side of the face), and a plain blur makes plastic skin. Use `skin.py`: it changes colour and
  shading only and keeps the grain. Wrinkles are the size of the grain, so only its
  across-the-lines smoothing removes them without flattening the neck or the chin's shadow.
- **A print or lettering leaves its outline** with a tight mask: dilate it by 25 px or more.
  SAM 3 finds lettering with "words", not with "text".
- **FLUX.2 copies its init**: it sees the init as a reference, so a smudge or blob left by LaMa
  comes back as a figure, a face or the removed object's shape. Look at the init first; if it
  shows a shape, use another LaMa scale or SDXL. On a busy scene (crowd), the 1/6 init sometimes
  gives a better passer-by: try both when 1/3 comes back flat. On graffiti FLUX.2 may paste a
  photo of a face into the wall: use SDXL there.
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
