# photo-retouch: local AI photo retouching for AI coding agents

[![test](https://github.com/jlange91/photo-retouch/actions/workflows/test.yml/badge.svg)](https://github.com/jlange91/photo-retouch/actions/workflows/test.yml)

An [Agent Skill](https://agentskills.io) that removes people and objects, erases distractions,
fixes clothing and rebuilds backgrounds in your photos. It works with
[Claude Code](https://claude.com/claude-code) and other agents that read `SKILL.md` skills
(Codex CLI, Gemini CLI, GitHub Copilot, Cursor, OpenCode...): see [Install](#install).
**Every retouching model runs on your computer**: the photo is never sent to an image service.
The agent, which drives the retouch, does see previews of it: see [Privacy](#privacy).

Ask your agent things like:

- "Remove the man on the left of `IMG_2041.jpg`"
- "Erase the power line in the sky"
- "His shirt is untucked on the right, fix it"
- "Clean up the branch in front of her face"
- "Remove the pimple on my nose and lighten my dark circles"

The agent selects the area, erases or regenerates it, shows you several variants, and then
writes a final file with the **same colour profile, bit depth and EXIF** as your original.

## Examples

| Before | After |
|---|---|
| ![A woman walking on a beach](docs/images/remove-person-before.jpg) | ![The same beach, empty](docs/images/remove-person-after.jpg) |
| *"Remove the woman and her shadow"*: Segment Anything selects her, LaMa fills the hole | |
| ![A sailboat on the horizon behind a man](docs/images/erase-distraction-before.jpg) | ![The same scene without the sailboat](docs/images/erase-distraction-after.jpg) |
| *"Erase the sailboat"*: LaMa alone, a few seconds | |
| ![A shirt hanging over the trousers](docs/images/fix-clothing-before.jpg) | ![The shirt tucked in, with a belt](docs/images/fix-clothing-after.jpg) |
| *"Tuck his shirt in"*: SDXL on a hand-drawn mask; one of five variants | |

SDXL is not deterministic: each seed gives a different result, so the agent generates several and
compares them up close before you choose. Here seeds 11 and 22 have two buckles on one belt, and
44 and 55 a lighter band of fabric above the belt; 33 was kept.

![Five SDXL variants of the tucked shirt next to the original](docs/images/fix-clothing-variants.jpg)

The same mask, prompt and seeds with FLUX.2 [klein] 4B (`install.py --gen flux`): the weave of
the shirt carries on, every belt has one buckle and the trousers get their fly and belt loops.

![SDXL and FLUX.2 variants of the tucked shirt, seed by seed](docs/images/fix-clothing-sdxl-vs-flux.jpg)

Photos: Nadia Jamnik, Tomas Salas and William Stitt on [Unsplash](https://unsplash.com), released
under CC0 (via [Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:Photographs_by_Unsplash)).
The images are reduced to 1200 px and stripped of metadata.

## How it works

| Step | Model | Role |
|---|---|---|
| Select | [Segment Anything](https://github.com/facebookresearch/segment-anything) (Meta) | Precise outline of the person or object from a box and a few points |
| Select by description (optional) | [SAM 3](https://huggingface.co/facebook/sam3) (Meta) | "the woman's shadow", "the birds": every matching instance, from text |
| Erase | [LaMa](https://github.com/advimman/lama) | Fills the hole with a coherent but smooth background |
| Generate | [FLUX.2 [klein] 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) or [SDXL Inpainting](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) | Paints real texture and detail from a text description |
| Skin | OpenCV (no AI) | Frequency separation: heals spots, lightens dark circles, smooths wrinkles across their direction; keeps pores and volume |
| Finalize | Pillow + LittleCMS | Restores the original ICC profile, 16-bit depth and metadata; untouched pixels stay identical |

The idea of chaining Segment Anything with an inpainting model comes from
[Inpaint-Anything](https://github.com/geekyutao/Inpaint-Anything) (Yu et al., 2023), and the LaMa
weights and their pre-processing from [IOPaint](https://github.com/Sanster/IOPaint). This skill adds an
agent workflow on top (the agent locates, protects neighbours, compares variants and checks the
result) and a lossless final export.

Small distractions use LaMa alone. People and large areas use all three, with the fill chosen
by the scene: LaMa on a plain background (sky, water, a plain wall), SDXL on a regular pattern
(a facade grid, tiles), FLUX.2 [klein] on a rich scene (a crowd, foliage). Clothing fixes use the
generator on the original. FLUX.2 [klein] gives clearly better texture and more coherent objects
than SDXL (see the comparison above) but is a 16 GB download and needs more memory: you choose at
install time, and can install both.

## Requirements

The installer picks the models to suit your machine: `install.py --check` prints the
recommendation, and the agent asks you before downloading anything.

| Machine | Recommended | Download | Selection | Generation |
|---|---|---|---|---|
| Mac with 24 GB+, or Nvidia 16 GB+ VRAM (or 12 GB+ with 32 GB RAM) | `--gen flux` | ~19 GB | SAM ViT-H | FLUX.2 [klein], ~30 s per variant |
| Mac with 16 GB, or Nvidia 6-12 GB VRAM | defaults | ~11 GB | SAM ViT-H | SDXL, ~1 min per variant |
| No GPU, or less than 16 GB of RAM | `--lite --sam vit_b` | ~3 GB | SAM ViT-B | none: LaMa removals only |

Any of them can add `--sam3` (+3.4 GB) to select by description (see below).

- With 6-8 GB of VRAM, SDXL automatically keeps parts of the model in RAM: it works, but slower.
- Without a GPU, small removals (LaMa) and SAM 3 work well; SDXL takes several minutes or more
  per variant, FLUX.2 over ten minutes.
- FLUX.2 [klein] needs about 16 GB of free memory while generating; below 20 GB of VRAM it keeps
  parts of the model in RAM.
- Intel Macs are not supported: PyTorch no longer publishes builds for them.
- AMD and Intel GPUs are untested (the scripts fall back to the CPU).
- Python 3.10-3.12, or [uv](https://docs.astral.sh/uv/) (recommended: it fetches Python 3.11 itself).

## Install

**1. Add the skill to your agent.**

The agent must be able to run shell commands on your machine and to look at images (a
vision-capable model): it reads a grid over the photo to place the selection and compares the
variants up close. Agents that only chat in a browser cannot run it.

*Claude Code*, as a plugin:

```
/plugin marketplace add jlange91/photo-retouch
/plugin install photo-retouch@photo-retouch
```

*Any other agent:* copy the folder `skills/photo-retouch/` into the skills folder your agent
reads. `.agents/skills/` (in a project) is the shared location most agents now read; otherwise:

| Agent | Personal (all projects) | Project |
|---|---|---|
| Claude Code | `~/.claude/skills/` | `.claude/skills/` |
| Codex CLI | `~/.codex/skills/` | `.agents/skills/` |
| Gemini CLI | `~/.gemini/skills/` | `.gemini/skills/` or `.agents/skills/` |
| GitHub Copilot | `~/.copilot/skills/` | `.github/skills/` |
| Cursor | `~/.cursor/skills/` | `.cursor/skills/` |
| OpenCode | `~/.config/opencode/skills/` | `.opencode/skills/` |

These paths change between versions: check your agent's documentation if the skill is not
picked up. For example:

```bash
git clone https://github.com/jlange91/photo-retouch
cp -R photo-retouch/skills/photo-retouch ~/.codex/skills/
```

How well the retouch turns out depends on the model behind the agent. Selection holds up with
small models, judging the variants does not. On an Apple M5 with 24 GB, Qwen3-VL 8B Instruct
(Ollama, Q4) located the targets of the example photos about as well as Claude (box overlap
0.96-0.97 with the SAM 3 mask) and chose the right tool, each answer in seconds, but picked a
defective variant when asked to compare them; the "thinking" variant often ran out of context
without answering. Left to drive the whole skill (Claude Code pointed at Ollama, 2 tries each),
Gemma 4 12B removed the sailboat cleanly once, but the small models never looked at the mask:
one run erased the man's cap instead, one deleted the photo, one tried to overwrite it. With a
local model, work on a copy, check the mask and choose the variant yourself.

**2. Install the models.** The agent offers to do it the first time you ask for a retouch (it asks
before downloading anything). To do it yourself, from the skill folder:

```bash
python3 install.py --check        # what is installed, and what to install on this machine
python3 install.py --recommended  # install that recommendation
python3 install.py                # SAM ViT-H + LaMa + SDXL: ~11 GB
python3 install.py --gen flux     # FLUX.2 [klein] instead of SDXL: ~19 GB, better detail
python3 install.py --lite         # no generator: ~3.5 GB, small removals only
python3 install.py --sam vit_b    # lighter selection model (0.4 GB instead of 2.6 GB)
python3 install.py --sam3         # add SAM 3 (3.4 GB): select by description, see below
```

Everything goes in `~/.cache/photo-retouch` (change it with `--home DIR` and the
`PHOTO_RETOUCH_HOME` environment variable). Uninstall by deleting that folder.

**Windows + Nvidia:** pip installs a CPU-only PyTorch on Windows by default. Take the CUDA
index URL from the selector on [pytorch.org](https://pytorch.org/get-started/locally/) (the
`--index-url https://download.pytorch.org/whl/cu...` part) and pass it to the installer:
`python install.py --torch-index https://download.pytorch.org/whl/cuXXX`. On Linux the default
PyTorch already includes CUDA.

**SAM 3 (optional):** Meta distributes its weights after you accept their conditions. Open
[huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3) with a Hugging Face
account, accept the terms, log in on your computer with `hf auth login` (or set `HF_TOKEN`),
then run `install.py --sam3`. Your token is only sent to huggingface.co. Without SAM 3, the agent
selects with a box and points, as before.

### What the installer downloads

Only from the official sources, each verified before use:

| File | Source | Size | Check |
|---|---|---|---|
| `sam_vit_h.pth` | dl.fbaipublicfiles.com (Meta) | 2.6 GB | SHA-256 |
| `sam_vit_b.pth` (optional) | dl.fbaipublicfiles.com (Meta) | 0.4 GB | SHA-256 |
| SAM 3 (optional, `--sam3`) | huggingface.co/facebook/sam3 | 3.4 GB | pinned to commit `3c879f3`, SHA-256 |
| `big-lama.pt` | github.com/Sanster/models (IOPaint) | 0.2 GB | SHA-256 |
| SDXL inpainting fp16 (default generator) | huggingface.co | 6.5 GB | pinned to commit `115134f` |
| FLUX.2 [klein] 4B (`--gen flux`) | huggingface.co/black-forest-labs | 16 GB | pinned to commit `e7b7dc2`, SHA-256 |
| Python packages | PyPI | 1-5 GB (Linux torch includes CUDA) | versions pinned in `requirements.txt` |

## Testing

`tests/smoke_test.py` runs the whole pipeline on synthetic images (selection, erasing, 16-bit
and colour-profile restoration, EXIF orientation, skin retouching) and checks the results numerically:

```bash
python3 skills/photo-retouch/install.py --lite --sam vit_b
python3 tests/smoke_test.py            # add --sdxl, --flux or --sam3 to test those models
```

GitHub Actions runs it on Linux, Windows and macOS on every push (CPU only: hosted runners have
no GPU). To test a clean Linux install locally:

```bash
docker build -f tests/docker/Dockerfile -t photo-retouch-test .
docker run --rm photo-retouch-test
```

## Privacy

The retouching itself is local: Segment Anything, LaMa, FLUX.2 and SDXL run on your machine,
the scripts never send anything over the network, and they run with Hugging Face offline mode
on. Network access is only used by `install.py` to download the models.

The agent's model, however, usually runs in the cloud, and it looks at images to do its job: a
grid over the photo to locate the target, the mask preview, the starting image of the
generator, and crops and 100% close-ups of the variants to compare them. Every image the agent
looks at is sent to the provider of its model (Anthropic for Claude, OpenAI for Codex, Google
for Gemini...), like anything else in your conversation. These are reduced or cropped views,
but they show the photo, including the faces in it. The prompts the agent writes for the
generator are sent too.

So the full-resolution files stay on your machine, but the content of the photo does not stay
private from that provider. Check its privacy settings (for Claude:
[claude.ai/settings/data-privacy-controls](https://claude.ai/settings/data-privacy-controls))
for how your conversations may be used. If a photo must not leave your machine at all, either
tell the agent not to look at it (give the target as coordinates or a description, check the
mask preview and choose between the variants yourself), or use an agent running a local vision
model, at the cost of a less reliable selection and comparison.

## Limitations

- A very large generated area is slightly softer than the rest of the photo (generated at
  ~1 megapixel, then upscaled). Invisible on a blurred background, visible on a large print.
- The generator (SDXL more than FLUX.2) sometimes invents details (a branch, a stain). The agent is instructed to inspect the result
  up close and remove them, but always check the final image yourself.
- Faces and hands are not regenerated well: the skill removes or fixes things around people.
  On people themselves it only retouches skin lightly (spots, dark circles, wrinkles), without
  AI, keeping the skin's texture.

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
