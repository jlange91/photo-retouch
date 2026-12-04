# Third-party models and software

None of the models below is included in this repository. `install.py` downloads them from
their official sources; each keeps its own licence, which you accept by installing it.

| Component | Author | Licence | Link |
|---|---|---|---|
| Segment Anything (code and ViT-H / ViT-B weights) | Meta AI | Apache 2.0 | https://github.com/facebookresearch/segment-anything |
| SAM 3 (optional, `--sam3`) | Meta AI | SAM License (use, modification and redistribution allowed; trade-control and military-use restrictions) | https://huggingface.co/facebook/sam3 |
| LaMa (big-lama weights) | Samsung AI Center (Suvorov et al., 2021) | Apache 2.0 | https://github.com/advimman/lama |
| IOPaint (hosts the big-lama TorchScript weights; LaMa pre/post-processing follows its code) | Sanster | Apache 2.0 | https://github.com/Sanster/IOPaint |
| SDXL Inpainting 0.1 | Hugging Face Diffusers team, based on Stability AI's SDXL 1.0 | CreativeML Open RAIL++-M | https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1 |
| FLUX.2 [klein] 4B (optional, `--gen flux`) | Black Forest Labs | Apache 2.0 | https://huggingface.co/black-forest-labs/FLUX.2-klein-4B |
| Diffusers, Transformers, Accelerate | Hugging Face | Apache 2.0 | https://github.com/huggingface |
| PyTorch | PyTorch Foundation | BSD-3-Clause | https://pytorch.org |
| OpenCV | OpenCV team | Apache 2.0 | https://opencv.org |
| Pillow (with LittleCMS) | Pillow contributors | MIT-CMU (HPND) | https://python-pillow.org |

## SDXL Inpainting: use restrictions

The CreativeML Open RAIL++-M licence allows personal and commercial use, but its Attachment A
forbids certain uses (among others: violating laws, harming minors, generating false
information to harm others, defamation, harassment, impersonation without consent, discrimination).
These restrictions apply to anyone using this skill with SDXL. Full text:
https://github.com/Stability-AI/generative-models/blob/main/model_licenses/LICENSE-SDXL1.0

## Example photos (`docs/images/`)

The before/after examples in the README are edited from photos released under CC0 (public
domain dedication). Credit is given as a courtesy.

| File | Author | Source |
|---|---|---|
| `remove-person-*.jpg` | Nadia Jamnik | https://commons.wikimedia.org/wiki/File:Woman_walking_on_a_sand_beach_(Unsplash).jpg |
| `erase-distraction-*.jpg` | Tomas Salas | https://commons.wikimedia.org/wiki/File:Man_looking_at_the_boat_(Unsplash).jpg |
| `fix-clothing-*.jpg` | William Stitt | https://commons.wikimedia.org/wiki/File:Man_in_shirt_posing_(Unsplash).jpg |
