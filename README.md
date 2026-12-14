# Onyrix

**Photographs of places that cannot exist.**

Onyrix is a small, fully local image system that makes surreal scenes look like real analog photographs. Examples include a wall of cloud circling a quiet meadow, an ocean hanging upside down in the sky, and a lighthouse leaning into a storm. The aim is a picture you would believe was shot on film, until you look twice.

It runs on a laptop with a 4 GB GPU and uses Stable Diffusion 1.5, a custom LoRA trained on real Creative Commons photographs, and ControlNet in ComfyUI.

![The eye of a hurricane over a calm green meadow](docs/images/hurricane_eye.jpg)
<sub><i>Hurricane eye</i>: a colossal ring of cloud around a soft, sunlit meadow, built from three real photographs and re-photographed by the model.</sub>

---

## Gallery

### Impossible landscapes

![Ocean hanging in the sky above fields, a boat drifting in it](docs/images/ocean_boat.jpg)
<sub><b>Ocean overhead.</b> The sea hangs above the fields, and a fishing boat drifts in it.</sub>

| | | |
|:-:|:-:|:-:|
| ![Two towering walls of cloud standing on a green meadow](docs/images/cloud_walls.jpg) | ![A lighthouse tilted into a storm sea](docs/images/tilted_lighthouse.jpg) | ![A forest hanging upside down above a ruined abbey](docs/images/hanging_forest.jpg) |
| **Cloud walls.** Two pillars of cloud stand on the meadow. | **Tilted lighthouse.** A lighthouse leans into a rolling storm. | **Hanging forest.** A forest grows upside down above a ruined abbey. |

### From the LoRA alone (text prompt only, no collage)

| | | | |
|:-:|:-:|:-:|:-:|
| ![Tower in the sea](docs/images/tower_in_sea.jpg) | ![Ship in fog](docs/images/ship_in_fog.jpg) | ![Cathedral in fog](docs/images/cathedral_in_fog.jpg) | ![Spiral stair into cloud](docs/images/spiral_stair.jpg) |
| Tower in the sea | Wreck in the fog | Cathedral in the fog | Stair into the cloud |

### Eyes

| | |
|:-:|:-:|
| ![Eye with a two-toned yin-yang iris](docs/images/eye_yinyang.jpg) | ![Eye with the words "still here" curving around the iris](docs/images/eye_still_here.jpg) |
| **Taijitu iris.** The eye's own iris fibres, re-toned light and dark along an S-curve. | **"still here"**, written on the white of the eye and following its curve. |

![Ink drawing of an eye with the handwritten words "don't blink"](docs/images/eye_drawn_dont_blink.jpg)
<sub><i>Drawn eye</i>: "it was looking before you came in … don't blink"</sub>

---

## How it works

Text prompts alone cannot arrange impossible geometry. Ask SD1.5 for "an ocean in the sky" and it moves the ocean back down to the ground. So Onyrix works like a darkroom: the impossible arrangement is first **built from real photographs**, and the model then **re-photographs** it into one coherent image.

```mermaid
flowchart LR
    A[CC / public-domain photos<br/>Openverse · Wikimedia · NASA] --> B[Filter + caption<br/>CLIP · Florence-2]
    B --> C[LoRA training<br/>onyrix-photo v1]
    A --> D[Collage<br/>YAML layers: masks, keys,<br/>levels, warps, text]
    D --> E[img2img re-photograph<br/>RV 5.1 + LoRA + ControlNet<br/>depth · canny · masked redraw]
    C --> E
    E --> F[2× upscale + film grain]
```

![Collage → render → final](docs/images/process_hurricane.jpg)

1. **Dataset.** About 1,200 real photographs (Creative Commons and public domain) of fog, storms, sea, ruins and empty land, collected from Openverse, Wikimedia Commons and NASA. They were filtered with CLIP and an aesthetic score, captioned with Florence-2 and CLIP, and de-duplicated. Posed people, portraits and CG renders are excluded on purpose.
2. **LoRA (`onyrix-photo`).** A UNet-only LoRA on Realistic Vision 5.1: rank 32, alpha 16, AdamW8bit, lr 1e-4. Epoch 4 was chosen from 8. It teaches *texture*, not subject matter: muted film colour, grain, soft haze and real optics. The trigger is `onyrix photo`.
3. **Collage.** Each scene is a YAML file of layers taken from real photos. The tools are soft masks, luminance keys, levels, blend modes, a "bowl" warp for ring geometry, and text set along curves. See [`src/onyrix/inference/collage.py`](src/onyrix/inference/collage.py).
4. **Re-photograph.** img2img at 0.5–0.7 denoise, guided by a depth map (Depth Anything V2) and canny edges. A masked redraw lets the model repaint only the impossible part (for example the sky) and pastes the real pixels back everywhere else.
5. **Finish.** A 2× hires pass with a tiled VAE, then film grain.

### Rules learned along the way

- **Build the impossible thing out of the photo, not on top of it.** The yin-yang iris is not a painted symbol. It is the eye's own iris, lifted on one side and sunk on the other. The ocean overhead is a real shelf cloud whose light already matches the sea.
- **Pick sources whose light already agrees.** Re-toning existing pixels under a mask looks real, while painting new ones looks pasted on.
- **Geometry has to be photographic.** A wall of constant height all around the camera appears in a wide shot as a band whose top edge curves *up* at the sides. The `bowl` warp builds that shape.
- **Text follows the surface.** Words on an eye are set on a circle concentric with the iris and softened to the photo's focus.
- **Mood over spectacle.** Fog, muted colour or black and white, one lone monument in an empty space.

---

## Inspiration

The direction came from a set of surreal photo edits seen on social media. They were used only as art direction, never as training data. The ideas and what Onyrix made from them:

| Reference idea | Onyrix result |
|---|---|
| Towering cloud walls standing over a wildflower meadow | *Cloud walls*, then the *Hurricane eye* (the walls closed into a ring) |
| A famous iron tower tipped over into a stormy sea | *Tilted lighthouse* |
| A great bridge broken and fading into fog | *Wreck in the fog* |
| A giant figure standing beside a landmark in the sea | *Tower in the sea* |
| A gothic façade rising out of a marsh | *Cathedral in the fog* |
| A black-and-white macro eye with words written around it | *"still here"* and the drawn eyes |
| An iris shaped like a yin-yang | *Taijitu iris* |

The project's own taste settled quickly: fog, muted or monochrome tones, minimal compositions and a single monument in emptiness.

---

## Running it

**Hardware.** Developed on an RTX 3050 Laptop GPU (4 GB). A 512×768 render takes about 11–15 s, and a 2× upscale to 1536×1024 takes about 60 s. LoRA training runs at about 1.75 it/s. On ASUS laptops, use the *Performance* fan profile, or the GPU may throttle to idle clocks.

```bash
python -m venv .venv && source .venv/Scripts/activate   # Windows Git Bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install transformers -e .
git clone https://github.com/comfyanonymous/ComfyUI            # inference backend, in ./ComfyUI
pip install -r ComfyUI/requirements.txt
python scripts/download_models.py                               # SD1.5 / RV 5.1, VAE, ControlNets
```

Render a scene. ComfyUI is started automatically, and the results go to `outputs/render/<config>/<job>/`:

```bash
python -m onyrix.inference.render --config configs/render/cloud_ring_v1.yaml
```

Each job saves `collage.png` (the hand-built composite) and `d<denoise>_s<seed>.png` (the re-photographed versions). Browse and pick favourites:

```bash
python -m onyrix.eval.review        # writes outputs/review/index.html
```

The trained LoRA weights and the source photo cache are not in the repo. Train your own with [`scripts/train_lora.sh`](scripts/train_lora.sh) and the [kohya sd-scripts](https://github.com/kohya-ss/sd-scripts) configs in [`configs/train/`](configs/train/).

## Repository layout

```
configs/
  render/        scene recipes: collage layers + prompt + redraw mask + sampler settings
  train/         kohya LoRA training configs
  eval/          prompt sets for evaluating checkpoints
src/onyrix/
  dataset/       collect (Openverse / Wikimedia / NASA), relevance + aesthetic filters, captions
  inference/     collage builder, ComfyUI workflows + client, depth, film finish
  eval/          baseline vs LoRA metrics, the review / picks page
scripts/         model download, LoRA training, simple silhouette assets
docs/            README images and photo credits
```

## Status

- [x] Dataset pipeline, onyrix-photo LoRA v1
- [x] Collage → re-photograph renderer with masked redraw and ControlNet
- [x] First finals: impossible landscapes and eyes
- [ ] More scenes, then an `onyrix-world` LoRA trained on the picked results
- [ ] Better text fidelity in the drawn eyes after redraw

---

## References

**Models and tools**
- [Stable Diffusion v1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5): Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models*, CVPR 2022 ([arXiv:2112.10752](https://arxiv.org/abs/2112.10752))
- [Realistic Vision V5.1](https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE) (base checkpoint) and [sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse)
- ControlNet: Zhang, Rao and Agrawala, *Adding Conditional Control to Text-to-Image Diffusion Models*, ICCV 2023 ([arXiv:2302.05543](https://arxiv.org/abs/2302.05543)); [v1.1 fp16 weights](https://huggingface.co/comfyanonymous/ControlNet-v1-1_fp16_safetensors)
- LoRA: Hu et al., *Low-Rank Adaptation of Large Language Models*, 2021 ([arXiv:2106.09685](https://arxiv.org/abs/2106.09685))
- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2): Yang et al., 2024 ([arXiv:2406.09414](https://arxiv.org/abs/2406.09414))
- [Florence-2](https://huggingface.co/microsoft/Florence-2-large): Xiao et al., 2023 ([arXiv:2311.06242](https://arxiv.org/abs/2311.06242))
- CLIP: Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, 2021 ([arXiv:2103.00020](https://arxiv.org/abs/2103.00020))
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) · [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts)

**Photo sources**
- [Openverse](https://openverse.org) · [Wikimedia Commons](https://commons.wikimedia.org) · [NASA Image and Video Library](https://images.nasa.gov)

## Credits and licence

The scenes are built from photographs by the people listed in **[docs/CREDITS.md](docs/CREDITS.md)**. Several are CC BY-SA, so the images in `docs/images/` are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

The code is released under the [MIT License](LICENSE). The model weights it builds on carry their own licences (SD1.5 and its derivatives use CreativeML OpenRAIL-M).
