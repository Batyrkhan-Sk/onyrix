"""Build ComfyUI API-format workflows (node graphs as dicts) for Onyrix generation."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class LoraSpec:
    name: str                  # file name inside models/loras
    strength_model: float = 1.0
    strength_clip: float = 1.0


@dataclass
class ControlSpec:
    model: str                 # file in models/controlnet
    image: str                 # image name in ComfyUI's input dir (see ComfyClient.upload_image)
    strength: float = 0.6
    start: float = 0.0         # fraction of sampling where the control starts / stops acting
    end: float = 0.8
    preprocess: str = "none"   # "canny": edge map computed in ComfyUI; "none": image is the control map
    canny_low: float = 0.2
    canny_high: float = 0.5


@dataclass
class Txt2ImgSpec:
    ckpt: str
    prompt: str
    negative: str
    seed: int
    width: int = 512
    height: int = 512
    steps: int = 30
    cfg: float = 6.5
    sampler: str = "dpmpp_2m"
    scheduler: str = "karras"
    vae: str | None = None     # external VAE file in models/vae; None = checkpoint's VAE
    loras: list[LoraSpec] = field(default_factory=list)
    tiled_vae: bool = False    # VAEDecodeTiled: lower peak VRAM for large images
    filename_prefix: str = "onyrix"
    init_image: str | None = None   # img2img: uploaded image name; its size sets the output size
    denoise: float = 1.0            # img2img: 0 = keep the init image, 1 = ignore it
    upscale_by: float = 1.0         # img2img: enlarge the init image first (hires/detail pass)
    controls: list[ControlSpec] = field(default_factory=list)
    mask_image: str | None = None   # img2img: uploaded mask, white = redraw, black = keep the init pixels exactly


def txt2img(spec: Txt2ImgSpec) -> dict:
    """Return an API-format workflow:
    checkpoint -> (LoRAs) -> text encode -> (ControlNets) -> KSampler -> decode -> save.
    With init_image the latent comes from VAE-encoding that image (img2img) instead of noise."""
    wf: dict[str, dict] = {
        "ckpt": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": spec.ckpt}},
    }
    model, clip = ["ckpt", 0], ["ckpt", 1]
    for i, lora in enumerate(spec.loras):
        node = f"lora{i}"
        wf[node] = {"class_type": "LoraLoader", "inputs": {
            # ComfyUI lists sub-folder files with the OS separator ("dir\\file" on Windows)
            "lora_name": lora.name.replace("/", os.sep), "strength_model": lora.strength_model,
            "strength_clip": lora.strength_clip, "model": model, "clip": clip}}
        model, clip = [node, 0], [node, 1]

    vae = ["ckpt", 2]
    if spec.vae:
        wf["vae"] = {"class_type": "VAELoader", "inputs": {"vae_name": spec.vae}}
        vae = ["vae", 0]

    wf["pos"] = {"class_type": "CLIPTextEncode", "inputs": {"text": spec.prompt, "clip": clip}}
    wf["neg"] = {"class_type": "CLIPTextEncode", "inputs": {"text": spec.negative, "clip": clip}}
    pos, neg = ["pos", 0], ["neg", 0]

    for i, c in enumerate(spec.controls):
        wf[f"cn_img{i}"] = {"class_type": "LoadImage", "inputs": {"image": c.image}}
        hint = [f"cn_img{i}", 0]
        if c.preprocess == "canny":
            wf[f"cn_pre{i}"] = {"class_type": "Canny", "inputs": {
                "image": hint, "low_threshold": c.canny_low, "high_threshold": c.canny_high}}
            hint = [f"cn_pre{i}", 0]
        wf[f"cn{i}"] = {"class_type": "ControlNetLoader", "inputs": {"control_net_name": c.model}}
        wf[f"cn_apply{i}"] = {"class_type": "ControlNetApplyAdvanced", "inputs": {
            "positive": pos, "negative": neg, "control_net": [f"cn{i}", 0], "image": hint,
            "strength": c.strength, "start_percent": c.start, "end_percent": c.end, "vae": vae}}
        pos, neg = [f"cn_apply{i}", 0], [f"cn_apply{i}", 1]

    if spec.init_image:
        wf["init"] = {"class_type": "LoadImage", "inputs": {"image": spec.init_image}}
        pixels = ["init", 0]
        if spec.upscale_by != 1.0:              # hires pass: enlarge, then re-detail with low denoise
            wf["upscale"] = {"class_type": "ImageScaleBy", "inputs": {
                "image": pixels, "upscale_method": "lanczos", "scale_by": spec.upscale_by}}
            pixels = ["upscale", 0]
        wf["latent"] = ({"class_type": "VAEEncodeTiled", "inputs": {
                            "pixels": pixels, "vae": vae, "tile_size": 512, "overlap": 64,
                            "temporal_size": 64, "temporal_overlap": 8}}
                        if spec.tiled_vae else
                        {"class_type": "VAEEncode", "inputs": {"pixels": pixels, "vae": vae}})
        if spec.mask_image:                     # only the white area of the mask is re-sampled
            wf["mask"] = {"class_type": "LoadImageMask", "inputs": {"image": spec.mask_image, "channel": "red"}}
            wf["masked_latent"] = {"class_type": "SetLatentNoiseMask",
                                   "inputs": {"samples": ["latent", 0], "mask": ["mask", 0]}}
    else:
        wf["latent"] = {"class_type": "EmptyLatentImage",
                        "inputs": {"width": spec.width, "height": spec.height, "batch_size": 1}}

    wf.update({
        "sampler": {"class_type": "KSampler", "inputs": {
            "seed": spec.seed, "steps": spec.steps, "cfg": spec.cfg,
            "sampler_name": spec.sampler, "scheduler": spec.scheduler,
            "denoise": spec.denoise if spec.init_image else 1.0,
            "model": model, "positive": pos, "negative": neg,
            "latent_image": ["masked_latent" if spec.init_image and spec.mask_image else "latent", 0]}},
        "decode": ({"class_type": "VAEDecodeTiled",
                    "inputs": {"samples": ["sampler", 0], "vae": vae, "tile_size": 512,
                               "overlap": 64, "temporal_size": 64, "temporal_overlap": 8}}
                   if spec.tiled_vae else
                   {"class_type": "VAEDecode", "inputs": {"samples": ["sampler", 0], "vae": vae}}),
        "save": {"class_type": "SaveImage",
                 "inputs": {"filename_prefix": spec.filename_prefix, "images": ["decode", 0]}},
    })
    if spec.init_image and spec.mask_image:
        # paste the untouched init pixels back outside the mask (no VAE round-trip softening there)
        if spec.upscale_by != 1.0:
            wf["mask_img"] = {"class_type": "MaskToImage", "inputs": {"mask": ["mask", 0]}}
            wf["mask_img_up"] = {"class_type": "ImageScaleBy", "inputs": {
                "image": ["mask_img", 0], "upscale_method": "bilinear", "scale_by": spec.upscale_by}}
            wf["mask_up"] = {"class_type": "ImageToMask", "inputs": {"image": ["mask_img_up", 0], "channel": "red"}}
            keep_src = ["mask_up", 0]
        else:
            keep_src = ["mask", 0]
        wf["keep"] = {"class_type": "InvertMask", "inputs": {"mask": keep_src}}
        wf["composite"] = {"class_type": "ImageCompositeMasked", "inputs": {
            "destination": ["decode", 0], "source": pixels, "x": 0, "y": 0,
            "resize_source": False, "mask": ["keep", 0]}}
        wf["save"]["inputs"]["images"] = ["composite", 0]
    return wf
