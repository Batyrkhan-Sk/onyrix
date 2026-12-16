"""Download the base models used by Onyrix into models/ (shared by ComfyUI, training, eval).

  python scripts/download_models.py            # all
  python scripts/download_models.py sd15 vae   # subset
  python scripts/download_models.py klein klein_te klein_vae   # people / fashion branch (8.3 GB)

SD1.5 is only published as a 4.27 GB fp32 single file; it is converted to fp16 (2.1 GB) and
the fp32 file is deleted. All models: CreativeML OpenRAIL-M (SD1.5, Realistic Vision) / MIT (VAE).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "sd15": {
        "repo": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "file": "v1-5-pruned-emaonly.safetensors",
        "dest": "models/checkpoints/sd15_v1-5-pruned-emaonly_fp16.safetensors",
        "to_fp16": True,
    },
    "rv51": {
        "repo": "SG161222/Realistic_Vision_V5.1_noVAE",
        "file": "Realistic_Vision_V5.1_fp16-no-ema.safetensors",
        "dest": "models/checkpoints/realisticVision_v51_fp16_noema.safetensors",
        "to_fp16": False,
    },
    "vae": {
        "repo": "stabilityai/sd-vae-ft-mse-original",
        "file": "vae-ft-mse-840000-ema-pruned.safetensors",
        "dest": "models/vae/vae-ft-mse-840000-ema-pruned.safetensors",
        "to_fp16": False,
    },
    # ControlNet 1.1 for SD1.5 (OpenRAIL), fp16 repacks: keep a collage's structure during img2img
    "cn_canny": {
        "repo": "comfyanonymous/ControlNet-v1-1_fp16_safetensors",
        "file": "control_v11p_sd15_canny_fp16.safetensors",
        "dest": "models/controlnet/control_v11p_sd15_canny_fp16.safetensors",
        "to_fp16": False,
    },
    "cn_depth": {
        "repo": "comfyanonymous/ControlNet-v1-1_fp16_safetensors",
        "file": "control_v11f1p_sd15_depth_fp16.safetensors",
        "dest": "models/controlnet/control_v11f1p_sd15_depth_fp16.safetensors",
        "to_fp16": False,
    },
    # FLUX.2 klein 4B (Apache-2.0): people / fashion branch. 4 steps, accepts reference photos, so one
    # face and one outfit can be carried from picture to picture without training
    "klein": {
        "repo": "black-forest-labs/FLUX.2-klein-4b-fp8",
        "file": "flux-2-klein-4b-fp8.safetensors",
        "dest": "models/diffusion_models/flux-2-klein-4b-fp8.safetensors",
        "to_fp16": False,
    },
    "klein_te": {
        "repo": "Comfy-Org/flux2-klein-4B",
        "file": "split_files/text_encoders/qwen_3_4b_fp4_flux2.safetensors",
        "dest": "models/text_encoders/qwen_3_4b_fp4_flux2.safetensors",
        "to_fp16": False,
    },
    "klein_vae": {
        "repo": "Comfy-Org/flux2-klein-4B",
        "file": "split_files/vae/flux2-vae.safetensors",
        "dest": "models/vae/flux2-vae.safetensors",
        "to_fp16": False,
    },
}


def fetch(key: str) -> None:
    spec = MODELS[key]
    dest = ROOT / spec["dest"]
    if dest.exists():
        print(f"[{key}] already present: {dest.relative_to(ROOT)}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = ROOT / "models" / ".download"
    print(f"[{key}] downloading {spec['repo']}/{spec['file']} ...", flush=True)
    path = Path(hf_hub_download(spec["repo"], spec["file"], local_dir=tmp_dir))
    if spec["to_fp16"]:
        print(f"[{key}] converting to fp16 ...", flush=True)
        sd = load_file(path)
        sd = {k: (v.half() if v.is_floating_point() else v) for k, v in sd.items()}
        save_file(sd, dest)
        del sd
        path.unlink()
    else:
        path.replace(dest)
    print(f"[{key}] -> {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    for k in (sys.argv[1:] or list(MODELS)):
        fetch(k)
