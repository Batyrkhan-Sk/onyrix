"""Depth maps for the depth ControlNet (Depth Anything V2 Small, Apache-2.0, native in transformers).

Output convention matches ControlNet 1.1 depth: near = bright, far = dark, 3-channel PNG.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


def depth_maps(pairs: list[tuple[Path, Path]]) -> None:
    """Compute depth for each (image_path, out_path); loads the model once, frees it afterwards."""
    from transformers import pipeline
    device = 0 if torch.cuda.is_available() else -1
    pipe = pipeline("depth-estimation", model=MODEL, device=device)
    try:
        for src, out in pairs:
            img = Image.open(src).convert("RGB")
            d = np.asarray(pipe(img)["predicted_depth"].squeeze().float().cpu())
            d = (d - d.min()) / max(float(d.max() - d.min()), 1e-6)       # relative inverse depth: near = 1
            Image.fromarray((d * 255).astype(np.uint8)).resize(img.size, Image.BICUBIC).convert("RGB").save(out)
    finally:
        del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
