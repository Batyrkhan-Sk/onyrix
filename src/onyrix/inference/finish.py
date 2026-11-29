"""Final analog finishing for renders: film grain that behaves like film, not digital noise.

  - grain has a size (noise generated at 1/size resolution, upsampled + softened), not per-pixel speckle
  - luminance-weighted: strongest in midtones, weaker in deep shadows / clipped highlights (like film)
  - mostly monochrome with a little per-channel variation (colour film dye clouds)
  - seeded, so a finished image is reproducible

Usage:
  python -m onyrix.inference.finish IMG [IMG ...] [--strength 0.035] [--size 1.4] [--chroma 0.25] [--seed 0]
Writes <name>_film.png next to each input.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def film_grain(img: Image.Image, strength: float = 0.035, size: float = 1.4, chroma: float = 0.25,
               seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    a = np.asarray(img.convert("RGB"), dtype=np.float32) / 255
    h, w = a.shape[:2]
    gh, gw = max(1, int(h / size)), max(1, int(w / size))

    def field(channels: int) -> np.ndarray:
        n = rng.standard_normal((gh, gw, channels)).astype(np.float32)
        out = np.stack([np.asarray(Image.fromarray(n[..., c]).resize((w, h), Image.BICUBIC)) for c in range(channels)], -1)
        return out / (out.std() + 1e-6)

    mono = field(1)
    col = field(3)
    noise = (1 - chroma) * mono + chroma * col
    lum = a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    weight = (4 * lum * (1 - lum))[..., None] ** 0.7       # 0 at black/white, 1 at mid-grey
    out = np.clip(a + strength * weight * noise, 0, 1)
    return Image.fromarray((out * 255 + 0.5).astype(np.uint8))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--strength", type=float, default=0.035)
    ap.add_argument("--size", type=float, default=1.4)
    ap.add_argument("--chroma", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for p in map(Path, args.images):
        out = p.with_name(p.stem + "_film.png")
        film_grain(Image.open(p), args.strength, args.size, args.chroma, args.seed).save(out)
        print(out)


if __name__ == "__main__":
    main()
