"""Rough photo collages as img2img starting points for impossible scenes.

A collage only needs the right *structure* (a tilted tower, an upside-down forest, a wall of cloud);
img2img + the onyrix-photo LoRA then re-photographs it so light, grain and edges become coherent.
Layers come from real, licence-clean photos of the dataset (by uid) or any local file.

Layer keys:
  src       dataset uid (16 hex chars), a file path, a solid colour "#rrggbb", or "@streaks"
            (procedural vertical streaks: falling water / rain curtains; use with blend: screen)
  box       [x, y, w, h] on the canvas (pixels); default = whole canvas
  fit       cover (fill box, crop) | contain (fit inside box) — default cover
  crop      [left, top, right, bottom] fractions of the source to use first, default [0, 0, 1, 1]
  flip      h | v | hv
  rotate    degrees counter-clockwise (after fit; the box grows to hold the rotated layer)
  mask      rect | ellipse | dome_down | fade_top | fade_bottom | fade_left | fade_right   (alpha shape;
            dome_down = flat top edge, half-ellipse below — a body of water seen from below)
  feather   blur radius of the mask edge in pixels (default 12; 0 for layers without a box)
  rough     pixels of low-frequency jitter on the mask edge (default 0) — breaks perfect geometric
            outlines (ellipses, rectangles) that read as "pasted in"
  opacity   0..1 (default 1)
  where_dark   [lo, hi] luminance (0..1) of the canvas underneath: full effect below lo, none above hi —
               the layer follows the shape of dark things already in the photo (a cloud, a shadow)
  where_bright [lo, hi] the opposite: none below lo, full above hi
  blend     normal | multiply | screen | overlay | soft_light | color (default normal) — colour/texture
            layers that tint what is underneath instead of covering it; color keeps the canvas luminance
  key       top | bottom | left | right — make the background transparent: the median colour of that
            border band (e.g. a clear sky) and everything close to it is keyed out, leaving the subject
  key_tol   colour distance (0..441) that counts as background, default 60; key_ramp soft edge, default 40
            key: dark | bright instead keys on the source's own luminance — keep pixels darker (brighter)
            than key_range [lo, hi] (0..1, default [0.25, 0.45]): silhouettes against a bright sky/sea
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

DATA = Path("data")
_RAW_INDEX: dict[str, Path] | None = None


def resolve_src(src: str) -> Path:
    global _RAW_INDEX
    p = Path(src)
    if p.exists():
        return p
    if _RAW_INDEX is None:
        _RAW_INDEX = {}
        with (DATA / "registry" / "relevance.jsonl").open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                _RAW_INDEX[r["uid"]] = DATA / r["file"]
    if src in _RAW_INDEX:
        return _RAW_INDEX[src]
    raise FileNotFoundError(f"layer source not found: {src}")


def _mask(size: tuple[int, int], kind: str, feather: int) -> Image.Image:
    w, h = size
    m = Image.new("L", size, 0)
    d = ImageDraw.Draw(m)
    inset = feather
    if kind == "ellipse":
        d.ellipse([inset, inset, w - inset, h - inset], fill=255)
    elif kind == "dome_down":
        d.ellipse([inset, inset - (h - 2 * inset), w - inset, h - inset], fill=255)
    elif kind.startswith("fade_"):
        side = kind[5:]
        grad = Image.linear_gradient("L")            # 256x256, black (top) -> white (bottom)
        if side == "top":                            # transparent at the top edge
            g = grad
        elif side == "bottom":
            g = grad.rotate(180)
        elif side == "left":
            g = grad.rotate(90)                      # black at the left edge
        else:
            g = grad.rotate(-90)
        m = g.resize(size)
        if feather:
            # also soften the three hard edges a little
            edge = Image.new("L", size, 0)
            ImageDraw.Draw(edge).rectangle([inset // 2, inset // 2, w - inset // 2, h - inset // 2], fill=255)
            m = ImageChops.multiply(m, edge.filter(ImageFilter.GaussianBlur(feather / 2)))
        return m
    else:
        d.rectangle([inset, inset, w - inset, h - inset], fill=255)
    return m.filter(ImageFilter.GaussianBlur(feather)) if feather else m


def _rough(m: Image.Image, amount: float, seed: int) -> Image.Image:
    """Jitter a mask's edge with low-frequency noise: blur, add noise, re-threshold."""
    if amount <= 0:
        return m
    w, h = m.size
    rng = np.random.default_rng(seed)
    cell = max(4, int(amount * 1.5))
    n = rng.standard_normal((max(2, h // cell), max(2, w // cell))).astype(np.float32)
    n = np.asarray(Image.fromarray(n).resize((w, h), Image.BICUBIC))
    n = n / (np.abs(n).max() + 1e-6)
    a = np.asarray(m.filter(ImageFilter.GaussianBlur(amount)), dtype=np.float32) / 255
    a = np.clip((a - 0.5 + 0.35 * n) * 4 + 0.5, 0, 1)
    return Image.fromarray((a * 255).astype(np.uint8), "L")


def _streaks(size: tuple[int, int], seed: int) -> Image.Image:
    """Vertical streak texture (falling water / rain): noise stretched tall, mixed at two scales."""
    w, h = size
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), np.float32)
    for xs, ys, wt in ((2, 24, 0.6), (5, 60, 0.4)):
        n = rng.standard_normal((max(2, h // ys), max(2, w // xs))).astype(np.float32)
        out += wt * np.asarray(Image.fromarray(n).resize((w, h), Image.BICUBIC))
    out = np.clip((out - out.mean()) / (3 * out.std() + 1e-6) + 0.5, 0, 1) ** 1.6
    # clump into a few curtains: low-frequency envelope across x, ~40% of the width carries water
    env = rng.standard_normal(max(3, w // 70)).astype(np.float32)
    env = np.asarray(Image.fromarray(env[None, :]).resize((w, 1), Image.BICUBIC))[0]
    env = np.clip((env - np.quantile(env, 0.6)) / (env.std() + 1e-6) * 2.5, 0, 1)
    out *= env[None, :]
    return Image.fromarray((out * 255).astype(np.uint8), "L").convert("RGB")


def _where(under: Image.Image, rng_: list, dark: bool) -> Image.Image:
    lo, hi = rng_
    lum = np.asarray(under.convert("L"), dtype=np.float32) / 255
    a = (hi - lum) / max(hi - lo, 1e-6) if dark else (lum - lo) / max(hi - lo, 1e-6)
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(2))


def _blend(base: Image.Image, top: Image.Image, mode: str) -> Image.Image:
    if mode == "normal":
        return top
    b = np.asarray(base, dtype=np.float32) / 255
    t = np.asarray(top, dtype=np.float32) / 255
    if mode == "multiply":
        o = b * t
    elif mode == "screen":
        o = 1 - (1 - b) * (1 - t)
    elif mode == "overlay":
        o = np.where(b < 0.5, 2 * b * t, 1 - 2 * (1 - b) * (1 - t))
    elif mode == "soft_light":
        o = (1 - 2 * t) * b * b + 2 * t * b
    elif mode == "color":                       # hue/saturation of top, luminance of base
        wts = np.array([0.299, 0.587, 0.114], dtype=np.float32)
        o = t + ((b @ wts) - (t @ wts))[..., None]
    else:
        raise ValueError(f"unknown blend mode: {mode}")
    return Image.fromarray((np.clip(o, 0, 1) * 255 + 0.5).astype(np.uint8))


def _key_alpha(im: Image.Image, side: str, tol: float, ramp: float) -> Image.Image:
    """Alpha that removes pixels close to the median colour of one border band (chroma-key style)."""
    a = np.asarray(im, dtype=np.float32)
    h, w = a.shape[:2]
    if side in ("dark", "bright"):                  # luminance key on the source itself
        lo, hi = tol
        lum = (a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)) / 255
        alpha = (hi - lum) / max(hi - lo, 1e-6) if side == "dark" else (lum - lo) / max(hi - lo, 1e-6)
        return Image.fromarray((np.clip(alpha, 0, 1) * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(0.8))
    band = {"top": a[: max(2, h // 12)], "bottom": a[-max(2, h // 12):],
            "left": a[:, : max(2, w // 12)], "right": a[:, -max(2, w // 12):]}[side]
    ref = np.median(band.reshape(-1, 3), axis=0)
    dist = np.sqrt(((a - ref) ** 2).sum(-1))
    alpha = np.clip((dist - tol) / max(ramp, 1), 0, 1) * 255
    return Image.fromarray(alpha.astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(1.2))


def build(spec: dict) -> Image.Image:
    cw, ch = spec["canvas"]
    canvas = Image.new("RGB", (cw, ch), "gray")
    for li, layer in enumerate(spec["layers"]):
        src = str(layer["src"])
        src_alpha = None
        if src.startswith("#"):
            im = Image.new("RGB", (64, 64), src)
        elif src == "@streaks":
            bw, bh = layer.get("box", spec["canvas"])[2:] if "box" in layer else spec["canvas"]
            im = _streaks((bw, bh), seed=100 + li)
        else:
            raw = Image.open(resolve_src(src))
            im = raw.convert("RGB")
            if raw.mode in ("RGBA", "LA", "PA"):     # cut-out assets carry their own alpha
                src_alpha = raw.getchannel("A")
        l, t, r, b = layer.get("crop", [0, 0, 1, 1])
        box_px = (int(l * im.width), int(t * im.height), int(r * im.width), int(b * im.height))
        im = im.crop(box_px)
        key = src_alpha.crop(box_px) if src_alpha is not None else None
        if layer.get("key"):                         # computed before flips: band names refer to the source
            tol = (layer.get("key_range", [0.25, 0.45]) if layer["key"] in ("dark", "bright")
                   else layer.get("key_tol", 60))
            key = _key_alpha(im, layer["key"], tol, layer.get("key_ramp", 40))
        if "flip" in layer:
            if "h" in layer["flip"]:
                im = ImageOps.mirror(im)
                key = ImageOps.mirror(key) if key else None
            if "v" in layer["flip"]:
                im = ImageOps.flip(im)
                key = ImageOps.flip(key) if key else None
        x, y, w, h = layer.get("box", [0, 0, cw, ch])
        if layer.get("fit", "cover") == "contain":
            im = ImageOps.contain(im, (w, h))
            key = ImageOps.contain(key, (w, h)) if key else None
        else:
            im = ImageOps.fit(im, (w, h))
            key = ImageOps.fit(key, (w, h)) if key else None
        # full-canvas layers default to hard edges (a feathered base fades into the grey canvas = vignette)
        alpha = _mask(im.size, layer.get("mask", "rect"), layer.get("feather", 12 if "box" in layer else 0))
        alpha = _rough(alpha, layer.get("rough", 0), seed=li)
        if key is not None:
            alpha = ImageChops.multiply(alpha, key)
        if layer.get("opacity", 1.0) < 1.0:
            alpha = alpha.point(lambda v: int(v * layer["opacity"]))
        if layer.get("rotate"):
            rgba = im.convert("RGBA")
            rgba.putalpha(alpha)
            rgba = rgba.rotate(layer["rotate"], expand=True, resample=Image.BICUBIC)
            x -= (rgba.width - im.width) // 2
            y -= (rgba.height - im.height) // 2
            im, alpha = rgba.convert("RGB"), rgba.getchannel("A")
        under = canvas.crop((x, y, x + im.width, y + im.height))
        for k, dark in (("where_dark", True), ("where_bright", False)):
            if k in layer:
                alpha = ImageChops.multiply(alpha, _where(under, layer[k], dark))
        if layer.get("blend", "normal") != "normal":
            im = _blend(under, im, layer["blend"])
        canvas.paste(im, (x, y), alpha)
    return canvas
