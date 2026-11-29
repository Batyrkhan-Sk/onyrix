"""Rough photo collages as img2img starting points for impossible scenes.

A collage only needs the right *structure* (a tilted tower, an upside-down forest, a wall of cloud);
img2img + the onyrix-photo LoRA then re-photographs it so light, grain and edges become coherent.
Layers come from real, licence-clean photos of the dataset (by uid) or any local file.

Layer keys:
  src       dataset uid (16 hex chars), a file path, a solid colour "#rrggbb", or "@streaks"
            (procedural vertical streaks: falling water / rain curtains; use with blend: screen),
            or "@text": handwritten text in ink — keys text (one line per line; YAML |), font (file in C:/Windows/Fonts
            or a path, default Inkfree.ttf), size (px, default 28), color (default "#1c1814"),
            spacing (line spacing factor, default 1.25), ink (0..1 unevenness, default 0.35), blur,
            or "@arctext": the same along a circle — center [x, y] and radius (canvas px), angle of the
            first letter (degrees, 0 = right, 90 = below), tracking; e.g. words curving around an iris,
            or "@canvas": the canvas as it is so far (within box) — to re-tone existing pixels (levels)
            under a mask instead of painting something on top; keeps the photo's own texture
            RGBA files bring their own alpha (cut-out assets in assets/shapes/)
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
  mask_src  image file whose luminance (x its alpha) is the layer's alpha; mask_invert, mask_rotate,
            mask_blur — e.g. a yin-yang shape deciding which iris pixels get lifted or sunk
  levels    {in: [lo, hi], out: [lo, hi]} (0..1) — linear tone remap that keeps texture
  clip      [x, y, w, h] canvas rect the layer may not leave (clip_feather, default 4)
  bowl      0..1 — bottom-anchored warp, top edge sinks in the middle and stays high at the sides:
            how a wall of constant height all around the camera looks in a wide photo (stadium rim)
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


def _text(layer: dict, size: tuple[int, int], seed: int) -> tuple[Image.Image, Image.Image]:
    """Ink text: solid colour + alpha from the glyphs, with uneven ink density and a slight bleed."""
    from PIL import ImageFont
    font = layer.get("font", "Inkfree.ttf")
    fp = Path(font) if Path(font).exists() else Path("C:/Windows/Fonts") / font
    f = ImageFont.truetype(str(fp), layer.get("size", 28))
    m = Image.new("L", size, 0)
    d = ImageDraw.Draw(m)
    y = 0
    for line in str(layer["text"]).splitlines():
        d.text((0, y), line, font=f, fill=255)
        y += int(layer.get("size", 28) * layer.get("spacing", 1.25))
    rng = np.random.default_rng(seed)
    n = rng.standard_normal((max(2, size[1] // 6), max(2, size[0] // 6))).astype(np.float32)
    n = np.asarray(Image.fromarray(n).resize(size, Image.BICUBIC))
    dens = np.clip(1 - layer.get("ink", 0.35) * (0.5 + 0.5 * np.tanh(n)), 0, 1)
    a = np.asarray(m.filter(ImageFilter.GaussianBlur(layer.get("blur", 0.6))), dtype=np.float32) * dens
    return Image.new("RGB", size, layer.get("color", "#1c1814")), Image.fromarray(a.astype(np.uint8), "L")


def _arctext(layer: dict, size: tuple[int, int], seed: int) -> tuple[Image.Image, Image.Image]:
    """Text set along a circle (e.g. around an iris, following the curve of the eyeball).
    center [x, y] and radius in canvas pixels; angle = where the first letter sits, degrees,
    0 = right of centre, 90 = below (image coordinates); letters advance clockwise."""
    from PIL import ImageFont
    font = layer.get("font", "Inkfree.ttf")
    fp = Path(font) if Path(font).exists() else Path("C:/Windows/Fonts") / font
    f = ImageFont.truetype(str(fp), layer.get("size", 28))
    cx, cy = layer["center"]
    r = layer["radius"]
    th = np.radians(layer.get("angle", 0))
    m = Image.new("L", size, 0)
    for chr_ in str(layer["text"]):
        w = f.getlength(chr_)
        th_c = th + (w / 2) / r                       # centre of this glyph on the arc
        g = Image.new("L", (int(w) + 8, int(layer.get("size", 28) * 1.6)), 0)
        ImageDraw.Draw(g).text((4, 0), chr_, font=f, fill=255)
        g = g.rotate(-np.degrees(th_c) - 90, expand=True, resample=Image.BICUBIC)
        px, py = cx + r * np.cos(th_c), cy + r * np.sin(th_c)
        m.paste(255, (int(px - g.width / 2), int(py - g.height / 2)), g)
        th += (w + layer.get("tracking", 1)) / r
    rng = np.random.default_rng(seed)
    n = rng.standard_normal((max(2, size[1] // 6), max(2, size[0] // 6))).astype(np.float32)
    n = np.asarray(Image.fromarray(n).resize(size, Image.BICUBIC))
    dens = np.clip(1 - layer.get("ink", 0.35) * (0.5 + 0.5 * np.tanh(n)), 0, 1)
    a = np.asarray(m.filter(ImageFilter.GaussianBlur(layer.get("blur", 0.6))), dtype=np.float32) * dens
    return Image.new("RGB", size, layer.get("color", "#1c1814")), Image.fromarray(a.astype(np.uint8), "L")


def _bowl(im: Image.Image, alpha: Image.Image, amount: float) -> tuple[Image.Image, Image.Image]:
    """Bottom-anchored warp: the top edge sinks in the middle and stays high at the sides, the shape a
    ring of constant height (a wall all around the camera) takes in a wide rectilinear photo.
    amount = how far the top edge sinks at the centre, as a fraction of the layer height."""
    a_rgb = np.asarray(im)
    a_al = np.asarray(alpha)
    h, w = a_al.shape
    xs = (2 * np.arange(w) / max(w - 1, 1) - 1)
    y0 = amount * h * (1 - xs ** 2)                          # top offset per column
    yy = np.arange(h)[:, None].astype(np.float32)
    src = (yy - y0[None, :]) * h / np.maximum(h - y0[None, :], 1)
    valid = src >= 0
    si = np.clip(src, 0, h - 1).astype(int)
    cols = np.broadcast_to(np.arange(w)[None, :], (h, w))
    out_rgb = a_rgb[si, cols]
    out_al = np.where(valid, a_al[si, cols], 0).astype(np.uint8)
    return Image.fromarray(out_rgb), Image.fromarray(out_al, "L")


def _levels(im: Image.Image, spec: dict) -> Image.Image:
    """Remap tones linearly, keeping texture: in [lo, hi] -> out [lo, hi] (0..1)."""
    (ilo, ihi), (olo, ohi) = spec["in"], spec["out"]
    a = np.asarray(im, dtype=np.float32) / 255
    a = olo + (ohi - olo) * np.clip((a - ilo) / max(ihi - ilo, 1e-6), 0, 1)
    return Image.fromarray((a * 255 + 0.5).astype(np.uint8))


def _mask_from(layer: dict, size: tuple[int, int]) -> Image.Image:
    """Alpha from an image file: its luminance (x its own alpha); mask_invert uses the dark parts."""
    raw = Image.open(layer["mask_src"]).convert("RGBA")
    if layer.get("mask_rotate"):
        raw = raw.rotate(layer["mask_rotate"], resample=Image.BICUBIC)
    lum = np.asarray(raw.convert("L"), dtype=np.float32) / 255
    a = np.asarray(raw.getchannel("A"), dtype=np.float32) / 255
    m = ((1 - lum) if layer.get("mask_invert") else lum) * a
    out = Image.fromarray((m * 255).astype(np.uint8), "L").resize(size, Image.LANCZOS)
    return out.filter(ImageFilter.GaussianBlur(layer.get("mask_blur", 0))) if layer.get("mask_blur") else out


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
        elif src == "@text":
            bw, bh = layer["box"][2:]
            im, src_alpha = _text(layer, (bw, bh), seed=200 + li)
        elif src == "@arctext":                      # always full canvas: center/radius are canvas pixels
            im, src_alpha = _arctext(layer, (cw, ch), seed=200 + li)
        elif src == "@canvas":                       # what is already there, to re-tone it (levels) under a mask
            bx, by, bw, bh = layer["box"]
            im = canvas.crop((bx, by, bx + bw, by + bh))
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
        if layer.get("mask_src"):
            alpha = ImageChops.multiply(alpha, _mask_from(layer, im.size))
        if layer.get("levels"):
            im = _levels(im, layer["levels"])
        if key is not None:
            alpha = ImageChops.multiply(alpha, key)
        if layer.get("bowl"):
            im, alpha = _bowl(im, alpha, layer["bowl"])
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
        if layer.get("clip"):                        # [x, y, w, h] canvas rect the layer may not leave
            cx_, cy_, cw_, ch_ = layer["clip"]
            cm = Image.new("L", im.size, 0)
            ImageDraw.Draw(cm).rectangle([cx_ - x, cy_ - y, cx_ - x + cw_, cy_ - y + ch_], fill=255)
            alpha = ImageChops.multiply(alpha, cm.filter(ImageFilter.GaussianBlur(layer.get("clip_feather", 4))))
        if layer.get("blend", "normal") != "normal":
            im = _blend(under, im, layer["blend"])
        canvas.paste(im, (x, y), alpha)
    return canvas
