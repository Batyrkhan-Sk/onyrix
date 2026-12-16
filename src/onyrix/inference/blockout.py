"""Geometry blockouts: ray-marched 3D stand-ins for places no photo contains.

Collages (collage.py) can rearrange real photos, but not bend a hillside village into a breaking wave.
A blockout builds that shape as a signed distance field, renders it in true perspective with one sun,
cast shadows and haze, and saves an exact depth map. It is never a final image: img2img + depth
ControlNet + the onyrix-photo LoRA re-photograph it, so it only needs right shapes, light and colours.

  python -m onyrix.inference.blockout village_wave --out outputs/blockouts      # preview
  python -m onyrix.inference.blockout --all --out outputs/blockouts

Units are metres; x = right, y = up, z = away from the camera. Scenes live in scenes.py.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- noise
def hash3(i: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Integer lattice coordinates (..., 3) -> pseudo-random floats in [0, 1)."""
    i = i.to(torch.int64)
    h = (i[..., 0] * 374761393 + i[..., 1] * 668265263 + i[..., 2] * 1274126177 + seed * 69069) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1103515245) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 668265263) & 0xFFFFFFFF
    return ((h ^ (h >> 15)) & 0xFFFFFF).float() / 0x1000000


def hash2(a: torch.Tensor, b: torch.Tensor, seed: int = 0) -> torch.Tensor:
    return hash3(torch.stack([a, b, torch.zeros_like(a)], -1), seed)


def noise(p: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Smooth value noise in [-1, 1]."""
    i = torch.floor(p)
    f = p - i
    f = f * f * (3 - 2 * f)
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = ((f[..., 0] if dx else 1 - f[..., 0]) * (f[..., 1] if dy else 1 - f[..., 1])
                     * (f[..., 2] if dz else 1 - f[..., 2]))
                out = out + w * hash3(i + torch.tensor([dx, dy, dz], device=p.device), seed)
    return out * 2 - 1


def fbm(p: torch.Tensor, octaves: int = 4, seed: int = 0) -> torch.Tensor:
    out, amp = 0, 0.5
    for o in range(octaves):
        out = out + amp * noise(p, seed + o)
        p, amp = p * 2.03 + 17.1, amp * 0.5
    return out


# ---------------------------------------------------------------- distance helpers
def length(*xs: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(sum(x * x for x in xs) + 1e-9)


def box(x, y, z, bx, by, bz):
    qx, qy, qz = x.abs() - bx, y.abs() - by, z.abs() - bz
    return (length(qx.clamp(min=0), qy.clamp(min=0), qz.clamp(min=0))
            + torch.maximum(qx, torch.maximum(qy, qz)).clamp(max=0))


def ellipsoid(x, y, z, rx, ry, rz):
    k0 = length(x / rx, y / ry, z / rz)
    k1 = length(x / rx ** 2, y / ry ** 2, z / rz ** 2)
    return k0 * (k0 - 1) / k1


def smin(a, b, k: float):
    h = (k - (a - b).abs()).clamp(min=0) / k
    return torch.minimum(a, b) - h * h * k * 0.25


def smax(a, b, k: float):
    return -smin(-a, -b, k)


def smoothstep(a: float, b: float, x: torch.Tensor) -> torch.Tensor:
    t = ((x - a) / (b - a)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def capsule(x, y, z, h, r):
    """Vertical capsule from the origin up to height h."""
    return length(x, y - y.clamp(min=0).clamp(max=h), z) - r


def person(p: torch.Tensor, at, height: float = 1.75, stride: float = 0.16) -> torch.Tensor:
    """A standing / walking figure, enough for a 10-40 px silhouette."""
    s = height / 1.75
    x, y, z = (p[..., 0] - at[0]) / s, (p[..., 1] - at[1]) / s, (p[..., 2] - at[2]) / s
    def leg(sx, sz):
        t = (y / 0.85).clamp(0, 1)
        return length(x - sx * (1 - 0.4 * t), y - y.clamp(0.05, 0.85), z - sz * (1 - t)) - 0.085
    torso = ellipsoid(x, y - 1.12, z, 0.21, 0.36, 0.14)
    arms = torch.minimum(length(x - 0.25, y - y.clamp(0.8, 1.35), z) - 0.05,
                         length(x + 0.25, y - y.clamp(0.8, 1.35), z) - 0.05)
    head = length(x, y - 1.62, z) - 0.125
    d = torch.minimum(torch.minimum(leg(0.09, stride), leg(-0.09, -stride)), torch.minimum(torso, head))
    return smin(d, arms, 0.06) * s


def scroll(p: torch.Tensor, z0: float, R: float, s: torch.Tensor | None = None):
    """Unroll a world whose ground is flat up to z0 and then curls up along a circle of radius R.
    Returns (u, n): distance along the ground, and height above it (towards the circle's centre)."""
    y, z = p[..., 1], p[..., 2]
    r = length(z - z0, y - R)
    th = torch.atan2(z - z0, R - y)
    bent = z > z0
    return torch.where(bent, z0 + R * th, z), torch.where(bent, R - r, y)


# ---------------------------------------------------------------- scene description
@dataclass
class Scene:
    sdf: Callable[[torch.Tensor], list]             # p -> [(distance, material name), ...]
    materials: dict                                 # name -> rgb tuple, or f(p, n) -> rgb tensor
    cam: tuple                                      # camera position
    look: tuple                                     # point it looks at
    fov: float = 50.0                               # vertical field of view, degrees
    sun: tuple = (-0.5, 0.7, -0.5)                  # direction TOWARDS the sun
    sun_color: tuple = (1.0, 0.95, 0.86)
    ambient: tuple = (0.30, 0.38, 0.50)
    sky: tuple = ((0.10, 0.26, 0.58), (0.62, 0.76, 0.90))   # zenith, horizon
    haze: float = 2500.0                            # distance at which haze hides ~63 %
    haze_color: tuple = (0.72, 0.81, 0.90)
    tmax: float = 3000.0
    relax: float = 0.75                             # < 1: smaller steps for inexact distance fields
    max_step: float = 60.0
    steps: int = 320
    water: tuple = ()                               # material names shaded as water
    depth_far: float | None = None                  # depth map range (defaults: what is visible)
    size: tuple = (512, 768)
    meta: dict = field(default_factory=dict)


def _dist(scene: Scene, p: torch.Tensor) -> torch.Tensor:
    ds = [d for d, _ in scene.sdf(p)]
    out = ds[0]
    for d in ds[1:]:
        out = torch.minimum(out, d)
    return out


def _march(scene: Scene, ro: torch.Tensor, rd: torch.Tensor, tmax: float, steps: int,
           eps_px: float, t0: float = 0.05) -> torch.Tensor:
    """Sphere tracing. Returns hit distance per ray, inf for a miss."""
    n = ro.shape[0]
    out = torch.full((n,), float("inf"), device=ro.device)
    idx = torch.arange(n, device=ro.device)
    t = torch.full((n,), t0, device=ro.device)
    for s in range(steps):
        d = _dist(scene, ro[idx] + rd[idx] * t[:, None])
        hit = d < eps_px * t + 1e-3
        if hit.any():
            out[idx[hit]] = t[hit]
        t = t + (d * scene.relax).clamp(min=eps_px * 0.5, max=scene.max_step)
        go = ~hit & (t < tmax)
        idx, t = idx[go], t[go]
        if idx.numel() == 0:
            break
    return out


def _normal(scene: Scene, p: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    g = []
    for k in range(3):
        o = torch.zeros(3, device=p.device)
        o[k] = 1
        g.append(_dist(scene, p + o * e[:, None]) - _dist(scene, p - o * e[:, None]))
    g = torch.stack(g, -1)
    return g / (g.norm(dim=-1, keepdim=True) + 1e-9)


def render(scene: Scene, ss: int = 2, chunk: int = 300_000) -> dict[str, Image.Image]:
    """-> {"color", "depth", "sky"}: shaded blockout, ControlNet depth map (near = white), sky mask."""
    W, H = scene.size[0] * ss, scene.size[1] * ss
    v3 = lambda a: torch.tensor(a, dtype=torch.float32, device=DEV)  # noqa: E731
    ro, look = v3(scene.cam), v3(scene.look)
    fwd = (look - ro) / (look - ro).norm()
    right = torch.linalg.cross(v3((0.0, 1.0, 0.0)), fwd)
    right = right / right.norm()
    up = torch.linalg.cross(fwd, right)
    half = math.tan(math.radians(scene.fov) / 2)
    yy, xx = torch.meshgrid(torch.arange(H, device=DEV), torch.arange(W, device=DEV), indexing="ij")
    sx = ((xx + 0.5) / W * 2 - 1) * half * W / H
    sy = (1 - (yy + 0.5) / H * 2) * half
    rd = fwd + sx[..., None] * right + sy[..., None] * up
    rd = (rd / rd.norm(dim=-1, keepdim=True)).reshape(-1, 3)
    px = 2 * half / H                                # angular size of one sample
    sun = v3(scene.sun)
    sun = sun / sun.norm()
    col_out, t_out = [], []
    with torch.no_grad():
        for c in range(0, rd.shape[0], chunk):
            d = rd[c:c + chunk]
            o = ro.expand_as(d)
            t = _march(scene, o, d, scene.tmax, scene.steps, px * 0.5)
            el = d[:, 1].clamp(0, 1)
            sky = v3(scene.sky[1]) + (v3(scene.sky[0]) - v3(scene.sky[1])) * (1 - (1 - el) ** 3.0)[:, None]
            col = sky.clone()
            hit = torch.isfinite(t)
            if hit.any():
                th = t[hit]
                p = o[hit] + d[hit] * th[:, None]
                e = (px * th).clamp(min=2e-3)
                n = _normal(scene, p, e)
                parts = scene.sdf(p)
                which = torch.stack([q for q, _ in parts], -1).argmin(-1)
                alb = torch.zeros_like(p)
                is_w = torch.zeros(p.shape[0], dtype=torch.bool, device=DEV)
                for k, (_, name) in enumerate(parts):
                    m = which == k
                    if m.any():
                        mat = scene.materials[name]
                        alb[m] = mat(p[m], n[m]) if callable(mat) else v3(mat)
                        if name in scene.water:
                            is_w |= m
                off = p + n * (e * 3)[:, None]
                ts = _march(scene, off, sun.expand_as(p), min(scene.tmax, 900.0), 110, px * 0.5, t0=0.02)
                lit = (~torch.isfinite(ts)).float()
                ao = 0.0
                for r_, w_ in ((0.004, 0.5), (0.016, 0.3), (0.05, 0.2)):   # occlusion at view-relative radii
                    rr = th * r_
                    ao = ao + w_ * (_dist(scene, p + n * rr[:, None]) / rr).clamp(0, 1)
                ndl = (n @ sun).clamp(min=0)
                hemi = 0.65 + 0.35 * n[:, 1]
                shade = (v3(scene.sun_color) * 1.15 * (ndl * lit)[:, None]
                         + v3(scene.ambient) * (hemi * (0.35 + 0.65 * ao))[:, None])
                c_ = alb * shade
                if is_w.any():
                    refl = d[hit] - 2 * (d[hit] * n).sum(-1, keepdim=True) * n
                    fr = 0.03 + 0.97 * (1 - (-(d[hit] * n).sum(-1)).clamp(0, 1)) ** 5
                    rel = refl[:, 1].clamp(0, 1)
                    rs = v3(scene.sky[1]) + (v3(scene.sky[0]) - v3(scene.sky[1])) * (1 - (1 - rel) ** 3.0)[:, None]
                    glint = (refl @ sun).clamp(min=0) ** 180 * lit
                    wat = alb * (0.45 + 0.55 * lit)[:, None] * (1 - fr)[:, None] + rs * (fr * 0.8)[:, None]
                    wat = wat + glint[:, None] * 0.6
                    c_ = torch.where(is_w[:, None], wat, c_)
                hz = (1 - torch.exp(-th / scene.haze))[:, None]
                col[hit] = c_ * (1 - hz) + v3(scene.haze_color) * hz
            col_out.append(col.clamp(0, 1))
            t_out.append(t)
    col = torch.cat(col_out).reshape(H, W, 3).permute(2, 0, 1)[None]
    t = torch.cat(t_out).reshape(1, 1, H, W)
    col = torch.nn.functional.avg_pool2d(col, ss)[0].permute(1, 2, 0).cpu().numpy()
    skym = torch.nn.functional.avg_pool2d((~torch.isfinite(t)).float(), ss)[0, 0].cpu().numpy()
    # log depth: an inverse-depth map would flatten everything colossal (far away) into black
    fin = t[torch.isfinite(t)]
    near = float(torch.quantile(fin[:: max(1, fin.numel() // 100_000)], 0.02))
    far = scene.depth_far or float(fin.max()) * 1.15
    dl = ((math.log(far) - torch.log(t.clamp(min=near, max=far))) / (math.log(far) - math.log(near)))
    dl = torch.where(torch.isfinite(t), 0.08 + 0.92 * dl.clamp(0, 1), torch.zeros_like(dl))
    dep = torch.nn.functional.avg_pool2d(dl, ss)[0, 0].cpu().numpy()
    to_img = lambda a: Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))  # noqa: E731
    return {"color": to_img(col ** (1 / 1.25)), "depth": to_img(dep), "sky": to_img(skym)}


def main() -> None:
    import time
    from .scenes import SCENES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("scenes", nargs="*", help=f"one of: {', '.join(SCENES)}")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", default="outputs/blockouts")
    ap.add_argument("--ss", type=int, default=2, help="supersampling per axis")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in (SCENES if a.all else a.scenes):
        t0 = time.perf_counter()
        for k, im in render(SCENES[name](), ss=a.ss).items():
            im.save(out / f"{name}_{k}.png")
        print(f"{name}  {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
