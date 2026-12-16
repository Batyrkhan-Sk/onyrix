"""Impossible places as geometry (see blockout.py). One function per scene, returning a Scene.

Each is one physical sentence that cannot be true, in an ordinary sunlit place, with one small person:
  village_wave   a whitewashed village whose hillside rises and curls over like a breaking wave
  sea_organ      a chalk cliff that is a pipe organ, standing in the sea
  echo_lawn      a lawn mown in rings like an echo, in a carved cavern lit through its open roof
  sleeping_hill  a grass hill that is a sleeping face; its hair is a forest
  sky_pier       a wooden pier that leaves the sea and keeps going up into the sky
  turned_gates   a row of stone rings, each turned a little further than the last
  rolled_meadow  a meadow rolled up like a carpet; the sea was underneath
  sea_scroll     the sea does not end at the horizon but rises, with a sailing boat on the wall of it
"""

from __future__ import annotations

import math

import torch

from .blockout import (Scene, box, capsule, ellipsoid, fbm, hash2, length, noise, person, scroll, smax, smin,
                       smoothstep)


def _rgb(p, c):
    return torch.tensor(c, dtype=torch.float32, device=p.device).expand(p.shape[0], 3).clone()


def _mix(a, b, t):
    return a * (1 - t[:, None]) + b * t[:, None]


def grass(dark=(0.10, 0.17, 0.04), light=(0.27, 0.36, 0.10), flowers: float = 0.0, scale: float = 1.0):
    """Meadow colour: patches at several scales, optional flecks of flowers."""
    def f(p, n):
        a = 0.5 + 0.5 * fbm(p / (14 * scale), 4) + 0.22 * noise(p * 2.5 / scale, 5)
        c = _mix(_rgb(p, dark), _rgb(p, light), a.clamp(0, 1))
        if flowers:
            h = noise(p * 7.0, 9) + 0.5 * noise(p / 6, 11)
            c = _mix(c, _rgb(p, (0.92, 0.90, 0.82)), smoothstep(1.02 - flowers, 1.1 - flowers, h))
        return c
    return f


def stone(base=(0.78, 0.74, 0.65), dark=(0.50, 0.46, 0.39), strata: float = 5.0, scale: float = 1.0):
    """Weathered limestone: horizontal beds plus vertical rain staining."""
    def f(p, n):
        bed = 0.5 + 0.5 * torch.sin(p[..., 1] / strata * 6.28 + 2.5 * fbm(p / (30 * scale), 3))
        q = p / scale
        stain = fbm(torch.stack([q[..., 0] / 3, q[..., 1] / 40, q[..., 2] / 3], -1), 3, 7)
        a = (0.25 * bed + 0.55 * (0.5 + stain) + 0.35 * fbm(q / 2, 3)).clamp(0, 1)
        return _mix(_rgb(p, base), _rgb(p, dark), a)
    return f


def sand(p, n):
    return _rgb(p, (0.83, 0.75, 0.60)) * (1 + 0.10 * fbm(p / 2, 4))[:, None]


def cloth(p, n):
    return _rgb(p, (0.05, 0.05, 0.07))


def sea_color(shallow_z: float, deep_z: float, shore=(0.22, 0.52, 0.52), deep=(0.03, 0.15, 0.27)):
    def f(p, n):
        z = p[..., 2] + 12 * fbm(p / 30, 3)
        return _mix(_rgb(p, shore), _rgb(p, deep), smoothstep(shallow_z, deep_z, z))
    return f


def sea_height(x, z, amp=0.35):
    q = torch.stack([x * 0.35, torch.zeros_like(x), z], -1)          # crests run across the view
    return amp * (fbm(q / 9, 3, 3) + 0.35 * fbm(q / 1.7, 2, 4))


# ---------------------------------------------------------------- village_wave
def village_wave() -> Scene:
    z0, R = 95.0, 150.0

    def umax(x):                                       # crest line: high on the right, breaking down to the left
        return z0 + R * (2.15 - 1.25 * smoothstep(30, -95, x)) + 10 * torch.sin(x / 17)

    def rolling(x, u):
        return 3.0 * torch.sin(x / 38 + 1) * torch.sin(u / 33) * smoothstep(0, 30, u)

    def houses(x, u, n):
        """Terraced rows of houses in unrolled coordinates -> (walls, roofs)."""
        row = torch.floor(u / 9.5)
        xs = x + 4.1 * torch.remainder(row, 2) + 2.0 * torch.sin(row * 1.7)
        cell = torch.floor(xs / 8.6)
        h = lambda s: hash2(cell, row, s)  # noqa: E731
        lx = xs - (cell + 0.5) * 8.6 + (h(1) - 0.5) * 1.4
        lu = u - (row + 0.5) * 9.5 + (h(2) - 0.5) * 1.6
        bw, bd, bh = 2.5 + 1.1 * h(3), 2.6 + 0.8 * h(4), 2.6 + 3.0 * h(5) ** 2
        here = (u > z0 + 18 + 16 * h(6)) & (h(7) < 0.93)
        far = torch.full_like(x, 3.0)
        walls = box(lx, n - bh * 0.5, lu, bw, bh * 0.5 + 1.2, bd)
        slope = torch.where(h(8) < 0.5, lx.abs() / bw, lu.abs() / bd)
        ridge = bh + 1.7 * (1 - slope)
        roof = torch.maximum(box(lx, n - bh - 0.8, lu, bw + 0.35, 1.0, bd + 0.35), (n - ridge) * 0.72)
        tower = torch.where(h(9) > 0.965, box(lx, n - 6, lu, 1.5, 7.5, 1.5), far)
        walls = torch.minimum(walls, tower)
        return torch.where(here, walls, far), torch.where(here, roof, far)

    def sdf(p):
        x = p[..., 0]
        u, n = scroll(p, z0, R)
        g = n - rolling(x, u)
        shell = torch.maximum(torch.maximum(g, -(n + 9)), (u - umax(x)) * 0.8)
        near = torch.where(p[..., 2] < z0, g, shell)
        w, r = houses(x, u, n)
        cut = (u - umax(x) + 4) * 0.8
        return [(near * 0.9, "ground"), (torch.maximum(w, cut), "wall"), (torch.maximum(r, cut), "roof"),
                (person(p, (-5.5, float(rolling(torch.tensor(-5.5), torch.tensor(44.0))), 44)), "cloth")]

    def wall(p, n):
        u, h = scroll(p, z0, R)
        c = _rgb(p, (0.90, 0.88, 0.83)) * (1 + 0.08 * fbm(p / 2, 3))[:, None]
        a = torch.remainder(p[..., 0] * 1.0 + 0.4, 2.1)
        b = torch.remainder(u + 0.3, 2.3)
        s = torch.where(n[..., 0].abs() > 0.6, b, a)
        win = (s > 0.75) & (s < 1.45) & (torch.remainder(h, 2.7) > 1.0) & (torch.remainder(h, 2.7) < 2.1)
        return torch.where(win[:, None], _rgb(p, (0.10, 0.11, 0.13)), c)

    def roof(p, n):
        return _rgb(p, (0.60, 0.33, 0.21)) * (1 + 0.35 * noise(p / 5, 3))[:, None]

    g = grass(flowers=0.28)

    def ground(p, n):
        u, _ = scroll(p, z0, R)
        lane = _rgb(p, (0.62, 0.57, 0.47)) * (1 + 0.2 * fbm(p / 4, 3))[:, None]
        return _mix(g(p, n), _mix(lane, g(p, n), (0.5 + fbm(p / 9, 3, 21)).clamp(0, 1)), smoothstep(z0 + 10, z0 + 45, u))

    return Scene(sdf, dict(ground=ground, wall=wall, roof=roof, cloth=cloth), cam=(0, 4.6, 0), look=(4, 62, 130),
                 fov=66, sun=(-0.62, 0.62, -0.62), relax=0.7, max_step=6.0, steps=420, tmax=520, haze=1500,
                 sky=((0.05, 0.19, 0.52), (0.45, 0.65, 0.86)))


# ---------------------------------------------------------------- sea_organ
def sea_organ() -> Scene:
    zc, pitch = 330.0, 25.0

    def pipe_h(k):                                     # organ facade: tall centre and ends, valleys between
        a = k.abs()
        return 120 + 62 * torch.cos(a * 0.78) ** 2 + 7 * torch.sin(k * 2.3)

    def cliff(p):
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        rough = 3.4 * fbm(p / 26, 5) + 0.35 * torch.tanh(4 * fbm(torch.stack([x / 90, y / 7, z / 90], -1), 3))
        best = None
        for o in (-1, 0, 1):                           # neighbouring pipes, so the field stays continuous
            k = (torch.round(x / pitch) + o).clamp(-7, 7)
            h = pipe_h(k)
            foot = smoothstep(38, 0, y)                # splayed, root-like foot going into the sea
            r = 11.2 + 9 * foot * foot
            lx, lz = x - k * pitch, z - zc + 30 * foot * foot
            d = torch.maximum((length(lx, lz) - r) * 0.8, y - h)
            mouth_y = 46 + 5 * torch.sin(k * 1.9)      # the cut "mouth" every flue pipe has
            cut = torch.maximum(box(lx, y - mouth_y - 5, lz + 12, 6.4, 6.0, 9.0), -(lz + 30))
            lip = torch.maximum(box(lx, y - mouth_y + 9, lz + 13.5, 6.0, 8.0, 6.0),
                                -(y - mouth_y + 1 + (lz + 11) * 0.9) * -1 * 0.7)
            bore = torch.maximum(length(lx, lz) - 8.4, -(y - h + 26))
            d = torch.maximum(torch.maximum(d, -cut), -bore)
            d = torch.minimum(d, torch.maximum(lip, length(lx, lz) - 12.5))
            best = d if best is None else smin(best, d, 2.0)
        wall = box(x, y - 34, z - zc - 14, pitch * 7.5, 68, 10)
        return (torch.minimum(best, wall) - rough) * 0.7

    def beach(x, z):
        return 1.6 - smoothstep(16, 62, z + 5 * torch.sin(x / 14)) * 3.2 + 0.12 * fbm(
            torch.stack([x, torch.zeros_like(x), z], -1) / 5, 3)

    def sdf(p):
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        return [(y - sea_height(x, z), "sea"), ((y - beach(x, z)) * 0.9, "sand"), (cliff(p), "stone"),
                (person(p, (-3.2, 1.25, 27)), "cloth")]

    st = stone((0.86, 0.82, 0.73), (0.56, 0.50, 0.41), 6.5, 2.5)
    return Scene(sdf, dict(sea=sea_color(40, 110), sand=sand, stone=st, cloth=cloth), cam=(0, 4.4, 0),
                 look=(10, 62, 250), fov=48, sun=(-0.75, 0.55, -0.42), water=("sea",), tmax=2500, haze=1900,
                 max_step=30, steps=380, sky=((0.04, 0.17, 0.50), (0.42, 0.63, 0.86)))


# ---------------------------------------------------------------- echo_lawn
def echo_lawn() -> Scene:
    C = (0.0, 0.0, 78.0)                               # the person, and the centre of every ring

    def rock(p):
        x, y, z = p[..., 0], p[..., 1], p[..., 2] - C[2]
        r = length(x, z)
        tiers = 1.7 * torch.tanh(3.0 * torch.sin(y / 9.0 * 6.28)) * smoothstep(2, 12, y)   # carved galleries
        ribs = 1.1 * torch.cos(torch.atan2(x, z) * 44) * smoothstep(10, 22, y) * smoothstep(0, 1, torch.sin(y / 9 * 6.28))
        R_at = 74 * torch.sqrt((1 - (y / 92).clamp(0, 0.999) ** 2)).clamp(min=0.05)
        inside = (R_at - r) * 0.62                     # > 0 in the hall
        oculus = length(x + 6, z - 4) - 33 - 4 * fbm(p / 20, 3, 5)
        hall = torch.maximum(torch.maximum(inside, -oculus * 0.8), y - 100)    # the open roof joins the hall
        return (hall + tiers * 0.5 + ribs * 0.4 + 1.6 * fbm(p / 9, 4)) * 0.6

    def lawn(x, z):
        r = length(x, z - C[2])
        return 0.20 * torch.sin(r / 2.6 * 6.28 * 0.5) * smoothstep(2, 8, r)

    def shrubs(p):
        x, y, z = p[..., 0], p[..., 1], p[..., 2] - C[2]
        a = torch.atan2(x, z)
        k = torch.round(a / 0.21)
        rr = 60 + 5 * hash2(k, k * 0, 3)
        sz = 3.0 + 3.6 * hash2(k, k * 0, 4)
        cx, cz = rr * torch.sin(k * 0.21), rr * torch.cos(k * 0.21)
        d = ellipsoid(x - cx, y - sz * 0.8, z - cz, sz * 1.15, sz, sz * 1.15) - 0.9 * fbm(p / 1.6, 3)
        return torch.where(z > -20, d, torch.full_like(d, 6.0)) * 0.6

    def sdf(p):
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        return [((y - lawn(x, z)) * 0.9, "lawn"), (rock(p), "stone"), (shrubs(p), "shrub"),
                (person(p, (C[0], 0.0, C[2]), stride=0.03), "cloth")]

    def lawn_col(p, n):
        r = length(p[..., 0], p[..., 2] - C[2])
        s = smoothstep(-0.25, 0.25, torch.sin(r / 2.6 * 6.28 * 0.5))
        c = _mix(_rgb(p, (0.13, 0.22, 0.04)), _rgb(p, (0.33, 0.45, 0.12)), s)
        return c * (1 + 0.25 * fbm(p / 1.5, 4))[:, None]

    def shrub(p, n):
        return _rgb(p, (0.11, 0.18, 0.05)) * (1 + 0.8 * noise(p * 1.3, 2))[:, None]

    st = stone((0.76, 0.70, 0.58), (0.42, 0.37, 0.29), 9.0, 1.0)

    def rockmat(p, n):                                 # plants hang from the rim of the open roof
        g = smoothstep(0.15, 0.5, fbm(p / 5, 4, 8) + (p[..., 1] - 78) / 22)
        return _mix(st(p, n), _rgb(p, (0.13, 0.20, 0.06)), g)

    return Scene(sdf, dict(lawn=lawn_col, stone=rockmat, shrub=shrub, cloth=cloth), cam=(0, 9.5, 11),
                 look=(0, 33, 85), fov=68, sun=(0.16, 0.95, 0.10), ambient=(0.55, 0.60, 0.64), tmax=700,
                 relax=0.8, max_step=12, steps=360, haze=1400, sky=((0.10, 0.30, 0.65), (0.45, 0.65, 0.88)))


# ---------------------------------------------------------------- sleeping_hill
def _curve(x, pts):
    """Smooth (Catmull-Rom) curve through [(x, y), ...], constant outside."""
    xs = torch.tensor([q[0] for q in pts], device=x.device, dtype=torch.float32)
    ys = torch.tensor([q[1] for q in pts], device=x.device, dtype=torch.float32)
    m = torch.zeros_like(ys)
    m[1:-1] = (ys[2:] - ys[:-2]) / (xs[2:] - xs[:-2])
    x = x.clamp(float(xs[0]), float(xs[-1]))
    i = (torch.searchsorted(xs, x.contiguous(), right=True) - 1).clamp(0, len(pts) - 2)
    h = xs[i + 1] - xs[i]
    t = (x - xs[i]) / h
    return ((2 * t ** 3 - 3 * t ** 2 + 1) * ys[i] + (t ** 3 - 2 * t ** 2 + t) * h * m[i]
            + (-2 * t ** 3 + 3 * t ** 2) * ys[i + 1] + (t ** 3 - t ** 2) * h * m[i + 1])


def sleeping_hill() -> Scene:
    zc = 250.0
    # the profile of a face looking up, crown on the left, chin on the right: (x, height) in metres
    PROFILE = [(-125, 0), (-112, 16), (-95, 34), (-72, 47), (-46, 54), (-24, 55.5), (-11, 54), (-2, 48.5), (7, 52),
               (17, 60.5), (24, 66), (28.5, 66), (32, 58), (34.5, 51.5), (38, 52.5), (41.5, 54), (44.5, 50.8),
               (48, 52.8), (52, 50.5), (56, 47), (61, 48.5), (67, 49.5), (73, 46), (80, 35), (90, 22), (104, 15),
               (125, 13), (150, 19), (190, 33), (240, 36), (300, 24), (380, 0)]
    # the same head without nose, lips and chin: what the features are laid on
    DOME = [(-125, 0), (-112, 16), (-95, 34), (-72, 47), (-46, 53), (-24, 53), (0, 47.5), (25, 44), (50, 41), (66, 37),
            (78, 27), (90, 17), (104, 12), (125, 11), (150, 17), (190, 31), (240, 34), (300, 22), (380, 0)]
    WIDTH = [(-30, 34), (-10, 26), (2, 9), (16, 10), (26, 13), (33, 14), (37, 23), (52, 22), (60, 20), (72, 21), (90, 28)]

    def land(x, z):
        return 3.0 * torch.sin(x / 47 + 0.6) * torch.sin(z / 39) - 1.0 + 6 * smoothstep(70, -10, z)

    def height(x, z):
        fx, az = x + 20, (z - zc).abs()
        fz = z - zc
        half = 56 + 16 * smoothstep(90, 190, fx)
        dome = _curve(fx, DOME) * (1 - (az / half).clamp(0, 1) ** 2.6)
        feat = (_curve(fx, PROFILE) - _curve(fx, DOME)) * torch.exp(-(az / _curve(fx, WIDTH)) ** 2.8)
        gauss = lambda cx, cz, sx, sz: torch.exp(-((fx - cx) / sx) ** 2 - ((az - cz) / sz) ** 2)  # noqa: E731
        feat = feat - 5.5 * gauss(2, 17, 8, 10) + 5.2 * gauss(4.5, 17, 5.2, 8.0)   # eye socket, closed lid in it
        feat = feat + 2.6 * gauss(-8, 18, 5, 12)                                    # brow
        feat = feat + 3.2 * gauss(26, 8.5, 4.5, 3.6) + 3.0 * gauss(22, 27, 17, 12)  # nostril wing, cheekbone
        feat = feat - 1.6 * torch.exp(-((fx - 44.5 - az * 0.05) / 1.8) ** 2) * smoothstep(19, 12, az)  # mouth line
        return land(x, z) + dome + feat * smoothstep(54, 40, az)

    def sdf(p):
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        h = height(x, z)
        fx, fz = x + 20, z - zc
        line = fx + 34 + 0.018 * fz * fz + 5 * noise(p / 9, 12)                     # hairline
        thick = 7.5 * smoothstep(2, -22, line) * smoothstep(2, 12, h - land(x, z))
        canopy = h + thick * (0.75 + 0.5 * noise(torch.stack([x / 4.2, x * 0, z / 4.2], -1), 6)) \
            + 1.2 * noise(torch.stack([x / 1.6, x * 0, z / 1.6], -1), 7) * smoothstep(0.5, 3, thick) - 0.4
        return [((y - h) * 0.55, "grass"), ((y - canopy) * 0.45, "trees"),
                (person(p, (26, float(land(torch.tensor(26.0), torch.tensor(138.0))), 138)), "cloth")]

    def trees(p, n):
        return _rgb(p, (0.07, 0.12, 0.04)) * (1 + 0.9 * noise(p / 2.2, 2))[:, None]

    return Scene(sdf, dict(grass=grass((0.13, 0.20, 0.05), (0.30, 0.38, 0.12), flowers=0.10, scale=1.5), trees=trees,
                           cloth=cloth),
                 cam=(8, 40, 0), look=(8, 33, 250), fov=32, size=(768, 512), sun=(0.86, 0.42, -0.10), tmax=2500,
                 relax=0.9, max_step=25, steps=420, haze=1700, sky=((0.16, 0.36, 0.66), (0.66, 0.80, 0.92)))


# ---------------------------------------------------------------- sky_pier
def sky_pier() -> Scene:
    z0, R = 26.0, 92.0
    END = z0 + R * 2.0

    def cx(u):                                         # the pier swings gently as it climbs
        s = smoothstep(z0, END, u)
        return 13 * torch.sin(s * 4.2) * s

    def sdf(p):
        x, y, z = p[..., 0], p[..., 1] - 2.6, p[..., 2]
        q = torch.stack([x, y, z], -1)
        u, n = scroll(q, z0, R)
        lx = x - cx(u)
        end = (u - END) * 0.8
        deck = box(lx, n + 0.16, u * 0, 1.75, 0.13, 1.0)
        gap = 0.02 - (torch.remainder(u, 0.30) - 0.15).abs() * 0      # boards are drawn in the material
        deck = torch.maximum(deck + gap * 0, end)
        beam = torch.maximum(box(lx.abs() - 1.3, n + 0.48, u * 0, 0.13, 0.22, 1.0), end)
        v = torch.remainder(u + 1.5, 3.0) - 1.5
        post_top = 1.05
        under = torch.where(u < z0 + 4, torch.full_like(u, 6.0), torch.full_like(u, 0.75))  # piles only over water
        post = torch.maximum(length(lx.abs() - 1.72, v) - 0.11, torch.maximum(n - post_top, -(n + under)))
        post = torch.maximum(post, end)
        rail = torch.maximum(length(lx.abs() - 1.72, n - 0.98) - 0.055, end)
        rail2 = torch.maximum(length(lx.abs() - 1.72, n - 0.52) - 0.04, end)
        wood = torch.minimum(torch.minimum(torch.minimum(deck, beam), post), torch.minimum(rail, rail2))
        # the person walks on the climbing part, upright relative to the boards
        pu = z0 + R * 0.50
        local = torch.stack([lx + 0.2, n, u - pu], -1)
        return [(p[..., 1] - sea_height(p[..., 0], z, 0.30), "sea"), (wood * 0.85, "wood"),
                (person(local, (0, 0, 0)), "cloth")]

    def wood(p, n):
        q = p - torch.tensor([0, 2.6, 0], device=p.device)
        u, h = scroll(q, z0, R)
        board = torch.floor(u / 0.30)
        tone = 0.8 + 0.35 * hash2(board, board * 0, 4)
        c = _rgb(p, (0.60, 0.55, 0.47)) * tone[:, None] * (1 + 0.25 * fbm(q * 2, 3))[:, None]
        gap = (torch.remainder(u, 0.30) < 0.035) & (h.abs() < 0.12)
        return torch.where(gap[:, None], _rgb(p, (0.10, 0.09, 0.08)), c)

    return Scene(sdf, dict(sea=sea_color(-50, 120, (0.05, 0.26, 0.36)), wood=wood, cloth=cloth), cam=(0.35, 4.5, 0),
                 look=(1.5, 31, 60), fov=70, sun=(-0.6, 0.55, -0.35), water=("sea",), tmax=4000, max_step=5.0, steps=460,
                 haze=2600, sky=((0.02, 0.10, 0.36), (0.38, 0.60, 0.84)), haze_color=(0.55, 0.70, 0.86), depth_far=420)


# ---------------------------------------------------------------- turned_gates
def turned_gates() -> Scene:
    N, PITCH, Z1 = 9, 15.0, 21.0

    def land(x, z):
        return 0.5 * torch.sin(x / 13 + 1) * torch.sin(z / 17) + 2.2 * smoothstep(7, 26, x.abs()) \
            - 9 * smoothstep(Z1 + N * PITCH + 6, Z1 + N * PITCH + 40, z)

    def gates(p):
        x, y, z = p[..., 0], p[..., 1] - 7.2, p[..., 2]
        k = torch.round((z - Z1) / PITCH).clamp(0, N - 1)
        lz = z - Z1 - k * PITCH
        a = k * 0.62 - 1.2                             # each ring is turned a little further
        ox, oy = 2.15 * torch.cos(a), 2.15 * torch.sin(a)
        outer = length(x, y) - 10.6
        hole = length(x - ox, y - oy) - 7.6
        d = smax(smax(outer, -hole, 0.5), lz.abs() - 1.55, 0.5)
        step = (length(x - ox, y - oy) - 8.5)          # a rebate around the opening
        d = torch.maximum(d, -torch.maximum(step, -(lz + 0.85)))
        return (d - 0.12 * fbm(p / 1.4, 4)) * 0.8

    def sdf(p):
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        zp = Z1 + 3.5 * PITCH
        return [((y - land(x, z)) * 0.85, "grass"), (gates(p), "stone"), (y + 7.5 - sea_height(x, z), "sea"),
                (person(p, (0.3, float(land(torch.tensor(0.3), torch.tensor(zp))), zp), stride=0.05), "red")]

    g = grass((0.14, 0.20, 0.05), (0.30, 0.37, 0.12), flowers=0.05, scale=0.4)

    def ground(p, n):                                  # a worn footpath through the openings
        path = smoothstep(1.3, 0.5, (p[..., 0] + 0.5 * torch.sin(p[..., 2] / 9)).abs() + 0.5 * fbm(p / 1.2, 3))
        return _mix(g(p, n), _rgb(p, (0.50, 0.42, 0.30)), path * 0.85)

    st = stone((0.66, 0.63, 0.57), (0.40, 0.37, 0.32), 1.9, 0.35)
    return Scene(sdf, dict(grass=ground, stone=st, sea=sea_color(150, 400, (0.40, 0.56, 0.62), (0.32, 0.48, 0.58)),
                           cloth=cloth, red=(0.45, 0.05, 0.04)),
                 cam=(-1.5, 2.6, 0), look=(0.0, 7.0, 60), fov=62, sun=(-0.80, 0.50, -0.42), water=("sea",), tmax=4000,
                 haze=1300, max_step=5, steps=380, sky=((0.46, 0.62, 0.78), (0.82, 0.88, 0.92)),
                 haze_color=(0.84, 0.89, 0.92), depth_far=400)


# ---------------------------------------------------------------- rolled_meadow
def rolled_meadow() -> Scene:
    TH, RO = 1.5, 15.0                                 # turf thickness, outer radius of the roll
    xr, zr = 7.0, 62.0                                 # the roll points at us, a little turned
    ang = -1.05

    def frame(p):
        x, z = p[..., 0] - xr, p[..., 2] - zr
        return x * math.cos(ang) - z * math.sin(ang), x * math.sin(ang) + z * math.cos(ang)

    EDGE = -6.0                                        # left end of the roll (its spiral faces us)

    def roll(p):
        a, b = frame(p)
        y = p[..., 1] - RO
        r = length(b, y)
        th = torch.atan2(y, -b)                        # spiral: radius grows one layer per turn
        s = (RO - r) / (TH * 1.55) + th / (2 * math.pi)
        layer = (torch.remainder(s, 1.0) - 0.5).abs() * TH * 1.55 - TH * 0.5
        end = -(a - EDGE) + 0.7 * torch.sin(th * 3) * 0.4
        near_end = torch.maximum(torch.maximum(layer, r - RO), end)     # the spiral, visible at the cut end
        body = torch.maximum(r - RO, -(a - EDGE) + 7.0)                  # solid further in
        return torch.minimum(near_end, body) * 0.7

    def turf(p):                                       # the meadow not yet rolled: behind the roll
        a, b = frame(p)
        h = 0.6 * fbm(p / 11, 3) * smoothstep(20, 40, b)
        left = torch.maximum(p[..., 1] - h, -(p[..., 1] + TH))
        return torch.maximum(left, torch.minimum(-(b) * 0.9, -(a - EDGE) * 0.9))

    def bank(x, z):                                    # the near shore we stand on
        return 2.2 - 5.0 * smoothstep(15, 34, z - 0.25 * x + 3 * torch.sin(x / 8))

    def sdf(p):
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        px, pz = -6.5, 17.0
        by = float(bank(torch.tensor(px), torch.tensor(pz)))
        return [(y + 1.9 - sea_height(x, z, 0.22), "sea"), ((y - bank(x, z) - 0.25 * fbm(p / 4, 3)) * 0.8, "grass"),
                (turf(p) * 0.85, "grass"), (roll(p), "turf"), (person(p, (px, by, pz), stride=0.04), "cloth")]

    g = grass((0.13, 0.21, 0.05), (0.30, 0.41, 0.12), flowers=0.22, scale=0.8)

    def turfmat(p, n):                                 # green skin outside, dark earth on the cut end
        a, b = frame(p)
        soil = _rgb(p, (0.26, 0.17, 0.10)) * (1 + 0.6 * fbm(p * 1.5, 3))[:, None]
        nx = n[..., 0] * math.cos(ang) - n[..., 2] * math.sin(ang)
        return _mix(g(p, n), soil, smoothstep(-0.5, -0.75, nx))

    return Scene(sdf, dict(sea=sea_color(20, 90), grass=g, turf=turfmat, cloth=cloth), cam=(-2, 7.0, -8),
                 look=(3, 11.5, 62), fov=42, size=(768, 512), sun=(-0.75, 0.55, -0.45), water=("sea",), tmax=2500,
                 max_step=8, steps=420, haze=1500, sky=((0.10, 0.28, 0.60), (0.58, 0.75, 0.90)))


# ---------------------------------------------------------------- sea_scroll
def sea_scroll() -> Scene:
    z0, R = 190.0, 330.0

    def lip(x):
        return z0 + R * (2.05 - 1.0 * smoothstep(40, 190, x)) + 14 * fbm(
            torch.stack([x / 40, x * 0, x * 0], -1), 3)

    def swell(x, u):
        bands = 2.4 * torch.sin(u / 24 * 6.28 * 0.5 + 2.0 * fbm(torch.stack([x / 90, x * 0, u / 60], -1), 3))
        return bands * smoothstep(40, 130, u) + sea_height(x, u, 0.5)

    def beach(x, z):
        return 2.4 - 5 * smoothstep(8, 40, z - 0.3 * x + 4 * torch.sin(x / 11))

    BU, BX = z0 + R * 0.86, -34.0

    def sdf(p):
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        u, n = scroll(p, z0, R)
        s = (n - swell(x, u)) * 0.75
        s = torch.where(z > z0, torch.maximum(torch.maximum(s, -(n + 14)), (u - lip(x)) * 0.8), s)
        # a small yacht sailing on the vertical part, upright relative to the water
        bx, bn, bu = x - BX, n - 1.5, u - BU
        hull = smax(ellipsoid(bx, bn - 1.6, bu, 9.5, 3.4, 2.8), bn - 1.8, 0.4)
        t = (bn - 2.5) / 24
        sail = torch.maximum(box(bx + 2.8 * t, bn - 14, bu, 10, 11.5, 0.22),
                             torch.maximum((bx - 6.2 * (1 - t)) * 0.95, (-bx - 5.4 * (1 - t)) * 0.95))
        py = float(beach(torch.tensor(3.5), torch.tensor(24.0)))
        return [(s, "sea"), ((y - beach(x, z)) * 0.85, "sand"), (hull, "hull"), (sail, "sail"),
                (person(p, (3.5, py, 24), stride=0.04), "cloth")]

    def water(p, n):
        u, h = scroll(p, z0, R)
        c = _mix(_rgb(p, (0.16, 0.46, 0.48)), _rgb(p, (0.03, 0.16, 0.30)), smoothstep(35, 120, u))
        patch = 0.5 + 1.6 * fbm(torch.stack([p[..., 0] / 60, u / 45, u * 0], -1), 3, 15)
        foam = (smoothstep(0.55, 1.0, swell(p[..., 0], u) / 2.6 + 0.6 * fbm(p / 7, 4, 6))
                * smoothstep(60, 140, u) * patch.clamp(0, 1))
        edge = smoothstep(26, 2, lip(p[..., 0]) - u)
        return _mix(c, _rgb(p, (0.86, 0.91, 0.93)), torch.maximum(foam * 0.6, edge).clamp(0, 1))

    return Scene(sdf, dict(sea=water, sand=sand, hull=(0.85, 0.84, 0.80), sail=(0.95, 0.93, 0.88), cloth=cloth),
                 cam=(0, 6.5, 0), look=(0, 118, 330), fov=72, sun=(-0.55, 0.62, -0.60), water=("sea",), tmax=1500,
                 max_step=14, steps=420, haze=2400, sky=((0.12, 0.32, 0.66), (0.60, 0.77, 0.91)))


SCENES = {f.__name__: f for f in (village_wave, sea_organ, echo_lawn, sleeping_hill, sky_pier, turned_gates,
                                  rolled_meadow, sea_scroll)}
