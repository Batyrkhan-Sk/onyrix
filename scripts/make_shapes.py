"""Draw simple silhouette assets for collages (RGBA PNGs in assets/shapes/).

Used where the dataset has no clean cut-out of an object: a flat, unambiguous silhouette is enough,
because img2img + the canny ControlNet re-photograph it (outline kept, surface re-drawn).

  python scripts/make_shapes.py
"""

from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path("assets/shapes")


def fishing_boat(scale: int = 4) -> Image.Image:
    """Side view, upright, waterline at the bottom edge. No masts or rigging: thin lines read as branches."""
    s = scale
    im = Image.new("RGBA", (320 * s, 112 * s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    P = lambda pts: [(x * s, y * s) for x, y in pts]  # noqa: E731
    # hull: transom at the stern (left), sheer rising to a raked bow (right)
    d.polygon(P([(12, 62), (90, 68), (170, 70), (250, 64), (318, 46), (276, 112), (30, 112), (12, 96)]),
              fill=(30, 36, 41, 255))
    d.polygon(P([(16, 100), (285, 100), (276, 112), (30, 112)]), fill=(122, 42, 34, 255))  # red boot-top
    d.line(P([(12, 64), (90, 70), (170, 72), (250, 66), (316, 48)]), fill=(200, 198, 190, 255), width=2 * s)
    # wheelhouse
    d.rectangle(P([(70, 24), (140, 68)]), fill=(214, 212, 204, 255))
    d.rectangle(P([(66, 18), (144, 25)]), fill=(150, 150, 146, 255))
    for x0 in (78, 100, 122):
        d.rectangle(P([(x0, 32), (x0 + 15, 44)]), fill=(38, 44, 50, 255))
    return im.resize((320, 112), Image.LANCZOS)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fishing_boat().save(OUT / "fishing_boat.png")
    print(OUT / "fishing_boat.png")
