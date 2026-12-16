"""Render impossible scenes from rough collages: collage -> img2img (+ canny ControlNet) -> photo.

Each job in the config builds a collage (see collage.py) or takes a ready image (`init:` path,
e.g. a collage made by hand in any editor), or ray-marches a 3D `blockout:` (scenes.py), then sweeps denoise strengths x seeds with the
onyrix-photo LoRA. Lower denoise keeps the collage's layout; higher denoise lets the model
re-photograph it more freely (and drift away from the impossible structure). The canny
ControlNet holds the outlines so higher denoise stays usable.

Outputs in <output_root>/<job>/:
  collage.png, d<denoise>_s<seed>.png, sheet.jpg (collage | results grid), jobs.jsonl

Usage:
  python -m onyrix.inference.render --config configs/render/collages_v1.yaml [--jobs tower_tilted ...]
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

from .collage import build
from .comfy_client import comfy_server
from .workflows import ControlSpec, LoraSpec, Txt2ImgSpec, txt2img

log = logging.getLogger("onyrix.render")


def sheet(collage: Image.Image, results: dict, denoises: list, seeds: list, out: Path, cell: int = 220) -> None:
    head, lab = 16, 60
    W = lab + (1 + len(seeds)) * cell
    H = head + len(denoises) * cell
    s = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(s)
    t = collage.copy(); t.thumbnail((cell - 4, cell - 4)); s.paste(t, (lab + 2, head + 2))
    d.text((lab + 4, 2), "collage", fill="black")
    for ci, seed in enumerate(seeds, 1):
        d.text((lab + ci * cell + 4, 2), f"seed {seed}", fill="black")
    for ri, dn in enumerate(denoises):
        d.text((4, head + ri * cell + cell // 2), f"denoise\n{dn}", fill="black")
        for ci, seed in enumerate(seeds, 1):
            p = results.get((dn, seed))
            if p:
                t = Image.open(p).convert("RGB"); t.thumbnail((cell - 4, cell - 4))
                s.paste(t, (lab + ci * cell + 2, head + ri * cell + 2))
    s.save(out, quality=90)


def redraw_mask(size: tuple[int, int], spec: dict) -> Image.Image:
    """White = area the sampler may redraw. spec: {box: [x, y, w, h]} or {boxes: [[x, y, w, h], ...]},
    plus feather: px — e.g. only the sky, or only an inserted object and a seam."""
    from PIL import ImageFilter
    m = Image.new("L", size, 0)
    for x, y, w, h in spec.get("boxes", [spec.get("box")]):
        ImageDraw.Draw(m).rectangle([x, y, x + w, y + h], fill=255)
    f = spec.get("feather", 12)
    return m.filter(ImageFilter.GaussianBlur(f)) if f else m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--jobs", nargs="*", help="only these job names")
    ap.add_argument("--rebuild", action="store_true", help="re-render blockouts that already exist")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    root = Path(cfg["output_root"])
    d = cfg["defaults"]
    jobs = [j for j in cfg["jobs"] if not args.jobs or j["name"] in args.jobs]

    def controls_for(j: dict) -> list[dict]:
        if "controls" in j:
            return j["controls"]
        if "control" in j or "control" in d:          # legacy single canny control
            return [{"type": "canny", **d.get("control", {}), **j.get("control", {})}]
        return d.get("controls", [])

    # build collages (and depth maps) before ComfyUI starts: problems show up early, GPU is free
    depth_todo = []
    for j in jobs:
        out = root / j["name"]
        out.mkdir(parents=True, exist_ok=True)
        if j.get("blockout"):                              # ray-marched geometry with its own exact depth map
            from .blockout import render as render_blockout
            from .scenes import SCENES
            if not (out / "collage.png").exists() or args.rebuild:
                log.info("rendering blockout %s", j["blockout"])
                im = render_blockout(SCENES[j["blockout"]]())
                im["color"].save(out / "collage.png")
                im["depth"].convert("RGB").save(out / "depth.png")
            continue
        if not j.get("init") and not j.get("collage"):     # plain txt2img job: `size: [w, h]`, no init image
            Image.new("RGB", tuple(j.get("size", [512, 768])), "gray").save(out / "collage.png")
            continue
        img = Image.open(j["init"]).convert("RGB") if j.get("init") else build(j["collage"])
        w, h = (img.width // 64) * 64, (img.height // 64) * 64           # SD1.5 needs multiples of 8; 64 is safe
        img.crop((0, 0, w, h)).save(out / "collage.png")
        if j.get("redraw"):
            redraw_mask((w, h), j["redraw"]).save(out / "mask.png")
        if any(c["type"] == "depth" for c in controls_for(j)):
            depth_todo.append((out / "collage.png", out / "depth.png"))
    if depth_todo:
        from .depth import depth_maps
        log.info("computing %d depth maps", len(depth_todo))
        depth_maps(depth_todo)

    c = cfg["comfy"]
    with comfy_server(Path(c["dir"]).resolve(), c["host"], c["port"], (root / "_comfy_output").resolve(),
                      root / "comfyui.log", c.get("extra_args")) as client:
        for j in jobs:
            out = root / j["name"]
            t2i = not j.get("init") and not j.get("collage") and not j.get("blockout")
            init_name = None if t2i else client.upload_image(out / "collage.png", f"onyrix_{j['name']}.png")
            mask_name = (client.upload_image(out / "mask.png", f"onyrix_{j['name']}_mask.png")
                         if j.get("redraw") else None)
            denoises, seeds = j.get("denoise", d["denoise"]), j.get("seeds", d["seeds"])
            if t2i:
                denoises = [1.0]
            cns = [] if t2i else controls_for(j)
            controls = []
            for c_ in cns:
                if c_["type"] == "depth":
                    hint, pre = client.upload_image(out / "depth.png", f"onyrix_{j['name']}_depth.png"), "none"
                else:
                    hint, pre = init_name, "canny"
                controls.append(ControlSpec(model=c_["model"], image=hint, strength=c_["strength"],
                                            start=c_.get("start", 0.0), end=c_.get("end", 0.8), preprocess=pre,
                                            canny_low=c_.get("low", 0.2), canny_high=c_.get("high", 0.5)))
            results = {}
            for dn in denoises:
                for seed in seeds:
                    dest = out / f"d{dn}_s{seed}.png"
                    if dest.exists():
                        results[(dn, seed)] = dest
                        continue
                    spec = Txt2ImgSpec(
                        ckpt=d["ckpt"], vae=d.get("vae"), seed=seed,
                        prompt=j.get("prefix", d.get("prefix", "")) + " ".join(j["prompt"].split()),
                        negative=" ".join(j.get("negative", d["negative"]).split()),
                        steps=j.get("steps", d["steps"]), cfg=d["cfg"], sampler=d["sampler"],
                        scheduler=d["scheduler"],
                        loras=[LoraSpec(**l) for l in j.get("loras", d.get("loras", []))],
                        width=j.get("size", [512, 768])[0], height=j.get("size", [512, 768])[1],
                        init_image=init_name, denoise=dn, upscale_by=j.get("upscale_by", 1.0),
                        tiled_vae=j.get("tiled_vae", False), controls=controls, mask_image=mask_name,
                        filename_prefix=f"render/{j['name']}/d{dn}_s{seed}")
                    t0 = time.perf_counter()
                    entry = client.wait(client.submit(txt2img(spec)))
                    img = next(i for o in entry["outputs"].values() for i in o.get("images", []))
                    shutil.copy2(root / "_comfy_output" / img["subfolder"] / img["filename"], dest)
                    results[(dn, seed)] = dest
                    with (out / "jobs.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"job": j["name"], "denoise": dn, "seed": seed, "prompt": spec.prompt,
                                            "controls": cns, "loras": j.get("loras", d.get("loras", [])),
                                            "upscale_by": spec.upscale_by, "redraw": j.get("redraw"),
                                            "seconds": round(time.perf_counter() - t0, 1)}) + "\n")
                    log.info("%s denoise %.2f seed %d  %.1fs", j["name"], dn, seed, time.perf_counter() - t0)
            sheet(Image.open(out / "collage.png"), results, denoises, seeds, out / "sheet.jpg")
            log.info("wrote %s", out / "sheet.jpg")


if __name__ == "__main__":
    main()
