"""Fashion shoots: a house model x outfit x preset x angle x pose, with the same face in every frame.

Three building blocks, each in its own file, so any one can change while the others stay put:
  configs/fashion/models.yaml    who    fictional adults; cast once into a reference portrait
  configs/fashion/presets.yaml   look   light, lens, film, set, mood
  configs/fashion/shoot_*.yaml   what   shots: outfit, framing, angle, pose

Identity works by reference, not by training: FLUX.2 klein reads the model's portrait (and, if a shot has
`outfit_ref` or `scene_ref`, a garment photo or a place — e.g. an Onyrix landscape) next to the prompt.

  python -m onyrix.fashion.shoot --config configs/fashion/shoot_v1.yaml --cast    # portraits only
  python -m onyrix.fashion.shoot --config configs/fashion/shoot_v1.yaml [--shots y2k_hall ...]
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path

import yaml

from ..inference.comfy_client import comfy_server
from ..inference.workflows import KleinSpec, klein

log = logging.getLogger("onyrix.fashion")
CFG = Path("configs/fashion")
CASTING = Path("outputs/fashion/casting")
SKIN = ("Real skin with visible pores, fine lines and slight unevenness, natural asymmetry, loose strands of hair, "
        "no retouching.")


def load(p: Path) -> dict:
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def cast_prompt(face: str) -> str:
    return (f"Casting polaroid style portrait of {' '.join(face.split())}. Head and shoulders, facing the camera, "
            f"neutral expression, plain white t-shirt, plain light grey wall, soft even daylight. {SKIN}")


def shot_prompt(shot: dict, preset: dict) -> str:
    parts = [" ".join(preset["look"].split()),
             f"{shot.get('framing', 'full-length shot').capitalize()} of the person from image 1, {shot.get('angle', 'facing the camera')}, "
             f"{shot.get('pose', 'standing naturally')}.",
             f"They wear {'the outfit from image 2' if shot.get('outfit_ref') else shot['outfit']}."]
    if shot.get("scene_ref"):
        parts.append(f"The place is the landscape from image {3 if shot.get('outfit_ref') else 2}, kept as it is.")
    parts.append("Same face, same hair and same features as image 1; the pose, light and background of image 1 are "
                 "not used. " + SKIN)
    return " ".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--cast", action="store_true", help="only make the casting portraits")
    ap.add_argument("--shots", nargs="*")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg, presets, models = load(a.config), load(CFG / "presets.yaml"), load(CFG / "models.yaml")
    root = Path(cfg["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    shots = [s for s in cfg["shots"] if not a.shots or s["name"] in a.shots]
    people = sorted({s["model"] for s in shots})
    c = cfg["comfy"]
    with comfy_server(Path(c["dir"]).resolve(), c["host"], c["port"], (root / "_comfy_output").resolve(),
                      root / "comfyui.log", c.get("extra_args")) as client:

        def run(spec: KleinSpec, dest: Path, meta: dict) -> None:
            if dest.exists():
                return
            dest.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            entry = client.wait(client.submit(klein(spec)), timeout=1800)
            img = next(i for o in entry["outputs"].values() for i in o.get("images", []))
            shutil.copy2(root / "_comfy_output" / img["subfolder"] / img["filename"], dest)
            sec = round(time.perf_counter() - t0, 1)
            with (dest.parent / "jobs.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({**meta, "file": dest.name, "seed": spec.seed, "prompt": spec.prompt,
                                    "seconds": sec}) + "\n")
            log.info("%s  %.1fs", dest, sec)

        for m in people:
            for seed in cfg.get("cast_seeds", [1]):
                run(KleinSpec(prompt=cast_prompt(models[m]["face"]), seed=seed, width=832, height=1024),
                    CASTING / m / f"cast_s{seed}.png", {"model": m})
        if a.cast:
            return
        for s in shots:
            ref = CASTING / s["model"] / f"cast_s{cfg['pick'][s['model']]}.png"
            refs = [client.upload_image(ref, f"fashion_{s['model']}.png")]
            for k in ("outfit_ref", "scene_ref"):
                if s.get(k):
                    refs.append(client.upload_image(Path(s[k]), f"fashion_{s['name']}_{k}.png"))
            w, h = s.get("size", cfg["size"])
            for seed in s.get("seeds", [11]):
                run(KleinSpec(prompt=shot_prompt(s, presets[s["preset"]]), seed=seed, width=w, height=h, refs=refs),
                    root / f"{s['name']}_s{seed}.png", {k: s.get(k) for k in ("model", "preset", "outfit", "angle", "pose")})


if __name__ == "__main__":
    main()
