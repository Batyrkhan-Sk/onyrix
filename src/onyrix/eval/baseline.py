"""Fixed-prompt generation run through ComfyUI + automatic metrics + comparison grids.

Used for the Phase 2 baseline (base models, no LoRA) and later for every LoRA checkpoint, so
results stay comparable: same prompts, same seeds, same sampler settings.

Outputs in <output_root>/<run_name>/:
  images/<model>/<prompt_id>_s<seed>.png   (ComfyUI PNGs — workflow embedded in metadata)
  generations.jsonl                        timing + VRAM per image
  results.jsonl                            + clip_score, aesthetic, ref_sim per image
  summary.md                               per-model / per-prompt tables
  grid_<prompt_id>.jpg                     rows = models, columns = reference + seeds

Usage:
  python -m onyrix.eval.baseline --config configs/baseline.yaml
  python -m onyrix.eval.baseline --config configs/baseline.yaml --score-only
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import statistics
import time
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

from ..inference.comfy_client import ComfyClient, VramMonitor, comfy_server
from ..inference.workflows import LoraSpec, Txt2ImgSpec, txt2img

log = logging.getLogger("onyrix.baseline")

_WEIGHT = re.compile(r"\(([^()]+?):\s*[\d.]+\)")


def plain_prompt(text: str) -> str:
    """Prompt as CLIP should score it: whitespace collapsed, ComfyUI '(words:1.3)' weights removed."""
    return " ".join(_WEIGHT.sub(r"\1", text).split())


def generate(cfg: dict, run_dir: Path) -> None:
    c = cfg["comfy"]
    comfy_dir = Path(c["dir"]).resolve()
    comfy_out = (run_dir / "_comfy_output").resolve()
    gen_path = run_dir / "generations.jsonl"
    s = cfg["sampling"]

    # models with `reuse_from: <run dir>` copy identical earlier generations instead of re-rendering
    for m in cfg["models"]:
        src = m.get("reuse_from")
        if not src:
            continue
        src_dir = Path(src)
        old = [json.loads(l) for l in (src_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines()]
        have = {(r["prompt_id"], r["seed"]) for r in old if r["model"] == m["name"]}
        with gen_path.open("a", encoding="utf-8") as f:
            for r in old:
                dest = run_dir / r["file"]
                if r["model"] != m["name"] or dest.exists():
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_dir / r["file"], dest)
                f.write(json.dumps(r) + "\n")
        log.info("reused %d images of %s from %s", len(have), m["name"], src_dir)

    jobs = [(m, p, seed) for m in cfg["models"] for p in cfg["prompts"] for seed in cfg["seeds"]]
    todo = [j for j in jobs if not (run_dir / "images" / j[0]["name"] / f"{j[1]['id']}_s{j[2]}.png").exists()]
    log.info("%d images in run, %d to generate", len(jobs), len(todo))
    if not todo:
        return

    with comfy_server(comfy_dir, c["host"], c["port"], comfy_out, run_dir / "comfyui.log",
                      c.get("extra_args")) as client:
        stats = client.system_stats()
        dev = (stats.get("devices") or [{}])[0]
        log.info("ComfyUI device: %s, VRAM total %.0f MiB", dev.get("name"), dev.get("vram_total", 0) / 2**20)
        last_model = None
        for n, (m, p, seed) in enumerate(todo, 1):
            dest = run_dir / "images" / m["name"] / f"{p['id']}_s{seed}.png"
            w, h = p.get("size", [512, 512])
            # per-model prefix (e.g. a LoRA trigger "onyrix photo, "); scoring uses the bare prompt
            spec = Txt2ImgSpec(
                ckpt=m["ckpt"], prompt=m.get("prefix", "") + " ".join(p["text"].split()),
                negative=" ".join(p.get("negative", cfg["negative"]).split()),   # per-prompt override
                seed=seed, width=w, height=h, steps=s["steps"], cfg=s["cfg"], sampler=s["sampler"],
                scheduler=s["scheduler"], vae=cfg.get("vae"),
                loras=[LoraSpec(**l) for l in m.get("loras", [])],
                filename_prefix=f"{m['name']}/{p['id']}_s{seed}")
            t0 = time.perf_counter()
            with VramMonitor() as vram:
                entry = client.wait(client.submit(txt2img(spec)))
            secs = time.perf_counter() - t0
            img = next(i for o in entry["outputs"].values() for i in o.get("images", []))
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(comfy_out / img["subfolder"] / img["filename"], dest)
            rec = {"model": m["name"], "ckpt": m["ckpt"], "loras": m.get("loras", []), "prefix": m.get("prefix", ""),
                   "prompt_id": p["id"], "seed": seed, "width": w, "height": h,
                   "seconds": round(secs, 2), "peak_vram_mib": vram.peak,
                   "includes_model_load": m["name"] != last_model, "file": dest.relative_to(run_dir).as_posix()}
            last_model = m["name"]
            with gen_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            log.info("[%d/%d] %s %s s%d  %.1fs  peak %d MiB", n, len(todo), m["name"], p["id"], seed,
                     secs, vram.peak)


def score_and_report(cfg: dict, run_dir: Path) -> None:
    from .metrics import Scorer  # heavy import (CLIP) only when needed

    gens = {}
    for line in (run_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        gens[(r["model"], r["prompt_id"], r["seed"])] = r   # last write wins (resumed runs)
    prompts = {p["id"]: p for p in cfg["prompts"]}
    rows = [r for r in gens.values() if r["prompt_id"] in prompts]
    refs_dir = Path("references")
    ref_imgs = {pid: Image.open(refs_dir / p["ref"]).convert("RGB") for pid, p in prompts.items() if p.get("ref")}

    scorer = Scorer()
    images = [Image.open(run_dir / r["file"]).convert("RGB") for r in rows]
    scores = scorer.score(images, [plain_prompt(prompts[r["prompt_id"]]["text"]) for r in rows],
                          [ref_imgs.get(r["prompt_id"]) for r in rows])
    embs = scorer.image_embeddings(images)
    for r, sc in zip(rows, scores):
        r.update(sc)
    # impossible-element check: P(element present) vs the ordinary version of the scene
    for i, r in enumerate(rows):
        p = prompts[r["prompt_id"]]
        if p.get("element") and p.get("absent"):
            r["element_p"] = scorer.binary_prob(embs[i], p["element"], p["absent"])
    with (run_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # diversity across seeds, per model x prompt
    div = {}
    for key in {(r["model"], r["prompt_id"]) for r in rows}:
        idx = [i for i, r in enumerate(rows) if (r["model"], r["prompt_id"]) == key]
        div[key] = scorer.diversity(embs[idx])

    models = [m["name"] for m in cfg["models"]]
    lines = [f"# {cfg['run_name']}", "",
             f"Sampler {cfg['sampling']}, seeds {cfg['seeds']}, VAE {cfg.get('vae')}", "",
             "## Per model", "",
             "| model | element present | CLIP score | aesthetic | ref sim | seed diversity | s/image (warm) | peak VRAM MiB |",
             "|---|---|---|---|---|---|---|---|"]
    for m in models:
        mr = [r for r in rows if r["model"] == m]
        warm = [r["seconds"] for r in mr if not r["includes_model_load"]]
        refs = [r["ref_sim"] for r in mr if "ref_sim" in r]
        els = [r["element_p"] for r in mr if "element_p" in r]
        lines.append("| %s | %.2f | %.2f | %.2f | %.3f | %.3f | %.1f | %d |" % (
            m, statistics.mean(els) if els else float("nan"),
            statistics.mean(r["clip_score"] for r in mr), statistics.mean(r["aesthetic"] for r in mr),
            statistics.mean(refs) if refs else float("nan"),
            statistics.mean(v for (mm, _), v in div.items() if mm == m),
            statistics.median(warm) if warm else float("nan"), max(r["peak_vram_mib"] for r in mr)))
    lines += ["", "## Per prompt (element present / CLIP score / aesthetic / seed diversity)", "",
              "| prompt | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for pid in prompts:
        cells = []
        for m in models:
            pr = [r for r in rows if r["model"] == m and r["prompt_id"] == pid]
            if pr:
                el = [r["element_p"] for r in pr if "element_p" in r]
                cells.append("%s / %.1f / %.2f / %.3f" % ("%.2f" % statistics.mean(el) if el else "-",
                                                          statistics.mean(r["clip_score"] for r in pr),
                                                          statistics.mean(r["aesthetic"] for r in pr), div[(m, pid)]))
            else:
                cells.append("-")
        lines.append(f"| {pid} | " + " | ".join(cells) + " |")
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("wrote %s", run_dir / "summary.md")

    make_grids(cfg, run_dir, rows, ref_imgs)


def make_grids(cfg: dict, run_dir: Path, rows: list[dict], ref_imgs: dict, cell: int = 256) -> None:
    models, seeds = [m["name"] for m in cfg["models"]], cfg["seeds"]
    by = {(r["model"], r["prompt_id"], r["seed"]): r for r in rows}
    label_w, head = 70, 18
    for p in cfg["prompts"]:
        cols = 1 + len(seeds)
        grid = Image.new("RGB", (label_w + cols * cell, head + len(models) * cell), "white")
        d = ImageDraw.Draw(grid)
        d.text((4, 3), p["id"], fill="black")
        for ci, s in enumerate(["reference", *[f"seed {x}" for x in seeds]]):
            d.text((label_w + ci * cell + 4, 3), s, fill="black")
        for ri, m in enumerate(models):
            y = head + ri * cell
            d.text((4, y + cell // 2), m, fill="black")
            ref = ref_imgs.get(p["id"])
            if ref is not None:
                t = ref.copy(); t.thumbnail((cell - 4, cell - 4)); grid.paste(t, (label_w + 2, y + 2))
            for ci, seed in enumerate(seeds, start=1):
                r = by.get((m, p["id"], seed))
                if not r:
                    continue
                t = Image.open(run_dir / r["file"]).convert("RGB"); t.thumbnail((cell - 4, cell - 4))
                grid.paste(t, (label_w + ci * cell + 2, y + 2))
                d.text((label_w + ci * cell + 4, y + cell - 14),
                       f"clip {r['clip_score']:.1f} aes {r['aesthetic']:.1f}", fill="white")
        grid.save(run_dir / f"grid_{p['id']}.jpg", quality=88)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--score-only", action="store_true", help="skip generation, rescore existing images")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("httpx", "huggingface_hub", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg.get("inherit"):
        # take prompts / seeds / sampling / negative from a base config; keys here override
        with open(cfg["inherit"], encoding="utf-8") as f:
            cfg = {**yaml.safe_load(f), **cfg}
    run_dir = Path(cfg["output_root"]) / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
                                         encoding="utf-8")   # resolved snapshot for reproducibility
    if not args.score_only:
        generate(cfg, run_dir)
    score_and_report(cfg, run_dir)


if __name__ == "__main__":
    main()
