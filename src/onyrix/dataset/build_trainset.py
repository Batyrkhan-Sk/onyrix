"""Balance the CLIP-selected images into a training set with a held-out validation split.

Selection per category: round-robin over search queries (random order within a query, fixed
seed), skipping images once their query or creator hit the cap, until the category cap is
reached. Random within-query order on purpose: the aesthetic score already served as a floor
and is biased toward glossy images, so it is not used to rank.

Outputs in <output_root>/<name>/:
  train/<uid>.jpg, val/<uid>.jpg   hard links to data/raw (no extra disk)
  manifest.jsonl                   uid, split, category, query, license, attribution, source url
  ATTRIBUTION.md                   credits for every CC BY / BY-SA image used

Usage:
  python -m onyrix.dataset.build_trainset --config configs/trainset.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml

log = logging.getLogger("onyrix.trainset")
DATA = Path("data")


def load_selected() -> list[dict]:
    cand = {}
    with (DATA / "registry" / "candidates.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            cand[r["uid"]] = r          # last write wins
    rows = []
    with (DATA / "registry" / "relevance.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["selected"]:
                rows.append({**cand[r["uid"]], **r})
    return rows


def balance(rows: list[dict], cfg: dict) -> list[dict]:
    rng = random.Random(cfg["seed"])
    by_cat = defaultdict(lambda: defaultdict(list))
    for r in sorted(rows, key=lambda r: r["uid"]):       # deterministic before shuffling
        by_cat[r["category"]][r.get("query") or ""].append(r)
    caps = cfg["category_caps"]
    per_creator = Counter()
    chosen = []
    for cat in sorted(by_cat):
        cap = caps.get(cat, 0)
        queues = []
        for q in sorted(by_cat[cat]):
            items = by_cat[cat][q][:]
            rng.shuffle(items)
            queues.append(items[: cfg["max_per_query"] * 3])   # spare items for creator skips
        rng.shuffle(queues)
        taken_q = Counter()
        n = 0
        while n < cap and any(queues):
            progressed = False
            for qi, items in enumerate(queues):
                if n >= cap:
                    break
                while items:
                    r = items.pop(0)
                    creator = (r.get("creator") or f"_unknown_{r['uid']}").lower()
                    if per_creator[creator] >= cfg["max_per_creator"]:
                        continue
                    if taken_q[qi] >= cfg["max_per_query"]:
                        items.clear()
                        break
                    per_creator[creator] += 1
                    taken_q[qi] += 1
                    chosen.append(r)
                    n += 1
                    progressed = True
                    break
            if not progressed:
                break
    return chosen


def split(chosen: list[dict], frac: float, seed: int) -> None:
    rng = random.Random(seed + 1)
    by_cat = defaultdict(list)
    for r in chosen:
        by_cat[r["category"]].append(r)
    for cat, items in by_cat.items():
        items.sort(key=lambda r: r["uid"])
        rng.shuffle(items)
        n_val = max(1, round(len(items) * frac))
        for i, r in enumerate(items):
            r["split"] = "val" if i < n_val else "train"


def export(chosen: list[dict], out: Path) -> None:
    for sub in ("train", "val"):
        d = out / sub
        if d.exists():
            # only images/captions/latent caches we created live here
            shutil.rmtree(d)
        d.mkdir(parents=True)
    for r in chosen:
        src = (DATA / r["file"]).resolve()
        dst = out / r["split"] / f"{r['uid']}.jpg"
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    keys = ["uid", "split", "category", "query", "source", "provider", "title", "creator", "license",
            "license_version", "license_url", "attribution", "landing_url", "width", "height",
            "aesthetic", "ref_sim"]
    with (out / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for r in sorted(chosen, key=lambda r: (r["split"], r["category"], r["uid"])):
            f.write(json.dumps({k: r.get(k) for k in keys}, ensure_ascii=False) + "\n")
    lines = ["# Attribution", "",
             "Photographs used to train the onyrix-photo LoRA. Public-domain / CC0 / NASA images are",
             "listed for provenance; CC BY and CC BY-SA images require this credit.", ""]
    for r in sorted(chosen, key=lambda r: (r["license"], r["uid"])):
        lines.append(f"- {r.get('attribution') or (r.get('title') or r['uid']) + ' — ' + str(r.get('license'))}"
                     f" <{r.get('landing_url')}>")
    (out / "ATTRIBUTION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="configs/trainset.yaml")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    rows = load_selected()
    chosen = balance(rows, cfg)
    excl_path = Path(cfg.get("exclude_file", "configs/trainset_exclude.txt"))
    if excl_path.exists():
        # applied after balancing so a manual exclusion never reshuffles the other picks
        excl = {ln.split()[0] for ln in excl_path.read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.startswith("#")}
        chosen = [r for r in chosen if r["uid"] not in excl]
        log.info("excluded %d manually reviewed images", len(excl))
    split(chosen, cfg["val_fraction"], cfg["seed"])
    out = Path(cfg["output_root"]) / cfg["name"]
    export(chosen, out)
    shutil.copy2(args.config, out / "trainset_config.yaml")

    cats = Counter(r["category"] for r in chosen)
    val = Counter(r["category"] for r in chosen if r["split"] == "val")
    log.info("selected %d of %d (train %d, val %d)", len(chosen), len(rows),
             sum(1 for r in chosen if r["split"] == "train"), sum(val.values()))
    for c, n in cats.most_common():
        log.info("  %-28s %4d  (val %d)", c, n, val[c])
    log.info("top queries: %s", Counter(r.get("query") for r in chosen).most_common(8))
    log.info("top creators: %s", Counter((r.get("creator") or "?") for r in chosen).most_common(8))
    log.info("licenses: %s", dict(Counter(r["license"] for r in chosen)))


if __name__ == "__main__":
    main()
