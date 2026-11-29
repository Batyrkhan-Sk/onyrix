"""Score collected images with CLIP: category relevance + similarity to the style references.

Keyword APIs are noisy (e.g. "eye macro" returns cats and birds), so every kept image gets:
  relevance  — zero-shot probability that the image matches its own category prompts rather
               than a list of generic off-topic negatives (0..1)
  ref_sim    — max cosine similarity to any reference image in references/ (style direction)
  ref_best   — which reference it is closest to

Outputs:
  data/registry/relevance.jsonl       one line per image
  data/cache/clip_vitl14.pt           image embeddings (reused later for diversity metrics)
  data/reports/relevance_<cat>.jpg    contact sheets sorted by relevance, for threshold choice
  data/selected/<cat>/                hard links to selected images only (browse this, not raw/)

Usage:
  python -m onyrix.dataset.relevance --config configs/relevance.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from pathlib import Path

import torch
import yaml
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageDraw
from transformers import CLIPModel, CLIPProcessor

from .aesthetic import load_predictor, score as aesthetic_score

log = logging.getLogger("onyrix.relevance")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def load_kept(registry_path: Path) -> list[dict]:
    latest: dict[str, dict] = {}
    with registry_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                latest[rec["uid"]] = rec
    return [r for r in latest.values() if r.get("status") == "ok" and r.get("file")]


class Clip:
    def __init__(self, name: str, device: str):
        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = CLIPModel.from_pretrained(name, dtype=self.dtype).to(device).eval()
        self.proc = CLIPProcessor.from_pretrained(name)

    @staticmethod
    def _as_tensor(out) -> torch.Tensor:
        # transformers 4.x returns a tensor; 5.x may return a model output object
        if isinstance(out, torch.Tensor):
            return out
        for attr in ("image_embeds", "text_embeds", "pooler_output"):
            val = getattr(out, attr, None)
            if val is not None:
                return val
        raise TypeError(f"unexpected CLIP output type {type(out)}")

    @torch.no_grad()
    def images(self, imgs: list[Image.Image]) -> torch.Tensor:
        px = self.proc(images=imgs, return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
        emb = self._as_tensor(self.model.get_image_features(pixel_values=px))
        return torch.nn.functional.normalize(emb.float(), dim=-1).cpu()

    @torch.no_grad()
    def texts(self, texts: list[str]) -> torch.Tensor:
        tok = self.proc(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        emb = self._as_tensor(self.model.get_text_features(**tok))
        return torch.nn.functional.normalize(emb.float(), dim=-1).cpu()


def _load_rgb(path: Path, max_side: int = 512) -> Image.Image:
    """Decode + shrink in a worker thread (CLIP only needs 224 px; draft() speeds up JPEG decode)."""
    im = Image.open(path)
    im.draft("RGB", (max_side, max_side))
    im = im.convert("RGB")
    im.thumbnail((max_side, max_side))
    return im


def embed_files(clip: Clip, paths: list[Path], batch: int, desc: str,
                workers: int = 6) -> torch.Tensor:
    out = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(paths), batch):
            imgs = list(pool.map(_load_rgb, paths[i:i + batch]))
            out.append(clip.images(imgs))
    return torch.cat(out) if out else torch.empty(0, 768)


def update_cache(clip: Clip, todo: list[dict], data_dir: Path, cache: dict, cache_path: Path,
                 batch: int, chunk: int = 512) -> None:
    """Embed missing images in chunks, saving the cache after each chunk (resumable)."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(todo), chunk):
        part = todo[start:start + chunk]
        embs = embed_files(clip, [data_dir / r["file"] for r in part], batch, "images")
        cache.update({r["uid"]: e for r, e in zip(part, embs)})
        torch.save(cache, cache_path)
        log.info("embedded %d / %d new images", min(start + chunk, len(todo)), len(todo))


def contact_sheet(rows: list[dict], data_dir: Path, out_path: Path, cols: int, size: int) -> None:
    if not rows:
        return
    label_h = 14
    n_rows = (len(rows) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * size, n_rows * (size + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, r in enumerate(rows):
        im = Image.open(data_dir / r["file"]).convert("RGB")
        im.thumbnail((size - 4, size - 4))
        x, y = (i % cols) * size, (i // cols) * (size + label_h)
        sheet.paste(im, (x + 2, y + label_h))
        reason = r.get("reject_reason") or ""
        mark = "" if r.get("selected", True) else (
            "  DUP" if "duplicate" in reason else "  PERSON" if "person" in reason
            else "  AES" if reason.startswith("aesthetic") else "  X")
        draw.text((x + 2, y + 1), f"rel {r['relevance']:.2f} aes {r.get('aesthetic', 0):.1f}{mark}",
                  fill="black" if r.get("selected", True) else "red")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=85)


def export_selected(rows: list[dict], data_dir: Path) -> None:
    """Rebuild data/selected/<category>/ with hard links to the selected images (no extra disk).

    This is a browsable view only; the registry + relevance.jsonl remain the source of truth.
    """
    sel_dir = data_dir / "selected"
    if sel_dir.exists():
        shutil.rmtree(sel_dir)
    n = 0
    for r in rows:
        if not r.get("selected"):
            continue
        src = data_dir / r["file"]
        dst = sel_dir / r["category"] / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
        n += 1
    log.info("exported %d selected images to %s", n, sel_dir)


def run(cfg: dict) -> None:
    with open(cfg["collect_config"], encoding="utf-8") as f:
        ccfg = yaml.safe_load(f)
    data_dir = Path(ccfg["output_dir"])
    recs = load_kept(data_dir / "registry" / "candidates.jsonl")
    log.info("%d kept images to score", len(recs))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip = Clip(cfg["clip_model"], device)

    # --- image embeddings (cached by uid)
    cache_path = data_dir / "cache" / "clip_vitl14.pt"
    cache: dict[str, torch.Tensor] = torch.load(cache_path) if cache_path.exists() else {}
    todo = [r for r in recs if r["uid"] not in cache]
    if todo:
        log.info("embedding %d new images (%d cached)", len(todo), len(cache))
        update_cache(clip, todo, data_dir, cache, cache_path, cfg["batch_size"])
    img_emb = torch.stack([cache[r["uid"]] for r in recs])

    # --- reference embeddings
    ref_paths = sorted(p for p in Path(cfg["references_dir"]).iterdir() if p.suffix.lower() in IMAGE_EXTS)
    ref_emb = embed_files(clip, ref_paths, cfg["batch_size"], "references")
    ref_sims = img_emb @ ref_emb.T                           # [N, R]
    ref_best_val, ref_best_idx = ref_sims.max(dim=1)

    # --- text embeddings: per-category prompts vs shared negatives
    tmpl = cfg["prompt_template"]
    neg_emb = clip.texts(cfg["negative_prompts"])            # [K, D]
    cat_emb = {name: clip.texts([tmpl.format(q) for q in cat["queries"]])
               for name, cat in ccfg["categories"].items()}
    scale = clip.model.logit_scale.exp().item()

    out_rows = []
    for i, r in enumerate(recs):
        e = img_emb[i]
        pos = (cat_emb[r["category"]] @ e).max()              # best-matching own-category prompt
        neg = neg_emb @ e                                     # [K]
        probs = torch.softmax(scale * torch.cat([pos.view(1), neg]), dim=0)
        out_rows.append({
            "uid": r["uid"], "category": r["category"], "file": r["file"],
            "creator": (r.get("creator") or "").strip().lower() or None,
            "relevance": round(probs[0].item(), 4),
            "top_negative": cfg["negative_prompts"][int(neg.argmax())],
            "ref_sim": round(ref_best_val[i].item(), 4),
            "ref_best": ref_paths[int(ref_best_idx[i])].name,
        })

    # --- gates: independent yes/no checks (e.g. "is a person the main subject?")
    gates = []
    for g in cfg.get("gates", []):
        g_emb = clip.texts(g["bad"] + g["good"])
        p_bad = torch.softmax(scale * img_emb @ g_emb.T, dim=1)[:, :len(g["bad"])].sum(1)
        gates.append((g["name"], g["max_prob"], p_bad))
    for i, row in enumerate(out_rows):
        for name, _, p_bad in gates:
            row[f"gate_{name}"] = round(p_bad[i].item(), 4)

    # --- aesthetic floor (LAION predictor on the cached CLIP embeddings)
    if cfg.get("aesthetic_weights"):
        aes = aesthetic_score(load_predictor(Path(cfg["aesthetic_weights"])), img_emb)
        for row, a in zip(out_rows, aes):
            row["aesthetic"] = round(a.item(), 3)
    aes_default = cfg.get("min_aesthetic")
    aes_overrides = cfg.get("min_aesthetic_overrides") or {}

    # --- selection: relevance threshold, gates, then greedy semantic dedup (most relevant first)
    min_rel, dedup_cos = cfg["min_relevance"], cfg["dedup_cosine"]
    dedup_same = cfg.get("dedup_cosine_same_creator", dedup_cos)
    order = sorted(range(len(out_rows)), key=lambda i: -out_rows[i]["relevance"])
    chosen: list[int] = []
    for i in order:
        row = out_rows[i]
        if row["relevance"] < min_rel:
            row["selected"], row["reject_reason"] = False, f"relevance<{min_rel} ({row['top_negative']})"
            continue
        failed = next((n for n, mx, _ in gates if row[f"gate_{n}"] > mx), None)
        if failed:
            row["selected"], row["reject_reason"] = False, f"gate {failed} ({row[f'gate_{failed}']:.2f})"
            continue
        floor = aes_overrides.get(row["category"], aes_default)
        if floor is not None and "aesthetic" in row and row["aesthetic"] < floor:
            row["selected"], row["reject_reason"] = False, f"aesthetic {row['aesthetic']:.2f}<{floor}"
            continue
        dup = None
        if chosen:
            sims = img_emb[chosen] @ img_emb[i]
            for k in torch.nonzero(sims >= min(dedup_cos, dedup_same)).flatten().tolist():
                other = out_rows[chosen[k]]
                same = row["creator"] is not None and row["creator"] == other["creator"]
                if sims[k] >= (dedup_same if same else dedup_cos):
                    dup = (other["uid"], sims[k].item(), same)
                    break
        if dup:
            row["selected"] = False
            row["reject_reason"] = (f"near-duplicate of {dup[0]} (cos {dup[1]:.3f}"
                                    f"{', same creator' if dup[2] else ''})")
            continue
        row["selected"], row["reject_reason"] = True, None
        chosen.append(i)
    log.info("selected %d / %d images (min_relevance=%.2f, dedup_cosine=%.2f / same creator %.2f)",
             len(chosen), len(out_rows), min_rel, dedup_cos, dedup_same)

    out_path = data_dir / "registry" / "relevance.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    log.info("wrote %s", out_path)
    export_selected(out_rows, data_dir)

    # --- per-category summary + contact sheets
    rep = cfg["report"]
    for cat in sorted({r["category"] for r in out_rows}):
        rows = sorted((r for r in out_rows if r["category"] == cat), key=lambda r: -r["relevance"])
        rel = torch.tensor([r["relevance"] for r in rows])
        log.info("%-26s n=%4d  selected %4d  median rel %.2f  median ref %.2f", cat, len(rows),
                 sum(r["selected"] for r in rows), rel.median().item(),
                 torch.tensor([r["ref_sim"] for r in rows]).median().item())
        contact_sheet(rows, data_dir, data_dir / "reports" / f"relevance_{cat}.jpg",
                      rep["sheet_columns"], rep["thumb_size"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="configs/relevance.yaml")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("httpx", "huggingface_hub", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    with open(args.config, encoding="utf-8") as f:
        run(yaml.safe_load(f))


if __name__ == "__main__":
    main()
