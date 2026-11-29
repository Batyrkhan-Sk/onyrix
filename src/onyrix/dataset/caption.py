"""Structured captions for LoRA training: Florence-2 description + CLIP attributes.

For each image of a training set (data/train/<name>/{train,val}/<uid>.jpg):
  content     Florence-2-large <DETAILED_CAPTION>, cleaned ("The image shows ..." removed)
  color       measured from pixels: "black and white photo" / "monochrome toned photo" / none
  light, atmosphere, shot, technique
              CLIP ViT-L/14 zero-shot over fixed option lists (cached embeddings reused);
              kept only when the top option is confident

Training caption (<uid>.txt next to the image, what kohya reads):
  "<trigger>, <content>, <light>, <atmosphere>, <shot>, <technique>, <color>"
cut to CLIP's 75-token window by dropping trailing content sentences, never the trigger
or attributes.

Captioning rule for a look/style LoRA: caption what should stay controllable (subject, light,
weather, framing, B&W, techniques like infrared); do NOT caption the constant photographic
character (grain, analog feel, "realistic") so the trigger absorbs it.

All fields are stored in captions.jsonl for later re-formatting without re-running Florence.

Usage:
  python -m onyrix.dataset.caption --config configs/caption.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

log = logging.getLogger("onyrix.caption")

_PREFIX = re.compile(
    r"^(the|this) (image|photo|photograph|picture) (shows|is|depicts|captures|features|appears to be)"
    r"( of)?\s+|^in (this|the) (image|photo|picture),?\s+", re.I)
_DROP_SENTENCE = re.compile(
    r"overall (mood|atmosphere|feel)|the image (appears|is taken|seems|gives|creates)|"
    r"(creates|creating|giving) (a|an) (sense|feeling|atmosphere)|"
    r"photograph(ed)? (was|is) taken|in the style of", re.I)


_MEDIUM = re.compile(r"^(a |an )?(black and white|black-and-white|monochrome|sepia|vintage|old) "
                     r"(photo|photograph|image|picture)( of)?\s+", re.I)
_FILLER = re.compile(
    r",?\s*(and )?(the )?sky is visible[^,.]*"                                   # "the sky is visible ..."
    r"|,?\s*(at|in|on|towards|near)? ?the (very )?(top|bottom|left|right|center|centre|middle)"
    r"( (left|right))?( side| corner| part)? of the (image|frame|photo|picture),?"  # positional filler
    r"|,?\s*(creating|giving( it)?|adding( to)?|making( it)?|evoking|which (creates|gives|adds))"
    r" [^,.]*(atmosphere|feel|feeling|sense|mood|effect|look|backdrop|contrast|beauty|scene)[^,.]*",  # mood filler
    re.I)

# value judgements carry no visual information and pull toward stock-photo vocabulary
_PRAISE = re.compile(r"\b(beautiful|stunning|breathtaking|iconic|picturesque|majestic|serene|"
                     r"magnificent|gorgeous|amazing|spectacular|vibrant)\s+", re.I)


def clean_florence(text: str) -> list[str]:
    text = re.sub(r"<[^>]+>", "", text).strip()
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    out = []
    for i, s in enumerate(sents):
        if i and _DROP_SENTENCE.search(s):
            continue
        s = _PREFIX.sub("", s).rstrip(".").strip()
        s = _MEDIUM.sub("", s)                       # color/medium comes from the measured color field
        s = _PRAISE.sub("", _FILLER.sub("", s))
        s = re.sub(r"\b(a|an) (?=[aeiou])", "an ", re.sub(r"\ban (?=[^aeiou\s])", "a ", s))   # fix article after removal
        s = re.sub(r"\s{2,}", " ", s).strip(" ,")
        s = re.sub(r"^(and|in|on|at|with)\s+(?=[,.]|$)", "", s, flags=re.I).strip(" ,")
        if len(s.split()) < 3:                       # sentence was only filler
            continue
        if s:
            out.append(s[0].lower() + s[1:] if not s[:2].isupper() else s)
    return out


def color_mode(path: Path) -> str | None:
    im = Image.open(path)
    im.draft("RGB", (256, 256))
    a = np.asarray(im.convert("RGB").resize((128, 128)), dtype=np.float32) / 255
    sat = a.max(-1) - a.min(-1)                          # cheap chroma
    if np.percentile(sat, 95) < 0.04:
        return "black and white photo"
    hue_spread = np.std((a - a.mean(-1, keepdims=True)).reshape(-1, 3), axis=0).max()
    if np.percentile(sat, 95) < 0.12 and hue_spread < 0.03:
        return "monochrome toned photo"
    return None


class Florence:
    def __init__(self, name: str, device: str, num_beams: int, max_new_tokens: int):
        from transformers import AutoProcessor, Florence2ForConditionalGeneration
        self.device, self.dtype = device, torch.float16 if device == "cuda" else torch.float32
        self.model = Florence2ForConditionalGeneration.from_pretrained(name, dtype=self.dtype).to(device).eval()
        self.proc = AutoProcessor.from_pretrained(name)
        self.num_beams, self.max_new_tokens = num_beams, max_new_tokens

    @torch.no_grad()
    def __call__(self, images: list[Image.Image], task: str) -> list[str]:
        inputs = self.proc(text=[task] * len(images), images=images, return_tensors="pt").to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, num_beams=self.num_beams,
                                  do_sample=False)
        return self.proc.batch_decode(ids, skip_special_tokens=True)


def clip_attributes(embs: torch.Tensor, groups: dict, clip, temperature: float = 100.0) -> list[dict]:
    """Zero-shot per group: softmax over the group's prompts. Stores the top label and its
    probability unconditionally; the min_prob threshold is applied in compose(), so thresholds
    can be retuned with --recompose without re-running the models."""
    out = [{} for _ in range(embs.shape[0])]
    for gname, g in groups.items():
        labels = list(g["options"].keys())
        txt = clip.texts(list(g["options"].values()))
        probs = (temperature * embs @ txt.T).softmax(-1)
        for i in range(embs.shape[0]):
            j = int(probs[i].argmax())
            out[i][gname] = labels[j]
            out[i][gname + "_p"] = round(float(probs[i, j]), 3)
    return out


def compose(rec: dict, trigger: str, groups: dict, order: list[str], tokenizer, max_tokens: int = 75) -> str:
    a = rec["attributes"]
    attrs = [a[k] for k in order
             if a.get(k) and a[k] != "none" and a.get(k + "_p", 0) >= groups[k]["min_prob"]]
    if rec.get("color"):
        attrs.append(rec["color"])
    sents = list(rec["content"])
    while True:
        text = ", ".join([trigger, *(s for s in [". ".join(sents)] if s), *attrs])
        if len(tokenizer(text)["input_ids"]) - 2 <= max_tokens or len(sents) <= 1:
            break
        sents.pop()
    ids = tokenizer(text)["input_ids"][1:-1]
    if len(ids) > max_tokens:                             # single very long sentence: hard cut
        text = tokenizer.decode(ids[:max_tokens])
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="configs/caption.yaml")
    ap.add_argument("--limit", type=int, default=0, help="caption only the first N images (test)")
    ap.add_argument("--recompose", action="store_true", help="rebuild .txt from captions.jsonl only")
    ap.add_argument("--reattribute", action="store_true",
                    help="recompute CLIP attributes for all captioned images (after editing option lists)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("httpx", "huggingface_hub", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    root = Path(cfg["dataset_dir"])
    manifest = [json.loads(l) for l in (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    if args.limit:
        manifest = manifest[: args.limit]
    out_path = root / "captions.jsonl"
    done = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["uid"]] = r

    from transformers import CLIPTokenizer
    tokenizer = CLIPTokenizer.from_pretrained(cfg["clip_model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def attributes_for(items: list[dict]) -> list[dict]:
        """CLIP attributes from the cached embeddings (computed during relevance filtering)."""
        from .relevance import Clip
        cache = torch.load(Path(cfg["clip_cache"]))
        clip = Clip(cfg["clip_model"], device)
        for m in items:
            if m["uid"] not in cache:
                cache[m["uid"]] = clip.images([Image.open(root / m["split"] / f"{m['uid']}.jpg").convert("RGB")])[0]
        res = clip_attributes(torch.stack([cache[m["uid"]] for m in items]).float(), cfg["attributes"], clip)
        del clip
        torch.cuda.empty_cache()
        return res

    if args.reattribute:
        have = [m for m in manifest if m["uid"] in done]
        for m, a in zip(have, attributes_for(have)):
            done[m["uid"]]["attributes"] = a
            done[m["uid"]]["split"] = m["split"]
        with out_path.open("w", encoding="utf-8") as f:
            for r in done.values():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        log.info("re-attributed %d images", len(have))

    todo = [m for m in manifest if m["uid"] not in done]
    if todo and not args.recompose:
        attrs = attributes_for(todo)

        # 2) Florence-2 content descriptions, appended to captions.jsonl as we go (resumable)
        fl = Florence(cfg["florence_model"], device, cfg["num_beams"], cfg["max_new_tokens"])
        bs, t0 = cfg["batch_size"], time.perf_counter()
        with out_path.open("a", encoding="utf-8") as f:
            for start in range(0, len(todo), bs):
                part = todo[start:start + bs]
                paths = [root / m["split"] / f"{m['uid']}.jpg" for m in part]
                imgs = []
                for p in paths:
                    im = Image.open(p)
                    im.draft("RGB", (1024, 1024))
                    imgs.append(im.convert("RGB"))
                raw = fl(imgs, cfg["florence_task"])
                for m, p, text, a in zip(part, paths, raw, attrs[start:start + bs]):
                    rec = {"uid": m["uid"], "split": m["split"], "category": m["category"],
                           "florence_raw": text.strip(), "content": clean_florence(text),
                           "attributes": a, "color": color_mode(p)}
                    done[m["uid"]] = rec
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                n = start + len(part)
                if n % (bs * 25) == 0 or n == len(todo):
                    el = time.perf_counter() - t0
                    log.info("captioned %d / %d  (%.2f s/img, ~%.0f min left)", n, len(todo), el / n,
                             el / n * (len(todo) - n) / 60)

    # 3) training captions next to the images
    lengths = []
    for m in manifest:
        rec = done.get(m["uid"])
        if not rec:
            continue
        rec["content"] = clean_florence(rec["florence_raw"])    # cleaning rules may have changed
        text = compose(rec, cfg["trigger"], cfg["attributes"], cfg["attribute_order"], tokenizer)
        lengths.append(len(tokenizer(text)["input_ids"]) - 2)
        (root / m["split"] / f"{m['uid']}{cfg['caption_extension']}").write_text(text + "\n", encoding="utf-8")
    if lengths:
        log.info("wrote %d captions, tokens median %d max %d", len(lengths), int(np.median(lengths)), max(lengths))


if __name__ == "__main__":
    main()
