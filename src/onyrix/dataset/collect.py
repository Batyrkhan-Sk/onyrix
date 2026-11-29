"""Collect license-clean candidate photographs from public APIs.

Pipeline per candidate:
  search -> license allowlist -> keyword blocklist (AI / non-photo) -> Flickr date cutoff
  -> download -> decode/verify -> min resolution -> downscale -> perceptual-hash dedup
  -> save JPEG + registry record

Usage:
  python -m onyrix.dataset.collect --config configs/collect.yaml
  python -m onyrix.dataset.collect --config configs/collect.yaml --categories skies --max-queries 2
"""

from __future__ import annotations

import argparse
import hashlib
import io
import logging
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import imagehash
import yaml
from PIL import Image
from tqdm import tqdm

from .registry import Registry, make_uid
from .sources import Candidate, HttpClient, NasaSource, OpenverseSource, WikimediaSource

log = logging.getLogger("onyrix.collect")

Image.MAX_IMAGE_PIXELS = 250_000_000
MAX_DOWNLOAD_BYTES = 60 * 1024 * 1024
_FLICKR_ID_RE = re.compile(r"flickr\.com/photos/[^/]+/(\d+)")


# ---------------------------------------------------------------- filters

def compile_blocklist(terms: list[str]) -> re.Pattern | None:
    if not terms:
        return None
    return re.compile(r"\b(" + "|".join(re.escape(t.lower()) for t in terms) + r")\b")


def prefilter(c: Candidate, cfg: dict, blocklist: re.Pattern | None) -> tuple[str, str] | None:
    """Return (status, reason) if the candidate should be rejected before download."""
    if c.license not in cfg["licenses_allowed"]:
        return "rejected_license", c.license
    if blocklist:
        m = blocklist.search(c.text_blob())
        if m:
            return "rejected_keyword", m.group(1)
    cutoff = cfg.get("flickr_max_photo_id")
    if cutoff and c.provider == "flickr":
        m = _FLICKR_ID_RE.search(c.landing_url or "")
        if m and int(m.group(1)) > cutoff:
            return "rejected_date", f"flickr id {m.group(1)} > cutoff"
    if c.width and c.height and min(c.width, c.height) < cfg["min_short_side"] \
            and c.source != "openverse":  # openverse sizes refer to the original, not the URL
        return "rejected_resolution", f"{c.width}x{c.height} (reported)"
    return None


# ---------------------------------------------------------------- download

def fetch_image(http: HttpClient, c: Candidate, cfg: dict) -> dict:
    """Download + validate + normalize one candidate. Runs in a worker thread."""
    last_err = "no url"
    for url in [c.image_url, *c.fallback_urls]:
        try:
            resp = http.get(url)
        except Exception as e:  # network errors after retries
            last_err = f"{type(e).__name__}: {e}"
            continue
        if resp.status_code != 200:
            last_err = f"HTTP {resp.status_code}"
            continue
        if len(resp.content) > MAX_DOWNLOAD_BYTES:
            last_err = "file too large"
            continue
        try:
            img = Image.open(io.BytesIO(resp.content))
            img.load()
        except Exception as e:
            last_err = f"decode: {e}"
            continue

        orig_w, orig_h = img.size
        if min(orig_w, orig_h) < cfg["min_short_side"]:
            return {"status": "rejected_resolution", "reason": f"{orig_w}x{orig_h}",
                    "image_url": url}

        if img.mode != "RGB":
            img = img.convert("RGB")
        max_long = cfg["max_long_side"]
        if max(img.size) > max_long:
            scale = max_long / max(img.size)
            img = img.resize((round(img.width * scale), round(img.height * scale)),
                             Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=cfg["jpeg_quality"], optimize=True)
        data = buf.getvalue()
        return {
            "status": "ok",
            "image_url": url,
            "bytes": data,
            "sha256": hashlib.sha256(data).hexdigest(),
            "phash": imagehash.phash(img),
            "width": img.width, "height": img.height,
            "orig_width": orig_w, "orig_height": orig_h,
        }
    return {"status": "download_error", "reason": last_err}


# ---------------------------------------------------------------- orchestration

def base_record(c: Candidate, uid: str, category: str, query: str) -> dict:
    return {
        "uid": uid,
        "source": c.source, "source_id": c.source_id, "provider": c.provider,
        "category": category, "query": query,
        "title": c.title, "creator": c.creator,
        "license": c.license, "license_version": c.license_version,
        "license_url": c.license_url, "attribution": c.attribution,
        "landing_url": c.landing_url, "image_url": c.image_url,
        "date_taken": c.date_taken,
        "tags": c.tags[:40],
        "description": (c.description or "")[:600] or None,
        "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def build_sources(cfg: dict, http: HttpClient) -> dict:
    scfg = cfg["sources"]
    sources = {}
    if scfg.get("openverse", {}).get("enabled"):
        sources["openverse"] = OpenverseSource(http, cfg["licenses_allowed"])
    if scfg.get("wikimedia", {}).get("enabled"):
        sources["wikimedia"] = WikimediaSource(http, scfg["wikimedia"].get("thumb_width", 1920))
    if scfg.get("nasa", {}).get("enabled"):
        sources["nasa"] = NasaSource(http)
    return sources


def run(cfg: dict, categories: list[str] | None, max_queries: int | None, dry_run: bool) -> None:
    out = Path(cfg["output_dir"])
    raw_dir = out / "raw"
    registry = Registry(out / "registry" / "candidates.jsonl")
    http = HttpClient(cfg["user_agent"], min_interval=cfg.get("min_request_interval", 0.25),
                      host_intervals=cfg.get("host_intervals"))
    sources = build_sources(cfg, http)
    blocklist = compile_blocklist(cfg.get("blocklist_terms", []))
    stats: Counter = Counter()

    jobs = []  # (category, source_name, query)
    for cat_name, cat in cfg["categories"].items():
        if categories and cat_name not in categories:
            continue
        if not categories and cat.get("enabled", True) is False:
            continue
        queries = cat["queries"][:max_queries] if max_queries else cat["queries"]
        for src_name in cat.get("sources", list(sources)):
            if src_name in sources:
                jobs.extend((cat_name, src_name, q) for q in queries)

    log.info("%d search jobs across %d sources; registry has %d records (%d kept)",
             len(jobs), len(sources), len(registry.records), len(registry.kept()))

    with ThreadPoolExecutor(max_workers=cfg.get("download_workers", 4)) as pool:
        for cat_name, src_name, query in tqdm(jobs, desc="queries", unit="q"):
            limit = cfg["sources"][src_name]["per_query_limit"]
            to_fetch: list[tuple[str, Candidate]] = []
            try:
                for c in sources[src_name].search(query, limit):
                    uid = make_uid(c.source, c.source_id)
                    if registry.seen(uid) or any(u == uid for u, _ in to_fetch):
                        stats["already_seen"] += 1
                        continue
                    rejected = prefilter(c, cfg, blocklist)
                    if rejected:
                        rec = base_record(c, uid, cat_name, query)
                        rec["status"], rec["reason"] = rejected
                        registry.add(rec)
                        stats[rejected[0]] += 1
                        continue
                    to_fetch.append((uid, c))
            except Exception as e:
                log.warning("search failed %s %r: %s", src_name, query, e)
                stats["search_error"] += 1
                continue

            if dry_run:
                stats["would_download"] += len(to_fetch)
                continue

            results = pool.map(lambda uc: fetch_image(http, uc[1], cfg), to_fetch)
            for (uid, c), res in zip(to_fetch, results):
                rec = base_record(c, uid, cat_name, query)
                rec["status"] = res["status"]
                rec["reason"] = res.get("reason")
                rec["image_url"] = res.get("image_url", c.image_url)
                if res["status"] == "ok":
                    dup = registry.find_duplicate(res["phash"], cfg["phash_threshold"])
                    if dup:
                        rec["status"], rec["duplicate_of"] = "duplicate", dup
                    else:
                        rel = Path("raw") / c.source / f"{uid}.jpg"
                        (out / rel).parent.mkdir(parents=True, exist_ok=True)
                        (out / rel).write_bytes(res["bytes"])
                        rec.update(file=rel.as_posix(), sha256=res["sha256"],
                                   phash=str(res["phash"]), width=res["width"],
                                   height=res["height"], orig_width=res["orig_width"],
                                   orig_height=res["orig_height"])
                        stats["bytes"] += len(res["bytes"])
                registry.add(rec)
                stats[rec["status"]] += 1

    mb = stats.pop("bytes", 0) / 1e6
    log.info("run finished: %s", dict(stats))
    log.info("saved %.1f MB this run; registry now keeps %d images", mb, len(registry.kept()))
    per_cat = Counter(r["category"] for r in registry.kept())
    for cat, n in sorted(per_cat.items()):
        log.info("  %-24s %d", cat, n)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="configs/collect.yaml")
    ap.add_argument("--categories", nargs="*", help="subset of category names to run")
    ap.add_argument("--max-queries", type=int, help="limit queries per category (for testing)")
    ap.add_argument("--dry-run", action="store_true", help="search and filter only, no downloads")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    run(cfg, args.categories, args.max_queries, args.dry_run)


if __name__ == "__main__":
    main()
