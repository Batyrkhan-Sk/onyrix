"""Wikimedia Commons MediaWiki API — freely licensed media with per-file license metadata.

Docs: https://commons.wikimedia.org/w/api.php
Wikimedia requires a descriptive User-Agent: https://meta.wikimedia.org/wiki/User-Agent_policy
"""

from __future__ import annotations

import logging
import re
from typing import Iterator

from .base import Candidate, HttpClient, strip_html

log = logging.getLogger(__name__)

API = "https://commons.wikimedia.org/w/api.php"
ALLOWED_MIME = {"image/jpeg", "image/png", "image/webp"}
_CC_RE = re.compile(r"^cc-(by(?:-nc)?(?:-sa|-nd)?)(?:-([\d.]+))?")
# upload.wikimedia.org rate-limits (HTTP 429) downloads of original files for non-browser
# clients; pre-rendered thumbnails at standard widths are served normally. Observed 2026-11.
STANDARD_THUMB_WIDTHS = (1920, 1280, 960)


def thumb_url(original_url: str, original_width: int, max_width: int) -> str | None:
    """Build a thumbnail URL at the largest standard width below the original width."""
    width = next((w for w in STANDARD_THUMB_WIDTHS if w <= max_width and w < original_width), None)
    if width is None:
        return None
    base = original_url.split("?", 1)[0]
    marker = "/wikipedia/commons/"
    if marker not in base:
        return None
    prefix, path = base.split(marker, 1)          # path = "a/ab/File_name.jpg"
    name = path.rsplit("/", 1)[-1]
    return f"{prefix}{marker}thumb/{path}/{width}px-{name}"


def normalize_license(code: str | None, short_name: str | None) -> tuple[str, str | None]:
    """Map Commons extmetadata License / LicenseShortName to Onyrix license codes."""
    c = (code or "").strip().lower()
    s = (short_name or "").strip().lower()
    if c.startswith("cc0") or s.startswith("cc0"):
        return "cc0", "1.0"
    if c.startswith("pd") or "public domain" in s:
        return "pdm", None
    m = _CC_RE.match(c)
    if m:
        return m.group(1), m.group(2)
    return f"other:{c or s or 'unknown'}", None


class WikimediaSource:
    name = "wikimedia"

    def __init__(self, http: HttpClient, thumb_width: int = 1920, batch: int = 50):
        self.http = http
        self.thumb_width = thumb_width
        self.batch = batch

    def search(self, query: str, limit: int) -> Iterator[Candidate]:
        params = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrsearch": f"{query} filetype:bitmap",
            "gsrnamespace": 6,
            "gsrlimit": min(self.batch, limit),
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "iiextmetadatafilter": "License|LicenseShortName|LicenseUrl|Artist|Credit|"
                                   "ImageDescription|DateTimeOriginal|Categories|ObjectName",
        }
        yielded = 0
        while yielded < limit:
            resp = self.http.get(API, params=params)
            if resp.status_code != 200:
                log.warning("wikimedia %r -> HTTP %d", query, resp.status_code)
                return
            data = resp.json()
            pages = (data.get("query") or {}).get("pages") or {}
            # generator results come keyed by pageid; keep search rank order
            for page in sorted(pages.values(), key=lambda p: p.get("index", 0)):
                info = (page.get("imageinfo") or [None])[0]
                if not info or info.get("mime") not in ALLOWED_MIME:
                    continue
                meta = {k: (v or {}).get("value") for k, v in (info.get("extmetadata") or {}).items()}
                lic, ver = normalize_license(meta.get("License"), meta.get("LicenseShortName"))
                width, height = info.get("width") or 0, info.get("height") or 0
                url = thumb_url(info["url"], width, self.thumb_width)
                if url is None:   # too small for any standard thumbnail width
                    continue
                categories = [c for c in (meta.get("Categories") or "").split("|") if c]
                yield Candidate(
                    source=self.name,
                    source_id=str(page["pageid"]),
                    image_url=url,
                    landing_url=info.get("descriptionurl") or "",
                    title=strip_html(meta.get("ObjectName")) or page.get("title", ""),
                    license=lic,
                    license_version=ver,
                    license_url=meta.get("LicenseUrl"),
                    creator=strip_html(meta.get("Artist")),
                    attribution=strip_html(meta.get("Credit")),
                    width=width,
                    height=height,
                    tags=categories,
                    description=strip_html(meta.get("ImageDescription")),
                    date_taken=strip_html(meta.get("DateTimeOriginal")),
                    provider="wikimedia",
                )
                yielded += 1
                if yielded >= limit:
                    return
            cont = data.get("continue")
            if not cont:
                return
            params.update(cont)
