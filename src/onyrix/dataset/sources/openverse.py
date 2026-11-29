"""Openverse API — aggregated Creative Commons / public-domain images (mostly Flickr, Wikimedia).

Docs: https://api.openverse.org/v1/
Anonymous limits (observed 2026-11): 100 req/min, 1000 req/day, page_size<=20,
result depth <= 240 per query.
"""

from __future__ import annotations

import logging
from typing import Iterator

from .base import Candidate, HttpClient

log = logging.getLogger(__name__)

API = "https://api.openverse.org/v1/images/"
MAX_PAGE_SIZE = 20
MAX_DEPTH = 240


class OpenverseSource:
    name = "openverse"

    def __init__(self, http: HttpClient, licenses: list[str]):
        self.http = http
        # Openverse filters by its own license codes; pass only the ones it understands.
        known = {"cc0", "pdm", "by", "by-sa", "by-nc", "by-nd", "by-nc-sa", "by-nc-nd"}
        self.license_param = ",".join(l for l in licenses if l in known)

    def search(self, query: str, limit: int) -> Iterator[Candidate]:
        limit = min(limit, MAX_DEPTH)
        yielded = 0
        page = 1
        while yielded < limit:
            params = {
                "q": query,
                "page": page,
                "page_size": MAX_PAGE_SIZE,
                "category": "photograph",
                "mature": "false",
            }
            if self.license_param:
                params["license"] = self.license_param
            resp = self.http.get(API, params=params)
            if resp.status_code != 200:
                log.warning("openverse %r page %d -> HTTP %d: %s", query, page,
                            resp.status_code, resp.text[:200])
                return
            data = resp.json()
            results = data.get("results", [])
            if not results:
                return
            for r in results:
                yield Candidate(
                    source=self.name,
                    source_id=r["id"],
                    image_url=r["url"],
                    landing_url=r.get("foreign_landing_url") or "",
                    title=r.get("title") or "",
                    license=(r.get("license") or "").lower(),
                    license_version=r.get("license_version"),
                    license_url=r.get("license_url"),
                    creator=r.get("creator"),
                    attribution=r.get("attribution"),
                    width=r.get("width"),
                    height=r.get("height"),
                    tags=[t["name"] for t in r.get("tags") or [] if t.get("name")],
                    provider=r.get("provider"),
                )
                yielded += 1
                if yielded >= limit:
                    return
            if page >= data.get("page_count", 0):
                return
            page += 1
