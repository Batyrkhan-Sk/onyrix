"""NASA Image and Video Library API — mostly public-domain space / Earth-observation imagery.

Docs: https://images.nasa.gov/docs/images.nasa.gov_api_docs.pdf
NASA media is generally not copyrighted, but some items contain third-party material;
records are tagged license="nasa-pd" so they can be reviewed separately.
"""

from __future__ import annotations

import logging
from typing import Iterator

from .base import Candidate, HttpClient

log = logging.getLogger(__name__)

API = "https://images-api.nasa.gov/search"


class NasaSource:
    name = "nasa"

    def __init__(self, http: HttpClient, page_size: int = 100):
        self.http = http
        self.page_size = page_size

    def search(self, query: str, limit: int) -> Iterator[Candidate]:
        yielded = 0
        page = 1
        while yielded < limit:
            resp = self.http.get(API, params={"q": query, "media_type": "image",
                                              "page": page, "page_size": self.page_size})
            if resp.status_code != 200:
                log.warning("nasa %r -> HTTP %d", query, resp.status_code)
                return
            items = (resp.json().get("collection") or {}).get("items") or []
            if not items:
                return
            for item in items:
                data = (item.get("data") or [{}])[0]
                links = item.get("links") or []
                thumb = next((l["href"] for l in links if l.get("rel") == "preview"), None)
                if not thumb or "~thumb" not in thumb:
                    continue
                nasa_id = data.get("nasa_id")
                yield Candidate(
                    source=self.name,
                    source_id=nasa_id,
                    image_url=thumb.replace("~thumb", "~large"),
                    fallback_urls=[thumb.replace("~thumb", "~medium"),
                                   thumb.replace("~thumb", "~orig")],
                    landing_url=f"https://images.nasa.gov/details/{nasa_id}",
                    title=data.get("title") or "",
                    license="nasa-pd",
                    creator=data.get("photographer") or data.get("secondary_creator")
                    or data.get("center"),
                    attribution=f"NASA ({data.get('center', '')})",
                    tags=data.get("keywords") or [],
                    description=data.get("description"),
                    date_taken=data.get("date_created"),
                    provider="nasa",
                )
                yielded += 1
                if yielded >= limit:
                    return
            page += 1
