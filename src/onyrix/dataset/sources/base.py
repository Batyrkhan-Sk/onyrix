"""Shared types and a polite HTTP client for image source APIs."""

from __future__ import annotations

import html
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Iterator, Protocol
from urllib.parse import urlparse

import requests

log = logging.getLogger(__name__)

@dataclass
class Candidate:
    """One image found by a source search, before download and filtering."""

    source: str                 # "openverse" | "wikimedia" | "nasa"
    source_id: str              # stable id inside the source
    image_url: str              # URL to download
    landing_url: str            # human-readable page (for attribution / review)
    title: str
    license: str                # normalized: cc0, pdm, by, by-sa, by-nc, ..., nasa-pd, other:<x>
    license_version: str | None = None
    license_url: str | None = None
    creator: str | None = None
    attribution: str | None = None
    width: int | None = None    # as reported by the source (may differ from downloaded file)
    height: int | None = None
    tags: list[str] = field(default_factory=list)
    description: str | None = None
    date_taken: str | None = None
    provider: str | None = None  # upstream provider, e.g. flickr (for Openverse results)
    fallback_urls: list[str] = field(default_factory=list)

    def text_blob(self) -> str:
        """All free text, lowercased — used for keyword blocklist checks."""
        parts = [self.title or "", self.description or "", " ".join(self.tags)]
        return " ".join(parts).lower()


class Source(Protocol):
    name: str

    def search(self, query: str, limit: int) -> Iterator[Candidate]:
        ...


_TAG_RE = re.compile(r"<[^>]+>")


def strip_html(value: str | None) -> str | None:
    if value is None:
        return None
    return html.unescape(_TAG_RE.sub("", value)).strip() or None


class HttpClient:
    """requests.Session wrapper with a User-Agent, per-host pacing and retry/backoff.

    Thread-safe pacing: at most one request per `min_interval` seconds per host.
    """

    def __init__(self, user_agent: str, min_interval: float = 0.25,
                 timeout: tuple[float, float] = (10.0, 30.0), max_retries: int = 3,
                 max_wait: float = 60.0, host_intervals: dict[str, float] | None = None):
        self.session = requests.Session()
        self.host_intervals = host_intervals or {}   # per-host overrides of min_interval
        self.session.headers["User-Agent"] = user_agent
        self.min_interval = min_interval
        self.timeout = timeout          # (connect, read) seconds
        self.max_retries = max_retries
        self.max_wait = max_wait        # cap on Retry-After / backoff sleeps
        self.total_deadline = 90.0      # hard limit per request, seconds
        self.max_bytes = 60 * 1024 * 1024
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()

    def _pace(self, url: str) -> None:
        host = urlparse(url).netloc
        interval = self.host_intervals.get(host, self.min_interval)
        with self._lock:
            now = time.monotonic()
            wait = self._last.get(host, 0.0) + interval - now
            self._last[host] = max(now, self._last.get(host, 0.0) + interval)
        if wait > 0:
            time.sleep(wait)

    def _get_with_deadline(self, url: str, params: dict | None) -> requests.Response:
        """GET with a hard wall-clock deadline and size cap (read timeouts alone are per-chunk)."""
        deadline = time.monotonic() + self.total_deadline
        resp = self.session.get(url, params=params, timeout=self.timeout, stream=True)
        chunks, size = [], 0
        try:
            for chunk in resp.iter_content(64 * 1024):
                chunks.append(chunk)
                size += len(chunk)
                if size > self.max_bytes:
                    raise requests.exceptions.ContentDecodingError(f"response > {self.max_bytes} bytes")
                if time.monotonic() > deadline:
                    raise requests.Timeout(f"exceeded {self.total_deadline}s total")
        finally:
            resp.close()
        resp._content = b"".join(chunks)
        resp._content_consumed = True
        return resp

    def get(self, url: str, params: dict | None = None) -> requests.Response:
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            self._pace(url)
            try:
                resp = self._get_with_deadline(url, params)
            except requests.RequestException as e:
                log.debug("GET %s failed (%s), attempt %d", url, e, attempt + 1)
                if attempt == self.max_retries:
                    raise
                time.sleep(delay)
                delay *= 2
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                retry_after = resp.headers.get("Retry-After")
                wait = float(retry_after) if retry_after and retry_after.isdigit() else delay
                wait = min(wait, self.max_wait)
                log.warning("GET %s -> HTTP %d, retry in %.0fs (attempt %d)",
                            url[:120], resp.status_code, wait, attempt + 1)
                if attempt == self.max_retries:
                    return resp
                time.sleep(wait)
                delay *= 2
                continue
            return resp
        raise RuntimeError("unreachable")
