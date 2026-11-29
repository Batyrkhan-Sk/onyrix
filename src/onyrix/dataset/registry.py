"""Append-only JSONL registry of every image candidate the pipeline has seen.

One line per candidate, including rejected ones, so that:
  * collection is resumable (already-seen candidates are skipped),
  * every kept image carries its license / attribution metadata,
  * statistics on why images were rejected are reproducible.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

import imagehash


def make_uid(source: str, source_id: str) -> str:
    return hashlib.sha1(f"{source}:{source_id}".encode()).hexdigest()[:16]


class Registry:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records: dict[str, dict] = {}
        self._hashes: list[tuple[str, imagehash.ImageHash]] = []
        self._lock = threading.Lock()
        if self.path.exists():
            with self.path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    self.records[rec["uid"]] = rec  # later lines override earlier ones
            for rec in self.records.values():
                if rec.get("status") == "ok" and rec.get("phash"):
                    self._hashes.append((rec["uid"], imagehash.hex_to_hash(rec["phash"])))

    RETRYABLE = {"download_error"}

    def seen(self, uid: str) -> bool:
        """True if the candidate was already handled; failed downloads are retried."""
        rec = self.records.get(uid)
        return rec is not None and rec.get("status") not in self.RETRYABLE

    def find_duplicate(self, phash: imagehash.ImageHash, threshold: int) -> str | None:
        for uid, h in self._hashes:
            if phash - h <= threshold:
                return uid
        return None

    def add(self, record: dict) -> None:
        with self._lock:
            self.records[record["uid"]] = record
            if record.get("status") == "ok" and record.get("phash"):
                self._hashes.append((record["uid"], imagehash.hex_to_hash(record["phash"])))
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def kept(self) -> list[dict]:
        return [r for r in self.records.values() if r.get("status") == "ok"]
