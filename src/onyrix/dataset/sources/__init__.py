"""Image source adapters. Each exposes `search(query, limit) -> Iterator[Candidate]`."""

from .base import Candidate, HttpClient, Source
from .nasa import NasaSource
from .openverse import OpenverseSource
from .wikimedia import WikimediaSource

__all__ = ["Candidate", "HttpClient", "Source", "NasaSource", "OpenverseSource", "WikimediaSource"]
