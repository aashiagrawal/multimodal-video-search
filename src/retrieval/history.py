"""In-memory record of every search: query, settings, provenance, results, timings.

The store sits behind a small interface (add/get/list) so a persistent backend
(e.g. SQLite) can replace InMemorySearchHistory later without touching the
search code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass
class ModalityHit:
    item_id: int  # visual: frame number; audio: window ID; transcript: speech segment ID
    rank: int  # 1-based
    score: float  # visual/audio: cosine similarity in that model's space; transcript: BM25 score


@dataclass
class SearchResult:
    frame_id: int
    timestamp: float  # seconds into the video
    rrf_score: float
    # modality -> rank / raw score, only where searched. Audio values are those
    # of the window centered closest to this frame.
    ranks: dict[str, int]
    scores: dict[str, float]
    audio_window: tuple[float, float] | None  # (start, end) of that window
    match_probability: float | None = None  # SigLIP's calibrated P(match), visual only
    # Sentence being spoken at this frame, if transcript search matched it:
    # {"start", "end", "text", "matched_terms"}
    speech: dict | None = None


@dataclass
class SearchRecord:
    query_id: int
    query: str
    timestamp: str  # ISO 8601, local time
    video_id: str
    settings: dict  # top_k, min_gap_seconds, rrf_k, weights, modalities
    provenance: dict  # model IDs + revisions, index metadata, library versions, device
    query_vectors: dict[str, np.ndarray]  # modality -> query embedding
    modality_hits: dict[str, list[ModalityHit]]  # modality -> full ranking, best first
    results: list[SearchResult]  # fused, spread out, best first
    latency_ms: dict[str, float] = field(default_factory=dict)


class SearchHistoryStore(Protocol):
    def add(self, record: SearchRecord) -> None: ...
    def get(self, query_id: int) -> SearchRecord | None: ...
    def list(self) -> list[SearchRecord]: ...
    def next_id(self) -> int: ...


class InMemorySearchHistory:
    """Lives as long as the process; cleared when the search session exits."""

    def __init__(self) -> None:
        self._records: dict[int, SearchRecord] = {}

    def add(self, record: SearchRecord) -> None:
        self._records[record.query_id] = record

    def get(self, query_id: int) -> SearchRecord | None:
        return self._records.get(query_id)

    def list(self) -> list[SearchRecord]:
        return list(self._records.values())

    def next_id(self) -> int:
        return max(self._records, default=0) + 1
