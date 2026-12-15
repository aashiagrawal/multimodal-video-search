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
    segment_id: int
    rank: int  # 1-based
    score: float  # raw cosine similarity in that model's own space


@dataclass
class SearchResult:
    segment_id: int
    start: float
    end: float
    rrf_score: float
    ranks: dict[str, int]  # modality -> rank, only where retrieved
    scores: dict[str, float]  # modality -> raw score, only where retrieved
    frame_path: str | None  # absolute path, for previewing


@dataclass
class SearchRecord:
    query_id: int
    query: str
    timestamp: str  # ISO 8601, local time
    video_id: str
    settings: dict  # top_k, candidates_per_modality, rrf_k, weights, modalities
    provenance: dict  # model IDs + revisions, index metadata, library versions, device
    query_vectors: dict[str, np.ndarray]  # modality -> query embedding
    modality_hits: dict[str, list[ModalityHit]]  # modality -> ranked candidates
    results: list[SearchResult]  # fused, best first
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
