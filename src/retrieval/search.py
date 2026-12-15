"""Milestone 6: natural-language search over one indexed video.

A Searcher loads one video's indexes (cheap) and uses the process-wide shared
text encoders (see embeddings/registry.py), then answers many queries. Each
query is embedded separately by SigLIP and CLAP, each embedding searches only
its own modality's index, and the ranked lists are fused with Reciprocal Rank
Fusion. Modalities flagged uninformative at index time are skipped by default.
Every search is recorded in an in-memory history.
"""

from __future__ import annotations

import time
from datetime import datetime

from src import config
from src.indexing.build_indexes import MODALITIES, load_index
from src.preprocessing.video_processor import load_manifest
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.history import (
    InMemorySearchHistory,
    ModalityHit,
    SearchHistoryStore,
    SearchRecord,
    SearchResult,
)


def _model_revision(model_id: str) -> str | None:
    """Hugging Face commit hash of the locally cached model snapshot.

    The cache stores each download under snapshots/<commit hash>/, which pins
    the exact weights used (a model ID alone can point to updated weights later).
    """
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(model_id, "config.json")
    return path.split("/snapshots/")[1].split("/")[0] if isinstance(path, str) and "/snapshots/" in path else None


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


class Searcher:
    def __init__(self, video_id: str, history: SearchHistoryStore | None = None):
        import faiss
        import torch
        import transformers

        self.video_id = video_id
        self.history = history or InMemorySearchHistory()
        manifest = load_manifest(video_id)
        self.segments = {s["segment_id"]: s for s in manifest["segments"]}
        self.processed_dir = config.processed_dir_for(video_id)

        self.indexes, self.index_meta = {}, {}
        for modality in MODALITIES:
            loaded = load_index(video_id, modality)
            if loaded is not None:
                self.indexes[modality], self.index_meta[modality] = loaded
        if not self.indexes:
            raise FileNotFoundError(f"No indexes for '{video_id}'. Build them first.")

        # Shared, process-wide encoders; only for modalities this video has.
        from src.embeddings.registry import get_encoder

        self.encoders = {m: get_encoder(m) for m in self.indexes}

        self.provenance = {
            "models": {
                m: {
                    "model_id": self.index_meta[m]["model_id"],
                    "revision": _model_revision(self.index_meta[m]["model_id"]),
                }
                for m in self.encoders
            },
            "indexes": self.index_meta,
            "versions": {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "faiss": faiss.__version__,
            },
            "device": str(next(iter(self.encoders.values())).device),
        }

    @property
    def available_modalities(self) -> tuple[str, ...]:
        return tuple(self.indexes)

    @property
    def default_modalities(self) -> tuple[str, ...]:
        """Modalities used when a search doesn't specify any: every indexed
        modality except ones flagged uninformative at index time (e.g. audio
        that is one music track throughout). Falls back to all if none pass."""
        informative = tuple(m for m in self.indexes if self.index_meta[m].get("informative", True))
        return informative or self.available_modalities

    def search(
        self,
        query: str,
        top_k: int = config.DEFAULT_TOP_K,
        modalities: tuple[str, ...] | None = None,
        weights: dict[str, float] | None = None,
        candidates: int = config.CANDIDATES_PER_MODALITY,
        rrf_k: int = config.RRF_K,
    ) -> SearchRecord:
        """Search one query and return (and record) its SearchRecord.

        modalities: which indexes to search (default: default_modalities).
        weights:    RRF weight per modality (default 1.0 each).
        candidates: how many hits to pull from each index before fusing.
        """
        modalities = tuple(m for m in (modalities or self.default_modalities) if m in self.indexes)
        if not modalities:
            raise ValueError(f"None of the requested modalities are indexed; available: {self.available_modalities}")
        weights = {m: (weights or {}).get(m, 1.0) for m in modalities}

        t_total = time.perf_counter()
        latency: dict[str, float] = {}
        query_vectors, modality_hits, rankings = {}, {}, {}

        for m in modalities:
            t = time.perf_counter()
            vec = self.encoders[m].encode_text([query])  # (1, dim), unit-normalized
            latency[f"{m}_encode"] = _ms(t)

            t = time.perf_counter()
            index = self.indexes[m]
            scores, ids = index.search(vec, min(candidates, index.ntotal))
            latency[f"{m}_search"] = _ms(t)

            query_vectors[m] = vec[0]
            modality_hits[m] = [
                ModalityHit(int(i), rank, float(s))
                for rank, (i, s) in enumerate(zip(ids[0], scores[0]), start=1)
                if i != -1
            ]
            rankings[m] = [h.segment_id for h in modality_hits[m]]

        t = time.perf_counter()
        fused = reciprocal_rank_fusion(rankings, weights, k=rrf_k)[:top_k]
        latency["fusion"] = _ms(t)

        raw = {m: {h.segment_id: h.score for h in hits} for m, hits in modality_hits.items()}
        results = []
        for hit in fused:
            seg = self.segments[hit.segment_id]
            results.append(
                SearchResult(
                    segment_id=hit.segment_id,
                    start=seg["start"],
                    end=seg["end"],
                    rrf_score=hit.rrf_score,
                    ranks=dict(hit.ranks),
                    scores={m: raw[m][hit.segment_id] for m in hit.ranks},
                    frame_path=str(self.processed_dir / seg["frame_path"]) if seg.get("frame_path") else None,
                )
            )
        latency["total"] = _ms(t_total)

        record = SearchRecord(
            query_id=self.history.next_id(),
            query=query,
            timestamp=datetime.now().isoformat(timespec="seconds"),
            video_id=self.video_id,
            settings={
                "top_k": top_k,
                "candidates_per_modality": candidates,
                "rrf_k": rrf_k,
                "weights": weights,
                "modalities": list(modalities),
            },
            provenance=self.provenance,
            query_vectors=query_vectors,
            modality_hits=modality_hits,
            results=results,
            latency_ms=latency,
        )
        self.history.add(record)
        return record
