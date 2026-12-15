"""Milestone 6: natural-language search over one indexed video.

A Searcher loads one video's indexes (cheap) and uses the process-wide shared
text encoders (see embeddings/registry.py), then answers many queries.

Results are individual frames. Each query is embedded separately by SigLIP and
CLAP and searched only in its own modality's index:
  - visual ranks every frame directly;
  - audio ranks the 5s windows, and each frame takes the rank of the window
    centered closest to it.
The two rankings are fused with Reciprocal Rank Fusion, then spread out in time
(temporal non-maximum suppression) so the top results are different moments,
not neighboring copies of one shot. Modalities flagged uninformative at index
time are skipped by default. Every search is recorded in an in-memory history.
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import numpy as np

from src import config
from src.indexing.build_indexes import MODALITIES, frame_times_path, load_index
from src.preprocessing.video_processor import extract_frame, load_manifest
from src.retrieval.fusion import fuse_ranks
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


def spread_out(hits: list, times: np.ndarray, top_k: int, min_gap: float) -> list:
    """Temporal non-maximum suppression: walk hits best-first, keeping one only
    if it is at least `min_gap` seconds from every hit already kept."""
    kept: list = []
    for hit in hits:
        t = times[hit.item_id]
        if all(abs(t - times[k.item_id]) >= min_gap for k in kept):
            kept.append(hit)
            if len(kept) == top_k:
                break
    return kept


class Searcher:
    def __init__(self, video_id: str, history: SearchHistoryStore | None = None):
        import faiss
        import torch
        import transformers

        self.video_id = video_id
        self.history = history or InMemorySearchHistory()
        manifest = load_manifest(video_id)
        self.source_path = Path(manifest["source_path"])
        self.windows = {s["segment_id"]: s for s in manifest["segments"]}
        self.processed_dir = config.processed_dir_for(video_id)

        self.indexes, self.index_meta = {}, {}
        for modality in MODALITIES:
            loaded = load_index(video_id, modality)
            if loaded is not None:
                self.indexes[modality], self.index_meta[modality] = loaded
        if "visual" not in self.indexes:
            # Results are frames, so the visual index defines what can be returned.
            raise FileNotFoundError(f"No visual index for '{video_id}'. Build indexes first.")

        # Frame number -> timestamp, and -> the audio window centered closest to it.
        self.frame_times = np.load(frame_times_path(video_id))
        ids = np.array(sorted(self.windows))
        mids = np.array([self.windows[i]["midpoint"] for i in ids])
        self.frame_window = ids[np.abs(self.frame_times[:, None] - mids[None, :]).argmin(axis=1)]
        # Each window's representative frame (closest to its midpoint), used
        # when searching by audio alone.
        self.window_frame = {
            int(w): int(np.abs(self.frame_times - m).argmin()) for w, m in zip(ids, mids)
        }

        # Shared, process-wide encoders; only for modalities this video has.
        from src.embeddings.registry import get_encoder

        self.encoders = {m: get_encoder(m) for m in self.indexes}

        self.provenance = {
            "models": {
                m: {
                    "model_id": self.index_meta[m]["model_id"],
                    "revision": _model_revision(self.index_meta[m]["model_id"]),
                    **(
                        {"logit_scale": self.encoders[m].logit_scale, "logit_bias": self.encoders[m].logit_bias}
                        if m == "visual"
                        else {}
                    ),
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
    def num_frames(self) -> int:
        return len(self.frame_times)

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

    def frame_image(self, frame_id: int) -> Path:
        """Full-resolution JPEG of one frame (extracted on first request, then cached)."""
        out = self.processed_dir / "result_frames" / f"frame_{frame_id:06d}.jpg"
        return extract_frame(self.source_path, float(self.frame_times[frame_id]), out)

    def search(
        self,
        query: str,
        top_k: int = config.DEFAULT_TOP_K,
        modalities: tuple[str, ...] | None = None,
        weights: dict[str, float] | None = None,
        min_gap: float = config.MIN_RESULT_GAP_SECONDS,
        rrf_k: int = config.RRF_K,
    ) -> SearchRecord:
        """Search one query and return (and record) its SearchRecord.

        modalities: which indexes to search (default: default_modalities).
        weights:    RRF weight per modality (default 1.0 each).
        min_gap:    minimum seconds between returned frames (0 = raw top frames).
        """
        modalities = tuple(m for m in (modalities or self.default_modalities) if m in self.indexes)
        if not modalities:
            raise ValueError(f"None of the requested modalities are indexed; available: {self.available_modalities}")
        weights = {m: (weights or {}).get(m, 1.0) for m in modalities}

        t_total = time.perf_counter()
        latency: dict[str, float] = {}
        query_vectors, modality_hits = {}, {}

        for m in modalities:
            t = time.perf_counter()
            vec = self.encoders[m].encode_text([query])  # (1, dim), unit-normalized
            latency[f"{m}_encode"] = _ms(t)

            # Exact search over everything: the indexes are small, and fusion
            # plus spreading need the full ranking, not just the top few.
            t = time.perf_counter()
            index = self.indexes[m]
            scores, ids = index.search(vec, index.ntotal)
            latency[f"{m}_search"] = _ms(t)

            query_vectors[m] = vec[0]
            modality_hits[m] = [
                ModalityHit(int(i), rank, float(s))
                for rank, (i, s) in enumerate(zip(ids[0], scores[0]), start=1)
                if i != -1
            ]

        t = time.perf_counter()
        window_rank = {h.item_id: h.rank for h in modality_hits.get("audio", [])}
        window_score = {h.item_id: h.score for h in modality_hits.get("audio", [])}
        frame_rank: dict[str, dict[int, int]] = {}
        audio_window_of: dict[int, int] = {}  # frame -> audio window it takes its rank from
        if "visual" in modalities:
            frame_rank["visual"] = {h.item_id: h.rank for h in modality_hits["visual"]}
            if "audio" in modalities:
                audio_window_of = {f: int(w) for f, w in enumerate(self.frame_window) if int(w) in window_rank}
        else:  # audio only: one representative frame per window
            for w in sorted(window_rank, key=window_rank.get):  # best window first
                audio_window_of.setdefault(self.window_frame[w], w)
        if "audio" in modalities:
            frame_rank["audio"] = {f: window_rank[w] for f, w in audio_window_of.items()}
        fused = fuse_ranks(frame_rank, weights, k=rrf_k)
        latency["fusion"] = _ms(t)

        t = time.perf_counter()
        kept = spread_out(fused, self.frame_times, top_k, min_gap)
        latency["spread"] = _ms(t)

        visual_score = {h.item_id: h.score for h in modality_hits.get("visual", [])}
        results = []
        for hit in kept:
            f = hit.item_id
            w = audio_window_of.get(f)
            scores = {}
            if "visual" in hit.ranks:
                scores["visual"] = visual_score[f]
            if w is not None:
                scores["audio"] = window_score[w]
            results.append(
                SearchResult(
                    frame_id=f,
                    timestamp=float(self.frame_times[f]),
                    rrf_score=hit.rrf_score,
                    ranks=dict(hit.ranks),
                    scores=scores,
                    audio_window=(self.windows[w]["start"], self.windows[w]["end"]) if w is not None else None,
                    match_probability=(
                        float(self.encoders["visual"].match_probability(scores["visual"]))
                        if "visual" in scores
                        else None
                    ),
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
                "min_gap_seconds": min_gap,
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
