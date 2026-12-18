"""Milestone 6: natural-language search over one indexed video.

A Searcher loads one video's indexes (cheap) and uses the process-wide shared
text encoders (see embeddings/registry.py), then answers many queries.

Results are individual frames. Each modality is searched separately:
  - visual (SigLIP embeddings) ranks every frame directly;
  - audio (CLAP embeddings) ranks the 5s windows;
  - transcript (BM25 keywords) ranks the Whisper speech segments.
Audio windows and speech segments are time spans: each frame takes the rank
of the span covering it (the window centered closest to it; the sentence
being spoken at that moment). The rankings are fused with Reciprocal Rank
Fusion, then spread out in time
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
from src.indexing.build_indexes import MODALITIES, frame_times_path, load_index, load_transcript
from src.retrieval.bm25 import BM25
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


# Modalities whose items are time spans rather than frames.
SPAN_MODALITIES = ("audio", "transcript")


class Searcher:
    def __init__(self, video_id: str, history: SearchHistoryStore | None = None, use_transcript: bool = True):
        """use_transcript=False leaves speech out entirely, even if a saved
        transcript exists (the UI's "Transcribe speech" toggle)."""
        import faiss
        import torch
        import transformers

        self.video_id = video_id
        self.history = history or InMemorySearchHistory()
        manifest = load_manifest(video_id)
        self.source_path = Path(manifest["source_path"])
        self.windows = {s["segment_id"]: s for s in manifest["segments"]}
        self.processed_dir = config.processed_dir_for(video_id)

        # Dense indexes (FAISS).
        self.indexes, self.index_meta = {}, {}
        for modality in MODALITIES:
            loaded = load_index(video_id, modality)
            if loaded is not None:
                self.indexes[modality], self.index_meta[modality] = loaded
        if "visual" not in self.indexes:
            # Results are frames, so the visual index defines what can be returned.
            raise FileNotFoundError(f"No visual index for '{video_id}'. Build indexes first.")
        self.frame_times = np.load(frame_times_path(video_id))

        # Sparse index (BM25 over transcript segments), rebuilt from text in ms.
        self.speech_segments: dict[int, dict] = {}
        self.bm25: BM25 | None = None
        loaded = load_transcript(video_id) if use_transcript else None
        if loaded is not None:
            segments, self.index_meta["transcript"] = loaded
            self.speech_segments = {seg["segment_id"]: seg for seg in segments}
            if segments:
                self.bm25 = BM25([seg["text"] for seg in segments])
                self._bm25_ids = [seg["segment_id"] for seg in segments]

        # Span modalities: frame -> covering span (-1 if none), and span ->
        # representative frame (used when visual isn't searched).
        self.frame_span: dict[str, np.ndarray] = {}
        self.span_frame: dict[str, dict[int, int]] = {}
        if "audio" in self.indexes:
            ids = np.array(sorted(self.windows))
            mids = np.array([self.windows[i]["midpoint"] for i in ids])
            self.frame_span["audio"] = ids[np.abs(self.frame_times[:, None] - mids[None, :]).argmin(axis=1)]
            self.span_frame["audio"] = {int(w): int(np.abs(self.frame_times - m).argmin()) for w, m in zip(ids, mids)}
        if self.bm25 is not None:
            covering = np.full(len(self.frame_times), -1)
            for seg_id in sorted(self.speech_segments, reverse=True):  # earlier segment wins an overlap
                seg = self.speech_segments[seg_id]
                covering[(self.frame_times >= seg["start"]) & (self.frame_times <= seg["end"])] = seg_id
            self.frame_span["transcript"] = covering
            # Show the frame where the sentence starts being spoken.
            self.span_frame["transcript"] = {
                sid: int(min(np.searchsorted(self.frame_times, seg["start"]), len(self.frame_times) - 1))
                for sid, seg in self.speech_segments.items()
            }

        # Shared, process-wide encoders; only for dense modalities this video has.
        from src.embeddings.registry import get_encoder

        self.encoders = {m: get_encoder(m) for m in self.indexes}

        models = {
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
        }
        if "transcript" in self.index_meta:
            meta = self.index_meta["transcript"]
            models["transcript"] = {
                "model_id": meta["model_id"],
                "language": meta.get("language"),
                "bm25": {"k1": config.BM25_K1, "b": config.BM25_B},
            }
        self.provenance = {
            "models": models,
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
        return tuple(self.indexes) + (("transcript",) if self.bm25 is not None else ())

    @property
    def default_modalities(self) -> tuple[str, ...]:
        """Modalities used when a search doesn't specify any: every available
        modality except ones flagged uninformative at index time (audio that
        is one music track throughout; a transcript with no speech). Falls
        back to all if none pass."""
        informative = tuple(m for m in self.available_modalities if self.index_meta[m].get("informative", True))
        return informative or self.available_modalities

    def frame_image(self, frame_id: int) -> Path:
        """Full-resolution JPEG of one frame (extracted on first request, then cached)."""
        out = self.processed_dir / "result_frames" / f"frame_{frame_id:06d}.jpg"
        return extract_frame(self.source_path, float(self.frame_times[frame_id]), out)

    def _search_transcript(self, query: str) -> list[ModalityHit]:
        """BM25-ranked speech segments; segments sharing no query term are left out."""
        scores = self.bm25.scores(query)
        scored = [(sc, sid) for sc, sid in zip(scores, self._bm25_ids) if sc > 0]
        scored.sort(key=lambda x: (-x[0], self.speech_segments[x[1]]["start"]))
        return [ModalityHit(sid, rank, float(sc)) for rank, (sc, sid) in enumerate(scored, start=1)]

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
        available = self.available_modalities
        modalities = tuple(m for m in (modalities or self.default_modalities) if m in available)
        if not modalities:
            raise ValueError(f"None of the requested modalities are indexed; available: {available}")
        weights = {m: (weights or {}).get(m, 1.0) for m in modalities}

        t_total = time.perf_counter()
        latency: dict[str, float] = {}
        query_vectors, modality_hits = {}, {}

        for m in modalities:
            if m == "transcript":
                t = time.perf_counter()
                modality_hits[m] = self._search_transcript(query)
                latency["transcript_search"] = _ms(t)
                continue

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
        span_mods = [m for m in SPAN_MODALITIES if m in modalities]
        span_rank = {m: {h.item_id: h.rank for h in modality_hits[m]} for m in span_mods}
        span_score = {m: {h.item_id: h.score for h in modality_hits[m]} for m in span_mods}
        span_of: dict[str, dict[int, int]] = {}  # modality -> {frame: span it takes its rank from}
        frame_rank: dict[str, dict[int, int]] = {}
        if "visual" in modalities:
            frame_rank["visual"] = {h.item_id: h.rank for h in modality_hits["visual"]}
            for m in span_mods:
                span_of[m] = {f: int(sp) for f, sp in enumerate(self.frame_span[m]) if int(sp) in span_rank[m]}
        else:
            # No visual ranking: candidates are each ranked span's representative
            # frame; every candidate is then scored by each span modality.
            own = {m: {} for m in span_mods}
            for m in span_mods:
                for sp in sorted(span_rank[m], key=span_rank[m].get):  # best span first
                    own[m].setdefault(self.span_frame[m][sp], sp)
            candidates = set().union(*own.values())
            for m in span_mods:
                span_of[m] = {}
                for f in candidates:
                    sp = own[m].get(f, int(self.frame_span[m][f]))
                    if sp in span_rank[m]:
                        span_of[m][f] = sp
        for m in span_mods:
            frame_rank[m] = {f: span_rank[m][sp] for f, sp in span_of[m].items()}
        fused = fuse_ranks(frame_rank, weights, k=rrf_k)
        latency["fusion"] = _ms(t)

        t = time.perf_counter()
        kept = spread_out(fused, self.frame_times, top_k, min_gap)
        latency["spread"] = _ms(t)

        visual_score = {h.item_id: h.score for h in modality_hits.get("visual", [])}
        results = []
        for hit in kept:
            f = hit.item_id
            scores = {}
            if "visual" in hit.ranks:
                scores["visual"] = visual_score[f]
            for m in span_mods:
                if f in span_of[m]:
                    scores[m] = span_score[m][span_of[m][f]]
            audio_w = span_of.get("audio", {}).get(f)
            speech_id = span_of.get("transcript", {}).get(f)
            speech = None
            if speech_id is not None:
                seg = self.speech_segments[speech_id]
                speech = {
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": seg["text"],
                    "matched_terms": self.bm25.matched_terms(query, self._bm25_ids.index(speech_id)),
                }
            results.append(
                SearchResult(
                    frame_id=f,
                    timestamp=float(self.frame_times[f]),
                    rrf_score=hit.rrf_score,
                    ranks=dict(hit.ranks),
                    scores=scores,
                    audio_window=(
                        (self.windows[audio_w]["start"], self.windows[audio_w]["end"]) if audio_w is not None else None
                    ),
                    match_probability=(
                        float(self.encoders["visual"].match_probability(scores["visual"]))
                        if "visual" in scores
                        else None
                    ),
                    speech=speech,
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
