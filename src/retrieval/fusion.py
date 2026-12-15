"""Reciprocal Rank Fusion (Cormack, Clarke & Buettcher, 2009).

    RRF(d) = sum over modalities m of  w_m / (k + rank_m(d))

Uses only ranks, never raw scores: SigLIP and CLAP similarities live on
unrelated scales (~0.13 vs ~0.5 in our checks), so adding them directly
would let whichever model has bigger numbers dominate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src import config


@dataclass
class FusedHit:
    segment_id: int
    rrf_score: float
    ranks: dict[str, int] = field(default_factory=dict)  # modality -> 1-based rank (absent if not retrieved)


def reciprocal_rank_fusion(
    rankings: dict[str, list[int]],
    weights: dict[str, float] | None = None,
    k: int = config.RRF_K,
) -> list[FusedHit]:
    """Fuse per-modality rankings into one list, best first.

    rankings: modality -> segment IDs ordered best-first (rank 1 = index 0).
    weights:  modality -> weight (default 1.0 each). A weight of 0 still records
              the segment's rank in that modality but adds nothing to its score.
    A segment missing from a modality's list contributes 0 for that modality.
    """
    weights = weights or {}
    hits: dict[int, FusedHit] = {}
    for modality, ranked_ids in rankings.items():
        w = weights.get(modality, 1.0)
        for rank, seg_id in enumerate(ranked_ids, start=1):
            hit = hits.setdefault(seg_id, FusedHit(seg_id, 0.0))
            hit.ranks[modality] = rank
            hit.rrf_score += w / (k + rank)

    # Ties (e.g. ranked 1st visually vs 1st by audio) are broken by the best
    # rank achieved in any modality, then by earlier position in the video,
    # so output order is deterministic.
    return sorted(
        hits.values(),
        key=lambda h: (-h.rrf_score, min(h.ranks.values()), h.segment_id),
    )
