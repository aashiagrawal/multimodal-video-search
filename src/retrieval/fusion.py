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
    item_id: int  # whatever is being ranked; in search, a frame number
    rrf_score: float
    ranks: dict[str, int] = field(default_factory=dict)  # modality -> 1-based rank (absent if not retrieved)


def reciprocal_rank_fusion(
    rankings: dict[str, list[int]],
    weights: dict[str, float] | None = None,
    k: int = config.RRF_K,
) -> list[FusedHit]:
    """Fuse per-modality rankings into one list, best first.

    rankings: modality -> item IDs ordered best-first (rank 1 = index 0).
    """
    return fuse_ranks(
        {m: {item: rank for rank, item in enumerate(ids, start=1)} for m, ids in rankings.items()},
        weights,
        k,
    )


def fuse_ranks(
    ranks: dict[str, dict[int, int]],
    weights: dict[str, float] | None = None,
    k: int = config.RRF_K,
) -> list[FusedHit]:
    """RRF over explicit rank tables: modality -> {item ID: 1-based rank}.

    Unlike a ranked list, a table can give several items the same rank. Search
    uses this so every frame inside one audio window shares that window's
    audio rank.
    weights: modality -> weight (default 1.0 each). A weight of 0 still records
             the item's rank in that modality but adds nothing to its score.
    An item missing from a modality's table contributes 0 for that modality.
    """
    weights = weights or {}
    hits: dict[int, FusedHit] = {}
    for modality, table in ranks.items():
        w = weights.get(modality, 1.0)
        for item, rank in table.items():
            hit = hits.setdefault(item, FusedHit(item, 0.0))
            hit.ranks[modality] = rank
            hit.rrf_score += w / (k + rank)

    # Ties (e.g. ranked 1st visually vs 1st by audio) are broken by the best
    # rank achieved in any modality, then by earlier position in the video,
    # so output order is deterministic.
    return sorted(
        hits.values(),
        key=lambda h: (-h.rrf_score, min(h.ranks.values()), h.item_id),
    )
