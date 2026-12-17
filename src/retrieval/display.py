"""Human-readable formatting shared by the CLI and the web UI."""

from __future__ import annotations

from src.retrieval.history import SearchRecord, SearchResult


def format_timestamp(seconds: float) -> str:
    """75 -> '1:15', 33.6 -> '0:33.6', 3725 -> '1:02:05'.

    Tenths are shown only when present (frame times rarely land on a whole second).
    """
    tenths = round(seconds * 10)
    h, rem = divmod(tenths, 36000)
    m, rem = divmod(rem, 600)
    s, frac = divmod(rem, 10)
    sec = f"{s:02d}.{frac}" if frac else f"{s:02d}"
    return f"{h}:{m:02d}:{sec}" if h else f"{m}:{sec}"


def format_probability(p: float | None) -> str:
    """0.9547 -> '95.5%', 0.0054 -> '0.5%', 3e-5 -> '<0.1%', None -> '–'."""
    if p is None:
        return "–"
    return "<0.1%" if p < 0.001 else f"{p:.1%}"


def cosine_cell(result: SearchResult, modality: str) -> str:
    """Raw cosine similarity, or '–' if the modality wasn't searched. Audio
    scores belong to the 5s window around the frame."""
    return f"{result.scores[modality]:.3f}" if modality in result.scores else "–"


def bm25_cell(result: SearchResult) -> str:
    return f"{result.scores['transcript']:.2f}" if "transcript" in result.scores else "–"


def rank_cell(result: SearchResult, modality: str) -> str:
    return f"#{result.ranks[modality]}" if modality in result.ranks else "–"


def result_rows(record: SearchRecord) -> list[list]:
    return [
        [
            i,
            format_timestamp(r.timestamp),
            format_probability(r.match_probability),
            cosine_cell(r, "visual"),
            rank_cell(r, "visual"),
            cosine_cell(r, "audio"),
            rank_cell(r, "audio"),
            bm25_cell(r),
            rank_cell(r, "transcript"),
            r.speech["text"] if r.speech else "–",
            round(r.rrf_score, 4),
        ]
        for i, r in enumerate(record.results, start=1)
    ]


RESULT_HEADERS = [
    "Rank",
    "Time",
    "P(match)",
    "Visual cosine",
    "Frame rank",
    "Audio cosine",
    "Audio window rank",
    "Speech BM25",
    "Speech rank",
    "Speech",
    "Fused score",
]


def history_rows(records: list[SearchRecord]) -> list[list]:
    rows = []
    for rec in reversed(records):  # newest first
        top = rec.results[0] if rec.results else None
        rows.append(
            [
                rec.query_id,
                rec.query,
                "+".join("speech" if m == "transcript" else m for m in rec.settings["modalities"]),
                format_timestamp(top.timestamp) if top else "–",
                format_probability(top.match_probability) if top else "–",
                rec.latency_ms.get("total"),
            ]
        )
    return rows


HISTORY_HEADERS = ["#", "Query", "Searched", "Top match", "P(match)", "Latency (ms)"]
