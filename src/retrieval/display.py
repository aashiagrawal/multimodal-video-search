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


def modality_cell(result: SearchResult, modality: str) -> str:
    """'#1 (0.142)' if the modality was searched, '–' if not. Audio rank and
    score belong to the 5s window around the frame."""
    if modality not in result.ranks:
        return "–"
    return f"#{result.ranks[modality]} ({result.scores[modality]:.3f})"


def result_rows(record: SearchRecord) -> list[list]:
    return [
        [
            i,
            format_timestamp(r.timestamp),
            round(r.rrf_score, 4),
            modality_cell(r, "visual"),
            modality_cell(r, "audio"),
        ]
        for i, r in enumerate(record.results, start=1)
    ]


RESULT_HEADERS = ["Rank", "Time", "Fused score", "Frame rank (score)", "Audio window rank (score)"]


def history_rows(records: list[SearchRecord]) -> list[list]:
    rows = []
    for rec in reversed(records):  # newest first
        top = rec.results[0] if rec.results else None
        rows.append(
            [
                rec.query_id,
                rec.query,
                "+".join(rec.settings["modalities"]),
                format_timestamp(top.timestamp) if top else "–",
                rec.latency_ms.get("total"),
            ]
        )
    return rows


HISTORY_HEADERS = ["#", "Query", "Searched", "Top match", "Latency (ms)"]
