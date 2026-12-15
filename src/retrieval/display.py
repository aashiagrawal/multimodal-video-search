"""Human-readable formatting shared by the CLI and the web UI."""

from __future__ import annotations

from src.retrieval.history import SearchRecord, SearchResult


def format_timestamp(seconds: float) -> str:
    """75.5 -> '1:15', 3725 -> '1:02:05'."""
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def format_range(start: float, end: float) -> str:
    return f"{format_timestamp(start)}–{format_timestamp(end)}"


def modality_cell(result: SearchResult, modality: str) -> str:
    """'#1 (0.142)' if the modality retrieved this segment, '–' if not searched."""
    if modality not in result.ranks:
        return "–"
    return f"#{result.ranks[modality]} ({result.scores[modality]:.3f})"


def result_rows(record: SearchRecord) -> list[list]:
    return [
        [
            i,
            format_range(r.start, r.end),
            round(r.rrf_score, 4),
            modality_cell(r, "visual"),
            modality_cell(r, "audio"),
        ]
        for i, r in enumerate(record.results, start=1)
    ]


RESULT_HEADERS = ["Rank", "Time", "Fused score", "Visual rank (score)", "Audio rank (score)"]


def history_rows(records: list[SearchRecord]) -> list[list]:
    rows = []
    for rec in reversed(records):  # newest first
        top = rec.results[0] if rec.results else None
        rows.append(
            [
                rec.query_id,
                rec.query,
                "+".join(rec.settings["modalities"]),
                format_range(top.start, top.end) if top else "–",
                rec.latency_ms.get("total"),
            ]
        )
    return rows


HISTORY_HEADERS = ["#", "Query", "Searched", "Top match", "Latency (ms)"]
