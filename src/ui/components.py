"""HTML pieces for the web UI: status card, best-match card, result list, and
the relevance timeline. Pure functions of search output, so they're easy to
restyle or test without running Gradio."""

from __future__ import annotations

import html
import re

import numpy as np

from src import config
from src.retrieval.bm25 import tokenize
from src.retrieval.display import format_probability, format_timestamp
from src.retrieval.history import SearchRecord

ACCENT_A, ACCENT_B = "#8b5cf6", "#22d3ee"  # violet -> cyan, matches styles.css
SPEECH = "#f59e0b"  # amber


def highlight(text: str, terms: list[str]) -> str:
    """HTML-escape text and wrap words that BM25 matched in <mark>."""
    wanted = set(terms)
    out = []
    for piece in re.split(r"([A-Za-z0-9']+)", text):
        tokens = tokenize(piece) if piece else []
        esc = html.escape(piece)
        out.append(f"<mark>{esc}</mark>" if tokens and tokens[0] in wanted else esc)
    return "".join(out)


def _speech_line(speech: dict) -> str:
    return (
        f'<span class="vq-speech">“{highlight(speech["text"], speech["matched_terms"])}”</span> '
        f'<span class="vq-muted">{format_timestamp(speech["start"])}–{format_timestamp(speech["end"])}</span>'
    )


def hero() -> str:
    pills = "".join(
        f'<span class="vq-pill">{p}</span>'
        for p in [
            "SigLIP · every frame",
            f"CLAP · {config.WINDOW_SECONDS:g}s audio windows",
            "Whisper + BM25 · speech",
            "FAISS",
            "Reciprocal rank fusion",
        ]
    )
    return f"""
<div class="vq-hero">
  <div class="vq-hero-title">Search inside any video.</div>
  <div class="vq-hero-sub">Upload a clip, describe a moment in plain English, and jump straight to the frame.
  Every frame is embedded with a vision-language model, the audio with an audio-language model,
  and speech is transcribed and keyword-searched. The three rankings are fused.</div>
  <div class="vq-pills">{pills}</div>
</div>"""


def status_card(
    duration: float,
    num_frames: int,
    audio_meta: dict | None,
    num_windows: int,
    transcript_meta: dict | None,
    transcribed: bool = True,
) -> str:
    if audio_meta is None:
        audio_verdict, audio_cls = "No audio track", "vq-warn"
    elif not audio_meta.get("informative", True):
        audio_verdict = f"Audio sounds the same throughout (similarity {audio_meta['mean_pairwise_similarity']:.2f}) · Auto skips it"
        audio_cls = "vq-warn"
    else:
        audio_verdict, audio_cls = "Audio varies · Auto includes it", "vq-ok"
    n_speech = (transcript_meta or {}).get("num_segments", 0)
    if not transcribed:
        speech_verdict, speech_cls = "Speech not transcribed (toggle off) · speech search unavailable", "vq-warn"
    elif not n_speech:
        speech_verdict, speech_cls = "No speech found", "vq-warn"
    else:
        speech_verdict = (
            f"Speech found ({transcript_meta['language']}, {transcript_meta['speech_seconds']:.0f}s) · Auto includes it"
        )
        speech_cls = "vq-ok"
    stats = [
        (format_timestamp(duration), "duration"),
        (f"{num_frames:,}", "frames embedded"),
        (str(num_windows) if audio_meta else "–", "audio windows"),
        (str(n_speech) if transcribed else "–", "speech segments"),
    ]
    cells = "".join(f'<div class="vq-stat"><div class="vq-stat-v">{v}</div><div class="vq-stat-l">{l}</div></div>' for v, l in stats)
    return (
        f'<div class="vq-card"><div class="vq-ready">● Indexed and ready</div><div class="vq-stats">{cells}</div>'
        f'<div class="vq-verdict {audio_cls}">{audio_verdict}</div><div class="vq-verdict {speech_cls}">{speech_verdict}</div></div>'
    )


def transcript_list(segments: list[dict]) -> str:
    if not segments:
        return '<div class="vq-muted">No speech was found in this video.</div>'
    note = (
        '<div class="vq-muted" style="font-size:12px;margin-bottom:6px">Everything Whisper heard in this video. '
        "Speech search matches these sentences by exact keywords.</div>"
    )
    rows = "".join(
        f'<div class="vq-tr"><span class="vq-tr-t">{format_timestamp(s["start"])}</span>{html.escape(s["text"])}</div>'
        for s in segments
    )
    return f'{note}<div class="vq-transcript">{rows}</div>'


def _meter(p: float | None) -> str:
    if p is None:
        return '<div class="vq-meter vq-meter-na"><div style="width:0%"></div></div>'
    return f'<div class="vq-meter"><div style="width:{max(p * 100, 1.5):.1f}%"></div></div>'


def no_results_card(record: SearchRecord) -> str:
    """Shown when no modality returned anything (possible with speech only:
    BM25 ranks only sentences that contain a query word)."""
    names = " + ".join("speech" if m == "transcript" else m for m in record.settings["modalities"])
    hint = (
        "Speech search matches exact spoken words, so try a word from the transcript "
        "(open “Full transcript” on the left), or search with another mode."
        if record.settings["modalities"] == ["transcript"]
        else "Try rephrasing or another search mode."
    )
    return f"""
<div class="vq-card vq-best">
  <div class="vq-label">No matches for “{html.escape(record.query)}”</div>
  <div class="vq-big">Nothing found</div>
  <div class="vq-details">Searched {names}. {hint}</div>
</div>"""


def best_match_card(record: SearchRecord, num_frames: int) -> str:
    top = record.results[0]
    p = top.match_probability
    # The visual probability says nothing about speech: a sentence can match
    # while the frame shows something unrelated (or a blank screen).
    if top.speech:
        verdict, vcls = "Speech match", "vq-ok"
    elif p is None:
        verdict, vcls = "", ""
    else:
        verdict = "Strong visual match" if p >= 0.5 else "Possible visual match" if p >= 0.05 else "No confident visual match"
        vcls = "vq-ok" if p >= 0.5 else "vq-warn" if p >= 0.05 else "vq-bad"
    details = []
    if "visual" in top.scores:
        details.append(f"visual cosine <b>{top.scores['visual']:.3f}</b> · frame rank #{top.ranks['visual']} of {num_frames:,}")
    if "audio" in top.scores:
        a, b = top.audio_window
        details.append(f"audio cosine <b>{top.scores['audio']:.3f}</b> · window {format_timestamp(a)}–{format_timestamp(b)} rank #{top.ranks['audio']}")
    if top.speech:
        details.append(f"speech BM25 <b>{top.scores['transcript']:.2f}</b> · rank #{top.ranks['transcript']}<br>{_speech_line(top.speech)}")
    elif "transcript" in record.settings["modalities"] and not record.modality_hits.get("transcript"):
        # Keyword search: no spoken word matched any query word (synonyms don't count).
        details.append('<span class="vq-muted">speech: no spoken words match your query</span>')
    lat = record.latency_ms
    return f"""
<div class="vq-card vq-best">
  <div class="vq-label">Best match for “{html.escape(record.query)}”</div>
  <div class="vq-best-time">{format_timestamp(top.timestamp)}</div>
  <div class="vq-best-p"><span class="vq-big">{format_probability(p) if p is not None else "–"}</span>
    <span class="vq-muted">visual P(match)</span><span class="vq-badge {vcls}">{verdict}</span></div>
  {_meter(p)}
  <div class="vq-details">{'<br>'.join(details)}</div>
  <div class="vq-latency">searched {' + '.join('speech' if m == 'transcript' else m for m in record.settings['modalities'])} in <b>{lat['total']:.0f} ms</b>
    · encode {sum(v for k, v in lat.items() if k.endswith('_encode')):.0f} · search {sum(v for k, v in lat.items() if k.endswith('_search')):.1f}
    · fuse {lat['fusion']:.1f} · spread {lat['spread']:.1f}</div>
</div>"""


def result_list(record: SearchRecord) -> str:
    rows = []
    for i, r in enumerate(record.results, start=1):
        cos = " · ".join(f"{'speech' if m == 'transcript' else m} {s:.{2 if m == 'transcript' else 3}f}" for m, s in r.scores.items())
        rows.append(
            f'<div class="vq-row"><div class="vq-rank">{i}</div><div class="vq-row-time">{format_timestamp(r.timestamp)}</div>'
            f'<div class="vq-row-meter">{_meter(r.match_probability)}</div>'
            f'<div class="vq-row-p">{format_probability(r.match_probability)}</div><div class="vq-row-cos">{cos}</div>'
            + (f'<div class="vq-row-speech">{_speech_line(r.speech)}</div>' if r.speech else "")
            + "</div>"
        )
    return f'<div class="vq-card"><div class="vq-label">Top {len(rows)} moments (at least {record.settings["min_gap_seconds"]:g}s apart)</div>{"".join(rows)}</div>'


def _curve(times: np.ndarray, values: np.ndarray, duration: float, w: float, h: float, buckets: int = 300) -> str:
    """Area path of values (0-1) over time, max-pooled into buckets so a
    1-frame spike survives downsampling."""
    order = np.argsort(times)
    times, norm = times[order], values[order]
    idx = np.minimum((times / max(duration, 1e-6) * buckets).astype(int), buckets - 1)
    pooled = np.zeros(buckets)
    np.maximum.at(pooled, idx, norm)
    xs = (np.arange(buckets) + 0.5) / buckets * w
    ys = h - pooled * (h - 6)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    return f"M0,{h} L{pts} L{w},{h} Z"


def _line(times: np.ndarray, values: np.ndarray, duration: float, w: float, h: float) -> str:
    """Area path through sparse points (audio windows), held flat to the edges."""
    order = np.argsort(times)
    xs = np.concatenate([[0.0], times[order] / max(duration, 1e-6) * w, [w]])
    vs = values[order]
    ys = h - np.concatenate([[vs[0]], vs, [vs[-1]]]) * (h - 6)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    return f"M0,{h} L{pts} L{w},{h} Z"


def _relative_strength(scores: np.ndarray, scale: float) -> np.ndarray:
    """exp(scale * (cosine - best cosine)): how strong each moment is relative
    to the best, using the model's own learned logit scale. A frame 0.03
    below the best under SigLIP's scale (~117) shows at ~3%, so real matches
    spike and near-random scores flatten out (min-max scaling would stretch
    noise to full height)."""
    return np.exp(scale * (scores - scores.max()))


def _bars(spans: list[tuple[float, float, float]], duration: float, w: float, h: float) -> str:
    """Rectangles over [start, end] with heights 0-1 (speech segments)."""
    out = []
    for start, end, v in spans:
        x0, x1 = start / max(duration, 1e-6) * w, end / max(duration, 1e-6) * w
        top = h - v * (h - 6)
        out.append(f"M{x0:.1f},{h} L{x0:.1f},{top:.1f} L{x1:.1f},{top:.1f} L{x1:.1f},{h} Z")
    return " ".join(out)


def timeline(
    record: SearchRecord,
    frame_times: np.ndarray,
    windows: dict,
    speech_segments: dict,
    duration: float,
    scales: dict[str, float],
    match_probability,
) -> str:
    """SVG of match strength across the whole video, with the returned moments
    marked.
    Visual: SigLIP's calibrated P(match) per frame, on an absolute 0-100%
        scale, so a query that matches nothing stays flat.
    Audio: one point per window, relative to the best window (CLAP has no
        calibrated probability).
    Speech: a bar per matching sentence, height = BM25 score / best score.
    scales: modality -> the model's learned logit scale (audio).
    match_probability: function mapping visual cosines to P(match)."""
    W, H, PAD = 1000.0, 120.0, 22.0
    layers = []
    if "visual" in record.modality_hits:
        hits = record.modality_hits["visual"]
        t = frame_times[[h.item_id for h in hits]]
        v = match_probability(np.array([h.score for h in hits]))
        layers.append(("visual", _curve(t, v, duration, W, H - PAD), "url(#vqg)", 1.0))
    if "audio" in record.modality_hits:
        hits = record.modality_hits["audio"]
        t = np.array([windows[h.item_id]["midpoint"] for h in hits])
        v = _relative_strength(np.array([h.score for h in hits]), scales["audio"])
        layers.append(("audio", _line(t, v, duration, W, H - PAD), "#22d3ee", 0.3))
    if "transcript" in record.modality_hits and record.modality_hits["transcript"]:
        hits = record.modality_hits["transcript"]
        best = max(h.score for h in hits)
        spans = [(speech_segments[h.item_id]["start"], speech_segments[h.item_id]["end"], h.score / best) for h in hits]
        layers.append(("speech", _bars(spans, duration, W, H - PAD), SPEECH, 0.55))
    elif "transcript" in record.settings["modalities"]:
        layers.append(("speech", "", SPEECH, 0.55))  # searched, no keyword matches: legend only
    draw_order = {"audio": 0, "speech": 1, "visual": 2}
    paths = "".join(
        f'<path d="{d}" fill="{fill}" fill-opacity="{op if name != "visual" else 0.85}" stroke="none"/>'
        for name, d, fill, op in sorted(layers, key=lambda l: draw_order[l[0]])
        if d
    )
    marks = ""
    for i, r in enumerate(record.results, start=1):
        x = r.timestamp / max(duration, 1e-6) * W
        marks += (
            f'<line x1="{x:.1f}" y1="0" x2="{x:.1f}" y2="{H - PAD}" stroke="#fff" stroke-opacity="{0.9 if i == 1 else 0.45}" stroke-dasharray="{"" if i == 1 else "3 3"}"/>'
            f'<circle cx="{x:.1f}" cy="10" r="9" fill="{"#fff" if i == 1 else "#1f2433"}" stroke="#fff" stroke-opacity="0.6"/>'
            f'<text x="{x:.1f}" y="14" text-anchor="middle" font-size="11" font-weight="700" fill="{"#0b0d12" if i == 1 else "#fff"}">{i}</text>'
        )
    step = 5 if duration <= 30 else 10
    def anchor(x: float) -> str:  # keep edge labels inside the box
        return "start" if x < 20 else "end" if x > W - 20 else "middle"

    ticks = "".join(
        f'<text x="{x:.1f}" y="{H - 4}" font-size="11" fill="#8a90a2" text-anchor="{anchor(x)}">{format_timestamp(s)}</text>'
        for s in range(0, int(duration) + 1, step)
        for x in [s / duration * W]
    )
    colors = {"visual": ACCENT_A, "audio": ACCENT_B, "speech": SPEECH}
    notes = {"visual": " P(match), 0–100%", "audio": " relative to best window", "speech": " relative to best sentence"}
    legend = " · ".join(
        f'<span style="color:{colors[n]}">■</span> {n}'
        + (" (no keyword matches)" if n == "speech" and not d else notes[n])
        for n, d, *_ in layers
    )
    return f"""
<div class="vq-card">
  <div class="vq-label">Match strength across the video <span class="vq-muted">({legend})</span></div>
  <svg viewBox="0 0 {W:.0f} {H:.0f}" class="vq-timeline">
    <defs><linearGradient id="vqg" x1="0" x2="1"><stop offset="0" stop-color="{ACCENT_A}"/><stop offset="1" stop-color="{ACCENT_B}"/></linearGradient></defs>
    <line x1="0" y1="{H - PAD}" x2="{W}" y2="{H - PAD}" stroke="#2a3040"/>
    {paths}{marks}{ticks}
  </svg>
</div>"""
