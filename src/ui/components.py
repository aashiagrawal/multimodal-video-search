"""HTML pieces for the web UI: status card, best-match card, result list, and
the relevance timeline. Pure functions of search output, so they're easy to
restyle or test without running Gradio."""

from __future__ import annotations

import html

import numpy as np

from src import config
from src.retrieval.display import format_probability, format_timestamp
from src.retrieval.history import SearchRecord

ACCENT_A, ACCENT_B = "#8b5cf6", "#22d3ee"  # violet -> cyan, matches styles.css


def hero() -> str:
    pills = "".join(
        f'<span class="vq-pill">{p}</span>'
        for p in ["SigLIP · every frame", f"CLAP · {config.WINDOW_SECONDS:g}s audio windows", "FAISS", "Reciprocal rank fusion"]
    )
    return f"""
<div class="vq-hero">
  <div class="vq-hero-title">Search inside any video.</div>
  <div class="vq-hero-sub">Upload a clip, describe a moment in plain English, and jump straight to the frame.
  Every frame is embedded with a vision-language model, the audio with an audio-language model,
  and the two rankings are fused.</div>
  <div class="vq-pills">{pills}</div>
</div>"""


def status_card(duration: float, num_frames: int, fps: float | None, audio_meta: dict | None, num_windows: int) -> str:
    if audio_meta is None:
        verdict, cls = "No audio track · visual search", "vq-warn"
    elif not audio_meta.get("informative", True):
        verdict = f"Audio is uniform (similarity {audio_meta['mean_pairwise_similarity']:.2f}) · Auto uses visual"
        cls = "vq-warn"
    else:
        verdict, cls = "Audio varies · Auto fuses visual + audio", "vq-ok"
    stats = [
        (format_timestamp(duration), "duration"),
        (f"{num_frames:,}", "frames embedded"),
        (f"{fps:g}" if fps else "–", "fps"),
        (str(num_windows) if audio_meta else "–", "audio windows"),
    ]
    cells = "".join(f'<div class="vq-stat"><div class="vq-stat-v">{v}</div><div class="vq-stat-l">{l}</div></div>' for v, l in stats)
    return f'<div class="vq-card"><div class="vq-ready">● Indexed and ready</div><div class="vq-stats">{cells}</div><div class="vq-verdict {cls}">{verdict}</div></div>'


def _meter(p: float | None) -> str:
    if p is None:
        return '<div class="vq-meter vq-meter-na"><div style="width:0%"></div></div>'
    return f'<div class="vq-meter"><div style="width:{max(p * 100, 1.5):.1f}%"></div></div>'


def best_match_card(record: SearchRecord, num_frames: int) -> str:
    top = record.results[0]
    p = top.match_probability
    verdict = "" if p is None else ("Strong match" if p >= 0.5 else "Possible match" if p >= 0.05 else "No confident match")
    vcls = "" if p is None else ("vq-ok" if p >= 0.5 else "vq-warn" if p >= 0.05 else "vq-bad")
    details = []
    if "visual" in top.scores:
        details.append(f"visual cosine <b>{top.scores['visual']:.3f}</b> · frame rank #{top.ranks['visual']} of {num_frames:,}")
    if "audio" in top.scores:
        a, b = top.audio_window
        details.append(f"audio cosine <b>{top.scores['audio']:.3f}</b> · window {format_timestamp(a)}–{format_timestamp(b)} rank #{top.ranks['audio']}")
    lat = record.latency_ms
    return f"""
<div class="vq-card vq-best">
  <div class="vq-label">Best match for “{html.escape(record.query)}”</div>
  <div class="vq-best-time">{format_timestamp(top.timestamp)}</div>
  <div class="vq-best-p"><span class="vq-big">{format_probability(p) if p is not None else "–"}</span>
    <span class="vq-muted">P(match)</span><span class="vq-badge {vcls}">{verdict}</span></div>
  {_meter(p)}
  <div class="vq-details">{'<br>'.join(details)}</div>
  <div class="vq-latency">searched {' + '.join(record.settings['modalities'])} in <b>{lat['total']:.0f} ms</b>
    · encode {sum(v for k, v in lat.items() if k.endswith('_encode')):.0f} · search {sum(v for k, v in lat.items() if k.endswith('_search')):.1f}
    · fuse {lat['fusion']:.1f} · spread {lat['spread']:.1f}</div>
</div>"""


def result_list(record: SearchRecord) -> str:
    rows = []
    for i, r in enumerate(record.results, start=1):
        cos = " · ".join(f"{m} {s:.3f}" for m, s in r.scores.items())
        rows.append(
            f'<div class="vq-row"><div class="vq-rank">{i}</div><div class="vq-row-time">{format_timestamp(r.timestamp)}</div>'
            f'<div class="vq-row-meter">{_meter(r.match_probability)}</div>'
            f'<div class="vq-row-p">{format_probability(r.match_probability)}</div><div class="vq-row-cos">{cos}</div></div>'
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


def timeline(record: SearchRecord, frame_times: np.ndarray, windows: dict, duration: float, scales: dict[str, float]) -> str:
    """SVG of match strength across the whole video, with the returned moments
    marked. Visual: one point per frame. Audio: one point per window.
    scales: modality -> the model's learned logit scale."""
    W, H, PAD = 1000.0, 120.0, 22.0
    layers = []
    if "visual" in record.modality_hits:
        hits = record.modality_hits["visual"]
        t = frame_times[[h.item_id for h in hits]]
        v = _relative_strength(np.array([h.score for h in hits]), scales["visual"])
        layers.append(("visual", _curve(t, v, duration, W, H - PAD), "url(#vqg)", 1.0))
    if "audio" in record.modality_hits:
        hits = record.modality_hits["audio"]
        t = np.array([windows[h.item_id]["midpoint"] for h in hits])
        v = _relative_strength(np.array([h.score for h in hits]), scales["audio"])
        layers.append(("audio", _line(t, v, duration, W, H - PAD), "#22d3ee", 0.3))
    paths = "".join(
        f'<path d="{d}" fill="{fill}" fill-opacity="{op if name == "audio" else 0.85}" stroke="none"/>'
        for name, d, fill, op in sorted(layers, key=lambda l: l[0] != "audio")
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
    legend = " · ".join(
        f'<span style="color:{ACCENT_A if n == "visual" else ACCENT_B}">■</span> {n}' for n, *_ in layers
    )
    return f"""
<div class="vq-card">
  <div class="vq-label">Match strength across the video <span class="vq-muted">({legend}; relative to each model's best moment)</span></div>
  <svg viewBox="0 0 {W:.0f} {H:.0f}" class="vq-timeline">
    <defs><linearGradient id="vqg" x1="0" x2="1"><stop offset="0" stop-color="{ACCENT_A}"/><stop offset="1" stop-color="{ACCENT_B}"/></linearGradient></defs>
    <line x1="0" y1="{H - PAD}" x2="{W}" y2="{H - PAD}" stroke="#2a3040"/>
    {paths}{marks}{ticks}
  </svg>
</div>"""
