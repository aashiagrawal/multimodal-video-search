"""Web UI: upload a video, search it in plain English, see the matching frames.

Run locally:   .venv/bin/python app.py      (then open http://127.0.0.1:7860)
On Hugging Face Spaces this file is the entry point.

Concurrency model: models are loaded once and shared by everyone (see
src/embeddings/registry.py); each browser session gets its own private search
history and current video via gr.State. Requests are queued one at a time,
since the models aren't safe to run concurrently on one device.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from src import config  # noqa: I001  (must import first: sets env vars before torch/faiss load)

import gradio as gr

from src.indexing.build_indexes import ALL_MODALITIES, build_indexes
from src.preprocessing.video_processor import (
    content_video_id,
    load_manifest,
    probe_video,
    process_video,
)
from src.retrieval.display import (
    HISTORY_HEADERS,
    RESULT_HEADERS,
    format_probability,
    format_timestamp,
    history_rows,
    result_rows,
)
from src.retrieval.history import InMemorySearchHistory
from src.retrieval.search import Searcher
from src.ui import components as ui

STYLES = (Path(__file__).parent / "src" / "ui" / "styles.css").read_text()
THEME = gr.themes.Base(
    primary_hue="violet",
    secondary_hue="cyan",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    body_background_fill_dark=(
        "radial-gradient(900px 500px at 10% -10%, rgba(139,92,246,0.22), transparent 60%), "
        "radial-gradient(800px 500px at 100% 0%, rgba(34,211,238,0.14), transparent 60%), #0b0d12"
    ),
)
# Always render in dark mode: the styling is designed for it.
FORCE_DARK = """() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'dark') {
    url.searchParams.set('__theme', 'dark');
    window.location.replace(url.href);
  }
}"""
EXAMPLE_QUERIES = [
    "the Eiffel Tower at night",
    "pastries in a display case",
    "a person playing the harp",
    "a dog barking",
    "knead the dough",
]

MODES = {
    "Auto": None,  # every modality not flagged uninformative at index time
    "Visual only": ("visual",),
    "Audio only": ("audio",),
    "Speech only": ("transcript",),
    "All (fused)": ("visual", "audio", "transcript"),
}
MODALITY_NAMES = {"visual": "visual", "audio": "audio", "transcript": "speech"}


# --- Housekeeping -------------------------------------------------------------


def cleanup_old_uploads() -> None:
    """Delete uploaded videos and everything derived from them after the retention period."""
    cutoff = time.time() - config.UPLOAD_RETENTION_HOURS * 3600
    if not config.UPLOADS_DIR.exists():
        return
    for video in config.UPLOADS_DIR.glob(f"{config.UPLOAD_ID_PREFIX}_*"):
        if video.stat().st_mtime < cutoff:
            vid = video.stem
            shutil.rmtree(config.processed_dir_for(vid), ignore_errors=True)
            shutil.rmtree(config.index_dir_for(vid), ignore_errors=True)
            video.unlink(missing_ok=True)


def new_session() -> dict:
    return {"history": InMemorySearchHistory(), "searcher": None, "last": None}


# --- Event handlers -----------------------------------------------------------


def on_index(video_path, transcribe, session, progress=gr.Progress()):
    session = session or new_session()
    if not video_path:
        raise gr.Error("Upload a video first.")
    cleanup_old_uploads()

    src = Path(video_path)
    try:
        info = probe_video(src)
    except Exception:
        raise gr.Error("Couldn't read that file as a video.")
    if not info["has_video"]:
        raise gr.Error("That file has no video stream.")
    if info["duration"] > config.MAX_VIDEO_SECONDS:
        raise gr.Error(
            f"Video is {format_timestamp(info['duration'])} long; "
            f"the limit is {format_timestamp(config.MAX_VIDEO_SECONDS)}."
        )

    progress(0.05, desc="Hashing video...")
    vid = content_video_id(src, prefix=config.UPLOAD_ID_PREFIX)
    config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    stored = config.UPLOADS_DIR / f"{vid}{src.suffix.lower() or '.mp4'}"
    if not stored.exists():
        shutil.copyfile(src, stored)
    stored.touch()  # reset the retention clock on re-upload

    progress(0.1, desc="Extracting audio windows...")
    process_video(stored, video_id=vid)
    progress(0.15, desc="Loading models and embedding every frame...")

    def report(msg: str, frac: float | None) -> None:
        # Frame embedding is nearly all of the work: map it onto 15-90%.
        progress(0.15 + 0.75 * frac if frac is not None else None, desc=msg)

    modalities = ALL_MODALITIES if transcribe else tuple(m for m in ALL_MODALITIES if m != "transcript")
    build_indexes(vid, progress=report, modalities=modalities)

    progress(0.95, desc="Loading indexes...")
    searcher = Searcher(vid, history=session["history"], use_transcript=transcribe)
    session.update(searcher=searcher, last=None, transcribed=transcribe)

    manifest = load_manifest(vid)
    status = ui.status_card(
        manifest["duration"],
        searcher.num_frames,
        searcher.index_meta.get("audio"),
        len(manifest["segments"]),
        searcher.index_meta.get("transcript"),
        transcribed=transcribe,
    )
    segments = sorted(searcher.speech_segments.values(), key=lambda s: s["start"])
    transcript = gr.update(value=ui.transcript_list(segments))
    return (
        session,
        status,
        gr.update(interactive=True),
        gr.update(interactive=True),
        gr.update(visible=transcribe, label=f"Full transcript ({len(segments)} segment{'' if len(segments) == 1 else 's'}, not search results)"),
        transcript,
    )


def on_search(query, mode, session):
    if not session or not session.get("searcher"):
        raise gr.Error("Index a video first.")
    query = (query or "").strip()
    if not query:
        raise gr.Error("Type a query.")
    searcher: Searcher = session["searcher"]
    requested = MODES[mode]
    if requested and not set(requested) & set(searcher.available_modalities):
        if requested == ("transcript",):
            if not session.get("transcribed", True):
                raise gr.Error("Speech wasn't transcribed. Turn on “Transcribe speech” and index again.")
            raise gr.Error("No speech was found in this video.")
        raise gr.Error(f"This video has no {'/'.join(MODALITY_NAMES[m] for m in requested)} index.")

    record = searcher.search(query, top_k=config.RESULTS_SHOWN, modalities=requested)
    session["last"] = record
    frames = [
        (
            str(searcher.frame_image(r.frame_id)),
            f"#{i} · {format_timestamp(r.timestamp)}"
            + (f" · P(match) {format_probability(r.match_probability)}" if r.match_probability is not None else ""),
        )
        for i, r in enumerate(record.results, start=1)
    ]
    duration = load_manifest(searcher.video_id)["duration"]
    return (
        session,
        gr.update(visible=True),
        gr.update(value=frames, selected_index=0 if frames else None),
        ui.best_match_card(record, searcher.num_frames) if record.results else ui.no_results_card(record),
        ui.timeline(
            record,
            searcher.frame_times,
            searcher.windows,
            searcher.speech_segments,
            duration,
            {m: enc.logit_scale for m, enc in searcher.encoders.items()},
            searcher.encoders["visual"].match_probability,
        ),
        ui.result_list(record) if record.results else "",
        result_rows(record),
        history_rows(session["history"].list()),
    )


def on_pick_result(session, evt: gr.SelectData):
    """Clicking a table row shows that result's frame in the gallery."""
    if not (session and session.get("last")):
        raise gr.Error("Run a search first.")
    row = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    return gr.update(selected_index=row)


# --- Layout -------------------------------------------------------------------

with gr.Blocks(title="Multimodal Video Search") as demo:
    session = gr.State(None)
    gr.HTML(ui.hero())

    with gr.Row(equal_height=False):
        with gr.Column(scale=5, elem_classes="vq-panel"):
            gr.HTML('<div class="vq-step">① Upload a video</div>')
            video_in = gr.Video(label="Video", sources=["upload"], show_label=False, height=360)
            transcribe = gr.Checkbox(
                value=True,
                label="Transcribe speech",
                info="Runs Whisper so spoken words and lyrics are searchable. Adds ~0.4s per second of video; "
                "turn off for silent or music-only videos.",
            )
            index_btn = gr.Button("Index video", elem_classes="vq-go")
            gr.HTML(
                f'<div class="vq-muted" style="font-size:12px">Up to {format_timestamp(config.MAX_VIDEO_SECONDS)}. '
                f"Uploads are deleted after {config.UPLOAD_RETENTION_HOURS}h; search history lives only in this tab.</div>"
            )
            status = gr.HTML()
            with gr.Accordion("Transcript", open=False, visible=False) as transcript_box:
                transcript = gr.HTML()
        with gr.Column(scale=7, elem_classes="vq-panel"):
            gr.HTML('<div class="vq-step">② Describe a moment</div>')
            with gr.Row():
                query = gr.Textbox(
                    show_label=False,
                    placeholder="e.g. the Arc de Triomphe at night",
                    interactive=False,
                    scale=5,
                    lines=1,
                )
                search_btn = gr.Button("Search", elem_classes="vq-go", interactive=False, scale=1, min_width=120)
            gr.Examples(EXAMPLE_QUERIES, inputs=[query], label="Try")
            mode = gr.Radio(list(MODES), value="Auto", label="Search using")
            gr.HTML(
                '<div class="vq-muted" style="font-size:12px;line-height:1.6">'
                "<b>Auto</b> uses every modality that can tell moments apart: it skips audio that sounds the same "
                "all the way through (e.g. one music track) and speech when none was found. "
                f"Results are kept at least {config.MIN_RESULT_GAP_SECONDS:g}s apart so each is a different moment.</div>"
            )

    with gr.Column(visible=False) as results_area:
        with gr.Row(equal_height=False):
            with gr.Column(scale=7):
                frames = gr.Gallery(
                    show_label=False,
                    columns=config.RESULTS_SHOWN,
                    preview=True,
                    object_fit="contain",
                    height=520,
                    interactive=False,
                    elem_classes="vq-gallery",
                )
            with gr.Column(scale=5):
                best = gr.HTML()
                ranked = gr.HTML()
        timeline = gr.HTML()
        with gr.Accordion("Score details", open=False):
            gr.Markdown(
                "**Cosine** is the raw similarity between your query and the frame (or its 5s of audio). "
                "Text-image cosines are small even for strong matches (the *modality gap*), so **P(match)** "
                "converts the visual cosine into SigLIP's own calibrated probability: "
                "sigmoid(scale × cosine + bias), with scale and bias learned in training. "
                "Audio has no calibrated probability (CLAP has no learned bias). Click a row to view its frame."
            )
            results = gr.Dataframe(headers=RESULT_HEADERS, interactive=False, wrap=True)
        with gr.Accordion("Search history (this tab)", open=False):
            history = gr.Dataframe(headers=HISTORY_HEADERS, interactive=False, wrap=True)

    index_btn.click(on_index, [video_in, transcribe, session], [session, status, query, search_btn, transcript_box, transcript])
    search_inputs = [query, mode, session]
    search_outputs = [session, results_area, frames, best, timeline, ranked, results, history]
    search_btn.click(on_search, search_inputs, search_outputs)
    query.submit(on_search, search_inputs, search_outputs)
    results.select(on_pick_result, [session], [frames])


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(
        max_file_size=f"{config.MAX_UPLOAD_MB}mb",
        theme=THEME,
        css=STYLES,
        js=FORCE_DARK,
    )
