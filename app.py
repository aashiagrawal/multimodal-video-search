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

from src.indexing.build_indexes import build_indexes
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

MODES = {
    "Auto": None,  # every modality not flagged uninformative at index time
    "Visual only": ("visual",),
    "Audio only": ("audio",),
    "Both (fused)": ("visual", "audio"),
}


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


def on_index(video_path, session, progress=gr.Progress()):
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

    build_indexes(vid, progress=report)

    progress(0.95, desc="Loading indexes...")
    searcher = Searcher(vid, history=session["history"])
    session.update(searcher=searcher, last=None)

    manifest = load_manifest(vid)
    audio_meta = searcher.index_meta.get("audio")
    if audio_meta is None:
        audio_note = "no audio track, so searches are **visual only**"
    elif not audio_meta.get("informative", True):
        audio_note = (
            f"the audio sounds the same throughout (similarity {audio_meta['mean_pairwise_similarity']:.2f}, "
            "e.g. one music track), so **Auto** searches **visual only**"
        )
    else:
        audio_note = "audio varies across the video, so **Auto** searches **visual + audio**"
    status = (
        f"**Indexed** {format_timestamp(manifest['duration'])} of video: "
        f"{searcher.num_frames:,} frames embedded"
        + (f", audio in {len(manifest['segments'])} overlapping {config.WINDOW_SECONDS:g}s windows" if audio_meta else "")
        + f". Audio check: {audio_note}."
    )
    return session, status, gr.update(interactive=True), gr.update(interactive=True)


def on_search(query, mode, session):
    if not session or not session.get("searcher"):
        raise gr.Error("Index a video first.")
    query = (query or "").strip()
    if not query:
        raise gr.Error("Type a query.")
    searcher: Searcher = session["searcher"]
    requested = MODES[mode]
    if requested and not set(requested) & set(searcher.available_modalities):
        raise gr.Error(f"This video has no {'/'.join(requested)} index.")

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
    top = record.results[0]
    lat = record.latency_ms
    scores = ", ".join(f"{m} cosine {s:.3f}" for m, s in top.scores.items())
    if top.match_probability is not None:
        scores += f", **P(match) {format_probability(top.match_probability)}**"
    summary = (
        f"Best match at **{format_timestamp(top.timestamp)}** ({scores}) · searched "
        f"{' + '.join(record.settings['modalities'])} over {searcher.num_frames:,} frames · "
        f"{lat['total']:.0f} ms (encode {sum(v for k, v in lat.items() if k.endswith('_encode')):.0f} ms, "
        f"search {sum(v for k, v in lat.items() if k.endswith('_search')):.2f} ms, "
        f"fusion {lat['fusion']:.2f} ms, spread {lat['spread']:.2f} ms)"
    )
    return (
        session,
        gr.update(value=frames, selected_index=0),
        summary,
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

    gr.Markdown(
        "# Multimodal Video Search\n"
        "Upload a short video, then describe a moment in plain English, like *a dog barking* or "
        "*people dancing in a plaza*. Every frame is embedded with **SigLIP**, and the audio "
        f"with **CLAP** in overlapping {config.WINDOW_SECONDS:g}s windows. Your query is matched "
        "in each space separately, the rankings are merged with reciprocal rank fusion, and "
        f"results are kept at least {config.MIN_RESULT_GAP_SECONDS:g}s apart so each is a different moment.\n\n"
        f"Videos up to {format_timestamp(config.MAX_VIDEO_SECONDS)}. "
        f"Uploads are deleted after {config.UPLOAD_RETENTION_HOURS} hours, and your search "
        "history is only kept for this browser session."
    )

    with gr.Row():
        with gr.Column(scale=1):
            video_in = gr.Video(label="1. Upload a video", sources=["upload"])
            index_btn = gr.Button("Index video", variant="primary")
            status = gr.Markdown()
        with gr.Column(scale=1):
            query = gr.Textbox(
                label="2. Describe a moment",
                placeholder="e.g. pastries in a display case",
                interactive=False,
            )
            with gr.Row():
                mode = gr.Radio(list(MODES), value="Auto", label="Search using", scale=3)
                search_btn = gr.Button("Search", variant="primary", interactive=False, scale=1)
            frames = gr.Gallery(
                label="Matching frames",
                columns=config.RESULTS_SHOWN,
                preview=True,
                object_fit="contain",
                height=480,
                interactive=False,
            )
            summary = gr.Markdown()

    gr.Markdown(
        "### Top matches (click a row to view its frame)\n"
        "**Cosine** is the raw similarity between your query and the frame (or its 5s of audio). "
        "Text-image cosines are small even for strong matches, so **P(match)** converts the visual "
        "cosine into SigLIP's own calibrated probability: sigmoid(scale × cosine + bias), with the "
        "scale and bias learned in training. Audio has no calibrated probability (CLAP has no learned bias)."
    )
    results = gr.Dataframe(headers=RESULT_HEADERS, interactive=False, wrap=True)
    gr.Markdown("### Your searches this session")
    history = gr.Dataframe(headers=HISTORY_HEADERS, interactive=False, wrap=True)

    index_btn.click(on_index, [video_in, session], [session, status, query, search_btn])
    search_inputs = [query, mode, session]
    search_outputs = [session, frames, summary, results, history]
    search_btn.click(on_search, search_inputs, search_outputs)
    query.submit(on_search, search_inputs, search_outputs)
    results.select(on_pick_result, [session], [frames])


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(max_file_size=f"{config.MAX_UPLOAD_MB}mb")
