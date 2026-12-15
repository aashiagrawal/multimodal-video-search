"""Web UI: upload a video, search it in plain English, watch the matching clip.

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
    extract_clip,
    load_manifest,
    probe_video,
    process_video,
)
from src.retrieval.display import (
    HISTORY_HEADERS,
    RESULT_HEADERS,
    format_range,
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
    return {"history": InMemorySearchHistory(), "searcher": None, "source": None, "last": None}


def clip_for(session: dict, start: float, end: float) -> str:
    vid = session["searcher"].video_id
    out = config.processed_dir_for(vid) / "clips" / f"{start:.3f}_{end:.3f}.mp4"
    return str(extract_clip(Path(session["source"]), start, end, out))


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

    progress(0.15, desc="Extracting frames and audio...")
    process_video(stored, video_id=vid)
    progress(0.4, desc="Embedding (first run also loads the models)...")
    build_indexes(vid, progress=lambda msg: progress(0.6, desc=msg))

    progress(0.95, desc="Loading indexes...")
    searcher = Searcher(vid, history=session["history"])
    session.update(searcher=searcher, source=str(stored), last=None)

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
        f"**Indexed** {format_timestamp(manifest['duration'])} of video into "
        f"{len(manifest['segments'])} overlapping {config.WINDOW_SECONDS:g}s windows. "
        f"Audio check: {audio_note}."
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
    top = record.results[0]
    lat = record.latency_ms
    summary = (
        f"Best match **{format_range(top.start, top.end)}** · searched "
        f"{' + '.join(record.settings['modalities'])} · {lat['total']:.0f} ms "
        f"(encode {sum(v for k, v in lat.items() if k.endswith('_encode')):.0f} ms, "
        f"search {sum(v for k, v in lat.items() if k.endswith('_search')):.2f} ms, "
        f"fusion {lat['fusion']:.2f} ms)"
    )
    return (
        session,
        clip_for(session, top.start, top.end),
        summary,
        result_rows(record),
        history_rows(session["history"].list()),
    )


def on_pick_result(session, evt: gr.SelectData):
    record = session and session.get("last")
    if not record:
        raise gr.Error("Run a search first.")
    row = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    r = record.results[row]
    return clip_for(session, r.start, r.end), f"Playing result #{row + 1}: **{format_range(r.start, r.end)}**"


# --- Layout -------------------------------------------------------------------

with gr.Blocks(title="Multimodal Video Search") as demo:
    session = gr.State(None)

    gr.Markdown(
        "# Multimodal Video Search\n"
        "Upload a short video, then describe a moment in plain English, like *a dog barking* or "
        "*people dancing in a plaza*. The video is cut into overlapping "
        f"{config.WINDOW_SECONDS:g}s windows; each window's middle frame is embedded with **SigLIP** "
        "and its audio with **CLAP**. Your query is matched in each space separately, "
        "and the rankings are merged with reciprocal rank fusion.\n\n"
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
            clip = gr.Video(label="Matching clip", autoplay=True, interactive=False)
            summary = gr.Markdown()

    gr.Markdown("### Top matches (click a row to play it)")
    results = gr.Dataframe(headers=RESULT_HEADERS, interactive=False, wrap=True)
    gr.Markdown("### Your searches this session")
    history = gr.Dataframe(headers=HISTORY_HEADERS, interactive=False, wrap=True)

    index_btn.click(on_index, [video_in, session], [session, status, query, search_btn])
    search_inputs = [query, mode, session]
    search_outputs = [session, clip, summary, results, history]
    search_btn.click(on_search, search_inputs, search_outputs)
    query.submit(on_search, search_inputs, search_outputs)
    results.select(on_pick_result, [session], [clip, summary])


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(max_file_size=f"{config.MAX_UPLOAD_MB}mb")
