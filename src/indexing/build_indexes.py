"""Milestone 5: build, save, and load per-video FAISS indexes.

Layout (one folder per video):
    indexes/<video_id>/
        visual.faiss              SigLIP embedding of every frame, ID = frame number
        visual_frame_times.npy    timestamp (seconds) of each frame number
        visual_meta.json          model ID, dimension, vector count, ...
        audio.faiss               CLAP embedding of each window, ID = manifest segment_id
        audio_meta.json           (audio files are absent if the video has no audio)
        transcript.json           Whisper segments (start, end, text): the BM25 documents
        transcript_meta.json      Whisper model, language, segment count

Each FAISS index is an IndexIDMap over IndexFlatIP, so a search returns frame
numbers / segment IDs directly; they resolve to timestamps through
visual_frame_times.npy and the manifest. The transcript is stored as text:
BM25 statistics are rebuilt from it in milliseconds when a video is loaded.

Each modality is checked and rebuilt independently, so adding a modality (or
changing one model) doesn't redo the expensive every-frame visual pass.

Each modality's meta also records whether it is "informative": if every
embedding is nearly identical (e.g. one music track over the whole video),
that modality can't tell moments apart and only adds noise to fusion, so
search leaves it out by default.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

from src import config
from src.embeddings.common import validate_embeddings
from src.preprocessing.video_processor import load_manifest

MODALITIES = ("visual", "audio")  # dense modalities, stored as FAISS indexes
ALL_MODALITIES = (*MODALITIES, "transcript")
_MODEL_ID = {
    "visual": config.SIGLIP_MODEL_ID,
    "audio": config.CLAP_MODEL_ID,
    # Includes the VAD setting: changing it changes the transcript, so saved
    # transcripts made with the other setting are rebuilt.
    "transcript": (
        f"faster-whisper-{config.WHISPER_MODEL}-{config.WHISPER_COMPUTE_TYPE}"
        f"{'-vad' if config.WHISPER_VAD_FILTER else '-novad'}-v4"  # v4: greedy decoding + confidence and repetition filters
    ),
}


def _paths(video_id: str, modality: str) -> tuple[Path, Path]:
    """(data file, meta file) for one modality."""
    d = config.index_dir_for(video_id)
    data = d / ("transcript.json" if modality == "transcript" else f"{modality}.faiss")
    return data, d / f"{modality}_meta.json"


def frame_times_path(video_id: str) -> Path:
    return config.index_dir_for(video_id) / "visual_frame_times.npy"


def _informativeness(embeddings: np.ndarray) -> dict:
    """Mean cosine similarity between different frames/windows of the same video.

    Near 1.0 means everything looks/sounds the same to the model, so its
    ranking for any query is effectively arbitrary.
    """
    n = len(embeddings)
    if n < 2:
        return {"mean_pairwise_similarity": None, "informative": True}
    sims = embeddings @ embeddings.T
    mean = float(sims[~np.eye(n, dtype=bool)].mean())
    return {
        "mean_pairwise_similarity": round(mean, 4),
        "informative": mean <= config.UNINFORMATIVE_SIMILARITY,
    }


def _make_index(embeddings: np.ndarray, ids: np.ndarray):
    import faiss

    index = faiss.IndexIDMap(faiss.IndexFlatIP(embeddings.shape[1]))
    index.add_with_ids(embeddings, ids.astype(np.int64))
    return index


def _verify_against_numpy(index, embeddings: np.ndarray, ids: np.ndarray, modality: str) -> None:
    """Check FAISS returns the same neighbors and scores as a plain matrix multiply.

    Guards against silent errors from the duplicate-OpenMP workaround in config.py.
    """
    k = min(10, len(ids))
    scores, hits = index.search(embeddings, k)
    ref = embeddings @ embeddings.T  # exact similarity of every vector to every other
    ref_topk = -np.sort(-ref, axis=1)[:, :k]

    # 1. FAISS found the true top-k scores.
    if not np.allclose(scores, ref_topk, atol=1e-4):
        raise RuntimeError(f"{modality}: FAISS top-k scores differ from numpy reference")
    # 2. Each returned ID really has the score FAISS reported. With (1), this
    #    proves the neighbors are correct; equal scores (ties) may come in any order.
    pos = {int(seg_id): i for i, seg_id in enumerate(ids)}
    hit_pos = np.vectorize(lambda h: pos[int(h)])(hits)
    if not np.allclose(scores, np.take_along_axis(ref, hit_pos, axis=1), atol=1e-4):
        raise RuntimeError(f"{modality}: FAISS returned IDs whose scores don't match numpy reference")


def _embed_visual(manifest: dict, report: Callable[[str, float | None], None]) -> tuple[np.ndarray, np.ndarray]:
    """Embed every frame. Returns (embeddings, timestamps)."""
    from src.embeddings.registry import get_encoder
    from src.preprocessing.video_processor import FrameReader

    encoder = get_encoder("visual")
    reader = FrameReader(Path(manifest["source_path"]))
    expected = max(1, round(manifest["duration"] * (manifest.get("fps") or 30)))
    chunks, done = [], 0
    for batch in reader:
        chunks.append(encoder.encode_frames(batch))
        done += len(batch)
        report(f"Embedding frames: {done}", min(done / expected, 1.0))
        print(f"[visual] encoded {done} frames", end="\r")
    print()
    if not chunks:
        raise RuntimeError(f"No frames decoded from {manifest['source_path']}")
    return np.concatenate(chunks), np.array(reader.timestamps, dtype=np.float64)


def _embed_audio(manifest: dict, report: Callable[[str, float | None], None]) -> tuple[np.ndarray, np.ndarray]:
    """Embed each window's audio clip. Returns (embeddings, segment IDs)."""
    from src.embeddings.registry import get_encoder

    processed = config.processed_dir_for(manifest["video_id"])
    segs = [s for s in manifest["segments"] if s.get("audio_path")]
    report(f"Embedding {len(segs)} audio clips...", None)
    emb = get_encoder("audio").encode_audio([processed / s["audio_path"] for s in segs])
    return emb, np.array([s["segment_id"] for s in segs])


def _transcribe(manifest: dict, report: Callable[[str, float | None], None]) -> dict:
    from src.embeddings.registry import get_encoder

    report("Transcribing speech (first run downloads Whisper)...", None)
    return get_encoder("transcript").transcribe(manifest["source_path"])


def _expected(modality: str, manifest: dict) -> bool:
    """Whether this video should have an index for the modality at all."""
    if modality == "visual":
        return manifest.get("has_video", True)
    if modality == "audio":
        return any(s.get("audio_path") for s in manifest["segments"])
    return manifest.get("has_audio", False)  # transcript


def _is_current(video_id: str, modality: str, manifest: dict) -> bool:
    """True if the saved index exists and was built by this code version,
    from this manifest's windows, with the currently configured model."""
    data_path, meta_path = _paths(video_id, modality)
    if not (data_path.exists() and meta_path.exists()):
        return False
    meta = json.loads(meta_path.read_text())
    if meta.get("format_version") != config.FORMAT_VERSION or meta.get("model_id") != _MODEL_ID[modality]:
        return False
    if modality == "audio" and (
        meta.get("window_seconds") != manifest["window_seconds"]
        or meta.get("stride_seconds") != manifest["stride_seconds"]
        or meta.get("num_vectors", -1) > len(manifest["segments"])
    ):
        return False
    return True


def _write_meta(video_id: str, modality: str, fields: dict) -> None:
    _, meta_path = _paths(video_id, modality)
    meta = {
        "format_version": config.FORMAT_VERSION,
        "video_id": video_id,
        "modality": modality,
        "model_id": _MODEL_ID[modality],
        **fields,
    }
    meta_path.write_text(json.dumps(meta, indent=2))


def build_indexes(
    video_id: str,
    force: bool = False,
    progress: Callable[[str, float | None], None] | None = None,
    modalities: tuple[str, ...] = ALL_MODALITIES,
) -> dict[str, Path]:
    """Build (or reuse) each requested modality's index for a preprocessed video.

    Each modality is skipped if its saved index is current, unless force.
    progress: optional callback(message, fraction_done or None), used by the UI.
    modalities: which to build (e.g. leave out "transcript" to skip Whisper).
    Returns modality -> data file path for every index that now exists.
    """
    report = progress or (lambda msg, frac: None)
    import faiss

    manifest = load_manifest(video_id)
    config.index_dir_for(video_id).mkdir(parents=True, exist_ok=True)

    available = {}
    for modality in modalities:
        data_path, meta_path = _paths(video_id, modality)
        if not _expected(modality, manifest):
            print(f"[index] '{video_id}' has no {modality} source; skipping")
            continue
        if not force and _is_current(video_id, modality, manifest):
            print(f"[index] {modality} index is current, skipping (use --force to rebuild)")
            available[modality] = data_path
            continue

        if modality == "transcript":
            transcript = _transcribe(manifest, report)
            data_path.write_text(json.dumps(transcript["segments"], indent=2))
            _write_meta(
                video_id,
                modality,
                {
                    "language": transcript["language"],
                    "language_probability": transcript["language_probability"],
                    "speech_seconds": transcript["speech_seconds"],
                    "num_segments": len(transcript["segments"]),
                    "dropped_segments": transcript["dropped"],
                    "temperature": config.WHISPER_TEMPERATURE,
                    "min_avg_logprob": config.WHISPER_MIN_AVG_LOGPROB,
                    "max_compression_ratio": config.WHISPER_MAX_COMPRESSION_RATIO,
                    # No speech found -> nothing for keyword search to match.
                    "informative": bool(transcript["segments"]),
                },
            )
            print(f"[index] transcript: {len(transcript['segments'])} segments ({transcript['language']}) -> {data_path}")
            available[modality] = data_path
            continue

        if modality == "visual":
            emb, times = _embed_visual(manifest, report)
            ids = np.arange(len(emb))
            extra = {"frame_sampling": "every frame"}
        else:
            emb, ids = _embed_audio(manifest, report)
            extra = {"window_seconds": manifest["window_seconds"], "stride_seconds": manifest["stride_seconds"]}
        validate_embeddings(emb, modality)

        report(f"Building {modality} index...", None)
        index = _make_index(emb, ids)
        _verify_against_numpy(index, emb, ids, modality)
        faiss.write_index(index, str(data_path))
        if modality == "visual":
            np.save(frame_times_path(video_id), times)
        _write_meta(
            video_id,
            modality,
            {"dim": int(emb.shape[1]), "num_vectors": int(emb.shape[0]), **extra, **_informativeness(emb)},
        )
        print(f"[index] {modality}: {emb.shape[0]} vectors x {emb.shape[1]} dims -> {data_path}")
        available[modality] = data_path
    return available


def load_transcript(video_id: str):
    """Return (segments, meta) or None if the video wasn't transcribed."""
    data_path, meta_path = _paths(video_id, "transcript")
    if not data_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    if meta["model_id"] != _MODEL_ID["transcript"]:
        raise ValueError(
            f"Transcript for '{video_id}' was made with {meta['model_id']}, "
            f"but config uses {_MODEL_ID['transcript']}. Rebuild with --force."
        )
    return json.loads(data_path.read_text()), meta


def load_index(video_id: str, modality: str):
    """Return (faiss_index, meta) or None if that modality wasn't indexed.

    Refuses an index built with a different model than the current config,
    since its vectors would be in a different embedding space.
    """
    import faiss

    index_path, meta_path = _paths(video_id, modality)
    if not index_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    if meta["model_id"] != _MODEL_ID[modality]:
        raise ValueError(
            f"{modality} index for '{video_id}' was built with {meta['model_id']}, "
            f"but config uses {_MODEL_ID[modality]}. Rebuild with --force."
        )
    return faiss.read_index(str(index_path)), meta
