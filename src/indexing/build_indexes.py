"""Milestone 5: build, save, and load per-video FAISS indexes.

Layout (one folder per video):
    indexes/<video_id>/
        visual.faiss       SigLIP frame embeddings
        visual_meta.json   model ID, dimension, segment count
        audio.faiss        CLAP audio embeddings (absent if the video has no audio)
        audio_meta.json

Each index is an IndexIDMap over IndexFlatIP: vectors are stored under their
manifest segment_id, so a search returns segment IDs directly and they
resolve to timestamps through the manifest. Segments missing a frame or
audio clip are simply not added to that modality's index.

Each modality's meta also records whether it is "informative": if every
window's embedding is nearly identical (e.g. one music track over the whole
video), that modality can't tell segments apart and only adds noise to fusion,
so search leaves it out by default.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Callable

import numpy as np

from src import config
from src.embeddings.common import validate_embeddings
from src.preprocessing.video_processor import load_manifest

MODALITIES = ("visual", "audio")
_ASSET_KEY = {"visual": "frame_path", "audio": "audio_path"}
_MODEL_ID = {"visual": config.SIGLIP_MODEL_ID, "audio": config.CLAP_MODEL_ID}


def _paths(video_id: str, modality: str) -> tuple[Path, Path]:
    d = config.index_dir_for(video_id)
    return d / f"{modality}.faiss", d / f"{modality}_meta.json"


def _informativeness(embeddings: np.ndarray) -> dict:
    """Mean cosine similarity between different windows of the same video.

    Near 1.0 means every window looks/sounds the same to the model, so its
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


def _encode(modality: str, asset_paths: list[Path]) -> np.ndarray:
    from src.embeddings.registry import get_encoder

    encoder = get_encoder(modality)
    if modality == "visual":
        return encoder.encode_images(asset_paths)
    return encoder.encode_audio(asset_paths)


def _indexes_current(video_id: str, manifest: dict) -> bool:
    """True if saved indexes exist and were built from this manifest's windows
    with the currently configured models (otherwise they must be rebuilt)."""
    metas = [p for _, p in (_paths(video_id, m) for m in MODALITIES) if p.exists()]
    if not metas:
        return False
    for path in metas:
        meta = json.loads(path.read_text())
        if (
            meta.get("window_seconds") != manifest["window_seconds"]
            or meta.get("stride_seconds") != manifest["stride_seconds"]
            or meta.get("num_vectors", -1) > len(manifest["segments"])
            or meta.get("model_id") != _MODEL_ID[meta["modality"]]
        ):
            return False
    return True


def build_indexes(
    video_id: str,
    force: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Path]:
    """Embed a preprocessed video's segments and save one index per modality.

    progress: optional callback receiving status messages (used by the UI).
    """
    report = progress or (lambda msg: None)
    import faiss

    manifest = load_manifest(video_id)
    processed = config.processed_dir_for(video_id)
    out_dir = config.index_dir_for(video_id)

    if out_dir.exists() and not force and _indexes_current(video_id, manifest):
        print(f"[index] Indexes already exist, skipping: {out_dir} (use --force to rebuild)")
        return {m: _paths(video_id, m)[0] for m in MODALITIES if _paths(video_id, m)[0].exists()}
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    built = {}
    for modality in MODALITIES:
        key = _ASSET_KEY[modality]
        segs = [s for s in manifest["segments"] if s.get(key)]
        if not segs:
            print(f"[index] No {modality} assets for '{video_id}'; skipping {modality} index")
            continue

        report(f"Embedding {len(segs)} {'frames' if modality == 'visual' else 'audio clips'}...")
        emb = _encode(modality, [processed / s[key] for s in segs])
        validate_embeddings(emb, modality)
        ids = np.array([s["segment_id"] for s in segs])

        index = _make_index(emb, ids)
        _verify_against_numpy(index, emb, ids, modality)
        index_path, meta_path = _paths(video_id, modality)
        faiss.write_index(index, str(index_path))
        meta_path.write_text(
            json.dumps(
                {
                    "video_id": video_id,
                    "modality": modality,
                    "model_id": _MODEL_ID[modality],
                    "dim": int(emb.shape[1]),
                    "num_vectors": int(emb.shape[0]),
                    "window_seconds": manifest["window_seconds"],
                    "stride_seconds": manifest["stride_seconds"],
                    **_informativeness(emb),
                },
                indent=2,
            )
        )
        print(f"[index] {modality}: {emb.shape[0]} vectors x {emb.shape[1]} dims -> {index_path}")
        built[modality] = index_path
    return built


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
