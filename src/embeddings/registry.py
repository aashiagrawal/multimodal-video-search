"""Load each model once per process and share it.

Indexing and every search session (one per UI user) reuse the same encoder
objects instead of reloading weights, which takes seconds and ~1 GB each.
"""

from __future__ import annotations

from functools import lru_cache
from threading import Lock

_lock = Lock()


@lru_cache(maxsize=None)
def _load(modality: str):
    if modality == "visual":
        from src.embeddings.visual_encoder import VisualEncoder

        return VisualEncoder()
    if modality == "audio":
        from src.embeddings.audio_encoder import AudioEncoder

        return AudioEncoder()
    if modality == "transcript":
        from src.transcription.transcriber import Transcriber

        return Transcriber()
    raise ValueError(f"Unknown modality: {modality}")


def get_encoder(modality: str):
    """Shared model for 'visual' (SigLIP), 'audio' (CLAP), or 'transcript' (Whisper)."""
    with _lock:  # two UI requests arriving together must not load a model twice
        return _load(modality)
