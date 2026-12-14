"""Helpers shared by the visual and audio encoders."""

from __future__ import annotations

import numpy as np


def features_to_tensor(out):
    """`get_*_features` returns a tensor in older Transformers releases and a
    ModelOutput (with `pooler_output`) in newer ones. Accept either."""
    import torch

    if isinstance(out, torch.Tensor):
        return out
    pooled = getattr(out, "pooler_output", None)
    if pooled is not None:
        return pooled
    raise TypeError(f"Unexpected feature output type: {type(out)!r}")


def to_normalized_numpy(t) -> np.ndarray:
    """L2-normalize rows and return float32 numpy (FAISS expects float32)."""
    import torch

    t = torch.nn.functional.normalize(t.float(), dim=-1)
    return t.detach().cpu().numpy().astype(np.float32)


def validate_embeddings(emb: np.ndarray, name: str) -> None:
    if emb.ndim != 2:
        raise ValueError(f"{name}: expected 2-D embeddings, got shape {emb.shape}")
    if not np.isfinite(emb).all():
        raise ValueError(f"{name}: embeddings contain NaN/Inf")
    norms = np.linalg.norm(emb, axis=1)
    if len(norms) and not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError(f"{name}: embeddings not unit-normalized (norms {norms.min():.4f}..{norms.max():.4f})")
