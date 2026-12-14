"""Milestone 3: SigLIP image/text embeddings."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src import config
from src.embeddings.common import features_to_tensor, to_normalized_numpy


class VisualEncoder:
    def __init__(self, model_id: str = config.SIGLIP_MODEL_ID, device=None):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.device = device or config.get_device()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device).eval()

    def encode_images(self, image_paths: list[str | Path], batch_size: int = config.VISUAL_BATCH_SIZE) -> np.ndarray:
        from PIL import Image

        chunks = []
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i : i + batch_size]
            images = []
            for p in batch_paths:
                with Image.open(p) as im:
                    images.append(im.convert("RGB"))
            inputs = self.processor(images=images, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                feats = features_to_tensor(self.model.get_image_features(**inputs))
            chunks.append(to_normalized_numpy(feats))
            print(f"[visual] encoded {min(i + batch_size, len(image_paths))}/{len(image_paths)} frames", end="\r")
        print()
        return np.concatenate(chunks) if chunks else np.zeros((0, self.dim), dtype=np.float32)

    def encode_text(self, texts: list[str]) -> np.ndarray:
        # SigLIP was trained with text padded to max_length (64); other
        # padding strategies noticeably degrade its text embeddings.
        inputs = self.processor(text=texts, padding="max_length", return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            feats = features_to_tensor(self.model.get_text_features(**inputs))
        return to_normalized_numpy(feats)

    @property
    def dim(self) -> int:
        return int(self.model.config.vision_config.hidden_size)
