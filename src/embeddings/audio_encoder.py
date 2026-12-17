"""Milestone 4: CLAP audio/text embeddings."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src import config
from src.embeddings.common import features_to_tensor, to_normalized_numpy

# Short clips need no special case: the window rule makes the final window
# longer than (window - stride), i.e. > 2.5s with 5s windows and a 2.5s stride
# (unless the whole video is shorter), and the CLAP feature extractor
# repeat-pads anything under its 10s input length.


def load_wav(path: str | Path, expected_sr: int = config.AUDIO_SAMPLE_RATE) -> np.ndarray:
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if sr != expected_sr:
        raise ValueError(f"{path}: sample rate {sr}, expected {expected_sr}")
    if audio.ndim > 1:  # defensive: preprocessing already downmixes to mono
        audio = audio.mean(axis=1)
    return audio


class AudioEncoder:
    def __init__(self, model_id: str = config.CLAP_MODEL_ID, device=None):
        import torch
        from transformers import ClapModel, ClapProcessor

        self.torch = torch
        self.device = device or config.get_device()
        self.processor = ClapProcessor.from_pretrained(model_id)
        self.model = ClapModel.from_pretrained(model_id).to(self.device).eval()

    def _audio_inputs(self, waveforms: list[np.ndarray]):
        kwargs = dict(sampling_rate=config.AUDIO_SAMPLE_RATE, return_tensors="pt")
        # The keyword was renamed from `audios` to `audio` across Transformers releases.
        try:
            return self.processor(audio=waveforms, **kwargs)
        except TypeError:
            return self.processor(audios=waveforms, **kwargs)

    def encode_audio(self, wav_paths: list[str | Path], batch_size: int = config.AUDIO_BATCH_SIZE) -> np.ndarray:
        chunks = []
        for i in range(0, len(wav_paths), batch_size):
            waveforms = [load_wav(p) for p in wav_paths[i : i + batch_size]]
            inputs = self._audio_inputs(waveforms).to(self.device)
            with self.torch.inference_mode():
                feats = features_to_tensor(self.model.get_audio_features(**inputs))
            chunks.append(to_normalized_numpy(feats))
            print(f"[audio] encoded {min(i + batch_size, len(wav_paths))}/{len(wav_paths)} clips", end="\r")
        print()
        return np.concatenate(chunks) if chunks else np.zeros((0, self.dim), dtype=np.float32)

    def encode_text(self, texts: list[str]) -> np.ndarray:
        inputs = self.processor(text=texts, padding=True, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            feats = features_to_tensor(self.model.get_text_features(**inputs))
        return to_normalized_numpy(feats)

    @property
    def logit_scale(self) -> float:
        """CLAP's learned temperature for text-to-audio logits (no bias term,
        so unlike SigLIP there's no calibrated match probability)."""
        return float(self.model.logit_scale_t.detach().exp())

    @property
    def dim(self) -> int:
        return int(self.model.config.projection_dim)
