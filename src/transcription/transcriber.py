"""Speech-to-text with Whisper (faster-whisper / CTranslate2).

Transcription runs once per video at index time. The output segments (roughly
one sentence each, with start/end times) become the documents of the BM25
transcript index.
"""

from __future__ import annotations

from pathlib import Path

from src import config


class Transcriber:
    def __init__(self, model_size: str = config.WHISPER_MODEL, compute_type: str = config.WHISPER_COMPUTE_TYPE):
        from faster_whisper import WhisperModel

        self.model_size = model_size
        self.compute_type = compute_type
        self.model = WhisperModel(model_size, device="cpu", compute_type=compute_type)

    def transcribe(self, media_path: str | Path) -> dict:
        """Transcribe a video or audio file.

        Returns {"language", "language_probability", "speech_seconds",
        "segments": [{"segment_id", "start", "end", "text"}]}.

        vad_filter: a voice-activity detector drops non-speech audio first;
            Whisper tends to invent text for music or silence otherwise.
        word_timestamps: segment times are taken from the first and last word.
            Plain segment times stretch across surrounding silence (a 4s
            sentence was reported as 13s), which would attach speech to
            frames where nothing is said.
        """
        segments, info = self.model.transcribe(str(media_path), vad_filter=True, word_timestamps=True)
        out = []
        for seg in segments:
            text = seg.text.strip()
            if not text:
                continue
            words = seg.words or []
            start = words[0].start if words else seg.start
            end = words[-1].end if words else seg.end
            out.append({"segment_id": len(out), "start": round(start, 3), "end": round(end, 3), "text": text})
        return {
            "language": info.language,
            "language_probability": round(info.language_probability, 3),
            "speech_seconds": round(info.duration_after_vad, 2),
            "segments": out,
        }
