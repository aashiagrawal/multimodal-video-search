"""Speech-to-text with Whisper (faster-whisper / CTranslate2).

Transcription runs once per video at index time. The output segments (roughly
one sentence each, with start/end times) become the documents of the BM25
transcript index.
"""

from __future__ import annotations

from pathlib import Path

from src import config
from src.retrieval.bm25 import tokenize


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

        vad_filter (config.WHISPER_VAD_FILTER): a voice-activity detector
            (Silero) can drop non-speech audio before Whisper, which stops it
            inventing text over music or silence, but it also drops sung
            lyrics. When off, Whisper's own no-speech check still applies.
        temperature (config.WHISPER_TEMPERATURE): 0 = greedy decoding with
            no random retries, so the same video always gives the same text.
        Segments with avg_logprob below config.WHISPER_MIN_AVG_LOGPROB are
            dropped: Whisper's own uncertainty is the clearest sign of
            invented text (e.g. "Thank you for watching!" over silence).
        Segments whose gzip compression ratio exceeds
            config.WHISPER_MAX_COMPRESSION_RATIO are dropped: highly
            compressible text is a repetition loop ("Beeeee...").
        Segments with no searchable word (only stopwords like "the", "you")
            are dropped: they can never match a BM25 query, and they're the
            typical shape of Whisper hallucinating over noise or tones.
        word_timestamps: segment times are taken from the first and last word.
            Plain segment times stretch across surrounding silence (a 4s
            sentence was reported as 13s), which would attach speech to
            frames where nothing is said.
        """
        segments, info = self.model.transcribe(
            str(media_path),
            vad_filter=config.WHISPER_VAD_FILTER,
            word_timestamps=True,
            temperature=config.WHISPER_TEMPERATURE,
        )
        out, dropped = [], []
        for seg in segments:
            text = seg.text.strip()
            if not tokenize(text):  # empty, or stopwords only
                dropped.append((text, "no searchable words"))
                continue
            if seg.avg_logprob < config.WHISPER_MIN_AVG_LOGPROB:
                dropped.append((text, f"low confidence {seg.avg_logprob:.2f}"))
                continue
            if seg.compression_ratio > config.WHISPER_MAX_COMPRESSION_RATIO:
                dropped.append((text[:60], f"repetition loop (compression {seg.compression_ratio:.1f})"))
                continue
            words = seg.words or []
            start = words[0].start if words else seg.start
            end = words[-1].end if words else seg.end
            out.append({"segment_id": len(out), "start": round(start, 3), "end": round(end, 3), "text": text})
        return {
            "language": info.language,
            "language_probability": round(info.language_probability, 3),
            # Time covered by transcribed speech (without VAD, info's
            # duration_after_vad is just the whole file).
            "speech_seconds": round(sum(s["end"] - s["start"] for s in out), 2),
            "segments": out,
            "dropped": [{"text": t, "reason": r} for t, r in dropped],  # kept for inspection
        }
