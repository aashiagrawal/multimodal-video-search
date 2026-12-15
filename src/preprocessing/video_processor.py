"""Milestone 2: video preprocessing with FFmpeg.

Audio: the video is split into overlapping windows, each saved as a mono
48 kHz WAV clip (CLAP needs seconds of sound per embedding).
Visual: every frame is decoded and streamed straight to the encoder by
FrameReader; frames aren't written to disk. Result frames are re-extracted
at full resolution on demand (extract_frame).

Output layout:
    data/processed/<video_id>/
        manifest.json
        audio/seg_00000.wav
        result_frames/        full-size frames shown as search results (cache)
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from src import config


@dataclass
class Segment:
    segment_id: int
    video_id: str
    start: float
    end: float
    midpoint: float
    audio_path: str | None  # relative to the manifest's directory


def _require_tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise RuntimeError(f"{name} not found on PATH. Install FFmpeg (e.g. `brew install ffmpeg`).")
    return path


def make_video_id(video_path: Path) -> str:
    """Filesystem-safe ID derived from the file name."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", video_path.stem).strip("_") or "video"


def content_video_id(video_path: Path, prefix: str = "vid") -> str:
    """ID from a hash of the file's bytes: unique per video regardless of its
    file name, and the same video uploaded twice maps to the same (cached) ID."""
    h = hashlib.sha256()
    with open(video_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return f"{prefix}_{h.hexdigest()[:16]}"


def probe_video(video_path: Path) -> dict:
    """Return duration (seconds), video frame rate, and whether video/audio streams exist."""
    ffprobe = _require_tool("ffprobe")
    out = subprocess.run(
        [ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(video_path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    info = json.loads(out)
    streams = info.get("streams", [])
    duration = info.get("format", {}).get("duration")
    if duration is None:  # some containers only report per-stream durations
        durations = [float(s["duration"]) for s in streams if s.get("duration")]
        duration = max(durations) if durations else None
    if duration is None:
        raise RuntimeError(f"Could not determine duration of {video_path}")
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    fps = None
    if video and video.get("avg_frame_rate", "0/0") != "0/0":
        num, den = video["avg_frame_rate"].split("/")
        fps = float(num) / float(den) if float(den) else None
    return {
        "duration": float(duration),
        "fps": fps,
        "has_video": video is not None,
        "has_audio": any(s.get("codec_type") == "audio" for s in streams),
    }


def compute_windows(
    duration: float,
    window: float = config.WINDOW_SECONDS,
    stride: float = config.STRIDE_SECONDS,
) -> list[tuple[float, float]]:
    """Overlapping (start, end) windows covering the video.

    Stops once a window reaches the end of the video; the last window is
    clipped to the actual duration. A video shorter than one window yields a
    single window covering the whole thing.
    """
    if duration <= 0:
        return []
    windows = []
    start = 0.0
    while True:
        end = min(start + window, duration)
        windows.append((round(start, 3), round(end, 3)))
        if end >= duration:
            break
        start += stride
    return windows


def _run_ffmpeg(args: list[str]) -> bool:
    ffmpeg = _require_tool("ffmpeg")
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", *args],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def extract_frame(video_path: Path, timestamp: float, out_path: Path) -> Path:
    """Save the full-resolution frame shown at `timestamp` as a JPEG (cached)."""
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.jpg")
    # -ss before -i: fast keyframe seek, then decode forward to the exact time.
    # Seek 1 ms early so rounding in the printed time can't skip this frame.
    seek = max(0.0, timestamp - 0.001)
    ok = _run_ffmpeg(["-ss", f"{seek:.3f}", "-i", str(video_path), "-frames:v", "1", "-q:v", "2", str(tmp)])
    if not ok or not tmp.exists() or tmp.stat().st_size == 0:
        raise RuntimeError(f"Could not extract frame at {timestamp}s from {video_path}")
    tmp.replace(out_path)  # atomic: a half-written image is never served
    return out_path


class FrameReader:
    """Decode every frame of a video as size x size RGB arrays, in batches.

    Iterating yields uint8 arrays of shape (batch, size, size, 3). Frames are
    piped from FFmpeg rather than saved, so memory holds one batch at a time.
    After iteration, `timestamps` holds each frame's presentation time in
    seconds, read from FFmpeg's showinfo filter: phone videos often have a
    variable frame rate, where frame_index / fps would drift.
    """

    def __init__(self, video_path: Path, size: int = config.VISUAL_INPUT_SIZE, batch_size: int = config.VISUAL_BATCH_SIZE):
        self.video_path = Path(video_path)
        self.size = size
        self.batch_size = batch_size
        self.timestamps: list[float] = []

    def __iter__(self) -> Iterator[np.ndarray]:
        ffmpeg = _require_tool("ffmpeg")
        frame_bytes = self.size * self.size * 3
        count = 0
        # showinfo logs one line per frame to stderr; a temp file (not a pipe)
        # avoids a deadlock when that log outgrows the OS pipe buffer.
        with tempfile.TemporaryFile(mode="w+") as log:
            proc = subprocess.Popen(
                [
                    ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "info",
                    "-i", str(self.video_path),
                    "-an",
                    # Squash to a square like SigLIP's own preprocessing (no crop).
                    "-vf", f"scale={self.size}:{self.size}:flags=bicubic,showinfo",
                    "-fps_mode", "passthrough",  # never duplicate or drop frames
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
                ],
                stdout=subprocess.PIPE,
                stderr=log,
            )
            finished = False
            try:
                while buf := proc.stdout.read(frame_bytes * self.batch_size):
                    n = len(buf) // frame_bytes
                    count += n
                    yield np.frombuffer(buf[: n * frame_bytes], np.uint8).reshape(n, self.size, self.size, 3)
                finished = True
            finally:
                if not finished:  # caller stopped early or an error was raised
                    proc.kill()
                proc.stdout.close()
                returncode = proc.wait()
            log.seek(0)
            text = log.read()
        if returncode != 0:
            raise RuntimeError(f"FFmpeg failed decoding {self.video_path}: {text[-500:]}")
        times = [float(t) for t in re.findall(r"pts_time:\s*(-?[\d.]+)", text)]
        if len(times) != count:
            raise RuntimeError(f"Decoded {count} frames but FFmpeg reported {len(times)} timestamps")
        self.timestamps = [round(max(t, 0.0), 4) for t in times]


def extract_audio(video_path: Path, start: float, end: float, out_path: Path) -> bool:
    ok = _run_ffmpeg(
        [
            "-ss", f"{start:.3f}",
            "-t", f"{end - start:.3f}",
            "-i", str(video_path),
            "-vn",
            "-ac", "1",
            "-ar", str(config.AUDIO_SAMPLE_RATE),
            "-c:a", "pcm_s16le",
            str(out_path),
        ]
    )
    # A bare WAV header is 44 bytes; require at least some samples.
    return ok and out_path.exists() and out_path.stat().st_size > 44


def process_video(video_path: str | Path, video_id: str | None = None, force: bool = False) -> Path:
    """Segment a video and return the path to its manifest.json."""
    video_path = Path(video_path).resolve()
    if not video_path.exists():
        raise FileNotFoundError(video_path)
    video_id = video_id or make_video_id(video_path)
    out_dir = config.processed_dir_for(video_id)
    manifest_path = out_dir / "manifest.json"

    if manifest_path.exists() and not force:
        existing = json.loads(manifest_path.read_text())
        old = (existing.get("format_version"), existing.get("window_seconds"), existing.get("stride_seconds"))
        new = (config.FORMAT_VERSION, config.WINDOW_SECONDS, config.STRIDE_SECONDS)
        if old == new:
            print(f"[preprocess] Manifest already exists, skipping: {manifest_path} (use --force to redo)")
            return manifest_path
        print(f"[preprocess] Settings changed (format/window/stride {old} -> {new}); redoing")
    if out_dir.exists():
        shutil.rmtree(out_dir)

    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True)

    info = probe_video(video_path)
    windows = compute_windows(info["duration"])
    print(
        f"[preprocess] {video_path.name}: {info['duration']:.2f}s, "
        f"audio={'yes' if info['has_audio'] else 'no'}, {len(windows)} windows"
    )

    segments: list[Segment] = []
    for i, (start, end) in enumerate(windows):
        midpoint = round((start + end) / 2, 3)
        audio_rel = None
        if info["has_audio"]:
            audio_file = audio_dir / f"seg_{i:05d}.wav"
            if extract_audio(video_path, start, end, audio_file):
                audio_rel = str(audio_file.relative_to(out_dir))
            else:
                print(f"[preprocess] warning: no audio for segment {i} ({start}-{end}s)")

        segments.append(Segment(i, video_id, start, end, midpoint, audio_rel))

    manifest = {
        "format_version": config.FORMAT_VERSION,
        "video_id": video_id,
        "source_path": str(video_path),
        "duration": info["duration"],
        "has_video": info["has_video"],
        "fps": info["fps"],
        "has_audio": info["has_audio"],
        "window_seconds": config.WINDOW_SECONDS,
        "stride_seconds": config.STRIDE_SECONDS,
        "audio_sample_rate": config.AUDIO_SAMPLE_RATE,
        "segments": [asdict(s) for s in segments],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"[preprocess] Wrote {manifest_path}")
    return manifest_path


def load_manifest(video_id: str) -> dict:
    path = config.processed_dir_for(video_id) / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"No manifest for '{video_id}'. Run indexing first. ({path})")
    return json.loads(path.read_text())
