"""Milestone 2: split a video into overlapping windows and extract a midpoint
frame plus a mono 48 kHz WAV clip for each window.

Output layout:
    data/processed/<video_id>/
        manifest.json
        frames/seg_00000.jpg
        audio/seg_00000.wav
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from src import config


@dataclass
class Segment:
    segment_id: int
    video_id: str
    start: float
    end: float
    midpoint: float
    frame_path: str | None  # relative to the manifest's directory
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


def extract_clip(video_path: Path, start: float, end: float, out_path: Path) -> Path:
    """Cut [start, end) into a browser-playable MP4 (H.264 + AAC).

    Re-encodes rather than stream-copying: copying can only cut on keyframes
    (so the clip would start early), and many phone/TikTok videos are HEVC,
    which Chrome and Firefox can't play.
    """
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.mp4")
    ok = _run_ffmpeg(
        [
            "-ss", f"{start:.3f}",
            "-to", f"{end:.3f}",
            "-i", str(video_path),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart",  # metadata up front so playback starts before full download
            str(tmp),
        ]
    )
    if not ok or not tmp.exists():
        raise RuntimeError(f"Could not cut clip {start}-{end}s from {video_path}")
    tmp.replace(out_path)  # atomic: a half-written clip is never served
    return out_path


def probe_video(video_path: Path) -> dict:
    """Return duration (seconds) and whether video/audio streams exist."""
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
    return {
        "duration": float(duration),
        "has_video": any(s.get("codec_type") == "video" for s in streams),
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


def extract_frame(video_path: Path, timestamp: float, out_path: Path) -> bool:
    # -ss before -i: fast keyframe seek, then decode forward to the exact time.
    ok = _run_ffmpeg(["-ss", f"{timestamp:.3f}", "-i", str(video_path), "-frames:v", "1", "-q:v", "2", str(out_path)])
    return ok and out_path.exists() and out_path.stat().st_size > 0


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
        if (existing.get("window_seconds"), existing.get("stride_seconds")) == (
            config.WINDOW_SECONDS,
            config.STRIDE_SECONDS,
        ):
            print(f"[preprocess] Manifest already exists, skipping: {manifest_path} (use --force to redo)")
            return manifest_path
        print(
            f"[preprocess] Window settings changed ({existing.get('window_seconds')}s/"
            f"{existing.get('stride_seconds')}s -> {config.WINDOW_SECONDS}s/{config.STRIDE_SECONDS}s); redoing"
        )
    if out_dir.exists():
        shutil.rmtree(out_dir)

    frames_dir, audio_dir = out_dir / "frames", out_dir / "audio"
    frames_dir.mkdir(parents=True)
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
        frame_rel = audio_rel = None

        if info["has_video"]:
            frame_file = frames_dir / f"seg_{i:05d}.jpg"
            if extract_frame(video_path, midpoint, frame_file):
                frame_rel = str(frame_file.relative_to(out_dir))
            else:
                print(f"[preprocess] warning: no frame for segment {i} at {midpoint}s")

        if info["has_audio"]:
            audio_file = audio_dir / f"seg_{i:05d}.wav"
            if extract_audio(video_path, start, end, audio_file):
                audio_rel = str(audio_file.relative_to(out_dir))
            else:
                print(f"[preprocess] warning: no audio for segment {i} ({start}-{end}s)")

        segments.append(Segment(i, video_id, start, end, midpoint, frame_rel, audio_rel))

    manifest = {
        "video_id": video_id,
        "source_path": str(video_path),
        "duration": info["duration"],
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
