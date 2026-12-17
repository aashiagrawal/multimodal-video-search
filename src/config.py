"""Project-wide paths, defaults, and device selection."""

from __future__ import annotations

import os
from pathlib import Path

# Let unsupported MPS ops fall back to CPU instead of crashing. Must be set
# before torch is imported anywhere.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# PyTorch and faiss-cpu each bundle their own libomp.dylib; loading both in one
# process makes OpenMP abort. Allowing the duplicate is the standard workaround.
# Because OpenMP calls it unsafe, build_indexes verifies every index against a
# numpy reference search (see _verify_against_numpy).
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
VIDEOS_DIR = DATA_DIR / "videos"
PROCESSED_DIR = DATA_DIR / "processed"
UPLOADS_DIR = DATA_DIR / "uploads"  # videos uploaded through the web UI
INDEXES_DIR = PROJECT_ROOT / "indexes"

# Web UI limits (the public demo runs on a shared CPU server)
UPLOAD_ID_PREFIX = "up"  # only videos with this ID prefix are auto-deleted
# Every frame is embedded (~14 frames/s on an M2 GPU, slower on a CPU server),
# so indexing time grows with length x frame rate.
MAX_VIDEO_SECONDS = 60
MAX_UPLOAD_MB = 200
UPLOAD_RETENTION_HOURS = 24
RESULTS_SHOWN = 5

# Bump when the processed/index layout changes, so old caches get rebuilt.
FORMAT_VERSION = 2

# Visual: every decoded frame is embedded, resized to SigLIP's input size.
# Audio: overlapping windows, since CLAP needs seconds of sound per embedding.
# 50% overlap keeps sounds that cross a window boundary whole in one window.
VISUAL_INPUT_SIZE = 224
WINDOW_SECONDS = 5.0
STRIDE_SECONDS = 2.5
AUDIO_SAMPLE_RATE = 48_000  # CLAP expects 48 kHz

# Models
SIGLIP_MODEL_ID = "google/siglip-base-patch16-224"
CLAP_MODEL_ID = "laion/clap-htsat-unfused"
# Speech: Whisper via faster-whisper (CTranslate2), int8 on CPU. CPU keeps
# results identical on the Mac and on a CPU-only server.
WHISPER_MODEL = "small"
WHISPER_COMPUTE_TYPE = "int8"
# Silero voice-activity filter before Whisper. Off: it's trained on talking
# and rejected sung lyrics over music (kept 2.7s of a 38.8s song). Whisper's
# own no-speech check (no_speech_prob > 0.6 and avg_logprob < -1) still
# drops segments it thinks are silence or noise.
WHISPER_VAD_FILTER = False
# Greedy, deterministic decoding: no retries at higher temperature, which
# added randomness (hallucinated text changed between runs of the same video).
WHISPER_TEMPERATURE = 0.0
# Drop segments Whisper is unsure of (mean token log-probability). Calibrated
# on two videos only: hallucinations over tones/noise/silence scored -1.37 and
# -0.91; real lyrics and speech -0.27 to -0.32. Revisit with more videos.
WHISPER_MIN_AVG_LOGPROB = -0.7
# Drop repetition loops ("Beeeeee..."): text whose gzip compression ratio is
# above this. 2.4 is OpenAI Whisper's standard threshold; normally it triggers
# a random retry, which temperature 0 disables, so it's applied as a filter.
WHISPER_MAX_COMPRESSION_RATIO = 2.4

# Inference
VISUAL_BATCH_SIZE = 32
AUDIO_BATCH_SIZE = 4

# Retrieval
# A modality whose windows' embeddings have mean pairwise cosine similarity
# above this is treated as uninformative and left out of default searches.
# Calibrated on two videos only: music-backed real_clip audio = 0.95,
# synthetic (beep/noise/silence) audio = 0.54. Revisit with more videos.
UNINFORMATIVE_SIMILARITY = 0.90
# BM25 over transcript segments; standard Okapi parameters.
# k1: how quickly repeated terms stop adding score. b: how much long
# segments are penalized.
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60
DEFAULT_TOP_K = 10
# Neighboring frames are ~98% identical, so the raw top results are usually
# one shot repeated. Results closer than this to a better one are dropped.
MIN_RESULT_GAP_SECONDS = 2.0


def get_device(prefer: str | None = None):
    """Return a torch.device: MPS if available, otherwise CPU.

    `prefer` (or the VQ_DEVICE env var) can force "cpu" or "mps".
    """
    import torch

    choice = (prefer or os.environ.get("VQ_DEVICE") or "").lower()
    if choice == "cpu":
        return torch.device("cpu")
    if torch.backends.mps.is_available() and choice in ("", "mps"):
        return torch.device("mps")
    return torch.device("cpu")


def processed_dir_for(video_id: str) -> Path:
    return PROCESSED_DIR / video_id


def index_dir_for(video_id: str) -> Path:
    return INDEXES_DIR / video_id
