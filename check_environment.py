"""Milestone 1: verify the environment can run the pipeline.

Usage: python check_environment.py
"""

from __future__ import annotations

import importlib
import platform
import shutil
import subprocess
import sys

ok = True


def check(label: str, passed: bool, detail: str = "") -> None:
    global ok
    ok &= passed
    print(f"[{'OK' if passed else 'FAIL'}] {label}" + (f" - {detail}" if detail else ""))


check("Python 3.11", sys.version_info[:2] == (3, 11), platform.python_version())
check(
    "Native arm64 Python",
    platform.machine() == "arm64",
    f"machine={platform.machine()} (x86_64 means Rosetta: no MPS)",
)

for tool in ("ffmpeg", "ffprobe"):
    path = shutil.which(tool)
    version = ""
    if path:
        version = subprocess.run([path, "-version"], capture_output=True, text=True).stdout.split("\n")[0]
    check(tool, path is not None, version or "not on PATH")

for mod in ("torch", "transformers", "faiss", "numpy", "PIL", "soundfile", "sentencepiece"):
    try:
        m = importlib.import_module(mod)
        check(f"import {mod}", True, getattr(m, "__version__", ""))
    except Exception as e:  # noqa: BLE001
        check(f"import {mod}", False, repr(e))

try:
    import torch

    a = torch.randn(256, 256)
    cpu = a @ a
    check("CPU matmul", torch.isfinite(cpu).all().item())

    if torch.backends.mps.is_available():
        m = a.to("mps")
        mps = (m @ m).cpu()
        check("MPS matmul matches CPU", torch.allclose(cpu, mps, atol=1e-3))
    else:
        print("[INFO] MPS not available; pipeline will run on CPU")
except Exception as e:  # noqa: BLE001
    check("torch ops", False, repr(e))

print("\nEnvironment OK" if ok else "\nEnvironment has problems (see FAIL lines)")
sys.exit(0 if ok else 1)
