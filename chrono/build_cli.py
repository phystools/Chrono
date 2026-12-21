"""One-command cross-platform native GPU runtime builder (`chrono-build`).

Automatically detects the host OS and available GPU compiler toolchain
(NVIDIA `nvcc`, AMD ROCm `clang++`/`hipcc`, or macOS Apple Silicon `xcrun metal`)
and compiles Chrono's native physics & PPO runtime in one step.

Usage:
  chrono-build                 # Auto-detect CUDA / ROCm / Metal
  chrono-build --backend cuda
  chrono-build --backend rocm
  chrono-build --backend metal
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

NATIVE_DIR = Path(__file__).resolve().parent / "native"


def detect_build_backend() -> str:
    if sys.platform == "darwin":
        return "metal"
    if shutil.which("nvcc"):
        return "cuda"
    if sys.platform == "win32":
        return "rocm"
    if shutil.which("hipcc") or Path("/opt/rocm/bin/hipcc").exists() or Path("/opt/rocm/llvm/bin/clang++").exists():
        return "rocm"
    return "cuda"


def build_native(backend: str = "auto", *, fast: bool = False) -> int:
    target = detect_build_backend() if backend == "auto" else backend.lower()
    if target == "metal":
        script = NATIVE_DIR / "build_metal.sh"
        cmd = ["bash", str(script)]
    elif target == "cuda":
        script = NATIVE_DIR / "build_cuda.sh"
        cmd = ["bash", str(script)]
    elif target in ("rocm", "hip"):
        if sys.platform == "win32":
            script = NATIVE_DIR / "build_rocm.ps1"
            cmd = ["powershell", "-ExecutionPolicy", "Bypass", "-File", str(script)]
        else:
            script = NATIVE_DIR / "build_rocm.sh"
            cmd = ["bash", str(script)]
    else:
        raise ValueError(f"Unsupported backend: {backend!r} (expected auto, cuda, rocm, metal)")

    env = dict(os.environ)
    if fast:
        env["CHRONO_FAST_BUILD"] = "1"
    print(f"[chrono-build] Building Chrono native runtime for backend={target} (fast={fast}, {script.name})...")
    proc = subprocess.run(cmd, cwd=str(NATIVE_DIR.parents[1]), env=env)
    return int(proc.returncode)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Chrono native GPU physics & PPO libraries.")
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "rocm", "metal"])
    ap.add_argument("--fast", action="store_true", help="Skip redundant standalone PTX outputs for fastest Colab/dev builds")
    args = ap.parse_args(argv)
    return build_native(args.backend, fast=args.fast)


if __name__ == "__main__":
    raise SystemExit(main())
