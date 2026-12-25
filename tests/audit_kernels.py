#!/usr/bin/env python3
"""Static Cross-Backend Kernel ABI, Line-Ending, Metal-Safety & Hygiene Auditor.

Runs on CPU-only CI (Linux/macOS/Windows) in <1s with zero GPU requirement:
  1. Verifies exact CUDA/ROCm <-> Apple Metal kernel symbol parity (87/87).
  2. Verifies every Metal kernel has a registered ABI signature in `metal_backend.mm`.
  3. Verifies zero C++ lambdas and zero `double` types in `.metal` sources.
  4. Verifies pure LF (`\\n`) line endings across all native/shell sources.
  5. Verifies zero private paths or task-specific leaks inside the public simulator repo.
"""

from __future__ import annotations

import os
import pathlib
import re
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "chrono" / "native"
METAL_DIR = NATIVE_DIR / "metal"


def extract_gpu_kernels() -> set[str]:
    names: set[str] = set()
    for fname in ("gpu_physics.gpu", "chrono_rng_utils.gpu", "ppo_kernels.gpu", "gpu_soft_cloth.gpu", "gpu_render.gpu", "gpu_ml_ops.gpu", "gpu_vm.gpu", "gpu_blas.gpu"):
        txt = (NATIVE_DIR / fname).read_text(encoding="utf-8")
        for m in re.finditer(r"GPU_GLOBAL(?:\s+[A-Z0-9_]+(?:\([^)]*\))?)?\s+void\s+([A-Za-z0-9_]+)\s*\(", txt):
            names.add(m.group(1))
    return names


def extract_metal_kernels() -> set[str]:
    names: set[str] = set()
    for fname in ("gpu_physics.metal", "chrono_rng_utils.metal", "ppo_kernels.metal", "gpu_soft_cloth.metal", "gpu_render.metal", "gpu_ml_ops.metal", "gpu_vm.metal", "gpu_blas.metal"):
        txt = (METAL_DIR / fname).read_text(encoding="utf-8")
        for m in re.finditer(r"\bkernel\s+void\s+([A-Za-z0-9_]+)\s*\(", txt):
            names.add(m.group(1))
    return names


def extract_metal_abi_specs() -> set[str]:
    txt = (NATIVE_DIR / "metal_backend.mm").read_text(encoding="utf-8")
    return set(re.findall(r'\{\s*"([A-Za-z0-9_]+)"\s*,\s*"[PQUB]+"\s*\}', txt))


def main() -> int:
    errors: list[str] = []

    gpu_k = extract_gpu_kernels()
    mtl_k = extract_metal_kernels()
    abi_k = extract_metal_abi_specs()

    print(f"[AUDIT] CUDA/ROCm kernels : {len(gpu_k)}")
    print(f"[AUDIT] Metal kernels     : {len(mtl_k)}")
    print(f"[AUDIT] Metal ABI specs   : {len(abi_k)}")

    if len(gpu_k) < 136:
        errors.append(f"Expected >= 136 generic kernels, found {len(gpu_k)}")
    if gpu_k != mtl_k:
        missing_mtl = sorted(gpu_k - mtl_k)
        extra_mtl = sorted(mtl_k - gpu_k)
        errors.append(f"GPU/Metal kernel mismatch! missing_in_metal={missing_mtl}, extra_in_metal={extra_mtl}")
    missing_abi = sorted(mtl_k - abi_k)
    if missing_abi:
        errors.append(f"Metal kernels missing from metal_backend.mm lookup_kernel_arg_spec: {missing_abi}")

    # Mandatory explicit GPU_LAUNCH_BOUNDS check (prevents AMDGPU LLVM default-1024 128-VGPR false spills!)
    unbounded: list[str] = []
    for fname in ("gpu_physics.gpu", "chrono_rng_utils.gpu", "ppo_kernels.gpu", "gpu_soft_cloth.gpu", "gpu_render.gpu", "gpu_ml_ops.gpu", "gpu_vm.gpu", "gpu_blas.gpu"):
        txt = (NATIVE_DIR / fname).read_text(encoding="utf-8")
        for m in re.finditer(r"GPU_GLOBAL\s+void\s+([A-Za-z0-9_]+)\s*\(", txt):
            unbounded.append(f"{fname}:{m.group(1)}")
    if unbounded:
        errors.append(f"GPU kernels missing explicit GPU_LAUNCH_BOUNDS: {unbounded}")

    # 2. Metal safety: zero C++ lambdas & zero `double` types in .metal shaders
    for p in sorted(METAL_DIR.glob("*.metal")) + sorted(METAL_DIR.glob("*.h")):
        txt = p.read_text(encoding="utf-8")
        # strip // comments
        no_cmt = re.sub(r"//.*", "", txt)
        if re.search(r"\[[&=a-zA-Z0-9_,\s]*\]\s*\([^)]*\)\s*(->\s*[^{]+)?\{", no_cmt):
            errors.append(f"C++ lambda syntax detected in {p.relative_to(REPO_ROOT)}")
        if re.search(r"\bdouble\b", no_cmt):
            errors.append(f"Unsupported 'double' keyword detected in {p.relative_to(REPO_ROOT)}")

    # 3. Pure LF line endings on native & shell files
    lf_exts = {".gpu", ".h", ".hpp", ".cpp", ".mm", ".metal", ".sh"}
    crlf_files: list[str] = []
    for p in sorted(NATIVE_DIR.rglob("*")):
        if p.is_file() and p.suffix in lf_exts:
            if b"\r\n" in p.read_bytes():
                crlf_files.append(str(p.relative_to(REPO_ROOT)))
    if crlf_files:
        errors.append(f"CRLF line endings found in native/shell files: {crlf_files}")

    # 4. Public simulator hygiene: zero private paths or stale module names inside the repo
    forbidden = [
        "C:\\Users\\",
        "/Users/",
        "hip_eval.gpu_sim",
        "ChronoPhysicsClient",
        "data_sample",
    ]
    skip_dirs = {".git", "__pycache__", ".pytest_cache", "node_modules", ".astro", "dist", ".lake"}
    skip_exts = {".pyc", ".pyo", ".png", ".jpg", ".svg", ".mp4", ".pt", ".so", ".dll", ".dylib", ".fatbin", ".hsaco", ".metallib"}
    leaks: list[str] = []
    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = sorted(d for d in dirs if d not in skip_dirs)
        for fn in sorted(files):
            p = pathlib.Path(root) / fn
            if p.resolve() == pathlib.Path(__file__).resolve():
                continue
            if p.suffix in skip_exts:
                continue
            txt = p.read_text(encoding="utf-8", errors="replace")
            for pat in forbidden:
                if pat in txt:
                    leaks.append(f"{p.relative_to(REPO_ROOT)} contains '{pat}'")
    if leaks:
        errors.append("Repo hygiene leaks:\n  - " + "\n  - ".join(leaks))

    # 5. Exact 3-way HsModelDev & HsStateDev struct field lockstep across CUDA/HIP, C++ Host & Metal
    def _parse_struct_fields(path: pathlib.Path, sname: str) -> list[str]:
        m = re.search(rf"struct\s+{sname}\s*\{{(.*?)\}};", path.read_text(encoding="utf-8"), re.S)
        if not m:
            return []
        out: list[str] = []
        for ln in m.group(1).splitlines():
            ln = re.sub(r"//.*", "", ln).strip()
            if not ln or not ln.endswith(";"):
                continue
            fm = re.search(r"([A-Za-z_][A-Za-z0-9_]*(?:\[\d+\])?)\s*;$", ln)
            if fm:
                out.append(fm.group(1))
        return out

    for sname in ("HsModelDev", "HsStateDev"):
        fg = _parse_struct_fields(NATIVE_DIR / "gpu_physics.gpu", sname)
        fh = _parse_struct_fields(NATIVE_DIR / "chrono_physics_host.cpp", sname)
        fm = _parse_struct_fields(METAL_DIR / "chrono_metal_common.h", sname)
        if not (fg and fg == fh == fm):
            errors.append(f"{sname} struct field lockstep mismatch: gpu={len(fg)}, host={len(fh)}, metal={len(fm)}")

    # 6. License check (MITNC-1.0)
    lic = REPO_ROOT / "LICENSE"
    if not lic.exists() or "MITNC-1.0" not in lic.read_text(encoding="utf-8"):
        errors.append("LICENSE missing or does not contain MITNC-1.0")

    if errors:
        print("[AUDIT] FAILED:")
        for e in errors:
            print(f"  ERROR: {e}")
        return 1

    print(f"[AUDIT] ALL CHECKS PASSED ({len(gpu_k)}/{len(mtl_k)} CUDA/ROCm/Metal ABI parity, 0 Metal lambdas, pure LF, 0 leaks, MITNC-1.0).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
