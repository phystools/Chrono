"""GPU Hardware Autodetection, Module Resolution & Auto-Tuning for Chrono.

Supports:
  - NVIDIA CUDA (`sm_70..sm_120+`): cuBLAS BF16/FP16 Tensor Cores + CUDA Driver API.
  - AMD ROCm (`gfx1032`/`gfx1035`/`gfx1100`/`gfx942`+): RDNA2/3/4 native FP16 `v_dot2c` / Linux rocBLAS MFMA.
  - Apple Silicon Metal (`Apple7..Apple10+`, M1–M5+): Metal 3/4 runtime `.metal` compilation +
    persistent `MTLBinaryArchive` caching + MPS / `simdgroup` / Metal 4 tensor ops + Unified Memory.

Zero task-specific or PyTorch dependencies.
"""

from __future__ import annotations

import ctypes
from ctypes import c_char, c_char_p, c_int, c_int32, c_uint32, c_uint64
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

NATIVE_DIR = Path(__file__).resolve().parent / "native"


class GpuDeviceProfileC(ctypes.Structure):
    """Exact C-ABI mirror of `gpu_sim::GpuDeviceProfile` in `gpu_runtime.hpp`."""

    _fields_ = [
        ("backend", c_char * 32),
        ("device_name", c_char * 128),
        ("arch_name", c_char * 64),
        ("blas_name", c_char * 64),
        ("cc_major", c_int32),
        ("cc_minor", c_int32),
        ("num_multiprocessors", c_int32),
        ("wave_size", c_int32),
        ("shared_mem_per_blk", c_int32),
        ("clock_khz", c_int32),
        ("total_vram_bytes", c_uint64),
        ("has_fp16_tc", c_int32),
        ("has_bf16_tc", c_int32),
        ("has_vendor_blas", c_int32),
        ("unified_memory", c_int32),
        ("phys_block_size", c_uint32),
        ("env_block_size", c_uint32),
        ("target_split_blocks", c_uint32),
        ("recommended_max_mb", c_uint32),
        ("recommended_num_envs", c_uint32),
    ]


@dataclass(frozen=True)
class GpuProfile:
    backend: str
    device_name: str
    arch_name: str
    blas_name: str
    cc_major: int
    cc_minor: int
    num_multiprocessors: int
    wave_size: int
    shared_mem_per_blk: int
    clock_khz: int
    total_vram_bytes: int
    has_fp16_tc: bool
    has_bf16_tc: bool
    has_vendor_blas: bool
    unified_memory: bool
    phys_block_size: int
    env_block_size: int
    target_split_blocks: int
    recommended_max_mb: int
    recommended_num_envs: int

    @property
    def vram_gb(self) -> float:
        return float(self.total_vram_bytes) / float(1024 ** 3)

    def summary(self) -> str:
        mem_kind = "Unified" if self.unified_memory else "VRAM"
        return (
            f"{self.backend.upper()} | {self.device_name} ({self.arch_name}) | "
            f"MP={self.num_multiprocessors} wave={self.wave_size} "
            f"{mem_kind}={self.vram_gb:.1f}GB | BLAS={self.blas_name} | "
            f"phys_blk={self.phys_block_size} split_tgt={self.target_split_blocks} "
            f"rec_envs={self.recommended_num_envs} rec_mb={self.recommended_max_mb}"
        )

    @classmethod
    def from_ctype(cls, c: GpuDeviceProfileC) -> "GpuProfile":
        return cls(
            backend=c.backend.decode("utf-8", errors="replace"),
            device_name=c.device_name.decode("utf-8", errors="replace"),
            arch_name=c.arch_name.decode("utf-8", errors="replace"),
            blas_name=c.blas_name.decode("utf-8", errors="replace"),
            cc_major=int(c.cc_major),
            cc_minor=int(c.cc_minor),
            num_multiprocessors=int(c.num_multiprocessors),
            wave_size=int(c.wave_size),
            shared_mem_per_blk=int(c.shared_mem_per_blk),
            clock_khz=int(c.clock_khz),
            total_vram_bytes=int(c.total_vram_bytes),
            has_fp16_tc=bool(c.has_fp16_tc),
            has_bf16_tc=bool(c.has_bf16_tc),
            has_vendor_blas=bool(c.has_vendor_blas),
            unified_memory=bool(c.unified_memory),
            phys_block_size=int(c.phys_block_size),
            env_block_size=int(c.env_block_size),
            target_split_blocks=int(c.target_split_blocks),
            recommended_max_mb=int(c.recommended_max_mb),
            recommended_num_envs=int(c.recommended_num_envs),
        )


def shared_lib_path(stem: str) -> Path:
    """Resolve platform-native shared library path (`.dll`, `.dylib`, or `.so`)."""
    if sys.platform == "win32":
        return NATIVE_DIR / f"{stem}.dll"
    if sys.platform == "darwin":
        return NATIVE_DIR / f"lib{stem}.dylib"
    return NATIVE_DIR / f"lib{stem}.so"


def detect_gpu_profile(backend: str = "auto", device_id: int = -1) -> GpuProfile | None:
    """Probe the live GPU via Chrono's native C++ hardware profiler."""
    probes = (
        ("chrono_ppo_host", "hstr_probe_device_profile"),
        ("chrono_physics_host", "hsim_probe_device_profile"),
    )
    for stem, sym in probes:
        lib_p = shared_lib_path(stem)
        if not lib_p.exists():
            continue
        try:
            lib = ctypes.CDLL(str(lib_p))
            fn = getattr(lib, sym, None)
            if fn is None:
                continue
            fn.argtypes = [c_char_p, c_int, ctypes.POINTER(GpuDeviceProfileC)]
            fn.restype = c_int
            out = GpuDeviceProfileC()
            rc = fn(backend.encode("utf-8"), int(device_id), ctypes.byref(out))
            if rc == 0:
                return GpuProfile.from_ctype(out)
        except OSError:
            continue
    return None


def _pick_metal_module(kind: str) -> Path:
    metal_dir = NATIVE_DIR / "metal"
    src = metal_dir / ("gpu_physics.metal" if kind == "physics" else "chrono_all.metal")
    lib = NATIVE_DIR / ("chrono_physics_metal.metallib" if kind == "physics" else "chrono_all_metal.metallib")
    # Prefer precompiled .metallib only if it exists and is at least as new as .metal sources
    if lib.exists():
        try:
            lib_mtime = lib.stat().st_mtime
            src_mtimes = [p.stat().st_mtime for p in metal_dir.glob("*.metal")] + [
                p.stat().st_mtime for p in metal_dir.glob("*.h")
            ]
            if not src_mtimes or lib_mtime >= max(src_mtimes):
                return lib
        except OSError:
            return lib
    if src.exists():
        return src
    return lib


def _pick_cuda_module(kind: str, arch_name: str = "") -> Path:
    prefix = "chrono_physics" if kind == "physics" else "chrono_all"
    cands: list[Path] = []
    if arch_name:
        cands.append(NATIVE_DIR / f"{prefix}_{arch_name}.cubin")
    cands.extend([
        NATIVE_DIR / f"{prefix}_cuda.fatbin",
        NATIVE_DIR / f"{prefix}_cuda.cubin",
        NATIVE_DIR / f"{prefix}_cuda.ptx",
    ])
    for p in cands:
        if p.exists():
            return p
    return cands[-1]


def _pick_rocm_module(kind: str, arch_name: str = "") -> Path:
    prefix = "chrono_physics" if kind == "physics" else "chrono_all"
    cands: list[Path] = []
    if arch_name:
        cands.append(NATIVE_DIR / f"{prefix}_{arch_name}.hsaco")
    cands.extend([
        NATIVE_DIR / f"{prefix}_gfx1032.hsaco",
        NATIVE_DIR / f"{prefix}_gfx10-3-generic.hsaco",
        NATIVE_DIR / f"{prefix}_gfx1035.hsaco",
    ])
    for p in cands:
        if p.exists():
            return p
    globbed = sorted(NATIVE_DIR.glob(f"{prefix}_gfx*.hsaco"))
    if globbed:
        return globbed[0]
    return cands[0]


def resolve_gpu_module(
    kind: str = "all",
    backend: str = "auto",
    module_path: str | Path | None = None,
    device_id: int = -1,
) -> tuple[Path, str, GpuProfile | None]:
    """Resolve the optimal GPU module binary/source for the live hardware.

    Args:
        kind: `"all"` (full physics+env+PPO) or `"physics"` (standalone physics).
        backend: `"auto"`, `"cuda"`, `"rocm"`/`"hip"`, or `"metal"`.
        module_path: Explicit module override if provided.
        device_id: Requested GPU device index (`-1` for auto best-device selection).

    Returns:
        `(resolved_path, effective_backend, detected_profile_or_none)`
    """
    prof = detect_gpu_profile(backend, device_id)
    eff_backend = backend
    arch_name = prof.arch_name if prof is not None else ""
    if eff_backend in ("auto", ""):
        if prof is not None:
            eff_backend = prof.backend
        elif sys.platform == "darwin":
            eff_backend = "metal"
        else:
            cmod = _pick_cuda_module(kind)
            if cmod.exists():
                try:
                    ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
                    eff_backend = "cuda"
                except OSError:
                    eff_backend = "rocm"
            else:
                eff_backend = "rocm"
    elif eff_backend == "hip":
        eff_backend = "rocm"

    if module_path is not None:
        return Path(module_path), eff_backend, prof

    if eff_backend == "metal":
        mod = _pick_metal_module(kind)
    elif eff_backend == "cuda":
        mod = _pick_cuda_module(kind, arch_name)
    else:
        mod = _pick_rocm_module(kind, arch_name)

    if not mod.exists():
        raise FileNotFoundError(
            f"No compiled/source Chrono GPU module found for backend={eff_backend} "
            f"(arch={arch_name or 'unknown'}, expected={mod})"
        )
    return mod, eff_backend, prof


def recommend_training_config(profile: GpuProfile | None) -> dict[str, Any]:
    """Return auto-tuned training parameters based on detected GPU hardware."""
    if profile is None:
        return {"num_envs": 4096, "max_mb": 8192, "num_mini_batches": 4}
    return {
        "num_envs": profile.recommended_num_envs,
        "max_mb": profile.recommended_max_mb,
        "num_mini_batches": 4 if profile.recommended_num_envs <= 8192 else 8,
        "phys_block_size": profile.phys_block_size,
        "target_split_blocks": profile.target_split_blocks,
    }
