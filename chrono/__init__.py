"""Chrono — Hardware-Roofline Multi-Vendor GPU Physics Simulator & RL SDK.

Runs exact MuJoCo-compatible articulated rigid-body dynamics (branch-compressed
World-Origin Featherstone ABA + analytical SDF narrowphase + 3-tier register-resident
Delassus SPG contact solver) and standalone task-agnostic GPU PPO / Multi-GPU DDP
across NVIDIA CUDA (sm_75..sm_120), AMD ROCm (RDNA2/3/4, CDNA, iGPU APUs),
and Apple Silicon Metal 3/4 (M1..M5+).
"""

from .autotune import GpuProfile, detect_gpu_profile, resolve_gpu_module, shared_lib_path
from .ddp import chan_merge_normalizers, fedavg_state_dicts
from .model_extractor import ChronoModelData, extract_mujoco_model
from .physics import ChronoPhysics
from .ppo import ChronoPPO

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "ChronoModelData",
    "ChronoPhysics",
    "ChronoPPO",
    "GpuProfile",
    "chan_merge_normalizers",
    "detect_gpu_profile",
    "extract_mujoco_model",
    "fedavg_state_dicts",
    "resolve_gpu_module",
    "shared_lib_path",
]
