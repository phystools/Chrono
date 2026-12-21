"""Chrono — Hardware-Roofline Multi-Vendor GPU Physics Simulator & RL SDK.

Runs exact MuJoCo-compatible articulated rigid-body dynamics in `--light` (maximum
roofline throughput) or `--accurate` (Lean-4-verified Stribeck stick-slip contacts,
Hunt-Crossley viscoelasticity, electromechanical motor envelopes, and ISA ground-level
aerodynamics) modes with built-in GPU-native Domain Randomization (`ChronoDR`),
multi-format robot importers (MJCF / URDF / SDF / USDA), real-world robot & motor
characterization sys-id, and standalone GPU PPO / Multi-GPU DDP across NVIDIA CUDA,
AMD ROCm, Apple Silicon Metal 3/4, and CPU iGPUs.
"""

from .autotune import GpuProfile, detect_gpu_profile, resolve_gpu_module, shared_lib_path
from .build_cli import build_native, detect_build_backend
from .characterization import (
    ACTUATOR_PRESETS,
    CONTACT_MATERIAL_PRESETS,
    ActuatorCharacterization,
    ContactMaterialPair,
    RobotCharacterization,
    fit_motor_characterization_from_csv,
    load_robot_model,
    sdf_to_mjcf_xml,
    urdf_to_mjcf_xml,
    usda_to_mjcf_xml,
)
from .cloth import (
    ClothMaterial,
    ClothModelData,
    ClothReferenceSolver,
    build_cloth_model,
    make_cloth_grid,
)
from .ddp import chan_merge_normalizers, fedavg_state_dicts
from .domain_randomization import ChronoDR, DRConfig, DRSample
from .gym_env import BUILTIN_ROBOTS, ChronoVecEnv, make_env
from .importers import (
    ConversionReport,
    convert_from,
    convert_to_mjcf,
    from_brax,
    from_mujoco_warp,
    from_newton,
    from_physx_usd,
    newton_to_mjcf_xml,
    physx_usd_to_mjcf_xml,
)
from .model_extractor import ChronoModelData, extract_mujoco_model
from .physics import ChronoPhysics
from .physics_config import (
    AtmosphereConfig,
    ContactConfig,
    MotorConfig,
    PhysicsConfig,
    add_physics_mode_args,
    compute_isa_air_density,
    physics_config_from_args,
)
from .ppo import ChronoPPO
from .soft_body import (
    RigidPrimitive,
    SoftBodyMaterial,
    SoftBodyModelData,
    SoftBodyReferenceSolver,
    build_soft_body_model,
    color_constraints_greedy,
    from_newton_soft_body,
    from_physx_deformable_usd,
    make_tet_box,
    make_tet_sphere,
)
from .soft_gpu import (
    ChronoClothGPU,
    ChronoSoftBodyGPU,
    pack_rigid_primitives,
    unpack_rigid_primitives,
)

__version__ = "3.0.0-alpha.1"

__all__ = [
    "__version__",
    "ACTUATOR_PRESETS",
    "BUILTIN_ROBOTS",
    "CONTACT_MATERIAL_PRESETS",
    "ActuatorCharacterization",
    "AtmosphereConfig",
    "ChronoClothGPU",
    "ChronoDR",
    "ChronoModelData",
    "ChronoPhysics",
    "ChronoPPO",
    "ChronoSoftBodyGPU",
    "ChronoVecEnv",
    "ClothMaterial",
    "ClothModelData",
    "ClothReferenceSolver",
    "ContactConfig",
    "ContactMaterialPair",
    "ConversionReport",
    "DRConfig",
    "DRSample",
    "GpuProfile",
    "MotorConfig",
    "PhysicsConfig",
    "RigidPrimitive",
    "RobotCharacterization",
    "SoftBodyMaterial",
    "SoftBodyModelData",
    "SoftBodyReferenceSolver",
    "add_physics_mode_args",
    "build_cloth_model",
    "build_native",
    "build_soft_body_model",
    "chan_merge_normalizers",
    "color_constraints_greedy",
    "compute_isa_air_density",
    "convert_from",
    "convert_to_mjcf",
    "detect_build_backend",
    "detect_gpu_profile",
    "extract_mujoco_model",
    "fedavg_state_dicts",
    "fit_motor_characterization_from_csv",
    "from_brax",
    "from_mujoco_warp",
    "from_newton",
    "from_newton_soft_body",
    "from_physx_deformable_usd",
    "from_physx_usd",
    "load_robot_model",
    "make_cloth_grid",
    "make_env",
    "make_tet_box",
    "make_tet_sphere",
    "newton_to_mjcf_xml",
    "pack_rigid_primitives",
    "physics_config_from_args",
    "physx_usd_to_mjcf_xml",
    "resolve_gpu_module",
    "sdf_to_mjcf_xml",
    "shared_lib_path",
    "unpack_rigid_primitives",
    "urdf_to_mjcf_xml",
    "usda_to_mjcf_xml",
]
