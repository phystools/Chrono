"""Chrono — Hardware-Roofline Multi-Vendor GPU Physics Simulator & RL SDK.

Runs exact MuJoCo-compatible articulated rigid-body dynamics in `--light` (maximum
roofline throughput) or `--accurate` (Lean-4-verified Stribeck stick-slip contacts,
Hunt-Crossley viscoelasticity, electromechanical motor envelopes, and ISA ground-level
aerodynamics) modes with built-in GPU-native Domain Randomization (`ChronoDR`),
multi-format robot importers (MJCF / URDF / SDF / USDA), real-world robot & motor
characterization sys-id, and standalone GPU PPO / Multi-GPU DDP across NVIDIA CUDA,
AMD ROCm, Apple Silicon Metal 3/4, and CPU iGPUs.
"""

from .autotune import (
    GpuProfile,
    detect_apple_gpu_family,
    detect_gpu_profile,
    resolve_gpu_module,
    shared_lib_path,
)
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
from .model_zoo import (
    ACTPolicyAdapter,
    ConsistencyFlowPolicyAdapter,
    DecisionTransformerAdapter,
    OffPolicySACAdapter,
    OpenWeightsVLMClient,
    PhotorealisticVLMEvaluator,
    WorldModelMPPIAdapter,
    compute_bbox_iou,
    parse_grounding_json,
    parse_physics_qa_json,
    parse_subgoal_plan_json,
)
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
from .policies import (
    ActionChunkingWrapper,
    ActionNormalizer,
    ChronoPolicy,
    ChronoReplayBuffer,
    DiffusionPolicyAdapter,
    LeRobotEpisodeWriter,
    SimpleInstructionTokenizer,
    VLAAdapter,
    VLMPlannerAdapter,
    cosine_alpha_bar_schedule,
    eval_policy_batched,
    parse_vlm_subgoal,
)
from .ppo import ChronoPPO
from .render import (
    GEOM_KIND_TO_ID,
    MATERIAL_MODE_TO_ID,
    CameraSpec,
    ChronoRendererGPU,
    ChronoRenderVecEnv,
    GeomVisualSpec,
    MeshMaterialSpec,
    VisualDRConfig,
    build_scene_graph_json,
    extract_semantic_bboxes_2d,
    is_gpu_render_available,
    pack_cameras,
    pack_geoms_for_render,
    pack_mesh_material,
    render_cpu_reference,
)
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
from .torch_bridge import (
    ChronoGPUReplayBuffer,
    CompiledPolicyAccelerator,
    cuda_ptr_to_torch,
    gpu_preprocess_rgbd,
    physics_to_torch_views,
    renderer_to_torch_views,
)

__version__ = "4.1.0-alpha.1"

_LAZY_TORCH_MODELS = {
    "ACTPolicyNet",
    "DecisionTransformerNet",
    "FastTD3SACAgent",
    "LatentRSSMWorldModel",
    "ShortcutConsistencyFlowNet",
}


def __getattr__(name: str):
    if name in _LAZY_TORCH_MODELS:
        from . import model_zoo

        val = getattr(model_zoo, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "__version__",
    "ACTUATOR_PRESETS",
    "ACTPolicyAdapter",
    "ACTPolicyNet",
    "BUILTIN_ROBOTS",
    "CONTACT_MATERIAL_PRESETS",
    "GEOM_KIND_TO_ID",
    "MATERIAL_MODE_TO_ID",
    "ActionChunkingWrapper",
    "ActionNormalizer",
    "ActuatorCharacterization",
    "AtmosphereConfig",
    "CameraSpec",
    "ChronoClothGPU",
    "ChronoDR",
    "ChronoGPUReplayBuffer",
    "ChronoModelData",
    "ChronoPhysics",
    "ChronoPolicy",
    "ChronoPPO",
    "ChronoRenderVecEnv",
    "ChronoRendererGPU",
    "ChronoReplayBuffer",
    "ChronoSoftBodyGPU",
    "ChronoVecEnv",
    "ClothMaterial",
    "ClothModelData",
    "ClothReferenceSolver",
    "CompiledPolicyAccelerator",
    "ConsistencyFlowPolicyAdapter",
    "ContactConfig",
    "ContactMaterialPair",
    "ConversionReport",
    "DRConfig",
    "DRSample",
    "DecisionTransformerAdapter",
    "DecisionTransformerNet",
    "DiffusionPolicyAdapter",
    "FastTD3SACAgent",
    "GeomVisualSpec",
    "GpuProfile",
    "LatentRSSMWorldModel",
    "LeRobotEpisodeWriter",
    "MeshMaterialSpec",
    "MotorConfig",
    "OffPolicySACAdapter",
    "OpenWeightsVLMClient",
    "PhotorealisticVLMEvaluator",
    "PhysicsConfig",
    "RigidPrimitive",
    "RobotCharacterization",
    "ShortcutConsistencyFlowNet",
    "SimpleInstructionTokenizer",
    "SoftBodyMaterial",
    "SoftBodyModelData",
    "SoftBodyReferenceSolver",
    "VLAAdapter",
    "VLMPlannerAdapter",
    "VisualDRConfig",
    "WorldModelMPPIAdapter",
    "add_physics_mode_args",
    "build_cloth_model",
    "build_native",
    "build_scene_graph_json",
    "build_soft_body_model",
    "chan_merge_normalizers",
    "color_constraints_greedy",
    "compute_bbox_iou",
    "compute_isa_air_density",
    "convert_from",
    "convert_to_mjcf",
    "cosine_alpha_bar_schedule",
    "cuda_ptr_to_torch",
    "detect_apple_gpu_family",
    "detect_build_backend",
    "detect_gpu_profile",
    "eval_policy_batched",
    "extract_mujoco_model",
    "extract_semantic_bboxes_2d",
    "fedavg_state_dicts",
    "fit_motor_characterization_from_csv",
    "from_brax",
    "from_mujoco_warp",
    "from_newton",
    "from_newton_soft_body",
    "from_physx_deformable_usd",
    "from_physx_usd",
    "gpu_preprocess_rgbd",
    "is_gpu_render_available",
    "load_robot_model",
    "make_cloth_grid",
    "make_env",
    "make_tet_box",
    "make_tet_sphere",
    "newton_to_mjcf_xml",
    "pack_cameras",
    "pack_geoms_for_render",
    "pack_mesh_material",
    "pack_rigid_primitives",
    "parse_grounding_json",
    "parse_physics_qa_json",
    "parse_subgoal_plan_json",
    "parse_vlm_subgoal",
    "physics_config_from_args",
    "physics_to_torch_views",
    "physx_usd_to_mjcf_xml",
    "render_cpu_reference",
    "renderer_to_torch_views",
    "resolve_gpu_module",
    "sdf_to_mjcf_xml",
    "shared_lib_path",
    "unpack_rigid_primitives",
    "urdf_to_mjcf_xml",
    "usda_to_mjcf_xml",
]
