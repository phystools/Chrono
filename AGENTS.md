# AGENTS.md — Chrono

Quick operational guide for AI agents working in this repository. For full API signatures, environment variables, and porting recipes, read [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md).

## Core Architecture
- **Native Multi-Vendor Runtime:** `chrono/native/` — single-source CUDA/HIP `.gpu` (`gpu_physics.gpu`, `chrono_rng_utils.gpu`, `ppo_kernels.gpu`, `chrono_all.gpu`), Apple Metal `.metal` (`metal/`), and zero-OpenMP dynamic C++20 hosts (`chrono_physics_host.cpp` & `chrono_ppo_host.cpp`).
- **Python SDK (`chrono/`):** `ChronoPhysics` (`physics.py`), `PhysicsConfig` (`physics_config.py`, `--light` / `--accurate`), `ChronoDR` (`domain_randomization.py`), `load_robot_model` / `RobotCharacterization` (`characterization.py`, URDF/SDF/USDA & bench CSV Sys-ID), `ChronoPPO` (`ppo.py`), `extract_mujoco_model` (`model_extractor.py`), `detect_gpu_profile` (`autotune.py`), and DDP sync helpers (`ddp.py`).
- **Formal Verification (`proofs/lean4/`):** Self-contained Lean 4 project (`35` headline / `129` total zero-sorry theorems verifying `condim=3/6` friction cones, Stribeck stick-slip, 3D rotational spin/rolling couples, Hunt–Crossley viscoelastic passivity, regularized Delassus SPD, ISA ground-level atmosphere & drag passivity, motor back-EMF/thermal/backlash bounds, 32-bit GPU contact bit-packing, and level-synchronous concurrent-branch Delassus tree elimination).
- **GUI Studio & Sim2Sim Tool:** `chrono/studio.py` (`chrono-studio`, stdlib HTTP web UI + CLI).
- **Human Docs:** [docs/BEGINNER_GUIDE.md](docs/BEGINNER_GUIDE.md) and [docs/ADVANCED_GUIDE.md](docs/ADVANCED_GUIDE.md).
- **License:** MIT + NO CLAUDE License (`MITNC-1.0`, see `LICENSE`).

## Hard Invariants
1. **Cross-Backend Lockstep:** Any edit to `.gpu` kernels or `HsModelDev`/`HsStateDev` MUST be mirrored simultaneously in `chrono/native/metal/chrono_metal_common.h`, `chrono/native/metal/*.metal` (zero C++ lambdas, zero `double`), `chrono/native/metal_backend.mm` (`lookup_kernel_arg_spec`), `chrono_physics_host.cpp`, and `chrono_ppo_host.cpp`.
2. **Line Endings:** Pure LF (`\n`) on all `.gpu/.hpp/.cpp/.h/.metal/.mm/.sh` files.
3. **Zero Register Spills:** `nvcc -x cu -std=c++17 -O3 -Xptxas=-v --cubin chrono/native/chrono_all.gpu` MUST report `0 bytes spill` across core ABA, epilogue, and PPO kernels on `sm_75, sm_80, sm_89, sm_90, sm_100, sm_103, sm_120`.
4. **Windows ROCm ABI:** NEVER load `amdhip64_7.dll`; dynamically load `amdhip64_6.dll` only.
5. **Lean 4 Formal Verification Gate:** Whenever adding new contact physics or physical characteristics, prove their key physical invariants (passivity, non-adhesion, cone membership, bounds) in `proofs/lean4/` with `0 sorry` and verify `lake build` passes.
6. **Verification Before Claiming Done:** Run `python tests/audit_kernels.py`, `python tests/test_chrono_v2_features.py --gpu --backend <cuda|rocm|metal>`, `python tests/test_chrono_sdk.py --backend <cuda|rocm|metal>`, and `lake build` in `proofs/lean4/` and confirm all gates pass.
