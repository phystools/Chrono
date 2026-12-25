# ChronoLogic — Agent Reference Guide

Machine-readable architectural, C-ABI, Python SDK, lockstep invariant, and migration reference for AI coding agents working with **ChronoLogic (`v4.3.0`)** (standalone compute core mirrored in [`phystools/ChronoLogicEngine`](https://github.com/phystools/ChronoLogicEngine) `v0.2.0`).

---

## 1. Repository File Map

| Path | Role | Invariants |
|---|---|---|
| `chronologic/__init__.py` | First-class `chronologic` namespace package (`sys.meta_path` single-module-identity alias over `chrono.*`) | Single module identity (`chronologic.<submod> is chrono.<submod>`), zero eager `torch`, 100% backwards-compatible `import chrono` |
| `chrono/native/gpu_compat.h` | Cross-backend CUDA/HIP macros (`GPU_GLOBAL`, `GPU_FMAF`, `GPU_SHFL_*`, `GPU_WAVE_SIZE`) | Pure LF (`\n`); compiles on both `nvcc` and ROCm `clang++` |
| `chrono/native/gpu_physics.gpu` | 10 physics kernels: Multi-Free-Body World-Origin Featherstone ABA (`n_free_roots >= 1`), O(1) spatial-grid + dynamic-vs-dynamic narrowphase with full MuJoCo 4.1 `solref`/`solimp`/`friction`/`<pair>`/`<exclude>`/`contype`/`conaffinity`, 4-tier level-synchronous register-resident two-body Delassus SPG (`reg5_pack2`, `reg10_blk32`, `reg10`, `reg21`, `reg32`), fused impulse+Euler epilogue, contact recorder, **D5 `hypersim_reset_ws_mask_f32`** | **0 register spills** across **all 113 kernels** on `sm_75..sm_120` & `gfx1032..1103` (`hypersim_aba_substep_f32` `126 VGPR / 86 SGPR`); explicit `GPU_LAUNCH_BOUNDS`; deferred Branch-Slot `S.IA`/`S.acc` (`-34.4%` VRAM); AoSoA32 `S.vel`/`S.xpos`/`S.xquat`/`S.U_aba[15]`; coalesced 16-float `float4` `S.con_f` (`S.con_i == nullptr`) |
| `chrono/native/gpu_soft_cloth.gpu` | 11 V3/V4.2 matrix-free GPU Stable Neo-Hookean soft-body & ISA-aerodynamic cloth XPBD kernels (interleaved per-iter contact, V4.1 warp-reduced rigid atomics, **exact $O(V)$ 27-neighbor spatial-hash cloth self-collision** `chrono_cloth_shash_build_f32` + `chrono_cloth_shash_contact_f32`) | **0 register spills** across `sm_75..sm_120` & `gfx1032`; `0 B` LDS; exact 2-way rigid momentum conservation |
| `chrono/native/gpu_render.gpu` | 4 V4.1 headless batched PBR Render2Sim2Real kernels (`chrono_render_mesh_aabb_f32`, `chrono_render_rigid_f32`, `chrono_render_mesh_f32`, `chrono_render_post_f32`) | `5,120 B` SMEM geom cache, 2D `(16,8)` tiles, Cook-Torrance GGX + 4 procedural materials, ACES (`enable_post=2`), `0 B`-SMEM mesh pass, **0 spills** |
| `chrono/native/chrono_rng_utils.gpu` | 2 generic GPU utility kernels (`hypersim_rng_normal_f32`, `hypersim_gen_perm_u32`) | Zero task-specific code |
| `chrono/native/ppo_kernels.gpu` | 62 PPO / MLP / ObsNorm / GAE / AdamW / FP8 / PPO-Graph kernels | Exact CUDA + HIP (`HS_USE_RDNA_FDOT2` on RDNA2/3/4) |
| `chrono/native/gpu_blas.gpu` + `chrono_blas_host.hpp` | 9 `ChronoBLAS` zero-spill GEMM / fused-SwiGLU / persistent-MLP2 kernels | Standalone `chrono_blas_<arch>.hsaco` / `.fatbin`; `0 B` spills across `gfx1032/1035/1103`, `<= 25,600 B` LDS; exact 3-way CUDA/ROCm/Metal parity |
| `chrono/native/gpu_ml_ops.gpu` | 30 v4.3.0 general-purpose single-pass, linearized & RGB-D ML/AI kernels (adds `fused_rgbd_patch_norm`, multi-CTA `prefix_scan_block/add`, `radix_topk_batched`, 8-warp `attention_pool`, `aniso_depth_cond`, `aniso_depth_rbsor`, `depth_normals`) | `CHRONO_FAST_FP64` policy, zero-`clang++` `hiprtc`/`nvrtc`-ready, 100% explicit `GPU_LAUNCH_BOUNDS`, exact IEEE RNE BF16, `<= 32,768 B` SMEM, **0 spills** |
| `chrono/native/gpu_vm.gpu` | 1 v4.3.0 `ChronoVM` v2 LDS-hoisted (`4,096 B` `s_prog`, up to 64 ops) persistent mega-kernel w/ 1-warp ballot header pre-scan, `CVM_OP_LINEAR_SCAN_STEP = 9u` & LDS-staged `CVM_OP_WAVE32_GEMV = 10u` (`chrono_vm_execute_f32`) | `0` inter-op barriers (`<= 64` ops), `0 B` spills; deadlock-free row-local execution across CUDA/ROCm/Metal |
| `chrono/native/chrono_all.gpu` | Amalgamation translation unit (`#include`s physics + rng + PPO + soft/cloth + render + ml_ops + vm) + standalone `gpu_blas.gpu` | Exports all **136** generic device kernels (`441/441` HSACOs = `0 B` spill) |
| `chrono/native/metal/chrono_metal_common.h` | Metal 3/4 structs (`HsModelDev`, `HsStateDev`, `HsParamBatch`), `PHYS32`, `CON_F12`, `hs_pack_ci_mtl` | Exact byte-for-byte mirror of CUDA/HIP device structs |
| `chrono/native/metal/*.metal` | Apple Silicon Metal 3/4 lockstep mirror (`gpu_physics.metal`, `chrono_rng_utils.metal`, `ppo_kernels.metal`, `gpu_soft_cloth.metal`, `gpu_render.metal`, `gpu_ml_ops.metal`, `gpu_vm.metal`, `gpu_blas.metal`, `chrono_all.metal`) | **0 C++ lambdas**; no `double` in MSL; **136/136** exact name parity |
| `chrono/native/metal_backend.mm` | Objective-C++ Apple Silicon runtime (`MTLBinaryArchive`, `MPSMatrixMultiplication`, `lookup_kernel_arg_spec`, IEEE-safe `is_physics_or_env_kernel` incl. `chrono_soft_*`/`chrono_cloth_*`/`chrono_render_*`) | Every Metal kernel MUST appear in `lookup_kernel_arg_spec` with exact `'P'/'Q'/'U'/'B'` ABI string; family-tagged `.metallib` (`apple7`/`apple9`/`apple10`) |
| `chrono/native/gpu_runtime.hpp` | Dynamic `libcuda.so.1`/`nvcuda.dll`, `amdhip64_6.dll`/`libamdhip64.so` (**NEVER** `amdhip64_7.dll`), `cuBLAS`/`cuBLASLt`, L2 cache query + CUDA L2 persistence window, `GpuArchTuning` matrix (`query_arch_tuning`) | Zero compile-time CUDA/HIP SDK dependency; zero OpenMP; checks `CHRONO_IGPU_MODE` |
| `chrono/native/chrono_physics_host.cpp` | Generic physics (`hsim_*`, incl. `hsim_upload_v424_contacts`, `hsim_get_contacts`, `hsim_set_state_ex`, `hsim_reset_ws_masked`, `hsim_get_device_ptrs`, `hsim_get_state_layout`), V3 soft/cloth (`csoft_*`, `ccloth_*`), and V4.1 render (`crender_*`, CUDA/HIP Graph capture & non-blocking D2D soft sync) C-ABI | Must mirror `HsModelDev`/`HsStateDev` exact field order; deferred `S.IA`/`S.acc` alloc sized to `max(1, M.n_br_slots)` |
| `chrono/native/chrono_ppo_host.cpp` | Standalone generic PPO C-ABI (`hstr_ppo_*`, `hstr_*`) + PPO CUDA/HIP Graphs -> `libchrono_ppo_host.so` / `.dll` / `.dylib` | Zero task-specific structs or dependencies |
| `chrono/native/chrono_ml_host.hpp` | C-ABI for all 23 `ChronoMLOps` kernels (`cml_*`, incl. `cml_linear_scan_stateful_f32`, `cml_linear_scan_multicta_f32`, `cml_radix_bucket_u32`, `cml_prefix_scan_u32`, `cml_wave32_gemv_f32`, `cml_set_stream`/`cml_reset_stream`) + `chrono_vm_host.hpp` (`cvm_*`, `cvm_set_stream`/`cvm_reset_stream`) | Stream-0 default-stream binding & zero-copy `.data_ptr()`; 1:1 mirror in `ChronoLogic Engine` |
| `chrono/native/chrono_dropin_shim.cpp` | Lock-free UAF-safe pure-compute drop-in CUDA/HIP replacement (`cu*`, `cuda*` `libcudart`, `hip*`, `cuGraph*`, `cu_module_load_ptx`) -> `chrono_dropin_shim.so/.dll` | Zero graphics APIs (`4.25 us/launch`); executes raw NVIDIA PTX on AMD via `ptx_to_rdna2` |
| `chrono/native/chrono_baremetal_linux.hpp` | Zero-dep C++ ELF64 Code Object V5 `.hsaco` KFD loader (`O(1)` symbol map) + clean-room `/dev/kfd` AQL & `/dev/nvidia*` QMD headers | Parses `PT_LOAD` + 64B `AmdhsaKernelDescriptor` with zero external libraries |
| `chrono/model_extractor.py` | `extract_mujoco_model(mj_model, on_mesh="warn")` -> `ChronoModelData` | Supports `nb <= 128`, **multiple free bodies (`n_free_roots >= 1`)**, hinge/weld joints, sphere/capsule/cylinder/box/plane geoms, explicit `on_mesh="warn"\|"error"\|"bbox"\|"ignore"`, and full `contype`/`conaffinity`/`<pair>`/`<exclude>`/`friction`/`solref`/`solimp` |
| `chrono/physics.py` | `ChronoPhysics(model_data, B, backend="auto", mode="light", physics_config=...)` | Zero PyTorch dependencies; supports `get_contacts(env_idx=...)`, `set_physics_config()` & `apply_domain_randomization()` |
| `chrono/kinematics.py` | `ValidManifoldReachabilityGate`, `unit_orthogonal_hinge_project`, `enforce_bone_length_and_hinge` | $O(1)$ kinematic manifold & anti-hyperextension projection filters |
| `chrono/physics_config.py` | `PhysicsConfig.light()`, `PhysicsConfig.accurate()`, `AtmosphereConfig`, `ContactConfig`, `MotorConfig`, `compute_isa_air_density` | Ground-level ISA default (`elevation=0 m`, `rho=1.225 kg/m^3`, zero wind); `--light`/`--accurate` CLI helpers |
| `chrono/domain_randomization.py` | `DRConfig`, `DRSample`, `ChronoDR` | Vectorized per-env GPU DR with curriculum strength, `env_mask`, OU wind gusts & latency ring buffers |
| `chrono/characterization.py` | `RobotCharacterization`, `fit_motor_characterization_from_csv`, `load_robot_model` | Native MJCF/URDF/SDF/USDA loaders + hardware presets + bench CSV motor Sys-ID |
| `chrono/importers.py` | `from_physx_usd`, `from_newton`, `from_mujoco_warp`, `from_brax`, `convert_from`, `convert_to_mjcf`, `ConversionReport` | Zero-dependency PhysX USD (`DriveAPI`/`PhysxJointAPI`/`PhysicsMaterialAPI`/deg→rad) & Newton/Warp importers |
| `chrono/convert_cli.py` | `chronologic-convert` CLI (`--from auto\|physx\|newton\|urdf\|sdf\|mjcf --out --gen-script --gpu`) | One-command asset conversion + hardware-tuned ChronoLogic training script generation |
| `chrono/soft_body.py`, `chrono/cloth.py`, `chrono/soft_gpu.py` | V3/V4.1 SNH soft bodies (`ChronoSoftBodyGPU`, `from_physx_deformable_usd`, `from_newton_soft_body`) & ISA cloth (`ChronoClothGPU`) | `0.0057–0.0296 mm` GPU-vs-FP64 parity; `0/8,640` inverted tets |
| `chrono/render.py`, `chrono/policies.py` | V4.1 `ChronoRendererGPU`, `CameraSpec`, `VisualDRConfig`, 2D semantic bboxes, VLM scene graphs, `ChronoRenderVecEnv`, `ActionChunkingWrapper`, `VLAAdapter`, `VLMPlannerAdapter`, `DiffusionPolicyAdapter`, `LeRobotEpisodeWriter` | `0.000000 m` depth MAE vs CPU reference; zero hard `torch` import at top |
| `chrono/torch_bridge.py`, `chrono/model_zoo.py` | Zero-copy `__cuda_array_interface__` views (`renderer_to_torch_views`, `physics_to_torch_views`), `gpu_preprocess_rgbd`, `ChronoGPUReplayBuffer`, `CompiledPolicyAccelerator`, `foreach_lerp_ema`, `fp32_loss_outside_autocast`, and 6 Non-PPO model families (`ACT`, `ShortcutConsistencyFlow`, `LatentRSSMWorldModel+MPPI`, `FastTD3SAC`, `DecisionTransformer`, `OpenWeightsVLMClient`/`PhotorealisticVLMEvaluator`) | `6/6` CUDA Graphs captured on Blackwell; lazy `torch` import preserved |
| `proofs/lean4/` | Self-contained Lean 4 formal proof suite (`ChronoProofs`, 10 modules) | **`237` verified machine-checked theorems** (`0 sorry`, `0 admit`, CI-gated via `lake build`) |
| `chrono/ppo.py` | `ChronoPPO(obs_dim, act_dim, critic_dim=..., hidden_dims=(h0,h1,h2), ...)` | Accepts NumPy arrays OR zero-copy PyTorch CUDA/HIP tensors (`.data_ptr()`) |
| `chrono/ddp.py` | `fedavg_state_dicts` + `chan_merge_normalizers` (exact float64 incremental Chan merge) | Prevents exponential count drift across multi-GPU DDP workers |
| `chrono/autotune.py` | `detect_gpu_profile()`, `resolve_gpu_module()`, `shared_lib_path()` | Auto-selects best native binary per backend/arch |
| `chrono/build_cli.py` | `chronologic-build` (`build_native()`, `detect_build_backend()`) | One-command native CUDA / ROCm / Apple Metal builder |
| `chrono/gym_env.py` | `ChronoVecEnv`, `make_env()`, `BUILTIN_ROBOTS` (`quadruped`, `fixed_arm`) | Gymnasium-compatible vectorized GPU env with `--light`/`--accurate` & `ChronoDR` |
| `chrono/studio.py` | Zero-dep local web GUI & CLI (`chronologic-studio`) for MJCF inspection, pipeline translation, checkpoint conversion, and sim2sim staging | Stdlib `http.server` only; binds `127.0.0.1` |
| `chrono/blas.py`, `chrono/ml_ops.py`, `chrono/vm.py` | `ChronoBLAS` (`9` zero-spill GEMM/SwiGLU/persistent-MLP2 kernels), `ChronoMLOps` (`30` zero-copy ML/RGB-D kernels incl. `fused_rgbd_patch_norm`, multi-CTA `prefix_scan_u32`, `radix_topk`, 8-warp `attention_pool`, `anisotropic_depth_diffuse`, `depth_normals`, `DtInvariantSmoother`), & `ChronoVM` v2 (ops 9/10) | Zero hard `torch` import; accepts `.data_ptr()`, `ChronoFlatArena`, or NumPy |
| `chrono/isa/` | `rdna2_encoder.py`, `ptx_to_rdna2.py` (`O(L log L)` loop-interval merge + `O(1)` 128-bit `_free_v_mask`), `nvidia_isa.py` (zero-`nvcc` PTX 8.x `cp.async`/`ldmatrix.x4`/`mma.sync`), `nvidia_sass_probe.py`, `ptx_emitter.py`, `amdgpu_asm.py`, `ptx_asm.py` | Zero `nvcc`/`clang`/`llvm`; `96/96` PTX 8.x tests PASS; `0 B` spills across `gfx1032/1035/1103` |
| `chrono/dropin.py`, `chrono/hybrid_bridge.py`, `chrono/pipeline.py`, `chrono/verify.py`, `chrono/win_env_tune.py` | `ChronoDropInShim` (`__enter__`/`__exit__`, `cu*`/`cuda*`/`cuGraph*`/events/async memcpy/`cu_module_load_ptx`), `ChronoHybridAutogradBridge`, `DualGpuPipeline`, `PinnedRingPrefetcher`, per-adapter `check_wddm_directml_safety()`, `check_wddm_vram_budget()`, `safe_cuda_available()`, `verify_against_torch`, read-only `inspect_windows_gpu_env(device_id)` | Pure compute (zero graphics APIs); WDDM VRAM eviction cliff & 2-stage `< 6 ms` poll guardrails |

---

## 2. Exact Python SDK Signatures

### Generic GPU Physics (`ChronoPhysics`)
```python
from chronologic import ChronoPhysics, extract_mujoco_model  # `from chrono import ...` stays 100% compatible

hm = extract_mujoco_model(mj_model)                 # mujoco.MjModel -> ChronoModelData
sim = ChronoPhysics(hm, B=4096, backend="auto", device_id=-1)
sim.set_state(qpos, qvel, ctrl)                     # (B, nq), (B, nv), (B, nu) float32
sim.step(num_steps=1, decimation=5, pg_iters=16, sync=True)
st = sim.get_state()                                # dict: qpos, qvel, com, ee, act_force, max_pen, ncon, ...
sim.close()
```

### Standalone GPU PPO (`ChronoPPO`)
```python
from chronologic import ChronoPPO

ppo = ChronoPPO(
    obs_dim=48, act_dim=12, critic_dim=48,
    hidden_dims=(256, 256, 128), num_envs=4096, steps_per_env=24,
    obs_normalization=True, learning_rate=3e-4, gamma=0.99, lam=0.95,
    clip_param=0.2, value_loss_coef=1.0, entropy_coef=0.005,
    num_learning_epochs=5, num_mini_batches=4, desired_kl=0.01, backend="auto",
)
out = ppo.act(obs, deterministic=False)             # obs: (B, critic_dim) np.ndarray OR CUDA torch.Tensor
# out keys: "actions", "log_prob", "mean", "std", "values" (same array/tensor type & device as obs!)
metrics = ppo.update(
    obs, actions, log_prob, old_mean, old_std, values, rewards, dones, last_obs
)                                                   # returns: surr_loss, val_loss, entropy, kl, lr
ppo.save_checkpoint("model_100.pt", iteration=100)  # exact rsl_rl schema
ppo.load_checkpoint("model_100.pt")
ppo.close()
```

---

## 3. Runtime Environment Variables

| Variable | Values | Effect |
|---|---|---|
| `CHRONO_USE_GRAPH` | `0` (default) / `1` | Enables static CUDA/HIP Graph capture/replay |
| `CHRONO_PPO_PRECISION` | `bf16` (default), `fp8`, `fp8_e4m3`, `fp8_bf16`, `fp8_l0bf16` | Selects FP16/BF16 or Dynamic Scaled FP8 (`fp8_l0bf16` recommended on Ada/Hopper/Blackwell) |
| `CHRONO_PPO_ACTIVATION` | `elu` (default) / `relu` | Selects ELU or ReLU (enables fused `cuBLASLt RELU_BIAS` epilogue on CUDA) |
| `CHRONO_IGPU_MODE` | `0` (default) / `1` | Forces tight L2-resident iGPU Turbo tiling (`phys_tile=512..1024`, `micro_mb=1024`, zero FP32 hidden pyramid) |
| `CHRONO_PHYS_TILE` | integer `>= 128` (Wave32-rounded) | Overrides auto-tuned L2 physics batch tile size |
| `CHRONO_PPO_MICRO_MB` | integer `>= 256` | Overrides auto-tuned L2 PPO micro-batch size (exact gradients via `beta=1.0f` accum) |
| `CHRONO_PHYS_BLK` | `32`, `64`, `128` | Overrides physics block size (default `64` on CUDA/RDNA/Metal, `128` on CDNA) |
| `CHRONO_PHYSICS_MODE` | `light` (default) / `accurate` | Selects default `--light` (roofline) or `--accurate` (Stribeck, viscoelastic, 3D rolling/spin, motors, ISA air) mode |
| `CHRONO_ELEVATION_M` | float (`0.0` default) | Elevation in meters for ISA air density in `--accurate` mode |
| `CHRONO_WIND_X/Y/Z` | float (`0.0` default) | World wind velocity vector components (m/s) in `--accurate` mode |
| `CHRONO_APPLE_FAMILY` | `7`, `9`, `10` (auto-detected) | Selects Apple Silicon GPU family for family-tagged `.metallib` builds (`build_metal.sh`) so M3–M5 (`Apple9/10`) unlock BF16 + Metal 4 |
| `CHRONO_FAST_FP64` | `0` (auto) / `1` | Controls FP64 vs Kahan FP32 accumulation in `ChronoMLOps` (`0` on gaming/consumer GPUs with 1:64 FP64, `1` on Hopper/A100/CDNA) |

---

## 4. Mandatory Lockstep & Verification Protocol (For Agents Modifying Kernels)

Whenever an agent edits any `.gpu`, `.metal`, `.hpp`, or `.cpp` file in `chrono/native/`:
1. **Pure LF (`\n`) Check:** Verify zero `\r\n` bytes across all `.gpu/.hpp/.cpp/.h/.metal/.mm/.sh` files (`.gitattributes` enforced).
2. **CUDA/ROCm/Metal 136/136 Parity & Explicit `GPU_LAUNCH_BOUNDS`:** Every new kernel or struct field MUST carry an explicit `GPU_LAUNCH_BOUNDS(...)` and be mirrored simultaneously in:
   - `gpu_physics.gpu` / `chrono_rng_utils.gpu` / `ppo_kernels.gpu` / `gpu_soft_cloth.gpu` / `gpu_render.gpu` / `gpu_ml_ops.gpu` / `gpu_vm.gpu`
   - `metal/chrono_metal_common.h` + `metal/*.metal` (ZERO C++ lambdas, ZERO `double`!)
   - `metal_backend.mm` (`lookup_kernel_arg_spec` exact `'P'/'Q'/'U'/'B'` string!)
   - `chrono_physics_host.cpp`, `chrono_ppo_host.cpp`, `chrono_ml_host.hpp`, and `chrono_vm_host.hpp` (`HsModelDev` / `HsStateDev` exact field order!)
   - Shared native files mirrored byte-for-byte in `phystools/ChronoLogicEngine`
3. **Register Spill Audit:** Compile `chrono_all.gpu` & `gpu_blas.gpu` with `-Xptxas=-v` across `sm_75, sm_80, sm_89, sm_90, sm_100, sm_120` and verify **`0 bytes spill`** across **all 136/136 kernels** (and `python tests/audit_hsaco_spills.py --all` = `441/441` `0 B` spill on `gfx1032..1103`).
4. **Build:**
   - CUDA: `bash chrono/native/build_cuda.sh`
   - ROCm (Linux): `bash chrono/native/build_rocm.sh`
   - ROCm (Windows): `powershell -ExecutionPolicy Bypass -File chrono/native/build_rocm.ps1`
   - Metal (macOS): `bash chrono/native/build_metal.sh`
5. **Verification Gates (ALL MUST PASS):**
   - `python tests/audit_kernels.py` (**136/136** kernel parity, explicit `GPU_LAUNCH_BOUNDS`, 0 Metal lambdas, pure LF, zero stray leaks)
   - `python tests/audit_hsaco_spills.py --all` (**441/441** = `0 B` spills on `gfx1032`, `gfx1035`, `gfx1103`)
   - `cd proofs/lean4 && lake build` (**237** machine-checked Lean 4 theorems, 0 `sorry` / `admit`)
   - `pytest tests/test_chrono_v424_mjcf_and_contacts.py tests/test_chrono_v2_features.py tests/test_chrono_v3_soft_cloth.py tests/test_chrono_v4_render_vla.py tests/test_chrono_v41_models_and_opt.py tests/test_v42_ml_ops.py tests/test_chrono_vm.py tests/test_chrono_isa.py tests/test_ptx_to_rdna2.py tests/test_nvidia_isa.py tests/test_dropin_and_queues.py -v`
   - `python tests/test_chrono_sdk.py --backend <cuda|rocm|metal>` & `python benchmarks/mujoco_accuracy_table.py` (Multi-free-body, full MuJoCo contact parity, Quadruped + FixedArm parity, Standalone PPO convergence, DDP Chan merge, checkpoint exactness, ChronoLogic Studio smoke tests).

---

## 5. Automated Pipeline Porting Checklist (Agent Recipe)

When asked to port a user's PhysX / Isaac Sim / Newton / Warp / MuJoCo / `rsl_rl` / `mjlab` / Brax project into ChronoLogic:
1. Convert non-MJCF assets immediately with `from_physx_usd` / `from_newton` / `convert_from` (or `chronologic-convert <asset> --out <out.xml> --gen-script train_chrono.py`) and inspect via `chronologic-studio --inspect <model>` to verify `nb <= 128`, joint types (`free`, `hinge`, `weld`), and primitive collision geoms (replace convex `mesh` collision geoms with primitive proxies `box`/`capsule`/`sphere`/`cylinder` if present).
2. Map the environment loop:
   - **Fastest (zero-copy GPU):** Keep env obs/reward on GPU (PyTorch/Warp/custom `.gpu` kernel) and pass GPU tensors directly to `ChronoPPO.act()` / `ChronoPPO.update()`.
   - **Drop-in Hybrid:** Replace `mujoco.mj_step` loops with `ChronoPhysics(extract_mujoco_model(m), B=B)` and replace `rsl_rl` `OnPolicyRunner` PPO loop with `ChronoPPO` (same `model_*.pt` format!).
3. Match `decimation`, `dt`, `kp`/`kd`/`tau_lim`, and `obs_normalization` (`eps=1e-2`).
4. Run a 50-step open-loop trajectory comparison (`ChronoPhysics` vs `mujoco.mj_step`) to confirm sub-millimeter kinematics and contact parity before starting large-scale RL training.
