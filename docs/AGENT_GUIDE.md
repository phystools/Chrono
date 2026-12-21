# Chrono — Agent Reference Guide

Machine-readable architectural, C-ABI, Python SDK, lockstep invariant, and migration reference for AI coding agents working with **Chrono (`v2.0.0`)**.

---

## 1. Repository File Map

| Path | Role | Invariants |
|---|---|---|
| `chrono/native/gpu_compat.h` | Cross-backend CUDA/HIP macros (`GPU_GLOBAL`, `GPU_FMAF`, `GPU_SHFL_*`, `GPU_WAVE_SIZE`) | Pure LF (`\n`); compiles on both `nvcc` and ROCm `clang++` |
| `chrono/native/gpu_physics.gpu` | 9 physics kernels: World-Origin Featherstone ABA, O(1) spatial-grid narrowphase, 4-tier level-synchronous register-resident Delassus SPG (`reg5_pack2`, `reg10_blk32`, `reg10`, `reg21`, `reg32`), fused impulse+Euler epilogue, contact recorder | **0 register spills** across **all 73 kernels** on `sm_75..sm_120` (and all 9 physics kernels on `gfx1032`); Branch-Slot `S.IA`/`S.pA`/`S.acc`; AoSoA32 `S.vel`/`S.xpos`/`S.xquat`/`S.U_aba[15]`; coalesced 12-float `float4` `S.con_f` (`S.con_i == nullptr`) |
| `chrono/native/chrono_rng_utils.gpu` | 2 generic GPU utility kernels (`hypersim_rng_normal_f32`, `hypersim_gen_perm_u32`) | Zero task-specific code |
| `chrono/native/ppo_kernels.gpu` | 62 PPO / MLP / ObsNorm / GAE / AdamW / FP8 / PPO-Graph kernels | Exact CUDA + HIP (`HS_USE_RDNA_FDOT2` on RDNA2/3/4) |
| `chrono/native/chrono_all.gpu` | Amalgamation translation unit (`#include`s physics + rng + PPO) | Exports all **73** generic device kernels |
| `chrono/native/metal/chrono_metal_common.h` | Metal 3/4 structs (`HsModelDev`, `HsStateDev`, `HsParamBatch`), `PHYS32`, `CON_F12`, `hs_pack_ci_mtl` | Exact byte-for-byte mirror of CUDA/HIP device structs |
| `chrono/native/metal/*.metal` | Apple Silicon Metal 3/4 lockstep mirror (`gpu_physics.metal`, `chrono_rng_utils.metal`, `ppo_kernels.metal`, `chrono_all.metal`) | **0 C++ lambdas**; no `double` in MSL; 73/73 exact name parity |
| `chrono/native/metal_backend.mm` | Objective-C++ Apple Silicon runtime (`MTLBinaryArchive`, `MPSMatrixMultiplication`, `lookup_kernel_arg_spec`) | Every Metal kernel MUST appear in `lookup_kernel_arg_spec` with exact `'P'/'Q'/'U'/'B'` ABI string |
| `chrono/native/gpu_runtime.hpp` | Dynamic `libcuda.so.1`/`nvcuda.dll`, `amdhip64_6.dll`/`libamdhip64.so` (**NEVER** `amdhip64_7.dll`), `cuBLAS`/`cuBLASLt`, L2 cache query, `GpuArchTuning` matrix (`query_arch_tuning`) | Zero compile-time CUDA/HIP SDK dependency; zero OpenMP |
| `chrono/native/chrono_physics_host.cpp` | Standalone generic physics C-ABI (`hsim_*`) -> `libchrono_physics_host.so` / `chrono_physics_host.dll` / `.dylib` | Must mirror `HsModelDev` (`body_br_slot`, `n_br_slots`, `_pad_br`), `S.vel(Bs_pad)`, `S.con_i(0)`, `S.con_f(12*HS_MAX_CON*Bs_pad)` |
| `chrono/native/chrono_ppo_host.cpp` | Standalone generic PPO C-ABI (`hstr_ppo_*`, `hstr_*`) + PPO CUDA/HIP Graphs -> `libchrono_ppo_host.so` / `.dll` / `.dylib` | Zero task-specific structs or dependencies |
| `chrono/model_extractor.py` | `extract_mujoco_model(mj_model)` -> `ChronoModelData` | Supports `nb <= 128`, free/hinge/weld joints, sphere/capsule/cylinder/box/plane geoms |
| `chrono/physics.py` | `ChronoPhysics(model_data, B, backend="auto", mode="light", physics_config=...)` | Zero PyTorch dependencies; supports `set_physics_config()` & `apply_domain_randomization()` |
| `chrono/physics_config.py` | `PhysicsConfig.light()`, `PhysicsConfig.accurate()`, `AtmosphereConfig`, `ContactConfig`, `MotorConfig`, `compute_isa_air_density` | Ground-level ISA default (`elevation=0 m`, `rho=1.225 kg/m^3`, zero wind); `--light`/`--accurate` CLI helpers |
| `chrono/domain_randomization.py` | `DRConfig`, `DRSample`, `ChronoDR` | Vectorized per-env GPU DR with curriculum strength, `env_mask`, OU wind gusts & latency ring buffers |
| `chrono/characterization.py` | `RobotCharacterization`, `fit_motor_characterization_from_csv`, `load_robot_model` | Native MJCF/URDF/SDF/USDA loaders + hardware presets + bench CSV motor Sys-ID |
| `chrono/importers.py` | `from_physx_usd`, `from_newton`, `from_mujoco_warp`, `from_brax`, `convert_from`, `convert_to_mjcf`, `ConversionReport` | Zero-dependency PhysX USD (`DriveAPI`/`PhysxJointAPI`/`PhysicsMaterialAPI`/deg→rad) & Newton/Warp importers |
| `chrono/convert_cli.py` | `chrono-convert` CLI (`--from auto\|physx\|newton\|urdf\|sdf\|mjcf --out --gen-script --gpu`) | One-command asset conversion + hardware-tuned Chrono training script generation |
| `proofs/lean4/` | Self-contained Lean 4 formal proof suite (`ChronoProofs`) | `35` headline (`129` total) machine-checked theorems (`0 sorry`, `0 admit`, CI-gated via `lake build`) |
| `chrono/ppo.py` | `ChronoPPO(obs_dim, act_dim, critic_dim=..., hidden_dims=(h0,h1,h2), ...)` | Accepts NumPy arrays OR zero-copy PyTorch CUDA/HIP tensors (`.data_ptr()`) |
| `chrono/ddp.py` | `fedavg_state_dicts` + `chan_merge_normalizers` (exact float64 incremental Chan merge) | Prevents exponential count drift across multi-GPU DDP workers |
| `chrono/autotune.py` | `detect_gpu_profile()`, `resolve_gpu_module()`, `shared_lib_path()` | Auto-selects best native binary per backend/arch |
| `chrono/build_cli.py` | `chrono-build` (`build_native()`, `detect_build_backend()`) | One-command native CUDA / ROCm / Apple Metal builder |
| `chrono/gym_env.py` | `ChronoVecEnv`, `make_env()`, `BUILTIN_ROBOTS` (`quadruped`, `fixed_arm`) | Gymnasium-compatible vectorized GPU env with `--light`/`--accurate` & `ChronoDR` |
| `chrono/studio.py` | Zero-dep local web GUI & CLI (`chrono-studio`) for MJCF inspection, pipeline translation, checkpoint conversion, and sim2sim staging | Stdlib `http.server` only; binds `127.0.0.1` |

---

## 2. Exact Python SDK Signatures

### Generic GPU Physics (`ChronoPhysics`)
```python
from chrono import ChronoPhysics, extract_mujoco_model

hm = extract_mujoco_model(mj_model)                 # mujoco.MjModel -> ChronoModelData
sim = ChronoPhysics(hm, B=4096, backend="auto", device_id=-1)
sim.set_state(qpos, qvel, ctrl)                     # (B, nq), (B, nv), (B, nu) float32
sim.step(num_steps=1, decimation=5, pg_iters=16, sync=True)
st = sim.get_state()                                # dict: qpos, qvel, com, ee, act_force, max_pen, ncon, ...
sim.close()
```

### Standalone GPU PPO (`ChronoPPO`)
```python
from chrono import ChronoPPO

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

---

## 4. Mandatory Lockstep & Verification Protocol (For Agents Modifying Kernels)

Whenever an agent edits any `.gpu`, `.metal`, `.hpp`, or `.cpp` file in `chrono/native/`:
1. **Pure LF (`\n`) Check:** Verify zero `\r\n` bytes across all `.gpu/.hpp/.cpp/.h/.metal/.mm/.sh` files.
2. **CUDA/ROCm/Metal 73/73 Parity:** Every new kernel or struct field MUST be mirrored simultaneously in:
   - `gpu_physics.gpu` / `chrono_rng_utils.gpu` / `ppo_kernels.gpu`
   - `metal/chrono_metal_common.h` + `metal/*.metal` (ZERO C++ lambdas, ZERO `double`!)
   - `metal_backend.mm` (`lookup_kernel_arg_spec` exact `'P'/'Q'/'U'/'B'` string!)
   - `chrono_physics_host.cpp` and `chrono_ppo_host.cpp` (`HsModelDev` / `HsStateDev` exact field order!)
3. **Register Spill Audit:** Compile `chrono_all.gpu` with `-Xptxas=-v` across `sm_75, sm_80, sm_89, sm_90, sm_100, sm_103, sm_120` and verify **`0 bytes spill`** on ABA, epilogue, and all PPO/FP8 kernels.
4. **Build:**
   - CUDA: `bash chrono/native/build_cuda.sh`
   - ROCm (Linux): `bash chrono/native/build_rocm.sh`
   - ROCm (Windows): `powershell -ExecutionPolicy Bypass -File chrono/native/build_rocm.ps1`
   - Metal (macOS): `bash chrono/native/build_metal.sh`
5. **Verification Gates (ALL MUST PASS):**
   - `python tests/audit_kernels.py` (73/73 kernel parity, 0 Metal lambdas, pure LF, zero stray leaks)
   - `cd proofs/lean4 && lake build` (35 headline / 129 total machine-checked Lean 4 theorems, 0 `sorry` / `admit`)
   - `python tests/test_chrono_v2_features.py --gpu --backend <cuda|rocm|metal>` (`--light`/`--accurate`, ISA ground-level drag, Stribeck, 3D rolling/spin couple, motor back-EMF/thermal/backlash, `ChronoDR`, URDF/SDF/USDA & CSV Sys-ID)
   - `python tests/test_chrono_sdk.py --backend <cuda|rocm|metal>` (Quadruped + FixedArm MuJoCo parity, Standalone PPO convergence, DDP Chan merge, checkpoint exactness, Chrono Studio smoke tests).

---

## 5. Automated Pipeline Porting Checklist (Agent Recipe)

When asked to port a user's PhysX / Isaac Sim / Newton / Warp / MuJoCo / `rsl_rl` / `mjlab` / Brax project into Chrono:
1. Convert non-MJCF assets immediately with `from_physx_usd` / `from_newton` / `convert_from` (or `chrono-convert <asset> --out <out.xml> --gen-script train_chrono.py`) and inspect via `chrono-studio --inspect <model>` to verify `nb <= 128`, joint types (`free`, `hinge`, `weld`), and primitive collision geoms (replace convex `mesh` collision geoms with primitive proxies `box`/`capsule`/`sphere`/`cylinder` if present).
2. Map the environment loop:
   - **Fastest (zero-copy GPU):** Keep env obs/reward on GPU (PyTorch/Warp/custom `.gpu` kernel) and pass GPU tensors directly to `ChronoPPO.act()` / `ChronoPPO.update()`.
   - **Drop-in Hybrid:** Replace `mujoco.mj_step` loops with `ChronoPhysics(extract_mujoco_model(m), B=B)` and replace `rsl_rl` `OnPolicyRunner` PPO loop with `ChronoPPO` (same `model_*.pt` format!).
3. Match `decimation`, `dt`, `kp`/`kd`/`tau_lim`, and `obs_normalization` (`eps=1e-2`).
4. Run a 50-step open-loop trajectory comparison (`ChronoPhysics` vs `mujoco.mj_step`) to confirm sub-millimeter kinematics and contact parity before starting large-scale RL training.
