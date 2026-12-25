---
title: "ChronoLogic Studio (GUI & CLI)"
description: "Zero-dependency local web GUI & CLI for MJCF inspection, pipeline translation, ONNX export, and Sim2Sim parity."
---

**ChronoLogic Studio** (`chrono/studio.py`) is a zero-dependency local web application and command-line utility built purely on Python's standard library (`http.server`, binds strictly to `127.0.0.1`). It helps robotics engineers and newcomers inspect MJCF robots, translate existing RL training pipelines into hardware-tuned ChronoLogic scripts, convert policy checkpoints, and run live Sim2Sim parity checks against MuJoCo.

---

## Launch the Web Studio

```bash
chronologic-studio --port 8765
# or without entry-point install:
python -m chronologic.studio --port 8765
# (legacy `chrono-studio` / `python -m chrono.studio` remain 100% supported)
```

Open `http://127.0.0.1:8765` in your browser to access all three tabs:

### Tab 1 — MJCF Robot Inspector
- Parses any MuJoCo `.xml` (including recursive `<include file="..."/>`, `<default class="...">` inheritance, and `<frame>` containers).
- Reports exact body count (`nb`), coordinates (`nq`), degrees of freedom (`nv`), actuators (`nu`), **Branch-Slot compression ratio**, and compatibility diagnostics (warning if any `mesh` collision proxies should be replaced with primitive shapes).
- Estimates VRAM footprint and throughput across **NVIDIA Blackwell / Hopper / Ada / Ampere / Turing**, **AMD RDNA2/3/4 & CDNA**, **Apple Silicon M1–M5+**, and **CPU Integrated GPUs (`iGPU Turbo`)**.

### Tab 2 — Pipeline Translator
- Translates training configurations from **`rsl_rl`**, **`mjlab` / `mujoco-warp`**, **Isaac Lab / Isaac Gym**, or **Gymnasium / SB3** into a standalone, ready-to-run `train_chrono.py` script.
- Auto-fills optimal `CHRONO_USE_GRAPH`, `CHRONO_PPO_PRECISION`, `CHRONO_PPO_ACTIVATION`, `CHRONO_IGPU_MODE`, `CHRONO_PHYS_TILE`, and `CHRONO_PPO_MICRO_MB` launch commands for both Linux/macOS bash and Windows PowerShell.

### Tab 3 — Checkpoint Converter & Sim2Sim Parity
- **Inspect `.pt`:** Reads `rsl_rl`, Isaac Lab, or ChronoLogic checkpoints and displays actor/critic MLP dimensions and observation normalizer sample counts.
- **Convert / Export:** Remaps legacy key prefixes (`actor.0.weight` ↔ `mlp.0.weight`) or exports a **self-contained fused ONNX / TorchScript** inference graph that bakes running observation normalization (`(x - mean) / (std + 1e-2)`) directly ahead of the 4-layer Actor MLP for C++ / real-robot deployment.
- **Live Sim2Sim Parity Check:** Runs a side-by-side 50-step open-loop trajectory comparison between `ChronoPhysics` and standard `mujoco.mj_step` and reports millimeter root position and radian joint-angle errors.

---

## Headless CLI Reference

```bash
# Inspect any MuJoCo MJCF (.xml), URDF (.urdf), Gazebo SDF (.sdf), or OpenUSD (.usda) robot
chronologic-studio --inspect path/to/robot.xml

# Export a trained ChronoLogic / rsl_rl .pt checkpoint to fused ONNX (or TorchScript fallback)
chronologic-studio --convert-ckpt checkpoints/model_100.pt --to onnx --out exported_policy.onnx

# Run a live ChronoLogic <-> MuJoCo Sim2Sim parity verification (--light or --accurate)
chronologic-studio --sim2sim-check path/to/robot.xml --accurate

# Fit real-world motor characterization (PD, damping, Coulomb friction, back-EMF) from a bench CSV
chronologic-studio --fit-motor-data path/to/motor_bench.csv --out robot_characterization.json
```
