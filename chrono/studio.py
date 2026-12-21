#!/usr/bin/env python3
"""Chrono Studio — Zero-Dependency Local GUI & CLI for Pipeline Translation & Sim2Sim Transfer.

Features:
  1. MJCF Inspector & Compatibility Analyzer:
     Parses any MuJoCo `.xml` (pure stdlib XML + optional `mujoco` deep inspection), computes
     branch-slot compression ratio, flags unsupported collision meshes/joints, and estimates
     VRAM & optimal batch size across B100-300, RTX PRO 6000, H100, 4090/5090, L4, A100, T4,
     AMD RX 6800S, Apple Silicon, and CPU iGPUs.
  2. Pipeline Translator:
     Converts `rsl_rl`, `mjlab / mujoco-warp`, `Isaac Lab`, or `Gymnasium` configs/pipelines
     into ready-to-run, hardware-tuned Chrono v6.0 training scripts.
  3. Sim2Sim Transfer & Checkpoint Studio:
     Inspects & converts checkpoints (`Chrono/rsl_rl <-> Isaac Lab/PyTorch -> ONNX` with fused
     ObsNorm), generates standalone Sim2Sim verification scripts, and runs live parity checks
     against MuJoCo 4.1.0 when available.

Usage:
  python chrono-studio                              # Launch Web GUI on http://127.0.0.1:8765
  python chrono-studio --inspect path/to/robot.xml  # CLI MJCF inspection
  python chrono-studio --translate --framework rsl_rl --gpu rtx_pro_6000 --xml robot.xml --out train_hs.py
  python chrono-studio --convert-ckpt model.pt --to onnx --out policy.onnx
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import re
import socketserver
import sys
import threading
import webbrowser
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# Hardware optimization presets mirroring `gpu_sim::query_arch_tuning` in `gpu_runtime.hpp`
GPU_PRESETS: dict[str, dict[str, Any]] = {
    "b100_b300": {
        "label": "NVIDIA B100 / B200 / B300 (sm_100/103)",
        "backend": "cuda",
        "vram_gb": 192.0,
        "l2_mb": 126.0,
        "bw_gbs": 8000.0,
        "rec_envs": 32768,
        "phys_tile": 65536,
        "micro_mb": 32768,
        "precision": "fp8_l0bf16",
        "use_graph": True,
        "igpu_mode": False,
        "notes": "2nd-gen FP8 Tensor Cores + 8 TB/s HBM3e + 126 MB L2 residency.",
    },
    "rtx_pro_6000": {
        "label": "NVIDIA RTX PRO 6000 Blackwell (sm_120)",
        "backend": "cuda",
        "vram_gb": 96.0,
        "l2_mb": 128.0,
        "bw_gbs": 1792.0,
        "rec_envs": 32768,
        "phys_tile": 32768,
        "micro_mb": 32768,
        "precision": "fp8_l0bf16",
        "use_graph": True,
        "igpu_mode": False,
        "notes": "188 SMs, 128 MB L2 cache, 99 KB SMEM/SM, 0 register spills.",
    },
    "rtx_5090": {
        "label": "NVIDIA RTX 5090 Blackwell (sm_120)",
        "backend": "cuda",
        "vram_gb": 32.0,
        "l2_mb": 96.0,
        "bw_gbs": 1792.0,
        "rec_envs": 16384,
        "phys_tile": 32768,
        "micro_mb": 16384,
        "precision": "fp8_l0bf16",
        "use_graph": True,
        "igpu_mode": False,
        "notes": "170 SMs, 96 MB L2, 1.79 TB/s GDDR7 + native FP8 Tensor Cores.",
    },
    "h100": {
        "label": "NVIDIA H100 / H200 Hopper (sm_90)",
        "backend": "cuda",
        "vram_gb": 80.0,
        "l2_mb": 50.0,
        "bw_gbs": 3350.0,
        "rec_envs": 32768,
        "phys_tile": 32768,
        "micro_mb": 16384,
        "precision": "fp8_l0bf16",
        "use_graph": True,
        "igpu_mode": False,
        "notes": "132 SMs, 3.35 TB/s HBM3, Hopper FP8 TN Tensor Cores.",
    },
    "rtx_4090": {
        "label": "NVIDIA RTX 4090 Ada (sm_89)",
        "backend": "cuda",
        "vram_gb": 24.0,
        "l2_mb": 72.0,
        "bw_gbs": 1008.0,
        "rec_envs": 12288,
        "phys_tile": 16384,
        "micro_mb": 16384,
        "precision": "fp8_l0bf16",
        "use_graph": True,
        "igpu_mode": False,
        "notes": "128 SMs + 72 MB L2 absorbs full physics tile + PPO micro-batch.",
    },
    "l4": {
        "label": "NVIDIA L4 Ada (sm_89)",
        "backend": "cuda",
        "vram_gb": 24.0,
        "l2_mb": 48.0,
        "bw_gbs": 300.0,
        "rec_envs": 8192,
        "phys_tile": 8192,
        "micro_mb": 8192,
        "precision": "fp8_l0bf16",
        "use_graph": True,
        "igpu_mode": False,
        "notes": "8192-env tiling saturates 58 SMs (2.2 blks/SM) while staying inside 48 MB L2!",
    },
    "a100": {
        "label": "NVIDIA A100 Ampere (sm_80)",
        "backend": "cuda",
        "vram_gb": 40.0,
        "l2_mb": 40.0,
        "bw_gbs": 1555.0,
        "rec_envs": 16384,
        "phys_tile": 32768,
        "micro_mb": 16384,
        "precision": "bf16",
        "use_graph": True,
        "igpu_mode": False,
        "notes": "108 SMs, 1.56-2.04 TB/s HBM2e, direct 2-byte BF16 Tensor Cores.",
    },
    "t4": {
        "label": "NVIDIA T4 Turing (sm_75)",
        "backend": "cuda",
        "vram_gb": 16.0,
        "l2_mb": 4.0,
        "bw_gbs": 300.0,
        "rec_envs": 8192,
        "phys_tile": 16384,
        "micro_mb": 16384,
        "precision": "bf16",
        "use_graph": True,
        "igpu_mode": False,
        "notes": "Unsplit 8192-env physics (>=3.2 blks/SM) + full-MB FP16 Tensor Cores + CUDA Graphs.",
    },
    "amd_rx_6800s": {
        "label": "AMD RX 6800S RDNA2 (gfx1032)",
        "backend": "rocm",
        "vram_gb": 8.0,
        "l2_mb": 32.0,
        "bw_gbs": 256.0,
        "rec_envs": 4096,
        "phys_tile": 4096,
        "micro_mb": 4096,
        "precision": "bf16",
        "use_graph": True,
        "igpu_mode": False,
        "notes": "32 MB Infinity Cache + Wave32 DPP + native FP16 v_dot2c_f32_f16 (amdhip64_6.dll).",
    },
    "cpu_igpu_amd": {
        "label": "CPU Integrated GPU — AMD Radeon 680M / 780M / 890M APU",
        "backend": "rocm",
        "vram_gb": 8.0,
        "l2_mb": 2.0,
        "bw_gbs": 80.0,
        "rec_envs": 1024,
        "phys_tile": 512,
        "micro_mb": 1024,
        "precision": "bf16",
        "use_graph": True,
        "igpu_mode": True,
        "notes": "iGPU Turbo Mode: 13x branch-slot compression + 512-env L2 tiles bypass DDR5 bottleneck!",
    },
    "apple_silicon": {
        "label": "Apple Silicon UMA — M1 / M2 / M3 / M4 / M5 (Metal 3/4)",
        "backend": "metal",
        "vram_gb": 24.0,
        "l2_mb": 32.0,
        "bw_gbs": 200.0,
        "rec_envs": 2048,
        "phys_tile": 1024,
        "micro_mb": 2048,
        "precision": "bf16",
        "use_graph": False,
        "igpu_mode": False,
        "notes": "Zero-copy shared unified buffers + MPSMatrixMultiplication + simdgroup_half8x8.",
    },
}


# ---------------------------------------------------------------------------
# 1. MJCF Inspector & Compatibility Analyzer (pure stdlib XML + optional MuJoCo)
# ---------------------------------------------------------------------------
def _expand_mjcf_includes(elem: ET.Element, base_dir: Path | None, seen: set[Path], depth: int = 0) -> None:
    """Recursively inline MJCF <include file='...'/> elements for multi-file robot descriptions."""
    if base_dir is None or depth > 8:
        return
    children = list(elem)
    for child in children:
        if child.tag == "include" and "file" in child.attrib:
            inc_path = (base_dir / child.attrib["file"]).resolve()
            if inc_path.is_file() and inc_path not in seen:
                seen.add(inc_path)
                try:
                    inc_root = ET.fromstring(inc_path.read_text(encoding="utf-8", errors="replace"))
                    _expand_mjcf_includes(inc_root, inc_path.parent, seen, depth + 1)
                    idx = list(elem).index(child)
                    elem.remove(child)
                    nodes = list(inc_root) if inc_root.tag in ("mujoco", "mujocoinclude") else [inc_root]
                    for offset, node in enumerate(nodes):
                        elem.insert(idx + offset, node)
                except ET.ParseError:
                    pass
        else:
            _expand_mjcf_includes(child, base_dir, seen, depth + 1)


def _collect_geom_defaults(root: ET.Element) -> dict[str, dict[str, str]]:
    """Collect nested <default class='...'><geom .../></default> attribute inheritance."""
    out: dict[str, dict[str, str]] = {"": {}}

    def walk_def(elem: ET.Element, inherited: dict[str, str]) -> None:
        cur = dict(inherited)
        g = elem.find("geom")
        if g is not None:
            cur.update(g.attrib)
        cls = elem.attrib.get("class", "")
        out[cls] = cur
        for sub in elem.findall("default"):
            walk_def(sub, cur)

    for top in root.findall("default"):
        walk_def(top, {})
    return out


def inspect_mjcf(xml_path: str | Path | None = None, xml_text: str | None = None) -> dict[str, Any]:
    """Analyze a MuJoCo MJCF file for Chrono v2.0 compatibility, compression & VRAM estimates."""
    src_label = str(xml_path) if xml_path else "<inline XML>"
    base_dir: Path | None = None
    seen_files: set[Path] = set()
    if xml_text is None:
        if not xml_path:
            raise ValueError("Provide either xml_path or xml_text")
        p = Path(xml_path)
        if not p.is_absolute():
            cand = REPO_ROOT / p
            if cand.exists():
                p = cand
        if not p.is_file():
            raise FileNotFoundError(f"MJCF file not found: {p}")
        xml_text = p.read_text(encoding="utf-8", errors="replace")
        src_label = str(p)
        base_dir = p.parent.resolve()
        seen_files.add(p.resolve())

    root = ET.fromstring(xml_text)
    _expand_mjcf_includes(root, base_dir, seen_files)
    geom_defaults = _collect_geom_defaults(root)
    model_name = root.attrib.get("model", "unnamed_model")

    # Parse option block
    opt = root.find("option")
    dt = float(opt.attrib.get("timestep", "0.002")) if opt is not None else 0.002
    integrator = opt.attrib.get("integrator", "Euler") if opt is not None else "Euler"

    # Traverse worldbody tree to count bodies, joints, branch junctions, and geoms
    bodies: list[dict[str, Any]] = []
    joint_counts: dict[str, int] = {"free": 0, "hinge": 0, "slide": 0, "ball": 0, "weld": 0}
    geom_counts: dict[str, int] = {"sphere": 0, "capsule": 0, "cylinder": 0, "box": 0, "plane": 0, "mesh": 0, "other": 0}
    collision_meshes: list[str] = []
    unsupported_joints: list[str] = []

    def resolve_geom_attrs(g: ET.Element, parent_class: str) -> dict[str, str]:
        cls = g.attrib.get("class", parent_class)
        attrs = dict(geom_defaults.get(cls, geom_defaults.get("", {})))
        attrs.update(g.attrib)
        return attrs

    world = root.find("worldbody")
    if world is not None:
        for g in world.findall("geom"):
            ga = resolve_geom_attrs(g, world.attrib.get("childclass", ""))
            gt = ga.get("type", "sphere").lower()
            geom_counts[gt if gt in geom_counts else "other"] += 1

        def walk(elem: ET.Element, parent_idx: int, cur_class: str) -> None:
            for child in list(elem):
                if child.tag == "frame":
                    f_class = child.attrib.get("childclass", cur_class)
                    for g in child.findall("geom"):
                        ga = resolve_geom_attrs(g, f_class)
                        gt = ga.get("type", "sphere").lower()
                        geom_counts[gt if gt in geom_counts else "other"] += 1
                    walk(child, parent_idx, f_class)
                    continue
                if child.tag != "body":
                    continue
                b = child
                b_class = b.attrib.get("childclass", cur_class)
                b_idx = len(bodies)
                b_name = b.attrib.get("name", f"body_{b_idx}")
                jnts = list(b.findall("joint")) + list(b.findall("freejoint"))
                if not jnts:
                    joint_counts["weld"] += 1
                    jtypes = ["weld"]
                else:
                    jtypes = []
                    for j in jnts:
                        jt = "free" if j.tag == "freejoint" else j.attrib.get("type", "hinge").lower()
                        jtypes.append(jt)
                        joint_counts[jt if jt in joint_counts else "hinge"] += 1
                        if jt in ("ball", "slide"):
                            unsupported_joints.append(f"{b_name}:{j.attrib.get('name', jt)} ({jt})")
                for g in b.findall("geom"):
                    ga = resolve_geom_attrs(g, b_class)
                    gt = ga.get("type", "sphere").lower()
                    geom_counts[gt if gt in geom_counts else "other"] += 1
                    contype = ga.get("contype", "1")
                    conaff = ga.get("conaffinity", "1")
                    if gt == "mesh" and contype != "0" and conaff != "0":
                        collision_meshes.append(ga.get("name", ga.get("mesh", f"{b_name}_mesh")))
                bodies.append({"idx": b_idx, "name": b_name, "parent": parent_idx, "jtypes": jtypes})
                walk(b, b_idx, b_class)

        walk(world, -1, world.attrib.get("childclass", ""))

    act_elem = root.find("actuator")
    actuators = list(act_elem) if act_elem is not None else []
    nu = len(actuators)
    nb = len(bodies)

    # Compute exact Chrono v1.0 branch-slot compression count (matches chrono_physics_host.cpp)
    branch_set = {0} if nb > 0 else set()
    for bb in range(1, nb):
        pp = bodies[bb]["parent"]
        if pp >= 0 and pp != bb - 1:
            branch_set.add(pp)
    n_br_slots = max(len(branch_set), 1)
    ia_compression = round(nb / n_br_slots, 2) if nb > 0 else 1.0

    # Estimate nq / nv
    nq = joint_counts["free"] * 7 + joint_counts["hinge"] + joint_counts["slide"] + joint_counts["ball"] * 4
    nv = joint_counts["free"] * 6 + joint_counts["hinge"] + joint_counts["slide"] + joint_counts["ball"] * 3

    # Build compatibility diagnostics
    warnings: list[str] = []
    blockers: list[str] = []
    if nb == 0:
        blockers.append("No articulated <body> elements found under <worldbody>.")
    if nb > 128:
        blockers.append(f"Body count nb={nb} exceeds Chrono register-bitmask limit of 128 bodies.")
    if unsupported_joints:
        warnings.append(
            f"{len(unsupported_joints)} ball/slide joint(s) found ({', '.join(unsupported_joints[:4])}). "
            "Replace 3-DoF ball joints with 3 orthogonal hinge joints for exact Featherstone ABA parity."
        )
    if collision_meshes:
        warnings.append(
            f"{len(collision_meshes)} active collision mesh(es) detected ({', '.join(collision_meshes[:4])}). "
            "Set contype='0' conaffinity='0' on visual meshes and add primitive capsule/box/sphere collision proxies."
        )
    if integrator.lower() != "implicitfast":
        warnings.append(
            f"MJCF integrator is '{integrator}'. Chrono matches MuJoCo 4.1.0 'implicitfast' (recommended for stiff PD actuators)."
        )

    # Estimate per-env physics + compressed scratch bytes (v6.0 layout!)
    # Persistent per-env state: qpos + qvel + ctrl + act_force + qfrc_bias + xpos(3*nb) + xquat(4*nb) + ws(4*32)
    # Active tile scratch (branch-compressed): IA(n_br*21) + pA(n_br*6) + acc(n_br*6) + vel(nb*6) + U_aba(nb*15) + con_f(12*32)
    per_env_persist_b = (nq + 2 * nv + 2 * max(nu, 1) + 7 * nb + 160) * 4
    per_env_tile_b = (n_br_slots * 33 + nb * 21 + 12 * 32 + 33) * 4
    per_env_uncomp_b = (nb * 54 + 19 * 32 + 33) * 4

    gpu_estimates = []
    for key, p in GPU_PRESETS.items():
        B = p["rec_envs"]
        tile = min(B, p["phys_tile"])
        phys_mb = (B * per_env_persist_b + tile * per_env_tile_b) / (1024 ** 2)
        active_tile_mb = (tile * per_env_tile_b) / (1024 ** 2)
        fits_l2 = active_tile_mb <= (p["l2_mb"] * 1.25)
        gpu_estimates.append({
            "key": key,
            "label": p["label"],
            "rec_envs": B,
            "phys_tile": tile,
            "est_phys_vram_mb": round(phys_mb, 1),
            "active_tile_mb": round(active_tile_mb, 2),
            "l2_mb": p["l2_mb"],
            "l2_resident": fits_l2,
        })

    status = "BLOCKED" if blockers else ("COMPATIBLE_WITH_NOTES" if warnings else "READY")
    return {
        "source": src_label,
        "model_name": model_name,
        "status": status,
        "nb": nb,
        "nq": nq,
        "nv": nv,
        "nu": nu,
        "dt": dt,
        "integrator": integrator,
        "joint_counts": joint_counts,
        "geom_counts": geom_counts,
        "n_br_slots": n_br_slots,
        "ia_compression_ratio": ia_compression,
        "per_env_tile_kb_v60": round(per_env_tile_b / 1024.0, 2),
        "per_env_tile_kb_uncompressed": round(per_env_uncomp_b / 1024.0, 2),
        "blockers": blockers,
        "warnings": warnings,
        "gpu_estimates": gpu_estimates,
    }


# ---------------------------------------------------------------------------
# 2. Pipeline Translator (PhysX / Newton / rsl_rl / mjlab / Isaac Lab / Gym -> Chrono v2.0)
# ---------------------------------------------------------------------------
def parse_simple_yaml_hints(yaml_text: str) -> dict[str, Any]:
    """Extract common RL/env hyperparams from pasted YAML/Python configs without requiring PyYAML."""
    hints: dict[str, Any] = {}
    if not yaml_text or not yaml_text.strip():
        return hints
    patterns = {
        "num_envs": r"(?:num_envs|nworld)\s*[:=]\s*(\d+)",
        "steps_per_env": r"(?:num_steps_per_env|steps_per_env|horizon_length)\s*[:=]\s*(\d+)",
        "learning_rate": r"(?:learning_rate|lr)\s*[:=]\s*([0-9eE.+-]+)",
        "num_learning_epochs": r"(?:num_learning_epochs|mini_epochs|epochs)\s*[:=]\s*(\d+)",
        "num_mini_batches": r"(?:num_mini_batches|num_minibatches)\s*[:=]\s*(\d+)",
        "clip_param": r"(?:clip_param|clip_range|e_clip)\s*[:=]\s*([0-9.]+)",
        "desired_kl": r"(?:desired_kl|kl_threshold)\s*[:=]\s*([0-9eE.+-]+)",
        "gamma": r"(?:gamma|discount)\s*[:=]\s*([0-9.]+)",
        "lam": r"(?:lam|gae_lambda|tau)\s*[:=]\s*([0-9.]+)",
        "decimation": r"decimation\s*[:=]\s*(\d+)",
    }
    for k, pat in patterns.items():
        m = re.search(pat, yaml_text)
        if m:
            raw = m.group(1)
            try:
                hints[k] = int(raw) if k in ("num_envs", "steps_per_env", "num_learning_epochs", "num_mini_batches", "decimation") else float(raw)
            except ValueError:
                pass
    hm = re.search(r"(?:actor_hidden_dims|hidden_dims)\s*[:=]\s*[\[(]\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*[\])]", yaml_text)
    if hm:
        hints["hidden_dims"] = [int(hm.group(1)), int(hm.group(2)), int(hm.group(3))]
    return hints


def generate_translated_pipeline(req: dict[str, Any]) -> dict[str, Any]:
    """Generate hardware-tuned Chrono v2.0 training script & env vars from user pipeline spec."""
    fw = str(req.get("framework") or req.get("source_framework") or "rsl_rl")
    gpu_key = str(req.get("gpu") or req.get("target_hardware") or "rtx_pro_6000")
    preset = GPU_PRESETS.get(gpu_key, GPU_PRESETS["rtx_pro_6000"])

    hints = parse_simple_yaml_hints(str(req.get("config_text", "")))
    xml_path = str(req.get("xml_path", "path/to/your_robot.xml")).strip() or "path/to/your_robot.xml"
    obs_dim = int(req.get("obs_dim", 48))
    critic_dim = max(int(req.get("critic_dim", obs_dim)), obs_dim)
    act_dim = int(req.get("act_dim", 12))
    hdims = req.get("hidden_dims") or hints.get("hidden_dims") or [256, 256, 128]
    if isinstance(hdims, str):
        hdims = [int(x.strip()) for x in hdims.split(",") if x.strip()][:3]
    while len(hdims) < 3:
        hdims.append(128)
    num_envs = int(req.get("num_envs") or hints.get("num_envs") or preset["rec_envs"])
    steps_per_env = int(req.get("steps_per_env") or hints.get("steps_per_env") or 24)
    decimation = int(req.get("decimation") or hints.get("decimation") or 5)
    lr = float(req.get("learning_rate") or hints.get("learning_rate") or 3e-4)
    epochs = int(req.get("num_learning_epochs") or hints.get("num_learning_epochs") or 5)
    num_mb = int(req.get("num_mini_batches") or hints.get("num_mini_batches") or 4)
    desired_kl = float(req.get("desired_kl") or hints.get("desired_kl") or 0.01)
    clip_param = float(req.get("clip_param") or hints.get("clip_param") or 0.2)
    gamma = float(req.get("gamma") or hints.get("gamma") or 0.99)
    lam = float(req.get("lam") or hints.get("lam") or 0.95)
    precision = str(req.get("precision") or preset["precision"])
    activation = str(req.get("activation") or "elu")
    use_graph = bool(req.get("use_graph", preset["use_graph"]))
    igpu_mode = bool(req.get("igpu_mode", preset["igpu_mode"]))

    env_vars = {
        "CHRONO_USE_GRAPH": "1" if use_graph else "0",
        "CHRONO_PPO_PRECISION": precision,
        "CHRONO_PPO_ACTIVATION": activation,
        "CHRONO_IGPU_MODE": "1" if igpu_mode else "0",
        "CHRONO_PHYS_TILE": str(preset["phys_tile"]),
        "CHRONO_PPO_MICRO_MB": str(preset["micro_mb"]),
    }

    bash_cmd = " ".join(f"{k}={v}" for k, v in env_vars.items()) + " python train_chrono.py"
    ps_cmd = "; ".join(f"$env:{k}='{v}'" for k, v in env_vars.items()) + "; python train_chrono.py"

    checklist_map = {
        "rsl_rl": [
            "Checkpoint schema is 100% compatible with `rsl_rl==5.5.2` (`model_*.pt`).",
            "Pass existing `obs_normalizer` stats cleanly via `ppo.load_checkpoint('model_prev.pt')`.",
            "Replace `OnPolicyRunner.learn()` with the GPU-resident rollout + `ppo.update()` loop below.",
        ],
        "mjlab": [
            "Replaced `mjw.put_model` + `mjw.make_data(nworld=B)` with `extract_mujoco_model` + `ChronoPhysics(B=B)`.",
            "Replaced inner `decimation` loop of `mjw.step` with single C++ `sim.step(1, decimation=decim, pg_iters=16)`.",
            "Hardware L2 cache tiling and branch-slot compression are enabled automatically.",
        ],
        "physx_isaac": [
            "Native zero-dependency PhysX USD importer (`from_physx_usd` / `chrono-convert`) translates `DriveAPI`, `PhysxJointAPI`, `PhysicsMaterialAPI`, and deg->rad limits.",
            "Stribeck static/dynamic friction ratio and Hunt-Crossley restitution map automatically into Chrono `--accurate` `PhysicsConfig`.",
            "Use Chrono Studio Tab 3 (Checkpoint Converter) if importing an existing Isaac Lab `.pt` policy.",
        ],
        "newton": [
            "Native Newton/Warp importer (`from_newton` / `chrono-convert`) ingests `newton.Model`, `newton.ModelBuilder`, `warp.sim.Model`, or JSON exports directly.",
            "Body masses, diagonal inertias, joint axes/limits/drives, and primitive collision shapes convert automatically with zero Warp runtime lock-in.",
            "Pass the returned `pcfg` to `ChronoPhysics(..., physics_config=pcfg)` for matched material restitution and friction.",
        ],
        "isaac_lab": [
            "Import your USD directly with `from_physx_usd('robot.usda')` or `chrono-convert robot.usda --from physx`.",
            "Mapped Isaac PD gains (`stiffness` -> `kp`, `damping` -> `kv`, `effort_limit` -> `forcerange`) and PhysX deg->rad limits.",
            "Use Chrono Studio Tab 3 (Checkpoint Converter) if importing an Isaac Lab `.pt` policy.",
        ],
        "gym": [
            "Vectorized `B` environments run simultaneously inside GPU VRAM with zero Python stepping loop.",
            "Customize `compute_obs_and_reward(state, prev_act)` for your task's observation & reward equations.",
            "Export finished policies to `rsl_rl` `.pt` or fused `.onnx` in Tab 3.",
        ],
    }

    if fw == "physx_isaac" and xml_path.lower().endswith((".usd", ".usda", ".usdc")):
        import_line = "from chrono import ChronoPhysics, ChronoPPO, extract_mujoco_model, from_physx_usd"
        load_block = (
            f'    asset_path = Path(r"{xml_path}")\n'
            f"    hs_model, pcfg, conv_report = from_physx_usd(asset_path)\n"
            f"    print(conv_report.summary())\n"
            f"    mj_model = mujoco.MjModel.from_xml_string(conv_report.mjcf_xml)"
        )
        sim_ctor = f'    sim = ChronoPhysics(hs_model, B=B, backend="{preset["backend"]}", physics_config=pcfg)'
    elif fw == "newton" and xml_path.lower().endswith(".json"):
        import_line = "from chrono import ChronoPhysics, ChronoPPO, extract_mujoco_model, from_newton"
        load_block = (
            f'    asset_path = Path(r"{xml_path}")\n'
            f"    hs_model, pcfg, conv_report = from_newton(asset_path)\n"
            f"    print(conv_report.summary())\n"
            f"    mj_model = mujoco.MjModel.from_xml_string(conv_report.mjcf_xml)"
        )
        sim_ctor = f'    sim = ChronoPhysics(hs_model, B=B, backend="{preset["backend"]}", physics_config=pcfg)'
    else:
        import_line = "from chrono import ChronoPhysics, ChronoPPO, extract_mujoco_model"
        load_block = (
            f'    xml_path = Path(r"{xml_path}")\n'
            f"    mj_model = mujoco.MjModel.from_xml_path(str(xml_path))\n"
            f"    hs_model = extract_mujoco_model(mj_model)"
        )
        sim_ctor = f'    sim = ChronoPhysics(hs_model, B=B, backend="{preset["backend"]}")'

    script = f'''#!/usr/bin/env python3
"""Auto-generated Chrono v2.0 Training Pipeline
Source Framework : {fw}
Target Silicon   : {preset["label"]}
Notes            : {preset["notes"]}
"""

from __future__ import annotations

import os
import time
from pathlib import Path
import mujoco
import numpy as np

# Hardware-tuned Chrono runtime configuration (applied before native library init)
os.environ.setdefault("CHRONO_USE_GRAPH", "{env_vars["CHRONO_USE_GRAPH"]}")
os.environ.setdefault("CHRONO_PPO_PRECISION", "{env_vars["CHRONO_PPO_PRECISION"]}")
os.environ.setdefault("CHRONO_PPO_ACTIVATION", "{env_vars["CHRONO_PPO_ACTIVATION"]}")
os.environ.setdefault("CHRONO_IGPU_MODE", "{env_vars["CHRONO_IGPU_MODE"]}")
os.environ.setdefault("CHRONO_PHYS_TILE", "{env_vars["CHRONO_PHYS_TILE"]}")
os.environ.setdefault("CHRONO_PPO_MICRO_MB", "{env_vars["CHRONO_PPO_MICRO_MB"]}")

{import_line}


def compute_obs_reward_done(state: dict[str, np.ndarray], q0: np.ndarray, prev_act: np.ndarray, obs_dim: int, critic_dim: int):
    """Replace with your task's exact observation, reward, and termination logic.
    Tip: for peak throughput, move this function to PyTorch CUDA tensors (zero-copy `.data_ptr()`)
    or fuse directly into a custom native `.gpu` kernel!
    """
    qpos = state["qpos"]  # (B, nq)
    qvel = state["qvel"]  # (B, nv)
    B = qpos.shape[0]

    raw = np.concatenate([qpos, qvel, prev_act], axis=1)
    obs = np.zeros((B, critic_dim), dtype=np.float32)
    copy_d = min(raw.shape[1], critic_dim)
    obs[:, :copy_d] = raw[:, :copy_d]

    # Example upright / stability reward (replace with your task reward!)
    root_z = qpos[:, 2] if qpos.shape[1] >= 3 else np.zeros((B,), dtype=np.float32)
    target_z = float(q0[2]) if q0.shape[0] >= 3 else 0.5
    rew = np.exp(-4.0 * (root_z - target_z) ** 2) - 0.005 * np.sum(prev_act ** 2, axis=1)
    done = (root_z < 0.35 * target_z).astype(np.float32)
    return obs, rew.astype(np.float32), done


def main() -> None:
{load_block}

    B = {num_envs}
    T = {steps_per_env}
    DECIM = {decimation}
    OBS_DIM = {obs_dim}
    CRITIC_DIM = {critic_dim}
    ACT_DIM = min({act_dim}, max(hs_model.nu, 1))

{sim_ctor}
    ppo = ChronoPPO(
        obs_dim=OBS_DIM,
        critic_dim=CRITIC_DIM,
        act_dim=ACT_DIM,
        hidden_dims=({hdims[0]}, {hdims[1]}, {hdims[2]}),
        num_envs=B,
        steps_per_env=T,
        obs_normalization=True,
        learning_rate={lr},
        gamma={gamma},
        lam={lam},
        clip_param={clip_param},
        num_learning_epochs={epochs},
        num_mini_batches={num_mb},
        desired_kl={desired_kl},
        backend="{preset["backend"]}",
    )
    print(f"[Chrono v2.0] Backend={{sim.backend_name}} | Device={{sim.device_name}} | B={{B}} T={{T}}")

    q0 = mj_model.qpos0.astype(np.float32).copy()
    v0 = np.zeros((hs_model.nv,), dtype=np.float32)
    ctrl = np.zeros((B, max(hs_model.nu, 1)), dtype=np.float32)
    sim.set_state(np.broadcast_to(q0, (B, hs_model.nq)).copy(), np.broadcast_to(v0, (B, hs_model.nv)).copy(), ctrl)

    buf_obs  = np.empty((T, B, CRITIC_DIM), dtype=np.float32)
    buf_act  = np.empty((T, B, ACT_DIM), dtype=np.float32)
    buf_logp = np.empty((T, B), dtype=np.float32)
    buf_mean = np.empty((T, B, ACT_DIM), dtype=np.float32)
    buf_std  = np.empty((T, B, ACT_DIM), dtype=np.float32)
    buf_val  = np.empty((T, B), dtype=np.float32)
    buf_rew  = np.empty((T, B), dtype=np.float32)
    buf_done = np.empty((T, B), dtype=np.float32)

    prev_act = np.zeros((B, ACT_DIM), dtype=np.float32)
    obs, _, _ = compute_obs_reward_done(sim.get_state(), q0, prev_act, OBS_DIM, CRITIC_DIM)

    try:
        for it in range(500):
            t0 = time.perf_counter()
            for t in range(T):
                buf_obs[t] = obs
                out = ppo.act(obs)
                act = np.clip(out["actions"], -1.0, 1.0)
                buf_act[t], buf_logp[t] = out["actions"], out["log_prob"]
                buf_mean[t], buf_std[t], buf_val[t] = out["mean"], out["std"], out["values"]

                ctrl[:, :ACT_DIM] = act
                sim.set_state(None, None, ctrl)
                sim.step(num_steps=1, decimation=DECIM, pg_iters=16, sync=True)
                st = sim.get_state()
                obs, rew, done = compute_obs_reward_done(st, q0, act, OBS_DIM, CRITIC_DIM)
                buf_rew[t], buf_done[t] = rew, done
                prev_act = act

                if np.any(done > 0.5):
                    reset_idx = np.where(done > 0.5)[0]
                    st["qpos"][reset_idx] = q0
                    st["qvel"][reset_idx] = v0
                    sim.set_state(st["qpos"], st["qvel"], None)

            m = ppo.update(buf_obs, buf_act, buf_logp, buf_mean, buf_std, buf_val, buf_rew, buf_done, obs)
            dt_s = time.perf_counter() - t0
            if it % 10 == 0:
                print(
                    f"iter={{it:4d}} | sps={{(B*T)/dt_s:9,.0f}} | rew={{buf_rew.mean():+.3f}} | "
                    f"surr={{m['surr_loss']:+.4f}} | vloss={{m['val_loss']:.4f}} | kl={{m['kl']:.4f}} | lr={{m['lr']:.5f}}"
                )
            if (it + 1) % 100 == 0:
                ppo.save_checkpoint(f"logs/chrono_model_{{it+1}}.pt", iteration=it + 1)
    finally:
        sim.close()
        ppo.close()


if __name__ == "__main__":
    main()
'''
    return {
        "framework": fw,
        "gpu_preset": preset,
        "env_vars": env_vars,
        "bash_cmd": bash_cmd,
        "powershell_cmd": ps_cmd,
        "checklist": checklist_map.get(fw, checklist_map["gym"]),
        "parsed_hints": hints,
        "script": script,
    }


# ---------------------------------------------------------------------------
# 3. Sim2Sim Transfer & Checkpoint Converter (rsl_rl <-> Isaac Lab -> ONNX)
# ---------------------------------------------------------------------------
def inspect_checkpoint(ckpt_path: str | Path) -> dict[str, Any]:
    import torch

    p = Path(ckpt_path)
    if not p.is_absolute() and (REPO_ROOT / p).exists():
        p = REPO_ROOT / p
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {p}")

    raw = torch.load(str(p), map_location="cpu", weights_only=False)
    if not isinstance(raw, dict):
        raise ValueError("Unsupported checkpoint format (expected dict).")

    fmt = "unknown"
    actor_sd = None
    critic_sd = None
    if "actor_state_dict" in raw:
        fmt = "chrono_rsl_rl_v5"
        actor_sd = raw["actor_state_dict"]
        critic_sd = raw.get("critic_state_dict", {})
    elif "model_state_dict" in raw:
        fmt = "rsl_rl_legacy_or_isaac"
        msd = raw["model_state_dict"]
        actor_sd = {k.replace("actor.", "mlp."): v for k, v in msd.items() if k.startswith("actor.")}
        critic_sd = {k.replace("critic.", "mlp."): v for k, v in msd.items() if k.startswith("critic.")}
        if "std" in msd:
            actor_sd["distribution.std_param"] = msd["std"]
    else:
        fmt = "flat_state_dict"
        actor_sd = raw

    layers = []
    if isinstance(actor_sd, dict):
        for k, v in actor_sd.items():
            if hasattr(v, "shape"):
                layers.append({"key": k, "shape": list(v.shape), "dtype": str(v.dtype)})
    has_norm = isinstance(actor_sd, dict) and ("obs_normalizer._mean" in actor_sd)
    return {
        "path": str(p),
        "format": fmt,
        "iteration": raw.get("iter", 0),
        "has_obs_normalizer": has_norm,
        "actor_tensors": layers,
        "critic_tensor_count": len(critic_sd) if isinstance(critic_sd, dict) else 0,
    }


def convert_checkpoint(in_path: str | Path, target_fmt: str, out_path: str | Path, activation: str = "elu") -> dict[str, Any]:
    """Convert checkpoints between Chrono/rsl_rl v5, legacy/Isaac Lab dict, and fused ONNX."""
    import torch
    import torch.nn as nn

    src = Path(in_path)
    if not src.is_absolute() and (REPO_ROOT / src).exists():
        src = REPO_ROOT / src
    dst = Path(out_path)
    if not dst.is_absolute():
        dst = REPO_ROOT / dst
    dst.parent.mkdir(parents=True, exist_ok=True)

    raw = torch.load(str(src), map_location="cpu", weights_only=False)
    if "actor_state_dict" in raw:
        actor_sd = raw["actor_state_dict"]
        critic_sd = raw.get("critic_state_dict", {})
    elif "model_state_dict" in raw:
        msd = raw["model_state_dict"]
        actor_sd = {}
        critic_sd = {}
        for k, v in msd.items():
            if k.startswith("actor."):
                actor_sd["mlp." + k[len("actor."):]] = v
            elif k.startswith("critic."):
                critic_sd["mlp." + k[len("critic."):]] = v
            elif k in ("std", "log_std"):
                actor_sd["distribution.std_param"] = v.exp() if k == "log_std" else v
            elif k.startswith("actor_obs_normalizer."):
                actor_sd["obs_normalizer." + k[len("actor_obs_normalizer."):]] = v
            elif k.startswith("critic_obs_normalizer."):
                critic_sd["obs_normalizer." + k[len("critic_obs_normalizer."):]] = v
    else:
        raise ValueError("Could not locate 'actor_state_dict' or 'model_state_dict' in checkpoint.")

    if target_fmt == "rsl_rl":
        out_ckpt = {
            "actor_state_dict": actor_sd,
            "critic_state_dict": critic_sd,
            "optimizer_state_dict": raw.get("optimizer_state_dict", {"param_groups": [{"lr": 3e-4}]}),
            "iter": int(raw.get("iter", 0)),
            "infos": raw.get("infos"),
        }
        torch.save(out_ckpt, str(dst))
        return {"ok": True, "format": "rsl_rl", "out_path": str(dst), "bytes": dst.stat().st_size}

    if target_fmt == "isaac":
        msd: dict[str, Any] = {}
        for k, v in actor_sd.items():
            if k.startswith("mlp."):
                msd["actor." + k[4:]] = v
            elif k == "distribution.std_param":
                msd["std"] = v
            elif k.startswith("obs_normalizer."):
                msd["actor_obs_normalizer." + k[len("obs_normalizer."):]] = v
        for k, v in critic_sd.items():
            if k.startswith("mlp."):
                msd["critic." + k[4:]] = v
            elif k.startswith("obs_normalizer."):
                msd["critic_obs_normalizer." + k[len("obs_normalizer."):]] = v
        torch.save({"model_state_dict": msd, "iter": int(raw.get("iter", 0))}, str(dst))
        return {"ok": True, "format": "isaac", "out_path": str(dst), "bytes": dst.stat().st_size}

    if target_fmt == "onnx":
        w_keys = sorted(
            [k for k in actor_sd.keys() if k.startswith("mlp.") and k.endswith(".weight")],
            key=lambda s: int(s.split(".")[1]),
        )
        if not w_keys:
            raise ValueError("No mlp.*.weight tensors found in actor_state_dict.")
        act_cls = nn.ReLU if activation.lower() == "relu" else nn.ELU
        mods: list[nn.Module] = []
        for idx, wk in enumerate(w_keys):
            W = actor_sd[wk].float()
            bk = wk[:-7] + ".bias"
            b = actor_sd[bk].float()
            lin = nn.Linear(W.shape[1], W.shape[0])
            with torch.no_grad():
                lin.weight.copy_(W)
                lin.bias.copy_(b)
            mods.append(lin)
            if idx + 1 < len(w_keys):
                mods.append(act_cls())

        mean_t = actor_sd["obs_normalizer._mean"].float().reshape(1, -1) if "obs_normalizer._mean" in actor_sd else None
        std_t = actor_sd["obs_normalizer._std"].float().reshape(1, -1) if "obs_normalizer._std" in actor_sd else None
        in_dim = int(actor_sd[w_keys[0]].shape[1])

        class FusedChronoPolicy(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.net = nn.Sequential(*mods)
                if mean_t is not None and std_t is not None:
                    self.register_buffer("obs_mean", mean_t)
                    self.register_buffer("obs_inv_std", 1.0 / (std_t + 1e-2))
                else:
                    self.obs_mean = None
                    self.obs_inv_std = None

            def forward(self, obs: torch.Tensor) -> torch.Tensor:
                if self.obs_mean is not None:
                    obs = (obs - self.obs_mean) * self.obs_inv_std
                return self.net(obs)

        policy = FusedChronoPolicy().eval()
        dummy = torch.zeros((1, in_dim), dtype=torch.float32)
        export_kwargs: dict[str, Any] = {
            "input_names": ["obs"],
            "output_names": ["actions"],
            "dynamic_axes": {"obs": {0: "batch"}, "actions": {0: "batch"}},
            "opset_version": 17,
        }
        try:
            try:
                torch.onnx.export(policy, dummy, str(dst), dynamo=False, **export_kwargs)
            except TypeError:
                torch.onnx.export(policy, dummy, str(dst), **export_kwargs)
        except Exception as exc:
            if "onnx" in str(exc).lower():
                ts_dst = dst.with_suffix(".torchscript.pt")
                traced = torch.jit.trace(policy, dummy)
                traced.save(str(ts_dst))
                return {
                    "ok": True,
                    "format": "torchscript_fallback",
                    "out_path": str(ts_dst),
                    "in_dim": in_dim,
                    "fused_obs_norm": mean_t is not None,
                    "bytes": ts_dst.stat().st_size,
                    "note": f"ONNX package not installed ({exc}); exported fused TorchScript instead. Run `pip install onnx` for .onnx.",
                }
            raise
        return {"ok": True, "format": "onnx", "out_path": str(dst), "in_dim": in_dim, "fused_obs_norm": mean_t is not None, "bytes": dst.stat().st_size}

    raise ValueError(f"Unknown target format: {target_fmt}")


def generate_sim2sim_script(xml_path: str, ckpt_path: str = "", steps: int = 50, decim: int = 5) -> str:
    return f'''#!/usr/bin/env python3
"""Standalone Sim2Sim Verification Script (Chrono v1.0 <-> MuJoCo 4.1.0)."""
from pathlib import Path
import mujoco
import numpy as np
from chrono import ChronoPhysics, extract_mujoco_model

xml_p = Path(r"{xml_path}")
m = mujoco.MjModel.from_xml_path(str(xml_p))
d = mujoco.MjData(m)
hm = extract_mujoco_model(m)
sim = ChronoPhysics(hm, B=1, backend="auto")

q0 = m.qpos0.astype(np.float32).copy()
v0 = np.zeros((m.nv,), dtype=np.float32)
u0 = np.zeros((max(m.nu, 1),), dtype=np.float32)
d.qpos[:], d.qvel[:] = q0, v0
if m.nu > 0:
    d.ctrl[:] = u0[:m.nu]
sim.set_state(q0[None], v0[None], u0[None])

print(f"Sim2Sim Parity Check on {{xml_p.name}} (backend={{sim.backend_name}}, device={{sim.device_name}})")
for st in range({steps}):
    for _ in range({decim}):
        mujoco.mj_step(m, d)
    sim.step(1, decimation={decim}, pg_iters=16, sync=True)
    hs = sim.get_state()
    if st in (0, 9, {steps - 1}):
        root_mm = float(np.linalg.norm(hs["qpos"][0, :3] - d.qpos[:3]) * 1000.0) if m.nq >= 3 else 0.0
        max_q = float(np.max(np.abs(hs["qpos"][0] - d.qpos)))
        print(f"  step={{st+1:3d}} | root_pos_err={{root_mm:6.3f}} mm | max_qpos_err={{max_q:.5f}} | hs_ncon={{int(hs['ncon'][0])}} mj_ncon={{int(d.ncon)}}")
sim.close()
'''


def run_live_sim2sim_check(xml_path: str, steps: int = 50, decim: int = 5, backend: str = "auto", physics_config=None) -> dict[str, Any]:
    """Run live Chrono <-> MuJoCo 4.1.0 parity if native libs & mujoco are present, else return script."""
    p = Path(xml_path)
    if not p.is_absolute() and (REPO_ROOT / p).exists():
        p = REPO_ROOT / p
    script = generate_sim2sim_script(str(p), steps=steps, decim=decim)
    try:
        import mujoco
        import numpy as np
        from chrono import ChronoPhysics, extract_mujoco_model

        m = mujoco.MjModel.from_xml_path(str(p))
        d = mujoco.MjData(m)
        hm = extract_mujoco_model(m)
        sim = ChronoPhysics(hm, B=1, backend=backend, physics_config=physics_config)
        try:
            q0 = m.qpos0.astype(np.float32).copy()
            v0 = np.zeros((m.nv,), dtype=np.float32)
            u0 = np.zeros((max(m.nu, 1),), dtype=np.float32)
            d.qpos[:], d.qvel[:] = q0, v0
            if m.nu > 0:
                d.ctrl[:] = u0[:m.nu]
            sim.set_state(q0[None], v0[None], u0[None])
            rows = []
            for st in range(steps):
                for _ in range(decim):
                    mujoco.mj_step(m, d)
                sim.step(1, decimation=decim, pg_iters=16, sync=True)
                hs = sim.get_state()
                if st in (0, 4, 9, 24, steps - 1):
                    root_mm = float(np.linalg.norm(hs["qpos"][0, :3] - d.qpos[:3]) * 1000.0) if m.nq >= 3 else 0.0
                    max_q = float(np.max(np.abs(hs["qpos"][0] - d.qpos)))
                    rows.append({
                        "step": st + 1,
                        "root_pos_err_mm": round(root_mm, 3),
                        "max_qpos_err": round(max_q, 5),
                        "hs_ncon": int(hs["ncon"][0]),
                        "mj_ncon": int(d.ncon),
                    })
            return {
                "executed": True,
                "backend": sim.backend_name,
                "device": sim.device_name,
                "rows": rows,
                "script": script,
            }
        finally:
            sim.close()
    except Exception as exc:
        return {
            "executed": False,
            "reason": str(exc),
            "script": script,
        }


# ---------------------------------------------------------------------------
# 4. Single-Page Interactive Web UI (Zero External Dependencies)
# ---------------------------------------------------------------------------
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Chrono Studio v6.0 — Pipeline Translator &amp; Sim2Sim Workbench</title>
<style>
  :root {
    --bg: #0b1020; --panel: #131a2e; --panel2: #1a2340; --border: #263357;
    --text: #e6ecf8; --muted: #93a3c7; --accent: #4f9cff; --accent2: #2dd4bf;
    --warn: #fbbf24; --bad: #f87171; --ok: #34d399;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --sans: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: var(--sans); background: var(--bg); color: var(--text); line-height: 1.5; }
  header {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;
    padding: 16px 28px; background: linear-gradient(90deg, #0f172a, #172554); border-bottom: 1px solid var(--border);
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo {
    width: 38px; height: 38px; border-radius: 10px; display: grid; place-items: center; font-weight: 800;
    background: linear-gradient(135deg, var(--accent), var(--accent2)); color: #081020; font-size: 18px;
  }
  h1 { margin: 0; font-size: 18px; letter-spacing: .2px; }
  .sub { font-size: 12px; color: var(--muted); }
  .pill { font-size: 12px; padding: 4px 10px; border-radius: 999px; background: var(--panel2); border: 1px solid var(--border); color: var(--accent2); }
  nav { display: flex; gap: 8px; padding: 14px 28px 0; border-bottom: 1px solid var(--border); background: #0e1528; }
  .tab {
    padding: 10px 18px; border: 1px solid transparent; border-bottom: none; border-radius: 10px 10px 0 0;
    background: transparent; color: var(--muted); cursor: pointer; font-weight: 600; font-size: 14px;
  }
  .tab.active { background: var(--panel); color: var(--text); border-color: var(--border); }
  main { max-width: 1280px; margin: 22px auto; padding: 0 24px 60px; }
  .view { display: none; }
  .view.active { display: block; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
  @media (max-width: 920px) { .grid2 { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 20px; margin-bottom: 18px; }
  .card h2 { margin: 0 0 12px; font-size: 16px; }
  label { display: block; font-size: 12px; color: var(--muted); margin: 10px 0 4px; font-weight: 600; text-transform: uppercase; letter-spacing: .4px; }
  input, select, textarea {
    width: 100%; padding: 9px 12px; border-radius: 8px; border: 1px solid var(--border);
    background: #0c1224; color: var(--text); font-family: var(--sans); font-size: 13px;
  }
  textarea { font-family: var(--mono); min-height: 110px; resize: vertical; }
  .row { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px; }
  button.btn {
    margin-top: 14px; padding: 10px 18px; border: none; border-radius: 9px; cursor: pointer;
    background: linear-gradient(135deg, var(--accent), #3b82f6); color: #fff; font-weight: 700; font-size: 13px;
  }
  button.btn.sec { background: var(--panel2); border: 1px solid var(--border); color: var(--text); }
  button.btn:hover { filter: brightness(1.08); }
  pre {
    background: #070b16; border: 1px solid var(--border); border-radius: 10px; padding: 14px;
    overflow: auto; font-family: var(--mono); font-size: 12px; max-height: 460px; white-space: pre;
  }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 10px; margin: 12px 0; }
  .kpi { background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
  .kpi .v { font-size: 20px; font-weight: 800; color: var(--accent2); }
  .kpi .k { font-size: 11px; color: var(--muted); text-transform: uppercase; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 10px; }
  th, td { text-align: left; padding: 7px 9px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-size: 11px; text-transform: uppercase; }
  .badge { padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }
  .b-ok { background: rgba(52,211,153,.15); color: var(--ok); }
  .b-warn { background: rgba(251,191,36,.15); color: var(--warn); }
  .b-bad { background: rgba(248,113,113,.15); color: var(--bad); }
  ul.notes { margin: 8px 0 0 18px; padding: 0; font-size: 13px; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="logo">CH</div>
    <div>
      <h1>Chrono Studio <span style="color:var(--accent2)">v2.0</span></h1>
      <div class="sub">Zero-Memcpy GPU Physics + PPO &bull; Multi-Sim Converter &bull; Sim2Sim Transfer Workbench (MITNC-1.0)</div>
    </div>
  </div>
  <div class="pill" id="sysPill">CUDA &bull; ROCm &bull; Metal &bull; CPU iGPU Turbo Ready</div>
</header>

<nav>
  <button class="tab active" onclick="showTab('tab1', this)">1. MJCF Inspector</button>
  <button class="tab" onclick="showTab('tab2', this)">2. Pipeline Translator</button>
  <button class="tab" onclick="showTab('tab3', this)">3. Sim2Sim &amp; Checkpoints</button>
</nav>

<main>
  <!-- TAB 1: MJCF INSPECTOR -->
  <section id="tab1" class="view active">
    <div class="grid2">
      <div class="card">
        <h2>Inspect MuJoCo MJCF Robot</h2>
        <label>MJCF File Path (relative to repo or absolute)</label>
        <input id="mjPath" value="path/to/your_robot.xml" />
        <label>Or Paste Inline MJCF XML (optional — overrides path)</label>
        <textarea id="mjXml" placeholder="Leave blank to read file path above, or paste <mujoco>...</mujoco>"></textarea>
        <div style="display:flex; gap:8px; flex-wrap:wrap">
          <button class="btn" onclick="runInspect()">Analyze MJCF</button>
          <button class="btn sec" onclick="loadSampleQuad()">Load Sample Quadruped</button>
        </div>
      </div>
      <div class="card" id="mjOutCard">
        <h2>Compatibility &amp; v2.0 Compression Report</h2>
        <div id="mjOut" style="color:var(--muted)">Click <b>Analyze MJCF</b> to inspect bodies, joints, branch-slot compression ratio, and L2 cache residency across all GPUs.</div>
      </div>
    </div>
  </section>

  <!-- TAB 2: PIPELINE TRANSLATOR -->
  <section id="tab2" class="view">
    <div class="grid2">
      <div class="card">
        <h2>Translate Training Pipeline &rarr; Chrono v2.0</h2>
        <div class="row">
          <div>
            <label>Source Framework / Simulator</label>
            <select id="trFw">
              <option value="physx_isaac">NVIDIA PhysX / Isaac Sim / Isaac Lab (USD)</option>
              <option value="newton">Newton / NVIDIA Warp (Model / ModelBuilder)</option>
              <option value="rsl_rl">rsl_rl (OnPolicyRunner)</option>
              <option value="mjlab">mjlab / mujoco-warp</option>
              <option value="isaac_lab">Isaac Lab / Isaac Gym</option>
              <option value="gym">Gymnasium / Custom</option>
            </select>
          </div>
          <div>
            <label>Target GPU / iGPU Architecture</label>
            <select id="trGpu"></select>
          </div>
        </div>
        <label>Robot MJCF Path</label>
        <input id="trXml" value="path/to/your_robot.xml" />
        <div class="row">
          <div><label>Obs Dim</label><input id="trObs" type="number" value="48" /></div>
          <div><label>Critic Dim</label><input id="trCrit" type="number" value="48" /></div>
          <div><label>Act Dim</label><input id="trAct" type="number" value="12" /></div>
          <div><label>Hidden Dims</label><input id="trHid" value="256,256,128" /></div>
        </div>
        <div class="row">
          <div><label>Num Envs (blank = auto)</label><input id="trEnvs" type="number" placeholder="auto" /></div>
          <div><label>Decimation</label><input id="trDecim" type="number" value="5" /></div>
          <div>
            <label>Precision</label>
            <select id="trPrec">
              <option value="">Auto (GPU Optimal)</option>
              <option value="bf16">BF16 / Direct FP16</option>
              <option value="fp8_l0bf16">FP8 Hybrid (fp8_l0bf16)</option>
              <option value="fp8_e4m3">FP8 Full E4M3</option>
            </select>
          </div>
          <div>
            <label>Activation</label>
            <select id="trActFn">
              <option value="elu">ELU (rsl_rl default)</option>
              <option value="relu">ReLU (cuBLASLt RELU_BIAS)</option>
            </select>
          </div>
        </div>
        <label>Optional: Paste Existing YAML / Config (auto-extracts hyperparams)</label>
        <textarea id="trCfg" placeholder="learning_rate: 3e-4&#10;num_learning_epochs: 5&#10;num_mini_batches: 4&#10;desired_kl: 0.01"></textarea>
        <div style="display:flex; gap:8px; flex-wrap:wrap">
          <button class="btn" onclick="runTranslate()">Generate Chrono Pipeline</button>
          <button class="btn sec" onclick="downloadScript()">Download train_chrono.py</button>
        </div>
      </div>

      <div class="card">
        <h2>Generated Launch Command &amp; Script</h2>
        <div id="trMeta" style="color:var(--muted); margin-bottom:10px">Configure your pipeline on the left and click <b>Generate Chrono Pipeline</b>.</div>
        <label>Linux / macOS / Colab Launch</label>
        <pre id="trBash" style="max-height:70px"># waiting...</pre>
        <label>Windows PowerShell Launch</label>
        <pre id="trPs" style="max-height:70px"># waiting...</pre>
        <label>Generated train_chrono.py</label>
        <pre id="trScript"># waiting...</pre>
      </div>
    </div>
  </section>

  <!-- TAB 3: SIM2SIM & CHECKPOINTS -->
  <section id="tab3" class="view">
    <div class="grid2">
      <div class="card">
        <h2>Checkpoint Converter (Chrono &harr; PyTorch &rarr; ONNX)</h2>
        <label>Input Checkpoint Path (.pt)</label>
        <input id="ckIn" value="checkpoints/model_100.pt" />
        <div class="row">
          <div>
            <label>Target Format</label>
            <select id="ckFmt">
              <option value="onnx">Fused ONNX (ObsNorm + Actor MLP)</option>
              <option value="rsl_rl">Chrono / rsl_rl v5 (.pt)</option>
              <option value="isaac">Isaac Lab / Legacy rsl_rl (.pt)</option>
            </select>
          </div>
          <div>
            <label>Output File Path</label>
            <input id="ckOut" value="logs/exported_policy.onnx" />
          </div>
        </div>
        <div style="display:flex; gap:8px; flex-wrap:wrap">
          <button class="btn sec" onclick="runInspectCkpt()">Inspect .pt</button>
          <button class="btn" onclick="runConvertCkpt()">Convert / Export</button>
        </div>
        <pre id="ckOutPre" style="margin-top:12px; max-height:220px"># checkpoint output...</pre>
      </div>

      <div class="card">
        <h2>Sim2Sim Transfer Staging (Chrono &harr; MuJoCo 4.1.0)</h2>
        <label>Robot MJCF Path</label>
        <input id="s2sXml" value="path/to/your_robot.xml" />
        <div class="row">
          <div><label>Control Steps</label><input id="s2sSteps" type="number" value="50" /></div>
          <div><label>Decimation</label><input id="s2sDecim" type="number" value="5" /></div>
          <div>
            <label>Backend</label>
            <select id="s2sBack">
              <option value="auto">Auto</option>
              <option value="cuda">CUDA</option>
              <option value="rocm">ROCm</option>
              <option value="metal">Metal</option>
            </select>
          </div>
        </div>
        <button class="btn" onclick="runSim2Sim()">Stage &amp; Verify Sim2Sim Parity</button>
        <div id="s2sRes" style="margin-top:12px; color:var(--muted)">Runs open-loop trajectory parity against MuJoCo 4.1.0 and generates a portable verification script.</div>
        <pre id="s2sScript" style="margin-top:10px; max-height:240px"># generated sim2sim script...</pre>
      </div>
    </div>
  </section>
</main>

<script>
const SAMPLE_QUAD = `<mujoco model="sample_quadruped">
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1"/>
    <body name="trunk" pos="0 0 0.42"><freejoint name="root"/>
      <geom type="box" size="0.18 0.10 0.06"/>
      <body name="fl_hip" pos="0.18 0.10 0"><joint name="fl_h" type="hinge" axis="1 0 0"/>
        <body name="fl_thigh" pos="0 0.05 0"><joint name="fl_t" type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0 0 -0.2" size="0.025"/>
          <body name="fl_calf" pos="0 0 -0.2"><joint name="fl_c" type="hinge" axis="0 1 0"/><geom type="sphere" pos="0 0 -0.2" size="0.025"/></body>
        </body>
      </body>
      <body name="fr_hip" pos="0.18 -0.10 0"><joint name="fr_h" type="hinge" axis="1 0 0"/>
        <body name="fr_thigh" pos="0 -0.05 0"><joint name="fr_t" type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0 0 -0.2" size="0.025"/>
          <body name="fr_calf" pos="0 0 -0.2"><joint name="fr_c" type="hinge" axis="0 1 0"/><geom type="sphere" pos="0 0 -0.2" size="0.025"/></body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position joint="fl_h" kp="40" kv="2"/><position joint="fl_t" kp="40" kv="2"/><position joint="fl_c" kp="40" kv="2"/>
    <position joint="fr_h" kp="40" kv="2"/><position joint="fr_t" kp="40" kv="2"/><position joint="fr_c" kp="40" kv="2"/>
  </actuator>
</mujoco>`;

let lastScript = "";

function showTab(id, btn) {
  document.querySelectorAll('.view').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(el => el.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}

async function api(path, body) {
  const res = await fetch(path, {
    method: body ? 'POST' : 'GET',
    headers: { 'Content-Type': 'application/json' },
    body: body ? JSON.stringify(body) : undefined,
  });
  return await res.json();
}

async function init() {
  const meta = await api('/api/presets');
  const sel = document.getElementById('trGpu');
  sel.innerHTML = '';
  for (const [k, v] of Object.entries(meta.presets)) {
    const opt = document.createElement('option');
    opt.value = k;
    opt.textContent = v.label;
    sel.appendChild(opt);
  }
  runInspect();
}

function loadSampleQuad() {
  document.getElementById('mjXml').value = SAMPLE_QUAD;
  runInspect();
}

async function runInspect() {
  const xml_text = document.getElementById('mjXml').value.trim();
  const xml_path = document.getElementById('mjPath').value.trim();
  const r = await api('/api/inspect', xml_text ? { xml_text } : { xml_path });
  const el = document.getElementById('mjOut');
  if (r.error) { el.innerHTML = `<span class="badge b-bad">ERROR</span> ${r.error}`; return; }
  const bcls = r.status === 'READY' ? 'b-ok' : (r.status === 'BLOCKED' ? 'b-bad' : 'b-warn');
  let html = `<div style="margin-bottom:8px"><span class="badge ${bcls}">${r.status}</span> <b>${r.model_name}</b> (dt=${r.dt}s, integrator=${r.integrator})</div>`;
  html += `<div class="kpis">
    <div class="kpi"><div class="v">${r.nb}</div><div class="k">Bodies (max 128)</div></div>
    <div class="kpi"><div class="v">${r.nq} / ${r.nv}</div><div class="k">nq / nv</div></div>
    <div class="kpi"><div class="v">${r.nu}</div><div class="k">Actuators</div></div>
    <div class="kpi"><div class="v">${r.ia_compression_ratio}&times;</div><div class="k">Branch Compression (${r.n_br_slots} slots)</div></div>
  </div>`;
  if (r.blockers.length) html += `<ul class="notes" style="color:var(--bad)">` + r.blockers.map(x => `<li>${x}</li>`).join('') + `</ul>`;
  if (r.warnings.length) html += `<ul class="notes" style="color:var(--warn)">` + r.warnings.map(x => `<li>${x}</li>`).join('') + `</ul>`;
  html += `<table><thead><tr><th>Target Silicon</th><th>Rec. B</th><th>Tile</th><th>Tile MB</th><th>L2 MB</th><th>L2 Fit</th></tr></thead><tbody>`;
  for (const g of r.gpu_estimates) {
    html += `<tr><td>${g.label}</td><td>${g.rec_envs.toLocaleString()}</td><td>${g.phys_tile.toLocaleString()}</td><td>${g.active_tile_mb}</td><td>${g.l2_mb}</td><td><span class="badge ${g.l2_resident ? 'b-ok':'b-warn'}">${g.l2_resident ? 'L2-HOT':'STREAM'}</span></td></tr>`;
  }
  html += `</tbody></table>`;
  el.innerHTML = html;
}

async function runTranslate() {
  const payload = {
    framework: document.getElementById('trFw').value,
    gpu: document.getElementById('trGpu').value,
    xml_path: document.getElementById('trXml').value,
    obs_dim: parseInt(document.getElementById('trObs').value || '48', 10),
    critic_dim: parseInt(document.getElementById('trCrit').value || '48', 10),
    act_dim: parseInt(document.getElementById('trAct').value || '12', 10),
    hidden_dims: document.getElementById('trHid').value,
    num_envs: document.getElementById('trEnvs').value ? parseInt(document.getElementById('trEnvs').value, 10) : null,
    decimation: parseInt(document.getElementById('trDecim').value || '5', 10),
    precision: document.getElementById('trPrec').value || null,
    activation: document.getElementById('trActFn').value,
    config_text: document.getElementById('trCfg').value,
  };
  const r = await api('/api/translate', payload);
  if (r.error) { document.getElementById('trMeta').textContent = 'Error: ' + r.error; return; }
  lastScript = r.script;
  document.getElementById('trMeta').innerHTML =
    `<b>${r.gpu_preset.label}</b> &mdash; ${r.gpu_preset.notes}` +
    `<ul class="notes">` + r.checklist.map(x => `<li>${x}</li>`).join('') + `</ul>`;
  document.getElementById('trBash').textContent = r.bash_cmd;
  document.getElementById('trPs').textContent = r.powershell_cmd;
  document.getElementById('trScript').textContent = r.script;
}

function downloadScript() {
  if (!lastScript) { alert('Generate a pipeline first!'); return; }
  const blob = new Blob([lastScript], { type: 'text/x-python' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'train_chrono.py';
  a.click();
}

async function runInspectCkpt() {
  const r = await api('/api/inspect_ckpt', { path: document.getElementById('ckIn').value });
  document.getElementById('ckOutPre').textContent = JSON.stringify(r, null, 2);
}

async function runConvertCkpt() {
  const r = await api('/api/convert_ckpt', {
    in_path: document.getElementById('ckIn').value,
    target_fmt: document.getElementById('ckFmt').value,
    out_path: document.getElementById('ckOut').value,
  });
  document.getElementById('ckOutPre').textContent = JSON.stringify(r, null, 2);
}

async function runSim2Sim() {
  const r = await api('/api/sim2sim', {
    xml_path: document.getElementById('s2sXml').value,
    steps: parseInt(document.getElementById('s2sSteps').value || '50', 10),
    decim: parseInt(document.getElementById('s2sDecim').value || '5', 10),
    backend: document.getElementById('s2sBack').value,
  });
  const el = document.getElementById('s2sRes');
  if (r.executed) {
    let html = `<span class="badge b-ok">LIVE PARITY PASSED</span> ${r.backend} / ${r.device}<table><thead><tr><th>Step</th><th>Root Err (mm)</th><th>Max qpos Err</th><th>Chrono ncon</th><th>MuJoCo ncon</th></tr></thead><tbody>`;
    for (const row of r.rows) {
      html += `<tr><td>${row.step}</td><td>${row.root_pos_err_mm}</td><td>${row.max_qpos_err}</td><td>${row.hs_ncon}</td><td>${row.mj_ncon}</td></tr>`;
    }
    html += `</tbody></table>`;
    el.innerHTML = html;
  } else {
    el.innerHTML = `<span class="badge b-warn">SCRIPT STAGED</span> Live check skipped on this host (${r.reason || r.error}). Run the generated script below on your GPU machine:`;
  }
  document.getElementById('s2sScript').textContent = r.script || '';
}

init();
</script>
</body>
</html>
"""


class StudioHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return  # quiet loopback logs

    def _send_json(self, obj: dict[str, Any], status: int = 200) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if self.path == "/api/presets":
            self._send_json({"presets": GPU_PRESETS})
            return
        self._send_json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        try:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
            if self.path == "/api/inspect":
                self._send_json(inspect_mjcf(body.get("xml_path"), body.get("xml_text")))
            elif self.path == "/api/translate":
                self._send_json(generate_translated_pipeline(body))
            elif self.path == "/api/inspect_ckpt":
                self._send_json(inspect_checkpoint(body["path"]))
            elif self.path == "/api/convert_ckpt":
                self._send_json(convert_checkpoint(body["in_path"], body["target_fmt"], body["out_path"]))
            elif self.path == "/api/sim2sim":
                self._send_json(run_live_sim2sim_check(body["xml_path"], int(body.get("steps", 50)), int(body.get("decim", 5)), str(body.get("backend", "auto"))))
            else:
                self._send_json({"error": "unknown endpoint"}, 404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, 400)


def main() -> None:
    ap = argparse.ArgumentParser(description="Chrono Studio v2.0 (GUI & CLI)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--inspect", type=str, default="", help="CLI: inspect MJCF/PhysX USD/Newton JSON/URDF/SDF robot file and print JSON report")
    ap.add_argument("--translate", action="store_true", help="CLI: generate translated Chrono pipeline")
    ap.add_argument("--framework", type=str, default="rsl_rl", choices=["rsl_rl", "mjlab", "physx_isaac", "newton", "isaac_lab", "gym"])
    ap.add_argument("--gpu", type=str, default="rtx_pro_6000", choices=list(GPU_PRESETS.keys()))
    ap.add_argument("--xml", type=str, default="path/to/your_robot.xml")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--convert-ckpt", type=str, default="", help="CLI: input .pt checkpoint path")
    ap.add_argument("--to", type=str, default="onnx", choices=["onnx", "rsl_rl", "isaac"])
    ap.add_argument("--sim2sim-check", type=str, default="", help="CLI: run live Sim2Sim parity check on MJCF")
    ap.add_argument("--fit-motor-data", type=str, default="", help="CLI: fit realistic motor characterization from real bench CSV")
    from chrono.physics_config import add_physics_mode_args, physics_config_from_args
    add_physics_mode_args(ap)
    args = ap.parse_args()
    pcfg = physics_config_from_args(args)

    if args.fit_motor_data:
        from dataclasses import asdict
        from chrono.characterization import fit_motor_characterization_from_csv
        act, diag = fit_motor_characterization_from_csv(args.fit_motor_data)
        res = {"actuator": asdict(act), "fit_diagnostics": diag, "physics_mode": pcfg.mode}
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2))
        return
    if args.inspect:
        insp_path = Path(args.inspect)
        if insp_path.suffix.lower() in (".urdf", ".sdf", ".usda", ".usd", ".usdc", ".json"):
            import tempfile
            from chrono.importers import convert_to_mjcf
            ext = insp_path.suffix.lower()
            xml_txt, conv_cfg, conv_meta = convert_to_mjcf(insp_path)
            with tempfile.TemporaryDirectory() as td:
                tmp_xml = Path(td) / f"{insp_path.stem}.xml"
                tmp_xml.write_text(xml_txt, encoding="utf-8")
                rep = inspect_mjcf(str(tmp_xml))
                rep["source_format"] = ext.lstrip(".")
                rep["mapped_features"] = conv_meta["mapped_features"]
                rep["conversion_warnings"] = conv_meta["warnings"]
                rep["physics_mode"] = conv_cfg.mode if pcfg.mode == "light" else pcfg.mode
                print(json.dumps(rep, indent=2))
                return
        rep = inspect_mjcf(args.inspect)
        rep["physics_mode"] = pcfg.mode
        print(json.dumps(rep, indent=2))
        return
    if args.translate:
        res = generate_translated_pipeline({"framework": args.framework, "gpu": args.gpu, "xml_path": args.xml})
        if args.out:
            Path(args.out).write_text(res["script"], encoding="utf-8")
            print(f"Wrote {args.out}\nLaunch: {res['bash_cmd']}")
        else:
            print(res["script"])
        return
    if args.convert_ckpt:
        out_p = args.out or f"converted_policy.{ 'onnx' if args.to == 'onnx' else 'pt' }"
        print(json.dumps(convert_checkpoint(args.convert_ckpt, args.to, out_p), indent=2))
        return
    if args.sim2sim_check:
        print(json.dumps(run_live_sim2sim_check(args.sim2sim_check, physics_config=pcfg), indent=2))
        return

    url = f"http://127.0.0.1:{args.port}"
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", args.port), StudioHandler) as httpd:
        print(f"Chrono Studio ({pcfg.mode} mode) running at {url} (Ctrl+C to stop)", flush=True)
        if not args.no_browser:
            threading.Timer(0.6, lambda: webbrowser.open(url)).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nChrono Studio stopped.")


if __name__ == "__main__":
    main()
