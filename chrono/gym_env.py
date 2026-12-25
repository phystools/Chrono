"""Gymnasium-compatible vectorized GPU RL environment & built-in starter robots for Chrono.

Provides zero-friction 3-line RL onboarding:

    from chrono import make_env
    env = make_env("quadruped", num_envs=4096, mode="accurate", dr=True)
    obs, info = env.reset()
    obs, rew, term, trunc, info = env.step(actions)

Works seamlessly whether or not `gymnasium` is installed (exposes standard
`observation_space` / `action_space` when `gymnasium` is available, and lightweight
array-shape descriptors otherwise).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .characterization import load_robot_model
from .domain_randomization import ChronoDR, DRConfig
from .model_extractor import ChronoModelData, extract_mujoco_model
from .physics import ChronoPhysics
from .physics_config import PhysicsConfig, PhysicsMode


QUADRUPED_STARTER_XML = """<mujoco model="chrono_quadruped">
  <compiler angle="radian"/>
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="10 10 0.1" friction="1.0 0.005 0.0001"/>
    <body name="trunk" pos="0 0 0.42">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="6.0" diaginertia="0.08 0.12 0.14"/>
      <geom name="trunk_box" type="box" size="0.18 0.10 0.06"/>
      <body name="fl_hip" pos="0.18 0.10 0"><inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>
        <joint name="fl_hip_j" type="hinge" axis="1 0 0" range="-0.8 0.8" damping="0.5" armature="0.01"/>
        <body name="fl_thigh" pos="0 0.05 0"><inertial pos="0 0 -0.1" mass="0.8" diaginertia="0.005 0.005 0.002"/>
          <joint name="fl_thigh_j" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="0.5" armature="0.01"/>
          <geom name="fl_t_g" type="capsule" fromto="0 0 0 0 0 -0.20" size="0.025"/>
          <body name="fl_calf" pos="0 0 -0.20"><inertial pos="0 0 -0.1" mass="0.4" diaginertia="0.003 0.003 0.001"/>
            <joint name="fl_calf_j" type="hinge" axis="0 1 0" range="-2.5 -0.3" damping="0.3" armature="0.01"/>
            <geom name="fl_c_g" type="capsule" fromto="0 0 0 0 0 -0.20" size="0.02"/>
            <geom name="fl_foot" type="sphere" pos="0 0 -0.20" size="0.025"/>
          </body></body></body>
      <body name="fr_hip" pos="0.18 -0.10 0"><inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>
        <joint name="fr_hip_j" type="hinge" axis="1 0 0" range="-0.8 0.8" damping="0.5" armature="0.01"/>
        <body name="fr_thigh" pos="0 -0.05 0"><inertial pos="0 0 -0.1" mass="0.8" diaginertia="0.005 0.005 0.002"/>
          <joint name="fr_thigh_j" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="0.5" armature="0.01"/>
          <geom name="fr_t_g" type="capsule" fromto="0 0 0 0 0 -0.20" size="0.025"/>
          <body name="fr_calf" pos="0 0 -0.20"><inertial pos="0 0 -0.1" mass="0.4" diaginertia="0.003 0.003 0.001"/>
            <joint name="fr_calf_j" type="hinge" axis="0 1 0" range="-2.5 -0.3" damping="0.3" armature="0.01"/>
            <geom name="fr_c_g" type="capsule" fromto="0 0 0 0 0 -0.20" size="0.02"/>
            <geom name="fr_foot" type="sphere" pos="0 0 -0.20" size="0.025"/>
          </body></body></body>
      <body name="rl_hip" pos="-0.18 0.10 0"><inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>
        <joint name="rl_hip_j" type="hinge" axis="1 0 0" range="-0.8 0.8" damping="0.5" armature="0.01"/>
        <body name="rl_thigh" pos="0 0.05 0"><inertial pos="0 0 -0.1" mass="0.8" diaginertia="0.005 0.005 0.002"/>
          <joint name="rl_thigh_j" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="0.5" armature="0.01"/>
          <geom name="rl_t_g" type="capsule" fromto="0 0 0 0 0 -0.20" size="0.025"/>
          <body name="rl_calf" pos="0 0 -0.20"><inertial pos="0 0 -0.1" mass="0.4" diaginertia="0.003 0.003 0.001"/>
            <joint name="rl_calf_j" type="hinge" axis="0 1 0" range="-2.5 -0.3" damping="0.3" armature="0.01"/>
            <geom name="rl_c_g" type="capsule" fromto="0 0 0 0 0 -0.20" size="0.02"/>
            <geom name="rl_foot" type="sphere" pos="0 0 -0.20" size="0.025"/>
          </body></body></body>
      <body name="rr_hip" pos="-0.18 -0.10 0"><inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>
        <joint name="rr_hip_j" type="hinge" axis="1 0 0" range="-0.8 0.8" damping="0.5" armature="0.01"/>
        <body name="rr_thigh" pos="0 -0.05 0"><inertial pos="0 0 -0.1" mass="0.8" diaginertia="0.005 0.005 0.002"/>
          <joint name="rr_thigh_j" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="0.5" armature="0.01"/>
          <geom name="rr_t_g" type="capsule" fromto="0 0 0 0 0 -0.20" size="0.025"/>
          <body name="rr_calf" pos="0 0 -0.20"><inertial pos="0 0 -0.1" mass="0.4" diaginertia="0.003 0.003 0.001"/>
            <joint name="rr_calf_j" type="hinge" axis="0 1 0" range="-2.5 -0.3" damping="0.3" armature="0.01"/>
            <geom name="rr_c_g" type="capsule" fromto="0 0 0 0 0 -0.20" size="0.02"/>
            <geom name="rr_foot" type="sphere" pos="0 0 -0.20" size="0.025"/>
          </body></body></body>
    </body>
  </worldbody>
  <actuator>
    <position name="a0" joint="fl_hip_j" kp="40" kv="2" forcerange="-30 30"/>
    <position name="a1" joint="fl_thigh_j" kp="40" kv="2" forcerange="-30 30"/>
    <position name="a2" joint="fl_calf_j" kp="40" kv="2" forcerange="-30 30"/>
    <position name="a3" joint="fr_hip_j" kp="40" kv="2" forcerange="-30 30"/>
    <position name="a4" joint="fr_thigh_j" kp="40" kv="2" forcerange="-30 30"/>
    <position name="a5" joint="fr_calf_j" kp="40" kv="2" forcerange="-30 30"/>
    <position name="a6" joint="rl_hip_j" kp="40" kv="2" forcerange="-30 30"/>
    <position name="a7" joint="rl_thigh_j" kp="40" kv="2" forcerange="-30 30"/>
    <position name="a8" joint="rl_calf_j" kp="40" kv="2" forcerange="-30 30"/>
    <position name="a9" joint="rr_hip_j" kp="40" kv="2" forcerange="-30 30"/>
    <position name="a10" joint="rr_thigh_j" kp="40" kv="2" forcerange="-30 30"/>
    <position name="a11" joint="rr_calf_j" kp="40" kv="2" forcerange="-30 30"/>
  </actuator>
</mujoco>
"""

FIXED_ARM_STARTER_XML = """<mujoco model="chrono_fixed_arm">
  <compiler angle="radian"/>
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.8 0.005 0.0001"/>
    <body name="base" pos="0 0 0.50">
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="base_g" type="cylinder" size="0.06 0.05"/>
      <body name="link1" pos="0 0 0.06"><inertial pos="0 0 0.12" mass="1.0" diaginertia="0.01 0.01 0.003"/>
        <joint name="j1" type="hinge" axis="0 0 1" range="-2.8 2.8" damping="0.4" armature="0.01"/>
        <geom name="l1_g" type="capsule" fromto="0 0 0 0 0 0.24" size="0.03"/>
        <body name="link2" pos="0 0 0.24"><inertial pos="0 0 0.12" mass="0.8" diaginertia="0.008 0.008 0.002"/>
          <joint name="j2" type="hinge" axis="0 1 0" range="-2.0 2.0" damping="0.4" armature="0.01"/>
          <geom name="l2_g" type="capsule" fromto="0 0 0 0 0 0.24" size="0.025"/>
          <body name="link3" pos="0 0 0.24"><inertial pos="0 0 0.10" mass="0.5" diaginertia="0.004 0.004 0.001"/>
            <joint name="j3" type="hinge" axis="0 1 0" range="-2.2 2.2" damping="0.3" armature="0.01"/>
            <geom name="l3_g" type="capsule" fromto="0 0 0 0 0 0.20" size="0.02"/>
            <geom name="ee_tip" type="sphere" pos="0 0 0.20" size="0.025"/>
          </body></body></body>
    </body>
  </worldbody>
  <actuator>
    <position name="a0" joint="j1" kp="35" kv="2" forcerange="-25 25"/>
    <position name="a1" joint="j2" kp="35" kv="2" forcerange="-25 25"/>
    <position name="a2" joint="j3" kp="25" kv="1.5" forcerange="-20 20"/>
  </actuator>
</mujoco>
"""

BUILTIN_ROBOTS: dict[str, str] = {
    "quadruped": QUADRUPED_STARTER_XML,
    "fixed_arm": FIXED_ARM_STARTER_XML,
}


@dataclass(frozen=True)
class SimpleBoxSpace:
    """Lightweight fallback Box descriptor used when `gymnasium` is not installed."""

    shape: tuple[int, ...]
    low: float
    high: float
    dtype: Any = np.float32

    def sample(self, rng: np.random.Generator | None = None) -> np.ndarray:
        g = rng if rng is not None else np.random.default_rng()
        lo = -1.0 if not np.isfinite(self.low) else self.low
        hi = 1.0 if not np.isfinite(self.high) else self.high
        return g.uniform(lo, hi, size=self.shape).astype(self.dtype)


def _make_box_space(shape: tuple[int, ...], low: float, high: float) -> Any:
    try:
        import gymnasium as gym

        return gym.spaces.Box(low=np.float32(low), high=np.float32(high), shape=shape, dtype=np.float32)
    except ImportError:
        return SimpleBoxSpace(shape=shape, low=low, high=high, dtype=np.float32)


class ChronoVecEnv:
    """Gymnasium-style vectorized GPU environment wrapper around `ChronoPhysics`.

    Supports:
      - Any built-in starter (`"quadruped"`, `"fixed_arm"`) or file path (MJCF `.xml`,
        URDF `.urdf`, Gazebo SDF `.sdf`, OpenUSD `.usda`), or pre-extracted `ChronoModelData`.
      - Dual-fidelity `--light` / `--accurate` physics modes.
      - Optional GPU-native Domain Randomization (`ChronoDR`) with automatic partial
        re-randomization on episode resets and optional action latency/observation noise.
      - Standard `reset(seed=...) -> (obs, info)` and
        `step(actions) -> (obs, reward, terminated, truncated, info)` API.
    """

    def __init__(
        self,
        model_data: ChronoModelData,
        *,
        num_envs: int = 1024,
        backend: str = "auto",
        mode: PhysicsMode = "light",
        physics_config: PhysicsConfig | None = None,
        decimation: int = 5,
        pg_iters: int = 16,
        max_episode_steps: int = 500,
        action_scale: float = 0.5,
        qpos0: np.ndarray | None = None,
        dr_config: DRConfig | None = None,
        dr_strength: float = 1.0,
        seed: int = 0,
        task_name: str = "generic",
    ) -> None:
        self.md = model_data
        self.num_envs = int(num_envs)
        self.decimation = int(decimation)
        self.pg_iters = int(pg_iters)
        self.max_episode_steps = int(max_episode_steps)
        self.action_scale = float(action_scale)
        self.task_name = task_name
        self._rng = np.random.default_rng(int(seed))

        self.sim = ChronoPhysics(
            model_data,
            B=self.num_envs,
            backend=backend,
            mode=mode,
            physics_config=physics_config,
        )
        self.dr: ChronoDR | None = (
            ChronoDR(dr_config, B=self.num_envs, nu=max(model_data.nu, 1), seed=seed)
            if dr_config is not None
            else None
        )
        self.dr_strength = float(dr_strength)

        self.qpos0 = (
            np.asarray(qpos0, dtype=np.float32).reshape(model_data.nq)
            if qpos0 is not None
            else self._default_qpos0()
        )
        self.obs_dim = int(model_data.nq + model_data.nv)
        self.act_dim = int(max(model_data.nu, 1))
        self.single_observation_space = _make_box_space((self.obs_dim,), -np.inf, np.inf)
        self.single_action_space = _make_box_space((self.act_dim,), -1.0, 1.0)
        self.observation_space = _make_box_space((self.num_envs, self.obs_dim), -np.inf, np.inf)
        self.action_space = _make_box_space((self.num_envs, self.act_dim), -1.0, 1.0)

        self._step_count = np.zeros((self.num_envs,), dtype=np.int32)
        self._qpos = np.tile(self.qpos0, (self.num_envs, 1))
        self._qvel = np.zeros((self.num_envs, model_data.nv), dtype=np.float32)
        self._ctrl = np.zeros((self.num_envs, self.act_dim), dtype=np.float32)
        self._obs_buf = np.empty((self.num_envs, self.obs_dim), dtype=np.float32)
        self._act_buf = np.empty((self.num_envs, self.act_dim), dtype=np.float32)
        self._q_next_buf = np.empty((self.num_envs, model_data.nq), dtype=np.float32)
        self._v_next_buf = np.empty((self.num_envs, model_data.nv), dtype=np.float32)
        self._gpu_views: dict[str, Any] | None = None
        self._gpu_step_count: Any | None = None
        self._gpu_qpos0: Any | None = None
        self._gpu_obs_buf: Any | None = None

    def _default_qpos0(self) -> np.ndarray:
        if getattr(self.md, "qpos0", None) is not None and self.md.qpos0.size == self.md.nq:
            return self.md.qpos0.astype(np.float32).copy()
        q0 = np.zeros((self.md.nq,), dtype=np.float32)
        for bi in range(self.md.nb):
            if int(self.md.body_jnt_type[bi]) == 0:
                qa = int(self.md.body_qpos_adr[bi])
                if qa >= 0 and qa + 7 <= self.md.nq:
                    q0[qa : qa + 3] = self.md.body_pos[bi]
                    q0[qa + 3 : qa + 7] = self.md.body_quat[bi]
        return q0

    def _build_obs(self, st: dict[str, np.ndarray], *, reuse_buffers: bool = False) -> np.ndarray:
        nq = int(self.md.nq)
        obs_dim = nq + int(self.md.nv)
        obs_buf = getattr(self, "_obs_buf", None)
        if obs_buf is None or obs_buf.shape != (self.num_envs, obs_dim):
            obs_buf = np.empty((self.num_envs, obs_dim), dtype=np.float32)
            self._obs_buf = obs_buf
        obs_buf[:, :nq] = st["qpos"]
        obs_buf[:, nq:] = st["qvel"]
        obs = obs_buf if reuse_buffers else obs_buf.copy()
        if self.dr is not None and self.dr_strength > 0.0:
            obs = self.dr.apply_obs_noise(obs, strength=self.dr_strength)
        return obs

    def _compute_reward_and_done(
        self, st: dict[str, np.ndarray], actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        qpos = st["qpos"]
        qvel = st["qvel"]
        act_pen = 0.01 * np.sum(actions * actions, axis=1)
        if self.task_name == "quadruped" and self.md.nq >= 7:
            # Upright survival + target height (~0.38m) + smooth forward velocity + small action penalty
            z = qpos[:, 2]
            vx = qvel[:, 0]
            qw = qpos[:, 3]
            qx = qpos[:, 4]
            qy = qpos[:, 5]
            up_z = 1.0 - 2.0 * (qx * qx + qy * qy)
            alive = (z > 0.18) & (up_z > 0.45) & (np.abs(qw) > 0.2)
            height_rew = np.exp(-8.0 * (z - 0.36) ** 2)
            vel_rew = np.clip(vx, -1.0, 1.5)
            rew = (0.5 * alive.astype(np.float32) + height_rew + 0.5 * vel_rew - act_pen).astype(np.float32)
            term = ~alive
            return rew, term
        # Generic posture-tracking / stabilization reward
        q_err = np.mean((qpos - self.qpos0[None, :]) ** 2, axis=1)
        rew = (np.exp(-2.0 * q_err) - act_pen).astype(np.float32)
        term = np.zeros((self.num_envs,), dtype=bool)
        return rew, term

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
        noise = 0.02 * self._rng.standard_normal((self.num_envs, self.md.nq)).astype(np.float32)
        if self.md.nq >= 7 and int(self.md.body_jnt_type[0]) == 0:
            noise[:, :7] = 0.0
        self._qpos = self.qpos0[None, :] + noise
        self._qvel.fill(0.0)
        self._ctrl.fill(0.0)
        self._step_count.fill(0)
        gpu_sc = getattr(self, "_gpu_step_count", None)
        if gpu_sc is not None:
            gpu_sc.zero_()
        if self.dr is not None:
            self.sim.apply_domain_randomization(self.dr, strength=self.dr_strength)
        self.sim.set_state(self._qpos, self._qvel, self._ctrl)
        st = self.sim.get_state()
        return self._build_obs(st), {
            "backend": self.sim.backend_name,
            "device": self.sim.device_name,
            "mode": self.sim.physics_config.mode,
        }

    def step(
        self,
        actions: np.ndarray,
        *,
        reuse_buffers: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        act_buf = getattr(self, "_act_buf", None)
        if act_buf is None or act_buf.shape != (self.num_envs, self.act_dim):
            act_buf = np.empty((self.num_envs, self.act_dim), dtype=np.float32)
            self._act_buf = act_buf
        act_in = np.asarray(actions, dtype=np.float32).reshape(self.num_envs, self.act_dim)
        np.clip(act_in, -1.0, 1.0, out=act_buf)
        if self.dr is not None and self.dr_strength > 0.0:
            ctrl = self.dr.apply_action_latency_and_noise(act_buf * self.action_scale, strength=self.dr_strength)
            self._ctrl = ctrl
        else:
            if self._ctrl.shape != (self.num_envs, self.act_dim):
                self._ctrl = np.empty((self.num_envs, self.act_dim), dtype=np.float32)
            np.multiply(act_buf, self.action_scale, out=self._ctrl)
        self.sim.set_state(None, None, self._ctrl)
        self.sim.step(1, decimation=self.decimation, pg_iters=self.pg_iters, sync=True)
        st = self.sim.get_state()

        self._step_count += 1
        rew, term = self._compute_reward_and_done(st, act_buf)
        trunc = self._step_count >= self.max_episode_steps
        done = term | trunc

        if np.any(done):
            q_next = getattr(self, "_q_next_buf", None)
            v_next = getattr(self, "_v_next_buf", None)
            if q_next is None or q_next.shape != st["qpos"].shape:
                q_next = np.empty_like(st["qpos"])
                self._q_next_buf = q_next
            if v_next is None or v_next.shape != st["qvel"].shape:
                v_next = np.empty_like(st["qvel"])
                self._v_next_buf = v_next
            np.copyto(q_next, st["qpos"])
            np.copyto(v_next, st["qvel"])
            idx = np.nonzero(done)[0]
            q_next[idx] = self.qpos0[None, :]
            v_next[idx] = 0.0
            self._step_count[idx] = 0
            if self.dr is not None:
                sample = self.dr.sample(strength=self.dr_strength, env_mask=done)
                sample.wind_vel = self.dr.step_wind_gusts(
                    dt=float(self.md.dt) * self.decimation, strength=self.dr_strength
                )
                self.sim.apply_domain_randomization(sample)
            # D5 fix: on partial resets, upload state without wiping all B warm-starts,
            # then selectively zero Delassus SPG warm-starts ONLY for resetting envs.
            is_partial = not bool(np.all(done))
            if is_partial and hasattr(self.sim, "reset_ws_masked"):
                try:
                    self.sim.set_state(q_next, v_next, None, clear_ws=False)
                except TypeError:
                    self.sim.set_state(q_next, v_next, None)
                self.sim.reset_ws_masked(done)
            else:
                self.sim.set_state(q_next, v_next, None)
            self._qpos = q_next if reuse_buffers else q_next.copy()
            self._qvel = v_next if reuse_buffers else v_next.copy()
            st["qpos"] = self._qpos
            st["qvel"] = self._qvel
        else:
            self._qpos = st["qpos"]
            self._qvel = st["qvel"]

        obs = self._build_obs(st, reuse_buffers=reuse_buffers)
        info = {
            "ncon": st["ncon"],
            "max_pen": st["max_pen"],
            "com": st["com"],
            "episode_steps": self._step_count if reuse_buffers else self._step_count.copy(),
        }
        return obs, rew, term, trunc, info

    def _compute_reward_and_done_torch(
        self, qpos_t: Any, qvel_t: Any, act_t: Any, torch_mod: Any
    ) -> tuple[Any, Any]:
        act_pen = 0.01 * (act_t * act_t).sum(dim=1)
        if self.task_name == "quadruped" and self.md.nq >= 7:
            z = qpos_t[:, 2]
            vx = qvel_t[:, 0]
            qw = qpos_t[:, 3]
            qx = qpos_t[:, 4]
            qy = qpos_t[:, 5]
            up_z = 1.0 - 2.0 * (qx * qx + qy * qy)
            alive = (z > 0.18) & (up_z > 0.45) & (qw.abs() > 0.2)
            height_rew = torch_mod.exp(-8.0 * (z - 0.36).pow(2))
            vel_rew = torch_mod.clamp(vx, -1.0, 1.5)
            rew = (0.5 * alive.to(torch_mod.float32) + height_rew + 0.5 * vel_rew - act_pen).to(torch_mod.float32)
            term = ~alive
            return rew, term
        q0 = getattr(self, "_gpu_qpos0", None)
        if q0 is None or q0.device != qpos_t.device:
            q0 = torch_mod.as_tensor(self.qpos0, device=qpos_t.device, dtype=torch_mod.float32)
            self._gpu_qpos0 = q0
        q_err = (qpos_t - q0.unsqueeze(0)).pow(2).mean(dim=1)
        rew = (torch_mod.exp(-2.0 * q_err) - act_pen).to(torch_mod.float32)
        term = torch_mod.zeros((self.num_envs,), device=qpos_t.device, dtype=torch_mod.bool)
        return rew, term

    def step_gpu(
        self,
        actions: Any,
        *,
        device: Any = None,
        sync: bool = True,
    ) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
        """Zero-copy GPU step returning PyTorch tensors `(obs, reward, terminated, truncated, info)`.

        When CUDA/HIP PyTorch and `ChronoPhysics.get_device_ptrs()` are available, writes `ctrl`
        and reads `qpos`/`qvel` directly in VRAM with **zero D2H/H2D state copies** on non-reset
        steps (`not any(done)`), and performs masked in-VRAM resets when episodes finish.
        Gracefully falls back to reusable host buffers + zero-copy `torch.from_numpy` on CPU PyTorch.
        """
        import torch  # type: ignore[import-not-found]

        use_zero_copy = (
            torch.cuda.is_available()
            and getattr(self.sim, "has_zero_copy_ptrs", False)
            and (device is None or torch.device(device).type == "cuda")
        )
        if use_zero_copy:
            views = getattr(self, "_gpu_views", None)
            if views is None:
                from .torch_bridge import physics_to_torch_views

                views = physics_to_torch_views(self.sim, device=device)
                self._gpu_views = views
            dev = views["qpos"].device
            act_t = actions if isinstance(actions, torch.Tensor) else torch.as_tensor(actions, device=dev)
            act_t = torch.clamp(act_t.to(device=dev, dtype=torch.float32, non_blocking=True).reshape(self.num_envs, self.act_dim), -1.0, 1.0)
            ctrl_t = act_t * self.action_scale
            if self.dr is not None and self.dr_strength > 0.0:
                ctrl_np = self.dr.apply_action_latency_and_noise(ctrl_t.detach().cpu().numpy(), strength=self.dr_strength)
                ctrl_t = torch.as_tensor(ctrl_np, device=dev, dtype=torch.float32)
            views["ctrl"].copy_(ctrl_t.transpose(0, 1), non_blocking=True)
            self.sim.step(1, decimation=self.decimation, pg_iters=self.pg_iters, sync=sync)

            qpos_t = views["qpos"].transpose(0, 1)  # [B, nq] view in VRAM
            qvel_t = views["qvel"].transpose(0, 1)  # [B, nv] view in VRAM
            sc_t = getattr(self, "_gpu_step_count", None)
            if sc_t is None or sc_t.device != dev:
                sc_t = torch.as_tensor(self._step_count, device=dev, dtype=torch.int32)
                self._gpu_step_count = sc_t
            sc_t.add_(1)

            rew_t, term_t = self._compute_reward_and_done_torch(qpos_t, qvel_t, act_t, torch)
            trunc_t = sc_t >= self.max_episode_steps
            done_t = term_t | trunc_t

            if bool(done_t.any()):
                q0 = getattr(self, "_gpu_qpos0", None)
                if q0 is None or q0.device != dev:
                    q0 = torch.as_tensor(self.qpos0, device=dev, dtype=torch.float32)
                    self._gpu_qpos0 = q0
                views["qpos"][:, done_t] = q0.unsqueeze(1)
                views["qvel"][:, done_t] = 0.0
                sc_t[done_t] = 0
                done_np = done_t.detach().cpu().numpy()
                if self.dr is not None:
                    sample = self.dr.sample(strength=self.dr_strength, env_mask=done_np)
                    sample.wind_vel = self.dr.step_wind_gusts(
                        dt=float(self.md.dt) * self.decimation, strength=self.dr_strength
                    )
                    self.sim.apply_domain_randomization(sample)
                if hasattr(self.sim, "reset_ws_masked"):
                    self.sim.reset_ws_masked(done_np)

            obs_dim = int(self.md.nq) + int(self.md.nv)
            obs_buf = getattr(self, "_gpu_obs_buf", None)
            if obs_buf is None or obs_buf.device != dev or obs_buf.shape != (self.num_envs, obs_dim):
                obs_buf = torch.empty((self.num_envs, obs_dim), device=dev, dtype=torch.float32)
                self._gpu_obs_buf = obs_buf
            obs_buf[:, : self.md.nq].copy_(qpos_t, non_blocking=True)
            obs_buf[:, self.md.nq :].copy_(qvel_t, non_blocking=True)
            if self.dr is not None and self.dr_strength > 0.0:
                obs_np = self.dr.apply_obs_noise(obs_buf.detach().cpu().numpy(), strength=self.dr_strength)
                obs_buf.copy_(torch.as_tensor(obs_np, device=dev, dtype=torch.float32), non_blocking=True)
            return obs_buf, rew_t, term_t, trunc_t, {"zero_copy_gpu": True, "episode_steps": sc_t}

        # Reusable-buffer host fallback -> zero-copy CPU torch tensors (or move to target device)
        if isinstance(actions, torch.Tensor):
            act_np = actions.detach().cpu().numpy()
            target_dev = torch.device(device) if device is not None else actions.device
        else:
            act_np = np.asarray(actions, dtype=np.float32)
            target_dev = torch.device(device) if device is not None else torch.device("cpu")

        obs, rew, term, trunc, info = self.step(act_np, reuse_buffers=True)
        obs_t = torch.from_numpy(obs)
        rew_t = torch.from_numpy(rew)
        term_t = torch.from_numpy(term)
        trunc_t = torch.from_numpy(trunc)
        if target_dev.type != "cpu":
            obs_t = obs_t.to(target_dev, non_blocking=True)
            rew_t = rew_t.to(target_dev, non_blocking=True)
            term_t = term_t.to(target_dev, non_blocking=True)
            trunc_t = trunc_t.to(target_dev, non_blocking=True)
        info["zero_copy_gpu"] = False
        return obs_t, rew_t, term_t, trunc_t, info

    def close(self) -> None:
        self.sim.close()


def make_env(
    robot: str | Path | ChronoModelData = "quadruped",
    *,
    num_envs: int = 1024,
    backend: str = "auto",
    mode: PhysicsMode = "light",
    physics_config: PhysicsConfig | None = None,
    dr: bool | DRConfig = False,
    dr_strength: float = 1.0,
    decimation: int = 5,
    pg_iters: int = 16,
    max_episode_steps: int = 500,
    seed: int = 0,
) -> ChronoVecEnv:
    """Create a ready-to-run Gymnasium-compatible GPU environment in one line.

    Args:
        robot: Built-in starter name (`"quadruped"` or `"fixed_arm"`), path to an
            MJCF/URDF/SDF/USDA robot file, or a pre-extracted `ChronoModelData`.
        num_envs: Number of parallel GPU environments (`B`).
        backend: `"auto"`, `"cuda"`, `"rocm"`, or `"metal"`.
        mode: `"light"` (maximum roofline throughput) or `"accurate"` (Stribeck,
            Hunt-Crossley, 3D rotational couples, motor curves & ISA sea-level air).
        dr: `True` to enable `DRConfig.sim2real_default()`, or pass a custom `DRConfig`.
    """
    qpos0: np.ndarray | None = None
    task_name = "generic"
    if isinstance(robot, ChronoModelData):
        md = robot
    elif isinstance(robot, str) and robot.lower() in BUILTIN_ROBOTS:
        import mujoco

        task_name = robot.lower()
        mj = mujoco.MjModel.from_xml_string(BUILTIN_ROBOTS[task_name])
        md = extract_mujoco_model(mj)
        qpos0 = mj.qpos0.astype(np.float32).copy()
    else:
        md, char_cfg = load_robot_model(robot)
        if physics_config is None and char_cfg is not None and mode == "accurate":
            physics_config = char_cfg

    dr_cfg: DRConfig | None
    if isinstance(dr, DRConfig):
        dr_cfg = dr
    elif dr:
        dr_cfg = DRConfig.sim2real_default()
    else:
        dr_cfg = None

    return ChronoVecEnv(
        md,
        num_envs=num_envs,
        backend=backend,
        mode=mode,
        physics_config=physics_config,
        decimation=decimation,
        pg_iters=pg_iters,
        max_episode_steps=max_episode_steps,
        qpos0=qpos0,
        dr_config=dr_cfg,
        dr_strength=dr_strength,
        seed=seed,
        task_name=task_name,
    )
