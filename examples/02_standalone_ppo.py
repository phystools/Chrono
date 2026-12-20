#!/usr/bin/env python3
"""Example 02: Standalone Task-Agnostic GPU PPO (`ChronoPPO`).

Demonstrates training a continuous-control policy purely with `ChronoPPO` on a
vectorized target-tracking task (works with NumPy arrays or zero-copy PyTorch
GPU tensors via `.data_ptr()`).

Usage:
  python examples/02_standalone_ppo.py --backend auto --num-envs 512 --iters 40
"""

from __future__ import annotations

import argparse
import time
import numpy as np

from chrono import ChronoPPO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "rocm", "metal"])
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--steps-per-env", type=int, default=24)
    ap.add_argument("--iters", type=int, default=40)
    args = ap.parse_args()

    B, T = args.num_envs, args.steps_per_env
    obs_dim, act_dim = 16, 6
    rng = np.random.default_rng(42)

    ppo = ChronoPPO(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dims=(128, 64, 32),
        num_envs=B,
        steps_per_env=T,
        obs_normalization=True,
        learning_rate=3e-4,
        desired_kl=0.015,
        backend=args.backend,
    )
    try:
        print(f"ChronoPPO | backend={ppo.backend_name} | device={ppo.device_name}")
        target = rng.uniform(-0.5, 0.5, size=(B, act_dim)).astype(np.float32)
        state = np.zeros((B, obs_dim), dtype=np.float32)
        state[:, :act_dim] = target

        obs_buf = np.empty((T, B, obs_dim), dtype=np.float32)
        act_buf = np.empty((T, B, act_dim), dtype=np.float32)
        lp_buf = np.empty((T, B), dtype=np.float32)
        mn_buf = np.empty((T, B, act_dim), dtype=np.float32)
        st_buf = np.empty((T, B, act_dim), dtype=np.float32)
        val_buf = np.empty((T, B), dtype=np.float32)
        rew_buf = np.empty((T, B), dtype=np.float32)
        don_buf = np.zeros((T, B), dtype=np.float32)

        t0 = time.perf_counter()
        for it in range(args.iters):
            for t in range(T):
                out = ppo.act(state, deterministic=False)
                obs_buf[t] = state
                act_buf[t] = out["actions"]
                lp_buf[t] = out["log_prob"]
                mn_buf[t] = out["mean"]
                st_buf[t] = out["std"]
                val_buf[t] = out["values"]
                err = np.sum((out["actions"] - target) ** 2, axis=1)
                rew_buf[t] = np.exp(-2.0 * err)
                don_buf[t] = 0.0
                state[:, act_dim:2 * act_dim] = np.clip(out["actions"], -2.0, 2.0)

            metrics = ppo.update(
                obs_buf, act_buf, lp_buf, mn_buf, st_buf, val_buf, rew_buf, don_buf, state
            )
            if it in (0, 9, 19, 29, args.iters - 1):
                print(
                    f"  iter={it:3d} | mean_rew={float(rew_buf.mean()):.4f} | "
                    f"vloss={metrics['val_loss']:.4f} | kl={metrics['kl']:.4f} | lr={metrics['lr']:.5f}"
                )
        dt = time.perf_counter() - t0
        print(f"Completed {args.iters} iterations ({args.iters * B * T:,} steps) in {dt*1000:.1f} ms")
    finally:
        ppo.close()


if __name__ == "__main__":
    main()
