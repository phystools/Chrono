#!/usr/bin/env python3
"""Example 05: 3-Line Gymnasium-Compatible GPU Environment + ChronoPPO.

Shows how to spin up 2,048 parallel quadruped worlds in `--accurate` mode with
built-in GPU Domain Randomization (`ChronoDR`) and step/train with `ChronoPPO`.

Usage:
  python examples/05_gymnasium_quadruped.py --accurate --dr --backend auto
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chrono import ChronoPPO, make_env
from chrono.physics_config import add_physics_mode_args, physics_config_from_args


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--dr", action="store_true", help="Enable GPU-native ChronoDR")
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "rocm", "metal"])
    add_physics_mode_args(ap)
    args = ap.parse_args()

    cfg = physics_config_from_args(args)
    env = make_env(
        "quadruped",
        num_envs=args.num_envs,
        backend=args.backend,
        mode=cfg.mode,
        physics_config=cfg,
        dr=args.dr,
    )
    ppo = ChronoPPO(
        obs_dim=env.obs_dim,
        act_dim=env.act_dim,
        hidden_dims=(128, 128, 64),
        num_envs=args.num_envs,
        steps_per_env=args.steps,
        backend=args.backend,
    )
    try:
        obs, info = env.reset(seed=42)
        print(
            f"ChronoVecEnv | backend={info['backend']} | device={info['device']} | "
            f"mode=--{info['mode']} | B={args.num_envs} | DR={args.dr}"
        )
        T, B = args.steps, args.num_envs
        b_obs = np.empty((T, B, env.obs_dim), np.float32)
        b_act = np.empty((T, B, env.act_dim), np.float32)
        b_lp = np.empty((T, B), np.float32)
        b_mu = np.empty((T, B, env.act_dim), np.float32)
        b_sd = np.empty((T, B, env.act_dim), np.float32)
        b_val = np.empty((T, B), np.float32)
        b_rew = np.empty((T, B), np.float32)
        b_dn = np.empty((T, B), np.float32)

        t0 = time.perf_counter()
        for it in range(args.iters):
            for t in range(T):
                b_obs[t] = obs
                out = ppo.act(obs)
                b_act[t], b_lp[t] = out["actions"], out["log_prob"]
                b_mu[t], b_sd[t], b_val[t] = out["mean"], out["std"], out["values"]
                obs, rew, term, trunc, _ = env.step(out["actions"])
                b_rew[t] = rew
                b_dn[t] = (term | trunc).astype(np.float32)
            metrics = ppo.update(b_obs, b_act, b_lp, b_mu, b_sd, b_val, b_rew, b_dn, obs)
            if it in (0, args.iters // 2, args.iters - 1):
                print(
                    f"  iter={it+1:2d}/{args.iters} | mean_rew={float(b_rew.mean()):+.4f} | "
                    f"surr={metrics['surr_loss']:+.4f} | kl={metrics['kl']:.4f}"
                )
        elapsed = time.perf_counter() - t0
        sps = (args.iters * T * B) / max(elapsed, 1e-6)
        print(f"Done in {elapsed:.2f} s ({sps:,.0f} env-steps/s incl. Python Gym loop + PPO).")
    finally:
        env.close()
        ppo.close()


if __name__ == "__main__":
    main()
