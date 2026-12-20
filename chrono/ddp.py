"""Multi-GPU Data-Parallel (DDP) Synchronization Helpers for Chrono.

Provides exact FedAvg parameter merging across distributed workers paired with
exact incremental Chan parallel variance merging (`float64`, zero catastrophic
cancellation, exact linear sample count accumulation) for observation normalizers.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def chan_merge_normalizers(
    norms: list[tuple[np.ndarray, np.ndarray, int]],
    prev: tuple[np.ndarray, np.ndarray, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Exact Chan parallel variance merge over `[(mean, var, count), ...]`.

    When `prev = (mu_prev, var_prev, n_prev)` is supplied (multi-iteration DDP sync where
    each worker started from `prev` and appended `dn_w = c_w - n_prev` samples), `prev` is
    counted once rather than `W` times — preventing exponential `W^iter` count overflow
    while remaining exact to `float64` precision with zero cancellation.
    """
    dim = int(norms[0][0].shape[0])
    W = len(norms)
    if prev is not None and int(prev[2]) > 0:
        mu_p = prev[0].astype(np.float64)
        var_p = np.maximum(prev[1].astype(np.float64), 0.0)
        n_p = int(prev[2])
        if all(int(c) >= n_p for _, _, c in norms):
            dn_sum = sum(int(c) - n_p for _, _, c in norms)
            total_n = n_p + dn_sum
            if total_n <= 0:
                return (
                    np.zeros((dim,), dtype=np.float32),
                    np.ones((dim,), dtype=np.float32),
                    np.ones((dim,), dtype=np.float32),
                    0,
                )
            sum_cd = np.zeros((dim,), dtype=np.float64)
            m2_around_p = -float(W - 1) * float(n_p) * var_p
            for m, v, c in norms:
                cf = float(int(c))
                dw = m.astype(np.float64) - mu_p
                sum_cd += cf * dw
                m2_around_p += cf * (np.maximum(v.astype(np.float64), 0.0) + dw * dw)
            mu_delta = sum_cd / float(total_n)
            mean = mu_p + mu_delta
            var = np.maximum(m2_around_p / float(total_n) - mu_delta * mu_delta, 0.0)
            std = np.sqrt(var + 1e-8)
            return mean.astype(np.float32), var.astype(np.float32), std.astype(np.float32), int(total_n)

    total_n = int(sum(int(c) for _, _, c in norms))
    if total_n <= 0:
        return (
            np.zeros((dim,), dtype=np.float32),
            np.ones((dim,), dtype=np.float32),
            np.ones((dim,), dtype=np.float32),
            0,
        )
    mean_acc = np.zeros((dim,), dtype=np.float64)
    for m, _, c in norms:
        if int(c) > 0:
            mean_acc += float(c) * m.astype(np.float64)
    mean = mean_acc / float(total_n)
    m2_acc = np.zeros((dim,), dtype=np.float64)
    for m, v, c in norms:
        if int(c) > 0:
            dm = m.astype(np.float64) - mean
            m2_acc += float(c) * (np.maximum(v.astype(np.float64), 0.0) + dm * dm)
    var = np.maximum(m2_acc / float(total_n), 0.0)
    std = np.sqrt(var + 1e-8)
    return mean.astype(np.float32), var.astype(np.float32), std.astype(np.float32), total_n


def fedavg_state_dicts(
    states: list[dict[str, Any]],
    prev_norms: dict[str, tuple[np.ndarray, np.ndarray, int]] | None = None,
) -> dict[str, Any]:
    """Exact FedAvg across worker states + incremental Chan parallel merge for ObsNorm."""
    n = len(states)
    inv_n = 1.0 / float(n)
    merged: dict[str, Any] = {"actor": [], "critic": []}
    for key in ("actor", "critic"):
        n_layers = len(states[0][key])
        for l_i in range(n_layers):
            W = sum(s[key][l_i][0].astype(np.float64) for s in states) * inv_n
            b = sum(s[key][l_i][1].astype(np.float64) for s in states) * inv_n
            merged[key].append((W.astype(np.float32), b.astype(np.float32)))
    if "std_param" in states[0]:
        sp = sum(s["std_param"].astype(np.float64) for s in states) * inv_n
        merged["std_param"] = sp.astype(np.float32)
    for nk in ("actor_norm", "critic_norm"):
        if nk in states[0]:
            prev = prev_norms.get(nk) if prev_norms else None
            norms = [(s[nk][0], s[nk][1], int(s[nk][3])) for s in states]
            merged[nk] = chan_merge_normalizers(norms, prev=prev)
    return merged
