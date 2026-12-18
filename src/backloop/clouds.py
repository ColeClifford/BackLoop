"""Online Gaussian-mixture state-cloud compression via Runnalls (2007) KL-bound merging.

Reference:
    A. R. Runnalls (2007), "Kullback-Leibler Approach to Gaussian Mixture Reduction",
    IEEE Transactions on Aerospace and Electronic Systems, 43(3): 989-999.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backloop.envs import (
    AGENT_RADIUS,
    BOX_RADIUS,
    MACRO_MICRO_STEPS,
    MAX_MACRO_REACH,
    PlanningEpisode,
    run_sys1_macro,
)


@dataclass
class RunnallsCloudBank:
    """Bounded bank of diagonal Gaussian macro-state clouds ``N(mu_i, diag(var_i))``."""

    weights: np.ndarray    # (N,) float32
    means: np.ndarray      # (N, 5) float32
    variances: np.ndarray  # (N, 4) float32


def runnalls_kl_cost_pair(
    w1: float,
    m1: np.ndarray,
    v1: np.ndarray,
    w2: float,
    m2: np.ndarray,
    v2: np.ndarray,
) -> float:
    """Exact diagonal-covariance Runnalls (2007) KL upper-bound merge cost."""
    ws = w1 + w2
    if ws <= 1e-12:
        return 0.0
    mu = (w1 * m1 + w2 * m2) / ws
    d1 = m1 - mu
    d2 = m2 - mu
    v_merge = (w1 * (v1 + d1 * d1) + w2 * (v2 + d2 * d2)) / ws
    logdet_m = float(np.sum(np.log(np.maximum(v_merge, 1e-8))))
    logdet_1 = float(np.sum(np.log(np.maximum(v1, 1e-8))))
    logdet_2 = float(np.sum(np.log(np.maximum(v2, 1e-8))))
    return 0.5 * (ws * logdet_m - w1 * logdet_1 - w2 * logdet_2)


def runnalls_compress_visits(
    visits: np.ndarray,
    *,
    max_clouds: int = 56,
    init_var: float = 0.012,
    merge_radius: float = 0.06,
) -> RunnallsCloudBank:
    """Compress raw continuous state visits ``(T, 5)`` into ``<= max_clouds`` Gaussian macro-clouds.

    1. Fast online near-duplicate absorption (within ``merge_radius``) via exact moment matching.
    2. Whenever cloud count exceeds ``max_clouds``, repeatedly merges the exact globally optimal
       pair ``(i, j)`` minimizing the Runnalls (2007) KL-divergence upper bound.
    Zero hand-coded grids or domain shift offsets — driven purely by lived visits.
    """
    if max_clouds < 1:
        raise ValueError(f"max_clouds must be >= 1, got {max_clouds}")
    if len(visits) == 0:
        return RunnallsCloudBank(
            weights=np.zeros((0,), dtype=np.float32),
            means=np.zeros((0, 5), dtype=np.float32),
            variances=np.zeros((0, 4), dtype=np.float32),
        )

    w_list: list[float] = []
    m_list: list[np.ndarray] = []
    v_list: list[np.ndarray] = []
    v0 = np.full((4,), init_var, dtype=np.float32)

    for s in visits:
        s_arr = np.asarray(s, dtype=np.float32)
        if not m_list:
            w_list.append(1.0)
            m_list.append(s_arr.copy())
            v_list.append(v0.copy())
            continue
        means_mat = np.stack(m_list, axis=0)
        dists = np.linalg.norm(means_mat[:, :4] - s_arr[None, :4], axis=1)
        nearest = int(np.argmin(dists))
        if float(dists[nearest]) <= merge_radius:
            w1 = w_list[nearest]
            w2 = 1.0
            ws = w1 + w2
            m1 = m_list[nearest][:4]
            m2 = s_arr[:4]
            mu = (w1 * m1 + w2 * m2) / ws
            d1 = m1 - mu
            d2 = m2 - mu
            v_new = (w1 * (v_list[nearest] + d1 * d1) + w2 * (v0 + d2 * d2)) / ws
            w_list[nearest] = ws
            m_list[nearest][:4] = mu
            v_list[nearest] = v_new.astype(np.float32)
        else:
            w_list.append(1.0)
            m_list.append(s_arr.copy())
            v_list.append(v0.copy())

    while len(m_list) > max_clouds:
        n = len(m_list)
        w_arr = np.asarray(w_list, dtype=np.float64)
        m_arr = np.stack(m_list, axis=0)[:, :4].astype(np.float64)
        v_arr = np.stack(v_list, axis=0).astype(np.float64)

        # Exact vectorized pairwise Runnalls (2007) KL upper bound across all pairs (i < j)
        ws = w_arr[:, None] + w_arr[None, :]
        mu = (w_arr[:, None, None] * m_arr[:, None, :] + w_arr[None, :, None] * m_arr[None, :, :]) / np.maximum(
            ws[:, :, None], 1e-12
        )
        d1 = m_arr[:, None, :] - mu
        d2 = m_arr[None, :, :] - mu
        v_merge = (
            w_arr[:, None, None] * (v_arr[:, None, :] + d1 * d1)
            + w_arr[None, :, None] * (v_arr[None, :, :] + d2 * d2)
        ) / np.maximum(ws[:, :, None], 1e-12)

        logdet_single = np.sum(np.log(np.maximum(v_arr, 1e-8)), axis=-1)
        logdet_merge = np.sum(np.log(np.maximum(v_merge, 1e-8)), axis=-1)
        costs = 0.5 * (ws * logdet_merge - w_arr[:, None] * logdet_single[:, None] - w_arr[None, :] * logdet_single[None, :])
        tri_i, tri_j = np.triu_indices(n, k=1)
        flat_best = int(np.argmin(costs[tri_i, tri_j]))
        i, j = int(tri_i[flat_best]), int(tri_j[flat_best])

        ws_ij = w_list[i] + w_list[j]
        mu_ij = (w_list[i] * m_list[i][:4] + w_list[j] * m_list[j][:4]) / ws_ij
        d1_ij = m_list[i][:4] - mu_ij
        d2_ij = m_list[j][:4] - mu_ij
        v_new = (w_list[i] * (v_list[i] + d1_ij * d1_ij) + w_list[j] * (v_list[j] + d2_ij * d2_ij)) / ws_ij
        w_list[i] = ws_ij
        m_list[i][:4] = mu_ij
        v_list[i] = v_new.astype(np.float32)
        w_list.pop(j)
        m_list.pop(j)
        v_list.pop(j)

    return RunnallsCloudBank(
        weights=np.asarray(w_list, dtype=np.float32),
        means=np.stack(m_list, axis=0).astype(np.float32),
        variances=np.stack(v_list, axis=0).astype(np.float32),
    )


def collect_lived_visits(
    ep: PlanningEpisode,
    rng: np.random.Generator,
    *,
    n_macros: int = 90,
) -> np.ndarray:
    """Goal-blind local 1-step exploratory wander inside an episode to populate episodic memory."""
    cur = ep.start.copy()
    bon = float(cur[4])
    visits: list[np.ndarray] = [cur.copy()]
    for step_i in range(n_macros):
        if step_i > 0 and step_i % 30 == 0:
            cur = ep.start.copy()
        if bon > 0.5 and float(np.linalg.norm(cur[:2] - cur[2:4])) < 0.48 and rng.random() < 0.45:
            ang = float(rng.uniform(-np.pi, np.pi))
            rad = float(rng.uniform(0.20, 0.45))
            tgt_box = np.clip(cur[2:4] + rad * np.array([np.cos(ang), np.sin(ang)], dtype=np.float32), -0.80, 0.80)
            tgt_agent = np.clip(
                tgt_box - (AGENT_RADIUS + BOX_RADIUS + 0.04) * np.array([np.cos(ang), np.sin(ang)], dtype=np.float32),
                -0.88,
                0.88,
            )
            sub = np.array([tgt_agent[0], tgt_agent[1], tgt_box[0], tgt_box[1], 1.0], dtype=np.float32)
        else:
            ang = float(rng.uniform(-np.pi, np.pi))
            rad = float(rng.uniform(0.22, MAX_MACRO_REACH))
            tgt_agent = np.clip(cur[:2] + rad * np.array([np.cos(ang), np.sin(ang)], dtype=np.float32), -0.88, 0.88)
            sub = np.array([tgt_agent[0], tgt_agent[1], cur[2], cur[3], bon], dtype=np.float32)
        cur, _ = run_sys1_macro(cur, sub, ep.walls, max_micro=MACRO_MICRO_STEPS)
        visits.append(cur.copy())
    return np.stack(visits, axis=0).astype(np.float32)
