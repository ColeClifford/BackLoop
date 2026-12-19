"""Core BackLoop planning algorithms (early-exit backward transitivity + online surprise inhibition)."""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from backloop.clouds import RunnallsCloudBank
from backloop.envs import (
    AGENT_RADIUS,
    BOX_RADIUS,
    MAX_MACRO_REACH,
    MAX_WALLS,
    WALL_FEAT_DIM,
    is_in_collision,
    sample_valid_agent_xy,
    sample_valid_box_xy,
)
from backloop.models import (
    MDN_MODES,
    apply_mlp,
    eval_feasibility_matrix_jax,
    propose_mdn_modes_jax,
    quasimetric_dist_jax,
)


@dataclass(frozen=True)
class BackLoopConfig:
    """Hyperparameters for the shared backward-transitivity loop and early-exit gate."""

    k_max: int = 12
    gamma: float = 0.88
    edge_thresh: float = 0.62
    halt_thresh: float = 0.12
    goal_sigma: float = 0.14
    goal_trunc_mult: float = 2.2
    truncate_goal: bool = True
    inhibit_src_sigma: float = 0.18
    inhibit_dst_sigma: float = 0.22
    inhibit_strength: float = 0.95


DEFAULT_CONFIG = BackLoopConfig()


# ---------------------------------------------------------------------------
# Shared Early-Exit Backward Bellman Wavefront (Prelude -> Loop -> Early Exit)
# ---------------------------------------------------------------------------


def run_backward_wave(
    feas_params,
    nodes: np.ndarray,
    state: np.ndarray,
    goal_xy: np.ndarray,
    walls: np.ndarray,
    *,
    cfg: BackLoopConfig = DEFAULT_CONFIG,
    failed_edges: list[tuple[np.ndarray, np.ndarray]] | None = None,
    return_history: bool = False,
) -> tuple[np.ndarray, int, float, list[np.ndarray] | None]:
    """Run the shared backward-transitivity loop over candidate macro-state clouds (node 0 = ``s_now``).

    1. Evaluates learned 1-step local feasibility ``E_ij = E_theta(mu_i, mu_j | walls)``.
    2. Applies optional online surprise inhibition (``+Surp``) suppressing transitions matching
       recently stalled 1-hop macros in ``failed_edges``.
    3. Seeds terminal value ``V^(0)`` strictly inside the truncated local Gaussian goal cloud
       (exact ``0.0`` outside ``goal_trunc_mult * goal_sigma`` — zero global Euclidean tail!).
    4. Loops ``V^(k)_i = max(V^(k-1)_i, max_j gamma * E_ij * V^(k-1)_j)`` for ``k = 1 .. k_max``
       and **EXITS EARLY** at the first iteration ``k*`` where ``V^(k*)[0] > halt_thresh``.
    5. Selects the 1-hop subgoal ``j* = argmax_j E[0, j] * V^(k*-1)[j]`` for System-1 execution.
    """
    if cfg.k_max < 1:
        raise ValueError(f"cfg.k_max must be >= 1, got {cfg.k_max}")
    E = np.asarray(eval_feasibility_matrix_jax(feas_params, jnp.asarray(nodes), jnp.asarray(walls)), dtype=np.float64)
    if failed_edges:
        for f_src, f_dst in failed_edges:
            d_src = np.sum((nodes[:, :4] - f_src[None, :4]) ** 2, axis=1)
            d_dst = np.sum((nodes[:, :4] - f_dst[None, :4]) ** 2, axis=1)
            inhibit = np.exp(-0.5 * d_src[:, None] / (cfg.inhibit_src_sigma ** 2)) * np.exp(
                -0.5 * d_dst[None, :] / (cfg.inhibit_dst_sigma ** 2)
            )
            E = E * (1.0 - cfg.inhibit_strength * inhibit)
    E_clean = np.where(E >= cfg.edge_thresh, E, 0.0)

    d2_goal = np.sum((nodes[:, :2] - goal_xy[None, :]) ** 2, axis=1)
    V_raw = np.exp(-0.5 * d2_goal / (cfg.goal_sigma ** 2))
    if cfg.truncate_goal:
        V = np.where(d2_goal <= (cfg.goal_trunc_mult * cfg.goal_sigma) ** 2, V_raw, 0.0)
    else:
        V = V_raw
    V_prev = V.copy()
    history = [V.copy()] if return_history else None

    loops_used = cfg.k_max
    for k in range(1, cfg.k_max + 1):
        V_prev = V.copy()
        backed = cfg.gamma * np.max(E_clean * V[None, :], axis=1)
        V = np.maximum(V, backed)
        if history is not None:
            history.append(V.copy())
        if V[0] > cfg.halt_thresh:
            loops_used = k
            break

    step_scores = E_clean[0] * V_prev
    best_j = int(np.argmax(step_scores))
    if step_scores[best_j] <= 1e-6:
        raw_scores = E[0] * V_prev
        best_j = int(np.argmax(raw_scores))
        if raw_scores[best_j] <= 1e-6:
            fb = state.copy()
            fb[:2] = goal_xy
            return fb, loops_used, float(V[0]), history
    return nodes[best_j].copy(), loops_used, float(V[0]), history


# ---------------------------------------------------------------------------
# Candidate Cloud Constructors (Grid Reference vs Zero-Grid MDN & Runnalls)
# ---------------------------------------------------------------------------


def build_grid_scaffold(
    state: np.ndarray,
    goal_xy: np.ndarray,
    walls: np.ndarray,
    rng: np.random.Generator,
    *,
    n_spatial: int = 44,
) -> np.ndarray:
    """Reference spatial scaffold (6x6 jittered grid + 4 agnostic cardinal crate shifts)."""
    bon = float(state[4])
    cur_box = state[2:4].copy()
    grid_vals = np.linspace(-0.82, 0.82, 6, dtype=np.float32)
    free_pts = []
    for gx in grid_vals:
        for gy in grid_vals:
            pt = np.clip(
                np.array([gx, gy], dtype=np.float32) + rng.uniform(-0.05, 0.05, size=(2,)).astype(np.float32),
                -0.88,
                0.88,
            )
            if not is_in_collision(pt, walls, margin=AGENT_RADIUS + 0.01):
                free_pts.append(pt)
    while len(free_pts) < n_spatial:
        free_pts.append(sample_valid_agent_xy(rng, walls, None))
    free_pts = free_pts[:n_spatial]

    nodes: list[np.ndarray] = [
        state.astype(np.float32),
        np.array([goal_xy[0], goal_xy[1], cur_box[0], cur_box[1], bon], dtype=np.float32),
    ]
    for pt in free_pts:
        nodes.append(np.array([pt[0], pt[1], cur_box[0], cur_box[1], bon], dtype=np.float32))

    if bon > 0.5:
        shift_dirs = (
            np.array([0.0, +0.42], dtype=np.float32),
            np.array([0.0, -0.42], dtype=np.float32),
            np.array([-0.42, 0.0], dtype=np.float32),
            np.array([+0.42, 0.0], dtype=np.float32),
        )
        for sd in shift_dirs:
            d_unit = sd / max(float(np.linalg.norm(sd)), 1e-6)
            stage_pt = np.clip(cur_box - d_unit * (AGENT_RADIUS + BOX_RADIUS + 0.06), -0.88, 0.88)
            if not is_in_collision(stage_pt, walls, margin=AGENT_RADIUS + 0.01):
                nodes.append(np.array([stage_pt[0], stage_pt[1], cur_box[0], cur_box[1], 1.0], dtype=np.float32))
            shifted_box = np.clip(cur_box + sd, -0.80, 0.80).astype(np.float32)
            if not is_in_collision(shifted_box, walls, margin=BOX_RADIUS + 0.01):
                post_agent = np.clip(shifted_box - d_unit * (AGENT_RADIUS + BOX_RADIUS + 0.05), -0.88, 0.88)
                if not is_in_collision(post_agent, walls, margin=AGENT_RADIUS + 0.01):
                    nodes.append(
                        np.array([post_agent[0], post_agent[1], shifted_box[0], shifted_box[1], 1.0], dtype=np.float32)
                    )
                if max(abs(float(goal_xy[0] - shifted_box[0])), abs(float(goal_xy[1] - shifted_box[1]))) > (
                    AGENT_RADIUS + BOX_RADIUS
                ):
                    nodes.append(np.array([goal_xy[0], goal_xy[1], shifted_box[0], shifted_box[1], 1.0], dtype=np.float32))
                for pt in free_pts:
                    if max(abs(float(pt[0] - shifted_box[0])), abs(float(pt[1] - shifted_box[1]))) > (
                        AGENT_RADIUS + BOX_RADIUS
                    ):
                        nodes.append(np.array([pt[0], pt[1], shifted_box[0], shifted_box[1], 1.0], dtype=np.float32))
    return np.stack(nodes, axis=0).astype(np.float32)


def build_random_prm_clouds(
    state: np.ndarray,
    goal_xy: np.ndarray,
    walls: np.ndarray,
    rng: np.random.Generator,
    *,
    n_spatial: int = 54,
) -> np.ndarray:
    """Uniform collision-free PRM baseline with matched node count (zero MDN proposals)."""
    bon = float(state[4])
    cur_box = state[2:4].copy()
    nodes: list[np.ndarray] = [
        state.astype(np.float32),
        np.array([goal_xy[0], goal_xy[1], cur_box[0], cur_box[1], bon], dtype=np.float32),
    ]
    if bon < 0.5:
        for _ in range(n_spatial):
            pt = sample_valid_agent_xy(rng, walls, None)
            nodes.append(np.array([pt[0], pt[1], 0.0, 0.0, 0.0], dtype=np.float32))
    else:
        # Split budget evenly between current box pose and random collision-free box poses
        n_cur = n_spatial // 2
        for _ in range(n_cur):
            pt = sample_valid_agent_xy(rng, walls, cur_box)
            nodes.append(np.array([pt[0], pt[1], cur_box[0], cur_box[1], 1.0], dtype=np.float32))
        n_boxes = 4
        per_box = max(1, (n_spatial - n_cur) // n_boxes)
        for _ in range(n_boxes):
            b_rand = sample_valid_box_xy(rng, walls)
            if max(abs(float(goal_xy[0] - b_rand[0])), abs(float(goal_xy[1] - b_rand[1]))) > (
                AGENT_RADIUS + BOX_RADIUS
            ):
                nodes.append(np.array([goal_xy[0], goal_xy[1], b_rand[0], b_rand[1], 1.0], dtype=np.float32))
            for _ in range(per_box):
                pt = sample_valid_agent_xy(rng, walls, b_rand)
                nodes.append(np.array([pt[0], pt[1], b_rand[0], b_rand[1], 1.0], dtype=np.float32))
    return np.stack(nodes, axis=0).astype(np.float32)


def _expand_mdn_clouds(
    mdn_params,
    clouds: list[np.ndarray],
    frontier_init: list[np.ndarray],
    walls: np.ndarray,
    state: np.ndarray,
    target_ref: np.ndarray,
    rng: np.random.Generator,
    *,
    n_rounds: int,
    frontier_cap: int = 16,
    budget: int = 128,
    merge_rad: float = 0.14,
    filter_collisions: bool = True,
) -> None:
    bon = float(state[4])
    frontier = list(frontier_init)
    clouds_mat = np.stack(clouds, axis=0)
    for _ in range(n_rounds):
        if not frontier or len(clouds) >= budget:
            break
        batch = np.stack(frontier[:frontier_cap], axis=0).astype(np.float32)
        cands_j, probs_j, stds_j = propose_mdn_modes_jax(mdn_params, jnp.asarray(batch), jnp.asarray(walls))
        cands = np.asarray(cands_j, dtype=np.float32)
        probs = np.asarray(probs_j, dtype=np.float32)
        stds = np.asarray(stds_j, dtype=np.float32)

        flat_cands: list[tuple[float, np.ndarray]] = []
        for fi in range(batch.shape[0]):
            for mi in range(MDN_MODES):
                p_w = float(probs[fi, mi])
                if p_w < 0.025:
                    continue
                pt = cands[fi, mi].copy()
                if bon > 0.5 and float(np.linalg.norm(pt[2:4] - batch[fi, 2:4])) < 0.08:
                    pt[2:4] = batch[fi, 2:4]
                b_bonus = 0.35 if (bon > 0.5 and float(np.linalg.norm(pt[2:4] - state[2:4])) > 0.14) else 0.0
                flat_cands.append((p_w + b_bonus, pt))
                if len(clouds) < budget - 10:
                    noise = rng.normal(0.0, 0.55, size=(4,)).astype(np.float32) * stds[fi, mi]
                    if bon < 0.5 or float(np.linalg.norm(pt[2:4] - batch[fi, 2:4])) < 0.08:
                        noise[2:4] = 0.0
                    pt_s = pt.copy()
                    pt_s[:2] = np.clip(pt[:2] + noise[:2], -0.88, 0.88)
                    pt_s[2:4] = np.clip(pt[2:4] + noise[2:4], -0.80, 0.80) if bon > 0.5 else 0.0
                    flat_cands.append((p_w * 0.75 + b_bonus, pt_s))

        flat_cands.sort(key=lambda t: t[0], reverse=True)
        new_frontier: list[np.ndarray] = []
        for _, cand in flat_cands:
            if len(clouds) >= budget:
                break
            if filter_collisions:
                if is_in_collision(cand[:2], walls, margin=AGENT_RADIUS + 0.01):
                    continue
                if bon > 0.5:
                    if is_in_collision(cand[2:4], walls, margin=BOX_RADIUS - 0.002):
                        continue
                    if max(abs(float(cand[0] - cand[2])), abs(float(cand[1] - cand[3]))) < (
                        AGENT_RADIUS + BOX_RADIUS - 0.005
                    ):
                        continue
            dists = np.linalg.norm(clouds_mat[:, :4] - cand[None, :4], axis=1)
            if float(np.min(dists)) < merge_rad:
                continue
            clouds.append(cand)
            new_frontier.append(cand)
            clouds_mat = np.vstack([clouds_mat, cand[None, :]])

        if new_frontier:
            nf_arr = np.stack(new_frontier, axis=0)
            d_ref = np.linalg.norm(nf_arr[:, :2] - target_ref[None, :2], axis=1)
            order = np.argsort(d_ref)
            half = frontier_cap // 2
            pick = [new_frontier[i] for i in order[:half]]
            rem = [new_frontier[i] for i in order[half:]]
            rng.shuffle(rem)
            frontier = pick + rem[: frontier_cap - len(pick)]
        else:
            frontier = []


def build_backward_mdn_clouds(
    bwd_params,
    state: np.ndarray,
    goal_xy: np.ndarray,
    walls: np.ndarray,
    rng: np.random.Generator,
    *,
    n_rounds: int = 5,
    max_nodes: int = 128,
    filter_collisions: bool = True,
) -> np.ndarray:
    """Zero-grid, zero-visit clouds grown strictly backward from termination via learned MDN."""
    bon = float(state[4])
    cur_box = state[2:4].copy()
    seeds: list[np.ndarray] = [np.array([goal_xy[0], goal_xy[1], cur_box[0], cur_box[1], bon], dtype=np.float32)]
    if bon > 0.5:
        for _ in range(6):
            b_rand = sample_valid_box_xy(rng, walls)
            if max(abs(float(goal_xy[0] - b_rand[0])), abs(float(goal_xy[1] - b_rand[1]))) > (
                AGENT_RADIUS + BOX_RADIUS
            ):
                seeds.append(np.array([goal_xy[0], goal_xy[1], b_rand[0], b_rand[1], 1.0], dtype=np.float32))
    clouds: list[np.ndarray] = [state.astype(np.float32), *seeds]
    _expand_mdn_clouds(
        bwd_params,
        clouds,
        seeds,
        walls,
        state,
        state.astype(np.float32),
        rng,
        n_rounds=n_rounds,
        budget=max_nodes,
        filter_collisions=filter_collisions,
    )
    return np.stack(clouds, axis=0).astype(np.float32)


def build_bidir_mdn_clouds(
    bwd_params,
    fwd_params,
    state: np.ndarray,
    goal_xy: np.ndarray,
    walls: np.ndarray,
    rng: np.random.Generator,
    *,
    fwd_rounds: int = 2,
    bwd_rounds: int = 4,
    max_nodes: int = 128,
    filter_collisions: bool = True,
) -> np.ndarray:
    """Zero-grid, zero-visit bidirectional 1-step MDN cloud expansion (handles partial-state goals!)."""
    bon = float(state[4])
    goal_ref = np.array([goal_xy[0], goal_xy[1], state[2], state[3], bon], dtype=np.float32)
    clouds: list[np.ndarray] = [state.astype(np.float32)]

    _expand_mdn_clouds(
        fwd_params,
        clouds,
        [state.astype(np.float32)],
        walls,
        state,
        goal_ref,
        rng,
        n_rounds=fwd_rounds,
        budget=max_nodes // 2,
        filter_collisions=filter_collisions,
    )

    goal_seeds: list[np.ndarray] = [goal_ref]
    if bon > 0.5:
        seen_boxes = [state[2:4].copy()]
        for c in clouds[1:]:
            b = c[2:4]
            if all(float(np.linalg.norm(b - sb)) > 0.16 for sb in seen_boxes):
                seen_boxes.append(b.copy())
                if max(abs(float(goal_xy[0] - b[0])), abs(float(goal_xy[1] - b[1]))) > (AGENT_RADIUS + BOX_RADIUS):
                    goal_seeds.append(np.array([goal_xy[0], goal_xy[1], b[0], b[1], 1.0], dtype=np.float32))
            if len(goal_seeds) >= 6:
                break
    for gs in goal_seeds:
        if len(clouds) < max_nodes:
            clouds.append(gs)

    _expand_mdn_clouds(
        bwd_params,
        clouds,
        goal_seeds,
        walls,
        state,
        state.astype(np.float32),
        rng,
        n_rounds=bwd_rounds,
        budget=max_nodes,
        filter_collisions=filter_collisions,
    )
    return np.stack(clouds, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Planner Entry Points + Baselines
# ---------------------------------------------------------------------------


def plan_grid_loop(
    feas_params,
    state: np.ndarray,
    goal_xy: np.ndarray,
    walls: np.ndarray,
    rng: np.random.Generator,
    *,
    cfg: BackLoopConfig = DEFAULT_CONFIG,
    failed_edges: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, int, float, int]:
    nodes = build_grid_scaffold(state, goal_xy, walls, rng)
    sub, k_used, v0, _ = run_backward_wave(feas_params, nodes, state, goal_xy, walls, cfg=cfg, failed_edges=failed_edges)
    return sub, k_used, v0, int(nodes.shape[0])


def plan_rand_prm(
    feas_params,
    state: np.ndarray,
    goal_xy: np.ndarray,
    walls: np.ndarray,
    rng: np.random.Generator,
    *,
    cfg: BackLoopConfig = DEFAULT_CONFIG,
    failed_edges: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, int, float, int]:
    """Uniform collision-free PRM ablation (same critic and +Surp, zero MDN proposals)."""
    nodes = build_random_prm_clouds(state, goal_xy, walls, rng)
    sub, k_used, v0, _ = run_backward_wave(feas_params, nodes, state, goal_xy, walls, cfg=cfg, failed_edges=failed_edges)
    return sub, k_used, v0, int(nodes.shape[0])


def plan_backward_gen(
    feas_params,
    bwd_params,
    state: np.ndarray,
    goal_xy: np.ndarray,
    walls: np.ndarray,
    rng: np.random.Generator,
    *,
    cfg: BackLoopConfig = DEFAULT_CONFIG,
    failed_edges: list[tuple[np.ndarray, np.ndarray]] | None = None,
    filter_collisions: bool = True,
) -> tuple[np.ndarray, int, float, int]:
    nodes = build_backward_mdn_clouds(
        bwd_params, state, goal_xy, walls, rng, filter_collisions=filter_collisions
    )
    sub, k_used, v0, _ = run_backward_wave(feas_params, nodes, state, goal_xy, walls, cfg=cfg, failed_edges=failed_edges)
    return sub, k_used, v0, int(nodes.shape[0])


def plan_bidir_gen(
    feas_params,
    bwd_params,
    fwd_params,
    state: np.ndarray,
    goal_xy: np.ndarray,
    walls: np.ndarray,
    rng: np.random.Generator,
    *,
    cfg: BackLoopConfig = DEFAULT_CONFIG,
    failed_edges: list[tuple[np.ndarray, np.ndarray]] | None = None,
    filter_collisions: bool = True,
) -> tuple[np.ndarray, int, float, int]:
    nodes = build_bidir_mdn_clouds(
        bwd_params, fwd_params, state, goal_xy, walls, rng, filter_collisions=filter_collisions
    )
    sub, k_used, v0, _ = run_backward_wave(feas_params, nodes, state, goal_xy, walls, cfg=cfg, failed_edges=failed_edges)
    return sub, k_used, v0, int(nodes.shape[0])


def plan_runnalls_mem(
    feas_params,
    cloud_bank: RunnallsCloudBank,
    state: np.ndarray,
    goal_xy: np.ndarray,
    walls: np.ndarray,
    *,
    cfg: BackLoopConfig = DEFAULT_CONFIG,
    failed_edges: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, int, float, int]:
    bon = float(state[4])
    extra: list[np.ndarray] = [
        state.astype(np.float32),
        np.array([goal_xy[0], goal_xy[1], state[2], state[3], bon], dtype=np.float32),
    ]
    if bon > 0.5 and len(cloud_bank.means) > 0:
        seen_boxes = [state[2:4].copy()]
        for m in cloud_bank.means:
            b = m[2:4]
            if all(float(np.linalg.norm(b - sb)) > 0.16 for sb in seen_boxes):
                seen_boxes.append(b.copy())
                if max(abs(float(goal_xy[0] - b[0])), abs(float(goal_xy[1] - b[1]))) > (AGENT_RADIUS + BOX_RADIUS):
                    extra.append(np.array([goal_xy[0], goal_xy[1], b[0], b[1], 1.0], dtype=np.float32))
            if len(extra) >= 8:
                break
    nodes = (
        np.vstack([np.stack(extra, axis=0), cloud_bank.means]).astype(np.float32)
        if len(cloud_bank.means) > 0
        else np.stack(extra, axis=0).astype(np.float32)
    )
    sub, k_used, v0, _ = run_backward_wave(feas_params, nodes, state, goal_xy, walls, cfg=cfg, failed_edges=failed_edges)
    return sub, k_used, v0, int(nodes.shape[0])


def plan_hybrid(
    feas_params,
    bwd_params,
    fwd_params,
    cloud_bank: RunnallsCloudBank,
    state: np.ndarray,
    goal_xy: np.ndarray,
    walls: np.ndarray,
    rng: np.random.Generator,
    *,
    cfg: BackLoopConfig = DEFAULT_CONFIG,
    failed_edges: list[tuple[np.ndarray, np.ndarray]] | None = None,
    filter_collisions: bool = True,
) -> tuple[np.ndarray, int, float, int]:
    """Headline zero-grid planner: Runnalls (2007) lived clouds + bidirectional 1-step MDN bridge."""
    gen_nodes = build_bidir_mdn_clouds(
        bwd_params,
        fwd_params,
        state,
        goal_xy,
        walls,
        rng,
        fwd_rounds=2,
        bwd_rounds=3,
        max_nodes=80,
        filter_collisions=filter_collisions,
    )
    if len(cloud_bank.means) > 0:
        extras: list[np.ndarray] = [
            m for m in cloud_bank.means if float(np.min(np.linalg.norm(gen_nodes[:, :4] - m[None, :4], axis=1))) > 0.13
        ]
        if float(state[4]) > 0.5:
            seen_boxes = [state[2:4].copy()]
            for m in cloud_bank.means:
                b = m[2:4]
                if all(float(np.linalg.norm(b - sb)) > 0.16 for sb in seen_boxes):
                    seen_boxes.append(b.copy())
                    if max(abs(float(goal_xy[0] - b[0])), abs(float(goal_xy[1] - b[1]))) > (AGENT_RADIUS + BOX_RADIUS):
                        g_seed = np.array([goal_xy[0], goal_xy[1], b[0], b[1], 1.0], dtype=np.float32)
                        if float(np.min(np.linalg.norm(gen_nodes[:, :4] - g_seed[None, :4], axis=1))) > 0.13:
                            extras.append(g_seed)
                if len(seen_boxes) >= 6:
                    break
        nodes = np.vstack([gen_nodes, np.stack(extras, axis=0)]).astype(np.float32) if extras else gen_nodes
    else:
        nodes = gen_nodes
    sub, k_used, v0, _ = run_backward_wave(feas_params, nodes, state, goal_xy, walls, cfg=cfg, failed_edges=failed_edges)
    return sub, k_used, v0, int(nodes.shape[0])


def _segment_is_clear(p0: np.ndarray, p1: np.ndarray, walls: np.ndarray, *, n_checks: int = 10) -> bool:
    """Analytical straight-line collision check against known AABB geometry ``walls``."""
    for t in np.linspace(0.0, 1.0, n_checks):
        pt = (1.0 - t) * p0[:2] + t * p1[:2]
        if is_in_collision(pt, walls, margin=AGENT_RADIUS):
            return False
    return True


def plan_classical_prm_dijkstra(
    state: np.ndarray,
    goal_xy: np.ndarray,
    walls_obs: np.ndarray,
    rng: np.random.Generator,
    *,
    n_spatial: int = 54,
    cfg: BackLoopConfig = DEFAULT_CONFIG,
    failed_edges: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, int, int]:
    """Classical 2D PRM + Dijkstra baseline operating on observed AABB geometry ``walls_obs``.

    Uses exact analytical line-of-sight collision checks against ``walls_obs``. When
    ``failed_edges`` is provided (``+Surp``), applies the exact same continuous Gaussian
    edge-inhibition kernel as BackLoop before running Dijkstra, enabling a fair comparison
    of online stall repair under partial observability.
    """
    nodes = build_random_prm_clouds(state, goal_xy, walls_obs, rng, n_spatial=n_spatial)
    n = nodes.shape[0]
    dist = np.full(n, np.inf, dtype=np.float64)
    prev = np.full(n, -1, dtype=np.int32)
    visited = np.zeros(n, dtype=bool)
    dist[0] = 0.0

    # Optional continuous +Surp inhibition mask matching run_backward_wave
    keep_mat = np.ones((n, n), dtype=np.float64)
    if failed_edges:
        for f_src, f_dst in failed_edges:
            d_src = np.sum((nodes[:, :4] - f_src[None, :4]) ** 2, axis=1)
            d_dst = np.sum((nodes[:, :4] - f_dst[None, :4]) ** 2, axis=1)
            inhibit = np.exp(-0.5 * d_src[:, None] / (cfg.inhibit_src_sigma ** 2)) * np.exp(
                -0.5 * d_dst[None, :] / (cfg.inhibit_dst_sigma ** 2)
            )
            keep_mat = keep_mat * (1.0 - cfg.inhibit_strength * inhibit)

    # Precompute analytical collision-free local adjacency within MAX_MACRO_REACH
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(nodes[j, :2] - nodes[i, :2]))
            if d <= MAX_MACRO_REACH and _segment_is_clear(nodes[i], nodes[j], walls_obs):
                if keep_mat[i, j] >= cfg.edge_thresh:
                    adj[i].append((j, d))
                if keep_mat[j, i] >= cfg.edge_thresh:
                    adj[j].append((i, d))

    # Dijkstra from node 0 (state) to node 1 (goal)
    for _ in range(n):
        u = -1
        best = np.inf
        for i in range(n):
            if not visited[i] and dist[i] < best:
                best = dist[i]
                u = i
        if u == -1 or u == 1:
            break
        visited[u] = True
        for v, w in adj[u]:
            nd = dist[u] + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u

    if not np.isfinite(dist[1]):
        fb = state.copy()
        fb[:2] = goal_xy
        return fb, 0, n
    cur = 1
    hops = 0
    while prev[cur] != 0 and prev[cur] != -1:
        cur = int(prev[cur])
        hops += 1
    return nodes[cur].copy(), hops + 1, n


def plan_one_step_bc(params, state: np.ndarray, goal_xy: np.ndarray, walls: np.ndarray) -> np.ndarray:
    x = jnp.concatenate([
        jnp.asarray(state, jnp.float32),
        jnp.asarray(goal_xy, jnp.float32),
        jnp.asarray(walls, jnp.float32).reshape(-1),
    ])
    delta = np.asarray(apply_mlp(params, x), dtype=np.float32)
    nxt = state.copy()
    nxt[:4] = np.clip(state[:4] + delta, -0.88, 0.88)
    if state[4] < 0.5:
        nxt[2:4] = 0.0
    return nxt


@jax.jit
def _quasimetric_chain_grad_jax(k_arr: jnp.ndarray, params, s0: jnp.ndarray, g_xy: jnp.ndarray, w: jnp.ndarray) -> jnp.ndarray:
    def _energy(knots):
        pts = jnp.concatenate([s0[None, :], knots], axis=0)
        si, sj = pts[:-1], pts[1:]
        w_rep = jnp.broadcast_to(w[None, :, :], (si.shape[0], MAX_WALLS, WALL_FEAT_DIM))
        d = quasimetric_dist_jax(params, si, sj, w_rep)
        # Geodesic energy (squared segment quasimetric) enforces equal knot spacing and prevents collapse onto s0
        return jnp.sum(d ** 2) + 6.0 * jnp.sum((knots[-1, :2] - g_xy) ** 2)

    return jax.grad(_energy)(k_arr)


def plan_quasimetric(
    params,
    state: np.ndarray,
    goal_xy: np.ndarray,
    walls: np.ndarray,
    *,
    n_knots: int = 4,
    n_loops: int = 12,
    eta: float = 0.45,
) -> tuple[np.ndarray, int]:
    """Continuous gradient-descent chain planner over the learned 1-step quasimetric potential."""
    s0 = jnp.asarray(state, jnp.float32)
    w = jnp.asarray(walls, jnp.float32)
    g_xy = jnp.asarray(goal_xy, jnp.float32)
    g = jnp.array([goal_xy[0], goal_xy[1], state[2], state[3], state[4]], jnp.float32)
    alphas = jnp.linspace(0.0, 1.0, n_knots + 1, dtype=jnp.float32)[1:, None]
    knots = (1.0 - alphas) * s0[None, :] + alphas * g[None, :]
    mask = jnp.array([1.0, 1.0, float(state[4]), float(state[4]), 0.0], dtype=jnp.float32)
    loops_used = n_loops
    for lp in range(1, n_loops + 1):
        gk = _quasimetric_chain_grad_jax(knots, params, s0, g_xy, w) * mask[None, :]
        nxt = knots + eta * jnp.clip(-0.18 * gk, -0.25, 0.25)
        nxt = nxt.at[:, :2].set(jnp.clip(nxt[:, :2], -0.88, 0.88))
        nxt = nxt.at[:, 2:4].set(jnp.clip(nxt[:, 2:4], -0.80, 0.80) if float(state[4]) > 0.5 else 0.0)
        nxt = nxt.at[:, 4].set(s0[4])
        if float(jnp.sqrt(jnp.mean((nxt - knots) ** 2))) < 5e-3:
            loops_used = lp
            knots = nxt
            break
        knots = nxt
    # Pick the furthest knot along the optimized chain within one macro reach (avoids Zeno sub-threshold stalls)
    knots_np = np.asarray(knots, dtype=np.float32)
    chosen = knots_np[0]
    for kn in knots_np:
        if float(np.linalg.norm(kn[:2] - state[:2])) <= MAX_MACRO_REACH:
            chosen = kn
        else:
            break
    return chosen.copy(), loops_used
