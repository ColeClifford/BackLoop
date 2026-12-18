"""Unit and end-to-end verification tests for BackLoop."""
from __future__ import annotations

import numpy as np
import pytest

from backloop.clouds import collect_lived_visits, runnalls_compress_visits, runnalls_kl_cost_pair
from backloop.envs import (
    BOX_RADIUS,
    GOAL_RADIUS,
    MACRO_MICRO_STEPS,
    MAX_STEP,
    MAX_WALLS,
    PLANNING_TASKS,
    STATE_DIM,
    is_in_collision,
    run_sys1_macro,
    sample_episode,
    sample_episodes,
)
from backloop.eval import evaluate_episode
from backloop.models import (
    MDN_MODES,
    collect_one_step_dataset,
    propose_mdn_modes_jax,
    train_backward_mdn,
    train_feasibility_net,
    train_forward_mdn,
)
from backloop.planner import BackLoopConfig, run_backward_wave


def test_all_six_envs_geometry_and_greedy_baseline() -> None:
    """Greedy System-1 must clear OpenGoal (~100%) and fail all 5 obstacle benchmarks."""
    for task in PLANNING_TASKS:
        eps = sample_episodes(task, 16, seed=123)
        succ = 0
        for ep in eps:
            assert ep.start.shape == (STATE_DIM,)
            assert ep.goal_xy.shape == (2,)
            assert ep.walls.shape == (MAX_WALLS, 5)
            assert not is_in_collision(ep.start[:2], ep.walls)
            assert not is_in_collision(ep.goal_xy, ep.walls)

            cur = ep.start.copy()
            for _ in range(14):
                cur, _ = run_sys1_macro(cur, ep.goal_xy, ep.walls)
                if float(np.linalg.norm(cur[:2] - ep.goal_xy)) <= GOAL_RADIUS:
                    succ += 1
                    break
        if task == "OpenGoal":
            assert succ == 16
        else:
            assert succ == 0, f"GreedySys1 leaked through {task} ({succ}/16)"


def test_blocked_door_crate_jams_east_but_clears_sideways() -> None:
    """Pushing the crate straight East jams it in the doorway; sideways push unblocks Room 2."""
    ep = sample_episode("BlockedDoor", np.random.default_rng(7))
    assert ep.start[4] > 0.5

    # Pushing straight toward goal jams the crate (crate width 2*BOX_RADIUS=0.36 > gap 0.24)
    cur = ep.start.copy()
    for _ in range(12):
        cur, _ = run_sys1_macro(cur, ep.goal_xy, ep.walls)
    assert cur[0] < ep.door_xy[0] - 0.05, "Agent should not cross a plugged doorway"
    assert abs(cur[2] - ep.start[2]) < 0.06, "Crate should jam against doorway jambs"

    # Multi-hop sideways push: approach above/below crate -> push sideways -> cross door -> goal
    dy_clear = 0.42 if ep.door_xy[1] <= 0.0 else -0.42
    waypoints = [
        np.array([ep.start[2], ep.start[3] - np.sign(dy_clear) * (BOX_RADIUS + 0.14), ep.start[2], ep.start[3], 1.0], dtype=np.float32),
        np.array([ep.start[2], ep.start[3] + dy_clear * 0.6, ep.start[2], ep.start[3] + dy_clear, 1.0], dtype=np.float32),
        np.array([ep.door_xy[0] - 0.15, ep.door_xy[1], ep.start[2], ep.start[3] + dy_clear, 1.0], dtype=np.float32),
        np.array([ep.door_xy[0] + 0.25, ep.door_xy[1], ep.start[2], ep.start[3] + dy_clear, 1.0], dtype=np.float32),
        np.array([ep.goal_xy[0], ep.goal_xy[1], ep.start[2], ep.start[3] + dy_clear, 1.0], dtype=np.float32),
    ]
    cur = ep.start.copy()
    for wp in waypoints:
        for _ in range(2):
            cur, _ = run_sys1_macro(cur, wp, ep.walls)
    assert float(np.linalg.norm(cur[:2] - ep.goal_xy)) <= GOAL_RADIUS + 0.05


def test_one_step_dataset_locality_and_balance() -> None:
    """Dataset must contain strictly local 1-step snippets with balanced positive/negative labels."""
    ds = collect_one_step_dataset(n_snippets=1800, seed=0)
    assert ds.s_pre.shape[1] == STATE_DIM
    assert ds.s_target.shape == ds.s_pre.shape
    assert ds.walls.shape[1:] == (MAX_WALLS, 5)
    # Every positive transition is a single local 1-step macro (max displacement <= MACRO_MICRO_STEPS * MAX_STEP)
    pos = ds.feasible > 0.5
    agent_deltas = np.linalg.norm(ds.s_post[pos, :2] - ds.s_pre[pos, :2], axis=-1)
    assert float(agent_deltas.max()) <= MACRO_MICRO_STEPS * MAX_STEP + 1e-4
    # Both feasible successes and hard collision/jam negatives are represented
    pos_rate = float(ds.feasible.mean())
    assert 0.40 <= pos_rate <= 0.95, f"Unexpected feasible balance: {pos_rate:.3f}"


def test_runnalls_kl_reduction_invariants() -> None:
    """Runnalls (2007) KL compression must conserve mass, obey K_max, and keep distinct clusters."""
    # KL merge cost is strictly non-negative and zero for identical components
    c_zero = runnalls_kl_cost_pair(
        0.5, np.zeros(4), np.full(4, 0.01),
        0.5, np.zeros(4), np.full(4, 0.01),
    )
    assert c_zero >= 0.0 and c_zero < 1e-6

    c_far = runnalls_kl_cost_pair(
        0.5, np.zeros(4), np.full(4, 0.01),
        0.5, np.ones(4), np.full(4, 0.01),
    )
    assert c_far > 1.0

    # Compressing lived visits preserves normalized total mass and caps cloud count
    ep = sample_episode("FourRooms", np.random.default_rng(11))
    visits = collect_lived_visits(ep, np.random.default_rng(12), n_macros=40)
    bank = runnalls_compress_visits(visits, max_clouds=24)
    assert 1 <= bank.means.shape[0] <= 24
    assert bank.means.shape[1] == STATE_DIM
    assert bank.variances.shape == (bank.means.shape[0], 4)
    assert np.isclose(float(bank.weights.sum()), float(visits.shape[0]), atol=1e-4)
    assert np.all(bank.weights > 0.0)


def test_end_to_end_backloop_wave_early_exit_surp_and_planning() -> None:
    """End-to-end check: MDN distribution, early-exit wave, +Surp suppression, and TwoRooms planning."""
    tasks = ("OpenGoal", "TwoRooms", "UBarrier")
    ds = collect_one_step_dataset(n_snippets=3600, seed=0, tasks=tasks)
    feas, _ = train_feasibility_net(ds, steps=900, seed=1)
    bwd, _ = train_backward_mdn(ds, steps=800, seed=2)
    fwd, _ = train_forward_mdn(ds, steps=800, seed=3)
    models = {"feas": feas, "bwd": bwd, "fwd": fwd}

    # Check MDN output shapes & probability normalization
    ep0 = sample_episode("TwoRooms", np.random.default_rng(5))
    cand, pi, stds = propose_mdn_modes_jax(bwd, ep0.start[None, :], ep0.walls)
    assert cand.shape == (1, MDN_MODES, STATE_DIM)
    assert pi.shape == (1, MDN_MODES)
    assert stds.shape == (1, MDN_MODES, 4)
    assert np.allclose(np.sum(pi, axis=-1), 1.0, atol=1e-4)

    # Check backward wave early-exit depth scaling and +Surp inhibition on a clean 3-hop chain
    empty_walls = np.zeros((MAX_WALLS, 5), dtype=np.float32)
    nodes = np.array([
        [-0.75, 0.0, 0.0, 0.0, 0.0],
        [-0.35, 0.0, 0.0, 0.0, 0.0],
        [0.05, 0.0, 0.0, 0.0, 0.0],
        [0.45, 0.0, 0.0, 0.0, 0.0],
        [0.75, 0.0, 0.0, 0.0, 0.0],
    ], dtype=np.float32)
    goal_xy = np.array([0.75, 0.0], dtype=np.float32)
    cfg = BackLoopConfig(k_max=10, halt_thresh=0.15)
    sub_far, k_far, v_far, _ = run_backward_wave(feas, nodes, nodes[0], goal_xy, empty_walls, cfg=cfg)
    assert 2 <= k_far <= 6, f"Expected multi-hop early-exit k* in [2, 6], got {k_far}"
    assert v_far > 0.15
    assert sub_far[0] > nodes[0, 0] + 0.15

    # Closer start exits in strictly fewer loops
    nodes_near = np.array([
        [0.45, 0.0, 0.0, 0.0, 0.0],
        [0.75, 0.0, 0.0, 0.0, 0.0],
    ], dtype=np.float32)
    _, k_near, _, _ = run_backward_wave(feas, nodes_near, nodes_near[0], goal_xy, empty_walls, cfg=cfg)
    assert k_near == 1 and k_near < k_far

    # +Surp inhibition on the chosen 1st hop suppresses V(s_now) cleanly
    _, _, v_sup, _ = run_backward_wave(
        feas, nodes, nodes[0], goal_xy, empty_walls, cfg=cfg, failed_edges=[(nodes[0], sub_far)]
    )
    assert v_sup < v_far * 0.5

    # Evaluate on unseen TwoRooms episodes: BackLoop must clearly beat GreedySys1 & BackLoop-K1
    eps = sample_episodes("TwoRooms", 8, seed=999)
    g_ok = np.mean([evaluate_episode("GreedySys1", ep, models, np.random.default_rng(i))["success"] for i, ep in enumerate(eps)])
    k1_ok = np.mean([evaluate_episode("BackLoop-K1", ep, models, np.random.default_rng(i))["success"] for i, ep in enumerate(eps)])
    bl_rows = [
        evaluate_episode("BackLoop-BiDirMDN", ep, models, np.random.default_rng(i), use_surp=True)
        for i, ep in enumerate(eps)
    ]
    bl_ok = np.mean([r["success"] for r in bl_rows])
    assert g_ok == 0.0
    assert k1_ok <= 0.25
    assert bl_ok >= 0.75, f"Expected BackLoop-BiDirMDN (+Surp) >= 75% on TwoRooms, got {bl_ok:.2%}"
