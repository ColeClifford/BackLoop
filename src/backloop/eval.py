"""Closed-loop multi-task benchmark evaluator for BackLoop."""
from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp
import numpy as np

from backloop.clouds import RunnallsCloudBank, collect_lived_visits, runnalls_compress_visits
from backloop.envs import (
    GOAL_RADIUS,
    MACRO_MICRO_STEPS,
    PLANNING_TASKS,
    PlanningEpisode,
    PlanningTask,
    run_sys1_macro,
    sample_episodes,
)
from backloop.models import (
    collect_one_step_dataset,
    eval_feasibility_pairs_jax,
    train_backward_mdn,
    train_feasibility_net,
    train_forward_mdn,
    train_one_step_bc,
    train_quasimetric,
)
from backloop.planner import (
    DEFAULT_CONFIG,
    BackLoopConfig,
    plan_backward_gen,
    plan_bidir_gen,
    plan_classical_prm_dijkstra,
    plan_grid_loop,
    plan_hybrid,
    plan_one_step_bc,
    plan_quasimetric,
    plan_rand_prm,
    plan_runnalls_mem,
)


def evaluate_episode(
    method: str,
    ep: PlanningEpisode,
    models: dict,
    rng: np.random.Generator,
    *,
    cloud_bank: RunnallsCloudBank | None = None,
    use_surp: bool = False,
    cfg: BackLoopConfig = DEFAULT_CONFIG,
    max_macros: int = 14,
    walls_obs: np.ndarray | None = None,
) -> dict[str, float]:
    """Run one unseen continuous planning episode closed-loop (System-2 macro -> System-1 micro).

    When ``walls_obs`` is provided (partial observability / stale map), planners only see
    ``walls_obs`` while physical execution ``run_sys1_macro`` runs against ground-truth ``ep.walls``.
    """
    plan_walls = ep.walls if walls_obs is None else walls_obs
    cur = ep.start.copy()
    loops_list: list[int] = []
    node_counts: list[int] = []
    macros_used = 0
    stalls = 0
    planned_push = 0.0
    box_start = ep.start[2:4].copy()
    failed_edges: list[tuple[np.ndarray, np.ndarray]] = []

    for _ in range(max_macros):
        if float(np.linalg.norm(cur[:2] - ep.goal_xy)) <= GOAL_RADIUS:
            break
        fe = failed_edges if use_surp else None
        n_nodes = 0
        if method == "GreedySys1":
            sub = cur.copy()
            sub[:2] = ep.goal_xy
            k_used = 0
        elif method == "ClassicalPRM-Dijkstra":
            sub, k_used, n_nodes = plan_classical_prm_dijkstra(
                cur, ep.goal_xy, plan_walls, rng, cfg=cfg, failed_edges=fe
            )
        elif method == "OneStepBC":
            sub = plan_one_step_bc(models["bc"], cur, ep.goal_xy, plan_walls)
            k_used = 1
        elif method == "QuasimetricLoop":
            sub, k_used = plan_quasimetric(models["qm"], cur, ep.goal_xy, plan_walls)
        elif method == "BackLoop-K1":
            sub, k_used, _, n_nodes = plan_grid_loop(
                models["feas"], cur, ep.goal_xy, plan_walls, rng, cfg=replace(cfg, k_max=1), failed_edges=None
            )
        elif method == "BackLoop-Grid":
            sub, k_used, _, n_nodes = plan_grid_loop(
                models["feas"], cur, ep.goal_xy, plan_walls, rng, cfg=cfg, failed_edges=fe
            )
        elif method == "BackLoop-RandPRM":
            sub, k_used, _, n_nodes = plan_rand_prm(
                models["feas"], cur, ep.goal_xy, plan_walls, rng, cfg=cfg, failed_edges=fe
            )
        elif method == "BackLoop-BwdMDN":
            sub, k_used, _, n_nodes = plan_backward_gen(
                models["feas"], models["bwd"], cur, ep.goal_xy, plan_walls, rng, cfg=cfg, failed_edges=fe
            )
        elif method == "BackLoop-BiDirMDN":
            sub, k_used, _, n_nodes = plan_bidir_gen(
                models["feas"], models["bwd"], models["fwd"], cur, ep.goal_xy, plan_walls, rng, cfg=cfg, failed_edges=fe
            )
        elif method == "BackLoop-BiDirMDN-NoFilter":
            sub, k_used, _, n_nodes = plan_bidir_gen(
                models["feas"], models["bwd"], models["fwd"], cur, ep.goal_xy, plan_walls, rng,
                cfg=cfg, failed_edges=fe, filter_collisions=False,
            )
        elif method == "BackLoop-BiDirMDN-NoTrunc":
            sub, k_used, _, n_nodes = plan_bidir_gen(
                models["feas"], models["bwd"], models["fwd"], cur, ep.goal_xy, plan_walls, rng,
                cfg=replace(cfg, truncate_goal=False, goal_sigma=0.45), failed_edges=fe,
            )
        elif method == "BackLoop-Runnalls":
            if cloud_bank is None:
                raise ValueError("BackLoop-Runnalls requires a non-None cloud_bank.")
            sub, k_used, _, n_nodes = plan_runnalls_mem(
                models["feas"], cloud_bank, cur, ep.goal_xy, plan_walls, cfg=cfg, failed_edges=fe
            )
        elif method == "BackLoop-Hybrid":
            if cloud_bank is None:
                raise ValueError("BackLoop-Hybrid requires a non-None cloud_bank.")
            sub, k_used, _, n_nodes = plan_hybrid(
                models["feas"], models["bwd"], models["fwd"], cloud_bank, cur, ep.goal_xy, plan_walls, rng,
                cfg=cfg, failed_edges=fe,
            )
        else:
            raise ValueError(f"Unknown method: {method!r}")

        if ep.start[4] > 0.5 and float(np.linalg.norm(sub[2:4] - cur[2:4])) > 0.08:
            planned_push = 1.0
        prev = cur.copy()
        cur, _ = run_sys1_macro(cur, sub, ep.walls, max_micro=MACRO_MICRO_STEPS)
        sub_err = float(np.linalg.norm(cur[:4] - sub[:4]))
        moved = float(np.linalg.norm(cur[:4] - prev[:4]))
        if moved < 0.04:
            stalls += 1
        if sub_err > 0.22 or moved < 0.04:
            failed_edges.append((prev.copy(), sub.copy()))
        loops_list.append(k_used)
        node_counts.append(n_nodes)
        macros_used += 1

    final_dist = float(np.linalg.norm(cur[:2] - ep.goal_xy))
    box_moved = float(np.linalg.norm(cur[2:4] - box_start)) if ep.start[4] > 0.5 else 0.0
    return {
        "success": float(final_dist <= GOAL_RADIUS),
        "final_dist": final_dist,
        "macros": float(macros_used),
        "first_loops": float(loops_list[0]) if loops_list else 0.0,
        "mean_loops": float(np.mean(loops_list)) if loops_list else 0.0,
        "stalls": float(stalls),
        "box_moved": box_moved,
        "planned_push": planned_push,
        "mean_nodes": float(np.mean(node_counts)) if node_counts else 0.0,
    }


def run_suite_benchmark(
    *,
    tasks: tuple[PlanningTask, ...] = PLANNING_TASKS,
    n_snippets: int = 24_000,
    n_eval_per_task: int = 24,
    train_seed: int = 0,
    eval_seed: int = 1000,
    lived_macros_per_world: int = 90,
    feas_steps: int = 3000,
    mdn_steps: int = 2600,
    include_baselines: bool = True,
) -> dict:
    """Train all models strictly on 1-step-only data and evaluate across all planning tasks."""
    ds = collect_one_step_dataset(n_snippets=n_snippets, seed=train_seed, tasks=tasks)
    feas_p, feas_loss = train_feasibility_net(ds, steps=feas_steps, seed=train_seed + 3)
    bwd_p, bwd_loss = train_backward_mdn(ds, steps=mdn_steps, seed=train_seed + 5)
    fwd_p, fwd_loss = train_forward_mdn(ds, steps=mdn_steps, seed=train_seed + 7)
    models: dict = {"feas": feas_p, "bwd": bwd_p, "fwd": fwd_p}
    losses = {"feas": feas_loss, "bwd_mdn": bwd_loss, "fwd_mdn": fwd_loss}

    if include_baselines:
        bc_p, bc_loss = train_one_step_bc(ds, steps=1600, seed=train_seed + 1)
        qm_p, qm_loss = train_quasimetric(ds, steps=2200, seed=train_seed + 2)
        models["bc"] = bc_p
        models["qm"] = qm_p
        losses["bc"] = bc_loss
        losses["quasimetric"] = qm_loss

    # Held-out 1-step validation accuracy
    ds_val = collect_one_step_dataset(n_snippets=1200, seed=eval_seed + 99, tasks=tasks)
    val_probs = np.asarray(
        eval_feasibility_pairs_jax(
            feas_p, jnp.asarray(ds_val.s_pre), jnp.asarray(ds_val.s_target), jnp.asarray(ds_val.walls)
        )
    )
    val_preds = (val_probs >= DEFAULT_CONFIG.edge_thresh).astype(np.float32)
    val_acc = float(np.mean(val_preds == ds_val.feasible))
    neg = ds_val.feasible <= 0.5
    pos = ds_val.feasible > 0.5
    val_fp = float(np.mean(val_preds[neg] > 0.5)) if np.any(neg) else 0.0
    val_tp = float(np.mean(val_preds[pos] > 0.5)) if np.any(pos) else 0.0

    configs: list[tuple[str, str, bool]] = []
    if include_baselines:
        configs.extend([
            ("GreedySys1", "GreedySys1", False),
            ("OneStepBC", "OneStepBC", False),
            ("QuasimetricLoop", "QuasimetricLoop", False),
            ("BackLoop-K1", "BackLoop-K1", False),
        ])
    configs.extend([
        ("BackLoop-Grid (No-Surp)", "BackLoop-Grid", False),
        ("BackLoop-Grid (+Surp)", "BackLoop-Grid", True),
        ("BackLoop-RandPRM (+Surp)", "BackLoop-RandPRM", True),
        ("BackLoop-BiDirMDN (No-Surp)", "BackLoop-BiDirMDN", False),
        ("BackLoop-BiDirMDN (+Surp)", "BackLoop-BiDirMDN", True),
        ("BackLoop-BiDirMDN-NoFilter (+Surp)", "BackLoop-BiDirMDN-NoFilter", True),
        ("BackLoop-BiDirMDN-NoTrunc (+Surp)", "BackLoop-BiDirMDN-NoTrunc", True),
        ("BackLoop-Runnalls (No-Surp)", "BackLoop-Runnalls", False),
        ("BackLoop-Runnalls (+Surp)", "BackLoop-Runnalls", True),
        ("BackLoop-Hybrid (No-Surp)", "BackLoop-Hybrid", False),
        ("BackLoop-Hybrid (+Surp)", "BackLoop-Hybrid", True),
    ])

    results: dict[str, dict[str, dict[str, float]]] = {}
    for t_i, task in enumerate(tasks):
        eps = sample_episodes(task, n_eval_per_task, seed=eval_seed + t_i * 100)
        mem_rng = np.random.default_rng(eval_seed + 555 + t_i * 31)
        banks = [
            runnalls_compress_visits(collect_lived_visits(ep, mem_rng, n_macros=lived_macros_per_world), max_clouds=56)
            for ep in eps
        ]
        results[task] = {}
        for label, method, use_surp in configs:
            rng = np.random.default_rng(eval_seed + 777)
            rows = [
                evaluate_episode(method, ep, models, rng, cloud_bank=bank, use_surp=use_surp)
                for ep, bank in zip(eps, banks)
            ]
            results[task][label] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}

    return {
        "train": {
            "n_samples": int(ds.s_pre.shape[0]),
            "feasible_rate": float(np.mean(ds.feasible)),
            "val_1step_acc": val_acc,
            "val_1step_tp": val_tp,
            "val_1step_fp": val_fp,
            "losses": losses,
        },
        "tasks": list(tasks),
        "n_eval_per_task": n_eval_per_task,
        "train_seed": train_seed,
        "eval_seed": eval_seed,
        "results": results,
    }
