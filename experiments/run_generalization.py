"""Zero-shot OOD topology generalization & partial-observability (hidden-obstacle) benchmarks.

Experiment A (Zero-Shot OOD Topology):
    Trains strictly on 1-step snippets from ONLY (OpenGoal, TwoRooms, FourRooms) — zero
    exposure to UBarrier or SlalomBaffle — and evaluates zero-shot on unseen UBarrier and
    SlalomBaffle arenas.

Experiment B (Partial Observability / Unmapped Obstacles):
    Evaluates the exact same 1-step weights (zero retraining, zero map updates) on:
      - ``HiddenDoorTrap``: two-door wall where the closer doorway is secretly sealed in true
        physics but absent from ``walls_obs``.
      - ``BlindUBarrier``: entire concave U-barrier omitted from ``walls_obs`` (``walls_obs = 0``).
    Compares static ``ClassicalPRM-Dijkstra`` (on ``walls_obs``), ``BackLoop (No-Surp)``, and
    ``BackLoop (+Surp)`` (Grid and grid-free BiDirMDN).

Usage:
    JAX_PLATFORMS=cpu python experiments/run_generalization.py \
        --n-snippets 12000 --n-eval 24 --seeds 0 1 2 3 4 \
        --out results/generalization_ood_partial.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from backloop.envs import MAX_WALLS, sample_episodes, sample_hidden_door_trap
from backloop.eval import evaluate_episode
from backloop.models import (
    collect_one_step_dataset,
    train_backward_mdn,
    train_feasibility_net,
    train_forward_mdn,
)


def run_seed(
    *,
    train_seed: int,
    eval_seed: int,
    n_snippets: int,
    n_eval: int,
    feas_steps: int,
    mdn_steps: int,
) -> dict:
    train_tasks = ("OpenGoal", "TwoRooms", "FourRooms")
    ds = collect_one_step_dataset(n_snippets=n_snippets, seed=train_seed, tasks=train_tasks)
    feas, _ = train_feasibility_net(ds, steps=feas_steps, seed=train_seed + 3)
    bwd, _ = train_backward_mdn(ds, steps=mdn_steps, seed=train_seed + 5)
    fwd, _ = train_forward_mdn(ds, steps=mdn_steps, seed=train_seed + 7)
    models = {"feas": feas, "bwd": bwd, "fwd": fwd}

    # --- Experiment A: Zero-Shot OOD Topology Generalization ---
    ood_configs = [
        ("GreedySys1", "GreedySys1", False),
        ("BackLoop-Grid (No-Surp)", "BackLoop-Grid", False),
        ("BackLoop-Grid (+Surp)", "BackLoop-Grid", True),
        ("BackLoop-BiDirMDN (No-Surp)", "BackLoop-BiDirMDN", False),
        ("BackLoop-BiDirMDN (+Surp)", "BackLoop-BiDirMDN", True),
    ]
    ood_results: dict[str, dict[str, dict[str, float]]] = {}
    for t_i, task in enumerate(("TwoRooms", "FourRooms", "UBarrier", "SlalomBaffle")):
        eps = sample_episodes(task, n_eval, seed=eval_seed + t_i * 100)
        ood_results[task] = {}
        for label, method, use_surp in ood_configs:
            rng = np.random.default_rng(eval_seed + 777)
            rows = [evaluate_episode(method, ep, models, rng, use_surp=use_surp) for ep in eps]
            ood_results[task][label] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}

    # --- Experiment B: Partial Observability / Unmapped Obstacles ---
    po_configs = [
        ("ClassicalPRM-Dijkstra (No-Surp)", "ClassicalPRM-Dijkstra", False),
        ("ClassicalPRM-Dijkstra (+Surp)", "ClassicalPRM-Dijkstra", True),
        ("BackLoop-Grid (No-Surp)", "BackLoop-Grid", False),
        ("BackLoop-Grid (+Surp)", "BackLoop-Grid", True),
        ("BackLoop-BiDirMDN (No-Surp)", "BackLoop-BiDirMDN", False),
        ("BackLoop-BiDirMDN (+Surp)", "BackLoop-BiDirMDN", True),
    ]
    po_results: dict[str, dict[str, dict[str, float]]] = {}

    rng_hd = np.random.default_rng(eval_seed + 901)
    hdt_pairs = [sample_hidden_door_trap(rng_hd) for _ in range(n_eval)]
    po_results["HiddenDoorTrap"] = {}
    for label, method, use_surp in po_configs:
        rng = np.random.default_rng(eval_seed + 777)
        rows = [
            evaluate_episode(method, ep, models, rng, use_surp=use_surp, max_macros=18, walls_obs=w_obs)
            for ep, w_obs in hdt_pairs
        ]
        po_results["HiddenDoorTrap"][label] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}

    zero_w = np.zeros((MAX_WALLS, 5), dtype=np.float32)
    blind_eps = sample_episodes("UBarrier", n_eval, seed=eval_seed + 902)
    po_results["BlindUBarrier"] = {}
    for label, method, use_surp in po_configs:
        rng = np.random.default_rng(eval_seed + 777)
        rows = [
            evaluate_episode(method, ep, models, rng, use_surp=use_surp, max_macros=26, walls_obs=zero_w)
            for ep in blind_eps
        ]
        po_results["BlindUBarrier"][label] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}

    return {
        "train_seed": train_seed,
        "eval_seed": eval_seed,
        "train_tasks": list(train_tasks),
        "n_samples": int(ds.s_pre.shape[0]),
        "ood": ood_results,
        "partial_obs": po_results,
    }


def _aggregate_block(seed_runs: list[dict], key: str) -> dict:
    ddof = 1 if len(seed_runs) > 1 else 0
    tasks = list(seed_runs[0][key].keys())
    methods = list(seed_runs[0][key][tasks[0]].keys())
    metrics = list(seed_runs[0][key][tasks[0]][methods[0]].keys())
    agg: dict[str, dict[str, dict[str, float]]] = {}
    for task in tasks:
        agg[task] = {}
        for m in methods:
            row: dict[str, float] = {}
            for k in metrics:
                vals = [float(r[key][task][m][k]) for r in seed_runs]
                row[k] = float(np.mean(vals))
                row[f"{k}_std"] = float(np.std(vals, ddof=ddof))
            agg[task][m] = row
    return agg


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BackLoop OOD topology and partial-observability benchmarks.")
    parser.add_argument("--n-snippets", type=int, default=12_000)
    parser.add_argument("--n-eval", type=int, default=24)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--feas-steps", type=int, default=3000)
    parser.add_argument("--mdn-steps", type=int, default=2200)
    parser.add_argument("--out", type=Path, default=Path("results/generalization_ood_partial.json"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    seed_runs: list[dict] = []
    for seed in args.seeds:
        ts = time.perf_counter()
        print(f"\n[Seed {seed}] Training OOD 1-step models ({args.n_snippets:,} snippets on OpenGoal/TwoRooms/FourRooms)...")
        run = run_seed(
            train_seed=seed,
            eval_seed=5000 + seed * 1000,
            n_snippets=args.n_snippets,
            n_eval=args.n_eval,
            feas_steps=args.feas_steps,
            mdn_steps=args.mdn_steps,
        )
        print(f"[Seed {seed}] Done in {time.perf_counter() - ts:.1f}s")
        seed_runs.append(run)

    ood_agg = _aggregate_block(seed_runs, "ood")
    po_agg = _aggregate_block(seed_runs, "partial_obs")

    payload = {
        "train_tasks": ["OpenGoal", "TwoRooms", "FourRooms"],
        "ood_held_out_tasks": ["UBarrier", "SlalomBaffle"],
        "partial_obs_tasks": ["HiddenDoorTrap", "BlindUBarrier"],
        "seeds": args.seeds,
        "n_eval_per_task": args.n_eval,
        "ood_aggregate": ood_agg,
        "partial_obs_aggregate": po_agg,
        "per_seed": seed_runs,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")

    print("\n=== Experiment A: Zero-Shot OOD Topology Generalization (Success % ± std) ===")
    for m in ood_agg["UBarrier"]:
        cols = [f"{t[:10]}={100*ood_agg[t][m]['success']:5.1f}±{100*ood_agg[t][m]['success_std']:4.1f}%" for t in ood_agg]
        print(f"  {m:28s} | " + " | ".join(cols))

    print("\n=== Experiment B: Partial Observability / Hidden Obstacles (Success % ± std) ===")
    for m in po_agg["HiddenDoorTrap"]:
        cols = [f"{t:14s}={100*po_agg[t][m]['success']:5.1f}±{100*po_agg[t][m]['success_std']:4.1f}%" for t in po_agg]
        print(f"  {m:28s} | " + " | ".join(cols))

    print(f"\nSaved verified generalization results to {args.out} ({payload['elapsed_sec']:.1f}s total).")


if __name__ == "__main__":
    main()
