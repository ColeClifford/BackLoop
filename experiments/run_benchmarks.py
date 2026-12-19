"""Reproducible 6-task continuous planning benchmark suite for BackLoop.

Trains every model strictly on 1-step-only exploratory snippets across all six
environments (OpenGoal, TwoRooms, FourRooms, SlalomBaffle, UBarrier, BlockedDoor)
and evaluates standard baselines alongside BackLoop variants (No-Surp and +Surp)
across held-out randomized test worlds.

Usage:
    JAX_PLATFORMS=cpu python experiments/run_benchmarks.py \
        --n-snippets 24000 --n-eval 24 --seeds 0 1 2 3 4 --out results/benchmark_6tasks.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from backloop.envs import PLANNING_TASKS
from backloop.eval import run_suite_benchmark


def aggregate_seeds(seed_runs: list[dict]) -> dict:
    """Compute per-task, per-method mean and std across independent training/eval seeds."""
    tasks = seed_runs[0]["tasks"]
    methods = list(seed_runs[0]["results"][tasks[0]].keys())
    metrics = list(seed_runs[0]["results"][tasks[0]][methods[0]].keys())

    ddof = 1 if len(seed_runs) > 1 else 0
    agg: dict[str, dict[str, dict[str, float]]] = {}
    for task in tasks:
        agg[task] = {}
        for m in methods:
            row: dict[str, float] = {}
            for k in metrics:
                vals = [float(r["results"][task][m][k]) for r in seed_runs]
                row[k] = float(np.mean(vals))
                row[f"{k}_std"] = float(np.std(vals, ddof=ddof))
            agg[task][m] = row

    # Overall mean across the 5 obstacle tasks (excluding trivial OpenGoal)
    obstacle_tasks = [t for t in tasks if t != "OpenGoal"]
    overall: dict[str, dict[str, float]] = {}
    for m in methods:
        seed_means = [
            float(np.mean([r["results"][t][m]["success"] for t in obstacle_tasks]))
            for r in seed_runs
        ]
        all6_means = [
            float(np.mean([r["results"][t][m]["success"] for t in tasks]))
            for r in seed_runs
        ]
        overall[m] = {
            "obstacle5_success": float(np.mean(seed_means)),
            "obstacle5_success_std": float(np.std(seed_means, ddof=ddof)),
            "all6_success": float(np.mean(all6_means)),
            "all6_success_std": float(np.std(all6_means, ddof=ddof)),
        }

    train_summary = {
        "n_samples_mean": float(np.mean([r["train"]["n_samples"] for r in seed_runs])),
        "n_samples_per_seed": [int(r["train"]["n_samples"]) for r in seed_runs],
        "val_1step_acc": float(np.mean([r["train"]["val_1step_acc"] for r in seed_runs])),
        "val_1step_tp": float(np.mean([r["train"]["val_1step_tp"] for r in seed_runs])),
        "val_1step_fp": float(np.mean([r["train"]["val_1step_fp"] for r in seed_runs])),
    }

    return {
        "tasks": tasks,
        "obstacle_tasks": obstacle_tasks,
        "methods": methods,
        "seeds": [int(r["train_seed"]) for r in seed_runs],
        "n_eval_per_task": int(seed_runs[0]["n_eval_per_task"]),
        "train_summary": train_summary,
        "aggregate": agg,
        "overall": overall,
        "per_seed": seed_runs,
    }


def print_summary_table(payload: dict) -> None:
    tasks = payload["tasks"]
    methods = payload["methods"]
    agg = payload["aggregate"]
    overall = payload["overall"]

    print("\n=== BackLoop 6-Task Continuous Planning Benchmark (Success %) ===")
    hdr = f"{'Method':28s} | " + " | ".join(f"{t[:10]:>10s}" for t in tasks) + " |  Obs-5 Avg"
    print(hdr)
    print("-" * len(hdr))
    for m in methods:
        cols = [f"{100.0 * agg[t][m]['success']:9.1f}%" for t in tasks]
        obs5 = 100.0 * overall[m]["obstacle5_success"]
        print(f"{m:28s} | " + " | ".join(cols) + f" | {obs5:9.1f}%")

    print("\n=== Adaptive Early-Exit Depth k* (First Macro Plan) ===")
    for m in ("BackLoop-Grid (+Surp)", "BackLoop-BiDirMDN (+Surp)", "BackLoop-Hybrid (+Surp)"):
        if m not in methods:
            continue
        ks = " | ".join(f"{t[:6]}={agg[t][m]['first_loops']:.2f}" for t in tasks)
        print(f"  {m:28s}: {ks}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the BackLoop 6-task planning benchmark.")
    parser.add_argument("--n-snippets", type=int, default=24_000, help="Total 1-step training snippets.")
    parser.add_argument("--n-eval", type=int, default=24, help="Held-out test episodes per task per seed.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="Training seeds to run.")
    parser.add_argument("--feas-steps", type=int, default=3000, help="Feasibility critic Adam steps.")
    parser.add_argument("--mdn-steps", type=int, default=2600, help="Backward/Forward MDN Adam steps.")
    parser.add_argument("--lived-macros", type=int, default=90, help="Lived exploratory macros for Runnalls banks.")
    parser.add_argument("--out", type=Path, default=Path("results/benchmark_6tasks.json"), help="Output JSON path.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    seed_runs: list[dict] = []
    for seed in args.seeds:
        ts = time.perf_counter()
        print(f"\n[Seed {seed}] Training 1-step models ({args.n_snippets:,} snippets) & evaluating {args.n_eval} eps/task...")
        run = run_suite_benchmark(
            tasks=PLANNING_TASKS,
            n_snippets=args.n_snippets,
            n_eval_per_task=args.n_eval,
            train_seed=seed,
            eval_seed=1000 + seed * 1000,
            lived_macros_per_world=args.lived_macros,
            feas_steps=args.feas_steps,
            mdn_steps=args.mdn_steps,
            include_baselines=True,
        )
        tr = run["train"]
        print(
            f"[Seed {seed}] Done in {time.perf_counter() - ts:.1f}s | "
            f"1-step val acc={tr['val_1step_acc']:.3f} (TP={tr['val_1step_tp']:.3f}, FP={tr['val_1step_fp']:.3f})"
        )
        seed_runs.append(run)

    payload = aggregate_seeds(seed_runs)
    payload["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print_summary_table(payload)
    print(f"\nSaved verified benchmark results to {args.out} ({payload['elapsed_sec']:.1f}s total).")


if __name__ == "__main__":
    main()
