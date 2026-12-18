"""BackLoop quickstart: train strictly on 1-step snippets and solve unseen multi-hop puzzles.

Runs in ~15 seconds on CPU:
  1. Collects a strictly 1-step local dataset (zero multi-step demonstrations).
  2. Trains the 1-step feasibility critic E_theta and bidirectional 1-step MDNs.
  3. Solves unseen OpenGoal, TwoRooms, UBarrier, and BlockedDoor episodes comparing
     GreedySys1 vs. BackLoop (No-Surp and +Surp) and printing adaptive loop counts k*.
"""
from __future__ import annotations

import time

import numpy as np

from backloop import (
    collect_one_step_dataset,
    evaluate_episode,
    sample_episodes,
    train_backward_mdn,
    train_feasibility_net,
    train_forward_mdn,
)


def main() -> None:
    t0 = time.perf_counter()
    tasks = ("OpenGoal", "TwoRooms", "UBarrier", "BlockedDoor")
    print("[BackLoop] Collecting strictly 1-step exploratory snippets...")
    ds = collect_one_step_dataset(n_snippets=6_000, seed=0, tasks=tasks)
    print(f"  Collected {ds.s_pre.shape[0]:,} 1-step snippets (feasible rate: {ds.feasible.mean():.2%})")

    print("[BackLoop] Training 1-step feasibility critic and bidirectional 1-step MDNs...")
    feas, f_loss = train_feasibility_net(ds, steps=1200, seed=3)
    bwd, b_loss = train_backward_mdn(ds, steps=1000, seed=5)
    fwd, fw_loss = train_forward_mdn(ds, steps=1000, seed=7)
    models = {"feas": feas, "bwd": bwd, "fwd": fwd}
    print(f"  Final losses -> E_theta: {f_loss:.4f} | Bwd-MDN: {b_loss:.3f} | Fwd-MDN: {fw_loss:.3f}")

    print("\n[BackLoop] Evaluating on 8 unseen worlds per task (No-Surp vs +Surp):")
    header = f"{'Task':14s} | {'GreedySys1':>10s} | {'BiDir (No-Surp)':>15s} | {'BiDir (+Surp)':>13s} | {'Mean k*':>7s}"
    print(header)
    print("-" * len(header))

    for i, task in enumerate(tasks):
        eps = sample_episodes(task, 8, seed=2000 + i * 100)
        g_rows = [evaluate_episode("GreedySys1", ep, models, np.random.default_rng(10 + j)) for j, ep in enumerate(eps)]
        n_rows = [
            evaluate_episode("BackLoop-BiDirMDN", ep, models, np.random.default_rng(10 + j), use_surp=False)
            for j, ep in enumerate(eps)
        ]
        s_rows = [
            evaluate_episode("BackLoop-BiDirMDN", ep, models, np.random.default_rng(10 + j), use_surp=True)
            for j, ep in enumerate(eps)
        ]
        g_ok = 100.0 * np.mean([r["success"] for r in g_rows])
        n_ok = 100.0 * np.mean([r["success"] for r in n_rows])
        s_ok = 100.0 * np.mean([r["success"] for r in s_rows])
        k_star = np.mean([r["first_loops"] for r in s_rows])
        print(f"{task:14s} | {g_ok:9.1f}% | {n_ok:14.1f}% | {s_ok:12.1f}% | {k_star:7.2f}")

    print(f"\nDone in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
