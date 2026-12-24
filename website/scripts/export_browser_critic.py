#!/usr/bin/env python3
"""Train and export the real 1-step factorized neural critic E_theta for live browser inference.

Trains strictly on 1-step local transitions (24,000 snippets, 3,000 Adam steps,
matching paper Section 2.1 / Table 1), verifies float16 quantization parity,
and writes compact base64-encoded float16 weights (~130 KB raw / ~85 KB gzipped)
to ``website/data/critic_weights.json`` alongside exact JAX parity test vectors.
"""
from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from backloop.envs import sample_episodes
from backloop.eval import evaluate_episode
from backloop.models import (
    collect_one_step_dataset,
    eval_feasibility_pairs_jax,
    train_feasibility_net,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = REPO_ROOT / "website" / "data" / "critic_weights.json"


def _pack_layer(w: np.ndarray, b: np.ndarray) -> dict:
    w16 = np.asarray(w, dtype="<f2")
    b16 = np.asarray(b, dtype="<f2")
    return {
        "shape": [int(w16.shape[0]), int(w16.shape[1])],
        "w_f16_b64": base64.b64encode(w16.tobytes()).decode("ascii"),
        "b_f16_b64": base64.b64encode(b16.tobytes()).decode("ascii"),
    }


def _roundtrip_f16(params: dict) -> dict:
    out = {}
    for k in ("base", "wall"):
        out[k] = [
            (jnp.asarray(np.asarray(w, dtype=np.float16).astype(np.float32)),
             jnp.asarray(np.asarray(b, dtype=np.float16).astype(np.float32)))
            for w, b in params[k]
        ]
    return out


def main() -> None:
    t0 = time.perf_counter()
    print("[export] Collecting strictly 1-step dataset (24,000 snippets, seed=0)...")
    ds = collect_one_step_dataset(n_snippets=24_000, seed=0)
    print(f"  Collected {ds.s_pre.shape[0]:,} transitions (feasible={ds.feasible.mean():.2%})")

    print("[export] Training factorized 1-step critic E_theta (3,000 steps)...")
    params, final_loss = train_feasibility_net(ds, steps=3000, seed=0)

    # Evaluate held-out 1-step accuracy on fresh seed=999
    ds_val = collect_one_step_dataset(n_snippets=3_000, seed=999)
    p_f32 = np.asarray(
        eval_feasibility_pairs_jax(params, jnp.asarray(ds_val.s_pre), jnp.asarray(ds_val.s_target), jnp.asarray(ds_val.walls))
    )
    params_f16 = _roundtrip_f16(params)
    p_f16 = np.asarray(
        eval_feasibility_pairs_jax(params_f16, jnp.asarray(ds_val.s_pre), jnp.asarray(ds_val.s_target), jnp.asarray(ds_val.walls))
    )
    max_q_err = float(np.max(np.abs(p_f32 - p_f16)))
    acc = float(np.mean((p_f16 >= 0.5) == (ds_val.feasible > 0.5)))
    neg = ds_val.feasible <= 0.5
    fp = float(np.mean(p_f16[neg] >= 0.5))
    print(f"  Val acc={acc*100:.2f}%, FP={fp*100:.2f}%, max f16 prob diff={max_q_err:.6f}")

    # Sanity-check closed-loop RandPRM (+Surp) with f16-quantized weights
    models = {"feas": params_f16}
    for task in ("UBarrier", "SlalomBaffle"):
        eps = sample_episodes(task, 12, seed=2026)
        ok = np.mean([
            evaluate_episode("BackLoop-RandPRM", ep, models, np.random.default_rng(i), use_surp=True)["success"]
            for i, ep in enumerate(eps)
        ])
        print(f"  Sanity BackLoop-RandPRM (+Surp) on {task}: {ok*100:.1f}%")

    # Parity test vectors (for exact Node.js / JS verification)
    parity_cases = []
    for idx in (0, 5, 17, 42, 103):
        parity_cases.append({
            "s_i": [float(x) for x in ds_val.s_pre[idx]],
            "s_j": [float(x) for x in ds_val.s_target[idx]],
            "walls": [[float(x) for x in row] for row in ds_val.walls[idx]],
            "expected_prob": float(p_f16[idx]),
        })

    param_count = sum(int(np.asarray(w).size + np.asarray(b).size) for k in ("base", "wall") for w, b in params[k])
    payload = {
        "meta": {
            "model": "BackLoop factorized 1-step critic E_theta",
            "param_count": param_count,
            "dtype": "float16",
            "gelu_approximate": True,
            "n_snippets": 24000,
            "n_transitions": int(ds.s_pre.shape[0]),
            "train_steps": 3000,
            "seed": 0,
            "val_1step_acc": round(acc, 4),
            "val_1step_fp": round(fp, 4),
            "max_f16_diff": round(max_q_err, 6),
        },
        "base": [_pack_layer(np.asarray(w), np.asarray(b)) for w, b in params["base"]],
        "wall": [_pack_layer(np.asarray(w), np.asarray(b)) for w, b in params["wall"]],
        "parity_cases": parity_cases,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w") as f:
        json.dump(payload, f, separators=(",", ":"))
    size_kb = OUT_PATH.stat().st_size / 1024.0
    print(f"Saved {OUT_PATH} ({param_count:,} params, {size_kb:.1f} KB, elapsed={time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
