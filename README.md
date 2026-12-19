# BackLoop

**Multi-Hop Continuous Planning via 1-Step Local Learning and Early-Exit Backward Stitching**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![JAX](https://img.shields.io/badge/backend-JAX%20%2B%20NumPy-orange.svg)](pyproject.toml)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/main.pdf)
[![Project Page](https://img.shields.io/badge/Project%20Page-Interactive-009E73.svg)](https://coleclifford.github.io/BackLoop/)

Most learned planners have to train on multi-step trajectories as long as the hardest test-time puzzle. **BackLoop** trains strictly on **single short 1-step moves** (zero multi-hop demonstrations, zero shortest-path oracles), then solves unseen 4-to-6-hop mazes and 4D crate-pushing puzzles by rippling value backward from a local goal cloud and suppressing hallucinated neural shortcuts after a single wall bump (`+Surp`).

![BackLoop backward wavefront, online +Surp inhibition, and shared-loop architecture](paper/figures/fig1_mechanism.png)

---

## Quickstart (~15 seconds on CPU)

```bash
git clone https://github.com/ColeClifford/BackLoop.git
cd BackLoop
pip install -e ".[dev]"
JAX_PLATFORMS=cpu python examples/quickstart.py
```

Or use the library directly in Python:

```python
import numpy as np
from backloop import (
    collect_one_step_dataset,
    evaluate_episode,
    sample_episodes,
    train_backward_mdn,
    train_feasibility_net,
    train_forward_mdn,
)

# 1. Collect strictly 1-step local transitions (zero multi-hop trajectories)
ds = collect_one_step_dataset(n_snippets=6_000, seed=0)

# 2. Train 1-step feasibility critic + bidirectional 1-step MDNs
feas, _ = train_feasibility_net(ds, steps=1200, seed=3)
bwd, _  = train_backward_mdn(ds, steps=1000, seed=5)
fwd, _  = train_forward_mdn(ds, steps=1000, seed=7)
models  = {"feas": feas, "bwd": bwd, "fwd": fwd}

# 3. Solve unseen U-shaped traps ("UBarrier") with grid-free backward stitching + wall-bump self-correction
eps = sample_episodes("UBarrier", 8, seed=2026)
rows = [
    evaluate_episode("BackLoop-BiDirMDN", ep, models, np.random.default_rng(i), use_surp=True)
    for i, ep in enumerate(eps)
]
print(f"UBarrier success: {100 * np.mean([r['success'] for r in rows]):.1f}%")
```

---

## Core Idea

1. **Train strictly on 1-step local transitions.** Using only single-macro exploratory snippets (`24,000` snippets/seed, ~27,006 transitions after hindsight relabeling), train a local feasibility critic $E_\theta(s_i, s_j \mid W) \in [0, 1]$ (given wall layout $W$) and lightweight 8-mode bidirectional 1-step Mixture Density Networks ($q_\psi, q_\phi$).
2. **Build compact continuous state clouds.** Form ~47–78 candidate waypoints via bidirectional 1-step MDN expansion (`BiDirMDN`, zero prior exploration), exact Runnalls (2007) KL-bound compression of episodic visits (`Runnalls` / `Hybrid`, $M_{\max}=56$), uniform collision-free PRM (`RandPRM`), or a lattice reference (`Grid`).
3. **Run a shared-weight backward loop with early exit.** Seed a strictly local truncated Gaussian value cloud $V^{(0)}$ around the goal (exact `0` outside $2.2\sigma_g$, eliminating misleading global Euclidean gradients) and iterate:
   $$V^{(k)}_i = \max\!\Big(V^{(k-1)}_i,\; \max_j \gamma\, \tilde{E}_{ij}\, V^{(k-1)}_j\Big)$$
   halting at the earliest pass $k^* \le 12$ where $V^{(k^*)}[s_{\text{now}}] > \theta_{\text{halt}}$.
4. **Suppress neural hallucinations online (`+Surp`).** When the fast local motor controller (System-1) stalls on a hallucinated shortcut through a thin wall, a zero-retraining Gaussian inhibition kernel suppresses that edge neighborhood before the next replan.

---

## Benchmarks & Verified 5-Seed Results

All six tasks share a unified 5D continuous state $s = (a_x, a_y, b_x, b_y, b_{\text{on}}) \in [-1, 1]^4 \times \{0, 1\}$ with up to 6 solid AABB walls:

- **`OpenGoal`** *(1–2 hops)* — Empty arena sanity check & early-exit baseline.
- **`TwoRooms`** *(2–3 hops)* — Randomized dividing wall with a single doorway.
- **`FourRooms`** *(3–5 hops)* — Four-quadrant cross-maze with 4 randomized doorways (diagonal start/goal).
- **`SlalomBaffle`** *(4–6 hops)* — Staggered double-baffle S/Z-curve corridor.
- **`UBarrier`** *(4–5 hops)* — Concave bug-trap pocket requiring moving away from the goal first.
- **`BlockedDoor`** *(4–6 hops)* — 4D manipulation: an oversized square crate plugs the doorway and jams if pushed East, requiring a sideways push before crossing.

All learned models train on the exact same 1-step dataset (`24,000` snippets/seed; mean held-out 1-step accuracy `94.1%`, TP `94.0%`, FP `4.7%`) and are evaluated closed-loop across **5 independent seeds × 24 unseen randomized worlds per task** (`120` test episodes/task, `720` episodes/method; unbiased sample std `ddof=1`; verified output in [`results/benchmark_6tasks.json`](results/benchmark_6tasks.json)):

| Method | OpenGoal | TwoRooms | FourRooms | SlalomBaffle | UBarrier | BlockedDoor | **Obs-5 Avg** | Obs-5 Nodes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `GreedySys1` | 100.0% | 0.0% | 5.8% | 0.0% | 0.0% | 0.0% | **1.2 ± 0.5%** | — |
| `OneStepBC` (unlooped) | 100.0% | 0.0% | 5.8% | 0.0% | 0.0% | 1.7% | **1.5 ± 0.7%** | — |
| `BackLoop-K1` ($K_{\max}=1$ abl.) | 100.0% | 10.8% | 5.8% | 0.0% | 0.0% | 4.2% | **4.2 ± 1.7%** | 55.6 |
| `QuasimetricLoop` | 100.0% | 36.7% | 38.3% | 0.0% | 0.0% | 40.0% | **23.0 ± 4.5%** | — |
| `BackLoop-BiDirMDN-NoTrunc (+Surp)` | 100.0% | 85.8% | 96.7% | 0.0% | 0.0% | 80.8% | **52.7 ± 1.9%** | 45.7 |
| `BackLoop-BiDirMDN-NoFilter (+Surp)` | 100.0% | 100.0% | 100.0% | 50.0% | 67.5% | 94.2% | **82.3 ± 5.5%** | 61.8 |
| `BackLoop-Runnalls (No-Surp)` | 100.0% | 60.0% | 72.5% | 4.2% | 13.3% | 46.7% | **39.3 ± 7.1%** | 58.2 |
| `BackLoop-Runnalls (+Surp)` | 100.0% | 77.5% | 81.7% | 5.0% | 75.0% | 54.2% | **58.7 ± 4.4%** | 58.2 |
| `BackLoop-Hybrid (No-Surp)` | 100.0% | 87.5% | 91.7% | 68.3% | 11.7% | 87.5% | **69.3 ± 9.5%** | 76.8 |
| `BackLoop-BiDirMDN (No-Surp)` | 100.0% | 89.2% | 94.2% | 78.3% | 41.7% | 78.3% | **76.3 ± 8.3%** | 47.0 |
| `BackLoop-Grid (No-Surp)` | 100.0% | 92.5% | 94.2% | 97.5% | 93.3% | 100.0% | **95.5 ± 3.6%** | 59.9 |
| **`BackLoop-BiDirMDN (+Surp)`** | **100.0%** | **100.0%** | **100.0%** | 95.8% | 98.3% | 83.3% | **95.5 ± 2.7%** | 47.0 |
| **`BackLoop-Hybrid (+Surp)`** | **100.0%** | **100.0%** | **100.0%** | 93.3% | 97.5% | 90.8% | **96.3 ± 3.3%** | 77.5 |
| `BackLoop-RandPRM (+Surp)` | 100.0% | 100.0% | 100.0% | **99.2%** | **100.0%** | 97.5% | **99.3 ± 1.1%** | 56.1 |
| **`BackLoop-Grid (+Surp)`** | **100.0%** | **100.0%** | **100.0%** | 98.3% | **100.0%** | **99.2%** | **99.5 ± 0.5%** | 60.2 |

### Key Takeaways
- **Backward stitching escapes local minima:** `QuasimetricLoop` solves `OpenGoal` (`100%`) and simple single-barrier tasks (`36.7%–40.0%`), but collapses to `0.0%` on `SlalomBaffle` and `UBarrier`. Backward stitching lifts obstacle success to **`95.5%–99.5%`** from the exact same 1-step data.
- **Strictly local goal seeding is decisive:** Replacing local truncated goal seeding ($\sigma_g=0.14$) with broad untruncated Euclidean shaping (`NoTrunc`, $\sigma_g=0.45$) collapses both `SlalomBaffle` and `UBarrier` to `0.0%` (`95.5% → 52.7%` overall).
- **Online `+Surp` resolves false-positive ghost edges:** Suppressing stalled transitions lifts `UBarrier` from `41.7% → 98.3%` (`BiDirMDN`) and `11.7% → 97.5%` (`Hybrid`) with zero retraining.
- **No-collision-filter ablation (`NoFilter`):** Even with analytical collision checks disabled during MDN expansion, $E_\theta$ + `+Surp` alone retains **`82.3%`** obstacle success (`100%` on `TwoRooms`/`FourRooms`, `94.2%` on `BlockedDoor`).

---

## Reproducing All Results, Figures & Tests

```bash
# Run unit + end-to-end verification tests (~12s on CPU)
JAX_PLATFORMS=cpu pytest -v

# Reproduce the full 6-task, 5-seed benchmark & ablations (~10 min on CPU)
JAX_PLATFORMS=cpu python experiments/run_benchmarks.py \
    --n-snippets 24000 --n-eval 24 --seeds 0 1 2 3 4 \
    --out results/benchmark_6tasks.json

# Regenerate paper vector figures (requires `pip install -e ".[figures]"`)
JAX_PLATFORMS=cpu python paper/scripts/make_figures.py

# Preview the interactive project page locally
python -m http.server 8000 --directory website
```

---

## Repository Structure

| Path | Description |
|---|---|
| `src/backloop/envs.py` | 6 continuous benchmarks, AABB + crate-jam physics, System-1 local controller |
| `src/backloop/clouds.py` | Exact pairwise Runnalls (2007) KL-bound Gaussian mixture state-cloud compression |
| `src/backloop/models.py` | Strictly 1-step dataset collector + JAX trainers (`E_theta`, MDNs, BC, Quasimetric) |
| `src/backloop/planner.py` | Shared backward Bellman loop, truncated goal cloud, early exit, `+Surp`, cloud builders |
| `src/backloop/eval.py` | Closed-loop episode evaluator and multi-task suite runner |
| `examples/quickstart.py` | ~15-second CPU end-to-end walkthrough |
| `experiments/run_benchmarks.py` | Full multi-seed CLI reproducing `results/benchmark_6tasks.json` |
| `results/benchmark_6tasks.json` | Verified 5-seed × 24-episode × 6-task benchmark & ablation outputs |
| `tests/test_backloop.py` | Physics, Runnalls KL, Quasimetric sanity, early-exit, `+Surp`, and planning tests |
| `website/` | Zero-build Distill/Tufte interactive ELI5 project page (`index.html`, `styles.css`, `data/`) |
| `paper/` | LaTeX manuscript (`main.tex`, `references.bib`, `Makefile`, `figures/`, `scripts/make_figures.py`) |

---

## Citation

```bibtex
@article{clifford2026backloop,
  title   = {BackLoop: Multi-Hop Continuous Planning via 1-Step Local Learning and Early-Exit Backward Stitching},
  author  = {Clifford, Cole},
  year    = {2026},
  url     = {https://github.com/ColeClifford/BackLoop},
  note    = {Preprint and open-source implementation}
}
```

## License

MIT License — see [LICENSE](LICENSE).
