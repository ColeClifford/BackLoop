# BackLoop

**Multi-Hop Continuous Planning via 1-Step Local Learning and Early-Exit Backward Stitching**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![JAX](https://img.shields.io/badge/backend-JAX%20%2B%20NumPy-orange.svg)](pyproject.toml)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/main.pdf)
[![Project Page](https://img.shields.io/badge/Project%20Page-Interactive-009E73.svg)](https://coleclifford.github.io/BackLoop/)

---

## Core Idea

Standard multi-step planners and imitation learners require training trajectories as long as the hardest test-time horizon. **BackLoop** flips the learning problem:

1. **Train strictly on 1-step local transitions.** Using only single-macro exploratory snippets (zero multi-hop demonstrations, zero long rollouts), train a local feasibility critic $E_\theta(s_i, s_j \mid \text{env}) \in [0, 1]$ and lightweight bidirectional 1-step Mixture Density Networks (MDNs).
2. **Compress lived experience into bounded state clouds.** Optionally summarize visited states online via Runnalls (2007) KL-bound Gaussian mixture reduction (`max_clouds = 72`), and bridge unseen gaps with 1-step bidirectional MDN proposals — requiring **no spatial grid**.
3. **Run a shared-weight backward loop with adaptive early exit.** Seed a strictly local truncated Gaussian value cloud $V^{(0)}$ at the goal (zero global Euclidean heuristic tail) and apply the same 1-step backward operator recursively:
   $$V^{(k)}_i = \max\!\Big(V^{(k-1)}_i,\; \max_j \gamma\, E_{ij}\, V^{(k-1)}_j\Big)$$
   Halting **early** at the first loop pass $k^*$ where the wave reaches the current state ($V^{(k^*)}[s_{\text{now}}] > \theta_{\text{halt}}$).
4. **Suppress neural hallucinations online (`+Surp`).** When a fast System-1 local controller stalls on a chosen 1-hop subgoal, a zero-retraining surprise inhibition kernel suppresses that neighborhood edge before the next replan — breaking false-positive shortcut traps in one retry.

---

## Verified 6-Task Benchmark Results

All learned methods below were trained **exclusively on 1-step exploratory snippets** (`27,041` samples across 6 tasks; held-out 1-step validation accuracy `94.4%`, TP `94.3%`, FP `4.5%`) and evaluated closed-loop across **2 independent seeds × 24 unseen randomized worlds per task** (`48` test episodes per task, `288` episodes per method; verified output saved in [`results/benchmark_6tasks.json`](results/benchmark_6tasks.json)).

| Method | OpenGoal | TwoRooms | FourRooms | SlalomBaffle | UBarrier | BlockedDoor | **Obs-5 Avg** | Mean Nodes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `GreedySys1` | 100.0% | 0.0% | 4.2% | 0.0% | 0.0% | 0.0% | **0.8 ± 0.0%** | — |
| `OneStepBC` (unlooped) | 100.0% | 0.0% | 4.2% | 0.0% | 0.0% | 2.1% | **1.2 ± 0.4%** | — |
| `QuasimetricLoop` | 8.3% | 4.2% | 4.2% | 0.0% | 0.0% | 0.0% | **1.7 ± 0.8%** | — |
| `BackLoop-K1` (1-pass ablation) | 100.0% | 12.5% | 4.2% | 0.0% | 0.0% | 4.2% | **4.2 ± 0.8%** | 55.5 |
| `BackLoop-Runnalls (No-Surp)` | 100.0% | 60.4% | 66.7% | 6.2% | 10.4% | 45.8% | **37.9 ± 2.1%** | 43.3 |
| `BackLoop-Runnalls (+Surp)` | 100.0% | 77.1% | 79.2% | 8.3% | 81.2% | 58.3% | **60.8 ± 1.7%** | 43.3 |
| `BackLoop-Hybrid (No-Surp)` | 100.0% | 87.5% | 97.9% | 64.6% | 8.3% | 95.8% | **70.8 ± 6.7%** | 71.6 |
| `BackLoop-BiDirMDN (No-Surp)` | 100.0% | 95.8% | 97.9% | 75.0% | 20.8% | 91.7% | **76.2 ± 2.1%** | 53.9 |
| `BackLoop-Grid (No-Surp)` | 100.0% | 93.8% | 93.8% | 97.9% | 87.5% | 100.0% | **94.6 ± 2.9%** | 60.4 |
| **`BackLoop-Hybrid (+Surp)`** | **100.0%** | **100.0%** | **100.0%** | **93.8%** | **93.8%** | **97.9%** | **97.1 ± 2.1%** | 72.3 |
| **`BackLoop-BiDirMDN (+Surp)`** | **100.0%** | **100.0%** | **100.0%** | **95.8%** | **100.0%** | **93.8%** | **97.9 ± 0.4%** | 53.3 |
| **`BackLoop-Grid (+Surp)`** | **100.0%** | **100.0%** | **100.0%** | **97.9%** | **100.0%** | **97.9%** | **99.2 ± 0.0%** | 60.2 |

### Adaptive Early-Exit Depth ($k^*$, First Macro Plan)

Test-time loop compute scales automatically with task topology using the **exact same weights**:

| Method | OpenGoal | TwoRooms | UBarrier | FourRooms | BlockedDoor | SlalomBaffle |
|---|---:|---:|---:|---:|---:|---:|
| `BackLoop-Grid (+Surp)` | 1.79 | 3.98 | 3.90 | 3.77 | 4.33 | 7.73 |
| `BackLoop-BiDirMDN (+Surp)` | 1.48 | 2.65 | 3.00 | 3.27 | 10.10 | 8.06 |
| `BackLoop-Hybrid (+Surp)` | 1.48 | 2.58 | 2.58 | 3.23 | 4.79 | 7.04 |

Three key takeaways from the verified runs:
- **Looping creates multi-hop planning from 1-step data:** Fixing the exact same critic at $K=1$ yields `4.2%` on the 5 obstacle tasks; looping backward lifts success to `97.1%–99.2%`.
- **Online `+Surp` resolves neural false positives without retraining:** On the concave `UBarrier` trap, suppressing stalled ghost edges lifts `BackLoop-BiDirMDN` from `20.8% -> 100.0%` and `BackLoop-Hybrid` from `8.3% -> 93.8%`.
- **Hybrid memory + MDN bridges unseen corridors and speeds up manipulation:** Combining Runnalls clouds with bidirectional 1-step MDNs rescues `SlalomBaffle` (`8.3% -> 93.8%` over pure memory) while cutting `BlockedDoor` early-exit depth in half (`k* = 4.79` vs `10.10`).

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

# 3. Solve unseen UBarrier bug-traps with grid-free backward stitching + online +Surp
eps = sample_episodes("UBarrier", 8, seed=2026)
rows = [
    evaluate_episode("BackLoop-BiDirMDN", ep, models, np.random.default_rng(i), use_surp=True)
    for i, ep in enumerate(eps)
]
print(f"UBarrier success: {100 * np.mean([r['success'] for r in rows]):.1f}%")
```

---

## Benchmarks Included

All six benchmarks share a unified 5D continuous state $s = (a_x, a_y, b_x, b_y, b_{\text{on}}) \in [-1, 1]^4 \times \{0, 1\}$ with solid AABB walls and optional movable square-crate physics:

1. **`OpenGoal`** *(1–2 hops)* — Open arena sanity check & early-exit baseline.
2. **`TwoRooms`** *(2–3 hops)* — Randomized dividing wall with a single doorway.
3. **`FourRooms`** *(3–5 hops)* — Classic 4-quadrant maze with 4 randomized doorways (diagonal start/goal).
4. **`SlalomBaffle`** *(4–6 hops)* — Staggered double-baffle S/Z-curve corridor requiring alternating detours.
5. **`UBarrier`** *(4–5 hops)* — Concave bug-trap pocket requiring moving away from the goal before wrapping around either wing.
6. **`BlockedDoor`** *(4–6 hops)* — 4D manipulation + navigation: a solid square crate wider than the doorway jams if pushed East, requiring a sideways push before crossing into Room 2.

---

## Reproducing All Results & Tests

```bash
# Run unit + end-to-end verification tests (~10s on CPU)
JAX_PLATFORMS=cpu pytest -v

# Reproduce the full 6-task, 2-seed, 12-method benchmark (~2.8 min on CPU)
JAX_PLATFORMS=cpu python experiments/run_benchmarks.py \
    --n-snippets 24000 --n-eval 24 --seeds 0 1 \
    --out results/benchmark_6tasks.json

# Open the zero-build interactive project page locally
python -m http.server 8000 --directory website
```

---

## Repository Structure

| Path | Description |
|---|---|
| `src/backloop/envs.py` | 6 continuous planning benchmarks, AABB + crate-jam physics, fast System-1 controller |
| `src/backloop/clouds.py` | Online Runnalls (2007) KL-bound Gaussian mixture state-cloud compression |
| `src/backloop/models.py` | Strictly 1-step dataset collector + JAX trainers (`E_theta`, Bwd/Fwd MDNs, BC, Quasimetric) |
| `src/backloop/planner.py` | Shared backward Bellman loop, truncated goal cloud, early-exit gate, `+Surp` inhibition |
| `src/backloop/eval.py` | Closed-loop episode evaluator and multi-task suite runner |
| `examples/quickstart.py` | ~15-second CPU end-to-end walkthrough |
| `experiments/run_benchmarks.py` | Full multi-seed CLI reproducing `results/benchmark_6tasks.json` |
| `results/benchmark_6tasks.json` | Verified 2-seed × 24-episode × 6-task benchmark outputs |
| `tests/test_backloop.py` | Physics, Runnalls KL invariants, early-exit wave, `+Surp`, and planning tests |
| `website/index.html` | Zero-build interactive project page & architecture flow visualizer |
| `paper/` | LaTeX manuscript (`main.tex`, `references.bib`, `Makefile`) |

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
