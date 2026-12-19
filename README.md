# BackLoop

**Multi-Hop Continuous Planning via 1-Step Local Learning and Early-Exit Backward Stitching**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![JAX](https://img.shields.io/badge/backend-JAX%20%2B%20NumPy-orange.svg)](pyproject.toml)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/main.pdf)
[![Project Page](https://img.shields.io/badge/Project%20Page-Interactive-009E73.svg)](https://coleclifford.github.io/BackLoop/)

Most learned planners have to train on multi-step trajectories as long as the hardest test-time puzzle. **BackLoop** trains strictly on **single short 1-step moves** (zero multi-hop demonstrations, zero shortest-path oracles), then solves unseen 4-to-6-hop mazes, 4D crate-pushing puzzles, **brand-new OOD maze topologies**, and **unmapped invisible barriers** by rippling value backward from a local goal cloud and suppressing stalled transitions online (`+Surp`).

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

# 2. Train factorized 1-step feasibility critic + bidirectional 1-step MDNs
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

1. **Train a factorized 1-step critic strictly on single short moves.** Using only single-macro exploratory snippets (`24,000` snippets/seed, ~27,006 transitions after hindsight relabeling), train a translation- and permutation-invariant per-wall critic $E_\theta(s_i, s_j \mid W) = \sigma(\ell_{\text{base}}(s_i, s_j)) \prod_{m} \sigma(\ell_{\text{wall}}(s_i, s_j, W_m))$ (given wall layout $W$, raw relative coordinates only—zero hand-crafted SDFs) and 8-mode bidirectional 1-step Mixture Density Networks ($q_\psi, q_\phi$).
2. **Build compact continuous state clouds.** Form ~47–77 candidate waypoints via bidirectional 1-step MDN expansion (`BiDirMDN`, zero prior exploration), exact Runnalls (2007) KL-bound compression of episodic visits (`Runnalls` / `Hybrid`, $M_{\max}=56$), uniform collision-free PRM (`RandPRM`), or a lattice reference (`Grid`).
3. **Run a shared-weight backward loop with early exit.** Seed a strictly local truncated Gaussian value cloud $V^{(0)}$ around the goal (exact `0` outside $2.2\sigma_g$, avoiding global Euclidean pull and premature halting) and iterate:
   $$V^{(k)}_i = \max\!\Big(V^{(k-1)}_i,\; \max_j \gamma\, \tilde{E}_{ij}\, V^{(k-1)}_j\Big)$$
   halting at the earliest pass $k^* \le 12$ where $V^{(k^*)}[s_{\text{now}}] > \theta_{\text{halt}}$.
4. **Suppress neural hallucinations & unmapped barriers online (`+Surp`).** When the fast local motor controller (System-1) stalls, a zero-retraining continuous Gaussian inhibition kernel suppresses that edge neighborhood across fresh receding-horizon replans.

---

## Verified 5-Seed Results

### 1. Six-Task Continuous Planning Suite (`results/benchmark_6tasks.json`)

All six tasks share a unified 5D continuous state $s = (a_x, a_y, b_x, b_y, b_{\text{on}}) \in [-1, 1]^4 \times \{0, 1\}$ with up to 6 solid AABB walls (`OpenGoal`, `TwoRooms`, `FourRooms`, `SlalomBaffle`, `UBarrier`, and 4D crate-pushing `BlockedDoor`). Every learned model trains on the exact same 1-step dataset (`24,000` snippets/seed; mean held-out 1-step accuracy **`96.6%`**, TP `96.4%`, FP **`2.0%`**) and is evaluated across **5 independent seeds × 24 unseen randomized worlds per task** (`120` episodes/task, `720` episodes/method; unbiased sample std `ddof=1`):

| Method | OpenGoal | TwoRooms | FourRooms | SlalomBaffle | UBarrier | BlockedDoor | **Obs-5 Avg** | Obs-5 Nodes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `GreedySys1` | 100.0% | 0.0% | 5.8% | 0.0% | 0.0% | 0.0% | **1.2 ± 0.5%** | — |
| `OneStepBC` (unlooped) | 100.0% | 0.0% | 5.8% | 0.0% | 0.0% | 1.7% | **1.5 ± 0.7%** | — |
| `BackLoop-K1` ($K_{\max}=1$ abl.) | 100.0% | 25.0% | 5.8% | 0.0% | 0.0% | 16.7% | **9.5 ± 4.7%** | 56.4 |
| `QuasimetricLoop` | 100.0% | 36.7% | 38.3% | 0.0% | 0.0% | 40.0% | **23.0 ± 4.5%** | — |
| `BackLoop-BiDirMDN-NoTrunc (+Surp)` | 100.0% | 93.3% | 98.3% | 0.8% | 0.0% | 86.7% | **55.8 ± 1.6%** | 45.5 |
| `BackLoop-BiDirMDN-NoFilter (+Surp)` | 100.0% | 100.0% | 100.0% | 49.2% | 65.0% | 95.0% | **81.8 ± 10.8%** | 61.6 |
| `BackLoop-Runnalls (No-Surp)` | 100.0% | 77.5% | 81.7% | 5.0% | 15.8% | 70.8% | **50.2 ± 2.9%** | 58.2 |
| `BackLoop-Runnalls (+Surp)` | 100.0% | 78.3% | 88.3% | 5.8% | 77.5% | 80.8% | **66.2 ± 4.6%** | 58.2 |
| `BackLoop-Hybrid (No-Surp)` | 100.0% | 99.2% | 98.3% | 90.8% | 5.0% | 95.8% | **77.8 ± 2.8%** | 77.2 |
| `BackLoop-BiDirMDN (No-Surp)` | 100.0% | 100.0% | 99.2% | 96.7% | 11.7% | 89.2% | **79.3 ± 2.9%** | 46.4 |
| `BackLoop-Grid (No-Surp)` | 100.0% | 100.0% | 99.2% | 95.0% | 75.0% | 98.3% | **93.5 ± 5.3%** | 60.6 |
| **`BackLoop-Hybrid (+Surp)`** | **100.0%** | **100.0%** | **100.0%** | 96.7% | 97.5% | 95.8% | **98.0 ± 0.7%** | 77.4 |
| **`BackLoop-BiDirMDN (+Surp)`** | **100.0%** | **100.0%** | **100.0%** | 99.2% | **100.0%** | 93.3% | **98.5 ± 2.1%** | 46.8 |
| **`BackLoop-Grid (+Surp)`** | **100.0%** | **100.0%** | **100.0%** | 98.3% | **100.0%** | **100.0%** | **99.7 ± 0.5%** | 60.4 |
| **`BackLoop-RandPRM (+Surp)`** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0 ± 0.0%** | 56.1 |

### 2. Zero-Shot OOD Topologies & Unmapped Invisible Obstacles (`results/generalization_ood_partial.json`)

Trained strictly on 1-step snippets from **`OpenGoal` + `TwoRooms` + `FourRooms` ONLY** (5 seeds × 24 worlds/task = 120 unseen episodes/task), evaluated zero-shot on held-out `UBarrier` & `SlalomBaffle`, and under partial observability (`HiddenDoorTrap` with closer doorway secretly sealed; `BlindUBarrier` with the entire concave U-wall invisible, $W_{\text{obs}} = 0$):

| Method | OOD `UBarrier` | OOD `SlalomBaffle` | Unmapped `HiddenDoorTrap` | Invisible `BlindUBarrier` |
|---|---:|---:|---:|---:|
| `GreedySys1` | 0.0 ± 0.0% | 0.0 ± 0.0% | — | — |
| `ClassicalPRM-Dijkstra (No-Surp)` | — | — | 0.8 ± 1.9% | 0.0 ± 0.0% |
| `ClassicalPRM-Dijkstra (+Surp)` | — | — | 71.7 ± 9.5% | 31.7 ± 5.6% |
| `BackLoop-BiDirMDN (No-Surp)` | 9.2 ± 9.5% | 87.5 ± 11.0% | 0.0 ± 0.0% | 0.0 ± 0.0% |
| `BackLoop-Grid (No-Surp)` | 61.7 ± 13.0% | 96.7 ± 5.4% | 0.0 ± 0.0% | 0.0 ± 0.0% |
| **`BackLoop-BiDirMDN (+Surp)`** | **90.8 ± 11.9%** | **95.8 ± 4.2%** | **87.5 ± 5.9%** | **85.8 ± 10.5%** |
| **`BackLoop-Grid (+Surp)`** | **100.0 ± 0.0%** | **99.2 ± 1.9%** | **88.3 ± 5.4%** | **95.0 ± 7.5%** |

### Key Takeaways
- **Even a 2.0% false-positive rate breaks `No-Surp`:** Multi-hop search actively exploits rare ghost shortcuts across concave walls (`UBarrier`: `11.7%` for `BiDirMDN`, `5.0%` for `Hybrid`); continuous `+Surp` suppression rescues `UBarrier` to **`97.5%–100.0%`** with zero gradient updates.
- **Strictly local goal seeding is decisive:** Replacing local truncated goal seeding ($\sigma_g=0.14$) with broad untruncated Euclidean shaping (`NoTrunc`, $\sigma_g=0.45$) drops obstacle success by `-42.7 pp` (`98.5% → 55.8%`).
- **True compositional OOD transfer:** Factorizing $E_\theta$ per wall in relative coordinates enables **`90.8%–100.0%`** zero-shot success on unseen `UBarrier` and `SlalomBaffle` topologies never seen during 1-step training.
- **Continuous `+Surp` rescues both classical and neural planners under unmapped barriers:** Without `+Surp`, both `ClassicalPRM-Dijkstra` (`0.0%–0.8%`) and `BackLoop` (`0.0%`) fail on `HiddenDoorTrap` and invisible `BlindUBarrier`. Adding `+Surp` lifts `ClassicalPRM-Dijkstra` to `71.7%` / `31.7%` and `BackLoop` to **`87.5%–88.3%`** / **`85.8%–95.0%`**.

---

## Reproducing All Results, Figures & Tests

```bash
# Run unit + end-to-end verification tests (~17s on CPU)
JAX_PLATFORMS=cpu pytest -v

# Reproduce the 6-task, 5-seed benchmark & ablations (~10 min on CPU)
JAX_PLATFORMS=cpu python experiments/run_benchmarks.py \
    --n-snippets 24000 --n-eval 24 --seeds 0 1 2 3 4 \
    --out results/benchmark_6tasks.json

# Reproduce the 5-seed OOD topology & hidden-obstacle suite (~7 min on CPU)
JAX_PLATFORMS=cpu python experiments/run_generalization.py \
    --n-snippets 12000 --n-eval 24 --seeds 0 1 2 3 4 \
    --out results/generalization_ood_partial.json

# Regenerate all 3 paper vector figures (requires `pip install -e ".[figures]"`)
JAX_PLATFORMS=cpu python paper/scripts/make_figures.py

# Preview the interactive project page locally
python -m http.server 8000 --directory website
```

---

## Repository Structure

| Path | Description |
|---|---|
| `src/backloop/envs.py` | 6 continuous benchmarks, `HiddenDoorTrap`, AABB + crate-jam physics, System-1 controller |
| `src/backloop/clouds.py` | Exact pairwise Runnalls (2007) KL-bound Gaussian mixture state-cloud compression |
| `src/backloop/models.py` | Strictly 1-step dataset collector + factorized per-wall `E_theta`, MDNs, BC, Quasimetric |
| `src/backloop/planner.py` | Backward Bellman loop, local goal cloud, early exit, `+Surp`, cloud builders, classical PRM+Dijkstra |
| `src/backloop/eval.py` | Closed-loop episode evaluator (with `walls_obs` partial observability) & suite runner |
| `examples/quickstart.py` | ~15-second CPU end-to-end walkthrough |
| `experiments/run_benchmarks.py` | Full 5-seed CLI reproducing `results/benchmark_6tasks.json` |
| `experiments/run_generalization.py` | 5-seed OOD topology & unmapped-obstacle CLI reproducing `results/generalization_ood_partial.json` |
| `results/` | Verified 5-seed benchmark (`benchmark_6tasks.json`) & generalization (`generalization_ood_partial.json`) outputs |
| `tests/test_backloop.py` | Physics, Runnalls KL, wall-permutation invariance, Quasimetric sanity, early-exit, `+Surp`, planning tests |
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
