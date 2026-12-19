"""Generate publication-grade Okabe-Ito vector figures for the BackLoop paper and README.

Reads verified multi-seed results from ``results/benchmark_6tasks.json`` and runs a fast
real 1-step training pass to plot genuine wavefront values and solved trajectories across
all six continuous planning benchmarks.

Usage:
    JAX_PLATFORMS=cpu PYTHONPATH=src python paper/scripts/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from backloop.envs import (
    AGENT_RADIUS,
    BOX_RADIUS,
    GOAL_RADIUS,
    MACRO_MICRO_STEPS,
    MAX_STEP,
    PLANNING_TASKS,
    PlanningEpisode,
    sample_episode,
    step_state,
)
from backloop.models import (
    collect_one_step_dataset,
    train_backward_mdn,
    train_feasibility_net,
    train_forward_mdn,
)
from backloop.planner import (
    DEFAULT_CONFIG,
    build_bidir_mdn_clouds,
    plan_bidir_gen,
    run_backward_wave,
)

# Okabe-Ito colorblind-safe palette (shared across OrthoSphere & BackLoop)
OI_BLUE = "#0066A6"
OI_TEAL = "#0F8A6B"
OI_VERMILION = "#C94A1A"
OI_AMBER = "#D98A00"
OI_SLATE = "#646A75"
OI_WALL = "#2B2D31"
OI_BG = "#FCFBFA"
OI_TINT = "#F2F1EC"
OI_RULE = "#D6D3CA"

ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = ROOT / "results" / "benchmark_6tasks.json"
GEN_RESULTS_PATH = ROOT / "results" / "generalization_ood_partial.json"
FIG_DIR = ROOT / "paper" / "figures"


def _set_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "axes.edgecolor": OI_RULE,
        "axes.linewidth": 0.8,
        "xtick.color": "#4A4A4A",
        "ytick.color": "#4A4A4A",
        "text.color": "#1A1A1A",
        "figure.facecolor": "white",
        "axes.facecolor": OI_BG,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _draw_walls(ax: plt.Axes, walls: np.ndarray) -> None:
    for i in range(walls.shape[0]):
        if walls[i, 4] < 0.5:
            continue
        cx, cy, hx, hy = (float(walls[i, k]) for k in range(4))
        rect = patches.Rectangle(
            (cx - hx, cy - hy),
            2.0 * hx,
            2.0 * hy,
            facecolor=OI_WALL,
            edgecolor="#141517",
            linewidth=0.5,
            zorder=3,
        )
        ax.add_patch(rect)


def _run_sys1_trace(
    state: np.ndarray,
    subgoal: np.ndarray,
    walls: np.ndarray,
    *,
    max_micro: int = MACRO_MICRO_STEPS,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Execute one System-1 macro while recording every micro-step for collision-free plotting."""
    cur = np.asarray(state, dtype=np.float32).copy()
    tgt = np.asarray(subgoal, dtype=np.float32)
    bon = float(cur[4]) > 0.5
    want_box_move = bon and tgt.shape[0] >= 4 and float(np.linalg.norm(tgt[2:4] - cur[2:4])) > 0.08
    micro_pts: list[np.ndarray] = []
    for _ in range(max_micro):
        if want_box_move:
            b_err = tgt[2:4] - cur[2:4]
            b_dist = float(np.linalg.norm(b_err))
            if b_dist < 0.06:
                a_err = tgt[0:2] - cur[0:2]
                a_dist = float(np.linalg.norm(a_err))
                if a_dist < 0.08:
                    break
                act = a_err / max(a_dist, 1e-6) * min(1.0, a_dist / MAX_STEP)
            else:
                push_dir = b_err / b_dist
                behind_pt = cur[2:4] - push_dir * (AGENT_RADIUS + BOX_RADIUS + 0.02)
                to_behind = behind_pt - cur[0:2]
                rel = cur[0:2] - cur[2:4]
                along = float(np.dot(rel, -push_dir))
                lat = float(np.linalg.norm(rel - along * (-push_dir)))
                if along > 0.06 and lat < BOX_RADIUS * 0.85:
                    act = push_dir * min(1.0, (b_dist + 0.04) / MAX_STEP)
                else:
                    if float(np.dot(rel, push_dir)) > -0.02 and float(np.linalg.norm(rel)) < (BOX_RADIUS + 0.16):
                        perp = np.array([-push_dir[1], push_dir[0]], dtype=np.float32)
                        if float(np.dot(rel, perp)) < 0.0:
                            perp = -perp
                        act = 0.75 * perp - 0.55 * push_dir
                        act = act / max(float(np.linalg.norm(act)), 1e-6)
                    else:
                        d_b = float(np.linalg.norm(to_behind))
                        act = to_behind / max(d_b, 1e-6) * min(1.0, d_b / MAX_STEP)
        else:
            a_err = tgt[0:2] - cur[0:2]
            a_dist = float(np.linalg.norm(a_err))
            if a_dist < 0.06:
                break
            act = a_err / max(a_dist, 1e-6) * min(1.0, a_dist / MAX_STEP)
        cur = step_state(cur, act, walls)
        micro_pts.append(cur.copy())
    return cur, micro_pts


def _rollout_trajectory(
    ep: PlanningEpisode,
    models: dict,
    seed: int = 0,
    *,
    use_surp: bool = True,
    max_macros: int = 14,
) -> tuple[bool, list[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    rng = np.random.default_rng(seed)
    cur = ep.start.copy()
    traj = [cur.copy()]
    failed: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(max_macros):
        if float(np.linalg.norm(cur[:2] - ep.goal_xy)) <= GOAL_RADIUS:
            return True, traj, failed
        sub, _, _, _ = plan_bidir_gen(
            models["feas"],
            models["bwd"],
            models["fwd"],
            cur,
            ep.goal_xy,
            ep.walls,
            rng,
            cfg=DEFAULT_CONFIG,
            failed_edges=failed if use_surp else None,
        )
        prev = cur.copy()
        cur, micro_pts = _run_sys1_trace(cur, sub, ep.walls, max_micro=MACRO_MICRO_STEPS)
        traj.extend(micro_pts)
        if float(np.linalg.norm(cur[:4] - sub[:4])) > 0.22 or float(np.linalg.norm(cur[:4] - prev[:4])) < 0.04:
            failed.append((prev.copy(), sub.copy()))
    return float(np.linalg.norm(cur[:2] - ep.goal_xy)) <= GOAL_RADIUS, traj, failed


def _find_solved_episode(task: str, models: dict, seed_base: int = 100) -> tuple[PlanningEpisode, list[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    best = None
    for s in range(seed_base, seed_base + 40):
        ep = sample_episode(task, np.random.default_rng(s))
        # Prefer right-facing UBarrier for clear left-to-right visual flow
        if task == "UBarrier" and ep.start[0] > ep.goal_xy[0]:
            continue
        ok, traj, failed = _rollout_trajectory(ep, models, seed=s + 7, use_surp=True)
        if ok:
            if task != "UBarrier" or len(failed) >= 1:
                return ep, traj, failed
            best = (ep, traj, failed)
    if best is not None:
        return best
    ep = sample_episode(task, np.random.default_rng(seed_base))
    _, traj, failed = _rollout_trajectory(ep, models, seed=seed_base + 7, use_surp=True)
    return ep, traj, failed


def make_fig1(models: dict) -> None:
    ep, traj, failed = _find_solved_episode("UBarrier", models, seed_base=200)
    rng = np.random.default_rng(42)
    nodes = build_bidir_mdn_clouds(models["bwd"], models["fwd"], ep.start, ep.goal_xy, ep.walls, rng)
    # Run backward wave with the inhibited ghost edge (if any) so the wavefront wraps around the U-wing
    ghost_edge = failed[0] if failed else (ep.start.copy(), np.array([ep.goal_xy[0] - 0.15, ep.start[1], 0.0, 0.0, 0.0], dtype=np.float32))
    _, k_used, _, hist = run_backward_wave(
        models["feas"],
        nodes,
        ep.start,
        ep.goal_xy,
        ep.walls,
        cfg=DEFAULT_CONFIG,
        failed_edges=[ghost_edge],
        return_history=True,
    )
    V_final = hist[-1] if hist else np.zeros(len(nodes))

    fig = plt.figure(figsize=(11.2, 4.05))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.52], wspace=0.14)

    # --- Panel (a): Real UBarrier Backward Wavefront + Online +Surp ---
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.0, 1.0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#B9B5AA")
        sp.set_linewidth(0.9)

    # Truncated goal cloud circle
    goal_cloud = patches.Circle(
        (float(ep.goal_xy[0]), float(ep.goal_xy[1])),
        DEFAULT_CONFIG.goal_trunc_mult * DEFAULT_CONFIG.goal_sigma,
        facecolor=OI_AMBER,
        alpha=0.14,
        edgecolor=OI_AMBER,
        linestyle="--",
        linewidth=0.9,
        zorder=1,
    )
    ax.add_patch(goal_cloud)
    _draw_walls(ax, ep.walls)

    # Continuous state clouds colored by backward wavefront value V^(k*)
    order = np.argsort(V_final)
    sc = ax.scatter(
        nodes[order, 0],
        nodes[order, 1],
        c=V_final[order],
        cmap="YlGnBu",
        vmin=0.0,
        vmax=max(0.85, float(V_final.max())),
        s=28,
        edgecolors="#FFFFFF",
        linewidths=0.45,
        alpha=0.92,
        zorder=4,
    )

    # Suppressed ghost shortcut edge
    gx0, gy0 = float(ghost_edge[0][0]), float(ghost_edge[0][1])
    gx1, gy1 = float(ghost_edge[1][0]), float(ghost_edge[1][1])
    ax.annotate(
        "",
        xy=(gx1, gy1),
        xytext=(gx0, gy0),
        arrowprops=dict(arrowstyle="->", color=OI_VERMILION, lw=1.6, ls="--"),
        zorder=5,
    )
    mx, my = 0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)
    ax.scatter([mx], [my], marker="x", s=58, color=OI_VERMILION, linewidths=2.0, zorder=6)
    ax.text(
        mx - 0.04,
        my - 0.22,
        "ghost edge\n(suppressed)",
        color=OI_VERMILION,
        fontsize=7.0,
        fontweight="bold",
        ha="center",
        va="top",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.86),
        zorder=7,
    )

    # Real solved closed-loop trajectory (micro-step traced)
    pts = np.stack([p[:2] for p in traj], axis=0)
    ax.plot(pts[:, 0], pts[:, 1], color=OI_TEAL, linewidth=2.0, zorder=6, label="Solved path (+Surp)")

    # Start & Goal markers
    ax.scatter([ep.start[0]], [ep.start[1]], color=OI_BLUE, edgecolor="white", s=78, linewidth=1.1, zorder=8)
    ax.scatter([ep.goal_xy[0]], [ep.goal_xy[1]], marker="*", color=OI_AMBER, edgecolor="#5C3B00", s=145, linewidth=0.7, zorder=8)
    ax.text(ep.start[0] - 0.16, ep.start[1] + 0.09, r"$s_{\mathrm{now}}$", fontsize=8.5, fontweight="bold", color=OI_BLUE, ha="center", zorder=9)
    ax.text(ep.goal_xy[0], ep.goal_xy[1] + 0.14, r"goal $g$", fontsize=8.2, fontweight="bold", color="#9A6100", ha="center", zorder=9)

    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(r"Backward wave $V^{(k^*)}$", fontsize=7.8)
    cbar.ax.tick_params(labelsize=7.0)
    ax.set_title(f"(a) Backward Wavefront & +Surp on UBarrier ($k^*={k_used}$)", fontweight="bold", pad=7)

    # --- Panel (b): Clean 3-Stage Architecture Schematic ---
    axb = fig.add_subplot(gs[0, 1])
    axb.set_xlim(0.0, 11.7)
    axb.set_ylim(0.0, 5.4)
    axb.axis("off")
    axb.set_title("(b) Shared-Weight Backward Bellman Loop with Early Exit & +Surp", fontweight="bold", pad=7)

    def _box(x, y, w, h, title, body, edge=OI_RULE, fill="white", title_c="#1A1A1A", lw=1.1):
        p = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor=fill, edgecolor=edge, linewidth=lw, zorder=3,
        )
        axb.add_patch(p)
        axb.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=6.8, fontweight="bold", color=title_c, zorder=4)
        axb.text(x + w / 2, y + (h - 0.34) / 2, body, ha="center", va="center", fontsize=6.0, color="#4A4A4A", linespacing=1.34, zorder=4)

    # Stage headers
    axb.text(1.48, 5.12, "1. LOCAL SETUP (once)", ha="center", va="center", fontsize=7.2, fontweight="bold", color=OI_SLATE)
    axb.text(6.02, 5.12, "2. BACKWARD BELLMAN LOOP", ha="center", va="center", fontsize=7.2, fontweight="bold", color=OI_BLUE)
    axb.text(10.22, 5.12, "3. EXECUTE", ha="center", va="center", fontsize=7.2, fontweight="bold", color=OI_TEAL)

    # Dashed shared-loop frame
    loop_rect = patches.FancyBboxPatch(
        (3.38, 1.56), 5.28, 3.24, boxstyle="round,pad=0.05,rounding_size=0.18",
        facecolor="#F0F6FA", edgecolor=OI_BLUE, linewidth=1.15, linestyle="--", zorder=1,
    )
    axb.add_patch(loop_rect)
    axb.text(6.02, 1.76, r"Repeats $k = 1 \ldots k^* \leq K_{\max}$", ha="center", va="center", fontsize=7.0, fontweight="bold", color=OI_BLUE, zorder=4)

    # Boxes (generous widths so titles and equations sit cleanly inside margins)
    _box(0.18, 3.38, 2.60, 1.38, "Local Goal Cloud", "Seed $V^{(0)}$ within $2.2\\sigma_g$\nof $g$; exact $0$ outside\n(no Euclidean tail)", edge=OI_AMBER, fill="#FFFBF2", title_c="#8A5600")
    _box(0.18, 1.60, 2.60, 1.46, "1-Step Local Models", "Continuous clouds (MDN /\nRunnalls) + local critic\n$E_\\theta(s_i, s_j \\mid W)$", edge=OI_SLATE, fill="white")
    _box(3.62, 2.86, 2.58, 1.72, "Backward Bellman", "Shared 1-step operator:\n$V^{(k)}_i \\leftarrow \\max(V^{(k-1)}_i,$\n$\\max_j \\gamma \\tilde{E}_{ij} V^{(k-1)}_j)$", edge=OI_BLUE, fill="white", title_c=OI_BLUE, lw=1.35)
    _box(6.58, 2.98, 1.88, 1.48, "Early-Exit Gate", "Wave hit $s_{\\mathrm{now}}$?\n$V^{(k)}_0 > \\theta_{\\mathrm{halt}}$", edge=OI_BLUE, fill="white", title_c=OI_BLUE)
    _box(9.05, 2.86, 2.38, 1.72, "Local Controller", "Pick 1-hop subgoal\n$\\arg\\max_j \\tilde{E}_{0j} V^{\\mathrm{prev}}_j$\nExecute $\\pi_1$ ($\\leq 6$ steps)", edge=OI_TEAL, fill="#F3FAF7", title_c=OI_TEAL, lw=1.25)

    # Forward arrows
    kw_arr = dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", lw=1.2, color=OI_SLATE, zorder=5)
    axb.annotate("", xy=(3.56, 3.98), xytext=(2.83, 4.02), arrowprops=kw_arr)
    axb.annotate("", xy=(3.56, 3.38), xytext=(2.83, 2.38), arrowprops=dict(**kw_arr, connectionstyle="arc3,rad=-0.16"))
    axb.annotate("", xy=(6.53, 3.72), xytext=(6.25, 3.72), arrowprops=kw_arr)
    axb.annotate("", xy=(8.99, 3.72), xytext=(8.51, 3.72), arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", lw=1.35, color=OI_TEAL, zorder=5))
    axb.text(8.75, 3.90, "Yes", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=OI_TEAL)

    # Crisp orthogonal loop-back path inside dashed box
    axb.plot([7.52, 7.52, 4.91], [2.93, 2.38, 2.38], color=OI_BLUE, lw=1.2, ls="--", zorder=5)
    axb.annotate("", xy=(4.91, 2.81), xytext=(4.91, 2.36), arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.24", lw=1.2, ls="--", color=OI_BLUE, zorder=5))
    axb.text(6.22, 2.20, "No: loop again ($k+1$)", ha="center", va="top", fontsize=6.9, fontweight="bold", color=OI_BLUE)

    # Crisp orthogonal bottom +Surp feedback rail
    axb.plot([10.24, 10.24, 1.48], [2.80, 0.72, 0.72], color=OI_VERMILION, lw=1.4, ls="--", zorder=5)
    axb.annotate("", xy=(1.48, 1.54), xytext=(1.48, 0.70), arrowprops=dict(arrowstyle="-|>,head_length=0.48,head_width=0.27", lw=1.4, ls="--", color=OI_VERMILION, zorder=5))
    axb.text(
        5.86,
        0.72,
        r"+Surp (zero retraining): if $\pi_1$ stalls, suppress stalled edge neighborhood in $\tilde{E}_{ij}$ and replan",
        ha="center",
        va="center",
        fontsize=7.0,
        fontweight="bold",
        color=OI_VERMILION,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FFF6F3", edgecolor=OI_VERMILION, linewidth=0.9),
        zorder=6,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig1_mechanism.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(FIG_DIR / "fig1_mechanism.png", dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Wrote {FIG_DIR / 'fig1_mechanism.pdf'} and .png")


def make_fig2(models: dict) -> None:
    payload = json.loads(RESULTS_PATH.read_text())
    overall = payload["overall"]

    fig = plt.figure(figsize=(11.4, 4.35))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.54)

    # --- Panel (a): 2x3 Top-Down Benchmark Arenas with Real Solved Trajectories ---
    sub_gs = outer[0, 0].subgridspec(2, 3, wspace=0.14, hspace=0.26)
    task_titles = {
        "OpenGoal": "OpenGoal",
        "TwoRooms": "TwoRooms",
        "FourRooms": "FourRooms",
        "SlalomBaffle": "SlalomBaffle",
        "UBarrier": "UBarrier",
        "BlockedDoor": "BlockedDoor (4D)",
    }

    for idx, task in enumerate(PLANNING_TASKS):
        ax = fig.add_subplot(sub_gs[idx // 3, idx % 3])
        ep, traj, _ = _find_solved_episode(task, models, seed_base=300 + idx * 17)
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-1.0, 1.0)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#C4C0B6")
            sp.set_linewidth(0.8)

        _draw_walls(ax, ep.walls)

        if ep.start[4] > 0.5:
            # Initial plugged crate (dashed) + final moved crate (solid amber)
            bx0, by0 = float(ep.start[2]), float(ep.start[3])
            bx1, by1 = float(traj[-1][2]), float(traj[-1][3])
            ax.add_patch(
                patches.Rectangle(
                    (bx0 - BOX_RADIUS, by0 - BOX_RADIUS), 2 * BOX_RADIUS, 2 * BOX_RADIUS,
                    facecolor="none", edgecolor=OI_AMBER, linestyle="--", linewidth=1.0, zorder=4,
                )
            )
            ax.add_patch(
                patches.Rectangle(
                    (bx1 - BOX_RADIUS, by1 - BOX_RADIUS), 2 * BOX_RADIUS, 2 * BOX_RADIUS,
                    facecolor=OI_AMBER, alpha=0.45, edgecolor="#8A5600", linewidth=0.9, zorder=4,
                )
            )

        pts = np.stack([p[:2] for p in traj], axis=0)
        ax.plot(pts[:, 0], pts[:, 1], color=OI_TEAL, linewidth=1.6, zorder=5)
        ax.scatter([ep.start[0]], [ep.start[1]], color=OI_BLUE, edgecolor="white", s=34, linewidth=0.7, zorder=6)
        ax.scatter([ep.goal_xy[0]], [ep.goal_xy[1]], marker="*", color=OI_AMBER, edgecolor="#5C3B00", s=72, linewidth=0.5, zorder=6)
        ax.set_title(task_titles[task], fontsize=8.0, fontweight="bold", pad=3)

    fig.text(0.295, 0.96, "(a) Six Continuous Benchmarks & BiDirMDN (+Surp) Rollouts", ha="center", va="bottom", fontsize=9.2, fontweight="bold")

    # --- Panel (b): 5-Seed Obs-5 Success & Ablations ---
    axb = fig.add_subplot(outer[0, 1])
    bar_spec = [
        ("GreedySys1", "GreedySys1", OI_SLATE),
        ("OneStepBC", "OneStepBC", OI_SLATE),
        ("BackLoop-K1", "BackLoop-K1 (1-pass)", OI_SLATE),
        ("QuasimetricLoop", "QuasimetricLoop", OI_SLATE),
        ("BackLoop-BiDirMDN-NoTrunc (+Surp)", "BiDirMDN (No-Trunc)", OI_VERMILION),
        ("BackLoop-Runnalls (+Surp)", "Runnalls (+Surp)", "#7B61A8"),
        ("BackLoop-BiDirMDN (No-Surp)", "BiDirMDN (No-Surp)", OI_AMBER),
        ("BackLoop-BiDirMDN-NoFilter (+Surp)", "BiDirMDN (No-Filter)", "#4BA38C"),
        ("BackLoop-BiDirMDN (+Surp)", "BiDirMDN (+Surp)", OI_TEAL),
        ("BackLoop-Hybrid (+Surp)", "Hybrid (+Surp)", OI_TEAL),
        ("BackLoop-RandPRM (+Surp)", "RandPRM (+Surp)", "#4B8BBE"),
        ("BackLoop-Grid (+Surp)", "Grid (+Surp)", OI_BLUE),
    ]
    bar_spec = [row for row in bar_spec if row[0] in overall]
    labels = [r[1] for r in bar_spec]
    means = [100.0 * overall[r[0]]["obstacle5_success"] for r in bar_spec]
    stds = [100.0 * overall[r[0]]["obstacle5_success_std"] for r in bar_spec]
    colors = [r[2] for r in bar_spec]

    y = np.arange(len(labels))
    axb.barh(y, means, xerr=stds, height=0.68, color=colors, edgecolor="none", capsize=2.2, error_kw=dict(ecolor="#333333", lw=0.8), zorder=3)
    axb.set_yticks(y)
    axb.set_yticklabels(labels, fontsize=7.6)
    axb.set_xlim(0.0, 114.0)
    axb.set_xlabel("Obs-5 Mean Success (% ± sample std)", fontsize=8.2)
    axb.grid(axis="x", linestyle=":", color="#D5D2C8", zorder=0)
    axb.spines["top"].set_visible(False)
    axb.spines["right"].set_visible(False)
    for yi, m, s in zip(y, means, stds):
        axb.text(min(m + s + 1.8, 104.0), yi, f"{m:.1f}%", va="center", ha="left", fontsize=7.2, fontweight="bold" if m >= 90 else "normal")

    n_seeds = len(payload["seeds"])
    axb.set_title(f"(b) {n_seeds}-Seed Obstacle Success & Ablations", fontsize=9.2, fontweight="bold", pad=8)

    fig.savefig(FIG_DIR / "fig2_benchmarks.pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Wrote {FIG_DIR / 'fig2_benchmarks.pdf'}")


def make_fig3() -> None:
    if not GEN_RESULTS_PATH.exists():
        print(f"Skipping fig3: {GEN_RESULTS_PATH} not found")
        return
    gen = json.loads(GEN_RESULTS_PATH.read_text())
    ood = gen["ood_aggregate"]
    po = gen["partial_obs_aggregate"]
    n_seeds = len(gen["seeds"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.85), gridspec_kw={"wspace": 0.24})

    # --- Panel (a): Zero-Shot OOD Topology Generalization ---
    ood_tasks = ["UBarrier", "SlalomBaffle"]
    ood_methods = [
        ("GreedySys1", "GreedySys1", OI_SLATE),
        ("BackLoop-BiDirMDN (No-Surp)", "BiDirMDN (No-Surp)", OI_AMBER),
        ("BackLoop-Grid (No-Surp)", "Grid (No-Surp)", "#7FAED1"),
        ("BackLoop-BiDirMDN (+Surp)", "BiDirMDN (+Surp)", OI_TEAL),
        ("BackLoop-Grid (+Surp)", "Grid (+Surp)", OI_BLUE),
    ]
    x = np.arange(len(ood_tasks))
    width = 0.155
    for idx, (m_key, label, col) in enumerate(ood_methods):
        means = [100.0 * ood[t][m_key]["success"] for t in ood_tasks]
        stds = [100.0 * ood[t][m_key]["success_std"] for t in ood_tasks]
        pos = x + (idx - 2.0) * width
        ax1.bar(pos, means, width * 0.92, yerr=stds, color=col, capsize=2.0, error_kw=dict(ecolor="#333333", lw=0.75), label=label, zorder=3)
        for p, m, s in zip(pos, means, stds):
            ax1.text(p, min(m + s + 2.2, 108.0), f"{m:.0f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold" if m >= 85 else "normal")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["UBarrier\n(0% seen in train)", "SlalomBaffle\n(0% seen in train)"], fontsize=8.2)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Zero-Shot Success (% ± sample std)", fontsize=8.2)
    ax1.grid(axis="y", linestyle=":", color="#D5D2C8", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=6.8, frameon=False, ncol=3, columnspacing=0.9)
    ax1.set_title(f"(a) Zero-Shot OOD Topology ({n_seeds} seeds)", fontsize=9.2, fontweight="bold", pad=8)

    # --- Panel (b): Partial Observability / Unmapped Obstacles ---
    po_tasks = ["HiddenDoorTrap", "BlindUBarrier"]
    po_methods = [
        ("ClassicalPRM-Dijkstra (No-Surp)", "PRM+Dijkstra (No-Surp)", OI_SLATE),
        ("ClassicalPRM-Dijkstra (+Surp)", "PRM+Dijkstra (+Surp)", "#9C6ADE"),
        ("BackLoop-BiDirMDN (No-Surp)", "BiDirMDN (No-Surp)", OI_AMBER),
        ("BackLoop-Grid (No-Surp)", "Grid (No-Surp)", "#7FAED1"),
        ("BackLoop-BiDirMDN (+Surp)", "BiDirMDN (+Surp)", OI_TEAL),
        ("BackLoop-Grid (+Surp)", "Grid (+Surp)", OI_BLUE),
    ]
    x2 = np.arange(len(po_tasks))
    width2 = 0.132
    for idx, (m_key, label, col) in enumerate(po_methods):
        means = [100.0 * po[t][m_key]["success"] for t in po_tasks]
        stds = [100.0 * po[t][m_key]["success_std"] for t in po_tasks]
        pos = x2 + (idx - 2.5) * width2
        ax2.bar(pos, means, width2 * 0.90, yerr=stds, color=col, capsize=1.8, error_kw=dict(ecolor="#333333", lw=0.72), label=label, zorder=3)
        for p, m, s in zip(pos, means, stds):
            ax2.text(p, min(m + s + 2.2, 108.0), f"{m:.0f}%", ha="center", va="bottom", fontsize=6.2, fontweight="bold" if m >= 70 else "normal")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["HiddenDoorTrap\n(sealed door unmapped)", "BlindUBarrier\n(all walls invisible, $W_{\\mathrm{obs}}=0$)"], fontsize=8.2)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Closed-Loop Success (% ± sample std)", fontsize=8.2)
    ax2.grid(axis="y", linestyle=":", color="#D5D2C8", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=6.5, frameon=False, ncol=3, columnspacing=0.75)
    ax2.set_title(f"(b) Unmapped / Hidden Obstacles ({n_seeds} seeds)", fontsize=9.2, fontweight="bold", pad=8)

    fig.savefig(FIG_DIR / "fig3_generalization.pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Wrote {FIG_DIR / 'fig3_generalization.pdf'}")


def main() -> None:
    _set_pub_style()
    ds = collect_one_step_dataset(n_snippets=12_000, seed=0)
    feas, _ = train_feasibility_net(ds, steps=2000, seed=3)
    bwd, _ = train_backward_mdn(ds, steps=1800, seed=5)
    fwd, _ = train_forward_mdn(ds, steps=1800, seed=7)
    models = {"feas": feas, "bwd": bwd, "fwd": fwd}
    make_fig1(models)
    make_fig2(models)
    make_fig3()


if __name__ == "__main__":
    main()
