#!/usr/bin/env python3
"""Render Social Visual #3 (Slot 03 · Verified Results) for BackLoop.

Pure-white #FFFFFF minimalist 16:9 data-driven visual matching OrthoSphere's
render_results.py (STYLE_GUIDE.md Section 5).
Loads ALL verified 5-seed metrics live from:
  - results/benchmark_6tasks.json
  - results/generalization_ood_partial.json

Left:  Six-Task Continuous Planning · 5-Seed Obstacle Avg (Obs-5) & Key Ablations
Right: Zero-Shot OOD Topologies & Unmapped / Invisible Barriers (W_obs = 0)

Outputs:
  - website/social/backloop_results.mp4       (1920x1080, H.264 yuv420p, 30fps, 8.5s loop, <5 MB)
  - website/social/backloop_results.gif       (960x540, 18fps palette-optimized GIF, <5 MB)
  - website/social/backloop_results_card.png  (1600x900 high-res static preview card)
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[1]
BENCH_JSON = REPO_ROOT / "results" / "benchmark_6tasks.json"
GEN_JSON = REPO_ROOT / "results" / "generalization_ood_partial.json"

HEX_INK = "#18181B"
HEX_CHARCOAL = "#3F3F46"
HEX_MUTED = "#71717A"
HEX_RULE = "#E5E7EB"
HEX_AXIS = "#D4D4D8"

HEX_BLUE = "#0066A6"
HEX_TEAL = "#0F8A6B"
HEX_AMBER = "#D98A00"
HEX_VERMILION = "#D63A22"
HEX_SLATE = "#94A3B8"
HEX_SLATE_LT = "#CBD5E1"
HEX_CORAL_LT = "#E29578"


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def ramp(t: float, t0: float, t1: float) -> float:
    if t1 <= t0:
        return 1.0 if t >= t0 else 0.0
    return ease_out_cubic((t - t0) / (t1 - t0))


def _load_data() -> dict:
    with BENCH_JSON.open() as f:
        b = json.load(f)
    with GEN_JSON.open() as f:
        g = json.load(f)

    ov = b["overall"]
    agg = b["aggregate"]
    ood = g["ood_aggregate"]
    part = g["partial_obs_aggregate"]

    left_bars = [
        ("BackLoop-RandPRM (+Surp)", ov["BackLoop-RandPRM (+Surp)"]["obstacle5_success"] * 100.0, ov["BackLoop-RandPRM (+Surp)"]["obstacle5_success_std"] * 100.0, HEX_BLUE, True),
        ("BackLoop-Grid (+Surp)", ov["BackLoop-Grid (+Surp)"]["obstacle5_success"] * 100.0, ov["BackLoop-Grid (+Surp)"]["obstacle5_success_std"] * 100.0, HEX_BLUE, True),
        ("BackLoop-BiDirMDN (+Surp)", ov["BackLoop-BiDirMDN (+Surp)"]["obstacle5_success"] * 100.0, ov["BackLoop-BiDirMDN (+Surp)"]["obstacle5_success_std"] * 100.0, HEX_TEAL, True),
        ("BiDirMDN (No-Surp)", ov["BackLoop-BiDirMDN (No-Surp)"]["obstacle5_success"] * 100.0, ov["BackLoop-BiDirMDN (No-Surp)"]["obstacle5_success_std"] * 100.0, HEX_AMBER, False),
        ("BiDirMDN (NoTrunc)", ov["BackLoop-BiDirMDN-NoTrunc (+Surp)"]["obstacle5_success"] * 100.0, ov["BackLoop-BiDirMDN-NoTrunc (+Surp)"]["obstacle5_success_std"] * 100.0, HEX_CORAL_LT, False),
        ("QuasimetricLoop", ov["QuasimetricLoop"]["obstacle5_success"] * 100.0, ov["QuasimetricLoop"]["obstacle5_success_std"] * 100.0, HEX_SLATE, False),
        ("BackLoop-K1 (1 pass)", ov["BackLoop-K1"]["obstacle5_success"] * 100.0, ov["BackLoop-K1"]["obstacle5_success_std"] * 100.0, HEX_SLATE_LT, False),
        ("OneStepBC (unlooped)", ov["OneStepBC"]["obstacle5_success"] * 100.0, ov["OneStepBC"]["obstacle5_success_std"] * 100.0, HEX_SLATE_LT, False),
    ]

    ood_data = {
        "UBarrier": [
            ("Grid (+Surp)", ood["UBarrier"]["BackLoop-Grid (+Surp)"]["success"] * 100.0, HEX_BLUE, True),
            ("BiDirMDN (+Surp)", ood["UBarrier"]["BackLoop-BiDirMDN (+Surp)"]["success"] * 100.0, HEX_TEAL, True),
            ("BiDirMDN (No-Surp)", ood["UBarrier"]["BackLoop-BiDirMDN (No-Surp)"]["success"] * 100.0, HEX_CORAL_LT, False),
        ],
        "SlalomBaffle": [
            ("Grid (+Surp)", ood["SlalomBaffle"]["BackLoop-Grid (+Surp)"]["success"] * 100.0, HEX_BLUE, True),
            ("BiDirMDN (+Surp)", ood["SlalomBaffle"]["BackLoop-BiDirMDN (+Surp)"]["success"] * 100.0, HEX_TEAL, True),
            ("BiDirMDN (No-Surp)", ood["SlalomBaffle"]["BackLoop-BiDirMDN (No-Surp)"]["success"] * 100.0, HEX_CORAL_LT, False),
        ],
    }

    part_data = {
        "HiddenDoorTrap": [
            ("BackLoop-Grid (+Surp)", part["HiddenDoorTrap"]["BackLoop-Grid (+Surp)"]["success"] * 100.0, HEX_BLUE, True),
            ("BackLoop-BiDirMDN (+Surp)", part["HiddenDoorTrap"]["BackLoop-BiDirMDN (+Surp)"]["success"] * 100.0, HEX_TEAL, True),
            ("ClassicalPRM (+Surp)", part["HiddenDoorTrap"]["ClassicalPRM-Dijkstra (+Surp)"]["success"] * 100.0, HEX_SLATE, False),
            ("ClassicalPRM (No-Surp)", part["HiddenDoorTrap"]["ClassicalPRM-Dijkstra (No-Surp)"]["success"] * 100.0, HEX_SLATE_LT, False),
        ],
        "BlindUBarrier": [
            ("BackLoop-Grid (+Surp)", part["BlindUBarrier"]["BackLoop-Grid (+Surp)"]["success"] * 100.0, HEX_BLUE, True),
            ("BackLoop-BiDirMDN (+Surp)", part["BlindUBarrier"]["BackLoop-BiDirMDN (+Surp)"]["success"] * 100.0, HEX_TEAL, True),
            ("ClassicalPRM (+Surp)", part["BlindUBarrier"]["ClassicalPRM-Dijkstra (+Surp)"]["success"] * 100.0, HEX_SLATE, False),
            ("ClassicalPRM (No-Surp)", part["BlindUBarrier"]["ClassicalPRM-Dijkstra (No-Surp)"]["success"] * 100.0, HEX_SLATE_LT, False),
        ],
    }

    return {
        "left_bars": left_bars,
        "ood": ood_data,
        "part": part_data,
        "ub_nosurp": agg["UBarrier"]["BackLoop-BiDirMDN (No-Surp)"]["success"] * 100.0,
        "ub_surp": agg["UBarrier"]["BackLoop-BiDirMDN (+Surp)"]["success"] * 100.0,
        "notrunc": ov["BackLoop-BiDirMDN-NoTrunc (+Surp)"]["obstacle5_success"] * 100.0,
        "bidir": ov["BackLoop-BiDirMDN (+Surp)"]["obstacle5_success"] * 100.0,
        "blind_gain": (part["BlindUBarrier"]["BackLoop-BiDirMDN (+Surp)"]["success"] - part["BlindUBarrier"]["ClassicalPRM-Dijkstra (+Surp)"]["success"]) * 100.0,
    }


class ResultsRenderer:
    def __init__(self, width_px: int, height_px: int, data: dict) -> None:
        self.width_px = width_px
        self.height_px = height_px
        self.data = data
        self.dpi = 100
        self.fig = plt.figure(figsize=(width_px / self.dpi, height_px / self.dpi), dpi=self.dpi, facecolor="#FFFFFF")
        self.ax = self.fig.add_axes([0, 0, 1, 1])

    def render_frame(self, t: float, duration: float = 8.5, card_mode: bool = False) -> np.ndarray:
        ax = self.ax
        ax.clear()
        ax.set_xlim(0, 16)
        ax.set_ylim(0, 9)
        ax.axis("off")
        ax.set_facecolor("#FFFFFF")

        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["Avenir Next", "Helvetica Neue", "DejaVu Sans"]
        plt.rcParams["mathtext.fontset"] = "dejavusans"
        plt.rcParams["mathtext.default"] = "regular"

        if card_mode:
            p_left = 1.0
            p_ood = 1.0
            p_part = 1.0
            p_anno = 1.0
        else:
            p_left = ramp(t, 0.25, 2.05)
            p_ood = ramp(t, 1.85, 3.55)
            p_part = ramp(t, 3.35, 5.15)
            p_anno = ramp(t, 5.05, 5.85)
            if t > duration - 0.55:
                fade_back = 1.0 - ramp(t, duration - 0.55, duration)
                p_left *= (0.12 + 0.88 * fade_back)
                p_ood *= (0.12 + 0.88 * fade_back)
                p_part *= (0.12 + 0.88 * fade_back)
                p_anno *= fade_back

        # Center hairline divider
        ax.plot([8.0, 8.0], [0.95, 8.60], color=HEX_RULE, linewidth=1.2, zorder=1)

        # Panel titles + subtitles
        ax.text(4.0, 8.42, "Six-Task Continuous Planning · 5-Seed Avg", ha="center", va="center", fontsize=17.0, fontweight="semibold", color=HEX_BLUE)
        ax.text(4.0, 7.96, "5 obstacle tasks (TwoRooms, FourRooms, Slalom, UBarrier, BlockedDoor) · 1-step data only", ha="center", va="center", fontsize=9.8, color=HEX_MUTED)

        ax.text(12.0, 8.42, "Zero-Shot OOD & Unmapped Barriers", ha="center", va="center", fontsize=17.0, fontweight="semibold", color=HEX_TEAL)
        ax.text(12.0, 7.96, "Trained on OpenGoal + TwoRooms + FourRooms only · zero test-time gradient updates", ha="center", va="center", fontsize=9.8, color=HEX_MUTED)

        # ==================== LEFT PANEL: OBS-5 HORIZONTAL BAR CHART ====================
        x0 = 3.12
        max_w = 3.85
        y_top = 7.18
        row_step = 0.58
        bar_h = 0.34

        # Subtle vertical gridlines at 0, 25, 50, 75, 100
        y_bot_grid = y_top - (len(self.data["left_bars"]) - 1) * row_step - 0.28
        for tick in [0, 25, 50, 75, 100]:
            xx = x0 + (tick / 100.0) * max_w
            ax.plot([xx, xx], [y_bot_grid, y_top + 0.24], color=HEX_AXIS if tick == 0 else HEX_RULE, lw=1.0 if tick == 0 else 0.75, zorder=1)
            ax.text(xx, y_bot_grid - 0.14, f"{tick}%", ha="center", va="top", fontsize=8.8, color=HEX_MUTED)

        for idx, (lbl, val, std, col, is_hi) in enumerate(self.data["left_bars"]):
            yc = y_top - idx * row_step
            bw = max(0.03, (val / 100.0) * max_w * p_left)
            ax.add_patch(Rectangle((x0, yc - bar_h / 2), bw, bar_h, facecolor=col, edgecolor="none", zorder=3))
            ax.text(x0 - 0.12, yc, lbl, ha="right", va="center", fontsize=9.6, fontweight="semibold" if is_hi else "normal", color=HEX_INK if is_hi else HEX_MUTED)
            val_disp = val * p_left
            val_str = f"{val_disp:.1f}% ± {std:.1f}" if is_hi else f"{val_disp:.1f}%"
            ax.text(x0 + bw + 0.10, yc, val_str, ha="left", va="center", fontsize=9.2, fontweight="bold" if is_hi else "normal", color=col if is_hi else HEX_MUTED)

        # Left bottom clean ablation summary (hairline separator, zero KPI cards)
        ax.plot([0.65, 7.55], [2.42, 2.42], color=HEX_RULE, lw=1.0)
        ub_diff = self.data["ub_surp"] - self.data["ub_nosurp"]
        nt_diff = self.data["bidir"] - self.data["notrunc"]
        ax.text(
            0.70, 2.02,
            rf"Key ablation · +Surp on UBarrier: {self.data['ub_nosurp']:.1f}% $\to$ {self.data['ub_surp']:.1f}%",
            ha="left", va="center", fontsize=10.2, fontweight="semibold", color=HEX_INK, alpha=p_anno,
        )
        ax.text(7.50, 2.02, f"+{ub_diff:.1f} pp", ha="right", va="center", fontsize=10.6, fontweight="bold", color=HEX_TEAL, alpha=p_anno)

        ax.text(
            0.70, 1.56,
            rf"Key ablation · Local goal cloud vs. NoTrunc: {self.data['notrunc']:.1f}% $\to$ {self.data['bidir']:.1f}%",
            ha="left", va="center", fontsize=10.2, fontweight="semibold", color=HEX_INK, alpha=p_anno,
        )
        ax.text(7.50, 1.56, f"+{nt_diff:.1f} pp", ha="right", va="center", fontsize=10.6, fontweight="bold", color=HEX_BLUE, alpha=p_anno)

        # ==================== RIGHT TOP: ZERO-SHOT OOD TOPOLOGIES ====================
        ax.text(8.65, 7.36, "Zero-Shot OOD Maze Topologies (never seen during 1-step training)", ha="left", va="center", fontsize=11.0, fontweight="semibold", color=HEX_INK)

        ood_cols = [
            ("OOD UBarrier", self.data["ood"]["UBarrier"], 10.45),
            ("OOD SlalomBaffle", self.data["ood"]["SlalomBaffle"], 13.75),
        ]
        sub_w = 1.48
        for title, items, bx0 in ood_cols:
            ax.text(bx0 - 0.08, 6.86, title, ha="left", va="center", fontsize=10.0, fontweight="semibold", color=HEX_CHARCOAL)
            ax.plot([bx0, bx0], [5.38, 6.62], color=HEX_AXIS, lw=1.0, zorder=1)
            for j, (lbl, val, col, is_hi) in enumerate(items):
                yc = 6.42 - j * 0.44
                bw = max(0.03, (val / 100.0) * sub_w * p_ood)
                ax.add_patch(Rectangle((bx0, yc - 0.13), bw, 0.26, facecolor=col, edgecolor="none", zorder=3))
                if bx0 < 12.0:
                    ax.text(bx0 - 0.10, yc, lbl, ha="right", va="center", fontsize=9.2, fontweight="semibold" if is_hi else "normal", color=HEX_INK if is_hi else HEX_MUTED)
                ax.text(bx0 + bw + 0.07, yc, f"{val * p_ood:.1f}%", ha="left", va="center", fontsize=9.2, fontweight="bold" if is_hi else "normal", color=col if is_hi else HEX_MUTED)

        # Horizontal rule between OOD & Partial Obs
        ax.plot([8.65, 15.45], [5.00, 5.00], color=HEX_RULE, lw=1.0)

        # ==================== RIGHT BOTTOM: UNMAPPED / INVISIBLE BARRIERS ====================
        ax.text(8.65, 4.62, r"Unmapped & Invisible Barriers (partially observed / $W_{\mathrm{obs}} = 0$)", ha="left", va="center", fontsize=11.0, fontweight="semibold", color=HEX_INK)

        part_cols = [
            ("HiddenDoorTrap", self.data["part"]["HiddenDoorTrap"], 10.95),
            ("BlindUBarrier (all walls invisible)", self.data["part"]["BlindUBarrier"], 13.80),
        ]
        part_w = 1.25
        for title, items, bx0 in part_cols:
            ax.text(bx0 - 0.06, 4.14, title, ha="left", va="center", fontsize=9.7, fontweight="semibold", color=HEX_CHARCOAL)
            ax.plot([bx0, bx0], [2.15, 3.92], color=HEX_AXIS, lw=1.0, zorder=1)
            for j, (lbl, val, col, is_hi) in enumerate(items):
                yc = 3.72 - j * 0.46
                bw = max(0.025, (val / 100.0) * part_w * p_part)
                ax.add_patch(Rectangle((bx0, yc - 0.135), bw, 0.27, facecolor=col, edgecolor="none", zorder=3))
                if bx0 < 12.0:
                    ax.text(bx0 - 0.10, yc, lbl, ha="right", va="center", fontsize=9.1, fontweight="semibold" if is_hi else "normal", color=HEX_INK if is_hi else HEX_MUTED)
                ax.text(bx0 + bw + 0.06, yc, f"{val * p_part:.1f}%", ha="left", va="center", fontsize=9.1, fontweight="bold" if is_hi else "normal", color=col if is_hi else HEX_MUTED)

        # Right bottom summary callout
        ax.text(
            12.0, 1.56,
            f"BlindUBarrier: BackLoop (+Surp) beats ClassicalPRM (+Surp) by +{self.data['blind_gain']:.1f} pp (grid-free)",
            ha="center", va="center", fontsize=10.3, fontweight="semibold", color=HEX_TEAL, alpha=p_anno,
        )

        # Shared bottom provenance footer
        ax.text(
            8.0, 0.56,
            "All metrics loaded live from results/benchmark_6tasks.json & generalization_ood_partial.json · 5 seeds × 24 worlds/task (ddof=1)",
            ha="center", va="center", fontsize=9.8, color=HEX_MUTED,
        )

        self.fig.canvas.draw()
        rgba = np.asarray(self.fig.canvas.buffer_rgba())
        return rgba[:, :, :3].copy()


def main() -> None:
    data = _load_data()

    card_renderer = ResultsRenderer(1600, 900, data)
    card_rgb = card_renderer.render_frame(0.0, card_mode=True)
    plt.close(card_renderer.fig)
    card_path = OUT_DIR / "backloop_results_card.png"
    Image.fromarray(card_rgb, mode="RGB").save(card_path, optimize=True)
    print(f"Saved {card_path} ({card_path.stat().st_size / 1024:.1f} KB)")

    fps = 30
    duration = 8.5
    n_frames = int(round(fps * duration))
    mp4_path = OUT_DIR / "backloop_results.mp4"
    vid_renderer = ResultsRenderer(1920, 1080, data)
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stderr is not None
    for i in range(n_frames):
        buf = vid_renderer.render_frame(i / fps, duration=duration, card_mode=False)
        proc.stdin.write(buf.tobytes())
    proc.stdin.close()
    err = proc.stderr.read()
    proc.wait()
    plt.close(vid_renderer.fig)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg MP4 failed: {err.decode()}")
    print(f"Saved {mp4_path} ({mp4_path.stat().st_size / 1024:.1f} KB)")

    gif_path = OUT_DIR / "backloop_results.gif"
    gif_cmd = [
        "ffmpeg", "-y", "-i", str(mp4_path),
        "-vf", "fps=18,scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
        "-loop", "0",
        str(gif_path),
    ]
    res = subprocess.run(gif_cmd, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg GIF failed: {res.stderr.decode()}")
    print(f"Saved {gif_path} ({gif_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
