#!/usr/bin/env python3
"""Render Social Visual #2 (Slot 02 · The Twist / Failure Mode) for BackLoop.

Pure-white #FFFFFF minimalist 16:9 split-screen animation showing why even a 2.0%
false-positive rate breaks multi-hop planning—and how continuous online +Surp
suppression fixes ghost shortcuts & invisible barriers in one bump with zero retraining.
Loads all verified metrics live from results/benchmark_6tasks.json and
results/generalization_ood_partial.json.

Left:  Without +Surp · Exploits Ghost Shortcut (keeps slamming into wall)
Right: With +Surp · Suppresses Wall & Reroutes (1 bump -> Gaussian halo -> detour)

Outputs:
  - website/social/backloop_twist.mp4       (1920x1080, H.264 yuv420p, 30fps, 9.2s loop, <5 MB)
  - website/social/backloop_twist.gif       (960x540, 18fps palette-optimized GIF, <5 MB)
  - website/social/backloop_twist_card.png  (1600x900 high-res static keyframe)
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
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
HEX_ARENA_BG = "#FAF9F6"
HEX_WALL = "#24272E"

HEX_BLUE = "#0066A6"
HEX_TEAL = "#0F8A6B"
HEX_AMBER = "#D98A00"
HEX_VERMILION = "#D63A22"


def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def ramp(t: float, t0: float, t1: float) -> float:
    if t1 <= t0:
        return 1.0 if t >= t0 else 0.0
    return smoothstep((t - t0) / (t1 - t0))


def _draw_star(ax, cx: float, cy: float, r_outer: float, r_inner: float, **kwargs) -> None:
    angles = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, 11)[:-1]
    radii = np.where(np.arange(10) % 2 == 0, r_outer, r_inner)
    xs = cx + radii * np.cos(angles)
    ys = cy + radii * np.sin(angles)
    ax.add_patch(Polygon(np.column_stack([xs, ys]), closed=True, **kwargs))


def _interp_polyline(pts: list[tuple[float, float]], frac: float) -> tuple[float, float, list[tuple[float, float]]]:
    frac = max(0.0, min(1.0, frac))
    segs = [math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1)]
    total = sum(segs)
    target = frac * total
    acc = 0.0
    trail = [pts[0]]
    for i, sl in enumerate(segs):
        if acc + sl >= target or i == len(segs) - 1:
            local = 0.0 if sl == 0 else (target - acc) / sl
            local = max(0.0, min(1.0, local))
            x = pts[i][0] + local * (pts[i + 1][0] - pts[i][0])
            y = pts[i][1] + local * (pts[i + 1][1] - pts[i][1])
            trail.append((x, y))
            return x, y, trail
        acc += sl
        trail.append(pts[i + 1])
    return pts[-1][0], pts[-1][1], trail


class TwistRenderer:
    def __init__(self, width_px: int, height_px: int, metrics: dict[str, float]) -> None:
        self.width_px = width_px
        self.height_px = height_px
        self.metrics = metrics
        self.dpi = 100
        self.fig = plt.figure(figsize=(width_px / self.dpi, height_px / self.dpi), dpi=self.dpi, facecolor="#FFFFFF")
        self.ax = self.fig.add_axes([0, 0, 1, 1])

        self.detour_uv = [
            (0.49, 0.56),  # right after the bump & slight pullback
            (0.37, 0.54),
            (0.22, 0.60),
            (0.15, 0.72),
            (0.24, 0.84),
            (0.46, 0.89),
            (0.67, 0.80),
            (0.76, 0.63),
            (0.80, 0.50),
        ]

    def _draw_arena(self, ax, x0: float, y0: float, w: float, h: float):
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0), w, h,
                boxstyle="round,pad=0.0,rounding_size=0.10",
                facecolor=HEX_ARENA_BG, edgecolor=HEX_RULE, linewidth=1.3, zorder=1,
            )
        )

        def tx(u: float) -> float:
            return x0 + u * w

        def ty(v: float) -> float:
            return y0 + v * h

        arm_t = 0.085
        ax.add_patch(Rectangle((tx(0.54), ty(0.24)), 0.068 * w, 0.52 * h, facecolor=HEX_WALL, edgecolor="none", zorder=5))
        ax.add_patch(Rectangle((tx(0.24), ty(0.76 - arm_t)), 0.368 * w, arm_t * h, facecolor=HEX_WALL, edgecolor="none", zorder=5))
        ax.add_patch(Rectangle((tx(0.24), ty(0.24)), 0.368 * w, arm_t * h, facecolor=HEX_WALL, edgecolor="none", zorder=5))

        # Local goal cloud
        gx, gy = tx(0.80), ty(0.50)
        gr = 0.175 * min(w, h)
        for frac, alp in [(1.0, 0.08), (0.65, 0.13), (0.38, 0.19)]:
            ax.add_patch(Circle((gx, gy), gr * frac, facecolor=HEX_AMBER, edgecolor="none", alpha=alp, zorder=2.5))
        ax.add_patch(Circle((gx, gy), gr, facecolor="none", edgecolor=HEX_AMBER, linewidth=1.2, linestyle=(0, (4, 3)), alpha=0.82, zorder=3))
        _draw_star(ax, gx, gy, 0.24, 0.105, facecolor=HEX_AMBER, edgecolor="#FFFFFF", linewidth=1.4, zorder=8)
        ax.text(gx, ty(0.34), "goal", ha="center", va="center", fontsize=10.8, fontweight="semibold", color="#A86900", zorder=8)
        return tx, ty

    def render_frame(self, t: float, duration: float = 9.2, card_mode: bool = False) -> np.ndarray:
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
            t = 6.95

        loop_fade = 1.0
        if not card_mode:
            if t < 0.35:
                loop_fade = ramp(t, 0.0, 0.35)
            elif t > duration - 0.45:
                loop_fade = 1.0 - ramp(t, duration - 0.45, duration)

        ax.plot([8.0, 8.0], [0.95, 8.55], color=HEX_RULE, linewidth=1.2, zorder=1)
        ax.text(4.0, 8.42, "Without +Surp · Exploits Ghost Shortcut", ha="center", va="center", fontsize=17.8, fontweight="semibold", color=HEX_CHARCOAL)
        ax.text(12.0, 8.42, "With +Surp · Suppresses Wall & Reroutes", ha="center", va="center", fontsize=17.8, fontweight="semibold", color=HEX_BLUE)

        aw, ah = 6.70, 5.55
        ay = 1.95
        ltx, lty = self._draw_arena(ax, 0.65, ay, aw, ah)
        rtx, rty = self._draw_arena(ax, 8.65, ay, aw, ah)

        # Shared ghost edge coordinates (start -> across wall -> near goal)
        g_start = (0.39, 0.50)
        g_hit = (0.515, 0.568)
        g_mid = (0.575, 0.60)
        g_end = (0.71, 0.665)

        # ==================== LEFT PANEL: NO-SURP (EXPLOITS GHOST EDGE FOREVER) ====================
        ax.add_patch(
            FancyArrowPatch(
                (ltx(g_start[0]), lty(g_start[1])), (ltx(g_end[0]), lty(g_end[1])),
                arrowstyle="-|>,head_length=6.5,head_width=4.0",
                color=HEX_VERMILION, linewidth=2.5, linestyle=(0, (5, 3)), alpha=0.92 * loop_fade, zorder=6,
            )
        )
        ax.text(
            ltx(0.68), lty(0.755),
            f"1-hop ghost edge\n({self.metrics['fp']:.1f}% critic FP)",
            ha="center", va="center", fontsize=10.0, fontweight="semibold", color=HEX_VERMILION, linespacing=1.15,
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
            zorder=8,
        )

        # Repeated bumps on left panel
        if card_mode:
            lu, lv = g_hit
            lbump = 0.72
            retry_n = 3
        else:
            cyc = ((t - 0.55) % 2.1) / 2.1 if t >= 0.55 else 0.0
            if cyc < 0.42:
                f = smoothstep(cyc / 0.42)
                lu = g_start[0] + f * (g_hit[0] - g_start[0])
                lv = g_start[1] + f * (g_hit[1] - g_start[1])
                lbump = 0.0
            elif cyc < 0.68:
                lbump = 1.0 - (cyc - 0.42) / 0.26
                lu = g_hit[0] - 0.015 * math.sin((cyc - 0.42) / 0.26 * math.pi)
                lv = g_hit[1] - 0.008 * math.sin((cyc - 0.42) / 0.26 * math.pi)
            else:
                f = smoothstep((cyc - 0.68) / 0.32)
                lu = g_hit[0] + f * (g_start[0] - g_hit[0])
                lv = g_hit[1] + f * (g_start[1] - g_hit[1])
                lbump = 0.0
            retry_n = min(4, int(max(0.0, t - 0.9) / 2.1) + (1 if t > 1.35 else 0))

        if lbump > 0.02:
            for rf, alp in [(1.0, 0.38), (1.7, 0.18)]:
                ax.add_patch(Circle((ltx(0.54), lty(0.58)), 0.18 + (1 - lbump) * 0.35 * rf, facecolor="none", edgecolor=HEX_VERMILION, linewidth=2.0, alpha=alp * lbump * loop_fade, zorder=7.5))

        ax.add_patch(Circle((ltx(lu), lty(lv)), 0.17, facecolor=HEX_BLUE, edgecolor="#FFFFFF", linewidth=2.2, zorder=8.8))
        ax.text(ltx(0.39), lty(0.37), "start", ha="center", va="center", fontsize=10.8, fontweight="semibold", color=HEX_BLUE, zorder=8)

        l_status = "Shortest path cuts straight through wall" if retry_n == 0 else f"Replan #{retry_n}: picks same ghost edge again"
        ax.text(4.0, ay + ah + 0.28, l_status, ha="center", va="center", fontsize=11.2, fontweight="medium", color=HEX_VERMILION, alpha=loop_fade)

        # ==================== RIGHT PANEL: +SURP (1 BUMP -> SUPPRESS -> REROUTE) ====================
        # Phase 1 [0.55, 1.55]: Agent initially follows same ghost edge and bumps wall once
        # Phase 2 [1.55, 2.55]: +Surp Gaussian halo blooms, crosses out ghost edge (zero retraining)
        # Phase 3 [2.55, 3.65]: Fresh backward wave traces verified detour around U-trap
        # Phase 4 [3.65, 7.20]: Agent smoothly follows detour to goal
        p_hit = ramp(t, 0.55, 1.48) if not card_mode else 1.0
        p_sup = ramp(t, 1.52, 2.25) if not card_mode else 1.0
        p_detour = ramp(t, 2.35, 3.35) if not card_mode else 1.0
        p_run = ramp(t, 3.45, 7.15) if not card_mode else 0.74

        # Ghost edge fades slightly once suppressed
        ghost_alpha = (0.92 - 0.32 * p_sup) * loop_fade
        ax.add_patch(
            FancyArrowPatch(
                (rtx(g_start[0]), rty(g_start[1])), (rtx(g_end[0]), rty(g_end[1])),
                arrowstyle="-|>,head_length=6.0,head_width=3.8",
                color=HEX_VERMILION, linewidth=2.3, linestyle=(0, (5, 3)), alpha=ghost_alpha, zorder=6,
            )
        )

        # +Surp continuous Gaussian inhibition halo around stalled edge neighborhood
        if p_sup > 0.01:
            mx, my = rtx(g_mid[0]), rty(g_mid[1])
            for rf, alp in [(1.0, 0.14), (0.68, 0.18), (0.38, 0.22)]:
                ax.add_patch(Circle((mx, my), 0.56 * p_sup * rf, facecolor=HEX_VERMILION, edgecolor="none", alpha=alp * p_sup * loop_fade, zorder=5.2))
            ax.add_patch(Circle((mx, my), 0.56 * p_sup, facecolor="none", edgecolor=HEX_VERMILION, linewidth=1.2, linestyle=":", alpha=0.75 * p_sup * loop_fade, zorder=5.4))

            # Crisp red X crossing out ghost edge
            ax.add_patch(Circle((mx, my), 0.175 * p_sup, facecolor="#FFFFFF", edgecolor=HEX_VERMILION, linewidth=1.8, alpha=p_sup * loop_fade, zorder=7.5))
            xr = 0.082 * p_sup
            ax.plot([mx - xr, mx + xr], [my - xr, my + xr], color=HEX_VERMILION, lw=2.4, solid_capstyle="round", alpha=p_sup * loop_fade, zorder=8)
            ax.plot([mx - xr, mx + xr], [my + xr, my - xr], color=HEX_VERMILION, lw=2.4, solid_capstyle="round", alpha=p_sup * loop_fade, zorder=8)

            ax.text(
                rtx(0.57), rty(0.135),
                "×  +Surp Gaussian inhibition (zero retraining)",
                ha="center", va="center", fontsize=10.2, fontweight="semibold", color=HEX_VERMILION, alpha=p_sup * loop_fade, zorder=8.5,
            )

        # Verified detour curve
        detour_xy = [(rtx(u), rty(v)) for u, v in self.detour_uv]
        if p_detour > 0.01:
            _, _, d_pts = _interp_polyline(detour_xy, p_detour)
            ax.plot([p[0] for p in d_pts], [p[1] for p in d_pts], color="#FFFFFF", lw=5.8, solid_capstyle="round", solid_joinstyle="round", alpha=0.85 * loop_fade, zorder=5.8)
            ax.plot([p[0] for p in d_pts], [p[1] for p in d_pts], color=HEX_TEAL, lw=3.2, solid_capstyle="round", solid_joinstyle="round", alpha=0.95 * loop_fade, zorder=6.2)

        # Agent position on right panel
        if not card_mode and t < 1.55:
            ru = g_start[0] + p_hit * (g_hit[0] - g_start[0])
            rv = g_start[1] + p_hit * (g_hit[1] - g_start[1])
            rx_pos, ry_pos = rtx(ru), rty(rv)
        elif not card_mode and t < 3.45:
            pb = ramp(t, 1.55, 2.15)
            ru = g_hit[0] + pb * (self.detour_uv[0][0] - g_hit[0])
            rv = g_hit[1] + pb * (self.detour_uv[0][1] - g_hit[1])
            rx_pos, ry_pos = rtx(ru), rty(rv)
        else:
            rx_pos, ry_pos, _ = _interp_polyline(detour_xy, p_run)

        if p_run > 0.96 and not card_mode:
            arr_u = (t - 7.10) / 0.75
            if 0.0 <= arr_u <= 1.0:
                ax.add_patch(Circle((rtx(0.80), rty(0.50)), 0.24 + 0.48 * arr_u, facecolor="none", edgecolor=HEX_TEAL, linewidth=2.4, alpha=0.75 * (1 - arr_u) * loop_fade, zorder=7.5))

        ax.add_patch(Circle((rtx(g_start[0]), rty(g_start[1])), 0.105, facecolor="none", edgecolor=HEX_BLUE, linewidth=1.3, linestyle=":", alpha=0.65 * loop_fade, zorder=6.5))
        ax.add_patch(Circle((rx_pos, ry_pos), 0.17, facecolor=HEX_BLUE, edgecolor="#FFFFFF", linewidth=2.2, zorder=8.8))
        ax.text(rtx(0.39), rty(0.37), "start", ha="center", va="center", fontsize=10.8, fontweight="semibold", color=HEX_BLUE, zorder=8)

        # Dynamic status kicker on right
        if card_mode or t >= 3.45:
            r_status = r"Ghost edge suppressed $\to$ fresh backward wave solves detour"
            r_col = HEX_TEAL
        elif t >= 1.52:
            r_status = r"1 stall detected $\to$ suppress edge neighborhood online (+Surp)"
            r_col = HEX_VERMILION
        else:
            r_status = "First attempt also hits the 2.0% ghost shortcut..."
            r_col = HEX_MUTED
        ax.text(12.0, ay + ah + 0.28, r_status, ha="center", va="center", fontsize=11.2, fontweight="medium", color=r_col, alpha=loop_fade)

        # ==================== BOTTOM VERIFIED NUMBERS ====================
        ax.text(
            4.0, 1.32,
            f"UBarrier: {self.metrics['ub_nosurp']:.1f}%  ·  Invisible BlindUBarrier: {self.metrics['blind_nosurp']:.1f}%",
            ha="center", va="center", fontsize=13.5, fontweight="semibold", color=HEX_VERMILION,
        )
        ax.text(
            12.0, 1.32,
            f"UBarrier: {self.metrics['ub_surp']:.1f}%  ·  Invisible BlindUBarrier: {self.metrics['blind_bidir']:.1f}–{self.metrics['blind_grid']:.1f}%",
            ha="center", va="center", fontsize=13.5, fontweight="semibold", color=HEX_TEAL,
        )

        # Subtle footer provenance
        ax.text(
            8.0, 0.56,
            "Verified 5-seed means (24 unseen worlds/task) · BackLoop-BiDirMDN & Grid · Zero gradient updates at test time",
            ha="center", va="center", fontsize=10.2, color=HEX_MUTED,
        )

        self.fig.canvas.draw()
        rgba = np.asarray(self.fig.canvas.buffer_rgba())
        return rgba[:, :, :3].copy()


def _load_metrics() -> dict[str, float]:
    with BENCH_JSON.open() as f:
        b = json.load(f)
    with GEN_JSON.open() as f:
        g = json.load(f)
    return {
        "fp": b["train_summary"]["val_1step_fp"] * 100.0,
        "ub_nosurp": b["aggregate"]["UBarrier"]["BackLoop-BiDirMDN (No-Surp)"]["success"] * 100.0,
        "ub_surp": b["aggregate"]["UBarrier"]["BackLoop-BiDirMDN (+Surp)"]["success"] * 100.0,
        "blind_nosurp": g["partial_obs_aggregate"]["BlindUBarrier"]["BackLoop-BiDirMDN (No-Surp)"]["success"] * 100.0,
        "blind_bidir": g["partial_obs_aggregate"]["BlindUBarrier"]["BackLoop-BiDirMDN (+Surp)"]["success"] * 100.0,
        "blind_grid": g["partial_obs_aggregate"]["BlindUBarrier"]["BackLoop-Grid (+Surp)"]["success"] * 100.0,
    }


def main() -> None:
    metrics = _load_metrics()

    card_renderer = TwistRenderer(1600, 900, metrics)
    card_rgb = card_renderer.render_frame(0.0, card_mode=True)
    plt.close(card_renderer.fig)
    card_path = OUT_DIR / "backloop_twist_card.png"
    Image.fromarray(card_rgb, mode="RGB").save(card_path, optimize=True)
    print(f"Saved {card_path} ({card_path.stat().st_size / 1024:.1f} KB)")

    fps = 30
    duration = 9.2
    n_frames = int(round(fps * duration))
    mp4_path = OUT_DIR / "backloop_twist.mp4"
    vid_renderer = TwistRenderer(1920, 1080, metrics)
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

    gif_path = OUT_DIR / "backloop_twist.gif"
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
