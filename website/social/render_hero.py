#!/usr/bin/env python3
"""Render Social Visual #1 (Slot 01 · Hero Intuition) for BackLoop.

Pure-white #FFFFFF minimalist 16:9 split-screen animation matching OrthoSphere's
social visual series (STYLE_GUIDE.md Section 5).
Loads verified 5-seed metrics live from results/benchmark_6tasks.json.

Left:  1-Step Direct Policy · Gets Trapped (Euclidean pull stalls on UBarrier)
Right: BackLoop · 1-Step Model, Backward Wave (local goal cloud -> backward ripple -> early exit -> detour)

Outputs:
  - website/social/backloop_hero.mp4       (1920x1080, H.264 yuv420p, 30fps, 9.0s loop, <5 MB)
  - website/social/backloop_hero.gif       (960x540, 18fps palette-optimized GIF, <5 MB)
  - website/social/backloop_hero_card.png  (1600x900 high-res static keyframe)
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
HEX_SLATE = "#646A75"

RGB_LIGHT = np.array([216, 224, 228]) / 255.0
RGB_TEAL = np.array([15, 138, 107]) / 255.0
RGB_BLUE = np.array([0, 102, 166]) / 255.0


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


def _wave_rgb(strength: float) -> tuple[float, float, float]:
    s = max(0.0, min(1.0, strength))
    if s < 0.5:
        u = s / 0.5
        c = (1 - u) * RGB_LIGHT + u * RGB_TEAL
    else:
        u = (s - 0.5) / 0.5
        c = (1 - u) * RGB_TEAL + u * RGB_BLUE
    return (float(c[0]), float(c[1]), float(c[2]))


class HeroRenderer:
    def __init__(self, width_px: int, height_px: int, metrics: dict[str, float]) -> None:
        self.width_px = width_px
        self.height_px = height_px
        self.metrics = metrics
        self.dpi = 100
        self.fig = plt.figure(figsize=(width_px / self.dpi, height_px / self.dpi), dpi=self.dpi, facecolor="#FFFFFF")
        self.ax = self.fig.add_axes([0, 0, 1, 1])

        # Continuous grid-free waypoint cloud (u, v, hop_dist_from_goal in [0, 3])
        self.cloud = [
            # Hop 0 (inside local goal cloud)
            (0.75, 0.62, 0.25), (0.85, 0.60, 0.20), (0.86, 0.40, 0.22), (0.74, 0.37, 0.28),
            (0.89, 0.50, 0.18), (0.78, 0.72, 0.45),
            # Hop 1 (exiting goal cloud toward top/bottom)
            (0.68, 0.78, 0.85), (0.58, 0.85, 1.10), (0.89, 0.78, 0.90),
            (0.69, 0.23, 0.85), (0.57, 0.15, 1.15), (0.88, 0.22, 0.92),
            # Hop 2 (rounding the U-trap arms)
            (0.45, 0.88, 1.50), (0.33, 0.86, 1.75), (0.21, 0.80, 1.98),
            (0.43, 0.13, 1.55), (0.30, 0.15, 1.85), (0.18, 0.22, 2.10),
            (0.10, 0.82, 2.25), (0.10, 0.18, 2.35),
            # Hop 3 (entering the mouth of the U-trap and reaching s_now)
            (0.14, 0.67, 2.28), (0.15, 0.52, 2.48), (0.26, 0.57, 2.66),
            (0.13, 0.37, 2.42), (0.28, 0.41, 2.75), (0.45, 0.57, 2.95),
            (0.45, 0.42, 2.95), (0.38, 0.50, 2.85),
        ]
        self.detour_uv = [
            (0.39, 0.50),
            (0.26, 0.57),
            (0.15, 0.66),
            (0.21, 0.80),
            (0.43, 0.88),
            (0.66, 0.80),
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

        # U-shaped solid barrier
        arm_t = 0.085
        ax.add_patch(Rectangle((tx(0.54), ty(0.24)), 0.068 * w, 0.52 * h, facecolor=HEX_WALL, edgecolor="none", zorder=5))
        ax.add_patch(Rectangle((tx(0.24), ty(0.76 - arm_t)), 0.368 * w, arm_t * h, facecolor=HEX_WALL, edgecolor="none", zorder=5))
        ax.add_patch(Rectangle((tx(0.24), ty(0.24)), 0.368 * w, arm_t * h, facecolor=HEX_WALL, edgecolor="none", zorder=5))
        return tx, ty

    def render_frame(self, t: float, duration: float = 9.0, card_mode: bool = False) -> np.ndarray:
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
            t = 6.90

        # Smooth fade out/in at loop boundary for seamless repeat
        loop_fade = 1.0
        if not card_mode:
            if t < 0.35:
                loop_fade = ramp(t, 0.0, 0.35)
            elif t > duration - 0.45:
                loop_fade = 1.0 - ramp(t, duration - 0.45, duration)

        # Center hairline divider
        ax.plot([8.0, 8.0], [0.95, 8.55], color=HEX_RULE, linewidth=1.2, zorder=1)

        # Top split headers
        ax.text(4.0, 8.42, "1-Step Direct Policy · Gets Trapped", ha="center", va="center", fontsize=18.0, fontweight="semibold", color=HEX_CHARCOAL)
        ax.text(12.0, 8.42, "BackLoop · 1-Step Model, Backward Wave", ha="center", va="center", fontsize=18.0, fontweight="semibold", color=HEX_BLUE)

        # Arena bounding boxes
        aw, ah = 6.70, 5.55
        ay = 1.95
        ltx, lty = self._draw_arena(ax, 0.65, ay, aw, ah)
        rtx, rty = self._draw_arena(ax, 8.65, ay, aw, ah)

        # ==================== LEFT PANEL: 1-STEP DIRECT / GREEDY ====================
        lgx, lgy = ltx(0.80), lty(0.50)
        _draw_star(ax, lgx, lgy, 0.24, 0.105, facecolor=HEX_AMBER, edgecolor="#FFFFFF", linewidth=1.4, zorder=8)
        ax.text(lgx, lty(0.37), "goal", ha="center", va="center", fontsize=11.0, fontweight="semibold", color="#A86900", zorder=8)

        # Direct Euclidean pull arrow (dashed gray/vermilion pointing straight through wall)
        ax.add_patch(
            FancyArrowPatch(
                (ltx(0.41), lty(0.50)), (ltx(0.75), lty(0.50)),
                arrowstyle="-|>,head_length=6.5,head_width=4.0",
                color=HEX_VERMILION, linewidth=1.6, linestyle=(0, (4, 3)), alpha=0.35 * loop_fade, zorder=3,
            )
        )

        # Animated repeated bumping against the inner vertical wall (u = 0.515)
        if card_mode:
            lu = 0.508
            bump_pulse = 0.65
            stalls_shown = 3
        else:
            # 3 bump cycles across [0.4, 7.6]
            cycle = ((t - 0.4) % 2.2) / 2.2 if t >= 0.4 else 0.0
            if cycle < 0.35:
                u_move = smoothstep(cycle / 0.35)
                lu = 0.39 + u_move * 0.118
                bump_pulse = 0.0
            elif cycle < 0.60:
                lu = 0.508 - 0.015 * math.sin((cycle - 0.35) / 0.25 * math.pi)
                bump_pulse = 1.0 - (cycle - 0.35) / 0.25
            else:
                u_back = smoothstep((cycle - 0.60) / 0.40)
                lu = 0.508 - u_back * 0.118
                bump_pulse = 0.0
            stalls_shown = min(3, int(max(0.0, t - 0.8) / 2.2) + (1 if t > 1.15 else 0))

        lx_pos, ly_pos = ltx(lu), lty(0.50)
        # Subtle trail of failed greedy tries
        ax.plot([ltx(0.39), lx_pos], [lty(0.50), ly_pos], color=HEX_VERMILION, lw=2.4, alpha=0.45 * loop_fade, zorder=6)

        if bump_pulse > 0.02:
            for r_fac, alp in [(1.0, 0.35), (1.7, 0.18)]:
                rad = 0.18 + (1.0 - bump_pulse) * 0.34 * r_fac
                ax.add_patch(Circle((ltx(0.535), lty(0.50)), rad, facecolor="none", edgecolor=HEX_VERMILION, linewidth=2.0, alpha=alp * bump_pulse * loop_fade, zorder=7))
            # Crisp stall X at wall impact
            cx_x, cy_x = ltx(0.54), lty(0.50)
            ax.add_patch(Circle((cx_x, cy_x), 0.145, facecolor="#FFFFFF", edgecolor=HEX_VERMILION, linewidth=1.6, alpha=min(1.0, bump_pulse * 1.4) * loop_fade, zorder=9))
            ax.plot([cx_x - 0.065, cx_x + 0.065], [cy_x - 0.065, cy_x + 0.065], color=HEX_VERMILION, lw=2.2, alpha=min(1.0, bump_pulse * 1.4) * loop_fade, zorder=9.5)
            ax.plot([cx_x - 0.065, cx_x + 0.065], [cy_x + 0.065, cy_x - 0.065], color=HEX_VERMILION, lw=2.2, alpha=min(1.0, bump_pulse * 1.4) * loop_fade, zorder=9.5)

        ax.add_patch(Circle((lx_pos, ly_pos), 0.17, facecolor=HEX_BLUE, edgecolor="#FFFFFF", linewidth=2.2, zorder=8.5))
        ax.text(ltx(0.39), lty(0.38), "start", ha="center", va="center", fontsize=10.8, fontweight="semibold", color=HEX_BLUE, zorder=8)

        # Status kicker inside left arena top
        left_status = r"Greedy 1-step pull $\to$ blocked by wall" if stalls_shown == 0 else "Stalled in local trap (no multi-hop plan)"
        ax.text(4.0, ay + ah + 0.28, left_status, ha="center", va="center", fontsize=11.2, fontweight="medium", color=HEX_VERMILION if stalls_shown > 0 else HEX_MUTED, alpha=loop_fade)

        # ==================== RIGHT PANEL: BACKLOOP ====================
        rgx, rgy = rtx(0.80), rty(0.50)
        # Beat 1: Local truncated goal cloud (0.2 -> 1.1s)
        p_goal = ramp(t, 0.25, 1.05) if not card_mode else 1.0
        goal_r = 0.185 * min(aw, ah) * (0.35 + 0.65 * p_goal)
        for frac, alp in [(1.0, 0.09), (0.68, 0.14), (0.40, 0.20)]:
            ax.add_patch(Circle((rgx, rgy), goal_r * frac, facecolor=HEX_AMBER, edgecolor="none", alpha=alp * p_goal * loop_fade, zorder=2.5))
        ax.add_patch(
            Circle((rgx, rgy), goal_r, facecolor="none", edgecolor=HEX_AMBER, linewidth=1.3, linestyle=(0, (4, 3)), alpha=0.85 * p_goal * loop_fade, zorder=3)
        )

        # Beat 2: Backward Bellman wavefront k = 0 -> 3 over [1.05, 3.65]
        wave_k = 3.25 * ramp(t, 1.05, 3.65) if not card_mode else 3.25
        for u, v, hop in self.cloud:
            cx, cy = rtx(u), rty(v)
            act = max(0.0, min(1.0, (wave_k - hop + 0.35) / 0.45))
            # Higher value near goal (hop=0 -> 1.0, hop=3 -> 0.38)
            val_strength = act * (1.0 - 0.20 * hop)
            col = _wave_rgb(val_strength) if act > 0.02 else (0.85, 0.87, 0.89)
            rad = 0.068 + 0.026 * act
            ax.add_patch(Circle((cx, cy), rad, facecolor=col, edgecolor="#FFFFFF", linewidth=0.9, alpha=(0.45 + 0.50 * act) * loop_fade, zorder=4))
            # Subtle wave-arrival pulse ring
            if not card_mode and 0.02 < (wave_k - hop) < 0.42:
                pulse_u = (wave_k - hop) / 0.42
                ax.add_patch(
                    Circle((cx, cy), rad + 0.18 * pulse_u, facecolor="none", edgecolor=HEX_TEAL, linewidth=1.2, alpha=0.55 * (1 - pulse_u) * loop_fade, zorder=3.8)
                )

        # Beat 3: Early exit + detour path trace [3.65, 4.45]
        p_path = ramp(t, 3.65, 4.45) if not card_mode else 1.0
        detour_xy = [(rtx(u), rty(v)) for u, v in self.detour_uv]
        if p_path > 0.01:
            _, _, trace_pts = _interp_polyline(detour_xy, p_path)
            px = [p[0] for p in trace_pts]
            py = [p[1] for p in trace_pts]
            ax.plot(px, py, color="#FFFFFF", lw=5.8, solid_capstyle="round", solid_joinstyle="round", alpha=0.85 * loop_fade, zorder=5.8)
            ax.plot(px, py, color=HEX_TEAL, lw=3.2, solid_capstyle="round", solid_joinstyle="round", alpha=0.95 * loop_fade, zorder=6.2)

        # Beat 4: Agent follows stitched 1-step subgoals around U-wall [4.45, 7.20]
        p_agent = ramp(t, 4.45, 7.15) if not card_mode else 0.72
        ax_pos, ay_pos, _ = _interp_polyline(detour_xy, p_agent)
        # Subtle arrival burst when agent reaches goal
        if p_agent > 0.96 and not card_mode:
            arr_u = (t - 7.10) / 0.75
            if 0.0 <= arr_u <= 1.0:
                ax.add_patch(Circle((rgx, rgy), 0.24 + 0.48 * arr_u, facecolor="none", edgecolor=HEX_TEAL, linewidth=2.4, alpha=0.75 * (1 - arr_u) * loop_fade, zorder=7.5))

        _draw_star(ax, rgx, rgy, 0.24, 0.105, facecolor=HEX_AMBER, edgecolor="#FFFFFF", linewidth=1.4, zorder=8)
        ax.add_patch(Circle((ax_pos, ay_pos), 0.17, facecolor=HEX_BLUE, edgecolor="#FFFFFF", linewidth=2.2, zorder=8.8))
        # Ghost start marker once agent leaves start
        if p_agent > 0.05:
            ax.add_patch(Circle((rtx(0.39), rty(0.50)), 0.11, facecolor="none", edgecolor=HEX_BLUE, linewidth=1.4, linestyle=":", alpha=0.65 * loop_fade, zorder=7))
        ax.text(rtx(0.39), rty(0.38), "start", ha="center", va="center", fontsize=10.8, fontweight="semibold", color=HEX_BLUE, zorder=8)
        ax.text(rgx, rty(0.245), "local goal\ncloud $V^{(0)}$", ha="center", va="center", fontsize=10.0, fontweight="semibold", color="#A86900", linespacing=1.15, zorder=8)

        # Dynamic status kicker above right arena
        if card_mode or t >= 4.45:
            r_status = "Early exit at $k^* = 3$  ·  stitches 1-step detour"
            r_col = HEX_TEAL
        elif t >= 3.65:
            r_status = r"Wave reached start $\to$ Early exit ($k^* = 3$)"
            r_col = HEX_TEAL
        elif t >= 1.05:
            k_disp = min(3, max(1, int(math.ceil(wave_k))))
            r_status = f"Backward Bellman pass k = {k_disp}  (strictly 1-step critic)"
            r_col = HEX_BLUE
        else:
            r_status = "Seed strictly local goal cloud $V^{(0)}$ (zero outside radius)"
            r_col = "#A86900"
        ax.text(12.0, ay + ah + 0.28, r_status, ha="center", va="center", fontsize=11.2, fontweight="medium", color=r_col, alpha=loop_fade)

        # ==================== BOTTOM VERIFIED CALLOUTS ====================
        ax.text(
            4.0, 1.32,
            f"Obstacle avg: {self.metrics['greedy']:.1f}% Greedy · {self.metrics['bc']:.1f}% 1-Step BC",
            ha="center", va="center", fontsize=13.5, fontweight="semibold", color=HEX_VERMILION,
        )
        ax.text(
            12.0, 1.32,
            f"Zero multi-hop demos · {self.metrics['bidir']:.1f}% grid-free ({self.metrics['grid']:.1f}% grid)",
            ha="center", va="center", fontsize=13.5, fontweight="semibold", color=HEX_TEAL,
        )

        # Minimal shared bottom legend
        leg_y = 0.56
        leg_items = [
            (2.35, HEX_BLUE, "o", "Agent"),
            (4.15, HEX_AMBER, "star", "Local goal cloud"),
            (6.85, HEX_TEAL, "dot", "Backward value wave $V^{(k)}$"),
            (10.35, HEX_TEAL, "line", "Stitched 1-step detour"),
            (13.55, HEX_VERMILION, "x", "Wall stall"),
        ]
        for x0, col, kind, lbl in leg_items:
            if kind == "o":
                ax.add_patch(Circle((x0, leg_y), 0.10, facecolor=col, edgecolor="#FFFFFF", lw=1.0))
            elif kind == "star":
                _draw_star(ax, x0, leg_y, 0.13, 0.055, facecolor=col, edgecolor="none")
            elif kind == "dot":
                ax.add_patch(Circle((x0, leg_y), 0.075, facecolor=col, edgecolor="none"))
            elif kind == "line":
                ax.plot([x0 - 0.14, x0 + 0.12], [leg_y, leg_y], color=col, lw=2.8, solid_capstyle="round")
            elif kind == "x":
                ax.plot([x0 - 0.07, x0 + 0.07], [leg_y - 0.07, leg_y + 0.07], color=col, lw=2.0)
                ax.plot([x0 - 0.07, x0 + 0.07], [leg_y + 0.07, leg_y - 0.07], color=col, lw=2.0)
            ax.text(x0 + 0.22, leg_y, lbl, ha="left", va="center", fontsize=10.5, color=HEX_MUTED)

        self.fig.canvas.draw()
        rgba = np.asarray(self.fig.canvas.buffer_rgba())
        return rgba[:, :, :3].copy()


def _load_metrics() -> dict[str, float]:
    with BENCH_JSON.open() as f:
        b = json.load(f)
    return {
        "greedy": b["overall"]["GreedySys1"]["obstacle5_success"] * 100.0,
        "bc": b["overall"]["OneStepBC"]["obstacle5_success"] * 100.0,
        "bidir": b["overall"]["BackLoop-BiDirMDN (+Surp)"]["obstacle5_success"] * 100.0,
        "grid": b["overall"]["BackLoop-Grid (+Surp)"]["obstacle5_success"] * 100.0,
    }


def main() -> None:
    metrics = _load_metrics()

    # 1. Static 1600x900 card
    card_renderer = HeroRenderer(1600, 900, metrics)
    card_rgb = card_renderer.render_frame(0.0, card_mode=True)
    plt.close(card_renderer.fig)
    card_path = OUT_DIR / "backloop_hero_card.png"
    Image.fromarray(card_rgb, mode="RGB").save(card_path, optimize=True)
    print(f"Saved {card_path} ({card_path.stat().st_size / 1024:.1f} KB)")

    # 2. 9.0s @ 30fps (270 frames) 1920x1080 H.264 MP4
    fps = 30
    duration = 9.0
    n_frames = int(round(fps * duration))
    mp4_path = OUT_DIR / "backloop_hero.mp4"
    vid_renderer = HeroRenderer(1920, 1080, metrics)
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

    # 3. 960x540 @ 18fps palette-optimized GIF
    gif_path = OUT_DIR / "backloop_hero.gif"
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
