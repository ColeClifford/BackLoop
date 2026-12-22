#!/usr/bin/env python3
"""Render the Field Notebook Calling Card (NO. 02) for BackLoop.

Follows STYLE_GUIDE.md Section 5 — Warm Midori dot-grid paper, faint archival
margin rule, tilted vermilion lab stamp (C. CLIFFORD · NO. 02), minimal serif
title + 6-word tagline, and open text-free BackLoop geometry.

Outputs:
  - website/social/backloop_og_card.png         (1200x630, 1.91:1 OG/Slack/X unfurl)
  - website/social/backloop_github_preview.png  (1280x640, 2:1 GitHub social preview)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import matplotlib.transforms as transforms
import numpy as np

OUT_DIR = Path(__file__).resolve().parent

PAPER = "#FAF7F0"
DOT_COL = "#D5CEBE"
MARGIN_COL = "#E4C6BC"
INK = "#1A1917"
INK_SEC = "#524F49"
INK_MUTED = "#7C776D"
WALL_DARK = "#1C1F26"

BLUE = "#0066A6"
TEAL = "#0F8A6B"
VERMILION = "#D6401B"
AMBER = "#D98A00"


def _draw_star(ax, cx: float, cy: float, r_outer: float, r_inner: float, **kwargs) -> None:
    angles = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, 11)[:-1]
    radii = np.where(np.arange(10) % 2 == 0, r_outer, r_inner)
    xs = cx + radii * np.cos(angles)
    ys = cy + radii * np.sin(angles)
    ax.add_patch(Polygon(np.column_stack([xs, ys]), closed=True, **kwargs))


def _draw_backloop_glyph(ax, x0: float, y0: float, w: float, h: float, scale: float = 1.12) -> None:
    def tx(u: float) -> float:
        return x0 + u * w

    def ty(v: float) -> float:
        return y0 + v * h

    # 1. Local truncated goal cloud
    gx, gy = tx(0.80), ty(0.50)
    gr = 0.21 * min(w, h)
    for frac, alp in [(1.0, 0.10), (0.66, 0.15), (0.38, 0.22)]:
        ax.add_patch(Circle((gx, gy), gr * frac, facecolor=AMBER, edgecolor="none", alpha=alp, zorder=3))
    ax.add_patch(
        Circle((gx, gy), gr, facecolor="none", edgecolor=AMBER, lw=1.5 * scale, linestyle=(0, (4, 3)), alpha=0.88, zorder=3.5)
    )

    # 2. Sparse continuous waypoint cloud
    dots = [
        (0.73, 0.68, 0.95), (0.88, 0.65, 0.92), (0.89, 0.36, 0.90), (0.72, 0.32, 0.88),
        (0.62, 0.83, 0.82), (0.46, 0.90, 0.72), (0.29, 0.86, 0.62), (0.16, 0.76, 0.54),
        (0.12, 0.58, 0.46), (0.24, 0.57, 0.42), (0.15, 0.35, 0.36), (0.30, 0.14, 0.46),
        (0.52, 0.13, 0.62), (0.74, 0.17, 0.76), (0.91, 0.82, 0.76), (0.09, 0.18, 0.24),
    ]
    for u, v, val in dots:
        c = TEAL if val < 0.75 else BLUE
        ax.add_patch(
            Circle(
                (tx(u), ty(v)),
                0.068 * scale,
                facecolor=c,
                edgecolor=PAPER,
                linewidth=0.8,
                alpha=0.32 + 0.56 * val,
                zorder=4,
            )
        )

    # 3. Bold U-shaped barrier
    arm_t = 0.095
    ax.add_patch(Rectangle((tx(0.53), ty(0.22)), 0.075 * w, 0.56 * h, facecolor=WALL_DARK, edgecolor="none", zorder=5))
    ax.add_patch(Rectangle((tx(0.22), ty(0.78 - arm_t)), 0.385 * w, arm_t * h, facecolor=WALL_DARK, edgecolor="none", zorder=5))
    ax.add_patch(Rectangle((tx(0.22), ty(0.22)), 0.385 * w, arm_t * h, facecolor=WALL_DARK, edgecolor="none", zorder=5))

    # 4. Suppressed ghost shortcut (+Surp halo + crisp X)
    sx, sy = tx(0.39), ty(0.50)
    mx, my = tx(0.568), ty(0.575)
    ax.add_patch(Circle((mx, my), 0.34 * scale, facecolor=VERMILION, edgecolor="none", alpha=0.15, zorder=5.2))
    ax.add_patch(Circle((mx, my), 0.34 * scale, facecolor="none", edgecolor=VERMILION, lw=1.1, linestyle=":", alpha=0.75, zorder=5.4))
    ax.add_patch(
        FancyArrowPatch(
            (sx + 0.12, sy + 0.04), (tx(0.70), ty(0.635)),
            arrowstyle="-|>,head_length=6.5,head_width=4.0",
            color=VERMILION, linewidth=2.6 * scale, linestyle=(0, (5, 3.5)), alpha=0.92, zorder=6,
        )
    )
    ax.add_patch(Circle((mx, my), 0.175 * scale, facecolor="#FFFFFF", edgecolor=VERMILION, linewidth=2.0 * scale, zorder=6.8))
    xr = 0.082 * scale
    ax.plot([mx - xr, mx + xr], [my - xr, my + xr], color=VERMILION, lw=2.5 * scale, solid_capstyle="round", zorder=7.2)
    ax.plot([mx - xr, mx + xr], [my + xr, my - xr], color=VERMILION, lw=2.5 * scale, solid_capstyle="round", zorder=7.2)

    # 5. Bold backward-stitched detour path
    path_uv = [
        (0.39, 0.50), (0.24, 0.57), (0.13, 0.69), (0.22, 0.84),
        (0.45, 0.90), (0.66, 0.81), (0.76, 0.65), (0.80, 0.50),
    ]
    px = [tx(u) for u, _ in path_uv]
    py = [ty(v) for _, v in path_uv]
    ax.plot(px, py, color=PAPER, lw=6.5 * scale, solid_capstyle="round", solid_joinstyle="round", alpha=0.9, zorder=5.6)
    ax.plot(px, py, color=TEAL, lw=3.8 * scale, solid_capstyle="round", solid_joinstyle="round", zorder=6.2)
    ax.add_patch(
        FancyArrowPatch(
            (px[3], py[3]), (px[4], py[4]),
            arrowstyle="-|>,head_length=7.0,head_width=4.6",
            color=TEAL, linewidth=0.0, zorder=6.5,
        )
    )

    # 6. Start dot & Goal star
    ax.add_patch(Circle((sx, sy), 0.19 * scale, facecolor=BLUE, edgecolor="#FFFFFF", linewidth=2.6 * scale, zorder=8))
    _draw_star(ax, gx, gy, 0.27 * scale, 0.12 * scale, facecolor=AMBER, edgecolor="#FFFFFF", linewidth=1.6 * scale, zorder=8)


def render_card(out_path: Path, width_px: int, height_px: int) -> None:
    dpi = 100
    H = 6.30
    W = H * (width_px / height_px)

    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.set_facecolor(PAPER)

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Avenir Next", "Helvetica Neue", "DejaVu Sans"]

    # Millimeter dot grid
    xs = np.arange(0.35, W - 0.20, 0.35)
    ys = np.arange(0.35, H - 0.20, 0.35)
    gx, gy = np.meshgrid(xs, ys)
    ax.scatter(gx.ravel(), gy.ravel(), s=2.2, color=DOT_COL, alpha=0.75, linewidths=0, zorder=1)

    # Delicate archival left margin line
    ax.plot([0.55, 0.55], [0.0, H], color=MARGIN_COL, linewidth=1.2, alpha=0.85, zorder=1.5)

    # Tilted vermilion collectible lab stamp (NO. 02)
    stamp_cx, stamp_cy = 1.98, 5.42
    stamp_box = FancyBboxPatch(
        (stamp_cx - 1.08, stamp_cy - 0.27), 2.16, 0.54,
        boxstyle="round,pad=0.0,rounding_size=0.06",
        facecolor="none", edgecolor=VERMILION, linewidth=1.8, alpha=0.86, zorder=5,
    )
    rot = transforms.Affine2D().rotate_deg_around(stamp_cx, stamp_cy, 2.2) + ax.transData
    stamp_box.set_transform(rot)
    ax.add_patch(stamp_box)
    ax.text(
        stamp_cx, stamp_cy, "C. CLIFFORD · NO. 02",
        ha="center", va="center", fontsize=10.5, family="Menlo", fontweight="bold",
        color=VERMILION, alpha=0.88, rotation=2.2, zorder=6,
    )

    # Minimal editorial title + 6-word tagline
    ax.text(0.90, 3.62, "BackLoop", ha="left", va="center", fontsize=48, family="Georgia", color=INK, zorder=6)
    ax.text(
        0.92, 2.78,
        "1-step local moves.\nMulti-step mazes.",
        ha="left", va="top", fontsize=18.5, family="Avenir Next", color=INK_SEC, linespacing=1.32, zorder=6,
    )
    ax.text(0.92, 0.62, "coleclifford.github.io/BackLoop", ha="left", va="center", fontsize=10.5, family="Menlo", color=INK_MUTED, zorder=6)

    # Open right-side signature visual
    glyph_x = 4.95 if W < 12.3 else 5.30
    _draw_backloop_glyph(ax, glyph_x, 0.58, 6.55, 5.15, scale=1.12)

    fig.savefig(out_path, dpi=dpi, facecolor=PAPER)
    plt.close(fig)
    print(f"Saved {out_path} ({width_px}x{height_px}, {out_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    render_card(OUT_DIR / "backloop_og_card.png", 1200, 630)
    render_card(OUT_DIR / "backloop_github_preview.png", 1280, 640)


if __name__ == "__main__":
    main()
