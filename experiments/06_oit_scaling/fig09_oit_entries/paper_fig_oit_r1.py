#!/usr/bin/env python3
"""Fig. 9 (OIT working set), drawn in the frame of the paper's own Fig. 4 bar-chart layout.

Fig. 4 (tool_llm_counts.png) is 3600x1200 px at 300 ppi, the same size as Figs. 3 and 5;
this figure copies its frame, fonts and bar layout (positions measured on that PNG) so that
all one-column bar charts match in the paper. Values: per-task peak and shared pool from
results/processed/fig09_oit_entries/oit_working_set.csv. Cells without an exact per-task
count (whole-run counts) are drawn as plain bars: they are upper bounds, so the figure's
point (far below the 64K bound) only gets stronger; the caption says so in one clause.

Also writes a draw-ready CSV in figure order for redrawing by hand.

Run: ${PYTHON:-python}
experiments/06_oit_scaling/fig09_oit_entries/paper_fig_oit_r1.py
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED  # noqa: E402

SRC = PROCESSED / "fig09_oit_entries" / "oit_working_set.csv"
OUT_DIR = PROCESSED / "fig09_oit_entries"
DPI = 300
W_PX, H_PX = 3600, 1200

CALIBRI_BOLD = Path.home() / ".local/share/fonts/calibri/Calibri Bold.ttf"
BOLD = fm.FontProperties(fname=str(CALIBRI_BOLD if CALIBRI_BOLD.exists() else HERE / "fonts" / "Carlito-Bold.ttf"))
plt.rcParams["pdf.fonttype"] = 42

BLACK, BLUE, GRID, SEP, RED = "#000000", "#1A76BA", "#808080", "#808080", "#C0392B"
GROUP_LABEL = {"tau-bench": "τ-bench"}
# Fig. 4 geometry (px): plot frame, label rows, font sizes (pt at the 12-in canvas width)
X0, X1, TOP, BOTTOM = 329.5, 3567.0, 23.0, 547.0
FRAME_BOTTOM = 1199.0
LABEL_CY, GROUP_BASE = 800.0, 1165.0
YLABEL_X, YLABEL_CY = 56.5, 343.5
TICK_RIGHT = 294.0
FS_TEXT, FS_VALUE = 21.5, 20.3
LW_PX = 7


def F(size):
    p = BOLD.copy()
    p.set_size(size)
    return p


def px_pt(px):
    return px / DPI * 72


def fx(x):
    return x / W_PX


def fy(y):
    return 1.0 - y / H_PX


def load_rows():
    with open(SRC) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 18
    for r in rows:
        r["peak"] = int(float(r["live_peak_per_task"]))
        r["shared"] = int(float(r["shared_identities"]))
    return rows


def write_draw_csv(rows):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "fig9_oit_draw.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["order", "framework", "workload", "per_task_peak", "shared_pool",
                    "per_task_peak_is_upper_bound", "note"])
        for i, r in enumerate(rows, 1):
            bound = r["per_task_peak_kind"] == "upper_bound"
            w.writerow([i, GROUP_LABEL.get(r["group"], r["group"]), r["workload"], r["peak"], r["shared"],
                        "yes" if bound else "no",
                        "whole-run count (no exact per-task count); true per-task peak is lower" if bound else ""])
    return path


def render(rows):
    fig = plt.figure(figsize=(W_PX / DPI, H_PX / DPI), dpi=DPI)
    ax = fig.add_axes([fx(X0), fy(BOTTOM), fx(X1) - fx(X0), fy(TOP) - fy(BOTTOM)])
    n = len(rows)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_yscale("log")
    ax.set_ylim(1, 1e5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.minorticks_off()
    ax.patch.set_alpha(0)
    lw = px_pt(LW_PX)
    for sp in ax.spines.values():
        sp.set_color(BLACK)
        sp.set_linewidth(lw)
    for v in (10, 100, 1000, 10000):
        ax.axhline(v, color=GRID, lw=lw * 0.6, dashes=(3.0, 2.6), zorder=1)
    # framework separators inside the plot, as in Fig. 4
    spans, i = [], 0
    while i < n:
        j = i
        while j < n and rows[j]["group"] == rows[i]["group"]:
            j += 1
        spans.append((rows[i]["group"], i, j - 1))
        i = j
    for _, lo, _ in spans[1:]:
        ax.axvline(lo - 0.5, color=SEP, lw=lw, zorder=1.5)
    # bars: two per cell filling the cell, black = per-task peak, blue = shared pool
    bw = 0.485
    for k, r in enumerate(rows):
        for xc, val, color in ((k - bw / 2, r["peak"], BLACK), (k + bw / 2, r["shared"], BLUE)):
            if val > 0:
                ax.bar(xc, val, bw, bottom=1, color=color, edgecolor=BLACK, lw=px_pt(3), zorder=3)
            label = f"{val}"
            y_lab = max(val, 1) * 1.35
            ax.text(xc, y_lab, label, rotation=90, ha="center", va="bottom", fontproperties=F(FS_VALUE),
                    color=BLACK, zorder=6)
    # default bound
    ax.axhline(65536, color=RED, lw=lw * 0.8, dashes=(4.0, 2.4), zorder=2)
    # label in the free band above the AB-MCTS bars, right of the legend
    ax.text(14.45, 65536 * 0.62, "64K bound", ha="right", va="top", fontproperties=F(FS_TEXT), color=RED, zorder=6)
    # frame continues down through the label block
    for x in (X0, X1):
        fig.add_artist(Line2D([fx(x), fx(x)], [fy(BOTTOM), fy(FRAME_BOTTOM)], transform=fig.transFigure,
                              color=BLACK, lw=lw, solid_capstyle="butt"))
    cw = (X1 - X0) / n
    for k, r in enumerate(rows):
        fig.text(fx(X0 + (k + 0.5) * cw), fy(LABEL_CY), r["workload"], rotation=90, ha="center", va="center",
                 fontproperties=F(FS_TEXT))
    nudge = {"SWE": 0.1}
    for g, lo, hi in spans:
        fig.text(fx(X0 + ((lo + hi) / 2 + 0.5 + nudge.get(g, 0.0)) * cw), fy(GROUP_BASE), GROUP_LABEL.get(g, g),
                 ha="center", va="baseline", fontproperties=F(FS_TEXT))
    # y axis: ticks and title
    # the top border is 100K; its label would be cut at the canvas edge, so ticks stop at 10K
    for v, s in ((1, "1"), (10, "10"), (100, "100"), (1000, "1K"), (10000, "10K")):
        y = BOTTOM - (BOTTOM - TOP) * math.log10(v) / 5
        fig.text(fx(TICK_RIGHT), fy(y), s, ha="right", va="center", fontproperties=F(FS_TEXT))
    fig.text(fx(YLABEL_X), fy(YLABEL_CY), "OIT entries", rotation=90, ha="center", va="center",
             fontproperties=F(FS_TEXT))
    # legend in one row, boxed, top centre-left as in Fig. 4
    lx0, ly0, lx1, ly1 = 995.0, 74.0, 2471.0, 213.0
    fig.add_artist(Rectangle((fx(lx0), fy(ly1)), fx(lx1) - fx(lx0), fy(ly0) - fy(ly1), transform=fig.transFigure,
                             facecolor="white", edgecolor=BLACK, lw=lw * 0.6, zorder=5))
    cy = (ly0 + ly1) / 2
    for x_sq, color, text in ((1030, BLACK, "Per-task peak"), (1650, BLUE, "Shared across tasks")):
        fig.add_artist(Rectangle((fx(x_sq), fy(cy + 32)), fx(64) - fx(0), fy(cy - 32) - fy(cy + 32),
                                 transform=fig.transFigure, facecolor=color, edgecolor=BLACK, lw=px_pt(3),
                                 zorder=6))
        fig.text(fx(x_sq + 90), fy(cy), text, ha="left", va="center", fontproperties=F(FS_TEXT), zorder=7)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig_oit_working_set.{ext}", dpi=DPI)
    plt.close(fig)
    from PIL import Image   # same format as the paper's own 300ppi figures: opaque RGB, 300 ppi
    png = OUT_DIR / "fig_oit_working_set.png"
    Image.open(png).convert("RGB").save(png, dpi=(DPI, DPI))


if __name__ == "__main__":
    rows = load_rows()
    print(write_draw_csv(rows))
    render(rows)
    print(OUT_DIR / "fig_oit_working_set.pdf")
