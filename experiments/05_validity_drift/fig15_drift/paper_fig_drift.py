#!/usr/bin/env python3
"""Sec. VI-E figure (Fig. 15): hits and stale hits per tool type under state changes (HPCA'27 #1288).

One column, same canvas, frame, fonts and colors as Fig. 4 / Fig. 13 (3600x1200 px at 300 ppi, Calibri
Bold 21.5 pt at the 12-in canvas width; black and blue #1A76BA as in the other bar charts; crimson #D81A5D =
Fig. 6 "Poisoned"). PNG and PDF are written at 300 ppi (3600x1200 px), like the other paper figures.

Each cell is one tool type. Two stacked bars per cell, both as a share of the cell's reads:
  left  = the key that does not track the change: valid hits (black) + stale hits (crimson),
  right = per-resource state epochs (Sec. IV-B): hits, all valid (blue; zero stale in every setting).
Stale = a served hit whose bytes differ from a fresh execution at that moment.

Data (all replays of recorded agent calls; nothing re-measured on GPU):
  - tau-bench "Other sessions": scenario S1 (sessions in sequence on one shared database), session set 2pt,
    seeds 0-4, airline + retail pooled per tool; untracked = the per-agent key P1, epochs =
    ST-full[record]. Per-tool split by drift_pertool_tau.py -> tau_pertool.csv (totals match
    sec6e_validity/tau_db/st_summary.csv). Tools with >= 500 reads are shown.
  - SQL "External writer": DBBench dbo + std, 8 sessions, external writes at p_ext = 0.5 (highest rate),
    5 seeds, record granularity; untracked = internal writes only, epochs = full. Point reads (key
    equality) vs predicate reads (filters, aggregates) from sec6e_validity/sql_dbbench/grid_raw.csv.
  - SWE "File edits" (SWE-bench Lite): an out-of-band writer edits a line a later read shows, before 10% of commands
    (mode dup, highest rate), seeds 1-3; untracked = the agent's own commands only (ST-int-fine), epochs =
    ST-full, file granularity. All cacheable reuse is grep-based search (drift_pertool_swe.py ->
    swe_pertool.csv; totals match sec6e_validity/swe_files/headline.csv).

Writes a draw-ready CSV in figure order for redrawing by hand. The final paper figure image
itself is tracked under figs/ (done; this script's own PDF/PNG render is a disposable preview,
written under TEMP, never over the tracked figure).

Usage: ${PYTHON:-python} experiments/05_validity_drift/fig15_drift/paper_fig_drift.py
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # experiments/
from common.paths import PROCESSED, TEMP  # noqa: E402

PROC = PROCESSED / "fig15_drift"
TAU = PROC / "tau_pertool.csv"
SWE = PROC / "swe_pertool.csv"
SQL = PROCESSED / "sec6e_validity" / "sql_dbbench" / "grid_raw.csv"
FIG_OUT = TEMP / "fig15_drift_preview" / "fig_drift"
RES_DIR = TEMP / "fig15_drift_preview"
DPI = 300
W_PX, H_PX = 3600, 1200

CALIBRI_BOLD = Path.home() / ".local/share/fonts/calibri/Calibri Bold.ttf"
BOLD = fm.FontProperties(fname=str(CALIBRI_BOLD if CALIBRI_BOLD.exists() else HERE.parents[1] / "06_oit_scaling" / "fig09_oit_entries" / "fonts" / "Carlito-Bold.ttf"))
plt.rcParams["pdf.fonttype"] = 42

BLACK, BLUE, CRIMSON, GRID, SEP = "#000000", "#1A76BA", "#D81A5D", "#808080", "#808080"
X0, X1, TOP, BOTTOM = 329.5, 3567.0, 62.0, 845.0
FRAME_BOTTOM = 1199.0
CELL_Y, GROUP_Y, CHANGE_Y = 925.0, 1035.0, 1140.0
YLABEL_X = 56.5
TICK_RIGHT = 294.0
FS_TEXT, FS_VALUE = 21.5, 20.3
LW_PX = 7
MIN_READS = 500

# tau cells: label -> tools pooled over both domains
TAU_CELLS = (("order", ("get_order_details",)),
             ("user", ("get_user_details",)),
             ("booking", ("get_reservation_details",)),
             ("product", ("get_product_details",)),
             ("flight", ("search_direct_flight", "search_onestop_flight")),
             ("user ID", ("find_user_id_by_name_zip", "find_user_id_by_email")))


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


def half_up(v: float) -> str:
    return str(Decimal(str(v)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def cell(group, change, label, reads, u_served, u_stale, e_served, e_stale, setting):
    assert e_stale == 0, (label, e_stale)
    return dict(group=group, change=change, workload=label, reads=reads,
                untracked_hit=100 * u_served / reads, untracked_stale=100 * u_stale / reads,
                untracked_stale_of_hits=100 * u_stale / u_served if u_served else 0.0,
                epochs_hit=100 * e_served / reads, epochs_stale=0.0, setting=setting)


def load_cells():
    cells = []
    with open(TAU) as fh:
        tau = list(csv.DictReader(fh))
    for label, tools in TAU_CELLS:
        rs = [r for r in tau if r["tool"] in tools]
        n = sum(int(r["reads"]) for r in rs)
        assert n >= MIN_READS, (label, n)
        cells.append(cell("τ-bench", "Other sessions", label, n, sum(int(r["p1_served"]) for r in rs),
                          sum(int(r["p1_stale"]) for r in rs), sum(int(r["full_served"]) for r in rs),
                          sum(int(r["full_stale"]) for r in rs),
                          "S1 shared DB, 2pt, seeds 0-4, airline+retail; untracked = P1, epochs = ST-full[record]; tools: "
                          + "+".join(tools)))
    acc = defaultdict(float)
    with open(SQL) as fh:
        for r in csv.DictReader(fh):
            if r["K"] == "8" and r["p_ext"] == "0.5" and r["granularity"] == "record" and r["policy"] in ("internal", "full"):
                for shape in ("point", "predicate"):
                    for m in ("reads", "served", "stale"):
                        acc[(r["policy"], shape, m)] += float(r[f"{m}|{shape}"])
    for shape, label in (("point", "point"), ("predicate", "predicate")):
        reads = acc[("full", shape, "reads")]
        assert reads == acc[("internal", shape, "reads")]
        cells.append(cell("SQL", "External writer", label, int(reads), acc[("internal", shape, "served")],
                          acc[("internal", shape, "stale")], acc[("full", shape, "served")],
                          acc[("full", shape, "stale")],
                          f"DBBench dbo+std, K=8, p_ext=0.5, 5 seeds, record; untracked = internal, epochs = full; {shape} reads"))
    with open(SWE) as fh:
        swe = {r["cls"]: r for r in csv.DictReader(fh)}
    s = swe["search"]
    cells.append(cell("SWE", "File edits", "grep", int(s["reads"]), int(s["int_served"]), int(s["int_stale"]),
                      int(s["full_served"]), int(s["full_stale"]),
                      "dup edits before 10% of commands, seeds 1-3, file; untracked = ST-int-fine, epochs = ST-full; "
                      "grep-based reads (all cacheable reuse)"))
    return cells


def write_draw_csv(cells):
    PROC.mkdir(parents=True, exist_ok=True)
    path = PROC / "fig_drift_draw.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["order", "group", "change", "workload", "reads", "untracked_valid_hit_pct", "untracked_stale_hit_pct",
                    "untracked_hit_pct", "untracked_stale_share_of_hits_pct", "epochs_hit_pct", "epochs_stale_pct",
                    "label_untracked_hit", "label_epochs_hit", "setting"])
        for k, c in enumerate(cells, 1):
            w.writerow([k, c["group"], c["change"], c["workload"], c["reads"],
                        f"{c['untracked_hit'] - c['untracked_stale']:.2f}", f"{c['untracked_stale']:.2f}",
                        f"{c['untracked_hit']:.2f}", f"{c['untracked_stale_of_hits']:.2f}", f"{c['epochs_hit']:.2f}",
                        "0.00", half_up(c["untracked_hit"]), half_up(c["epochs_hit"]), c["setting"]])
    return path


def render(cells):
    fig = plt.figure(figsize=(W_PX / DPI, H_PX / DPI), dpi=DPI)
    ax = fig.add_axes([fx(X0), fy(BOTTOM), fx(X1) - fx(X0), fy(TOP) - fy(BOTTOM)])
    n = len(cells)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(0, 100)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.patch.set_alpha(0)
    lw = px_pt(LW_PX)
    for sp in ax.spines.values():
        sp.set_color(BLACK)
        sp.set_linewidth(lw)
    for v in (25, 50, 75):
        ax.axhline(v, color=GRID, lw=lw * 0.6, dashes=(3.0, 2.6), zorder=1)
    spans, i = [], 0
    while i < n:
        j = i
        while j < n and cells[j]["group"] == cells[i]["group"]:
            j += 1
        spans.append((cells[i]["group"], cells[i]["change"], i, j - 1))
        i = j
    for _, _, lo, _ in spans[1:]:
        ax.axvline(lo - 0.5, color=SEP, lw=lw, zorder=1.5)
    bw, off = 0.36, 0.205
    edge = dict(edgecolor=BLACK, lw=px_pt(3), zorder=3)
    for k, c in enumerate(cells):
        valid = c["untracked_hit"] - c["untracked_stale"]
        ax.bar(k - off, valid, bw, color=BLACK, **edge)
        if c["untracked_stale"] > 0:
            ax.bar(k - off, c["untracked_stale"], bw, bottom=valid, color=CRIMSON, **edge)
        ax.bar(k + off, c["epochs_hit"], bw, color=BLUE, **edge)
        for dx, val in ((-off, c["untracked_hit"]), (off, c["epochs_hit"])):
            ax.text(k + dx, val + 2.0, half_up(val), ha="center", va="bottom", fontproperties=F(FS_VALUE),
                    color=BLACK, zorder=6)
    for x in (X0, X1):
        fig.add_artist(Line2D([fx(x), fx(x)], [fy(BOTTOM), fy(FRAME_BOTTOM)], transform=fig.transFigure,
                              color=BLACK, lw=lw, solid_capstyle="butt"))
    cw = (X1 - X0) / n
    for k, c in enumerate(cells):
        fig.text(fx(X0 + (k + 0.5) * cw), fy(CELL_Y), c["workload"], ha="center", va="center",
                 fontproperties=F(FS_TEXT))
    for g, change, lo, hi in spans:
        xc = fx(X0 + ((lo + hi) / 2 + 0.5) * cw)
        fig.text(xc, fy(GROUP_Y), g, ha="center", va="center", fontproperties=F(FS_TEXT))
        fig.text(xc, fy(CHANGE_Y), change, ha="center", va="center", fontproperties=F(FS_TEXT))
    for v in (0, 25, 50, 75, 100):
        y = BOTTOM - (BOTTOM - TOP) * v / 100
        fig.text(fx(TICK_RIGHT), fy(y), str(v), ha="right", va="center", fontproperties=F(FS_TEXT))
    fig.text(fx(YLABEL_X), fy((TOP + BOTTOM) / 2), "Hits (% of reads)", rotation=90, ha="center", va="center",
             fontproperties=F(FS_TEXT))
    # legend: three rows, boxed, over the SQL and SWE cells (their bars stay below 40%)
    first_sql = next(k for k, c in enumerate(cells) if c["group"] == "SQL")
    lx0 = X0 + first_sql * cw + 25.0
    lx1 = X1 - 25.0
    ly0, row_h = 92.0, 92.0
    ly1 = ly0 + 3 * row_h + 34.0
    fig.add_artist(Rectangle((fx(lx0), fy(ly1)), fx(lx1) - fx(lx0), fy(ly0) - fy(ly1), transform=fig.transFigure,
                             facecolor="white", edgecolor=BLACK, lw=lw * 0.6, zorder=5))
    entries = ((CRIMSON, "Stale hit, no tracking"), (BLACK, "Valid hit, no tracking"),
               (BLUE, "Hit, per-resource epochs"))
    for r, (color, text) in enumerate(entries):
        cy = ly0 + 17.0 + row_h * (r + 0.5)
        fig.add_artist(Rectangle((fx(lx0 + 30), fy(cy + 30)), fx(60) - fx(0), fy(cy - 30) - fy(cy + 30),
                                 transform=fig.transFigure, facecolor=color, edgecolor=BLACK, lw=px_pt(3),
                                 zorder=6))
        fig.text(fx(lx0 + 110), fy(cy), text, ha="left", va="center", fontproperties=F(FS_TEXT), zorder=7)
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG_OUT}.{ext}", dpi=DPI)
        fig.savefig(RES_DIR / f"fig_drift.{ext}", dpi=DPI)
    plt.close(fig)
    from PIL import Image   # same format as the other paper figures: opaque RGB, 300 ppi
    for png in (Path(f"{FIG_OUT}.png"), RES_DIR / "fig_drift.png"):
        Image.open(png).convert("RGB").save(png, dpi=(DPI, DPI))


if __name__ == "__main__":
    cells = load_cells()
    print(write_draw_csv(cells))
    for c in cells:
        print(f"{c['group']:10s} {c['workload']:12s} reads {c['reads']:6d}  untracked hit {c['untracked_hit']:5.1f}% "
              f"(stale {c['untracked_stale']:5.1f}% of reads = {c['untracked_stale_of_hits']:5.1f}% of hits)  "
              f"epochs hit {c['epochs_hit']:5.1f}%")
    render(cells)
    print(f"{FIG_OUT}.pdf")
