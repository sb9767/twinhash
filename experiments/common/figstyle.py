#!/usr/bin/env python3
"""Shared plotting style for this package's figure/table scripts.

Carries over the same Okabe-Ito palette, rcParams, and save()/write_csv() conventions the
original figure tooling used, adapted so every caller passes its own output directory (one
per final figure/table under results/processed/) instead of writing into one shared
directory. Two things are specific to this package:
  - BENCH_COLOR: a fixed benchmark -> color map, shared across every figure, so the same
    benchmark always gets the same color regardless of which figure draws it.
  - grouped_axis(): a grouped x-axis helper ({DB read | web search | wiki RAG} groups,
    benchmarks as bars within each group).

"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Okabe-Ito palette -- fixed color contract, values kept exactly as the original figure
# tooling used them.
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "pink": "#CC79A7",
      "sky": "#56B4E9", "verm": "#D55E00", "gray": "#888888", "yellow": "#F0E442"}

# Fixed benchmark -> color map, shared across every figure. Keys are the canonical
# benchmark name (same convention as the DATASET map in figdata.py). The four "winner"
# benchmarks (airline/retail/hotpotqa/2wiki) must stay visually distinct since some
# figures show them together. The rest (the limitation set, and the guard-ablation
# extension) never appear in the same figure as the winners, so recycling the 8
# Okabe-Ito colors for them is safe.
# Note: "HotpotQA (LATS)" and AgentFlow's "hotpotqa" share the canonical dataset name
# "hotpotqa", so they get the same color here -- a figure that puts both agents side by
# side needs a separate key (e.g. "hotpotqa_lats") to tell them apart.
BENCH_COLOR = {
    "airline": OI["blue"],
    "retail": OI["orange"],
    "hotpotqa": OI["green"],
    "2wiki": OI["pink"],
    "math": OI["sky"],        # reserved for the guard-ablation extension (color fixed even while unused)
    "humaneval": OI["verm"],
    "webshop": OI["yellow"],  # never appears in the same figure as musique, so reuse is safe
    "bamboogle": OI["gray"],
    "musique": OI["yellow"],
    "gameof24": OI["blue"],   # compute class -- never appears alongside the winner group (reuse safe)
    "aime24": OI["orange"],
    "hotpotqa_lats": OI["verm"],  # the separate key for agent-vs-agent contrast bars noted
                                   # above -- verm doesn't collide with the other 5 colors
                                   # (gray/yellow/green/blue/orange) already in that comparison.
    "swebench_lite": OI["yellow"],  # mini-SWE (SWE-bench Lite) -- yellow is shared with musique
                                     # across every figure that uses this map, keeping the "same
                                     # benchmark = same color" contract. Where both appear in one
                                     # figure, musique's bar is near-0% and in a different group
                                     # from SWE, so there is no visual collision in practice.
}

# Canonical benchmark display name -- single source shared by every figure. Keys are the
# same canonical dataset id as BENCH_COLOR. Each figure consults this dict only at display
# time: the raw id (e.g. "hotpotqa") stays as the CSV-column / BENCH_COLOR lookup key
# everywhere, and only the text a reader actually sees (ax.set_xticks(), titles, legends)
# is swapped in with DISPLAY_NAME.get(raw_id, raw_id) -- data logic, color lookups, and CSV
# values are never touched by this. Where a compiler/agent qualifier is needed (e.g.
# "(LATS)", "(AgentFlow)", "(ReAct)"), each figure appends it to this base name itself
# (e.g. f"{DISPLAY_NAME['hotpotqa']} (LATS)") -- the base name stays unified while which
# compiler/agent produced it is kept as a separate qualifier.
DISPLAY_NAME = {
    "airline": "τ-airline",
    "retail": "τ-retail",
    "hotpotqa": "HotpotQA",
    "hotpotqa_lats": "HotpotQA",  # separate color-key for agent-vs-agent contrast bars --
                                   # base display name is the same as "hotpotqa"; which
                                   # agent produced it is a qualifier the caller adds separately.
    "2wiki": "2Wiki",
    "math": "Math",
    "humaneval": "HumanEval",
    "webshop": "WebShop",
    "bamboogle": "bamboogle",     # already canonical
    "musique": "musique",         # already canonical
    "gameof24": "gameof24",       # AgentFlow's own task name, left as-is
    "aime24": "aime24",           # AgentFlow's own task name, left as-is
    "swebench_lite": "SWE-bench Lite",
}

# Reverse map -- lets a consumer that reads display-cased labels back out of a CSV
# (written by display_rows() below) join them back to the raw id (e.g. a cross-file reader
# comparing a "workload"/"cell" column against its own raw id). "hotpotqa_lats" is
# excluded on purpose: it is the only key whose DISPLAY_NAME value ("HotpotQA") collides
# with "hotpotqa" itself (it exists purely as a color-separation alias, never as an actual
# CSV workload/cell value), and including it would let dict-comprehension ordering
# overwrite the mapping with "hotpotqa_lats" -- every real consumer wants "hotpotqa" back,
# so that key is dropped explicitly.
RAW_FROM_DISPLAY = {v: k for k, v in DISPLAY_NAME.items() if k != "hotpotqa_lats"}


def display_rows(rows: list[dict], *columns: str) -> list[dict]:
    """Returns a COPY of rows with only the given column(s) display-cased via
    DISPLAY_NAME.get(v, v) -- a helper for write_csv() call sites. Never mutates the input
    rows: callers pass this function's return value to write_csv(), while continuing to
    use the raw rows themselves for plotting / BENCH_COLOR lookups / further in-memory
    consumption -- only the copy that goes out to a CSV file sees display names.
    DISPLAY_NAME.get() is idempotent (no value it produces is itself a key that maps to
    something else again -- even the one collision, "hotpotqa"/"hotpotqa_lats" ->
    "HotpotQA", is safe from the value side, since a second pass finds "HotpotQA" is not a
    key and passes it through unchanged), so it is safe to apply this again to a row that
    is already display-cased.
    """
    return [{**r, **{c: DISPLAY_NAME.get(r[c], r[c]) for c in columns if c in r}} for r in rows]


# Winner / limitation benchmark sets, as a common filter shared by every figure.
WIN_SET = ["τ-airline", "τ-retail", "HotpotQA (LATS)", "2wiki"]
LIM_SET = ["bamboogle", "musique", "hotpotqa (AgentFlow)", "gameof24", "aime24"]

# Per-system marker shape -- used by a scatter figure that distinguishes three search
# systems; kept here as a single source (same principle as BENCH_COLOR) in case another
# figure needs to tell the same three systems apart by marker. Color still belongs to the
# benchmark (BENCH_COLOR); marker shape identifies the system (compiler / search
# algorithm) -- separating the two channels lets a reader tell apart "same benchmark,
# different system" and "same system, different benchmark" points at once (via a two-part
# legend: color = benchmark, shape = system).
SYSTEM_MARKER = {"LATS": "o", "AB-MCTS": "^", "AFlow": "s"}

# Standard grouped-axis order: {DB read | web search | wiki RAG}
GROUP_ORDER = ["DB read", "web search", "wiki RAG"]

plt.rcParams.update(
    {
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.alpha": 0.3,
        "grid.linewidth": 0.4, "figure.dpi": 200,
    }
)
W = 3.6
W2 = 7.1  # two-column width


def write_csv(out_dir: Path, name: str, rows: list[dict]) -> None:
    # utf-8-sig (BOM): Excel/pandas auto-detect UTF-8 correctly with the BOM present
    # (without it, Excel guesses a locale codepage and mis-renders non-ASCII cells, e.g.
    # "τ-bench" -> mojibake) -- every in-package reader of these CSVs (figdata.py::read_rows,
    # and each figure/table script's own CSV reads) uses encoding="utf-8-sig" to match
    # (utf-8-sig transparently strips a leading BOM if present and behaves exactly like
    # plain utf-8 otherwise, so this is backward-compatible with un-BOM'd files too).
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def save(out_dir: Path, fig, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.4)
    fig.savefig(out_dir / f"{name}.png", bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def grouped_axis(ax, group_defs: list[tuple[str, int]], gap: float = 1.0,
                  sep_color: str = "#cccccc", label_y: float = -0.30) -> np.ndarray:
    """Grouped x-axis helper: groups = compiler/agent framework (or tool class), bars
    within a group = benchmark (the standard grouped axis used across this package).

    group_defs: [(group_label, n_bars), ...]. Draws a light gray vertical separator
    (axvline) between groups, and places each group's label below the axis (ax.annotate,
    axes-fraction y=label_y, centered under that group). Per-bar benchmark tick labels (the
    layer above) are up to the caller: it takes the returned x array and calls
    ax.set_xticks(x, [...]) itself -- this function never sees those label strings.

    Returns: an array of bar x-coordinates (np.ndarray, groups separated by `gap`, sum(n)
    entries total) -- callers use it directly as ax.bar(x, ...) / ax.set_xticks(x, ...).
    """
    x: list[float] = []
    centers: list[tuple[str, float]] = []
    boundaries: list[float] = []
    pos = 0.0
    for label, n in group_defs:
        group_x = [pos + i for i in range(n)]
        x.extend(group_x)
        centers.append((label, sum(group_x) / n))
        pos += n + gap
        boundaries.append(pos - (1 + gap) / 2)
    boundaries = boundaries[:-1]  # no separator after the last group

    trans = ax.get_xaxis_transform()  # x: data coordinates, y: axes-fraction
    for b in boundaries:
        ax.axvline(b, color=sep_color, lw=0.8, zorder=0)
    for label, cx in centers:
        ax.annotate(label, xy=(cx, label_y), xycoords=trans, ha="center", va="top",
                     fontsize=6.6, annotation_clip=False)
    return np.array(x)


def winner_group_defs(labels: list[str], wl_class: dict[str, str]) -> tuple[list[str], list[tuple[str, int]]]:
    """Groups a label list (usually WIN_SET) in GROUP_ORDER ({DB read|web search|wiki RAG}) order.

    Returns: (labels reordered by group, group_defs ready to pass straight into
    grouped_axis()). Shared by every figure that needs the same grouped axis, so they stay
    in sync with each other.
    """
    by_class: dict[str, list[str]] = defaultdict(list)
    for lab in labels:
        by_class[wl_class.get(lab, "?")].append(lab)
    ordered = [lab for cls in GROUP_ORDER for lab in by_class.get(cls, [])]
    group_defs = [(cls, len(by_class[cls])) for cls in GROUP_ORDER if by_class.get(cls)]
    return ordered, group_defs
