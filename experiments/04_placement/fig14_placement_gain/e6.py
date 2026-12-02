#!/usr/bin/env python3
"""Fig. 14 base panels (placement gain): the 2 "winner" workloads (tau-bench, HotpotQA
(LATS)). The wide-figure motivation grid (M1) has a 3rd panel (+AgentFlow), but AgentFlow
is a mixed pool that also includes limitation-set benchmarks, so it is left out of this
winners-only view.

"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED  # noqa: E402
from common.figdata import load_pools  # noqa: E402
from common.figstyle import OI, W2, save, write_csv  # noqa: E402
from common.placement_sim import simulate, unique_footprint  # noqa: E402

OUT_DIR = PROCESSED / "fig14_placement_gain"

PANELS = ["τ-bench", "HotpotQA (LATS)"]


def build(fig5b_pools: dict) -> list[dict]:
    all_rows = []
    fig, axes = plt.subplots(1, len(PANELS), figsize=(W2 * 0.55, 1.9), sharey=True)
    for ax, label in zip(axes, PANELS):
        events = fig5b_pools[label]
        fp = unique_footprint(events)
        xs, ident, opt = [], [], []
        for frac in (0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0):
            cap = max(int(fp * frac), 4096)
            a = simulate(events, [("DRAM", cap)])
            b = simulate(events, [("DRAM", cap), ("CXL", cap * 5), ("NVMe", float("inf"))])
            xs.append(frac * 100)
            ident.append(100 * a["resident_hits"] / max(a["reads"], 1))
            opt.append(100 * b["resident_hits"] / max(b["reads"], 1))
            all_rows.append({"workload": label, "dram_capacity_pct": frac * 100,
                             "identity_only_hit_pct": round(ident[-1], 2),
                             "identity_plus_placement_hit_pct": round(opt[-1], 2)})
        ax.plot(xs, opt, color=OI["blue"], marker="o", ms=3, lw=1.5, label="identity+placement")
        ax.plot(xs, ident, color=OI["orange"], marker="s", ms=3, lw=1.5, ls="--", label="identity only")
        ax.fill_between(xs, ident, opt, color=OI["blue"], alpha=0.12)
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_title(f"{label} (fp {fp / 1024:.0f}KB)", fontsize=7.5)
        ax.set_xlabel("hot-tier cap. (% of fp)", fontsize=7)
    axes[0].set_ylabel("Reuse preserved\n(% of reads)")
    axes[0].set_ylim(0, 90)
    axes[0].legend(frameon=False, fontsize=6.5, loc="lower left")
    fig.suptitle("Placement rescues reuse under CAG/prefix/KV pressure (winners)", fontsize=9, y=1.02)
    fig.text(0.01, -0.14,
              "Winners subset of the motivation grid (M1): shown = the 2 measured winner "
              "workloads (τ-bench, HotpotQA LATS), not every M1 compiler x workload cell.",
              fontsize=4.5, color=OI["gray"], ha="left", wrap=True)
    write_csv(OUT_DIR, "e6_placement_gain", all_rows)
    save(OUT_DIR, fig, "e6_placement_gain")
    return all_rows


if __name__ == "__main__":
    build(load_pools()["fig5b_pools"])
