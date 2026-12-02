#!/usr/bin/env python3
"""E5 -- TTFT speedup by model size (older modeling pipeline).

Computation, data sources, and numbers are untouched from the original: two CSVs (their
schemas differ, so the original keeps them separate too): e5_model_scaling_modeled (dense/MoE
modeling curve) and e5_model_scaling_measured (measured TTFT anchors).

NOTE (read before using this file's numbers for Fig. 11): this pipeline's own
speedup_end_to_end_est for 70B/405B (11.66x / 42.82x) is NOT what the final paper's Fig. 11
draws for 70B/405B (7.32x / 13.3x). The drawn values come from a different, simpler model
(5.61 * (N/32)**0.34, anchored on the measured 32B point) computed by fit_e5.py in this same
directory. This script and its two output CSVs are kept only as a secondary/historical
record of the older modeling approach -- see results/processed/fig11_ttft_speedup/fig11_points.csv
for what Fig. 11 actually draws, and fit_e5.py for the formula that produces its 70B/405B rows.

"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # experiments/
from common.figdata import read_rows  # noqa: E402
from common.figstyle import OI, W, save, write_csv  # noqa: E402
from common.paths import PROCESSED, RAW  # noqa: E402

OUT_DIR = PROCESSED / "fig11_ttft_speedup"


def build() -> tuple[list[dict], list[dict]]:
    anchors = read_rows(RAW / "fig6_anchors" / "anchors.csv")
    L = 6400
    # 8B anchor (B2): retrieve 37.6GB/s, KV 0.8789GB, cold 243.6ms
    kv_8b, cold_8b = 0.8789e9, 0.2436
    eff_flops = 2 * 8.2e9 * L / cold_8b
    bw_dram = 37.6e9

    dense = [("1.7B", 1.7e9, 28), ("4B", 4e9, 36), ("8B", 8.2e9, 36), ("14B", 14.8e9, 40),
             ("27B", 27e9, 62), ("32B", 32.8e9, 64), ("70B", 70e9, 80), ("405B", 405e9, 126)]
    # KV/layer is assumed constant across this family: all of them are GQA kv_heads=8 x
    # head_dim=128 (Qwen3 1.7B-32B, Llama-3 70B/405B share this KV configuration).
    # Validated against the anchors: 8B 0.8789GB/36 layers -> 14B prediction 0.9766GB matches
    # the measured anchor.
    kv_per_layer = kv_8b / 36
    # Gap between the measured and modeled series: "modeled" is a transfer-only upper bound
    # (assumes zero scheduling/single-decode-token/LMCache-retrieve overhead). The anchors
    # show 8B at 10.42/3.19 = 3.27x and 14B at 16.93/4.7 = 3.60x -- their average (3.4x)
    # calibrates the end-to-end estimate curve below.
    OVERHEAD = (10.42 / 3.19 + 16.93 / 4.7) / 2
    rows = []
    for name, params, layers in dense:
        rec = 2 * params * L / eff_flops
        kv = kv_per_layer * layers
        s = rec / (kv / bw_dram)
        rows.append({"model": name, "type": "dense-modeled", "params_b": params / 1e9,
                     "speedup_dram_transfer_bound": round(s, 2),
                     "speedup_end_to_end_est": round(s / OVERHEAD, 2),
                     "validated": params <= 14.8e9,
                     "kv_assumption": "GQA 8kv x 128hd, const/layer"})
    # MoE modeling: prefill FLOPs proportional to active params, KV proportional to layers
    for name, active, layers in [("30B-A3B", 3.3e9, 48), ("35B-A3B", 3.5e9, 48)]:
        rec = 2 * active * L / eff_flops
        kv = kv_per_layer * layers
        s = rec / (kv / bw_dram)
        rows.append({"model": name, "type": "moe-modeled", "params_b": 30 if "30B" in name else 35,
                     "speedup_dram_transfer_bound": round(s, 2),
                     "speedup_end_to_end_est": round(s / OVERHEAD, 2),
                     "validated": False,
                     "kv_assumption": "GQA 8kv x 128hd, const/layer"})
    # Measured anchors (end-to-end TTFT speedup -- includes overhead, so lower than the
    # transfer-only bound)
    meas = []
    size_map = {"Qwen2.5-0.5B-Instruct": 0.5, "Qwen3-8B": 8.2, "Qwen3-14B": 14.8}
    for r in anchors:
        meas.append({"model": r["model"], "type": "measured-ttft", "params_b": size_map.get(r["model"], 0),
                     "ttft_speedup": float(r["ttft_speedup"]),
                     "energy_cold_j": float(r["energy_cold_j"]), "energy_hit_j": float(r["energy_hit_j"])})
    # energy_cold_j/energy_hit_j: "n/a" -- this row is the B2 CPU-DRAM-tier anchor
    # (b2_tier_latency/b2_cpu_tier.csv), which only records TTFT latency
    # (cold_ttft_ms_median/tier_hit_ttft_ms_median/speedup), no energy columns at all (checked
    # the source CSV header directly) -- unlike fig6_anchors.csv's other rows, which come from
    # a GPU energy monitor run.
    meas.append({"model": "Qwen3-8B", "type": "measured-ttft", "params_b": 8.2,
                 "ttft_speedup": 3.19, "energy_cold_j": "n/a", "energy_hit_j": "n/a"})  # B2
    write_csv(OUT_DIR, "e5_model_scaling_modeled", rows)
    write_csv(OUT_DIR, "e5_model_scaling_measured", meas)

    fig, ax = plt.subplots(figsize=(W, 2.2))
    dsub = [r for r in rows if r["type"] == "dense-modeled"]
    dx = [r["params_b"] for r in dsub]
    dy = [r["speedup_dram_transfer_bound"] for r in dsub]
    # validated range (<=14B, solid) vs extrapolated range (>14B, dashed -- no anchors past
    # the 14B host limit)
    vcut = sum(1 for r in dsub if r["validated"])
    ax.plot(dx[:vcut], dy[:vcut], color=OI["blue"], marker="o", ms=3.5, lw=1.5,
            label="transfer-only bound (modeled)")
    ax.plot(dx[vcut - 1:], dy[vcut - 1:], color=OI["blue"], marker="o", ms=3.5, lw=1.2,
            ls=":", alpha=0.8)
    ey = [r["speedup_end_to_end_est"] for r in dsub]
    ax.plot(dx, ey, color=OI["sky"], lw=1.2, ls="--",
            label=f"end-to-end est. (/{OVERHEAD:.1f}, anchor-calibrated)")
    msub = [r for r in rows if r["type"] == "moe-modeled"]
    ax.scatter([r["params_b"] for r in msub], [r["speedup_dram_transfer_bound"] for r in msub],
               color=OI["pink"], marker="D", s=22, label="MoE A3B (modeled)", zorder=5)
    mm = [r for r in meas if r["params_b"] > 0]
    ax.scatter([r["params_b"] for r in mm], [r["ttft_speedup"] for r in mm],
               facecolor="none", edgecolor=OI["verm"], marker="o", s=38, lw=1.3,
               label="measured end-to-end TTFT", zorder=6)
    ax.axhline(1.0, color=OI["gray"], lw=0.8, ls="--")
    ax.text(70, 1.35, "extrapolated\n(no anchors >14B)", fontsize=5.5, color=OI["gray"], ha="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([0.5, 1.7, 4, 8, 14, 32, 70, 405],
                  ["0.5", "1.7", "4", "8", "14", "32", "70", "405"])
    ax.set_xlabel("Model size (B params; MoE = total)")
    ax.set_ylabel("DRAM-tier fetch speedup\nover recompute (x, log)")
    ax.legend(frameon=False, fontsize=5.6, loc="upper left")
    ax.set_title("Fetch win grows with dense size; MoE narrows it (bound + est.)", fontsize=8.3)
    save(OUT_DIR, fig, "e5_model_scaling")
    return rows, meas


if __name__ == "__main__":
    build()
