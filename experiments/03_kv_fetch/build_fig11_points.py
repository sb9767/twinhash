#!/usr/bin/env python3
"""Builds fig11_points.csv: one row per point drawn in Fig. 11 (TTFT speedup from
retrieving an evicted KV-prefix vs. recomputing it, across the Qwen model-size sweep).

The drawn speedup values themselves are fixed by the published figure (figs/fig11_ttft_speedup.png
and the paper text, Sec. VI-A/main.tex) -- this script does not derive them, it assembles them
with an honest `source` per point:
  - 0.5B, 8B, 14B: this server's own raw records (results/raw/fig6_anchors/anchors.csv,
    results/raw/b2_tier_latency/b2_cpu_tier.csv) are checked against the drawn value.
  - 1.7B, 4B, 27B, 32B, 30B-A3B, 35B-A3B: measured on a separate run; raw records for these
    are not in this repository (this script does not pretend otherwise).
  - 70B, 405B: modeled -- computed here via fit_e5.py's power law, anchored on the measured
    32B point.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_e5 import modeled_speedup  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # experiments/
from common.paths import PROCESSED, RAW  # noqa: E402

OUT_DIR = PROCESSED / "fig11_ttft_speedup"

NOT_IN_REPO = "measured on a separate run, raw records not in this repository"

# (model, params_b, kind, method, drawn_speedup) -- drawn_speedup is the figure's own value,
# not recomputed here except where `source` says a raw file was checked (see verify_anchors()).
POINTS = [
    ("0.5B", 0.5, "dense", "measured", 1.39),
    ("1.7B", 1.7, "dense", "measured", 1.38),
    ("4B", 4, "dense", "measured", 2.24),
    ("8B", 8, "dense", "measured", 3.19),
    ("14B", 14, "dense", "measured", 4.7),
    ("27B", 27, "dense", "measured", 5.3),
    ("32B", 32, "dense", "measured", 5.61),
    ("70B", 70, "dense", "modeled", 7.32),
    ("405B", 405, "dense", "modeled", 13.3),
    ("30B-A3B", 30, "moe", "measured", 1.51),
    ("35B-A3B", 35, "moe", "measured", 1.77),
]


def verify_anchors() -> dict[str, str]:
    """Checks 0.5B/8B/14B against this server's own raw files and returns their `source`
    strings. Raises if a value does not reproduce (this script does not force a match)."""
    anchors = {r["model"]: r for r in csv.DictReader((RAW / "fig6_anchors" / "anchors.csv").open(encoding="utf-8-sig"))}

    a_05 = anchors["Qwen2.5-0.5B-Instruct"]
    assert float(a_05["ttft_speedup"]) == 1.39, a_05
    src_05 = "results/raw/fig6_anchors/anchors.csv (model=Qwen2.5-0.5B-Instruct, ttft_speedup column)"

    a_14 = anchors["Qwen3-14B"]
    assert float(a_14["ttft_speedup"]) == 4.7, a_14
    src_14 = "results/raw/fig6_anchors/anchors.csv (model=Qwen3-14B, ttft_speedup column)"

    # The 8B anchor is not in anchors.csv -- it is the B2 CPU-DRAM-tier measurement at the
    # same ~6.4K-token prompt size (b2_tier_latency/b2_cpu_tier.csv's phase=cpu,
    # prompt_tokens=6445 row; cold_ttft_ms_median=243.6 matches e5.py's hardcoded 8B anchor
    # comment "cold 243.6ms" exactly, confirming this is the same measurement).
    b2_rows = list(csv.DictReader((RAW / "b2_tier_latency" / "b2_cpu_tier.csv").open(encoding="utf-8-sig")))
    row_8b = next(r for r in b2_rows if r["prompt_tokens"] == "6445")
    assert float(row_8b["speedup"]) == 3.19, row_8b
    assert float(row_8b["cold_ttft_ms_median"]) == 243.6, row_8b
    src_8b = "results/raw/b2_tier_latency/b2_cpu_tier.csv (phase=cpu, prompt_tokens=6445, speedup column)"

    return {"0.5B": src_05, "8B": src_8b, "14B": src_14}


def build() -> list[dict]:
    anchor_sources = verify_anchors()
    rows = []
    for model, params_b, kind, method, drawn in POINTS:
        if model in anchor_sources:
            source = anchor_sources[model]
        elif method == "modeled":
            computed = modeled_speedup(params_b)
            assert round(computed, 2) == drawn, (model, computed, drawn)
            source = "computed by experiments/03_kv_fetch/fit_e5.py: 5.61*(N/32)**0.34"
        else:
            source = NOT_IN_REPO
        rows.append({
            "model": model, "params_b": params_b, "kind": kind,
            "method": method, "drawn_speedup": drawn, "source": source,
        })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "fig11_points.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "params_b", "kind", "method", "drawn_speedup", "source"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out_csv}")
    for row in rows:
        print(f"  {row['model']:10s} {row['drawn_speedup']:>6} ({row['method']:8s}) {row['source']}")
    return rows


if __name__ == "__main__":
    build()
