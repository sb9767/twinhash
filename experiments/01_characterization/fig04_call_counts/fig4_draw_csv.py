#!/usr/bin/env python3
"""Draw-ready data for Fig. 4 (tool and LLM calls per task).

Fig. 4 is drawn as per-task averages (caption: "Average number of tool and LLM calls per task
... over 10--20 tasks per experimental cell") -- cells hold 10, 15 or 20 tasks, so totals would
not compare across cells, and a per-task average is what answers how many LLM rounds a task
takes. An earlier version of this figure drew totals instead. Both bar series come from the
same campaign (table1_benchmarks' bench_characterization_v2.csv, total / n_tasks):
  - the earlier figure's tool totals match this campaign, except AFlow MATH/HumanEval, which
    that figure drew in the source CSV's alphabetical order (HotpotQA, HumanEval, Math) under
    the labels HotpotQA, MATH, HumanEval, so the two bars were swapped (drawn 135/100, data
    100/135);
  - the earlier figure's LLM bars match no recomputed source here; SWE 453 and AFlow MATH 486
    equal the call counts of the shorter llm_trace_replay token captures. Totals stay in the
    CSV for reference.
Earlier labels were read directly off the published figure image.

"""
from __future__ import annotations

import csv
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED  # noqa: E402

SRC = PROCESSED / "table1_benchmarks" / "bench_characterization_v2.csv"
OUT_DIR = PROCESSED / "fig04_call_counts"

# figure order and labels, with the numbers printed on the earlier figure (tool, LLM)
ORDER = [
    ("tau_airline", "τ-bench", "airline", 78, 49),
    ("tau_retail", "τ-bench", "retail", 203, 187),
    ("swe_bench_lite", "SWE", "SWE-Lite", 2285, 453),
    ("react_hotpotqa", "ReAct", "HotpotQA", 18, 30),
    ("react_math", "ReAct", "MATH", 6, 23),
    ("react_humaneval", "ReAct", "HumanEval", 21, 32),
    ("llmcompiler_hotpotqa", "LLMCompiler", "HotpotQA", 122, 70),
    ("llmcompiler_math", "LLMCompiler", "MATH", 40, 20),
    ("llmcompiler_humaneval", "LLMCompiler", "HumanEval", 40, 63),
    ("lats_hotpotqa", "LATS", "HotpotQA", 173, 1025),
    ("lats_math", "LATS", "MATH", 243, 299),
    ("lats_humaneval", "LATS", "HumanEval", 78, 100),
    ("abmcts_hotpotqa", "AB-MCTS", "HotpotQA", 557, 324),
    ("abmcts_math", "AB-MCTS", "MATH", 225, 118),
    ("abmcts_humaneval", "AB-MCTS", "HumanEval", 220, 99),
    ("aflow_hotpotqa", "AFlow", "HotpotQA", 117, 51),
    ("aflow_math", "AFlow", "MATH", 135, 486),
    ("aflow_humaneval", "AFlow", "HumanEval", 100, 439),
]


def label(v: float) -> str:
    """Bar label: one decimal below 10, whole number from 10 (half up)."""
    q = Decimal(str(v))
    if q < 10:
        return str(q.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
    return str(q.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def main() -> None:
    with open(SRC, encoding="utf-8-sig") as fh:
        src = {r["cell"]: r for r in csv.DictReader(fh)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "fig4_draw.csv"
    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["order", "framework", "workload", "n_tasks", "tool_per_task_to_draw", "llm_per_task_to_draw",
                    "tool_label", "llm_label", "tool_calls_total", "llm_calls_total",
                    "earlier_tool_label_total", "earlier_llm_label_total", "note"])
        for i, (cell, fw, wl, sub_tool, sub_llm) in enumerate(ORDER, 1):
            r = src[cell]
            n = int(r["n_tasks"])
            tool, llm = int(r["tool_calls_total"]), int(r["llm_calls_total"])
            tool_pt, llm_pt = float(r["tool_calls_per_task_mean"]), float(r["llm_calls_per_task_mean"])
            assert abs(tool_pt - tool / n) < 0.01 and abs(llm_pt - llm / n) < 0.01, cell
            notes = []
            if tool != sub_tool:
                notes.append("earlier figure swapped AFlow MATH and HumanEval tool bars (source CSV order)")
            if llm != sub_llm:
                notes.append("earlier LLM bar from another source")
            w.writerow([i, fw, wl, n, f"{tool_pt:.2f}", f"{llm_pt:.2f}", label(tool_pt), label(llm_pt), tool, llm,
                        sub_tool, sub_llm, "; ".join(notes)])
    print(out_path)


if __name__ == "__main__":
    main()
