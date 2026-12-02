#!/usr/bin/env python3
"""End-to-end latency, split into 3 tiers (tool / decode / prefill) -> latency_breakdown_tool_decode_prefill.csv.

Construction:
  tool_share_pct    -- measured (tool_time_union / e2e), taken as-is from m1_tool_llm_share.csv.
  The LLM share (=100-tool) is split further using measured TTFT replay:
    decode_share_pct  = (100-tool) x sum(decode_ms) / sum(total_ms)
    prefill_share_pct = (100-tool) x sum(ttft_ms)  / sum(total_ms)
  TTFT replay: a captured trace is re-issued serially (concurrency=1) against SGLang, with
  streaming forced, measuring TTFT as the time to the first chunk (run_ttft_replay.py /
  run_ttft_campaign.sh). No agent is re-run.

Definition caveats (also stated in the basis column):
  - "prefill" here = TTFT = prefill + scheduling/serialization + everything else up to the
    first token. This is an upper bound on pure prefill. Measured with the radix cache on, so
    it is "the prefill the resident cache could not remove."
  - decode+prefill = the entire LLM share (by TTFT's own definition, total = ttft + decode
    exactly).
  - 4xx (context-length-exceeded, etc.) requests are excluded from the timing aggregates and
    disclosed in their own column.

Axis unification: the same {tau-bench, mini-SWE, ReAct, LLMCompiler | LATS, AB-MCTS, AFlow} x
workload order as the other benchmark-characterization tables, all 18 rows printed (unmeasured
cells get n/a + a reason).

"""
from __future__ import annotations

import csv
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED, RAW  # noqa: E402

TT = RAW / "ttft_replay"
# m1_tool_llm_share.csv -- same staged reference copy table1_benchmarks reads (see
# experiments/01_characterization/table1_benchmarks/build_x5_benchmark_table_v2.py).
M1_CSV = RAW / "paper_figure_data" / "m1_tool_llm_share.csv"
OUT_DIR = PROCESSED / "fig03_latency_breakdown"

AGENTS = ["τ-bench", "mini-SWE", "ReAct", "LLMCompiler", "LATS", "AB-MCTS", "AFlow"]
WORKLOADS = {
    "τ-bench": ["τ-airline", "τ-retail"],
    "mini-SWE": ["SWE-bench Lite"],
    "ReAct": ["HotpotQA", "Math", "HumanEval"],
    "LLMCompiler": ["HotpotQA", "Math", "HumanEval"],
    "LATS": ["HotpotQA", "Math", "HumanEval"],
    "AB-MCTS": ["HotpotQA", "Math", "HumanEval"],
    "AFlow": ["HotpotQA", "Math", "HumanEval"],
}
# (agent, workload) -> ttft_replay cell directory
CELLDIR = {}
for a, pre in (("ReAct", "react"), ("LLMCompiler", "llmcompiler"), ("LATS", "lats"),
               ("AB-MCTS", "abmcts"), ("AFlow", "aflow")):
    for wl, key in (("HotpotQA", "hotpotqa"), ("Math", "math"), ("HumanEval", "humaneval")):
        CELLDIR[(a, wl)] = f"{pre}_{key}"
# tau / mini-SWE: trace captured from a live baseline-arm run (T0_RECORD_BODIES)
CELLDIR[("τ-bench", "τ-airline")] = "tau_airline"
CELLDIR[("τ-bench", "τ-retail")] = "tau_retail"
CELLDIR[("mini-SWE", "SWE-bench Lite")] = "swe_bench_lite"
# m1 group name -> this table's x-axis agent name
M1_GROUP = {"τ-bench FC": "τ-bench", "mini-SWE (SWE-bench Lite)": "mini-SWE",
            "ReAct": "ReAct", "LLMCompiler": "LLMCompiler", "LATS": "LATS",
            "AB-MCTS": "AB-MCTS", "AFlow": "AFlow"}


def m1_tool_shares() -> dict:
    out = {}
    for r in csv.DictReader(M1_CSV.open(encoding="utf-8-sig")):
        a = M1_GROUP.get(r["group"])
        if not a or r.get("excluded") == "True":
            continue
        try:
            out[(a, r["workload"])] = float(r["tool_share_pct"])
        except ValueError:
            continue
    return out


def ttft_cell(d: Path) -> dict | None:
    p = d / "ttft_records.csv"
    if not p.exists():
        return None
    ok, bad = [], 0
    for r in csv.DictReader(p.open(encoding="utf-8-sig")):
        if r.get("status") == "200" and r.get("ttft_ms"):
            ok.append((float(r["ttft_ms"]), float(r["decode_ms"]), float(r["total_ms"]),
                       r.get("completion_tokens") or "", r.get("cached_tokens") or ""))
        else:
            bad += 1
    if not ok:
        return None
    s_t = sum(x[0] for x in ok)
    s_d = sum(x[1] for x in ok)
    s_tot = sum(x[2] for x in ok)
    comp = [float(x[3]) for x in ok if x[3] not in ("", "None")]
    cach = [float(x[4]) for x in ok if x[4] not in ("", "None")]
    summ = {}
    sj = d / "summary.json"
    if sj.exists():
        try:
            summ = json.loads(sj.read_text())
        except json.JSONDecodeError:
            pass
    return {
        "n_ok": len(ok), "n_bad": bad,
        "total_in_trace": summ.get("requests_total_in_trace", len(ok) + bad),
        "prefill_frac": s_t / s_tot, "decode_frac": s_d / s_tot,
        "median_ttft_ms": round(st.median(x[0] for x in ok), 1),
        "p90_ttft_ms": round(sorted(x[0] for x in ok)[int(0.9 * (len(ok) - 1))], 1),
        "median_decode_ms": round(st.median(x[1] for x in ok), 1),
        "mean_completion_tokens": round(st.mean(comp), 1) if comp else "n/a",
        "mean_cached_tokens": round(st.mean(cach), 1) if cach else "n/a",
    }


def main() -> None:
    tool = m1_tool_shares()
    rows = []
    for a in AGENTS:
        for wl in WORKLOADS[a]:
            k = (a, wl)
            ts = tool.get(k)
            cell = CELLDIR.get(k)
            tt = ttft_cell(TT / cell) if cell else None
            row = {"agent": a, "workload": wl,
                   "tool_share_pct": round(ts, 1) if ts is not None else "n/a",
                   "decode_share_pct": "n/a", "prefill_share_pct": "n/a",
                   "llm_share_pct": round(100 - ts, 1) if ts is not None else "n/a",
                   "prefill_frac_of_llm_pct": "n/a", "decode_frac_of_llm_pct": "n/a",
                   "requests_measured": "n/a", "requests_total_in_trace": "n/a",
                   "requests_4xx_or_failed": "n/a",
                   "median_ttft_ms": "n/a", "p90_ttft_ms": "n/a", "median_decode_ms": "n/a",
                   "mean_completion_tokens": "n/a", "mean_cached_tokens": "n/a",
                   "basis": "", "note": ""}
            if ts is None:
                row["note"] = "no m1 tool/LLM share measurement for this cell"
            if tt and ts is not None:
                llm = 100 - ts
                row.update({
                    "decode_share_pct": round(llm * tt["decode_frac"], 1),
                    "prefill_share_pct": round(llm * tt["prefill_frac"], 1),
                    "prefill_frac_of_llm_pct": round(100 * tt["prefill_frac"], 1),
                    "decode_frac_of_llm_pct": round(100 * tt["decode_frac"], 1),
                    "requests_measured": tt["n_ok"],
                    "requests_total_in_trace": tt["total_in_trace"],
                    "requests_4xx_or_failed": tt["n_bad"],
                    "median_ttft_ms": tt["median_ttft_ms"], "p90_ttft_ms": tt["p90_ttft_ms"],
                    "median_decode_ms": tt["median_decode_ms"],
                    "mean_completion_tokens": tt["mean_completion_tokens"],
                    "mean_cached_tokens": tt["mean_cached_tokens"],
                    "basis": (f"tool: measured (m1 tool_time_union/e2e). decode+prefill: measured "
                              f"TTFT replay — captured trace re-issued serially (conc=1) against "
                              f"SGLang with radix cache on, stream forced, TTFT = time to first "
                              f"SSE chunk over {tt['n_ok']} requests"
                              + (f" (first {tt['n_ok'] + tt['n_bad']} of "
                                 f"{tt['total_in_trace']} — order-preserving truncation, radix "
                                 f"state intact for the measured region)"
                                 if tt["total_in_trace"] > tt["n_ok"] + tt["n_bad"] else "")),
                    "note": ("prefill_share is TTFT-based, so it includes scheduling overhead — "
                             "an upper bound on pure prefill; measured with the prefix cache "
                             "resident, i.e. this is the prefill that radix could NOT remove"),
                })
            elif tt is None and cell:
                row["note"] = (row["note"] + "; " if row["note"] else "") + \
                    "TTFT replay not run for this cell yet"
            elif ts is not None and not cell:
                row["note"] = (row["note"] + "; " if row["note"] else "") + (
                    "no captured LLM trace (tool-side agent) — decode/prefill split needs a "
                    "1-rep live capture first")
            rows.append(row)

    fields = ["agent", "workload", "tool_share_pct", "decode_share_pct", "prefill_share_pct",
              "llm_share_pct", "prefill_frac_of_llm_pct", "decode_frac_of_llm_pct",
              "requests_measured", "requests_total_in_trace", "requests_4xx_or_failed",
              "median_ttft_ms", "p90_ttft_ms", "median_decode_ms",
              "mean_completion_tokens", "mean_cached_tokens", "basis", "note"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / "latency_breakdown_tool_decode_prefill.csv"
    with p.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {p.name} ({len(rows)} rows)")
    print(f"{'agent':12s} {'workload':14s} {'tool%':>6s} {'decode%':>8s} {'prefill%':>8s} "
          f"{'(pre% of LLM)':>13s} {'n':>4s}")
    for r in rows:
        print(f"{r['agent']:12s} {r['workload']:14s} {str(r['tool_share_pct']):>6s} "
              f"{str(r['decode_share_pct']):>8s} {str(r['prefill_share_pct']):>8s} "
              f"{str(r['prefill_frac_of_llm_pct']):>13s} {str(r['requests_measured']):>4s}")


if __name__ == "__main__":
    main()
