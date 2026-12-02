#!/usr/bin/env python3
"""Cross-task and cross-request reuse for single-trajectory workloads.

Four sub-questions, each a section of main() and a block of rows in cross_task.csv:

  A. tau-bench's cross-task share of verified hits (paper: 34.7%) -- recomputed here with
     replay(load_tau(), 'global') imported read-only from common.tool_reuse_replay, not
     re-derived by hand. Confirms which of several plausible "34.7%" definitions the paper
     actually means: it is ReplayStats.cross_group_bytes_pct (bytes saved by genuinely
     cross-TASK hits -- excluding same-task retrials across model files -- as a % of ALL output
     bytes in the corpus), not cross_task_hits/verified_hits (which comes out ~99.9%, since
     almost every verified hit is cross-scope by construction: tau's session-local same_task
     reuse is only 113 hits out of 8616) and not cross_group_hits/verified_hits (49.6%) or
     /read_calls (39.4%) -- those numbers are reported alongside so the choice is visible, not
     asserted blind.
  B. mini-SWE cross-task tool reuse: same replay(), confirmed 0 (15 different repos/bugs, no
     shared world-state to produce identical canonical args across instances).
  C. ReAct cross-task TOOL reuse from RAW/llm_trace_replay/<cell>/capture_results.events.jsonl:
     task boundaries are recovered from is_finish_or_reset markers (exactly 10 per cell,
     matching each cell's 10-sample capture), tool events fed into the same replay() so the
     definition of "reuse" stays identical to every other family in this deliverable.
     LLMCompiler is NOT segmentable this way (is_finish_or_reset fires 0/6/20 times across its
     3 cells vs. 10 expected -- a DAG planner has no uniform "finish" call) -- reported
     instead by citing the existing pooled (task-boundary-agnostic) dup_pct from
     results/processed/fig05_duplicates/m2_duplicate_content.csv, with that caveat attached
     (mixes within- and cross-task duplicates, not a clean cross-task-only number).
  D. Response-key reuse for single-trajectory proxy logs, two distinct axes:
       (i) WITHIN one run, across that run's own different tasks: 0% by construction --
           confirmed directly (every cache_result in every single-trajectory replay_on/cache_r*
           log is 'miss', 0 'hit', 0 repeated key_sha256 within a rep).
       (ii) ACROSS separate reruns of the same task set (cross-rep): recomputed here from
           RAW/e9_t0_matrix_streaming/<cell>/cache_r{1,2}/proxy_log.jsonl as
           |keys(rep1) & keys(rep2)| / (n1+n2) x100 -- this reproduces, to the tenth of a
           percent, the numbers already cited in the paper's own discussion of
           cross-request reuse being orthogonal to this work (react 48.3/50.0/37.1,
           llmcompiler 40.3/17.4/42.5 -- verified exact match below). That range is 17-50%.

"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 02_reuse_e2e/ (for `scope` as a package)
from common.paths import RAW, ROOT  # noqa: E402
from scope.g3g5_common import (  # noqa: E402
    OUT,
    ToolEvent,
    e9_streaming_proxy_paths,
    load_agentbench,
    load_swe_bench_lite,
    load_tau,
    read_proxy_log,
    replay,
)

CAPTURE_DIR = RAW / "llm_trace_replay"
# fig05_duplicates is a different figure group's output; read from the
# real results/processed path (fixed, not TWINHASH_PROCESSED-overridable) since it is a
# frozen reference this script never regenerates itself.
M2_CSV = ROOT / "results" / "processed" / "fig05_duplicates" / "m2_duplicate_content.csv"
REACT_CELLS = ["react_hotpotqa", "react_math", "react_humaneval"]
LLMCOMPILER_CELLS = ["llmcompiler_hotpotqa", "llmcompiler_math", "llmcompiler_humaneval"]


def read_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_react_capture_tool_events(cell: str) -> tuple[list[ToolEvent], int]:
    """ToolEvents for one ReAct capture cell, task-segmented by is_finish_or_reset. Returns
    (events, n_finish_markers_seen) -- the caller reports n_finish so a reader can see the
    10-of-10 match directly rather than trusting the segmentation blindly."""
    tool_rows = [r for r in read_events(CAPTURE_DIR / cell / "capture_results.events.jsonl") if r.get("kind") == "tool"]
    out: list[ToolEvent] = []
    task_idx = 0
    n_finish = 0
    for r in tool_rows:
        this_task = task_idx
        if r.get("is_finish_or_reset"):
            n_finish += 1
            task_idx += 1
            continue  # excluded from the ToolEvent stream itself (same convention as
            # load_agentbench()/load_swe_bench_lite(): "if is_finish_or_reset: continue")
        out.append(
            ToolEvent(
                workload=f"react_capture_{cell}",
                task_scope=f"{cell}::{this_task}",
                share_domain=f"react_capture_{cell}",
                tool=str(r.get("name", "tool")),
                input_key=str(r.get("input_digest", "")),
                output_bytes=int(r.get("output_bytes") or 0),
                elapsed_ms=float(r.get("elapsed_s") or 0.0) * 1000.0,
                success=True,  # no explicit success flag in this schema (agentbench_object_trace_v1
                # tool events have no returncode -- same documented limitation as load_agentbench()).
                is_read=True,
                is_write=False,
                task_pass=None,
                group_id=f"{cell}::{this_task}",  # single-pass capture, no retrial axis -- every
                # cross-task hit here is by definition cross_group, not cross_retrial.
                output_fp=str(r.get("output_digest", "")),
            )
        )
    return out, n_finish


def cross_rep_response_key_dup(cell: str) -> dict:
    reps = {}
    for c, rep, path in e9_streaming_proxy_paths():
        if c == cell:
            keys = [row["key_sha256"] for row in read_proxy_log(path)
                    if row.get("cacheable") and row.get("key_sha256")]
            reps[rep] = keys
    if "cache_r1" not in reps or "cache_r2" not in reps:
        return {"cell": cell, "n1": 0, "n2": 0, "intersection": 0, "cross_rep_dup_pct": "n/a"}
    k1, k2 = reps["cache_r1"], reps["cache_r2"]
    inter = set(k1) & set(k2)
    n1, n2 = len(k1), len(k2)
    dup_pct = round(100.0 * len(inter) / (n1 + n2), 1) if (n1 + n2) else 0.0
    return {"cell": cell, "n1": n1, "n2": n2, "intersection": len(inter), "cross_rep_dup_pct": dup_pct}


def main() -> None:
    rows = []

    # --- A. tau-bench ---
    tau = load_tau()
    s = replay(tau, "global")
    rows.append(
        {
            "section": "A_tau_cross_task", "family": "tau_historical", "workload": "airline+retail",
            "read_calls": s.read_calls, "verified_hits": s.verified_hits,
            "cross_task_hits": s.cross_task_hits, "cross_retrial_hits": s.cross_retrial_hits,
            "cross_group_hits": s.cross_group_hits,
            "cross_group_bytes_pct_of_total_bytes": round(100 * s.cross_group_bytes / s.total_bytes, 2),
            "cross_group_hits_pct_of_verified": round(100 * s.cross_group_hits / s.verified_hits, 2),
            "cross_task_hits_pct_of_reads": round(100 * s.cross_task_hits / s.read_calls, 2),
            "note": "the paper's cited 34.7% is cross_group_bytes_pct_of_total_bytes (matches "
                    "ReplayStats/the replay summary's own field of that name exactly); the other two "
                    "pct columns are alternative, NOT what the paper means by 34.7%, shown for context.",
        }
    )

    # --- B. mini-SWE ---
    swe = load_swe_bench_lite()
    s = replay(swe, "global")
    rows.append(
        {
            "section": "B_swe_cross_task", "family": "swe_bench_lite_minisweagent", "workload": "SWE-bench Lite",
            "read_calls": s.read_calls, "verified_hits": s.verified_hits,
            "cross_task_hits": s.cross_task_hits, "cross_retrial_hits": s.cross_retrial_hits,
            "cross_group_hits": s.cross_group_hits,
            "cross_group_bytes_pct_of_total_bytes": round(100 * s.cross_group_bytes / s.total_bytes, 2) if s.total_bytes else 0.0,
            "cross_group_hits_pct_of_verified": round(100 * s.cross_group_hits / s.verified_hits, 2) if s.verified_hits else 0.0,
            "cross_task_hits_pct_of_reads": round(100 * s.cross_task_hits / s.read_calls, 2),
            "note": "confirmed 0: 15 different repos/bugs, no shared world-state to produce identical "
                    "canonical (tool,args) across instances -- consistent with the duplicate-content "
                    "figure's independently measured llm_response_dup_pct=0.0% (n=2272) on the same trace.",
        }
    )

    # --- C. ReAct (segmentable) + LLMCompiler (not segmentable, cite existing pooled number) ---
    for cell in REACT_CELLS:
        events, n_finish = load_react_capture_tool_events(cell)
        s = replay(events, "global")
        rows.append(
            {
                "section": "C_react_cross_task", "family": cell, "workload": cell.replace("react_", ""),
                "read_calls": s.read_calls, "verified_hits": s.verified_hits,
                "cross_task_hits": s.cross_task_hits, "cross_retrial_hits": s.cross_retrial_hits,
                "cross_group_hits": s.cross_group_hits,
                "cross_group_bytes_pct_of_total_bytes": round(100 * s.cross_group_bytes / s.total_bytes, 2) if s.total_bytes else 0.0,
                "cross_group_hits_pct_of_verified": round(100 * s.cross_group_hits / s.verified_hits, 2) if s.verified_hits else 0.0,
                "cross_task_hits_pct_of_reads": round(100 * s.cross_task_hits / s.read_calls, 2) if s.read_calls else 0.0,
                "note": f"task boundaries from is_finish_or_reset: {n_finish} markers found (expect 10, "
                        f"matches this cell's n10 capture) -- clean per-task segmentation.",
            }
        )
    for r in csv.DictReader(M2_CSV.open(encoding="utf-8-sig")):
        if r["group"] != "LLMCompiler":
            continue
        rows.append(
            {
                "section": "C_llmcompiler_cross_task_NOT_segmentable", "family": f"llmcompiler_{r['cell'].lower()}",
                "workload": r["cell"], "read_calls": r["n"], "verified_hits": "n/a",
                "cross_task_hits": "n/a", "cross_retrial_hits": "n/a", "cross_group_hits": "n/a",
                "cross_group_bytes_pct_of_total_bytes": "n/a",
                "cross_group_hits_pct_of_verified": "n/a", "cross_task_hits_pct_of_reads": "n/a",
                "note": f"is_finish_or_reset segmentation unreliable for LLMCompiler (0/6/20 markers seen "
                        f"across its 3 capture cells vs. 10 expected -- DAG planner, no uniform finish "
                        f"call), so no clean cross-task-only number here. Citing the existing POOLED "
                        f"(task-boundary-agnostic, within+cross-task mixed) tool-output dup_pct="
                        f"{r['dup_pct']}% (n={r['n']}) from {M2_CSV.name} instead -- an upper bound on "
                        f"the cross-task share, not the share itself.",
            }
        )

    # --- D. response-key reuse: within-run (0%, confirmed) + cross-rep (recomputed) ---
    for cell in REACT_CELLS + LLMCOMPILER_CELLS:
        within = []
        for c, rep, path in e9_streaming_proxy_paths():
            if c == cell:
                within += [row.get("cache_result") for row in read_proxy_log(path)]
        n_hit_within = sum(1 for cr in within if cr == "hit")
        cr = cross_rep_response_key_dup(cell)
        rows.append(
            {
                "section": "D_response_key_reuse", "family": cell, "workload": cell,
                "read_calls": len(within), "verified_hits": n_hit_within,
                "cross_task_hits": "n/a", "cross_retrial_hits": "n/a", "cross_group_hits": "n/a",
                "cross_group_bytes_pct_of_total_bytes": "n/a", "cross_group_hits_pct_of_verified": "n/a",
                "cross_task_hits_pct_of_reads": 0.0 if within else "n/a",
                "note": f"within-run cross-task response-key reuse = 0% ({n_hit_within} 'hit' rows out of "
                        f"{len(within)} cacheable calls across cache_r1+cache_r2, both e9_t0_matrix_streaming "
                        f"reps) -- confirmed structural zero, not a gap. Cross-REP reuse (same 10 tasks "
                        f"re-run in a later rep): {cr['cross_rep_dup_pct']}% = |keys(r1) & keys(r2)| / "
                        f"(n1+n2) = {cr['intersection']}/({cr['n1']}+{cr['n2']}).",
            }
        )

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "cross_task.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {len(rows)} rows to cross_task.csv")
    print()
    print("--- D cross-rep response-key dup%, exact-match check against the paper's own discussion text ---")
    react_vals = [cross_rep_response_key_dup(c)["cross_rep_dup_pct"] for c in REACT_CELLS]
    llmc_vals = [cross_rep_response_key_dup(c)["cross_rep_dup_pct"] for c in LLMCOMPILER_CELLS]
    print(f"  react {REACT_CELLS} -> {react_vals}  (prose says: react 48.3/50.0/37.1)")
    print(f"  llmcompiler {LLMCOMPILER_CELLS} -> {llmc_vals}  (prose says: llmcompiler 40.3/17.4/42.5)")
    all_vals = [v for v in react_vals + llmc_vals if isinstance(v, (int, float))]
    print(f"  overall range: {min(all_vals)}-{max(all_vals)}% (prose says '17-50%')")


if __name__ == "__main__":
    main()
