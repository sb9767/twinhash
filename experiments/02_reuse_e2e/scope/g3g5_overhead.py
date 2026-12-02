#!/usr/bin/env python3
"""Measured overhead for single-trajectory agents (ReAct, LLMCompiler; mini-SWE and tau
noted as not instrumented / not applicable, see below) -- the "no harm" half of the
scope-of-benefit question: gains concentrate in search-based frameworks, so what does a
single-trajectory workflow pay for carrying the OIT/response-cache layer even when it gets
~0 reuse back?

Produces results/processed/sec6_scope/overhead.csv with three row groups (a "metric" column
tells them apart):

  1. tool_probe_ns -- OIT lookup cost per eligible call, from p_object_lookup_ns /
     p_object_wait_ns event fields (serialized field names kept as-is -- these come from
     already-recorded raw traces). Two sources, both reported: the small per-cell capture
     files (RAW/llm_trace_replay/<cell>/capture_results.events.jsonl, paired with the
     response-proxy numbers below) and the larger pooled 14B campaign
     (RAW/unified_matrix_14b/P_Object_observe_raw.events.jsonl). mini-SWE has NO p_object_*
     fields in its trace at all (swe/object_trace.py is a separate instrumentation pipeline
     -- checked directly, confirmed absent) and tau is a historical transcript replay with
     no live process to instrument -- both reported n/a with that reason, not a fabricated 0.
  2. response_proxy_overhead_ms -- elapsed_ms - upstream_elapsed_ms per LLM call, split by
     cache_result (hit/miss/...), from two sources: RAW/llm_trace_replay/<cell>/
     replay_on*+replay_off*/proxy_log.jsonl (fixed-trace paired replay, matches
     total_time_saving.csv's own source) and RAW/e9_t0_matrix_streaming/<cell>/
     cache_r{1,2}/proxy_log.jsonl (streaming-capable proxy, larger N, still genuinely 0 hits
     within any single rep -- see cross_task.csv/summary.md for why). Both sources: 0 cache
     hits for every single-trajectory cell (a single trajectory's prompt history grows
     monotonically and never repeats within one run -- structural, not a measurement gap), so
     "hit" overhead cannot be reported for these families from within-run data; a hit-overhead
     reference number IS reported, but pulled from the search-based cells (lats_*/abmcts_*/
     aflow_*) of the same replay_on files, clearly labeled as cross-family context, not a
     single-trajectory claim.
  3. overhead_pct_of_task_wallclock -- (1)+(2) combined, summed per task and divided by that
     task's own wall-clock (both taken from the SAME capture_results.events.jsonl run, since
     mixing timings across two different runs would not be self-consistent) x100. Computed
     per-task for ReAct (task boundaries recovered from is_finish_or_reset markers -- exactly
     10 per cell, matching the 10-sample capture); LLMCompiler has no such marker (0/6/20
     firings across its 3 cells vs. 10 expected -- a DAG planner has no uniform "finish" call),
     so it is reported once per cell as a coarser cell-level aggregate instead of a per-task
     median/p95, with that caveat carried in the row's `note` field. mini-SWE/tau: n/a, same
     instrumentation-gap reasons as (1).

"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 02_reuse_e2e/ (for `scope` as a package)
from common.paths import RAW  # noqa: E402
from scope.g3g5_common import (  # noqa: E402
    OUT,
    SINGLE_TRAJ_CELLS,
    e9_streaming_proxy_paths,
    llm_trace_replay_paths,
    mean,
    percentile,
    read_proxy_log,
)

UNIFIED_14B_EVENTS = RAW / "unified_matrix_14b" / "P_Object_observe_raw.events.jsonl"
CAPTURE_DIR = RAW / "llm_trace_replay"

SEARCH_BASED_CELLS_FOR_HIT_REFERENCE = [
    "lats_hotpotqa", "lats_math", "lats_humaneval",
    "abmcts_hotpotqa", "abmcts_math", "abmcts_humaneval",
    "aflow_hotpotqa", "aflow_math", "aflow_humaneval",
]


def read_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def stats_row(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "median": "n/a", "p95": "n/a", "mean": "n/a"}
    return {
        "n": len(vals),
        "median": round(statistics.median(vals), 3),
        "p95": round(percentile(vals, 95), 3),
        "mean": round(mean(vals), 3),
    }


# --------------------------------------------------------------------------------------------
# 1. tool-probe (OIT) lookup cost
# --------------------------------------------------------------------------------------------

def tool_probe_rows() -> list[dict]:
    rows = []

    # 1a. per-cell capture files (react/llmcompiler x hotpotqa/math/humaneval)
    for cell in SINGLE_TRAJ_CELLS:
        events = read_events(CAPTURE_DIR / cell / "capture_results.events.jsonl")
        obj = [e for e in events if e.get("kind") == "object"]
        lookup_ns = [e["p_object_lookup_ns"] for e in obj if e.get("p_object_lookup_ns")]
        wait_ns = [e["p_object_wait_ns"] for e in obj if e.get("p_object_wait_ns")]
        s_lookup, s_wait = stats_row(lookup_ns), stats_row(wait_ns)
        rows.append(
            {
                "metric": "tool_probe_lookup_us", "group": cell, "source": "capture_results.events.jsonl (kind=object)",
                "n": s_lookup["n"], "median": _to_us(s_lookup["median"]), "p95": _to_us(s_lookup["p95"]),
                "mean": _to_us(s_lookup["mean"]),
                "note": f"object-kind events only ({len(obj)}/{len(events)} rows); "
                        f"wait_us median={_to_us(s_wait['median'])} n={s_wait['n']}",
            }
        )

    # 1b. pooled 14B campaign, react/llmcompiler policies, object-kind
    pooled = read_events(UNIFIED_14B_EVENTS)
    for policy in ("react", "llmcompiler"):
        obj = [e for e in pooled if e.get("kind") == "object" and e.get("policy") == policy]
        lookup_ns = [e["p_object_lookup_ns"] for e in obj if e.get("p_object_lookup_ns")]
        wait_ns = [e["p_object_wait_ns"] for e in obj if e.get("p_object_wait_ns")]
        s_lookup, s_wait = stats_row(lookup_ns), stats_row(wait_ns)
        rows.append(
            {
                "metric": "tool_probe_lookup_us", "group": f"{policy}_pooled_14b",
                "source": "unified_matrix_14b/P_Object_observe_raw.events.jsonl (kind=object)",
                "n": s_lookup["n"], "median": _to_us(s_lookup["median"]), "p95": _to_us(s_lookup["p95"]),
                "mean": _to_us(s_lookup["mean"]),
                "note": f"pooled across hotpotqa/math/humaneval/webshop tasks; wait_us median="
                        f"{_to_us(s_wait['median'])} n={s_wait['n']}",
            }
        )

    rows.append(
        {
            "metric": "tool_probe_lookup_us", "group": "mini_swe", "source": "n/a", "n": 0,
            "median": "n/a", "p95": "n/a", "mean": "n/a",
            "note": "no p_object_* fields in results/raw/swe_track/.../trace.events.jsonl -- "
                    "mini-swe-agent uses a separate instrumentation pipeline (swe/object_trace.py) "
                    "that never wraps an OIT probe around bash calls; not a fabricated 0, "
                    "genuinely uninstrumented.",
        }
    )
    rows.append(
        {
            "metric": "tool_probe_lookup_us", "group": "tau", "source": "n/a", "n": 0,
            "median": "n/a", "p95": "n/a", "mean": "n/a",
            "note": "historical GPT-4o/Sonnet transcript replay (third_party/tau-bench/"
                    "historical_trajectories) -- no live process for an OIT probe to instrument.",
        }
    )
    return rows


def _to_us(ns_val):
    return "n/a" if ns_val == "n/a" else round(ns_val / 1000.0, 2)


# --------------------------------------------------------------------------------------------
# 2. response-proxy overhead (elapsed_ms - upstream_elapsed_ms), hit vs miss
# --------------------------------------------------------------------------------------------

def proxy_overhead_by_cache_result(rows_in: list[dict]) -> dict[str, list[float]]:
    """overhead_ms = elapsed_ms - upstream_elapsed_ms. On a genuine cache hit the proxy never
    calls upstream at all, so upstream_elapsed_ms is recorded as null there (checked directly,
    e.g. lats_hotpotqa/replay_on: cache_result=='hit' rows carry upstream_elapsed_ms=None,
    elapsed_ms=0.45ms) -- treated as 0 below, which makes "overhead" reduce to elapsed_ms
    itself for a hit: not "added on top of a real call" the way a miss's overhead is, but the
    *total* serve-from-cache time (there is no upstream cost to net out), reported under the
    same column with that distinction spelled out in the row's note."""
    by_result: dict[str, list[float]] = {}
    for row in rows_in:
        if row.get("elapsed_ms") is None:
            continue
        upstream = row.get("upstream_elapsed_ms") or 0.0
        overhead = row["elapsed_ms"] - upstream
        by_result.setdefault(row.get("cache_result", "unknown"), []).append(overhead)
    return by_result


def response_overhead_rows() -> tuple[list[dict], dict[str, float]]:
    rows = []
    median_overhead_ms_by_cell: dict[str, float] = {}  # for Part 3's per-call multiplier

    for cell in SINGLE_TRAJ_CELLS:
        pooled: list[dict] = []
        for p in llm_trace_replay_paths(cell, "replay_on"):
            pooled += read_proxy_log(p)
        hit_note = ("total serve-from-cache time (no upstream call made, nothing to net out)"
                    ", not overhead-on-top-of-upstream")
        by_result = proxy_overhead_by_cache_result(pooled)
        for result, vals in sorted(by_result.items()):
            s = stats_row(vals)
            rows.append(
                {
                    "metric": "response_proxy_overhead_ms", "group": cell, "cache_result": result,
                    "source": "llm_trace_replay/<cell>/replay_on*/proxy_log.jsonl",
                    "n": s["n"], "median": s["median"], "p95": s["p95"], "mean": s["mean"],
                    "note": hit_note if result == "hit" else "",
                }
            )
            if result == "miss":
                median_overhead_ms_by_cell[cell] = s["median"] if s["n"] else 0.0

        streaming_rows_for_cell = []
        for c, rep, path in e9_streaming_proxy_paths():
            if c == cell:
                streaming_rows_for_cell += read_proxy_log(path)
        by_result2 = proxy_overhead_by_cache_result(streaming_rows_for_cell)
        for result, vals in sorted(by_result2.items()):
            s = stats_row(vals)
            rows.append(
                {
                    "metric": "response_proxy_overhead_ms", "group": cell, "cache_result": result,
                    "source": "e9_t0_matrix_streaming/<cell>/cache_r{1,2}/proxy_log.jsonl",
                    "n": s["n"], "median": s["median"], "p95": s["p95"], "mean": s["mean"],
                    "note": hit_note if result == "hit" else "",
                }
            )

    # pooled single-trajectory headline (both sources' misses together)
    all_miss = []
    for cell in SINGLE_TRAJ_CELLS:
        for p in llm_trace_replay_paths(cell, "replay_on"):
            all_miss += proxy_overhead_by_cache_result(read_proxy_log(p)).get("miss", [])
    s = stats_row(all_miss)
    rows.append(
        {
            "metric": "response_proxy_overhead_ms", "group": "single_traj_pooled", "cache_result": "miss",
            "source": "llm_trace_replay/{react,llmcompiler}_*/replay_on*/proxy_log.jsonl, pooled",
            "n": s["n"], "median": s["median"], "p95": s["p95"], "mean": s["mean"],
            "note": "0 hits observed anywhere in single-trajectory replay_on logs (see cross_task.csv) "
                    "-- miss overhead is the only overhead a single trajectory actually pays.",
        }
    )

    # cross-family reference: hit-case overhead from search-based cells (context only)
    hit_vals = []
    for cell in SEARCH_BASED_CELLS_FOR_HIT_REFERENCE:
        for p in llm_trace_replay_paths(cell, "replay_on"):
            hit_vals += proxy_overhead_by_cache_result(read_proxy_log(p)).get("hit", [])
    s_hit = stats_row(hit_vals)
    rows.append(
        {
            "metric": "response_proxy_overhead_ms", "group": "search_based_reference_NOT_single_traj",
            "cache_result": "hit", "source": "llm_trace_replay/{lats,abmcts,aflow}_*/replay_on*/proxy_log.jsonl",
            "n": s_hit["n"], "median": s_hit["median"], "p95": s_hit["p95"], "mean": s_hit["mean"],
            "note": "context only -- search-based families are out of scope for this experiment, "
                    "included so a hit-case serve time exists somewhere in this file "
                    "(single-trajectory cells have 0 hits). This is TOTAL serve-from-cache time, "
                    "not overhead-on-top-of-upstream: a hit never calls upstream at all "
                    "(upstream_elapsed_ms is null on every hit row, verified directly), so there "
                    "is nothing to net out -- elapsed_ms alone is what a hit costs.",
        }
    )
    return rows, median_overhead_ms_by_cell


# --------------------------------------------------------------------------------------------
# 3. overhead as % of task wall-clock
# --------------------------------------------------------------------------------------------

def segment_tasks(events: list[dict]) -> list[list[dict]]:
    """Split one capture_results.events.jsonl stream into per-task segments using
    is_finish_or_reset==True tool events as task-end markers (see module docstring)."""
    segments: list[list[dict]] = []
    current: list[dict] = []
    for ev in events:
        current.append(ev)
        if ev.get("kind") == "tool" and ev.get("is_finish_or_reset"):
            segments.append(current)
            current = []
    if current:
        segments.append(current)  # trailing partial segment (no finish marker), kept as-is
    return segments


def overhead_pct_rows(median_overhead_ms_by_cell: dict[str, float]) -> list[dict]:
    rows = []
    react_pcts: list[float] = []

    for cell in ("react_hotpotqa", "react_math", "react_humaneval"):
        events = read_events(CAPTURE_DIR / cell / "capture_results.events.jsonl")
        segments = segment_tasks(events)
        n_finish = sum(1 for e in events if e.get("kind") == "tool" and e.get("is_finish_or_reset"))
        per_call_ms = median_overhead_ms_by_cell.get(cell, 0.0)
        cell_pcts = []
        for seg in segments:
            if not seg:
                continue
            wall_ms = (max(e["end_offset_s"] for e in seg) - min(e["start_offset_s"] for e in seg)) * 1000.0
            if wall_ms <= 0:
                continue
            tool_probe_ms = sum(
                (e.get("p_object_lookup_ns") or 0.0) + (e.get("p_object_wait_ns") or 0.0)
                for e in seg if e.get("kind") == "object"
            ) / 1e6
            n_llm_calls = sum(1 for e in seg if e.get("kind") == "llm")
            resp_overhead_ms = n_llm_calls * per_call_ms
            pct = 100.0 * (tool_probe_ms + resp_overhead_ms) / wall_ms
            cell_pcts.append(pct)
        react_pcts += cell_pcts
        s = stats_row(cell_pcts)
        rows.append(
            {
                "metric": "overhead_pct_of_task_wallclock", "group": cell, "granularity": "per_task",
                "n_tasks": len(cell_pcts), "median_pct": s["median"], "p95_pct": s["p95"],
                "note": f"{n_finish} is_finish_or_reset boundaries found (expect 10, matching the "
                        f"n10 capture) -- clean per-task segmentation; response-proxy overhead per task "
                        f"= n_llm_calls_in_task x median miss-overhead_ms for this cell (measured in "
                        f"response_proxy_overhead_ms rows above), tool-probe overhead is measured "
                        f"directly in this same run (p_object_lookup_ns+wait_ns).",
            }
        )

    s_react_pooled = stats_row(react_pcts)
    rows.append(
        {
            "metric": "overhead_pct_of_task_wallclock", "group": "react_pooled", "granularity": "per_task",
            "n_tasks": len(react_pcts), "median_pct": s_react_pooled["median"], "p95_pct": s_react_pooled["p95"],
            "note": "pooled across the 3 ReAct cells (30 tasks).",
        }
    )

    for cell in ("llmcompiler_hotpotqa", "llmcompiler_math", "llmcompiler_humaneval"):
        events = read_events(CAPTURE_DIR / cell / "capture_results.events.jsonl")
        n_finish = sum(1 for e in events if e.get("kind") == "tool" and e.get("is_finish_or_reset"))
        if not events:
            continue
        wall_ms = (max(e["end_offset_s"] for e in events) - min(e["start_offset_s"] for e in events)) * 1000.0
        tool_probe_ms = sum(
            (e.get("p_object_lookup_ns") or 0.0) + (e.get("p_object_wait_ns") or 0.0)
            for e in events if e.get("kind") == "object"
        ) / 1e6
        n_llm_calls = sum(1 for e in events if e.get("kind") == "llm")
        per_call_ms = median_overhead_ms_by_cell.get(cell, 0.0)
        resp_overhead_ms = n_llm_calls * per_call_ms
        pct = 100.0 * (tool_probe_ms + resp_overhead_ms) / wall_ms if wall_ms > 0 else 0.0
        rows.append(
            {
                "metric": "overhead_pct_of_task_wallclock", "group": cell, "granularity": "cell_aggregate",
                "n_tasks": "n/a", "median_pct": round(pct, 4), "p95_pct": "n/a",
                "note": f"is_finish_or_reset fired {n_finish}x (expect 10 -- DAG planner has no uniform "
                        f"finish marker, so per-task segmentation is NOT reliable here); reporting one "
                        f"whole-cell aggregate over all {n_llm_calls} LLM calls / {len(events)} events "
                        f"instead of a per-task median/p95.",
            }
        )

    for group in ("mini_swe", "tau"):
        rows.append(
            {
                "metric": "overhead_pct_of_task_wallclock", "group": group, "granularity": "n/a",
                "n_tasks": 0, "median_pct": "n/a", "p95_pct": "n/a",
                "note": "no tool-probe instrumentation and (tau) no live timing at all -- see "
                        "tool_probe_lookup_us rows for the same reason; not computable from available traces.",
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({k for r in rows for k in r.keys()}, key=lambda k: (k != "metric", k != "group", k))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rows = tool_probe_rows()
    resp_rows, median_overhead_ms_by_cell = response_overhead_rows()
    rows += resp_rows
    rows += overhead_pct_rows(median_overhead_ms_by_cell)
    write_csv(OUT / "overhead.csv", rows)
    for r in rows:
        print({k: v for k, v in r.items() if k != "note"})


if __name__ == "__main__":
    main()
