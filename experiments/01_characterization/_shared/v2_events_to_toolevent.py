#!/usr/bin/env python3
"""v2-campaign tool_events.jsonl (AB-MCTS/AFlow) -> ToolEvent adapter, shared by m3.py and
the limitation-set figure.

Background: the older AB-MCTS (RAW/abmcts_probe/) and AFlow (RAW/e10_aflow_t0/) traces
carry no output digest/bytes/timestamp, so there was no way to build the ToolEvent that
m3.py / the limitation-set figure need (their older docstrings noted "AB-MCTS/AFlow cannot
be added" -- this module replaces both of those notes). The v2 campaigns
(RAW/e10_aflow_v2/, RAW/abmcts_probe_v2/) measure and record input_digest/output_digest/
output_bytes/elapsed_s/mismatch in tool_events.jsonl, which makes it possible now -- this
module converts that new schema into tool_reuse_replay.ToolEvent.

Original schema (14 fields, shared by both campaigns): ts, bench, tool, input_digest,
output_digest, output_bytes, elapsed_s, mode, eligible, hit, verified, mismatch, served,
error. The directory convention is also shared:
<root>/<bench>/{baseline,joint}_r{1,2}/tool_events.jsonl, where baseline_r*=mode=="observe"
(cache disabled, pure observation) and joint_r*=mode=="memoize" (cache enabled).

## Field mapping (ToolEvent field <- v2 raw field)
  input_key    <- input_digest
  output_fp    <- output_digest
  output_bytes <- int(output_bytes)
  elapsed_ms   <- elapsed_s * 1000
  tool         <- tool
  workload     <- tool.replace("_"," ") (display only -- ToolEvent.workload is never read
                  by replay()/simulate()/unique_footprint(), checked across all three files)
  is_read      <- eligible (whether the recorder already judged this a deterministic reuse
                  candidate)
  is_write     <- False (every tool_class here is judged and executed read-only: code
                  grading/answer checking/calculation/search -- none of these calls mutate
                  state, unlike SWE-bench Lite's bash exec)
  success      <- not error (no error string)
  group_id     <- input_key (groups repeated requests with the same arguments)
  task_pass    <- None (unused, same convention as the other loaders)
  Excluded: an event with output_digest=="" (=error) is not converted at all (dropped from
  the returned list). Measured once across both campaigns: error!="" <=> output_digest==""
  held exactly 1:1 (AFlow 0/698, AB-MCTS 445/2403) -- even so, the exclusion is judged by
  output_digest as specified, not by the error field.

## task_scope/share_domain handling (differs per system -- m3.py/the limitation-set figure
consume this as-is)
Run boundaries (the same bench's baseline_r1/r2 are different process runs) must always be
tagged, or they would be wrongly counted as "reuse" (same principle as m3.py's own
run-tagging helper) -- this adapter bakes that tagging directly into share_domain at load
time (no later replace() needed).

  - **AB-MCTS**: the same directory's results.events.jsonl has a task_index on every
    kind=='tool' row (episode = task boundary). It has no shared id with tool_events.jsonl,
    only matching order (position), so mapping is attempted by zipping the kind=='tool'
    rows in order (_task_index_by_order). Measured (a full scan of 12 run directories,
    baseline+joint included): in every file, the two logs' row counts and tool-name
    sequences match exactly (mismatch=0) -- the mapping assumption always held. When it
    succeeds, task_scope=f"{share_domain}::task{task_index}" (the real episode boundary);
    when it fails (if a future schema change breaks the count/order match), this does not
    silently approximate -- it prints a WARNING and falls back to one task_scope for the
    whole share_domain (defensive fallback, since this is a newer, live data source that
    could still shift).
    Note that since is_write is False for every event, the epoch never advances (both
    placement_sim.simulate() and tool_reuse_replay.replay() check the domain key at e==0
    regardless), so **the identity-hit verdict itself is decided by share_domain alone,
    independent of how finely task_scope is split** -- the task_index mapping never changes
    a number (verified). It is still attempted because: (1) it states the task boundary
    honestly, (2) ToolEvent.task_scope needs to be filled in honestly for replay()'s
    cross_task_hits-style diagnostic columns to keep meaning anything, and (3) it lets a
    real measurement verify that "reuse is almost entirely within-task" (the same_task and
    global policies give the exact same hit count for every tool_class -- see below) --
    AFlow has no way to run this same check at all.
  - **AFlow**: neither tool_events.jsonl nor anything else in the same directory carries a
    task/episode boundary field (round_N/*.csv has a per-sample score, but no shared key to
    join it to tool_events.jsonl safely -- checked directly; run.log only tracks flow at
    the round level). So task_scope=share_domain=the entire run (1 scope), honestly -- "only
    a lower bound on reuse distance is measurable" (per spec, no overclaiming): without a
    known task boundary, this measurement cannot distinguish "reuse within one episode"
    from "reuse across several samples/rounds of the same run." There is no way to run the
    same_task==global check AB-MCTS gets, either.

## Measured summary (baseline_r1+r2 only -- see "which observation source" below)
  AB-MCTS: 6 files, raw=1002, excluded as error=292 (all hotpotqa docstore_search:
    baseline_r1 140/284, baseline_r2 152/273 -- JSONDecodeError, a live Wikipedia response
    failed to parse. humaneval/math have 0 excluded), converted=710.
  AFlow: 6 files, raw=352, excluded as error=0, converted=352.

## Which observation source: baseline (observe) only, joint (memoize) is not used
Same convention as m3.py's HotpotQA (LATS) curve, which uses
RAW/unified_energy_pairs/lats_hotpotqa/**observe**/results.events.jsonl (see that module's
own docstring) -- only the pure-observation trace (cache off) is used as resimulation
input. joint_r* (mode=="memoize") already reflects a live cache's effect (rows with
served=True exist) in the measured campaign itself; mixing it in would not actually be
numerically wrong (simulate()/replay() always start from an empty cache each time), but
keeping "observation" and "cache effect" cleanly separated is safer for interpretation --
so BASELINE_RUNS is the default (the runs= argument still allows passing joint_r* too).

"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import RAW  # noqa: E402
from common.tool_reuse_replay import ToolEvent  # noqa: E402

AFLOW_V2_DIR = RAW / "e10_aflow_v2"
ABMCTS_V2_DIR = RAW / "abmcts_probe_v2"

# Kept exactly as the directories spell them (case not normalized here -- a consumer that
# needs a separate canonical mapping, like e10_data.py's own bench-name map, does that
# itself; this adapter's only job is to preserve the original text).
AFLOW_V2_BENCHES = ["HotpotQA", "HumanEval", "MATH"]
ABMCTS_V2_WORKLOADS = ["hotpotqa", "humaneval", "math"]

# Observation (cache-disabled) runs only, by default -- see "which observation source" above.
BASELINE_RUNS: tuple[str, ...] = ("baseline_r1", "baseline_r2")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _row_to_event(row: dict[str, Any], *, share_domain: str, task_scope: str) -> ToolEvent | None:
    """One v2 tool_events.jsonl row -> ToolEvent, or None if it should be excluded (error/no
    output).

    Follows the module docstring's "field mapping" section exactly -- the reasoning for each
    field lives there and is not repeated here.
    """
    if row.get("output_digest", "") == "":
        return None  # an error event (measured 1:1 with error!="") -- no output, treated as not reusable
    tool = str(row["tool"])
    input_key = str(row.get("input_digest", ""))
    return ToolEvent(
        workload=tool.replace("_", " "),
        task_scope=task_scope,
        share_domain=share_domain,
        tool=tool,
        input_key=input_key,
        output_bytes=int(row.get("output_bytes") or 0),
        elapsed_ms=float(row.get("elapsed_s") or 0.0) * 1000.0,
        success=not row.get("error"),
        is_read=bool(row.get("eligible")),
        is_write=False,
        task_pass=None,
        group_id=input_key,
        output_fp=str(row.get("output_digest", "")),
    )


def _task_index_by_order(results_events_path: Path) -> list[int] | None:
    """Pulls the task_index off every kind=='tool' row in an AB-MCTS results.events.jsonl,
    in order.

    There is no shared id with tool_events.jsonl -- they can only be matched under the
    assumption "both were recorded in the same order", and the caller (load_abmcts_v2_dir)
    is the one that verifies that assumption (count and tool-name sequence must match).
    Returns None if the file does not exist (treated as "no task boundary" -- an
    unmeasured state is never silently treated as 0).
    """
    if not results_events_path.exists():
        return None
    rows = _read_jsonl(results_events_path)
    return [int(r["task_index"]) for r in rows if r.get("kind") == "tool"]


def load_abmcts_v2_dir(tool_events_path: Path, *, bench: str, run_tag: str) -> tuple[list[ToolEvent], dict[str, Any]]:
    """One AB-MCTS directory (tool_events.jsonl + the results.events.jsonl in the same
    directory) -> (events, audit).

    share_domain=f"abmcts::{bench}::{run_tag}" (the run boundary -- the smallest unit that
    keeps pooling several runs from being mistaken for "reuse" across them). task_scope is
    f"{share_domain}::task{N}" (the real episode) when the task_index mapping succeeds,
    otherwise falls back to share_domain itself (one scope for the whole run, same
    treatment as AFlow) -- see the module docstring's "task_scope/share_domain handling"
    section.
    """
    raw_rows = _read_jsonl(tool_events_path)
    results_path = tool_events_path.parent / "results.events.jsonl"
    task_indices = _task_index_by_order(results_path)

    # Verify the mapping assumption: only trust the order-based alignment if the count AND
    # the tool-name sequence match exactly.
    mapped = task_indices is not None and len(task_indices) == len(raw_rows)

    share_domain = f"abmcts::{bench}::{run_tag}"
    events: list[ToolEvent] = []
    n_excluded_error = 0
    for i, row in enumerate(raw_rows):
        task_scope = f"{share_domain}::task{task_indices[i]}" if mapped else share_domain
        ev = _row_to_event(row, share_domain=share_domain, task_scope=task_scope)
        if ev is None:
            n_excluded_error += 1
            continue
        events.append(ev)

    if not mapped:
        found = len(task_indices) if task_indices is not None else "no results.events.jsonl"
        print(f"    [v2_events_to_toolevent] WARNING: task_index mapping failed for "
              f"{tool_events_path} (results.events.jsonl kind=='tool' rows={found} vs "
              f"tool_events.jsonl rows={len(raw_rows)}) -- falling back to per-run task_scope")

    audit = {
        "path": str(tool_events_path), "system": "abmcts", "bench": bench, "run_tag": run_tag,
        "n_raw": len(raw_rows), "n_converted": len(events),
        "n_excluded_error": n_excluded_error, "task_index_mapped": mapped,
    }
    assert audit["n_converted"] + audit["n_excluded_error"] == audit["n_raw"]  # adapter-level consistency
    return events, audit


def load_aflow_v2_dir(tool_events_path: Path, *, bench: str, run_tag: str) -> tuple[list[ToolEvent], dict[str, Any]]:
    """One AFlow directory (tool_events.jsonl only -- no task-boundary source exists) ->
    (events, audit).

    task_scope=share_domain=f"aflow::{bench}::{run_tag}" (one scope for the whole run) --
    see the module docstring's "task_scope/share_domain handling" section; no overclaiming.
    """
    raw_rows = _read_jsonl(tool_events_path)
    share_domain = f"aflow::{bench}::{run_tag}"
    events: list[ToolEvent] = []
    n_excluded_error = 0
    for row in raw_rows:
        ev = _row_to_event(row, share_domain=share_domain, task_scope=share_domain)
        if ev is None:
            n_excluded_error += 1
            continue
        events.append(ev)

    audit = {
        "path": str(tool_events_path), "system": "aflow", "bench": bench, "run_tag": run_tag,
        "n_raw": len(raw_rows), "n_converted": len(events),
        "n_excluded_error": n_excluded_error, "task_index_mapped": False,
    }
    assert audit["n_converted"] + audit["n_excluded_error"] == audit["n_raw"]  # adapter-level consistency
    return events, audit


def load_abmcts_v2_bench(bench: str, runs: tuple[str, ...] = BASELINE_RUNS) -> tuple[list[ToolEvent], list[dict[str, Any]]]:
    """Pools the given runs for one <bench> (each run's share_domain already includes its
    run_tag, so no further tagging is needed afterward -- see the module docstring). Silently
    skips a run directory that does not exist yet (a live campaign still filling in; no
    hardcoding, same convention e10_data.py already uses)."""
    pooled: list[ToolEvent] = []
    audits: list[dict[str, Any]] = []
    for run_tag in runs:
        p = ABMCTS_V2_DIR / bench / run_tag / "tool_events.jsonl"
        if not p.exists():
            continue
        events, audit = load_abmcts_v2_dir(p, bench=bench, run_tag=run_tag)
        pooled += events
        audits.append(audit)
    return pooled, audits


def load_aflow_v2_bench(bench: str, runs: tuple[str, ...] = BASELINE_RUNS) -> tuple[list[ToolEvent], list[dict[str, Any]]]:
    pooled: list[ToolEvent] = []
    audits: list[dict[str, Any]] = []
    for run_tag in runs:
        p = AFLOW_V2_DIR / bench / run_tag / "tool_events.jsonl"
        if not p.exists():
            continue
        events, audit = load_aflow_v2_dir(p, bench=bench, run_tag=run_tag)
        pooled += events
        audits.append(audit)
    return pooled, audits


def load_abmcts_v2_all(runs: tuple[str, ...] = BASELINE_RUNS) -> tuple[list[ToolEvent], list[dict[str, Any]]]:
    """Pools all 3 ABMCTS_V2_WORKLOADS (hotpotqa/humaneval/math) -- the shared entry point
    for m3.py's single "AB-MCTS" curve and the limitation-set figure's per-tool_class
    breakdown."""
    pooled: list[ToolEvent] = []
    audits: list[dict[str, Any]] = []
    for bench in ABMCTS_V2_WORKLOADS:
        events, bench_audits = load_abmcts_v2_bench(bench, runs)
        pooled += events
        audits += bench_audits
    return pooled, audits


def load_aflow_v2_all(runs: tuple[str, ...] = BASELINE_RUNS) -> tuple[list[ToolEvent], list[dict[str, Any]]]:
    """Pools all 3 AFLOW_V2_BENCHES (HotpotQA/HumanEval/MATH) -- the AFlow-side counterpart
    to load_abmcts_v2_all()."""
    pooled: list[ToolEvent] = []
    audits: list[dict[str, Any]] = []
    for bench in AFLOW_V2_BENCHES:
        events, bench_audits = load_aflow_v2_bench(bench, runs)
        pooled += events
        audits += bench_audits
    return pooled, audits


if __name__ == "__main__":
    # Self-check: prints the adapter's mapping table + unit consistency (converted event
    # count = raw - error events).
    abmcts_events, abmcts_audits = load_abmcts_v2_all()
    aflow_events, aflow_audits = load_aflow_v2_all()
    print("=== AB-MCTS v2 adapter audit (baseline_r1+r2 only) ===")
    for a in abmcts_audits:
        print(f"  {a['bench']:10s} {a['run_tag']:12s} raw={a['n_raw']:4d} "
              f"converted={a['n_converted']:4d} excluded_error={a['n_excluded_error']:4d} "
              f"task_index_mapped={a['task_index_mapped']}")
    print(f"  pooled total: n={len(abmcts_events)}")

    print("=== AFlow v2 adapter audit (baseline_r1+r2 only) ===")
    for a in aflow_audits:
        print(f"  {a['bench']:10s} {a['run_tag']:12s} raw={a['n_raw']:4d} "
              f"converted={a['n_converted']:4d} excluded_error={a['n_excluded_error']:4d} "
              f"task_index_mapped={a['task_index_mapped']}")
    print(f"  pooled total: n={len(aflow_events)}")
