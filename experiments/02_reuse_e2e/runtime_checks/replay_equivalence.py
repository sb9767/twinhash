#!/usr/bin/env python3
"""Offline equivalence check: does the revised OITRuntime reproduce the
same hit/miss decisions as the original PObjectRuntime, replaying recorded
HotpotQA P-Object call sequences from real (already-run) AgentBench /
AB-MCTS logs?

Read-only against everything outside this repo's own src/: the ORIGINAL
PObjectRuntime (scripts/p_object_runtime.py) is imported straight from
THIRD_PARTY/AgentBench/scripts (never copied, never modified here -- it is
captured as-is in src/integration/patches/AgentBench.patch), and the
recorded event logs under RAW/ are only ever opened for reading. Nothing
this script does writes into either of those trees; its only output is
PROCESSED/runtime_checks/replay_equivalence.csv (and stdout) (plus two
small scratch files under TEMP, see below).

Per event we only know the recorded digest, not the original tool input, so
the digest string itself stands in as input_obj: identical digests always
serialize to identical keys and different digests to different keys, which is
all lookup()'s hit/miss decision needs from "the input".

Both runtimes run in mode="observe" (hit/miss is computed exactly like
memoize; only serving+reuse are suppressed) and commit a placeholder output
right after every miss -- exactly what the real harnesses do
(commit(lookup, real_output) immediately after a miss).

Two-process design, and why: the original and this repo's copy of
sw_exact_runtime_ext both compile a pybind11 class literally named
"ExactRuntimeState" under the extension name "sw_exact_runtime_ext".
pybind11's type registry is process-wide, so loading BOTH compiled .so files
into one process ("original" then "new", or vice versa) raises "generic_type:
type ... is already registered" on the second one, regardless of caching --
this is a native-extension limitation, not a bug in either runtime. So this
script always re-execs itself once per side (--role original / --role new),
each of which imports and constructs ONLY that one runtime class and writes
its per-event hit/miss sequence to a small JSON scratch file; the orchestrator
(no --role, plain sys.argv) then loads both, replays the plan a third time
itself (pure Python, no extension needed) purely to recover the recorded_hit
values, and does the actual comparison.

Sources:
  1. RAW/hotpot_observe_reflag/P_Object_observe_reflag.events.jsonl
     kind=="object" events from the original AgentBench probe run (react/
     lats/llmcompiler policies all wrote into this one file). Grouped by
     agent_key (each is a separate original process run => its own fresh
     PObjectRuntime), ordered within a group by start_offset_s.

     react_hotpotqa/llmcompiler_hotpotqa's task_id can't come from
     sample_key/sample_index the way lats_hotpotqa's does: the original
     probe only ever called STATE.begin_sample via HotpotWikiEnv.reset,
     which only LATS reaches (fixed for the live harness going forward, in
     agentbench_probe.py's _install_sample_boundary_patches -- but that
     fix can't retroactively repair this already-recorded run), so both
     fields are constant ("", 0) for every one of their events. Recovered
     instead from that run's own console log (.../{agent_key}.log), which
     prints one "Latency: X sec" line per question, in order, questions
     running strictly sequentially: the cumulative sum of latencies,
     starting at that agent's first event, reproduces the run's own
     timeline (checked against the last event's end_offset_s to within
     ~0.02s -- print-rounding noise). See
     _task_boundaries_from_log/_assign_task_index below.
  2. RAW/{abmcts_probe,abmcts_probe_v2}/hotpotqa/baseline_r*/
     tool_events.jsonl, joined by position with that same directory's
     results.events.jsonl kind=="tool" rows (which carry task_index). Only
     baseline_r* directories that actually have a tool_events.jsonl are used
     (it was backfilled for a subset of reruns; see abmcts_probe.py's own
     comments on record_tool_event).

Expected result: new_only_hit is 0 everywhere (the new runtime must never
hit where the original wouldn't -- task-scoping can only turn some of the
original's hits into misses, never the reverse). original_only_hit is the
one intended behavior change (task-scoped web reuse): 0 for lats_hotpotqa
and react_hotpotqa, 3 for llmcompiler_hotpotqa (all three are the literal
search term "$2", an unresolved LLMCompiler plan variable, repeated across
4 different recovered tasks -- 1 first-seen hit would be wrong too, but
that's a miss; 3 later repeats are the original's global reuse showing
up), 0 for every abmcts_probe/hotpotqa baseline except baseline_r5 where it
is exactly 1 (the original's global reuse crosses from task 1 into task 4
for one repeated query, digest prefix f581bc42...).
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import re
import subprocess
import sys
import types
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED, RAW, ROOT, THIRD_PARTY  # noqa: E402

RESULTS_DIR = PROCESSED / "runtime_checks"
SCRATCH_DIR = ROOT / "temp" / "replay_equivalence_scratch"
ORIGINAL_SCRIPTS_DIR = THIRD_PARTY / "AgentBench" / "scripts"
# Holds the frozen pre-revision native sources + a minimal load_extension()
# loader -- see original_runtime/sw_runtime_exact/README.md in this directory.
ORIGINAL_RUNTIME_DIR = Path(__file__).resolve().parent / "original_runtime"

Event = dict[str, Any]
GroupEvents = dict[str, list[Event]]
PlanEvent = dict[str, Any]  # {"tool": str, "digest": str, "task_id": str, "recorded_hit": bool | None}
Plan = dict[str, list[PlanEvent]]  # "{source}::{group}" -> normalized events


def _to_bool(value: Any) -> bool:
    """Some recorded logs may carry hit/verified as real JSON booleans, others
    (e.g. anything round-tripped through a CSV) as the strings "True"/"False"."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


# agent_key -> its own run's console log, for the task-boundary recovery
# described in the module docstring. Only agents whose sample_key/
# sample_index are constant in the recording need this (lats_hotpotqa's are
# real, from the original probe's own HotpotWikiEnv.reset hook).
_RECOVERABLE_LOGS = {
    "llmcompiler_hotpotqa": RAW / "hotpot_observe_reflag" / "llmcompiler_hotpotqa.log",
    "react_hotpotqa": RAW / "hotpot_observe_reflag" / "react_hotpotqa.log",
}
_LATENCY_RE = re.compile(r"Latency:\s*([0-9.]+)\s*sec")


def _load_latencies(log_path: Path) -> list[float]:
    latencies: list[float] = []
    with log_path.open(encoding="utf-8") as f:
        for line in f:
            m = _LATENCY_RE.search(line)
            if m:
                latencies.append(float(m.group(1)))
    return latencies


def _task_boundaries_from_log(all_events_for_agent: list[Event], log_path: Path) -> list[float]:
    """Cumulative end-offset per question: base = that agent's earliest event
    of ANY kind (not just kind=="object" -- the first thing to happen is
    usually an LLM call, before any tool call), plus the running sum of the
    log's per-question latencies, in order."""
    latencies = _load_latencies(log_path)
    base = min(float(e["start_offset_s"]) for e in all_events_for_agent)
    cum_ends: list[float] = []
    running = base
    for latency in latencies:
        running += latency
        cum_ends.append(running)
    return cum_ends


def _assign_task_index(start_offset_s: float, cum_ends: list[float], grace_s: float = 0.5) -> int:
    """First task whose recovered end boundary (plus a small grace window for
    print-rounding/boundary jitter) is still at or after this event's start."""
    for k, end_k in enumerate(cum_ends):
        if start_offset_s <= end_k + grace_s:
            return k
    return len(cum_ends) - 1


def load_source1_groups(*, verbose: bool = False) -> GroupEvents:
    path = RAW / "hotpot_observe_reflag" / "P_Object_observe_reflag.events.jsonl"
    by_agent_all: GroupEvents = defaultdict(list)  # every kind, needed for the log-based recovery below
    by_agent_object: GroupEvents = defaultdict(list)  # kind=="object" only, what actually gets replayed
    with path.open(encoding="utf-8") as f:
        for line in f:
            event = json.loads(line)
            agent_key = str(event.get("agent_key", ""))
            by_agent_all[agent_key].append(event)
            if event.get("kind") == "object":
                by_agent_object[agent_key].append(event)

    for agent_key, log_path in _RECOVERABLE_LOGS.items():
        if agent_key not in by_agent_object or not log_path.exists():
            continue
        cum_ends = _task_boundaries_from_log(by_agent_all[agent_key], log_path)
        for event in by_agent_object[agent_key]:
            event["task_id_override"] = str(_assign_task_index(float(event["start_offset_s"]), cum_ends))
        if verbose:
            print(
                f"[replay_equivalence] hotpot_observe_reflag/{agent_key}: sample_key/"
                f"sample_index are constant in this recording; recovered "
                f"{len(cum_ends)} question boundaries from "
                f"{log_path.relative_to(RAW)} instead and reassigned task_id "
                f"for all {len(by_agent_object[agent_key])} of its events."
            )

    for events in by_agent_object.values():
        events.sort(key=lambda e: float(e.get("start_offset_s", 0.0)))
    return dict(by_agent_object)


def load_source2_groups() -> GroupEvents:
    groups: GroupEvents = {}
    roots = [
        RAW / "abmcts_probe_v2" / "hotpotqa",
        RAW / "abmcts_probe" / "hotpotqa",
    ]
    for root in roots:
        if not root.exists():
            continue
        for baseline_dir in sorted(root.glob("baseline_r*")):
            tool_events_path = baseline_dir / "tool_events.jsonl"
            results_events_path = baseline_dir / "results.events.jsonl"
            if not tool_events_path.exists() or not results_events_path.exists():
                continue  # tool_events.jsonl was backfilled only for some reruns

            with tool_events_path.open(encoding="utf-8") as f:
                tool_events = [json.loads(line) for line in f]
            with results_events_path.open(encoding="utf-8") as f:
                all_events = [json.loads(line) for line in f]
            tool_rows = [e for e in all_events if e.get("kind") == "tool"]

            if len(tool_events) != len(tool_rows):
                raise ValueError(
                    f"{baseline_dir}: length mismatch: tool_events.jsonl has "
                    f"{len(tool_events)} rows, results.events.jsonl kind==tool has "
                    f"{len(tool_rows)} rows -- positional join assumption broke."
                )

            merged: list[Event] = []
            for tool_event, tool_row in zip(tool_events, tool_rows):
                if abs(float(tool_event.get("elapsed_s", 0.0)) - float(tool_row.get("elapsed_s", 0.0))) > 1e-6:
                    raise ValueError(
                        f"{baseline_dir}: elapsed_s mismatch between tool_events.jsonl "
                        f"and results.events.jsonl at a positionally-joined row -- "
                        f"the two files are not aligned the way this script assumes."
                    )
                merged.append({**tool_event, "task_index": tool_row.get("task_index")})

            groups[str(baseline_dir.relative_to(RAW))] = merged
    return groups


# (source label, group-loader, tool, digest, task_id, recorded_hit) -- all
# pure functions of the raw JSON, no runtime/extension dependency, so both
# --role subprocesses and the orchestrator reproduce the exact same plan.
def _source_specs(
    *, verbose: bool
) -> list[
    tuple[
        str,
        Callable[[], GroupEvents],
        Callable[[Event], str],
        Callable[[Event], Optional[str]],
        Callable[[Event], str],
        Callable[[Event], Optional[bool]],
    ]
]:
    return [
        (
            "hotpot_observe_reflag",
            lambda: load_source1_groups(verbose=verbose),
            lambda e: str(e.get("subtype", "")),
            lambda e: e.get("input_digest") or e.get("p_object_digest"),
            # task_id_override (see load_source1_groups) wins when present
            # (react/llmcompiler); lats_hotpotqa has no override and keeps
            # using its own real sample_key.
            lambda e: e.get("task_id_override") or str(e.get("sample_key") or e.get("sample_index", 0)),
            lambda e: _to_bool(e["p_object_hit"]) if "p_object_hit" in e else None,
        ),
        (
            "abmcts_probe",
            load_source2_groups,
            lambda e: str(e.get("tool", "")),
            lambda e: e.get("input_digest"),
            lambda e: str(e.get("task_index")),
            lambda e: _to_bool(e["hit"]) if "hit" in e else None,
        ),
    ]


def build_plan(*, verbose: bool = False) -> Plan:
    plan: Plan = {}
    for source, load_groups, tool_of, digest_of, task_id_of, recorded_hit_of in _source_specs(verbose=verbose):
        for group_name, events in sorted(load_groups().items()):
            normalized: list[PlanEvent] = []
            for event in events:
                tool = tool_of(event)
                digest = digest_of(event)
                if not tool or not digest:
                    continue
                normalized.append(
                    {
                        "tool": tool,
                        "digest": digest,
                        "task_id": task_id_of(event),
                        "recorded_hit": recorded_hit_of(event),
                    }
                )
            plan[f"{source}::{group_name}"] = normalized
    return plan


def _preload_real_tools_package() -> None:
    """Work around an unrelated, pre-existing environment issue: this
    machine's user site-packages happen to contain a third-party tools.py
    (a plain module, for some unrelated "vizex/vizexdf" package). Python only
    falls back to building a PEP 420 namespace package for a bare `tools` when
    NO real module/package named `tools` exists ANYWHERE on sys.path, so that
    file wins over this directory's own tools/ (a namespace package pointed at
    original_runtime/) regardless of sys.path order -- which breaks the
    ORIGINAL p_object_runtime.py's own `from tools.run_sw_exact_runtime_extension_bench
    import load_extension`. Pre-populating sys.modules["tools"] with a
    namespace-style package object pointed at ORIGINAL_RUNTIME_DIR (before the
    original module executes) makes that import resolve correctly, without
    touching the original file or this machine's site-packages.
    """
    existing = sys.modules.get("tools")
    if existing is not None and getattr(existing, "__path__", None):
        return
    tools_pkg = types.ModuleType("tools")
    tools_pkg.__path__ = [str(ORIGINAL_RUNTIME_DIR)]
    sys.modules["tools"] = tools_pkg


def _memoize_load_extension(module: types.ModuleType) -> None:
    """Patch module.load_extension (in place, on the already-loaded module
    object) to build/load the native extension only once per process.

    compute_hits() constructs one fresh runtime instance PER GROUP within a
    single --role subprocess (mirroring the real harnesses, which each
    construct exactly one per process, just replayed here group-by-group),
    and each runtime's __init__ calls load_extension() every time. torch's own
    extension loader doesn't skip re-importing an unchanged, already-built
    .so within the same process -- and pybind11's type registry is
    process-wide, so a second import of the same .so raises "generic_type:
    type ... is already registered". Caching the FIRST load_extension()
    result and handing that back on every later call is fine here because
    the runtime only ever uses it to build a fresh ExactRuntimeState
    (capacity) per instance, never anything reload-sensitive.
    """
    original_load_extension = module.load_extension
    cache: dict[str, Any] = {}

    @functools.wraps(original_load_extension)
    def cached_load_extension(verbose: bool = False):
        if "ext" not in cache:
            cache["ext"] = original_load_extension(verbose=verbose)
        return cache["ext"]

    module.load_extension = cached_load_extension


def _load_original_p_object_runtime_class():
    """Load the ORIGINAL p_object_runtime.py under its own module-cache name
    (both this file and oit/runtime.py define similarly-named runtime
    classes; loading the original by explicit file path, under a distinct
    module name, avoids any import-cache ambiguity). __file__ on the loaded
    module is the original's real path (under THIRD_PARTY/AgentBench/scripts,
    via src/integration/patches/AgentBench.patch), so its own internal
    sys.path hack resolves relative to wherever that checkout actually sits --
    harmless either way, since _preload_real_tools_package() above already
    makes its `from tools.run_sw_exact_runtime_extension_bench import
    load_extension` resolve correctly regardless of what that hack computes."""
    import importlib.util

    _preload_real_tools_package()
    spec = importlib.util.spec_from_file_location(
        "original_p_object_runtime", ORIGINAL_SCRIPTS_DIR / "p_object_runtime.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclass's own machinery looks itself up here
    if str(ORIGINAL_SCRIPTS_DIR) not in sys.path:
        sys.path.append(str(ORIGINAL_SCRIPTS_DIR))
    spec.loader.exec_module(module)
    _memoize_load_extension(module)
    return module.PObjectRuntime


def _load_new_runtime_class():
    import importlib

    module = importlib.import_module("oit.runtime")
    _memoize_load_extension(module)
    return module.OITRuntime


def compute_hits(runtime_cls: Any, plan: Plan, *, pass_task_id: bool) -> dict[str, list[bool]]:
    """Fresh runtime per group (mirroring one original harness process run: a
    fresh runtime instance is constructed exactly once per process there)."""
    out: dict[str, list[bool]] = {}
    for group_key, events in plan.items():
        runtime = runtime_cls("observe")
        hits: list[bool] = []
        for event in events:
            if pass_task_id:
                lookup = runtime.lookup("hotpotqa", event["tool"], event["digest"], task_id=event["task_id"])
            else:
                lookup = runtime.lookup("hotpotqa", event["tool"], event["digest"])
            if not lookup.hit:
                runtime.commit(lookup, "replay-marker")
            hits.append(bool(lookup.hit))
        out[group_key] = hits
    return out


def run_role(role: str) -> int:
    plan = build_plan()
    if role == "original":
        runtime_cls = _load_original_p_object_runtime_class()
        hits = compute_hits(runtime_cls, plan, pass_task_id=False)
    elif role == "new":
        runtime_cls = _load_new_runtime_class()
        hits = compute_hits(runtime_cls, plan, pass_task_id=True)
    else:
        raise ValueError(f"unknown role: {role}")
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SCRATCH_DIR / f"_replay_hits_{role}.json"
    out_path.write_text(json.dumps(hits), encoding="utf-8")
    return 0


FIELDNAMES = [
    "source",
    "group",
    "events",
    "both_hit",
    "both_miss",
    "original_only_hit",
    "new_only_hit",
    "original_matches_recorded",
    "original_mismatches_recorded",
]


def run_orchestrator() -> int:
    this_script = str(Path(__file__).resolve())
    for role in ("original", "new"):
        subprocess.run([sys.executable, this_script, "--role", role], check=True, cwd=str(ROOT))

    plan = build_plan(verbose=True)  # prints which rows had their task_id recovered from a .log
    original_hits = json.loads((SCRATCH_DIR / "_replay_hits_original.json").read_text(encoding="utf-8"))
    new_hits = json.loads((SCRATCH_DIR / "_replay_hits_new.json").read_text(encoding="utf-8"))

    rows: list[dict[str, Any]] = []
    for group_key, events in plan.items():
        source, group_name = group_key.split("::", 1)
        o_hits = original_hits[group_key]
        n_hits = new_hits[group_key]
        assert len(o_hits) == len(events) == len(n_hits), group_key

        stats = {
            "events": 0,
            "both_hit": 0,
            "both_miss": 0,
            "original_only_hit": 0,
            "new_only_hit": 0,
            "original_matches_recorded": 0,
            "original_mismatches_recorded": 0,
        }
        for event, o_hit, n_hit in zip(events, o_hits, n_hits):
            stats["events"] += 1
            if o_hit and n_hit:
                stats["both_hit"] += 1
            elif not o_hit and not n_hit:
                stats["both_miss"] += 1
            elif o_hit and not n_hit:
                stats["original_only_hit"] += 1
            else:
                stats["new_only_hit"] += 1

            recorded_hit = event["recorded_hit"]
            if recorded_hit is not None:
                if o_hit == recorded_hit:
                    stats["original_matches_recorded"] += 1
                else:
                    stats["original_mismatches_recorded"] += 1
        rows.append({"source": source, "group": group_name, **stats})

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS_DIR / "replay_equivalence.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out_csv}")

    totals = {k: 0 for k in FIELDNAMES if k not in ("source", "group")}
    for row in rows:
        agreement = f"{row['original_matches_recorded']}/{row['original_matches_recorded'] + row['original_mismatches_recorded']}"
        print(
            f"[{row['source']}/{row['group']}] events={row['events']} both_hit={row['both_hit']} "
            f"both_miss={row['both_miss']} original_only_hit={row['original_only_hit']} "
            f"new_only_hit={row['new_only_hit']} original_vs_recorded={agreement}"
        )
        for k in totals:
            totals[k] += row[k]

    total_agreement_denominator = totals["original_matches_recorded"] + totals["original_mismatches_recorded"]
    total_agreement = f"{totals['original_matches_recorded']}/{total_agreement_denominator}"
    print(
        f"[TOTAL] events={totals['events']} both_hit={totals['both_hit']} both_miss={totals['both_miss']} "
        f"original_only_hit={totals['original_only_hit']} new_only_hit={totals['new_only_hit']} "
        f"original_vs_recorded={total_agreement}"
    )
    if totals["new_only_hit"] != 0:
        print(
            "WARNING: expected new_only_hit == 0 everywhere (the new runtime must "
            "never hit where the original wouldn't)."
        )

    # Scratch files from the two --role subprocesses; the CSV above is the
    # only artifact this script is meant to leave behind.
    (SCRATCH_DIR / "_replay_hits_original.json").unlink(missing_ok=True)
    (SCRATCH_DIR / "_replay_hits_new.json").unlink(missing_ok=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=["original", "new"], default=None)
    args = parser.parse_args()
    if args.role is not None:
        return run_role(args.role)
    return run_orchestrator()


if __name__ == "__main__":
    raise SystemExit(main())
