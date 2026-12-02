#!/usr/bin/env python3
"""OIT (Object Identity Table) working-set profile per workflow/benchmark cell, for every
cell used in Fig. 9 (and the cells behind Figs. 3-7, 12 that this script reuses as sources).

Fix round 2 (coordinator review) changed, vs. the first version:
  1. All counts are now integers everywhere -- no fractional identity counts. For any cell
     with no verified per-task boundary, the reported per-task PEAK is the whole run's own
     raw (undeduped) call totals treated as one task: a true, provable upper bound (any real
     task is a SUBSET of the run, so its own identity count can never exceed the run's own
     total call count for that class) -- unlike a mean, which some real task typically
     exceeds. mean = round(total/n_tasks) is kept too, as a separate descriptive stat.
  2. AB-MCTS: abmcts_probe_v2's results.events.jsonl carries no input_digest, but the SAME
     run directory's tool_events.jsonl does, on every tool row. abm_joined() position-joins
     the two (equal row count + matching elapsed_s, asserted), the same method and the same
     validation experiments/05_validity_drift/sec6e_validity/web_wikipedia/st_web_within_task.py's abm_joined()/log_task_of() use for
     this exact pairing problem. All 3 AB-MCTS cells (hotpotqa/math/humaneval) now get exact
     tool identities and a real per-task split (humaneval's task_index split was previously
     distrusted by build_x5_benchmark_table_v2.py/Fig.4 as a CALL-COUNT distribution, a
     different question than whether it is a valid grouping key for identity dedup here).
  3. AB-MCTS/AFlow run two baseline reps as independent service instances, not one combined
     stream: shared_identities = max(rep) of that rep's OWN distinct shared-class pool (never
     a union/sum across reps), and live_peak_per_task = max over (rep, task) of that specific
     (rep, task)'s own identity count.
  4. live_peak_per_task is always max-over-tasks of a PER-TASK SUM (that same task's own
     task-scoped + shared-touched + response identities) -- never a sum of per-category
     maxima pulled from different tasks.
  5. tau_airline/tau_retail now use the historical vendor-trajectory stream (the same one
     experiments/02_reuse_e2e/scope/g3g5_identity_growth.py uses for Fig.9(a)'s pooled 752)
     as their PRIMARY source, split by domain; validate_tau_pooled_752() reproduces
     identity_growth.csv's own pooled number before the split, asserted at build time. The
     live 15-task tau_m1_timing campaign (this cell's primary source in fix-round 1) is kept
     as a notes-only cross-reference.
  6. Scope-class fallback chain, used when (benchmark, tool) has no tool_registry.py entry:
     results/raw/paper_figure_data/tool_determinism_spectrum.csv's own determinism_class for
     that tool name ("Pure lookup"/"Pure compute" -> shared; anything else -> task-scoped),
     THEN a conservative task-scoped default if neither source has ever seen the name. This
     is what makes AFlow's calculate_score/check_solution shared BY RULE (both are "Pure
     compute" in that CSV) instead of a cell-specific special case.
  Some cells also upgraded from "no verified per-task boundary" to a REAL recovered split:
  llmcompiler_hotpotqa, lats_math, lats_humaneval, llmcompiler_math all have an adjacent
  per-question "Latency: X sec" log whose running sum (offset by the stream's own first
  start_offset_s) reproduces each question's end-of-task timestamp -- the same method
  experiments/05_validity_drift/sec6e_validity/web_wikipedia/st_web_within_task.py's log_task_of() uses and validates -- and in every
  one of these 4 cases the log's own Latency-line count matches n_tasks exactly, so it is
  trusted. llmcompiler_humaneval's own log is split 9+1 across two files with no safe way to
  reconcile which rows belong to which of the 10 real tasks, so it is the only
  "no boundary" cell left; see its own notes column.

WHAT THIS COMPUTES (per cell: a (framework, workload) pair, e.g. react_hotpotqa)
============================================================================
The OIT holds one entry per *identity* -- 48 B/entry (16 B key digest + 16 B output
fingerprint + 16 B bookkeeping), imported as scope.g3g5_common.OIT_ENTRY_BYTES (not
redefined).

Two identity kinds:
  - Tool identity: (tool name, normalized input) of an external tool call, excluding
    finish/reset/join bookkeeping markers (and, for HumanEval cells, 'generate'/
    'generate_internal_tests' -- these mark the *already-counted* LLM call that produced a
    candidate solution, not a separate external resource; verified by event-order
    inspection, see external_resource_events()). The normalized input is the recorded
    input_digest field already present in every agentbench_object_trace_v1 event
    (unified_matrix_14b, e9_t0_matrix, swe_track, abmcts_probe_v2's tool_events.jsonl,
    e10_aflow_v2's tool_events.jsonl), or, for tau-bench, the historical ToolEvent's own
    input_key (canonical_json of the call's arguments, via common.tool_reuse_replay.load_tau()).
  - LLM response identity: (model, prompt messages, sampling params without seed). Every
    campaign here pins one model per run, so the model component is constant per cell and
    dropped; the prompt+params component is the schema's own `prompt_digest` field (+
    `request_params`, seed excluded though none of these campaigns ever record one) where
    that field exists, or a raw call COUNT (upper bound, no dedup credit) where it does not
    (abmcts_probe_v2, e10_aflow_v2's proxy_log.jsonl). Response identities are ALWAYS
    session(=task)-scoped (never shared across tasks, even if two tasks' prompts happened to
    collide) -- task spec's own framing, and physically sensible since each task's
    conversation grows from a different starting question.
  - KV-segment identities are explicitly OUT of scope here: their lifetime is bounded by the
    KV caches' own memory-based LRU (SGLang radix cache, LMCache), not by the OIT's
    entry-count bound, so counting them here would double-count a capacity question this
    script isn't answering.

Scope classes (which tool identities are "shared" vs "task-scoped"), scope_of():
  1. src/oit/tool_registry.py's REGISTRY, keyed by (benchmark, tool name), if that exact pair
     is registered: "pure" -> shared forever (simplecalc; humaneval execute/
     execute_internal_tests/evaluate_final_solution). "task" -> reused only within the one
     task instance that first made the call, never shared (docstore_search /
     llmcompiler_docstore_search web search; wolframalpha).
  2. Else, results/raw/paper_figure_data/tool_determinism_spectrum.csv's own
     determinism_class for that tool name: "Pure lookup"/"Pure compute" -> shared; every
     other class ("External service", "Corpus retrieval", "Stateful / mutating",
     "LLM-authored code", "LLM generate") -> task-scoped. This is where AFlow's
     calculate_score/check_solution (both "Pure compute") and AB-MCTS's
     execute_internal_tests/simplecalc/evaluate_final_solution fall out as shared BY RULE.
  3. Else (name seen by neither source) -> task-scoped, a conservative default (same
     "unknown treated conservatively" convention tool_registry.py's own module docstring
     states for its write-tool default).
  tau-bench reads are a separate, explicit rule (not run through scope_of()): shared-class
  only while unmodified -- epoch==0 at call time in that session (same state-epoch
  convention state_epoch.py / common.tool_reuse_replay.load_tau() already use); once a
  write bumps the epoch, later reads in that same session fall back to task-scoped only.
  SWE bash commands are ALL task-scoped (per-instance container/repo state, task spec) -- no
  shared class exists for SWE here, also not run through scope_of().

Per cell:
  n_tasks (real sessions/tasks observed); n_runs (independent service reps pooled -- 2 for
  AB-MCTS/AFlow, 1 otherwise); tool identities/task (mean,max), split task-scoped vs shared;
  response identities/task (mean,max); live_peak_per_task = max over tasks of (that SAME
  task's own task-scoped + shared-touched + response identities) = OIT size under task-end
  retirement, tasks run one at a time, tagged per_task_peak_kind ("exact" when every
  component is a verified-distinct count under a real per-task boundary, else
  "upper_bound"); shared_identities = that cell's shared-class tool-key pool size (global
  dedup over the whole run; for AB-MCTS/AFlow, max over the 2 independent reps of that one
  rep's own pool, NOT a union/sum across reps -- they are separate service instances),
  tagged shared_pool_kind; total_without_retirement = every distinct identity over the run if
  nothing is ever freed (task-scoped/response keys counted once PER TASK, since by
  construction they never recur in another task -- shared keys counted once, globally, using
  the same max-over-reps pool where relevant); bytes = 48 x count, for live_peak and total.
  Also: this cell's own max-over-tasks of raw LLM calls and tool calls (straight from
  results/processed/table1_benchmarks/bench_characterization_v2.csv, the same per-cell
  per-task segmentation Fig.4/Table I already validated) as a sanity upper bound -- identities
  can never exceed calls.

Sources: exactly the per-cell raw files
experiments/01_characterization/table1_benchmarks/build_x5_benchmark_table_v2.py (== Fig.4's
own sources) already reads -- imported for its path constants,
read_jsonl/last_run_segment/swe_events_by_key/tau_json_path/group_by_field/calls_* helpers,
and (for the 2 "sanity upper bound" columns, n_tasks cross-checks, and source-string reuse)
its own output CSV, never re-derived independently. tau-bench's historical-stream loader
(load_tau(), its ToolEvent scheme) is imported from common.tool_reuse_replay unmodified; the
per-session identity-growth replay (session_identity_counts()) is imported from
experiments/02_reuse_e2e/scope/g3g5_common.py unmodified, the exact machinery
g3g5_identity_growth.py itself uses for the pooled-752 number this script reproduces as a
build-time assertion (validate_tau_pooled_752()).

Run (no GPU/network/deps beyond matplotlib):
  ${PYTHON:-python} experiments/06_oit_scaling/fig09_oit_entries/oit_working_set.py
Writes results/processed/fig09_oit_entries/{oit_working_set.csv,oit_working_set.pdf,
oit_working_set.png} (honours TWINHASH_PROCESSED).

"""
from __future__ import annotations

import csv
import json
import re
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED, RAW, ROOT  # noqa: E402
from common.tool_reuse_replay import TAU_DIR, load_tau  # noqa: E402  (read-only; canonical tau historical loader)
from oit.tool_registry import REGISTRY  # noqa: E402  (read-only; (benchmark, tool) -> ToolSpec(scope=...); common.paths puts src/ on sys.path)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "02_reuse_e2e"))
from scope.g3g5_common import OIT_ENTRY_BYTES, session_identity_counts  # noqa: E402  (read-only)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_characterization" / "table1_benchmarks"))
import build_x5_benchmark_table_v2 as x5  # noqa: E402  (read-only sibling; Fig.4/Table I's own sources)

OUT_DIR = PROCESSED / "fig09_oit_entries"
CSV_PATH = OUT_DIR / "oit_working_set.csv"
PDF_PATH = OUT_DIR / "oit_working_set.pdf"
PNG_PATH = OUT_DIR / "oit_working_set.png"

DETERMINISM_SPECTRUM_CSV = RAW / "paper_figure_data" / "tool_determinism_spectrum.csv"
# A frozen reference value (tau_historical's pooled session-retirement peak), read-only here
# -- NOT this script's own output, so it is anchored under RAW (unaffected by
# TWINHASH_PROCESSED) rather than under OUT_DIR, the same reasoning as
# DETERMINISM_SPECTRUM_CSV above. A copy also lives at results/processed/fig09_oit_entries/
# identity_growth.csv as one of this figure's frozen CSVs; the two are the same content.
TAU_IDENTITY_GROWTH_CSV = RAW / "paper_figure_data" / "identity_growth.csv"
SHARED_DETERMINISM_CLASSES = {"Pure lookup", "Pure compute"}

# Two instrumentation layers sometimes log the SAME logical external call: an agent-visible
# wrapper name and a backend/resource name. Mapping a wrapper to its backend's canonical name
# lets scope lookups hit the SAME class either way; external_resource_events() separately
# decides, per cell, whether to keep or drop the wrapper-layer row (dropped only when the
# backend row is ALSO present, to avoid double counting one logical call as two identities --
# verified by hand: Calculator/simplecalc and WolframAlpha/wolframalpha pairs carry
# byte-identical input content, back-to-back event_ids).
TOOL_NAME_ALIASES = {
    "Calculator": "simplecalc",
    "WolframAlpha": "wolframalpha",
    "search": "docstore_search",            # ReAct/LATS Wikipedia action; object-layer row (if any) wins instead
    "lookup": "docstore_search",            # LLMCompiler's second Wikipedia action; no object-layer row ever exists for it
}
# Bookkeeping/non-resource markers excluded from tool-identity counting everywhere (task
# spec: "exclude finish/reset/join markers"). 'generate'/'generate_internal_tests' are added
# here too: verified by event-order inspection (react_humaneval, llmcompiler_humaneval_cell)
# that this row always immediately follows the LLM call that produced the candidate solution
# -- it marks that already-counted response, not a separate external resource; counting it
# as a tool identity would double-count the same work as both a response AND a tool identity.
TOOL_MARKER_NAMES = {"finish", "reset", "join", "generate", "generate_internal_tests"}

LATENCY_RE = re.compile(r"^Latency: ([\d.]+) sec", re.M)


_DETERMINISM_BY_TOOL: dict | None = None


def determinism_class_of(tool_name: str) -> str | None:
    global _DETERMINISM_BY_TOOL
    if _DETERMINISM_BY_TOOL is None:
        out = {}
        with DETERMINISM_SPECTRUM_CSV.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["row_kind"] != "tool_cell":
                    continue
                name, cls = r["tool"], r["determinism_class"]
                assert out.get(name, cls) == cls, f"tool_determinism_spectrum.csv: {name!r} has conflicting classes"
                out[name] = cls
        _DETERMINISM_BY_TOOL = out
    return _DETERMINISM_BY_TOOL.get(tool_name)


def scope_of(benchmark: str, tool_name: str) -> str:
    """REGISTRY first; else the paper's own determinism class (Pure lookup/Pure compute ->
    shared; everything else -> task-scoped); else a conservative task-scoped default. See
    module docstring's "Scope classes" section."""
    spec = REGISTRY.get((benchmark, tool_name))
    if spec is not None:
        return spec.scope
    cls = determinism_class_of(tool_name)
    if cls is not None:
        return "pure" if cls in SHARED_DETERMINISM_CLASSES else "task"
    return "task"


def _benchmark_of(cell: str) -> str:
    for b in ("hotpotqa", "math", "humaneval"):
        if b in cell:
            return b
    raise ValueError(f"cannot infer benchmark from cell name {cell!r}")


def _num(v):
    if v in (None, "", "n/a"):
        return None
    try:
        return int(v)
    except ValueError:
        return float(v)


_X5_ROWS: dict | None = None


def x5_row(cell: str) -> dict:
    global _X5_ROWS
    if _X5_ROWS is None:
        with x5.OUT_DIR.joinpath("bench_characterization_v2.csv").open(encoding="utf-8-sig") as f:
            _X5_ROWS = {r["cell"]: r for r in csv.DictReader(f)}
    return _X5_ROWS[cell]


# --------------------------------------------------------------------------- generic event helpers

def external_resource_events(events: list[dict]) -> list[dict]:
    """From one cell/task's chronological agentbench_object_trace_v1 event list, returns the
    external-resource-call events to use for identity extraction: every kind=='object' row
    (the P-Object runtime's own resource view -- present only for the HotpotQA docstore
    cells) plus every external kind=='tool' row (is_external_tool and not is_finish_or_reset,
    name not a marker), EXCLUDING a wrapper-layer name when its backend sibling is ALSO
    present among this same event list's tool-kind rows (see TOOL_NAME_ALIASES docstring)."""
    names_present = {e.get("name") for e in events if e.get("kind") == "tool"}
    exclude = {"search"}  # the object-layer docstore_search row (if present) already covers every "search" wrapper call
    if "simplecalc" in names_present:
        exclude.add("Calculator")
    if "wolframalpha" in names_present:
        exclude.add("WolframAlpha")
    out = []
    for e in events:
        if e.get("kind") == "object":
            out.append({"name": e["subtype"], "input_digest": e["input_digest"]})
        elif e.get("kind") == "tool" and e.get("is_external_tool") and not e.get("is_finish_or_reset"):
            name = e.get("name")
            if name in exclude or name in TOOL_MARKER_NAMES:
                continue
            out.append({"name": TOOL_NAME_ALIASES.get(name, name), "input_digest": e.get("input_digest")})
    return out


def response_key(e: dict) -> tuple:
    params = e.get("request_params") or {}
    items = sorted((k, v if isinstance(v, (str, int, float, bool, type(None))) else json.dumps(v, sort_keys=True))
                    for k, v in params.items() if k != "seed")
    return (e.get("prompt_digest"), tuple(items))


def bucket_by_finish_marker(events_chrono: list[dict]) -> list[list[dict]]:
    """Same task-boundary rule as build_x5_benchmark_table_v2.finish_marker_segments_with_tools
    (every ReAct trajectory ends with an Action: finish[...] call) but returns each task's
    actual event list rather than just an (llm_count, tool_count) pair -- needed here to pull
    out each task's own tool/response identities, not merely how many calls it made."""
    buckets, cur = [], []
    for e in events_chrono:
        cur.append(e)
        if e.get("kind") == "tool" and e.get("name") == "finish":
            buckets.append(cur)
            cur = []
    if cur:
        buckets.append(cur)
    return buckets


def bucket_by_field(events: list[dict], field: str) -> list[list[dict]]:
    buckets: dict = {}
    for e in events:
        k = e.get(field)
        if k is None:
            continue
        buckets.setdefault(k, []).append(e)
    return list(buckets.values())


def task_fn_from_latency_log(log_path: Path, events_for_timing: list[dict]):
    """Recovers each event's task index from a per-question 'Latency: X sec' log: questions
    run sequentially, so the running sum of latencies (offset by this stream's own first
    start_offset_s) reproduces each question's end-of-task timestamp -- same method
    experiments/05_validity_drift/sec6e_validity/web_wikipedia/st_web_within_task.py's log_task_of() uses and validates. Returns
    (task_fn, n_recovered) or None if the log doesn't exist / has no Latency lines; the
    caller is responsible for checking n_recovered against this cell's own n_tasks before
    trusting the split (see LATENCY_LOG_FOR_CELL callers)."""
    if not log_path.exists():
        return None
    lat = [float(x) for x in LATENCY_RE.findall(log_path.read_text(errors="replace"))]
    if not lat:
        return None
    t0 = min(float(e["start_offset_s"]) for e in events_for_timing)
    ends, acc = [], t0
    for x in lat:
        acc += x
        ends.append(acc)
    n = len(ends)
    return (lambda t, _ends=ends, _n=n: next((i for i, e in enumerate(_ends) if t <= e + 0.5), _n - 1)), n


def bucket_by_log(events: list[dict], task_fn, n_tasks: int) -> list[list[dict]]:
    buckets: list[list[dict]] = [[] for _ in range(n_tasks)]
    for e in events:
        buckets[task_fn(float(e["start_offset_s"]))].append(e)
    return buckets


# cell -> () -> Path of its adjacent per-question "Latency: X sec" log, for cells with no
# other verified per-task boundary. llmcompiler_humaneval is deliberately NOT here: its own
# log is split 9+1 across logs/llmcompiler_humaneval.log and smoke/smoke.log with no safe way
# to reconcile which rows belong to which of the 10 real tasks (checked by hand).
LATENCY_LOG_FOR_CELL = {
    "llmcompiler_hotpotqa": lambda: x5.UNIFIED_DIR / "logs_P_Object_observe" / "llmcompiler_hotpotqa.log",
    "lats_humaneval": lambda: x5.UNIFIED_DIR / "logs_P_Object_observe" / "lats_humaneval.log",
    "lats_math": lambda: x5.E9_DIR / "lats_math" / "baseline_r1" / "run.log",
    "llmcompiler_math": lambda: x5.LLMC_MATH_CELL_CSV.parent / "probe.log",
}


def task_bucket_identities(bucket: list[dict], benchmark: str) -> tuple[int, int, int]:
    """One task bucket -> (task_scoped_count, shared_count, response_count), each a count of
    DISTINCT identities touched within this bucket (shared-class dedup is correct per-bucket
    here regardless of whether another bucket also touches the same shared id -- what matters
    for a live-peak/per-task-touch count is only whether THIS task's execution needed it)."""
    task_scoped_ids, shared_ids = set(), set()
    for ev in external_resource_events(bucket):
        key = (ev["name"], ev["input_digest"])
        if scope_of(benchmark, ev["name"]) == "pure":
            shared_ids.add(key)
        else:
            task_scoped_ids.add(key)
    response_ids = {response_key(e) for e in bucket if e.get("kind") == "llm"}
    return len(task_scoped_ids), len(shared_ids), len(response_ids)


def global_shared_identities(all_events: list[dict], benchmark: str) -> set:
    return {
        (ev["name"], ev["input_digest"])
        for ev in external_resource_events(all_events)
        if scope_of(benchmark, ev["name"]) == "pure"
    }


# --------------------------------------------------------------------------- aggregation + row assembly

def _agg_segmented(per_task_ts: list[int], per_task_sh: list[int], per_task_rs: list[int]) -> dict:
    live_peaks = [a + b + c for a, b, c in zip(per_task_ts, per_task_sh, per_task_rs)]
    return dict(
        tool_task_scoped_mean=round(st.mean(per_task_ts)), tool_task_scoped_max=max(per_task_ts),
        tool_shared_mean=round(st.mean(per_task_sh)), tool_shared_max=max(per_task_sh),
        response_mean=round(st.mean(per_task_rs)), response_max=max(per_task_rs),
        live_peak_per_task=max(live_peaks),
        total_task_scoped=sum(per_task_ts), total_response=sum(per_task_rs),
    )


def _agg_whole_run_bound(total_ts: int, total_sh: int, total_rs: int, n_tasks: int) -> dict:
    """'Whole run treated as one task' upper bound, used only when no per-task boundary can
    be recovered at all: a real task is a SUBSET of the run, so its own identity count can
    never exceed the run's count for that class (distinct where the trace has digests, raw
    calls where it has none) -- a true, provable upper bound, unlike a mean (which some
    individual task typically exceeds)."""
    ts_mean, sh_mean, rs_mean = round(total_ts / n_tasks), round(total_sh / n_tasks), round(total_rs / n_tasks)
    return dict(
        tool_task_scoped_mean=ts_mean, tool_task_scoped_max=total_ts,
        tool_shared_mean=sh_mean, tool_shared_max=total_sh,
        response_mean=rs_mean, response_max=total_rs,
        live_peak_per_task=total_ts + total_sh + total_rs,
        total_task_scoped=total_ts, total_response=total_rs,
    )


def finalize(group: str, cell: str, workload: str, n_tasks: int, n_runs: int, agg: dict, shared_identities: int,
             peak_kind: str, shared_pool_kind: str, source: str, notes: str) -> dict:
    assert peak_kind in ("exact", "upper_bound") and shared_pool_kind in ("exact", "upper_bound")
    total_without_retirement = agg["total_task_scoped"] + shared_identities + agg["total_response"]
    row = x5_row(cell)
    max_llm = _num(row.get("llm_calls_per_task_max"))
    max_tool = _num(row.get("tool_calls_per_task_max"))
    return {
        "group": group, "cell": cell, "workload": workload, "n_tasks": n_tasks, "n_runs": n_runs,
        "tool_task_scoped_mean": agg["tool_task_scoped_mean"], "tool_task_scoped_max": agg["tool_task_scoped_max"],
        "tool_shared_mean": agg["tool_shared_mean"], "tool_shared_max": agg["tool_shared_max"],
        "response_mean": agg["response_mean"], "response_max": agg["response_max"],
        "live_peak_per_task": agg["live_peak_per_task"], "per_task_peak_kind": peak_kind,
        "oit_entry_bytes_assumption": OIT_ENTRY_BYTES,
        "live_peak_bytes": agg["live_peak_per_task"] * OIT_ENTRY_BYTES,
        "shared_identities": shared_identities, "shared_pool_kind": shared_pool_kind,
        "shared_identities_bytes": shared_identities * OIT_ENTRY_BYTES,
        "total_without_retirement": total_without_retirement,
        "total_without_retirement_bytes": total_without_retirement * OIT_ENTRY_BYTES,
        "max_llm_calls_per_task": max_llm if max_llm is not None else "n/a",
        "max_tool_calls_per_task": max_tool if max_tool is not None else "n/a",
        "source": source, "notes": notes,
    }


# --------------------------------------------------------------------------- react / llmcompiler / lats (agentbench schema)

NOTE_SEARCH_DEDUP = ("tool identity = object-layer docstore_search/llmcompiler_docstore_search input_digest where "
                      "present (the 'search' tool-kind wrapper is dropped as a duplicate of it); 'lookup' kept "
                      "directly (no object-layer twin); 'generate*'/finish markers excluded (see module docstring).")
NOTE_CALC_DEDUP = ("tool identity = the simplecalc/wolframalpha BACKEND row's input_digest where both wrapper "
                    "(Calculator/WolframAlpha) and backend rows exist for this cell (verified byte-identical "
                    "content, back-to-back event_ids -- same logical call at 2 instrumentation layers); the "
                    "Calculator wrapper is used directly, aliased to simplecalc's scope class, where no backend "
                    "row exists at all (react_math).")

# Cells with a REAL, already-verified per-task boundary (finish-marker chronological walk, or
# a non-constant sample_index field) -- see build_x5_benchmark_table_v2.py's own docstring.
REAL_SPLIT_KIND = {
    "react_hotpotqa": "finish_marker", "react_math": "finish_marker", "react_humaneval": "finish_marker",
    "lats_hotpotqa": "sample_index",
}


def build_agentbench_cell(group: str, cell: str, workload: str, events: list[dict]) -> dict:
    benchmark = _benchmark_of(cell)
    n_tasks = int(x5_row(cell)["n_tasks"])
    shared_identities = len(global_shared_identities(events, benchmark))
    dedup_note = NOTE_SEARCH_DEDUP if benchmark == "hotpotqa" else (NOTE_CALC_DEDUP if benchmark == "math" else
                                                                     "tool identity = execute/execute_internal_tests/"
                                                                     "evaluate_final_solution input_digest; "
                                                                     "'generate*'/finish markers excluded.")
    src = x5_row(cell)["calls_source_campaign"] + " (+ this schema's own input_digest/prompt_digest fields)"

    buckets, split_desc = None, ""
    real_kind = REAL_SPLIT_KIND.get(cell)
    if real_kind == "finish_marker":
        buckets = bucket_by_finish_marker(events)
        split_desc = "finish-marker boundary (same rule as Fig.4/x5)"
    elif real_kind == "sample_index":
        buckets = bucket_by_field(events, "sample_index")
        split_desc = "sample_index field (verified non-constant, same split Fig.4/x5 validated)"
    if buckets is not None:
        assert len(buckets) == n_tasks, f"{cell}: segmented into {len(buckets)} buckets, expected n_tasks={n_tasks}"
    elif cell in LATENCY_LOG_FOR_CELL:
        log_path = LATENCY_LOG_FOR_CELL[cell]()
        recovered = task_fn_from_latency_log(log_path, events)
        if recovered is not None:
            task_fn, n_recovered = recovered
            assert n_recovered == n_tasks, (
                f"{cell}: {log_path} has {n_recovered} Latency lines, expected n_tasks={n_tasks} "
                f"(not safely usable -- see LATENCY_LOG_FOR_CELL docstring)")
            buckets = bucket_by_log(events, task_fn, n_recovered)
            split_desc = (f"recovered from {log_path.relative_to(ROOT)}'s per-question Latency lines "
                           f"(running sum of latencies, offset by this stream's own first start_offset_s, "
                           f"reproduces each question's end-of-task timestamp -- same method "
                           f"experiments/05_validity_drift/sec6e_validity/web_wikipedia/st_web_within_task.py's log_task_of() uses and validates; "
                           f"{n_recovered}/{n_tasks} lines matched)")

    if buckets is not None:
        per_ts, per_sh, per_rs = zip(*(task_bucket_identities(b, benchmark) for b in buckets))
        agg = _agg_segmented(list(per_ts), list(per_sh), list(per_rs))
        notes = (f"EXACT: real per-task split ({split_desc}, {len(buckets)}/{n_tasks} tasks). {dedup_note} "
                 f"Response identity = llm prompt_digest, deduped within-task only (session-scoped, never shared "
                 f"across tasks).")
        return finalize(group, cell, workload, n_tasks, 1, agg, shared_identities, "exact", "exact", src, notes)

    # Whole run treated as one task: its distinct identities bound any single task's.
    total_ts, total_sh, total_rs = task_bucket_identities(events, benchmark)
    agg = _agg_whole_run_bound(total_ts, total_sh, total_rs, n_tasks)
    notes = (f"BOUND: no verified per-task boundary exists for this cell (same root cause as Fig.4/x5's own "
             f"llm_calls_per_task_max=n/a -- see module docstring for llmcompiler_humaneval's specific 9+1 log "
             f"split); live_peak_per_task = distinct task-scoped + shared + response identities of the whole run "
             f"treated as one task, a true upper bound (a real task is a subset of the run, so cannot exceed it), "
             f"NOT a mean (mean is reported separately: {agg['tool_task_scoped_mean']}/{agg['tool_shared_mean']}/"
             f"{agg['response_mean']} per task). {dedup_note} Shared-class identities ARE exact (global dedup "
             f"needs no task boundary): {shared_identities} distinct.")
    return finalize(group, cell, workload, n_tasks, 1, agg, shared_identities, "upper_bound", "exact", src, notes)


def load_events_for(cell: str) -> list[dict]:
    if cell == "react_math":
        return x5.last_run_segment(x5.read_jsonl(x5.E9_DIR / "react_math" / "baseline_r1" / "results.events.jsonl"))
    if cell == "lats_math":
        return x5.last_run_segment(x5.read_jsonl(x5.E9_DIR / "lats_math" / "baseline_r1" / "results.events.jsonl"))
    if cell == "llmcompiler_math":
        return x5.read_jsonl(x5.LLMC_MATH_CELL_CSV.parent / "P_Object_observe_raw.events.jsonl")
    if cell == "llmcompiler_humaneval":
        return x5.read_jsonl(x5.LLMC_HE_CELL_CSV.parent / "P_Object_observe_raw.events.jsonl")
    return [e for e in x5.read_jsonl(x5.UNIFIED_DIR / "P_Object_observe_raw.events.jsonl") if e.get("agent_key") == cell]


# --------------------------------------------------------------------------- SWE (mini-SWE, agentbench schema)

def build_swe_cell() -> dict:
    n_tasks_row = x5_row("swe_bench_lite")
    n_tasks = int(n_tasks_row["n_tasks"])
    by_key = x5.swe_events_by_key()
    assert len(by_key) == n_tasks
    keys = list(by_key)
    per_ts, per_sh, per_rs = [], [], []
    for evs in by_key.values():
        ts_ids = {(e["name"], e["input_digest"]) for e in evs
                  if e.get("kind") == "tool" and e.get("is_external_tool") and not e.get("is_finish_or_reset")
                  and e.get("name") not in TOOL_MARKER_NAMES}  # ALL task-scoped: no shared class for SWE (task spec)
        rs_ids = {response_key(e) for e in evs if e.get("kind") == "llm"}
        per_ts.append(len(ts_ids)); per_sh.append(0); per_rs.append(len(rs_ids))
    agg = _agg_segmented(per_ts, per_sh, per_rs)
    src = n_tasks_row["calls_source_campaign"] + " (+ this schema's own input_digest/prompt_digest fields)"
    peak_i = max(range(n_tasks), key=lambda i: per_ts[i] + per_sh[i] + per_rs[i])
    raw_bash = sum(1 for e in by_key[keys[peak_i]]
                   if e.get("kind") == "tool" and e.get("is_external_tool") and not e.get("is_finish_or_reset"))
    notes = (f"EXACT: real per-instance split (agent_key IS the SWE-bench instance id). All bash calls are "
             f"task-scoped (per-instance container/repo state, task spec) -- 0 shared-class tool identities by "
             f"construction. Response identity = llm prompt_digest, deduped within-instance only (bash commands "
             f"repeat far more than prompts do: live_peak's own worst instance, {keys[peak_i]}, dedupes "
             f"{raw_bash} raw bash calls down to {per_ts[peak_i]} distinct, but its {per_rs[peak_i]} LLM calls "
             f"each get a strictly-growing prompt, so none dedupe -- live_peak is dominated by accumulated "
             f"response identities, not leftover tool repeats).")
    return finalize("SWE", "swe_bench_lite", "SWE-Lite", n_tasks, 1, agg, 0, "exact", "exact", src, notes)


# --------------------------------------------------------------------------- AB-MCTS (digests via tool_events.jsonl)

def abm_joined(run_dir: Path) -> list[dict]:
    """AB-MCTS tool_events.jsonl rows with task_index attached, position-joined against
    results.events.jsonl's own kind=='tool' rows -- same method and same validation (equal
    row count + |elapsed_s diff|<1e-6) as experiments/05_validity_drift/sec6e_validity/web_wikipedia/st_web_within_task.py's
    abm_joined() uses for this exact pairing problem (results.events.jsonl has task_index but
    no input_digest; tool_events.jsonl has input_digest but no task_index)."""
    te = x5.read_jsonl(run_dir / "tool_events.jsonl")
    ev = [r for r in x5.read_jsonl(run_dir / "results.events.jsonl") if r.get("kind") == "tool"]
    assert len(te) == len(ev), (run_dir, len(te), len(ev))
    for a, b in zip(te, ev):
        assert abs(float(a.get("elapsed_s") or 0) - float(b.get("elapsed_s") or 0)) < 1e-6, run_dir
        a["task_index"] = b.get("task_index")
    return te


def build_abmcts_cell(workload_lower: str, workload_label: str) -> dict:
    cell = f"abmcts_{workload_lower}"
    benchmark = workload_lower
    src = (x5_row(cell)["calls_source_campaign"] + " + tool_events.jsonl input_digest, position-joined onto "
           "results.events.jsonl's kind=='tool' rows for task_index (equal row count + |elapsed_s diff|<1e-6 "
           "asserted per rep -- see abm_joined())")
    per_ts, per_sh, per_rs, rep_peak, rep_shared = [], [], [], [], []
    n_tasks_total = 0
    for rep in (1, 2):
        run_dir = x5.ABMCTS_DIR / workload_lower / f"baseline_r{rep}"
        joined = abm_joined(run_dir)
        raw_events = x5.read_jsonl(run_dir / "results.events.jsonl")
        llm_idx = x5.group_by_field(raw_events, "llm", "task_index")  # authoritative task set: every task makes >=1 llm call
        ts_sets = {k: set() for k in llm_idx}
        sh_sets = {k: set() for k in llm_idx}
        for e in joined:
            name = e.get("tool")
            if not name or name in TOOL_MARKER_NAMES:
                continue
            ti = e.get("task_index")
            if ti not in ts_sets:
                ts_sets[ti] = set(); sh_sets[ti] = set()
            canonical = TOOL_NAME_ALIASES.get(name, name)
            key = (canonical, e.get("input_digest"))
            (sh_sets if scope_of(benchmark, canonical) == "pure" else ts_sets)[ti].add(key)
        rep_shared_ids: set = set()
        for s in sh_sets.values():
            rep_shared_ids |= s
        rep_shared.append(len(rep_shared_ids))
        this_rep_peak = 0
        for k in llm_idx:
            ts_c, sh_c, rs_c = len(ts_sets[k]), len(sh_sets[k]), llm_idx[k]
            per_ts.append(ts_c); per_sh.append(sh_c); per_rs.append(rs_c)
            this_rep_peak = max(this_rep_peak, ts_c + sh_c + rs_c)
        rep_peak.append(this_rep_peak)
        n_tasks_total += len(llm_idx)
    shared_identities = max(rep_shared)  # reps are separate service runs: max, not union/sum, across reps
    agg = dict(
        tool_task_scoped_mean=round(st.mean(per_ts)), tool_task_scoped_max=max(per_ts),
        tool_shared_mean=round(st.mean(per_sh)), tool_shared_max=max(per_sh),
        response_mean=round(st.mean(per_rs)), response_max=max(per_rs),
        live_peak_per_task=max(rep_peak),  # max over (rep, task): computed per-rep first, then maxed across reps
        total_task_scoped=sum(per_ts), total_response=sum(per_rs),
    )
    notes = (f"Tool identities EXACT: real input_digest via tool_events.jsonl, position-joined onto "
             f"results.events.jsonl for task_index (join validated per rep: equal row count + matching "
             f"elapsed_s). Real per-task split ({n_tasks_total} (rep,task) pairs pooled across both baseline "
             f"reps). Response identities are a BOUND: this schema's llm rows carry no prompt content/digest at "
             f"all, so response count = raw llm calls for that task (no dedup credit) -- live_peak_per_task is "
             f"therefore an upper bound even though its tool component is exact. Reps are separate service runs: "
             f"shared_identities = max(rep1={rep_shared[0]}, rep2={rep_shared[1]}), NOT a union/pooled count; "
             f"live_peak likewise = max over (rep,task) (rep1 peak={rep_peak[0]}, rep2 peak={rep_peak[1]}), never "
             f"summed across reps.")
    return finalize("AB-MCTS", cell, workload_label, n_tasks_total, 2, agg, shared_identities,
                     "upper_bound", "exact", src, notes)


# --------------------------------------------------------------------------- AFlow

AFLOW_WORKLOAD_TO_BENCH = {v: k for k, v in x5.AFLOW_BENCH_TO_WORKLOAD.items()}


def build_aflow_cell(workload_lower: str, workload_label: str) -> dict:
    cell = f"aflow_{workload_lower}"
    bench = AFLOW_WORKLOAD_TO_BENCH[workload_lower]
    benchmark = workload_lower
    rep_shared, rep_ts, rep_llm, rep_peak = [], [], [], []
    n_tool_calls_seen = 0
    for rep in x5.AFLOW_POOLED_REPS:
        d = x5.AFLOW_DIR / bench / f"baseline_r{rep}"
        ts_ids, sh_ids = set(), set()
        for e in x5.read_jsonl(d / "tool_events.jsonl"):
            name = e.get("tool")
            if not name or name in TOOL_MARKER_NAMES:
                continue
            n_tool_calls_seen += 1
            key = (name, e.get("input_digest"))
            (sh_ids if scope_of(benchmark, name) == "pure" else ts_ids).add(key)
        llm_calls = len(x5.read_jsonl(d / "proxy_log.jsonl"))
        rep_shared.append(len(sh_ids)); rep_ts.append(len(ts_ids)); rep_llm.append(llm_calls)
        rep_peak.append(len(ts_ids) + len(sh_ids) + llm_calls)
    shared_identities = max(rep_shared)  # reps are separate service runs: max, not union/sum, across reps
    n_tasks = x5.AFLOW_VALIDATION_N
    total_ts, total_rs = sum(rep_ts), sum(rep_llm)
    agg = dict(
        tool_task_scoped_mean=round(total_ts / n_tasks), tool_task_scoped_max=max(rep_ts),
        tool_shared_mean=round(shared_identities / n_tasks), tool_shared_max=shared_identities,
        response_mean=round(total_rs / n_tasks), response_max=max(rep_llm),
        live_peak_per_task=max(rep_peak),  # max over reps of that rep's own (whole-run-as-one-task) total
        total_task_scoped=total_ts, total_response=total_rs,
    )
    src = (x5_row(cell)["calls_source_campaign"] + " + tool_events.jsonl input_digest "
           "(exact per-rep dedup; proxy_log.jsonl has no usable content for LLM-side identities, see notes)")
    notes = (f"Tool identities EXACT (real input_digest, deduped per rep -- all {n_tool_calls_seen} pooled tool "
             f"calls are local pure scorers, calculate_score/check_solution, classified shared BY RULE via "
             f"tool_determinism_spectrum.csv's 'Pure compute' class, not a special case -- so 0 task-scoped). No "
             f"per-task boundary exists (AFlow interleaves optimizer rounds over the validation set in one "
             f"trace, same limitation Fig.4/x5 documents), so live_peak_per_task treats each rep's WHOLE run as "
             f"one task (a true upper bound: a real task is a subset of its rep's run). Response identities are "
             f"a BOUND: proxy_log.jsonl rows are all cache_result=='disabled' with an empty key_sha256 in this "
             f"observe-mode campaign, so no prompt content/digest exists at all; response count = raw llm calls "
             f"(no dedup credit). Reps are separate service runs: shared_identities = max(rep1={rep_shared[0]}, "
             f"rep2={rep_shared[1]}); live_peak = max(rep1={rep_peak[0]}, rep2={rep_peak[1]}), never "
             f"summed/unioned across reps.")
    return finalize("AFlow", cell, workload_label, n_tasks, 2, agg, shared_identities,
                     "upper_bound", "exact", src, notes)


# --------------------------------------------------------------------------- tau-bench (historical vendor stream)

_TAU_HIST_EVENTS = None


def tau_historical_events() -> list:
    global _TAU_HIST_EVENTS
    if _TAU_HIST_EVENTS is None:
        _TAU_HIST_EVENTS = load_tau()
    return _TAU_HIST_EVENTS


_TAU_HIST_RESPONSE_COUNTS: dict | None = None


def tau_historical_response_counts() -> dict:
    """Per-session assistant-turn counts from the SAME historical trajectory files load_tau()
    reads, keyed by the identical task_scope string it builds (f"tau::{path.stem}::{traj_idx}").
    load_tau()'s own ToolEvents only carry tool-call turns, not plain-response assistant turns
    with no tool call, so this re-reads the raw JSON directly for that count."""
    global _TAU_HIST_RESPONSE_COUNTS
    if _TAU_HIST_RESPONSE_COUNTS is None:
        out = {}
        for path in sorted(TAU_DIR.glob("*.json")):
            for traj_idx, traj in enumerate(json.loads(path.read_text(encoding="utf-8"))):
                out[f"tau::{path.stem}::{traj_idx}"] = sum(1 for m in traj.get("traj", []) if m.get("role") == "assistant")
        _TAU_HIST_RESPONSE_COUNTS = out
    return _TAU_HIST_RESPONSE_COUNTS


def validate_tau_pooled_752() -> int:
    """Reproduces identity_growth.csv's (tau_historical, global) cumulative_identities_with_
    session_retirement_peak EXACTLY via scope.g3g5_common.session_identity_counts() -- the
    same machinery g3g5_identity_growth.py itself calls -- asserted before any per-domain
    split, so a mismatch fails loudly rather than silently diverging."""
    order, new_task, new_domain, _resident_fp = session_identity_counts(tau_historical_events(), "global")
    running_domain = peak = 0
    for s in order:
        running_domain += new_domain.get(s, 0)
        peak = max(peak, new_task.get(s, 0) + running_domain)
    with TAU_IDENTITY_GROWTH_CSV.open(encoding="utf-8-sig") as f:
        expected = next(int(r["cumulative_identities_with_session_retirement_peak"])
                         for r in csv.DictReader(f) if r["family"] == "tau_historical" and r["policy"] == "global")
    assert peak == expected, f"tau_historical pooled-peak reproduction mismatch: got {peak}, identity_growth.csv says {expected}"
    return peak


def tau_m1_timing_note(domain: str) -> str:
    """The live 15-task Fig.4-campaign numbers (tau_m1_timing), kept as a notes-only
    cross-reference now that the historical vendor-trajectory stream is this cell's primary
    source (per fix-round-2 instructions)."""
    data = json.loads(x5.tau_json_path(domain).read_text())
    total_llm = sum(sum(1 for m in e.get("traj", []) if m.get("role") == "assistant") for e in data)
    return (f"ALSO (15-task Fig.4-campaign live run, tau_m1_timing -- NOT this row's own source): "
            f"n_tasks={len(data)}, total agent-only LLM calls={total_llm}.")


def build_tau_cell(domain: str, workload_label: str) -> dict:
    cell = f"tau_{domain}"
    all_events = tau_historical_events()
    dom_events = [e for e in all_events if e.share_domain == f"tau::{domain}"]
    order, _new_task, new_domain, _resident_fp = session_identity_counts(dom_events, "global")
    shared_identities = sum(new_domain.values())  # this domain's shared-class pool over the full stream, file order

    by_session: dict = {}
    for e in dom_events:
        by_session.setdefault(e.task_scope, []).append(e)
    resp_counts = tau_historical_response_counts()

    per_ts, per_sh, per_rs = [], [], []
    for session in order:
        epoch = 0
        seen: set = set()
        ts = sh = 0
        for e in by_session[session]:
            if e.is_write:
                epoch += 1
                continue
            if not e.is_read:
                continue
            key = (e.tool, e.input_key, epoch)
            if key in seen:
                continue
            seen.add(key)
            if epoch == 0:
                sh += 1
            else:
                ts += 1
        per_ts.append(ts); per_sh.append(sh); per_rs.append(resp_counts.get(session, 0))

    agg = _agg_segmented(per_ts, per_sh, per_rs)
    n_tasks = len(order)
    src = (f"third_party/tau-bench/historical_trajectories/*.json (vendor GPT-4o/Claude-3.5-Sonnet "
           f"trajectories, same source experiments/02_reuse_e2e/scope/g3g5_identity_growth.py uses; loaded via "
           f"common.tool_reuse_replay.load_tau(), unmodified) -- {domain} only, {n_tasks} sessions in file order")
    notes = (f"EXACT: real per-session split ({n_tasks} {domain} sessions from the pooled 1,960-session "
             f"historical stream; pooled-peak reproduction of identity_growth.csv's tau_historical/global "
             f"cumulative_identities_with_session_retirement_peak=752 asserted at build time, see "
             f"validate_tau_pooled_752()). DB reads are shared-class only while unmodified (epoch==0 in that "
             f"session; is_read/is_write classification is load_tau()'s own TAU_READ_TOOLS-based one, reused "
             f"unmodified). Response identity = count of assistant turns from the same raw trajectory file "
             f"(strictly growing prompt per turn, so never dedupes within a session). Shared pool is this "
             f"domain's own distinct shared-class key count over the FULL stream in file order (not a per-rep "
             f"max -- there is one pooled historical stream here, not independent service reps). "
             f"{tau_m1_timing_note(domain)}")
    return finalize("tau-bench", cell, workload_label, n_tasks, 1, agg, shared_identities,
                     "exact", "exact", src, notes)


# --------------------------------------------------------------------------- assembly + CSV

CELL_SPECS = [
    ("tau-bench", "airline"), ("tau-bench", "retail"),
    ("SWE", "SWE-Lite"),
    ("ReAct", "HotpotQA"), ("ReAct", "MATH"), ("ReAct", "HumanEval"),
    ("LLMCompiler", "HotpotQA"), ("LLMCompiler", "MATH"), ("LLMCompiler", "HumanEval"),
    ("LATS", "HotpotQA"), ("LATS", "MATH"), ("LATS", "HumanEval"),
    ("AB-MCTS", "HotpotQA"), ("AB-MCTS", "MATH"), ("AB-MCTS", "HumanEval"),
    ("AFlow", "HotpotQA"), ("AFlow", "MATH"), ("AFlow", "HumanEval"),
]

FIELDNAMES = [
    "group", "cell", "workload", "n_tasks", "n_runs",
    "tool_task_scoped_mean", "tool_task_scoped_max", "tool_shared_mean", "tool_shared_max",
    "response_mean", "response_max",
    "live_peak_per_task", "per_task_peak_kind",
    "oit_entry_bytes_assumption", "live_peak_bytes",
    "shared_identities", "shared_pool_kind", "shared_identities_bytes",
    "total_without_retirement", "total_without_retirement_bytes",
    "max_llm_calls_per_task", "max_tool_calls_per_task",
    "source", "notes",
]

_WL_LOWER = {"HotpotQA": "hotpotqa", "MATH": "math", "HumanEval": "humaneval"}


def build_rows() -> list[dict]:
    validate_tau_pooled_752()  # fail loudly here, before any per-domain tau split is trusted
    rows = []
    for group, workload in CELL_SPECS:
        if group == "tau-bench":
            domain = "airline" if workload == "airline" else "retail"
            rows.append(build_tau_cell(domain, workload))
        elif group == "SWE":
            rows.append(build_swe_cell())
        elif group in ("ReAct", "LLMCompiler", "LATS"):
            prefix = {"ReAct": "react", "LLMCompiler": "llmcompiler", "LATS": "lats"}[group]
            cell = f"{prefix}_{_WL_LOWER[workload]}"
            rows.append(build_agentbench_cell(group, cell, workload, load_events_for(cell)))
        elif group == "AB-MCTS":
            rows.append(build_abmcts_cell(_WL_LOWER[workload], workload))
        elif group == "AFlow":
            rows.append(build_aflow_cell(_WL_LOWER[workload], workload))
        else:
            raise ValueError(group)
    return rows


def write_csv(rows: list[dict]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- figure

def _load_fonts():
    """Calibri Bold as in Fig. 9 (the authors' licensed copy in ~/.local/share/fonts/calibri, never copied
    into the repository), else Carlito Bold/Regular (metric-compatible), else Liberation Sans Bold."""
    import matplotlib.font_manager as fm
    calibri = Path.home() / ".local/share/fonts/calibri"
    if (calibri / "Calibri Bold.ttf").exists():
        fm.fontManager.addfont(str(calibri / "Calibri Bold.ttf"))
        p = fm.FontProperties(fname=str(calibri / "Calibri Bold.ttf"))
        return p, p.get_name()
    bold_path = HERE / "fonts" / "Carlito-Bold.ttf"
    reg_path = HERE / "fonts" / "Carlito-Regular.ttf"
    if bold_path.exists() and reg_path.exists():
        fm.fontManager.addfont(str(bold_path))
        fm.fontManager.addfont(str(reg_path))
        family = fm.FontProperties(fname=str(bold_path)).get_name()
        return fm.FontProperties(fname=str(bold_path)), family
    return fm.FontProperties(family="Liberation Sans", weight="bold"), "Liberation Sans"


def render_figure(rows: list[dict]) -> None:
    import math

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.lines as mlines
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    import matplotlib.transforms as mtransforms
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

    bold, family = _load_fonts()
    plt.rcParams["font.family"] = family
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42  # embed TrueType, not Type 3 (IEEE PDF checks flag Type 3)

    def F(size):
        p = bold.copy(); p.set_size(size); return p

    GRAY_BG, BLUE_BG = "#f2f2f2", "#d2e5f2"
    BLACK, BLUE, GRID = "#000000", "#1a76ba", "#888888"
    SEARCH_GROUPS = {"LATS", "AB-MCTS", "AFlow"}
    GROUP_LABEL = {"tau-bench": "τ-bench"}  # Greek tau, matching Fig. 9's spelling

    n = len(rows)
    x = list(range(n))
    black_vals = [r["live_peak_per_task"] for r in rows]
    blue_vals = [r["shared_identities"] for r in rows]
    black_bound = [r["per_task_peak_kind"] == "upper_bound" for r in rows]
    blue_bound = [r["shared_pool_kind"] == "upper_bound" for r in rows]

    FIG_W, FIG_H = 3.48, 1.80
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    width = 0.45  # the two bars of a group touch and fill 90% of the slot, as in Fig. 9

    group_spans = []
    gi = 0
    while gi < n:
        g = rows[gi]["group"]
        gj = gi
        while gj < n and rows[gj]["group"] == g:
            gj += 1
        group_spans.append((g, gi, gj - 1))
        gi = gj
    for g, lo, hi in group_spans:
        color = BLUE_BG if g in SEARCH_GROUPS else GRAY_BG
        ax.axvspan(lo - 0.5, hi + 0.5, color=color, zorder=0)

    def draw_bars(xs, vals, color, is_bound):
        bars = ax.bar(xs, [max(v, 0) for v in vals], width, color=color, edgecolor="black",
                       linewidth=0.4, zorder=3)
        for rect, bound in zip(bars, is_bound):
            if bound:
                ax.bar([rect.get_x() + rect.get_width() / 2], [rect.get_height()], width,
                       facecolor="none", edgecolor="white", hatch="////", linewidth=0, zorder=3.5)
        return bars

    bars_black = draw_bars([i - width / 2 for i in x], black_vals, BLACK, black_bound)
    bars_blue = draw_bars([i + width / 2 for i in x], blue_vals, BLUE, blue_bound)

    ax.set_yscale("log")
    ax.set_ylim(1, 1e5)
    ax.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000, 10000, 100000]))
    ax.yaxis.set_major_formatter(FixedFormatter(["1", "10", "100", "1K", "10K", "100K"]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", which="major", linestyle="--", linewidth=0.4, color=GRID, zorder=0.5)
    ax.set_axisbelow(False)

    bound_line = 65536
    ax.axhline(bound_line, color="#c0392b", linestyle="--", linewidth=0.8, zorder=4)
    ax.text(n - 0.65, bound_line * 0.62, "Default bound: 64K entries (3 MB)", color="#c0392b",
             fontproperties=F(5.8), ha="right", va="top", zorder=5)

    def fmt_val(v: int, bound: bool) -> str:
        s = f"{int(round(v)):,}"
        return f"≤{s}" if bound else s

    # Inside-bar labels sit a little higher for the black series and a little lower for the
    # blue one: when a group's two values are nearly equal (e.g. LATS HumanEval's 22/21),
    # placing both at the exact same fraction of their own bar's height puts the two labels
    # side by side at the same y, and at this width/font size they visually merge ("2221").
    # The two fixed offsets keep each label inside its own bar while staggering them apart.
    series_offset = {"black": -0.11, "blue": -0.24}
    for series, bars, vals, bounds in (("black", bars_black, black_vals, black_bound),
                                        ("blue", bars_blue, blue_vals, blue_bound)):
        for rect, v, bound in zip(bars, vals, bounds):
            xpos = rect.get_x() + rect.get_width() / 2
            if v <= 0:
                ax.text(xpos, 1.2, "0", ha="center", va="bottom", fontproperties=F(5.8), color="black", zorder=6)
                continue
            label = fmt_val(v, bound)
            decades = math.log10(max(v, 1))
            rotate = len(label) >= 3
            # Upper-bound bars are already visually marked by the white hatch -- a white
            # label on top of that hatch is close to unreadable, so those always sit above
            # in black instead, regardless of how much of the bar's height they could
            # otherwise fit inside.
            fits_inside = (not bound) and decades >= 0.5
            if fits_inside:
                ax.text(xpos, v * 10 ** series_offset[series], label, ha="center", va="top",
                        fontproperties=F(5.8), color="white", zorder=6, rotation=90 if rotate else 0)
            else:
                ax.text(xpos, v * 1.3, label, ha="center", va="bottom", fontproperties=F(5.8),
                        color="black", zorder=6, rotation=90 if rotate else 0)

    ax.set_xlim(-0.5, n - 0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([r["workload"] for r in rows], rotation=90, fontproperties=F(6.6))
    ax.tick_params(axis="x", length=0, pad=2)
    for lbl in ax.get_yticklabels():
        lbl.set_fontproperties(F(6.6))

    ax.set_ylabel("OIT entries", fontproperties=F(6.8), rotation=90, labelpad=2)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(0.7)

    hatch_proxy = mpatches.Patch(facecolor="black", edgecolor="white", hatch="////", linewidth=0.4)
    legend = ax.legend(
        [bars_black, bars_blue, hatch_proxy],
        ["Per-task peak", "Shared across tasks", "Upper bound"],
        loc="upper left", frameon=True, fontsize=6.2, handlelength=1.0, handleheight=0.8,
        borderpad=0.25, labelspacing=0.15, bbox_to_anchor=(0.004, 0.93), prop=F(6.2),
    )
    legend.get_frame().set_edgecolor("black")
    legend.get_frame().set_linewidth(0.5)

    axes_top, axes_bottom, axes_left, axes_right = 0.975, 0.37, 0.135, 0.996
    fig.subplots_adjust(left=axes_left, right=axes_right, top=axes_top, bottom=axes_bottom)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tick_bboxes = [t.get_window_extent(renderer) for t in ax.get_xticklabels()]
    lowest_bottom_px = min(b.y0 for b in tick_bboxes)
    inv = fig.transFigure.inverted()
    _, label_y_fig = inv.transform((0, lowest_bottom_px))
    label_y_fig -= 0.015
    # The two narrow left groups (2 and 1 cells) sit close; nudge their labels apart a little.
    label_nudge = {"SWE": 0.32}
    for g, lo, hi in group_spans:
        xdata_mid = (lo + hi) / 2.0 + label_nudge.get(g, 0.0)
        xdisp, _ = ax.transData.transform((xdata_mid, 0))
        xfig, _ = inv.transform((xdisp, 0))
        fig.text(xfig, label_y_fig, GROUP_LABEL.get(g, g), ha="center", va="top", fontproperties=F(6.6))

    # As in Fig. 9: gray group separators inside the plot only, and the black left/right
    # frame continuing down through the label block.
    for _, lo, _hi in group_spans[1:]:
        ax.axvline(lo - 0.5, color=GRID, lw=0.5, zorder=1)
    blended = mtransforms.blended_transform_factory(ax.transData, fig.transFigure)
    sep_bottom_fig = max(label_y_fig - 0.03, 0.01)
    for xb in (-0.5, n - 0.5):
        fig.add_artist(mlines.Line2D([xb, xb], [sep_bottom_fig, axes_bottom], transform=blended,
                                     color="black", lw=0.7, clip_on=False))

    # Nothing may stick out of the fixed paper-size canvas (the y-axis title used to be clipped).
    fig_box = fig.bbox
    for artist in [ax.yaxis.label, *ax.get_yticklabels(), *fig.texts]:
        b = artist.get_window_extent(renderer)
        assert b.x0 >= fig_box.x0 and b.x1 <= fig_box.x1 and b.y0 >= fig_box.y0, f"clipped: {artist}"

    fig.savefig(PDF_PATH)
    fig.savefig(PNG_PATH, dpi=600)
    plt.close(fig)


def rows_from_csv() -> list[dict]:
    with CSV_PATH.open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["live_peak_per_task"] = int(float(r["live_peak_per_task"]))
        r["shared_identities"] = int(float(r["shared_identities"]))
    return rows


def main() -> None:
    if "--render-only" in sys.argv:
        render_figure(rows_from_csv())
        print(f"Wrote {PDF_PATH}")
        print(f"Wrote {PNG_PATH}")
        return
    rows = build_rows()
    write_csv(rows)
    print(f"Wrote {CSV_PATH} ({len(rows)} rows)")
    render_figure(rows)
    print(f"Wrote {PDF_PATH}")
    print(f"Wrote {PNG_PATH}")


if __name__ == "__main__":
    main()
