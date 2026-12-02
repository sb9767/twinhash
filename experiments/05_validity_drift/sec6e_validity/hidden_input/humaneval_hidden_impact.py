#!/usr/bin/env python3
"""Impact of the hidden-input-key bug on the argument-only-key HumanEval numbers (HPCA'27
#1288). Offline analysis over existing traces only -- no GPU, no new runs.

THE BUG
============================================================================
An argument-only memoizer keys a tool call by its own call ARGUMENTS only. Three HumanEval
tools' real behavior also depends on state the key never sees ("hidden" input):
  - LATS `execute_internal_tests` (AgentBench src/agents/LATS/humaneval/task.py's
    execute_internal(func_impl, tests)): `tests` is a closure variable, not a call
    argument -- the memoizer only ever sees `func_impl`. LATS's MCTS loop regenerates
    tests every iteration (search.py's `tests_i = self.task.generate_internal_tests(...)`
    inside the `for it in range(self.config.iterations)` loop), so inside ONE task the
    same `func_impl` can legitimately be scored against different tests at different
    points in the search. Hidden = the output_digest of the most recently preceding
    `generate_internal_tests` call IN THE SAME TASK.
  - LATS/AB-MCTS `evaluate_final_solution` (task.py's evaluate_final(entry_point,
    func_impl, test)): `entry_point`/`test` are closures too -- the memoizer only sees
    `func_impl`. These never change within a task (one HumanEval problem per task), so
    hidden = the task id itself: a hit is wrong (collided) iff the creator call's task
    differs from the current call's task.
  - `execute` (ExecutorTool, src/tools/humaneval_tools/coding_tools.py, used by ReAct/
    LLMCompiler): `self.tests_i` is an instance attribute, not a call argument. Both
    harnesses set it exactly once per sample (`exe.tests_i = gen.invoke(query)` in
    run_react.py/run_llmcompiler.py, right before that sample's agent loop starts) --
    the very same `gen`/"generate" tool call this repo's own instrumentation already logs
    once per task. Hidden = the output_digest of that sample's own "generate" call
    (equivalently: which sample/task this call belongs to).
  - AB-MCTS's own port of `execute_internal_tests` (src/integration/
    abmcts_probe.py)
    deliberately does NOT port LATS's per-iteration regeneration (its own comment says
    so explicitly): it lazily generates tests once and caches them for the rest of that
    task. Hidden = the task id, same as evaluate_final_solution.

So for every one of these 4 (cell, tool) pairs, a "hit" under the argument-only key -- (tool,
input_digest), globally, matching how tool_registry.py's "pure" scope already treats these
4 tools in oit_working_set.py/audit_impact.py -- is either:
  - "consistent": the hit's hidden state matches its creator's hidden state (the cached
    value really does apply here; a legitimate, correct hit), or
  - "collided": hidden differs (the cached value does NOT apply; serving it would have been
    silently wrong -- this is the bug's actual cost).

METHOD
============================================================================
Every per-cell/task-segmentation primitive is imported from 06_oit_scaling's
oit_working_set.py (REAL_SPLIT_KIND, bucket_by_finish_marker/bucket_by_field,
LATENCY_LOG_FOR_CELL/task_fn_from_latency_log, abm_joined, load_events_for, x5_row, the x5
module it wraps) -- never copied, never modified, exactly like audit_impact.py already does.
task_ids_for_events() below is new glue that replays oit_working_set's OWN cell->segmentation
decision (same branches, same functions) to get a flat per-event task-id array aligned to a
chronological event list, which none of oit_working_set's own functions needed to return (it
only ever needed bucketed lists). bucket_by_marker() generalizes
oit_working_set.bucket_by_finish_marker()'s chronological-walk algorithm to an arbitrary
terminal-tool name, needed because LATS HumanEval has no "finish" tool at all (its own
terminal marker, once/task, is "evaluate_final_solution") and because every *live* arm
(cache/joint/t3only_r*) needs its own from-scratch segmentation (oit_working_set's
LATENCY_LOG_FOR_CELL only ever pointed at the single observe-mode source it was built for).

Per source:
  - OBSERVE (every call really executes -- real digests everywhere): used both to validate
    the hidden-state model (identical (tool, key, hidden) must give identical output_digest
    -- anything else means the model is still missing some hidden factor) and to compute the
    argument-only/consistent/collided split via straight replay.
      LATS/ReAct HumanEval: unified_matrix_14b/P_Object_observe_raw.events.jsonl.
      LLMCompiler HumanEval: llmcompiler_humaneval_cell/P_Object_observe_raw.events.jsonl.
      AB-MCTS HumanEval: abmcts_probe_v2/humaneval/baseline_r{1,2}/tool_events.jsonl,
        position-joined onto results.events.jsonl for task_index via oit_working_set's own
        abm_joined() -- exactly as audit_impact.py already does for this cell.
  - LIVE/memoize arms (a real cache decided what to serve): RAW/e9_t0_matrix/
    <cell>/{cache,t3only,joint}_r*/results.events.jsonl for LATS/ReAct/LLMCompiler (same
    schema, own p_object_reused flag = "was this call actually served from cache"); AB-MCTS
    has no e9_t0_matrix entry at all (checked: the directory doesn't exist) -- its own live
    arm is abmcts_probe_v2/humaneval/joint_r{1,2}/tool_events.jsonl (mode:"memoize", own
    `served` flag), used instead; flagged explicitly, this is a deviation from the literal
    "e9_t0_matrix/<cell>/..." source path for every cell.
  A served hit's "collided" status is always a HIDDEN-state comparison against its own
  creator (the earlier, non-served call in the SAME run that actually executed that key) --
  never an output-digest re-check, since a served row's own recorded output IS the creator's
  cached value by construction in these schemas, not an independent re-verification.

Fig.9/Fig.11 reproduction: read the frozen CSVs' own basis/stat_basis text first (several of
these numbers are themselves frozen/hardcoded "e1"-campaign constants in
paper_figs/build_layer_saving_tables.py, pooling reps that no longer all exist on disk, e.g.
AB-MCTS's "5 reps" also drawing on RAW/abmcts_probe/humaneval/baseline_r1..5, which this
module's own source list above does not name) -- recompute what the basis text says to the
extent the named files exist, and say exactly which gap is a real reproduction (same formula,
same files) vs. a sourcing difference (same formula, different/missing reps) rather than
silently forcing a match.

Outputs: PROCESSED/sec6e_validity/hidden_input/{per_run.csv,per_cell.csv,per_task_quality.csv}.
Run: ${PYTHON:-python} experiments/05_validity_drift/sec6e_validity/hidden_input/humaneval_hidden_impact.py
"""
from __future__ import annotations

import csv
import re
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE.parents[2]))  # experiments/
from common.paths import PROCESSED, RAW  # noqa: E402

sys.path.insert(0, str(HERE.parents[2] / "06_oit_scaling" / "fig09_oit_entries"))
import oit_working_set as ow  # noqa: E402  (read-only; every segmentation/loader primitive is imported, not copied)

OUT_DIR = PROCESSED / "sec6e_validity" / "hidden_input"
PER_RUN_CSV = OUT_DIR / "per_run.csv"
PER_CELL_CSV = OUT_DIR / "per_cell.csv"
PER_TASK_QUALITY_CSV = OUT_DIR / "per_task_quality.csv"

E9 = RAW / "e9_t0_matrix"
ABMCTS_V2 = RAW / "abmcts_probe_v2" / "humaneval"
ABMCTS_V1 = RAW / "abmcts_probe" / "humaneval"  # cross-check only

# (cell, tool) -> hidden rule. "task" = the task id itself. "recent_generate" = the most
# recently preceding generate/generate_internal_tests call's output_digest, same task.
HIDDEN_RULE = {
    ("lats_humaneval", "execute_internal_tests"): "recent_generate",
    ("lats_humaneval", "evaluate_final_solution"): "task",
    ("abmcts_humaneval", "execute_internal_tests"): "task",
    ("abmcts_humaneval", "evaluate_final_solution"): "task",
    ("react_humaneval", "execute"): "recent_generate",
    ("llmcompiler_humaneval", "execute"): "recent_generate",
}
GENERATE_NAMES = {"generate", "generate_internal_tests"}
AFFECTED_TOOLS = {"execute_internal_tests", "evaluate_final_solution", "execute"}


# --------------------------------------------------------------------------- segmentation glue

def task_ids_for_events(cell: str, events: list[dict]) -> list[int]:
    """Per-event task id, aligned to `events`' own order -- replays oit_working_set's OWN
    per-cell segmentation decision (REAL_SPLIT_KIND -> LATENCY_LOG_FOR_CELL -> none), just
    returning a flat id array instead of bucketed lists (which is all oit_working_set itself
    ever needed)."""
    real_kind = ow.REAL_SPLIT_KIND.get(cell)
    if real_kind == "finish_marker":
        buckets = ow.bucket_by_finish_marker(events)
    elif real_kind == "sample_index":
        buckets = ow.bucket_by_field(events, "sample_index")
    elif cell in ow.LATENCY_LOG_FOR_CELL:
        recovered = ow.task_fn_from_latency_log(ow.LATENCY_LOG_FOR_CELL[cell](), events)
        if recovered is None:
            return [0] * len(events)
        task_fn, _n = recovered
        return [task_fn(float(e["start_offset_s"])) for e in events]
    else:
        return [0] * len(events)
    id_of = {}
    for i, bucket in enumerate(buckets):
        for e in bucket:
            id_of[id(e)] = i
    return [id_of.get(id(e), -1) for e in events]


def bucket_by_marker(events: list[dict], marker_name: str) -> list[list[dict]]:
    """Generalizes oit_working_set.bucket_by_finish_marker()'s algorithm (chronological walk,
    close a task right after its terminal tool call) to an arbitrary marker tool name --
    needed because LATS HumanEval has no "finish" tool at all; its own once-per-task terminal
    call is "evaluate_final_solution". Used only for LIVE arms, which have no
    LATENCY_LOG_FOR_CELL entry of their own (that dict only ever pointed at the single
    observe-mode source oit_working_set.py was built for)."""
    buckets, cur = [], []
    for e in events:
        cur.append(e)
        if e.get("kind") == "tool" and e.get("name") == marker_name:
            buckets.append(cur)
            cur = []
    if cur:
        buckets.append(cur)
    return buckets


def task_ids_by_marker(events: list[dict], marker_name: str) -> list[int]:
    buckets = bucket_by_marker(events, marker_name)
    id_of = {}
    for i, b in enumerate(buckets):
        for e in b:
            id_of[id(e)] = i
    return [id_of.get(id(e), -1) for e in events]


# --------------------------------------------------------------------------- call record model

class Call:
    __slots__ = ("task", "tool", "key", "hidden", "digest", "elapsed_s", "served", "ok", "raw")

    def __init__(self, task, tool, key, hidden, digest, elapsed_s, served, ok, raw=None):
        self.task, self.tool, self.key, self.hidden = task, tool, key, hidden
        self.digest, self.elapsed_s, self.served, self.ok, self.raw = digest, elapsed_s, served, ok, raw


# --------------------------------------------------------------------------- generic per-call extraction (agentbench schema)

def agentbench_calls(cell: str, events: list[dict], task_ids: list[int]) -> list[Call]:
    """events: FULL chronological stream for one run (observe OR live), already including
    llm/tool/object kinds -- task_ids: per-event task id, same length/order. Builds Call
    records for AFFECTED_TOOLS only (execute_internal_tests/evaluate_final_solution/execute),
    using this schema's own input_digest/output_digest/p_object_reused fields directly. For
    'recent_generate'-rule tools, a single chronological pass tracks the most recently seen
    generate*/output_digest per task (generate*/execute* calls are already interleaved in
    `events` in real time order, so this one pass is exact -- no realignment needed)."""
    calls: list[Call] = []
    last_generate_digest_by_task: dict[int, str] = {}
    for e, task in zip(events, task_ids):
        if e.get("kind") != "tool" or not e.get("is_external_tool") or e.get("is_finish_or_reset"):
            continue
        name = e.get("name")
        if name in GENERATE_NAMES:
            last_generate_digest_by_task[task] = e.get("output_digest") or ""
            continue
        if name not in AFFECTED_TOOLS:
            continue
        rule = HIDDEN_RULE[(cell, name)]
        hidden = task if rule == "task" else last_generate_digest_by_task.get(task)
        digest = e.get("output_digest") or ""
        calls.append(Call(task, name, e.get("input_digest"), hidden, digest,
                           e.get("elapsed_s"), bool(e.get("p_object_reused")), bool(digest), raw=e))
    return calls


# --------------------------------------------------------------------------- AB-MCTS extraction

def abmcts_calls(run_dir: Path) -> list[Call]:
    joined = ow.abm_joined(run_dir)  # attaches task_index; tool/input_digest/output_digest/served/error
    calls = []
    for e in joined:
        name = e.get("tool")
        if name not in AFFECTED_TOOLS:
            continue
        task = e.get("task_index")
        digest = e.get("output_digest") or ""
        ok = bool(digest) and not e.get("error")
        calls.append(Call(task, name, e.get("input_digest"), task, digest,
                           e.get("elapsed_s"), bool(e.get("served")), ok, raw=e))
    return calls


# --------------------------------------------------------------------------- classification + validation

def classify(calls: list[Call]) -> None:
    """Walks `calls` (already in chronological order) once, setting on each raw dict (via a
    parallel list this function returns) hit/consistent/collided status against the argument-only
    key = (tool, key), globally -- the same "pure"-class, whole-run-shared treatment
    tool_registry.py/oit_working_set.scope_of() already give these 4 tools. A non-served call
    that is itself a hit does not overwrite the creator (the creator is whoever FIRST executed
    this key for real -- a served call, by construction, did not execute)."""
    creator: dict[tuple, tuple] = {}  # (tool,key) -> (task, hidden, digest)
    results = []
    for c in calls:
        prior = creator.get((c.tool, c.key))
        is_hit = prior is not None
        consistent = (c.hidden == prior[1]) if is_hit else None
        results.append(dict(hit=is_hit, consistent=consistent, collided=(is_hit and not consistent),
                             creator_task=prior[0] if is_hit else None, creator_digest=prior[2] if is_hit else None))
        if c.ok and not c.served and (c.tool, c.key) not in creator:
            creator[(c.tool, c.key)] = (c.task, c.hidden, c.digest)
    return results


def validate_hidden_model(calls: list[Call]) -> list[str]:
    """Observe-mode only: identical (tool, key, hidden) must give identical output_digest --
    every call here really executed, so this directly checks whether the hidden model above
    is sufficient. Returns violation descriptions (empty = model holds)."""
    seen: dict[tuple, str] = {}
    violations = []
    for c in calls:
        k = (c.tool, c.key, c.hidden)
        if k in seen:
            if seen[k] != c.digest:
                violations.append(f"tool={c.tool} key={c.key} hidden={c.hidden}: digest {seen[k]} vs {c.digest}")
        else:
            seen[k] = c.digest
    return violations


# --------------------------------------------------------------------------- per-task pass/fail

def pass_fail_by_marker(events: list[dict], task_ids: list[int], marker_name: str, pass_pred) -> dict[int, bool]:
    out = {}
    for e, t in zip(events, task_ids):
        if e.get("kind") == "tool" and e.get("name") == marker_name:
            out[t] = pass_pred(str(e.get("output_preview") or ""))
    return out


PASS_PRED = {
    "lats_humaneval": ("evaluate_final_solution", lambda s: s.strip().strip('"').lower() == "true"),
    "react_humaneval": ("finish", lambda s: "Answer: True" in s),
    "llmcompiler_humaneval": ("finish", lambda s: "Answer: True" in s),
}


# --------------------------------------------------------------------------- per-cell sources

def glob_live_dirs(cell: str) -> list[tuple[str, Path]]:
    base = E9 / cell
    if not base.exists():
        return []
    out = []
    for arm_dir in sorted(base.glob("*_r[0-9]*")):
        arm = re.sub(r"_r\d+$", "", arm_dir.name)
        if arm not in ("cache", "joint", "t3only"):
            continue
        if (arm_dir / "results.events.jsonl").exists():
            out.append((f"{arm}_{arm_dir.name.rsplit('_', 1)[-1]}", arm_dir))
    return out


def live_calls_agentbench(cell: str, run_dir: Path) -> tuple[list[Call], list[dict], list[int]]:
    events = ow.x5.read_jsonl(run_dir / "results.events.jsonl")
    marker = "evaluate_final_solution" if cell == "lats_humaneval" else "finish"
    task_ids = task_ids_by_marker(events, marker)
    return agentbench_calls(cell, events, task_ids), events, task_ids


def elapsed_mean_executed(calls: list[Call], cls: list[dict], tool: str) -> float:
    vals = [c.elapsed_s for c, r in zip(calls, cls) if c.tool == tool and not r["hit"] and c.elapsed_s is not None]
    return st.mean(vals) if vals else 0.0


def pooled_eligible_hit_ratio(event_lists: list[list[dict]], name_filter: set | None, agent_key: str | None) -> dict:
    """Reproduces paper_figs/build_layer_saving_tables.py's own
    unified_tool_share()/v2_tool_share() formula (Sigma elapsed(hit)/Sigma elapsed(eligible),
    using this schema's own p_object_eligible/p_object_hit flags -- not this script's own
    replay) directly from named files, for cross-checking the argument-only Fig.9/11 numbers.
    Written fresh here (not imported) since build_layer_saving_tables.py is a sibling tool,
    not one of oit_working_set.py/audit_impact.py's own loaders."""
    es = hs = 0.0
    en = hn = 0
    for events in event_lists:
        for e in events:
            if e.get("kind") != "tool":
                continue
            if agent_key and e.get("agent_key") != agent_key:
                continue
            if name_filter and e.get("name") not in name_filter:
                continue
            if not e.get("p_object_eligible"):
                continue
            t = float(e.get("elapsed_s") or 0.0)
            en += 1
            es += t
            if e.get("p_object_hit"):
                hn += 1
                hs += t
    return dict(pct=(100.0 * hs / es if es > 0 else 0.0), n_eligible=en, n_hit=hn, elapsed_eligible=es, elapsed_hit=hs)


def collided_time_estimate(calls: list[Call], cls: list[dict]) -> tuple[float, str]:
    """Tool time the collided SERVED hits replaced: creator's own elapsed_s (the one real
    execution that produced the value being wrongly reused) -- the most direct estimate
    available, preferred over a same-run tool-mean fallback (used only when a creator's own
    elapsed_s is missing, e.g. tau-less timing gaps don't apply here but defensive anyway)."""
    creator_elapsed: dict[tuple, float] = {}
    for c, r in zip(calls, cls):
        if not r["hit"] and c.elapsed_s is not None:
            creator_elapsed.setdefault((c.tool, c.key), c.elapsed_s)
    total = 0.0
    used_fallback = False
    for c, r in zip(calls, cls):
        if r["collided"] and c.served:
            e = creator_elapsed.get((c.tool, c.key))
            if e is None:
                e = elapsed_mean_executed(calls, cls, c.tool)
                used_fallback = True
            total += e
    return total, ("creator's own elapsed_s" + (" (mean-executed fallback used for some calls)" if used_fallback else ""))


# --------------------------------------------------------------------------- argument-only Fig.9/11 (frozen) + per-cell reproduction

ARGKEY_FIG11 = {"lats_humaneval": 27.5, "llmcompiler_humaneval": 5.1, "abmcts_humaneval": 80.0, "react_humaneval": 0.0}
ARGKEY_FIG9 = {"lats_humaneval": 20.9, "llmcompiler_humaneval": 5.1, "abmcts_humaneval": 78.5, "react_humaneval": 0.0}
GROUP_OF = {"lats_humaneval": "LATS", "llmcompiler_humaneval": "LLMCompiler", "abmcts_humaneval": "AB-MCTS", "react_humaneval": "ReAct"}
FIG12_QUALITY = RAW / "figs_paper" / "data" / "quality_summary.csv"


def fig12_rows() -> dict:
    out = {}
    with FIG12_QUALITY.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row.get("workload") == "HumanEval":
                out[row["agent"]] = row
    return out


# --------------------------------------------------------------------------- orchestration

def run_row(group, cell, run_label, calls, cls):
    served = [c for c in calls]
    return {
        "group": group, "cell": cell, "run_label": run_label,
        "calls": len(calls),
        "hits_argkey": sum(1 for r in cls if r["hit"]),
        "consistent_hits": sum(1 for r in cls if r["consistent"]),
        "collided_hits": sum(1 for r in cls if r["collided"]),
        "served_calls": sum(1 for c in served if c.served),
        "served_consistent": sum(1 for c, r in zip(calls, cls) if c.served and r["consistent"]),
        "served_collided": sum(1 for c, r in zip(calls, cls) if c.served and r["collided"]),
    }


def process_cell_agentbench(cell: str, group: str, report: list[str]) -> dict:
    events = ow.load_events_for(cell)
    task_ids = task_ids_for_events(cell, events)
    calls = agentbench_calls(cell, events, task_ids)
    cls = classify(calls)
    violations = validate_hidden_model(calls)
    marker, pred = PASS_PRED[cell]
    pass_by_task = pass_fail_by_marker(events, task_ids, marker, pred)

    runs_out = [dict(run_row(group, cell, "observe", calls, cls),
                      validation_violations=len(violations), time_estimator="n/a (observe: nothing served)")]
    task_quality_rows = []
    collided_served_total = 0
    all_served_on_affected_total = 0

    live_streams = []
    for run_label, run_dir in glob_live_dirs(cell):
        lcalls, levents, ltask_ids = live_calls_agentbench(cell, run_dir)
        lcls = classify(lcalls)
        ctime, estimator = collided_time_estimate(lcalls, lcls)
        row = run_row(group, cell, run_label, lcalls, lcls)
        row.update(validation_violations="n/a (live arm: served calls don't re-execute)",
                   time_estimator=estimator, collided_time_s=round(ctime, 3))
        runs_out.append(row)
        collided_served_total += row["served_collided"]
        all_served_on_affected_total += row["served_calls"]
        live_streams.append((run_label, levents, ltask_ids))

        lpass_by_task = pass_fail_by_marker(levents, ltask_ids, marker, pred)
        collided_tasks = {c.task for c, r in zip(lcalls, lcls) if c.served and r["collided"]}
        for t, passed in lpass_by_task.items():
            task_quality_rows.append(dict(group=group, cell=cell, arm=run_label, task_id=t,
                                           collided_served_hit_in_task=(t in collided_tasks), task_passed=passed))

    # Fig.11 reproduction: single observe run, paper's own p_object_eligible/p_object_hit ratio
    name_filter = {k[1] for k in HIDDEN_RULE if k[0] == cell}
    fig11 = pooled_eligible_hit_ratio([events], name_filter, agent_key=cell)
    # corrected Fig.11: same ratio, but the numerator only counts CONSISTENT hits' elapsed time
    # (a collided hit's "saved" time is illegitimate -- it should have executed)
    consistent_elapsed = sum(c.elapsed_s or 0.0 for c, r in zip(calls, cls) if r["consistent"] and c.elapsed_s is not None)
    all_eligible_elapsed = sum((e.get("elapsed_s") or 0.0) for e in events
                                if e.get("kind") == "tool" and e.get("name") in name_filter and e.get("p_object_eligible"))
    fig11_corrected = 100.0 * consistent_elapsed / all_eligible_elapsed if all_eligible_elapsed > 0 else 0.0

    # Fig.9 reproduction: pooled over this cell's own live joint/t3only arms (matches
    # reuse_rate_tool_llm.csv's own stated basis for LATS/ReAct/LLMCompiler HumanEval: "live
    # tool-memoizer counters ... pooled over N joint/t3only rep(s)"); corrected substitutes
    # each pooled run's consistent-hit count for its raw p_object_hit count.
    pooled_live_events = [levents for _l, levents, _t in live_streams if _l.startswith(("joint", "t3only"))]
    fig9 = pooled_eligible_hit_ratio(pooled_live_events, name_filter, agent_key=cell) if pooled_live_events else None
    corrected_hits = corrected_elig = 0
    for run_label, levents, ltask_ids in live_streams:
        if not run_label.startswith(("joint", "t3only")):
            continue
        lcalls = agentbench_calls(cell, levents, ltask_ids)
        lcls = classify(lcalls)
        for c, r in zip(lcalls, lcls):
            corrected_elig += 1
            if r["consistent"]:
                corrected_hits += 1
    fig9_corrected_pct = 100.0 * corrected_hits / corrected_elig if corrected_elig else 0.0

    report.append(f"  {cell}: observe validation violations={len(violations)} "
                   f"(calls={len(calls)}, hits={runs_out[0]['hits_argkey']}, "
                   f"consistent={runs_out[0]['consistent_hits']}, collided={runs_out[0]['collided_hits']})")
    for v in violations[:5]:
        report.append(f"    VIOLATION: {v}")

    # The argument-only Fig. 11 value for llmcompiler_humaneval is a call-share proxy over its live
    # t3only events ("verified 3/59 (t3only events, e1)" in tool_layer_time_saving.csv), not an
    # elapsed ratio over the observe run, so reproduce and correct it on that same basis.
    if cell == "llmcompiler_humaneval" and fig9 and fig9["n_eligible"]:
        fig11_repro = 100.0 * fig9["n_hit"] / fig9["n_eligible"]
        fig11_basis = (f"call-share proxy (same basis as the argument-only value): pooled live t3only events "
                       f"n={fig9['n_eligible']} ({fig9['n_hit']} hit)")
        fig11_corrected = fig9_corrected_pct
    else:
        fig11_repro = fig11["pct"]
        fig11_basis = f"unified_tool_share equivalent: n={fig11['n_eligible']} ({fig11['n_hit']} hit), observe run"

    cell_row = {
        "group": group, "cell": cell,
        "argkey_fig11_saving_pct": ARGKEY_FIG11[cell],
        "reproduced_fig11_saving_pct": round(fig11_repro, 1),
        "reproduced_fig11_basis": fig11_basis,
        "corrected_fig11_saving_pct": round(fig11_corrected, 1),
        "argkey_fig9_reuse_pct": ARGKEY_FIG9[cell],
        # Fig.9's own reuse_pct is a plain CALL-COUNT ratio (verified: LATS 51/244=20.90% and
        # LLMCompiler 3/59=5.08% both match the argument-only 20.9%/5.1% exactly this way), unlike
        # Fig.11's time-weighted ratio -- do not reuse fig11's elapsed-weighted 'pct' here.
        "reproduced_fig9_reuse_pct": (round(100.0 * fig9["n_hit"] / fig9["n_eligible"], 1)
                                       if fig9 and fig9["n_eligible"] else "unknown (no joint/t3only live arm found)"),
        "reproduced_fig9_basis": (f"pooled {sum(1 for l,_,_ in live_streams if l.startswith(('joint','t3only')))} "
                                   f"joint/t3only rep(s): n={fig9['n_eligible']} ({fig9['n_hit']} hit)") if fig9 else "n/a",
        "corrected_fig9_reuse_pct": round(fig9_corrected_pct, 1) if corrected_elig else "unknown",
        "collided_served_hits_total": collided_served_total,
        "all_served_hits_on_affected_tools_total": all_served_on_affected_total,
        "collided_share_pct_of_served": round(100.0 * collided_served_total / all_served_on_affected_total, 2) if all_served_on_affected_total else 0.0,
    }
    return dict(runs=runs_out, cell=cell_row, task_quality=task_quality_rows)


def process_abmcts(report: list[str]) -> dict:
    cell, group = "abmcts_humaneval", "AB-MCTS"
    name_filter = {k[1] for k in HIDDEN_RULE if k[0] == cell}
    runs_out = []
    task_quality_rows = []
    all_obs_calls, all_obs_cls = [], []
    for rep in (1, 2):
        run_dir = ABMCTS_V2 / f"baseline_r{rep}"
        calls = abmcts_calls(run_dir)
        cls = classify(calls)
        violations = validate_hidden_model(calls)
        row = run_row(group, cell, f"observe_baseline_r{rep}", calls, cls)
        row.update(validation_violations=len(violations), time_estimator="n/a (observe: nothing served)")
        runs_out.append(row)
        all_obs_calls += calls
        all_obs_cls += cls
        report.append(f"  {cell} baseline_r{rep}: observe validation violations={len(violations)} "
                       f"(calls={row['calls']}, hits={row['hits_argkey']}, collided={row['collided_hits']})")
        for v in violations[:5]:
            report.append(f"    VIOLATION: {v}")
        # per-task quality: NOT available at per-task granularity anywhere for AB-MCTS (checked
        # results.events.jsonl/tool_events.jsonl -- evaluate_final_solution carries no
        # output content, only p_object bookkeeping fields) -- reported as unknown, never 0.
        task_ids_here = sorted({c.task for c in calls})
        for t in task_ids_here:
            task_quality_rows.append(dict(group=group, cell=cell, arm=f"observe_baseline_r{rep}", task_id=t,
                                           collided_served_hit_in_task=False, task_passed="unknown"))

    collided_served_total = 0
    all_served_on_affected_total = 0
    live_hit_pools = []
    for rep in (1, 2):
        run_dir = ABMCTS_V2 / f"joint_r{rep}"
        if not (run_dir / "tool_events.jsonl").exists():
            continue
        calls = abmcts_calls(run_dir)
        cls = classify(calls)
        ctime, estimator = collided_time_estimate(calls, cls)
        row = run_row(group, cell, f"live_joint_r{rep}", calls, cls)
        row.update(validation_violations="n/a (live arm: served calls don't re-execute)",
                   time_estimator=estimator, collided_time_s=round(ctime, 3))
        runs_out.append(row)
        collided_served_total += row["served_collided"]
        all_served_on_affected_total += row["served_calls"]
        live_hit_pools.append((calls, cls))
        task_ids_here = sorted({c.task for c in calls})
        collided_tasks = {c.task for c, r in zip(calls, cls) if c.served and r["collided"]}
        for t in task_ids_here:
            task_quality_rows.append(dict(group=group, cell=cell, arm=f"live_joint_r{rep}", task_id=t,
                                           collided_served_hit_in_task=(t in collided_tasks), task_passed="unknown"))

    # Fig.11/Fig.9 reproduction: this module names abmcts_probe_v2/humaneval as the observe
    # source (2 reps); the frozen CSV's own basis text says "5 reps" (pooling
    # RAW/abmcts_probe/humaneval/baseline_r1..5 too, not named above) -- computed from the
    # 2 named reps only, gap explained rather than silently expanded.
    es = hs = 0.0
    en = hn = 0
    for rep in (1, 2):
        for e in ow.x5.read_jsonl(ABMCTS_V2 / f"baseline_r{rep}" / "tool_events.jsonl"):
            if e.get("tool") not in name_filter or not e.get("eligible"):
                continue
            t = float(e.get("elapsed_s") or 0.0)
            en += 1
            es += t
            if e.get("hit"):
                hn += 1
                hs += t
    fig11_pct = 100.0 * hs / es if es > 0 else 0.0
    consistent_elapsed = sum(c.elapsed_s or 0.0 for c, r in zip(all_obs_calls, all_obs_cls) if r["consistent"] and c.elapsed_s is not None)
    fig11_corrected = 100.0 * consistent_elapsed / es if es > 0 else 0.0

    es2 = hs2 = 0.0
    en2 = hn2 = 0
    corrected_hits = corrected_elig = 0
    for rep in (1, 2):
        run_dir = ABMCTS_V2 / f"joint_r{rep}"
        if not (run_dir / "tool_events.jsonl").exists():
            continue
        for e in ow.x5.read_jsonl(run_dir / "tool_events.jsonl"):
            if e.get("tool") not in name_filter or not e.get("eligible"):
                continue
            t = float(e.get("elapsed_s") or 0.0)
            en2 += 1
            es2 += t
            if e.get("served"):
                hn2 += 1
                hs2 += t
    for calls, cls in live_hit_pools:
        for c, r in zip(calls, cls):
            corrected_elig += 1
            if r["consistent"]:
                corrected_hits += 1
    fig9_pct = 100.0 * hn2 / en2 if en2 else 0.0
    fig9_corrected = 100.0 * corrected_hits / corrected_elig if corrected_elig else 0.0

    cell_row = {
        "group": group, "cell": cell,
        "argkey_fig11_saving_pct": ARGKEY_FIG11[cell],
        "reproduced_fig11_saving_pct": round(fig11_pct, 1),
        "reproduced_fig11_basis": (f"abmcts_probe_v2/humaneval/baseline_r{{1,2}} only: "
                                    f"n={en} ({hn} hit) -- frozen value's own basis text says 5 reps "
                                    f"(results/raw/abmcts_probe/humaneval also has baseline_r1..5, not used here; "
                                    f"gap is a rep-count/sourcing difference, not a formula difference)"),
        "corrected_fig11_saving_pct": round(fig11_corrected, 1),
        "argkey_fig9_reuse_pct": ARGKEY_FIG9[cell],
        "reproduced_fig9_reuse_pct": round(fig9_pct, 1),
        "reproduced_fig9_basis": f"joint_r{{1,2}} only (abmcts_probe_v2, 2 of the ~7-rep pool): n={en2} ({hn2} served)",
        "corrected_fig9_reuse_pct": round(fig9_corrected, 1) if corrected_elig else "unknown",
        "collided_served_hits_total": collided_served_total,
        "all_served_hits_on_affected_tools_total": all_served_on_affected_total,
        "collided_share_pct_of_served": round(100.0 * collided_served_total / all_served_on_affected_total, 2) if all_served_on_affected_total else 0.0,
    }
    return dict(runs=runs_out, cell=cell_row, task_quality=task_quality_rows)


def cross_check_abmcts_full_pool(report: list[str]) -> None:
    """Bonus (not in the main CSVs): reproduce the frozen 80.0% Fig. 11 value from the full rep
    pool (v1 abmcts_probe baseline_r3..5, the v1 reps that carry tool_events.jsonl -- r1, r2 have
    none and are skipped -- plus v2 baseline_r1..2), confirming the gap above is a sourcing
    difference, not a bug in this script."""
    name_filter = {k[1] for k in HIDDEN_RULE if k[0] == "abmcts_humaneval"}
    es = hs = 0.0
    en = hn = 0
    used = 0
    for base in (ABMCTS_V1, ABMCTS_V2):
        for rep in range(1, 6):
            p = base / f"baseline_r{rep}" / "tool_events.jsonl"
            if not p.exists():
                continue
            used += 1
            for e in ow.x5.read_jsonl(p):
                if e.get("tool") not in name_filter or not e.get("eligible"):
                    continue
                t = float(e.get("elapsed_s") or 0.0)
                en += 1
                es += t
                if e.get("hit"):
                    hn += 1
                    hs += t
    pct = 100.0 * hs / es if es > 0 else 0.0
    report.append(f"  AB-MCTS HumanEval cross-check (v1+v2 pooled, {used} baseline reps found): "
                   f"Fig.11-style ratio={pct:.1f}% (n={en}, {hn} hit) vs argument-only 80.0%")


# --------------------------------------------------------------------------- CSV writers + main

RUN_FIELDS = ["group", "cell", "run_label", "calls", "hits_argkey", "consistent_hits", "collided_hits",
              "served_calls", "served_consistent", "served_collided", "collided_time_s", "time_estimator",
              "validation_violations"]
CELL_FIELDS = ["group", "cell", "argkey_fig11_saving_pct", "reproduced_fig11_saving_pct", "reproduced_fig11_basis",
               "corrected_fig11_saving_pct", "argkey_fig9_reuse_pct", "reproduced_fig9_reuse_pct",
               "reproduced_fig9_basis", "corrected_fig9_reuse_pct", "collided_served_hits_total",
               "all_served_hits_on_affected_tools_total", "collided_share_pct_of_served"]
TASK_Q_FIELDS = ["group", "cell", "arm", "task_id", "collided_served_hit_in_task", "task_passed"]


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    report: list[str] = []
    all_runs, all_cells, all_task_quality = [], [], []

    for cell in ("lats_humaneval", "llmcompiler_humaneval", "react_humaneval"):
        out = process_cell_agentbench(cell, GROUP_OF[cell], report)
        all_runs += out["runs"]
        all_cells.append(out["cell"])
        all_task_quality += out["task_quality"]

    out = process_abmcts(report)
    all_runs += out["runs"]
    all_cells.append(out["cell"])
    all_task_quality += out["task_quality"]

    write_csv(PER_RUN_CSV, all_runs, RUN_FIELDS)
    write_csv(PER_CELL_CSV, all_cells, CELL_FIELDS)
    write_csv(PER_TASK_QUALITY_CSV, all_task_quality, TASK_Q_FIELDS)
    report.append(f"\nWrote {PER_RUN_CSV} ({len(all_runs)} rows)")
    report.append(f"Wrote {PER_CELL_CSV} ({len(all_cells)} rows)")
    report.append(f"Wrote {PER_TASK_QUALITY_CSV} ({len(all_task_quality)} rows)")

    report.append("\n--- AB-MCTS rep-pooling cross-check ---")
    cross_check_abmcts_full_pool(report)

    report.append("\n--- Fig.12 HumanEval quality rows (quality_summary.csv), for reference next to the per-run/per-task tables ---")
    for agent, row in fig12_rows().items():
        report.append(f"  {agent}: baseline_mean={row.get('baseline_mean')} (n={row.get('baseline_n')}) "
                       f"joint_mean={row.get('joint_mean')} (n={row.get('joint_n')}) delta={row.get('delta')} "
                       f"arm_compared={row.get('arm_compared')} note={row.get('note', '')[:160]}")

    print("\n".join(report))


if __name__ == "__main__":
    main()
