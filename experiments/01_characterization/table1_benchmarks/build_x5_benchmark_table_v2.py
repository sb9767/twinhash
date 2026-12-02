#!/usr/bin/env python3
"""Table I: per-cell benchmark characterization. This is the second version of the table
build. "v1" below refers to the first version, whose problems this one fixes.

============================================================================
WHAT CHANGED VS v1 (verdict section B/F) AND WHY
============================================================================

1. LLM calls/task, tool calls/task (verdict B.2, B.4): v1 read these from
   llm_trace_replay/<cell>/*, a smaller/different capture session than the one behind
   the paper's Fig. 4 (fed by m1_tool_llm_share.csv, built by _shared/m1.py). v1's tool_calls also
   counted every `kind=='tool'` event with no filtering, which includes ReAct's/
   mini-SWE's finish/reset markers and inflates the count up to ~2.4x versus m1.py's
   own `kind=='tool' and not is_finish_or_reset` filter (verified below to be exactly
   equal to this schema's own `is_external_tool` flag: finish/reset events carry
   is_external_tool=False, every real tool call carries True). v2 instead reads the
   SAME per-cell result files m1_tool_llm_share.csv's "source" column cites:
     react/llmcompiler/lats (non-math) -> unified_matrix_14b/P_Object_observe_raw.csv
       (+ llmcompiler_{math,humaneval}_cell/P_Object_observe_raw.csv for the 2 cells
       unified_matrix_14b didn't sweep) -- these CSVs already carry precomputed
       `llm_calls`, `external_tool_calls`, `quality_samples` columns (schema
       agentbench_object_trace_v1); external_tool_calls is cross-checked below to
       equal m1_tool_llm_share.csv's own tool_calls for every one of these cells,
       exactly (see _check_fig4()).
     react_math/lats_math -> e9_t0_matrix/<cell>/baseline_r1/results.csv, LAST row
       (retry-appended dir -- same "last row wins" rule m1.py's math-campaign loader
       uses).
     abmcts_* -> abmcts_probe_v2/<workload>/baseline_r{1,2}/results.csv, summed (both
       reps are status=="ok"; the only 2 reps that exist on disk).
     aflow_* -> e10_aflow_v2/<Bench>/baseline_r{1,2}/{proxy_log,tool_events}.jsonl,
       summed. IMPORTANT: baseline_r3..r7 have since landed on disk (a live campaign)
       but are deliberately NOT pooled here -- m1_tool_llm_share.csv's tool_calls
       (117/135/100) was frozen when only r1+r2 existed, and r1+r2 ALONE reproduce
       those exact totals (checked by hand before writing this: r1+r2 tool_events.jsonl
       line counts are 57+60=117, 40+60=100, 30+105=135 for HotpotQA/MATH/HumanEval --
       exact matches). Pooling all 7 would silently stop matching the published Fig.4
       numbers, so this is asserted on every build (_check_fig4()).
     swe_bench_lite -> the exact 2 swe_track trace.events.jsonl files m1.py's
       SWE_TRACE_PATHS names (15 agent_keys/instances total) -- NOT llm_trace_replay's
       3-instance capture (task spec: "must use the 15-instance swe_track campaign").
     tau_* -> results/raw/tau_m1_timing/tau_logs/{airline,retail}/*.json (15 tasks);
       agent-only LLM-call count = count of role=='assistant' messages per task's
       "traj" (the user-simulator is a separate process, its turns show up as
       role=='user' text in this transcript, never as an "assistant" entry here) --
       summed, this equals tau_m1_timing.csv's own llm_calls column exactly (61
       airline, 117 retail; checked by hand, asserted below). tool_calls for tau comes
       from tau_m1_timing.csv (aggregate only -- tool execution never passes through
       the LLM proxy, so no per-task breakdown exists anywhere).
   Min/max per task is filled in only where a real per-call task id exists in THIS
   campaign's own events (same standard v1 used, see its docstring point 3) --
   notably NOT for abmcts_humaneval, whose task_index split is byte-identical between
   its two independent reps ([2,2,2,2,2,2,2,2,2,81] both times), which is too
   suspicious to trust as a real distribution (verdict B.5) -- mean only, as directed.

2. Prompt tokens/call (verdict: the method itself was fully verified, keep it): same
   Qwen3-14B chat-template method as v1 (tools passed when present, enable_thinking
   read per request, tokenizer default True otherwise), on llm_trace_replay/<cell>/
   trace.jsonl. Explicitly labelled a "representative capture" (a different session
   than #1's Fig.4 campaign) rather than silently implying it's the same run. Two
   changes:
     - swe_bench_lite: swe_track's own trace.events.jsonl already has REAL
       usage_prompt_tokens for all 15 instances (server-reported, not a client-side
       chat-template estimate) -- preferred per the task spec; llm_trace_replay is not
       used for this cell at all any more (for either prompt or output tokens).
     - tau_*: filtered to agent-only requests (the user-simulator's system prompt
       literally starts "You are a user interacting with an agent...", the same
       marker v1 used to separate roles) before computing statistics.
   NEW finding while rebuilding this (not something v1 or the verdict flagged): 3
   cells contain a handful of requests that SGLang actually REJECTED for exceeding
   the campaign's configured context_length -- near-constant, tiny response_bytes
   (161B / 160B / 162B "error" bodies, vs >=452B for every real completion in every
   cell checked) paired with a prompt token count just over that cell's own
   context_length. These are phantom "prompt tokens" for a call that never got a
   completion; see is_context_error(). They are excluded from the prompt-token
   distribution (mean/p50/p95/max) and counted separately in
   prompt_tokens_n_excluded_context_error; this also drives the item-6 note below.

3. Output tokens/call (verdict B.1, HIGH severity -- v1's calibrated estimate ran up
   to ~10x too low and is dropped entirely): MEASURED ONLY, exactly the files/columns
   the task spec names --
     lats x3:   e9_t0_matrix/lats_{hotpotqa,math,humaneval}/*/results.events.jsonl
                (every rep/arm dir, agentbench_object_trace_v1 schema),
                usage_completion_tokens where >0.
     aflow x3:  e10_aflow_v2/{HotpotQA,MATH,HumanEval}/baseline_r*/run.log,
                "Token usage: N input + M output" lines (ALL available reps, r1..r7 --
                unlike the calls/task total above there is no Fig.4 figure to stay
                byte-consistent with here, so more real samples is strictly better
                for the mean/p50 estimate).
     mini-SWE:  the same 2 swe_track trace.events.jsonl files as #1/#2,
                usage_completion_tokens (all real, all 15 instances).
     tau x2:    tau_m1_timing/tau_logs/{airline,retail}/*.json, agent-only assistant
                message `content` re-tokenized with the plain Qwen3-14B tokenizer
                (thinking is off for this track -- confirmed no "<think>" blocks in
                content, so this text is the full completion).
     react/llmcompiler/abmcts (9 cells): "n/a" -- re-confirmed true in the Fig.4
       campaign too (unified_matrix_14b's react_*/llmcompiler_* llm events carry
       usage_completion_tokens==0 for every call -- streamed and never parsed off the
       trailing SSE usage chunk, the same issue v1 found in llm_trace_replay; abmcts's
       llm events carry no usage field at all, in either campaign).

4. Thinking mode + context length per track (verdict section C already confirmed v1's
   per-request determination was correct -- nothing to fix there, just to surface it
   as explicit columns instead of prose): re-verified independently here from
   SGLang's own `server_args=ServerArgs(...)` launch line for every campaign's server
   log (`reasoning_parser`, `context_length`), not just from request bodies:
     unified_matrix_14b, e9_t0_matrix, abmcts_probe_v2, e10_aflow_v2,
     llmcompiler_{math,humaneval}_cell, and llm_trace_replay's own 8 sglang*.log
     server-restart variants: context_length=8192, reasoning_parser=None (thinking
     ON -- request bodies carry no enable_thinking override and responses contain
     literal "<think>" blocks, v1's finding, unchanged).
     tau_m1_timing, swe_track: context_length=40960, reasoning_parser='qwen3'
     (thinking OFF -- chat_template_kwargs.enable_thinking=false on 100% of
     requests, v1's finding, unchanged; tau_m1_timing.csv's own "thinking" column
     independently says "off" too).

5. Quality as a 0-1 rate (verdict B.3): quality_summary.csv's baseline_mean is, for
   every OTHER cell, already a 0-1 accuracy (cross-checked against these same
   Fig.4-campaign CSVs' own `quality_accuracy` column -- exact match, e.g.
   react_hotpotqa 0.6 both places). For tau specifically its `note` column says
   literally "rewards_sum over 10 tasks" -- i.e. baseline_mean there is a MEAN COUNT
   out of 10 tasks (airline 0.0, retail 1.0), not already a rate -- so v2 divides by
   10 (airline 0.00, retail 0.10, matching the task spec's target values exactly).
   tau historical (GPT-4o/Claude-3.5-Sonnet) trajectories are recomputed the same way
   v1 did (third_party/tau-bench/historical_trajectories/*.json) with an
   explicit denominator-mismatch note (10 tasks x 1 trial, local, vs 50/115 tasks x
   pass^k trials, historical).

6. Max observed context (verdict: keep the column, add a note comparing it against
   the CONFIGURED limit): v1 compared its max against the tokenizer's architectural
   limit (131,072) rather than what the serving campaign was actually configured
   with (8,192 for the QA/code tracks, 40,960 for tau/mini-SWE -- see #4). Once the
   context-length-exceeded error responses found while fixing #2 are excluded, every
   cell's real max observed context is comfortably under ITS OWN configured limit --
   the closest is mini-SWE at 40,914/40,960 (46 tokens of headroom). This is a
   materially different, more precise claim than v1's "even the largest cell is at
   1/3 of the limit" (which was comparing against a reference 3-16x too large).

Tokenizer: Qwen/Qwen3-14B, local HF cache, CPU only (tokenizer only, no model
weights). Run:
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \\
      ${PYTHON:-python} experiments/01_characterization/table1_benchmarks/build_x5_benchmark_table_v2.py
"""
from __future__ import annotations

import csv
import json
import os
import re
import statistics as st
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED, RAW, THIRD_PARTY  # noqa: E402

TRACE_ROOT = RAW / "llm_trace_replay"
# m1_tool_llm_share.csv (Fig.4 cross-check) and quality_summary.csv (quality_rate()) are
# frozen figure-data CSVs that this table reads as inputs, not raw campaign output -- a
# small staged copy lives at RAW/"paper_figure_data" (same two files as
# results/processed/fig13_answer_quality/ and fig05_duplicates/, copied independently so
# this table does not depend on those other figures' own port order).
FIGS_DATA = RAW / "paper_figure_data"
UNIFIED_DIR = RAW / "unified_matrix_14b"
E9_DIR = RAW / "e9_t0_matrix"
ABMCTS_DIR = RAW / "abmcts_probe_v2"
AFLOW_DIR = RAW / "e10_aflow_v2"
SWE_DIR = RAW / "swe_track"
TAU_TIMING_DIR = RAW / "tau_m1_timing"
LLMC_MATH_CELL_CSV = RAW / "llmcompiler_math_cell" / "P_Object_observe_raw.csv"
LLMC_HE_CELL_CSV = RAW / "llmcompiler_humaneval_cell" / "P_Object_observe_raw.csv"
TAU_HIST_DIR = THIRD_PARTY / "tau-bench" / "historical_trajectories"
OUT_DIR = PROCESSED / "table1_benchmarks"

TOKENIZER_NAME = "Qwen/Qwen3-14B"

# Configured serving context length per track -- from each campaign's own SGLang
# `server_args=ServerArgs(...)` launch line (grep'd directly, see docstring #4/#6):
#   unified_matrix_14b/sglang_server.log, e9_t0_matrix/sglang_server{,_joint}.log,
#   abmcts_probe_v2/sglang.log, e10_aflow_v2/campaign_sglang.log,
#   llmcompiler_{math,humaneval}_cell/sglang_server.log, and llm_trace_replay's own
#   8 sglang*/sglang_c*/sglang_r*.log variants -- all of these show context_length=8192,
#   reasoning_parser=None.
CONTEXT_QA_CODE = 8192
# tau_m1_timing/server_logs/sglang_server.log, swe_track/.../server_logs/sglang_server.log
# -- both context_length=40960, reasoning_parser='qwen3'.
CONTEXT_TAU_SWE = 40960

SWE_TRACE_PATHS = [  # identical to paper_figs/m1.py's SWE_TRACE_PATHS (the Fig.4 15-instance pool)
    SWE_DIR / "swe_lite_smoke_20260715_235151" / "trace.events.jsonl",  # main run, 14 instances
    SWE_DIR / "swe_lite_smoke_20260716_004806" / "trace.events.jsonl",  # xarray rerun, 1 instance
]

# AFlow: only r1+r2 are pooled -- see docstring #1. Validation-set size confirmed directly
# from each bench's own run.log tqdm header ("Evaluating <Bench> problems: 0/15"), not assumed.
AFLOW_POOLED_REPS = (1, 2)
AFLOW_VALIDATION_N = 15
AFLOW_BENCHES = ["HotpotQA", "MATH", "HumanEval"]
AFLOW_BENCH_TO_WORKLOAD = {"HotpotQA": "hotpotqa", "MATH": "math", "HumanEval": "humaneval"}

TAU_USERSIM_MARKER = "user interacting with an agent"

TOKEN_USAGE_RE = re.compile(r"Token usage:\s*(\d+)\s*input\s*\+\s*(\d+)\s*output")

# quality_summary.csv (agent, workload) label spelling, keyed by our cell name -- same
# mapping v1 used (build_x5_benchmark_table.py::QUALITY_KEY).
QUALITY_KEY = {
    "react_hotpotqa": ("ReAct", "HotpotQA"), "react_math": ("ReAct", "Math"), "react_humaneval": ("ReAct", "HumanEval"),
    "llmcompiler_hotpotqa": ("LLMCompiler", "HotpotQA"), "llmcompiler_math": ("LLMCompiler", "Math"),
    "llmcompiler_humaneval": ("LLMCompiler", "HumanEval"),
    "lats_hotpotqa": ("LATS", "HotpotQA"), "lats_math": ("LATS", "Math"), "lats_humaneval": ("LATS", "HumanEval"),
    "abmcts_hotpotqa": ("AB-MCTS", "HotpotQA"), "abmcts_math": ("AB-MCTS", "Math"), "abmcts_humaneval": ("AB-MCTS", "HumanEval"),
    "aflow_hotpotqa": ("AFlow", "HotpotQA"), "aflow_math": ("AFlow", "Math"), "aflow_humaneval": ("AFlow", "HumanEval"),
    "swe_bench_lite": ("mini-SWE", "SWE-bench Lite"),
    "tau_airline": ("τ-bench", "τ-airline"), "tau_retail": ("τ-bench", "τ-retail"),
}

# m1_tool_llm_share.csv (group, workload) label spelling, keyed by our cell name -- used
# only to cross-check (_check_fig4()) that this script reproduces the paper's own Fig.4
# numbers exactly; taken verbatim from that CSV's rows (not re-derived from a display fn).
M1_KEY = {
    "react_hotpotqa": ("ReAct", "HotpotQA"), "react_math": ("ReAct", "Math"), "react_humaneval": ("ReAct", "HumanEval"),
    "llmcompiler_hotpotqa": ("LLMCompiler", "HotpotQA"), "llmcompiler_math": ("LLMCompiler", "Math"),
    "llmcompiler_humaneval": ("LLMCompiler", "HumanEval"),
    "lats_hotpotqa": ("LATS", "HotpotQA"), "lats_math": ("LATS", "Math"), "lats_humaneval": ("LATS", "HumanEval"),
    "abmcts_hotpotqa": ("AB-MCTS", "HotpotQA"), "abmcts_math": ("AB-MCTS", "Math"), "abmcts_humaneval": ("AB-MCTS", "HumanEval"),
    "aflow_hotpotqa": ("AFlow", "HotpotQA"), "aflow_math": ("AFlow", "Math"), "aflow_humaneval": ("AFlow", "HumanEval"),
    "swe_bench_lite": ("mini-SWE (SWE-bench Lite)", "SWE-bench Lite"),
    "tau_airline": ("τ-bench FC", "τ-airline"), "tau_retail": ("τ-bench FC", "τ-retail"),
}

CELLS = [
    dict(cell="react_hotpotqa", framework="ReAct", workload="HotpotQA"),
    dict(cell="react_math", framework="ReAct", workload="Math"),
    dict(cell="react_humaneval", framework="ReAct", workload="HumanEval"),
    dict(cell="llmcompiler_hotpotqa", framework="LLMCompiler", workload="HotpotQA"),
    dict(cell="llmcompiler_math", framework="LLMCompiler", workload="Math"),
    dict(cell="llmcompiler_humaneval", framework="LLMCompiler", workload="HumanEval"),
    dict(cell="lats_hotpotqa", framework="LATS", workload="HotpotQA"),
    dict(cell="lats_math", framework="LATS", workload="Math"),
    dict(cell="lats_humaneval", framework="LATS", workload="HumanEval"),
    dict(cell="abmcts_hotpotqa", framework="AB-MCTS", workload="HotpotQA"),
    dict(cell="abmcts_math", framework="AB-MCTS", workload="Math"),
    dict(cell="abmcts_humaneval", framework="AB-MCTS", workload="HumanEval"),
    dict(cell="aflow_hotpotqa", framework="AFlow", workload="HotpotQA"),
    dict(cell="aflow_math", framework="AFlow", workload="Math"),
    dict(cell="aflow_humaneval", framework="AFlow", workload="HumanEval"),
    dict(cell="swe_bench_lite", framework="mini-SWE", workload="SWE-bench Lite"),
    dict(cell="tau_airline", framework="tau-bench", workload="tau-airline"),
    dict(cell="tau_retail", framework="tau-bench", workload="tau-retail"),
]


# --------------------------------------------------------------------------- generic helpers

def read_jsonl(path: Path) -> list[dict]:
    out = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def last_csv_row(path: Path) -> dict:
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    return rows[-1]


def single_csv_row(path: Path) -> dict:
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    assert len(rows) == 1, f"{path}: expected exactly 1 row, found {len(rows)}"
    return rows[0]


def pct(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return float("nan")
    k = min(len(sorted_vals) - 1, max(0, round(p * (len(sorted_vals) - 1))))
    return sorted_vals[k]


def summarize(vals: list[float]) -> dict:
    if not vals:
        return dict(mean=float("nan"), p50=float("nan"), p95=float("nan"), max=float("nan"))
    sv = sorted(vals)
    return dict(mean=round(st.mean(vals), 1), p50=pct(sv, 0.50), p95=pct(sv, 0.95), max=sv[-1])


def last_run_segment(events: list[dict]) -> list[dict]:
    """Retry-appended dirs (e9_t0_matrix's Wolfram math campaign) log an old failed
    attempt's events before the final successful one in the same file, with
    start_offset_s jumping backward >5s at the retry boundary -- keep only the last
    segment. Identical rule to paper_figs/m1.py::_last_run_segment()."""
    starts = [e["start_offset_s"] for e in events]
    split = 0
    for i in range(1, len(starts)):
        if starts[i] < starts[i - 1] - 5:
            split = i
    return events[split:]


def finish_marker_segments_with_tools(events_chrono: list[dict]) -> list[tuple[int, int, int]]:
    """react_* only: walks the FULL per-agent_key event log in chronological order.
    Every ReAct trajectory ends with an Action: finish[...] call (kind=='tool'
    name=='finish'); closes a task's (llm_start, llm_end, external_tool_count) right
    after each one, counting external tool calls (not is_finish_or_reset) seen since
    the previous close in the same pass. Same llm-segmentation rule as v1's
    finish_marker_segments(), extended to also return the tool-call count per task."""
    segs = []
    llm_ct = -1
    seg_start = 0
    tool_ct = 0
    for e in events_chrono:
        if e.get("kind") == "llm":
            llm_ct += 1
        elif e.get("kind") == "tool":
            if not e.get("is_finish_or_reset"):
                tool_ct += 1
            if e.get("name") == "finish":
                segs.append((seg_start, llm_ct + 1, tool_ct))
                seg_start = llm_ct + 1
                tool_ct = 0
    if seg_start <= llm_ct:
        segs.append((seg_start, llm_ct + 1, tool_ct))
    return segs


def group_by_field(events: list[dict], kind: str, field: str, external_only: bool = False) -> dict:
    buckets: dict = {}
    for e in events:
        if e.get("kind") != kind:
            continue
        if external_only and e.get("is_finish_or_reset"):
            continue
        k = e.get(field)
        buckets[k] = buckets.get(k, 0) + 1
    return buckets


def context_limit_for(cell: str) -> int:
    return CONTEXT_TAU_SWE if cell in ("swe_bench_lite", "tau_airline", "tau_retail") else CONTEXT_QA_CODE


# --------------------------------------------------------------------------- Fig.4 cross-check

def load_m1_csv() -> dict:
    out = {}
    with (FIGS_DATA / "m1_tool_llm_share.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            out[(row["group"], row["workload"])] = row
    return out


def check_fig4(cell: str, tool_calls: int, n_tasks, m1: dict, report: list[str], llm_calls: int | None = None) -> str:
    """Cross-checks this script's tool_calls (and, for tau, llm_calls) against
    m1_tool_llm_share.csv's own value for the same cell -- the paper's Fig.4 figure.
    Raises if they disagree (this is the whole point of switching data sources, see
    docstring #1) rather than silently drifting. Returns a short reconciliation string
    used in the fig4_cross_check column."""
    row = m1[M1_KEY[cell]]
    fig4_tool_calls = int(row["tool_calls"])
    assert tool_calls == fig4_tool_calls, (
        f"{cell}: computed external tool_calls={tool_calls} != Fig.4 m1_tool_llm_share.csv "
        f"tool_calls={fig4_tool_calls} -- source/definition mismatch, see docstring #1")
    msg = f"tool_calls MATCH Fig.4 ({tool_calls})"
    if row["samples"] != "n/a" and n_tasks is not None:
        fig4_samples = int(row["samples"])
        assert n_tasks == fig4_samples, f"{cell}: n_tasks={n_tasks} != Fig.4 samples={fig4_samples}"
        msg += f", n_tasks MATCH Fig.4 ({n_tasks})"
    if llm_calls is not None and cell.startswith("tau_"):
        with (TAU_TIMING_DIR / "tau_m1_timing.csv").open(encoding="utf-8-sig") as f:
            trow = {r["domain"]: r for r in csv.DictReader(f)}[cell.split("_")[1]]
        fig4_llm_calls = int(trow["llm_calls"])
        assert llm_calls == fig4_llm_calls, f"{cell}: llm_calls={llm_calls} != tau_m1_timing.csv llm_calls={fig4_llm_calls}"
        msg += f", llm_calls MATCH Fig.4/tau_m1_timing.csv ({llm_calls})"
    report.append(f"  [Fig.4 check] {cell}: {msg}")
    return msg


# --------------------------------------------------------------------------- calls/task per family

def calls_agentbench(cell: str) -> dict:
    """react/llmcompiler/lats (non-math): unified_matrix_14b's pooled CSV, or the two
    stand-alone *_cell CSVs for the 2 workloads unified_matrix_14b didn't sweep."""
    if cell == "llmcompiler_math":
        row = single_csv_row(LLMC_MATH_CELL_CSV)
    elif cell == "llmcompiler_humaneval":
        row = single_csv_row(LLMC_HE_CELL_CSV)
    else:
        rows = {r["agent_key"]: r for r in csv.DictReader((UNIFIED_DIR / "P_Object_observe_raw.csv").open(encoding="utf-8-sig"))}
        row = rows[cell]
    return dict(llm_calls=int(row["llm_calls"]), tool_calls=int(row["external_tool_calls"]), n_tasks=int(row["quality_samples"]))


def calls_agentbench_math(cell: str) -> dict:
    """react_math/lats_math: e9_t0_matrix's own math campaign, LAST row of the
    (retry-appended) results.csv."""
    row = last_csv_row(E9_DIR / cell / "baseline_r1" / "results.csv")
    return dict(llm_calls=int(row["llm_calls"]), tool_calls=int(row["external_tool_calls"]), n_tasks=int(row["quality_samples"]))


def minmax_react(cell: str) -> tuple[list[int], list[int]]:
    """Real per-task (llm_calls, external_tool_calls) via the finish-marker boundary,
    same rule v1 validated (10/10/10 segments, matches quality_samples)."""
    if cell == "react_math":
        events = last_run_segment(read_jsonl(E9_DIR / "react_math" / "baseline_r1" / "results.events.jsonl"))
    else:
        all_events = read_jsonl(UNIFIED_DIR / "P_Object_observe_raw.events.jsonl")
        events = [e for e in all_events if e.get("agent_key") == cell]
    segs = finish_marker_segments_with_tools(events)
    llm_sizes = [e - s for s, e, _t in segs]
    tool_sizes = [t for _s, _e, t in segs]
    return llm_sizes, tool_sizes


def minmax_lats_hotpotqa() -> tuple[list[int], list[int]]:
    events = [e for e in read_jsonl(UNIFIED_DIR / "P_Object_observe_raw.events.jsonl") if e.get("agent_key") == "lats_hotpotqa"]
    llm_buckets = group_by_field(events, "llm", "sample_index")
    tool_buckets = group_by_field(events, "tool", "sample_index", external_only=True)
    # seed every sample_index the (complete) llm side knows about with 0 tool calls
    # before adding real counts -- same zero-bucket-dropping risk as minmax_abmcts()
    # (checked: not actually triggered for this cell, every sample_index has >=1 real
    # tool call, but this keeps the two lists index-aligned and safe if that ever changes).
    tool_sizes = [tool_buckets.get(k, 0) for k in llm_buckets]
    return list(llm_buckets.values()), tool_sizes


def calls_abmcts(workload: str) -> dict:
    llm_calls = tool_calls = n_tasks = 0
    for rep in (1, 2):
        row = last_csv_row(ABMCTS_DIR / workload / f"baseline_r{rep}" / "results.csv")
        assert row["status"] == "ok", f"abmcts {workload} r{rep}: status={row['status']!r}, expected 'ok'"
        llm_calls += int(row["llm_calls"])
        tool_calls += int(row["tool_calls"])
        n_tasks += int(row["quality_samples"])
    return dict(llm_calls=llm_calls, tool_calls=tool_calls, n_tasks=n_tasks)


def minmax_abmcts(workload: str) -> tuple[list[int], list[int]]:
    """Pools both baseline reps' task_index buckets into one 20-value distribution
    (10 tasks x 2 reps) -- real per-task splits, both reps' tool events also carry
    task_index directly. IMPORTANT: a task_index with llm calls but zero external
    tool calls has no entry at all in the tool-side dict (group_by_field() only ever
    creates a key when it sees a matching event) -- naively taking .values() on that
    dict alone would silently drop such a task instead of counting it as 0, which
    would undercount tool_calls_per_task_min. We seed every task_index the llm side
    knows about (guaranteed complete -- every task makes at least one LLM call) with
    0 tool calls before adding the real tool counts on top."""
    llm_sizes, tool_sizes = [], []
    for rep in (1, 2):
        events = read_jsonl(ABMCTS_DIR / workload / f"baseline_r{rep}" / "results.events.jsonl")
        llm_buckets = group_by_field(events, "llm", "task_index")
        tool_buckets = group_by_field(events, "tool", "task_index")
        llm_sizes.extend(llm_buckets.values())
        tool_sizes.extend(tool_buckets.get(k, 0) for k in llm_buckets)
    return llm_sizes, tool_sizes


def calls_aflow(bench: str) -> dict:
    llm_calls = tool_calls = 0
    for rep in AFLOW_POOLED_REPS:
        d = AFLOW_DIR / bench / f"baseline_r{rep}"
        llm_calls += len(read_jsonl(d / "proxy_log.jsonl"))
        tool_calls += len(read_jsonl(d / "tool_events.jsonl"))
    return dict(llm_calls=llm_calls, tool_calls=tool_calls, n_tasks=AFLOW_VALIDATION_N)


def swe_events_by_key() -> dict[str, list[dict]]:
    by_key: dict[str, list[dict]] = {}
    for p in SWE_TRACE_PATHS:
        for e in read_jsonl(p):
            by_key.setdefault(e["agent_key"], []).append(e)
    return by_key


def calls_swe() -> dict:
    by_key = swe_events_by_key()
    llm_sizes, tool_sizes = [], []
    for evs in by_key.values():
        llm_sizes.append(sum(1 for e in evs if e["kind"] == "llm"))
        tool_sizes.append(sum(1 for e in evs if e["kind"] == "tool" and not e.get("is_finish_or_reset")))
    return dict(llm_calls=sum(llm_sizes), tool_calls=sum(tool_sizes), n_tasks=len(by_key),
                llm_per_task=llm_sizes, tool_per_task=tool_sizes)


def tau_json_path(domain: str) -> Path:
    matches = sorted((TAU_TIMING_DIR / "tau_logs" / domain).glob("*.json"))
    assert len(matches) == 1, f"tau {domain}: expected exactly 1 log file under tau_logs/{domain}/, found {len(matches)}"
    return matches[0]


def calls_tau(domain: str) -> dict:
    """Agent-only LLM calls per task, straight from the harness's own transcript --
    each task's "traj" role=='assistant' count is one LLM call by the policy agent;
    the user-simulator's turns appear only as role=='user' text in this same traj,
    never as a separate "assistant" entry, so no extra filtering is needed."""
    data = json.loads(tau_json_path(domain).read_text())
    llm_per_task = [sum(1 for m in entry.get("traj", []) if m.get("role") == "assistant") for entry in data]
    with (TAU_TIMING_DIR / "tau_m1_timing.csv").open(encoding="utf-8-sig") as f:
        trow = {r["domain"]: r for r in csv.DictReader(f)}[domain]
    return dict(llm_calls=sum(llm_per_task), tool_calls=int(trow["tool_calls"]), n_tasks=int(trow["tasks"]),
                llm_per_task=llm_per_task)


# --------------------------------------------------------------------------- prompt tokens

def load_tokenizer():
    from transformers import AutoTokenizer
    # The tokenizer files ship with the raw records, so this needs no network or model weights.
    return AutoTokenizer.from_pretrained(str(RAW / "tokenizers" / "qwen3-14b"))


def prompt_tokens_for(tok, body: dict) -> tuple[int, bool]:
    ctk = body.get("chat_template_kwargs") or {}
    enable_thinking = bool(ctk.get("enable_thinking", True))  # tokenizer default when unset is True
    kwargs = dict(add_generation_prompt=True, enable_thinking=enable_thinking, tokenize=True)
    tools = body.get("tools")
    if tools:
        kwargs["tools"] = tools
    out = tok.apply_chat_template(body["messages"], **kwargs)
    return len(out["input_ids"]), enable_thinking


def is_context_error(response_bytes: int, prompt_tokens: int, context_limit: int) -> bool:
    """Flags requests SGLang rejected for exceeding `context_limit`: response_bytes is
    tiny (<300B -- every real completion in every one of the 18 cells checked is
    >=452B) AND prompt_tokens is over that cell's own configured limit. Found while
    rebuilding prompt-token stats in 3 cells (aflow_math 75/486, lats_math 95/299,
    swe_bench_lite 2/453; see docstring #2/#6) -- not something v1 or the verdict
    flagged, but directly relevant to both the prompt-token distribution and the
    max-observed-context claim."""
    return response_bytes < 300 and prompt_tokens > context_limit


def prompt_token_stats(tok, cell: str, agent_only: bool = False) -> dict:
    context_limit = context_limit_for(cell)
    recs = read_jsonl(TRACE_ROOT / cell / "trace.jsonl")
    toks, thinking_flags = [], []
    n_excluded = 0
    for r in recs:
        body = json.loads(r["body"])
        if agent_only and TAU_USERSIM_MARKER in body["messages"][0]["content"]:
            continue
        n, thinking = prompt_tokens_for(tok, body)
        if is_context_error(r["response_bytes"], n, context_limit):
            n_excluded += 1
            continue
        toks.append(n)
        thinking_flags.append(thinking)
    stats = summarize(toks)
    thinking_set = set(thinking_flags)
    thinking = ("ON" if thinking_set.pop() else "OFF") if len(thinking_set) == 1 else "MIXED"
    return dict(n=len(toks), n_excluded=n_excluded, thinking=thinking, **stats)


def swe_usage_stats() -> dict:
    """swe_track's own trace.events.jsonl carries real, server-reported
    usage_prompt_tokens/usage_completion_tokens for every one of the 15 instances --
    preferred over the chat-template estimate per the task spec. Also returns the
    real per-call (prompt+completion) sum for the max-observed-context column, since
    both halves come from the exact same call here (unlike every other measured-output
    cell, where the output-token source is a different capture session)."""
    by_key = swe_events_by_key()
    prompt_vals, out_vals, ctx_vals, thinking_flags = [], [], [], []
    for evs in by_key.values():
        for e in evs:
            if e["kind"] != "llm":
                continue
            p, o = e.get("usage_prompt_tokens"), e.get("usage_completion_tokens")
            if p:
                prompt_vals.append(p)
            if o:
                out_vals.append(o)
            if p and o:
                ctx_vals.append(p + o)
    # thinking mode for swe: confirmed off via llm_trace_replay/swe_bench_lite/trace.jsonl
    # chat_template_kwargs.enable_thinking (100% false, v1's finding) -- re-check here.
    for r in read_jsonl(TRACE_ROOT / "swe_bench_lite" / "trace.jsonl"):
        body = json.loads(r["body"])
        ctk = body.get("chat_template_kwargs") or {}
        thinking_flags.append(bool(ctk.get("enable_thinking", True)))
    thinking_set = set(thinking_flags)
    thinking = ("ON" if thinking_set.pop() else "OFF") if len(thinking_set) == 1 else "MIXED"
    pstats = summarize(prompt_vals)
    return dict(n=len(prompt_vals), n_excluded=0, thinking=thinking, max_ctx_paired=max(ctx_vals) if ctx_vals else None, **pstats), out_vals


# --------------------------------------------------------------------------- output tokens (measured only)

def output_tokens_lats(workload: str) -> list[int]:
    vals = []
    for events_path in sorted((E9_DIR / f"lats_{workload}").glob("*/results.events.jsonl")):
        for e in read_jsonl(events_path):
            if e.get("kind") == "llm":
                ct = e.get("usage_completion_tokens", 0)
                if ct and ct > 0:
                    vals.append(ct)
    return vals


def output_tokens_aflow(bench: str) -> list[int]:
    vals = []
    for run_log in sorted(AFLOW_DIR.glob(f"{bench}/baseline_r*/run.log")):
        text = run_log.read_text(errors="replace")
        vals.extend(int(m.group(2)) for m in TOKEN_USAGE_RE.finditer(text))
    return vals


def output_tokens_tau(tok, domain: str) -> list[int]:
    """Re-tokenizes each agent-only assistant message's plain content text (thinking
    is off for tau, confirmed no "<think>" blocks, so content IS the full completion)
    with the plain Qwen3-14B tokenizer -- no chat template, just the completion text
    itself."""
    data = json.loads(tau_json_path(domain).read_text())
    vals = []
    for entry in data:
        for m in entry.get("traj", []):
            if m.get("role") == "assistant":
                content = m.get("content") or ""
                vals.append(len(tok(content, add_special_tokens=False)["input_ids"]))
    return vals


# --------------------------------------------------------------------------- quality

def load_quality_summary() -> dict:
    out = {}
    with (FIGS_DATA / "quality_summary.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            out[(row["agent"], row["workload"])] = row
    return out


def quality_rate(cell: str, quality: dict) -> tuple[str, str]:
    row = quality.get(QUALITY_KEY[cell])
    if row is None or row["baseline_mean"] == "n/a":
        return "n/a", "no comparison-arm row in quality_summary.csv for this cell (see its own note column)"
    val = float(row["baseline_mean"])
    note = row["note"].strip()
    if "over 10 tasks" in note:
        # tau's baseline_mean is a MEAN COUNT of successes out of 10 tasks (across
        # baseline_n repeats), not already a 0-1 rate -- verdict B.3.
        return f"{val / 10:.2f}", f"baseline_mean/10 -- quality_summary.csv note says '{note}' (mean count, not a rate)"
    baseline_n = row["baseline_n"]
    if baseline_n == "1":
        # single-rep cells: baseline_mean IS that one rep's quality_accuracy -- verified
        # to match this cell's own Fig.4-campaign CSV exactly (e.g. react_hotpotqa: both 0.6).
        detail = "already a 0-1 rate; baseline_n=1, matches this cell's own quality_accuracy column in its Fig.4-campaign CSV exactly"
    else:
        # pooled over baseline_n>1 independent reps (quality_summary.csv's own baseline_std
        # column carries the spread) -- will not necessarily equal any single rep's own
        # quality_accuracy (e.g. this script's Fig.4-campaign rep), only their mean.
        detail = f"already a 0-1 rate; mean over baseline_n={baseline_n} independent reps (std={row['baseline_std']}), not necessarily equal to any single rep's own quality_accuracy"
    return f"{val:.2f}", f"quality_summary.csv baseline_mean ({detail})"


# --------------------------------------------------------------------------- tau historical (recheck of v1)

def build_tau_historical(report: list[str]) -> list[dict]:
    rows = []
    for path in sorted(TAU_HIST_DIR.glob("*.json")):
        model = path.stem.rsplit("-", 1)[0].replace("-new", "")
        domain = "airline" if "airline" in path.stem else "retail"
        data = json.loads(path.read_text())
        turns, rewards = [], []
        for entry in data:
            traj = entry.get("traj", [])
            turns.append(sum(1 for m in traj if m.get("role") == "assistant"))
            rewards.append(entry.get("reward", 0.0))
        n_tasks = len({e["task_id"] for e in data})
        n_trials = len(data)
        row = dict(source_file=path.name, model=model, domain=domain, n_tasks=n_tasks, n_trials=n_trials,
                   trials_per_task=round(n_trials / n_tasks, 2),
                   assistant_turns_per_trial_mean=round(st.mean(turns), 2),
                   mean_reward=round(st.mean(rewards), 3),
                   denominator_note="pass^k over n_tasks x trials_per_task (historical harness); NOT the same "
                                     "denominator as the local capture's 10 tasks x 1 trial each -- not a strictly "
                                     "apples-to-apples comparison (verdict section E)")
        rows.append(row)
        report.append(f"  {path.name}: n_tasks={n_tasks} n_trials={n_trials} turns/trial mean={row['assistant_turns_per_trial_mean']} mean_reward={row['mean_reward']}")
    return rows


# --------------------------------------------------------------------------- main per-cell assembly

def build_row(meta: dict, tok, m1: dict, quality: dict, report: list[str]) -> dict:
    cell, framework, workload = meta["cell"], meta["framework"], meta["workload"]
    report.append(f"Processing {cell} ...")

    llm_minmax = tool_minmax = None
    split_note = ""

    if cell.startswith("react_"):
        c = calls_agentbench_math(cell) if cell == "react_math" else calls_agentbench(cell)
        llm_minmax, tool_minmax = minmax_react(cell)
        split_note = "real per-task split: finish-marker boundary (Action: finish[...]), same rule v1 validated"
        calls_source = ("e9_t0_matrix/react_math/baseline_r1/results.csv (last row) + results.events.jsonl (last retry segment)"
                         if cell == "react_math" else
                         "unified_matrix_14b/P_Object_observe_raw.{csv,events.jsonl} (Fig.4's own source)")
    elif cell.startswith("llmcompiler_"):
        if cell == "llmcompiler_math":
            c = calls_agentbench(cell); calls_source = "llmcompiler_math_cell/P_Object_observe_raw.csv (Fig.4's own source)"
        elif cell == "llmcompiler_humaneval":
            c = calls_agentbench(cell); calls_source = "llmcompiler_humaneval_cell/P_Object_observe_raw.csv (Fig.4's own source)"
        else:
            c = calls_agentbench(cell); calls_source = "unified_matrix_14b/P_Object_observe_raw.csv (Fig.4's own source)"
        split_note = ("mean only: LLMCompiler's own 'finish' tool-call count is inconsistent across workloads in "
                      "this campaign too (0/10 hotpotqa, 6/10 math, 22/10 humaneval -- re-checked here, same "
                      "pattern v1 found) so it cannot mark task boundaries, and the alternating planner/executor "
                      "call shapes defeat content-anchor grouping (v1's method note); no other verified task "
                      "boundary exists")
    elif cell == "lats_hotpotqa":
        c = calls_agentbench(cell)
        llm_minmax, tool_minmax = minmax_lats_hotpotqa()
        split_note = "real per-task split: sample_index field (verified non-constant, 10 distinct buckets)"
        calls_source = "unified_matrix_14b/P_Object_observe_raw.{csv,events.jsonl} (Fig.4's own source)"
    elif cell == "lats_math":
        c = calls_agentbench_math(cell)
        split_note = "mean only: sample_index is constant in this campaign too (re-checked); no other verified boundary"
        calls_source = "e9_t0_matrix/lats_math/baseline_r1/results.csv (last row) + results.events.jsonl (last retry segment)"
    elif cell == "lats_humaneval":
        c = calls_agentbench(cell)
        split_note = "mean only: sample_index is constant in this campaign too (re-checked); no other verified boundary"
        calls_source = "unified_matrix_14b/P_Object_observe_raw.{csv,events.jsonl} (Fig.4's own source)"
    elif cell.startswith("abmcts_"):
        wl = workload.lower()
        c = calls_abmcts(wl)
        if cell == "abmcts_humaneval":
            split_note = "mean only: task_index split is byte-identical across both independent reps ([2,2,2,2,2,2,2,2,2,81] both times) -- too suspicious to trust as a real distribution (verdict B.5)"
        else:
            llm_minmax, tool_minmax = minmax_abmcts(wl)
            split_note = "real per-task split: task_index field, pooled across both baseline reps (10 tasks x 2 reps = 20 values)"
        calls_source = f"abmcts_probe_v2/{wl}/baseline_r{{1,2}}/results.{{csv,events.jsonl}} (both ok reps, Fig.4's own source)"
    elif cell.startswith("aflow_"):
        bench = {"aflow_hotpotqa": "HotpotQA", "aflow_math": "MATH", "aflow_humaneval": "HumanEval"}[cell]
        c = calls_aflow(bench)
        split_note = ("mean only: AFlow interleaves optimizer rounds over the validation set in one trace (no "
                      "per-task call boundary exists in proxy_log.jsonl/tool_events.jsonl); mean = total / validation_n(=15)")
        calls_source = f"e10_aflow_v2/{bench}/baseline_r{{1,2}}/{{proxy_log,tool_events}}.jsonl (r1+r2 only -- matches the frozen Fig.4 CSV exactly; r3-r7 have since landed but are excluded to stay consistent with the published figure, see module docstring #1)"
    elif cell == "swe_bench_lite":
        c = calls_swe()
        llm_minmax, tool_minmax = c["llm_per_task"], c["tool_per_task"]
        split_note = "real per-task split: agent_key IS the SWE-bench instance id (15 instances, exact)"
        calls_source = "swe_track/{swe_lite_smoke_20260715_235151,swe_lite_smoke_20260716_004806}/trace.events.jsonl (Fig.4's own 15-instance SWE_TRACE_PATHS)"
    else:  # tau_airline / tau_retail
        domain = cell.split("_")[1]
        c = calls_tau(domain)
        llm_minmax = c["llm_per_task"]
        split_note = "real per-task split: role=='assistant' count in each task's own trajectory (agent-only, exact); tool_calls has no per-task breakdown anywhere (aggregate only)"
        calls_source = f"tau_m1_timing/tau_logs/{domain}/*.json (agent-only LLM calls, real per-task) + tau_m1_timing.csv (tool_calls aggregate, tasks=15) -- Fig.4's own source"

    n_tasks = c["n_tasks"]
    fig4_check = check_fig4(cell, c["tool_calls"], n_tasks, m1, report, llm_calls=c.get("llm_calls") if cell.startswith("tau_") else None)

    llm_min = min(llm_minmax) if llm_minmax else "n/a"
    llm_max = max(llm_minmax) if llm_minmax else "n/a"
    tool_min = min(tool_minmax) if tool_minmax else "n/a"
    tool_max = max(tool_minmax) if tool_minmax else "n/a"

    # ---- prompt tokens ----
    if cell == "swe_bench_lite":
        pt, out_vals_from_prompt_step = swe_usage_stats()
        prompt_source = "swe_track trace.events.jsonl usage_prompt_tokens (real, server-reported, all 15 instances -- preferred over a chat-template estimate)"
    else:
        pt = prompt_token_stats(tok, cell, agent_only=cell.startswith("tau_"))
        prompt_source = (f"llm_trace_replay/{cell}/trace.jsonl (representative capture, Qwen3-14B chat template; "
                          f"{'agent-only requests, ' if cell.startswith('tau_') else ''}"
                          f"{pt['n_excluded']} context-length-exceeded error response(s) excluded)"
                          if pt["n_excluded"] else
                          f"llm_trace_replay/{cell}/trace.jsonl (representative capture, Qwen3-14B chat template"
                          f"{', agent-only requests' if cell.startswith('tau_') else ''})")

    # ---- output tokens (measured only) ----
    max_ctx_note = ""
    if cell.startswith("lats_"):
        out_vals = output_tokens_lats(workload.lower())
        out_source = f"e9_t0_matrix/lats_{workload.lower()}/*/results.events.jsonl usage_completion_tokens (all reps/arms pooled, {len(out_vals)} real measured calls)"
    elif cell.startswith("aflow_"):
        bench = {"aflow_hotpotqa": "HotpotQA", "aflow_math": "MATH", "aflow_humaneval": "HumanEval"}[cell]
        out_vals = output_tokens_aflow(bench)
        out_source = f"e10_aflow_v2/{bench}/baseline_r*/run.log 'Token usage: N input + M output' lines (all available reps, {len(out_vals)} real measured calls)"
    elif cell == "swe_bench_lite":
        out_vals = out_vals_from_prompt_step
        out_source = f"swe_track trace.events.jsonl usage_completion_tokens (real, server-reported, {len(out_vals)} calls)"
    elif cell.startswith("tau_"):
        domain = cell.split("_")[1]
        out_vals = output_tokens_tau(tok, domain)
        out_source = f"tau_m1_timing/tau_logs/{domain}/*.json agent-only assistant content, re-tokenized (plain Qwen3-14B tokenizer, thinking off, {len(out_vals)} calls)"
    else:
        out_vals = []
        out_source = "n/a: streamed responses, server never logged completion usage (usage_completion_tokens==0 for every call in this campaign too); no response text stored anywhere to re-tokenize"

    ot = summarize(out_vals) if out_vals else dict(mean="n/a", p50="n/a", p95="n/a", max="n/a")

    # ---- max observed context vs configured limit (item 6) ----
    # max_context_tokens_observed is always a REAL, call-level number: for swe_bench_lite
    # that is the real (prompt+completion) sum for one actual call (both halves come from
    # the same swe_track event); for every other cell it is the max PROMPT alone (real,
    # call-level, from the same source as the prompt-token stats above) -- a request's
    # prompt must, by itself, already fit inside the configured context before any
    # generation even starts (exactly why the excluded context-error calls got rejected),
    # so this is a meaningful, apples-to-apples number to hold against the configured
    # limit. We deliberately do NOT add this cell's measured output-token mean/p50 (from a
    # DIFFERENT capture session for lats/aflow/tau) on top -- summing two independently-
    # observed maxima from unrelated calls is not a real observation and, in an earlier
    # version of this script, produced a fabricated "upper bound" that spuriously exceeded
    # several cells' configured limits even though no single real request ever did.
    context_limit = context_limit_for(cell)
    if cell == "swe_bench_lite" and pt.get("max_ctx_paired"):
        max_ctx = pt["max_ctx_paired"]
        max_ctx_note = "real per-call (prompt+completion) max, same call, same source (swe_track)"
    else:
        max_ctx = pt["max"]
        max_ctx_note = "max PROMPT tokens observed (real, call-level, llm_trace_replay)"
        if out_vals:
            max_ctx_note += (f"; output tokens for this cell are measured separately (mean={ot['mean']}, "
                              f"p50={ot['p50']}, different capture session) so a true same-call peak would be "
                              f"somewhat higher, but not quantifiable exactly here")
        else:
            max_ctx_note += "; output tokens not measured for this cell, so true peak context may be somewhat higher"
    headroom = context_limit - max_ctx if isinstance(max_ctx, (int, float)) else None
    if headroom is not None and headroom < context_limit * 0.1:
        max_ctx_note += f" | NEAR configured limit: {headroom:.0f} tokens of headroom left (limit={context_limit})"

    q_rate, q_note = quality_rate(cell, quality)

    return {
        "cell": cell, "agent_framework": framework, "workload": workload, "n_tasks": n_tasks,
        "enable_thinking": pt["thinking"], "configured_context_tokens": context_limit,
        "llm_calls_total": c["llm_calls"],
        "llm_calls_per_task_mean": round(c["llm_calls"] / n_tasks, 2),
        "llm_calls_per_task_min": llm_min, "llm_calls_per_task_max": llm_max,
        "llm_calls_split_note": split_note,
        "tool_calls_total": c["tool_calls"],
        "tool_calls_per_task_mean": round(c["tool_calls"] / n_tasks, 2),
        "tool_calls_per_task_min": tool_min, "tool_calls_per_task_max": tool_max,
        "tool_calls_definition": "external tools only: kind=='tool' and not is_finish_or_reset (== is_external_tool on this schema); excludes finish/reset markers and internal helpers, matching paper_figs/m1.py exactly",
        "calls_source_campaign": calls_source,
        "fig4_cross_check": fig4_check,
        "prompt_tokens_n": pt["n"], "prompt_tokens_n_excluded_context_error": pt["n_excluded"],
        "prompt_tokens_mean": pt["mean"], "prompt_tokens_p50": pt["p50"], "prompt_tokens_p95": pt["p95"], "prompt_tokens_max": pt["max"],
        "prompt_tokens_source_campaign": prompt_source,
        "output_tokens_n_measured": len(out_vals),
        "output_tokens_mean": ot["mean"], "output_tokens_p50": ot["p50"],
        "output_tokens_source": out_source,
        "max_context_tokens_observed": max_ctx,
        "max_context_note": max_ctx_note,
        "quality_rate": q_rate, "quality_source_note": q_note,
    }


# --------------------------------------------------------------------------- write + main

def write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def write_per_task_csv(path: Path, rows: list[dict]) -> None:
    """Long-format per-task/per-instance breakdown for every cell with a verified real
    split (auditability -- lets the verifier spot-check min/max without re-running the
    whole script)."""
    fieldnames = ["cell", "task_id", "llm_calls", "tool_calls"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    report: list[str] = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    report.append(f"Tokenizer: {TOKENIZER_NAME} (HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE')}, TRANSFORMERS_OFFLINE={os.environ.get('TRANSFORMERS_OFFLINE')})")
    tok = load_tokenizer()
    report.append(f"  vocab_size={tok.vocab_size} model_max_length={tok.model_max_length}")

    m1 = load_m1_csv()
    quality = load_quality_summary()

    rows = []
    per_task_rows = []
    for meta in CELLS:
        row = build_row(meta, tok, m1, quality, report)
        rows.append(row)
        # re-derive the per-task lists once more for the audit CSV (cheap; keeps
        # build_row()'s return value flat/CSV-friendly instead of embedding lists).
        cell = meta["cell"]
        if cell.startswith("react_"):
            llm_mm, tool_mm = minmax_react(cell)
        elif cell == "lats_hotpotqa":
            llm_mm, tool_mm = minmax_lats_hotpotqa()
        elif cell in ("abmcts_hotpotqa", "abmcts_math"):
            llm_mm, tool_mm = minmax_abmcts(meta["workload"].lower())
        elif cell == "swe_bench_lite":
            c = calls_swe(); llm_mm, tool_mm = c["llm_per_task"], c["tool_per_task"]
        elif cell.startswith("tau_"):
            c = calls_tau(cell.split("_")[1]); llm_mm, tool_mm = c["llm_per_task"], [None] * len(c["llm_per_task"])
        else:
            llm_mm = tool_mm = None
        if llm_mm:
            for i, (lc, tc) in enumerate(zip(llm_mm, tool_mm)):
                per_task_rows.append({"cell": cell, "task_id": i, "llm_calls": lc, "tool_calls": tc if tc is not None else "n/a"})

    csv_path = OUT_DIR / "bench_characterization_v2.csv"
    write_csv(csv_path, rows)
    report.append(f"\nWrote {csv_path} ({len(rows)} rows)")

    per_task_path = OUT_DIR / "llm_calls_per_task_v2.csv"
    write_per_task_csv(per_task_path, per_task_rows)
    report.append(f"Wrote {per_task_path} ({len(per_task_rows)} rows)")

    report.append("\ntau-bench historical trajectories (vendor transcripts, recheck of v1):")
    tau_hist_rows = build_tau_historical(report)
    tau_hist_path = OUT_DIR / "tau_historical_v2.csv"
    write_csv(tau_hist_path, tau_hist_rows)
    report.append(f"Wrote {tau_hist_path} ({len(tau_hist_rows)} rows)")

    print("\n".join(report))


if __name__ == "__main__":
    main()
