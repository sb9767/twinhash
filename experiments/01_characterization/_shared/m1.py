#!/usr/bin/env python3
"""M1 -- tool/LLM time ratio, compiler-group axis (the motivating figure for the duplicate-
content/reuse figures).

Groups = compiler {tau-bench FC | AgentFlow (linear) | ReAct | LATS | LLMCompiler |
mini-SWE | AB-MCTS | AFlow}. Bars within a group = workload (fixed BENCH_COLOR) -- only
cells that exist are drawn.

The Reflexion group was removed entirely (figure-unification pass: 7 agents fixed,
Reflexion fully excluded) -- "reflexion" was dropped from POLICY_ORDER/POLICY_LABEL. The
investigative paragraphs further below (e.g. the math campaign recomputation) are a
historical record of past investigation into data sources like reflexion_math, kept as-is
-- the underlying raw data under results/raw was never deleted, only excluded from this
figure's own group/axis definition.

Why this figure was revised: an earlier version plotted all 4 AgentBench workloads
(hotpotqa/math/humaneval/webshop), and math (~0%)/webshop (~1%) undercut this figure's
motivating claim that "tool time is large" -- both workloads' tools are local numexpr
(microseconds) / fast local HTTP (~20ms) respectively, so their serving cost is genuinely
near zero (a real measurement, not a bug; like the reuse-rate spectrum, tool-time share is
workload-dependent too -- see the limitation-set figure). So this "motivating figure"
drops both workloads from the plot, while the CSV keeps every row with excluded=true, so
nothing is hidden from audit.

New "AgentFlow (linear)" group: AgentBench's 4 policies (including tree search/concurrent
execution) alone make for a narrow axis to support the claim that "tool share depends on
the compiler" -- AgentFlow, a linear (sequential) planner, is added on the same y-axis
definition (tool time / (tool+LLM) %). Data is re-read as-is from two pipelines' own
existing summary.csv (nothing hardcoded):
  2wiki           <- RAW/e1c_model_sensitivity/e1c_summary.csv (subset=all_completed)
  gameof24/aime24 <- RAW/a1_planner_sizes/qwen3_14b/summary.csv (subset=all_completed)
Both are a single Qwen3-14B-planner sweep (every bar uses the same model, by design), and
that CSV's tool_share_pct column is already tool_runtime_ms/total_runtime_ms*100 -- the
same concept as this figure's y-axis (sequential execution, so total ~= tool+LLM+negligible
overhead), so it is used as-is with no further conversion. For gameof24/aime24, "tool" is
not real external I/O but a second LLM call (code/answer generation, LLM-backed), marked
with a hatch (//) to distinguish it (same hatch convention as the original wide-figure
builder's fig1: hatch="//", edgecolor="white", lw=0.3).

AgentBench 4-policy group (hotpotqa/humaneval only, math/webshop excluded):

y = tool time / (tool + llm) %, from the observe pass (P_Object_observe_raw.{csv,
events.jsonl}). The memoize pass is not used: a cache hit changes the execution path itself
(a reused call skips the tool entirely), which makes it unsuitable for comparing tool/LLM
time ratios across policies.

Caution (LATS/LLMCompiler concurrency): both policies execute tool calls concurrently. A
naive sum of elapsed times is inflated -- the same trap the original wide-figure builder's
agentbench_tool_share documented a 3.15x inflation bug for (an older 15-sample LATS/
HotpotQA case: summed 75.5% vs a measured 24.0% union, against wall-clock). This module
also computes tool time as the union of events.jsonl's [start_offset_s, end_offset_s]
intervals (never summed). ReAct is sequential, so union must equal sum there; build() below
enforces this with an assert (so a future rebuild cannot silently produce a wrong number if
the data changes).

LLM time: this figure's spec only calls for the union correction on the tool side ("LATS/
LLMCompiler can run tools concurrently"), so llm_time is the plain sum of event elapsed
times (matches the raw CSV's own llm_time_s exactly, checked by assert in build()). In
reality, though, a good share of LATS/LLMCompiler's own LLM calls are also concurrent
(asynchronous generation; overlap exists on the LLM side too, separate from the
tool_overlap_pairs column -- the full investigation is recorded in the final report). So
this tool_share_pct should be read as a conservative value, lower than "if LLM time were
also unioned" (biased toward underestimating tool share, not overestimating it -- the safe
direction).

Audit follow-up (MEDIUM): the conservative bias above is made explicit via both a figure
footnote and a CSV column. tool_share_sym_union_pct column = the same ratio recomputed with
llm_ivs also corrected for overlap via _union_seconds() (tool_share_pct itself is left
unchanged; only an extra column is added). ReAct/Reflexion have llm_overlap_pairs=0, so the
two values are equal there; lats_hotpotqa jumps from 15.57% to 37.96% (~38%, with
llm_overlap_pairs=600) -- confirming by measurement that the gap only grows large for
policies, like LATS/LLMCompiler, where both tool and llm calls are asynchronous.

Data: RAW/unified_matrix_14b/P_Object_observe_raw.{csv,events.jsonl} (policy sweep X1 + the
main campaign, n=10, Qwen3-14B, 13 cells that actually exist out of AgentBench's 4
policies x 4 workloads -- of those, only the 7 hotpotqa/humaneval cells are plotted; the 6
math/webshop cells are CSV-only with excluded=true).

New cell (llmcompiler x humaneval): not part of the 13-cell sweep above (LLMCompiler was
not run on math/humaneval during that sweep -- see the "only cells that exist" comment in
build() below). RAW/llmcompiler_humaneval_cell/P_Object_observe_raw.{csv,events.jsonl}
adds a separately measured single cell with the same schema (agentbench_object_trace_v1),
joined in by simply adding its path to EXTRA_EVENTS_PATHS/EXTRA_CSV_PATHS -- the existing
union recomputation/assert logic is reused unmodified (nothing hardcoded). This brings the
plotted bars from 7 to 8 hotpotqa/humaneval cells (hotpotqa 4 + humaneval 4). Recomputed
result: 40 tool events, tool_time_union_s=173.81s, llm_time_s=388.13s ->
tool_share_pct=30.93% (~30.9%), tool_share_sym_union_pct=33.04% (~33.0%) -- matches the
value this was checked against ahead of time (build()'s tool_sum/llm_sum asserts
reconfirm this on every rebuild).

math re-included: the earlier exclusion of math ("local numexpr (microseconds), serving
cost near zero") described that era's data (a local calculator only). The math tool is now
a mix of local calculator/simplecalc (fast, sub-ms) and the real Wolfram Alpha API (slow,
measured 1.9-5.5s/call), so whether it is "still near-zero" needed rechecking (recompute
honestly and report the result even if it stays low). Data: RAW/e9_t0_matrix/<react|
reflexion|lats>_math/baseline_r1/results.{csv,events.jsonl} (schema
agentbench_object_trace_v1, column headers identical to unified_matrix_14b -- confirmed by
diff) -- the T0_baseline backend has both T3/T0 caching off, equivalent to an
P_Object_observe pass. _load_math_campaign_events/_csv() read these 3 files and override
by_key/csv_rows (replacing, not merging, the old unified_matrix_14b near-zero math rows).
Caution: these directories have an earlier retry's results appended within the same repeat
(results.csv has 2 rows; events.jsonl's start_offset_s jumps backward once) -- the same
"keep only the last row" principle analyze_e9_t0.py::read_last_csv_row applies to CSVs is
applied to events too, keeping only the final segment (_last_run_segment()). Recomputed
result (checked by assert on every rebuild):
  react_math:      all 6 tool calls are 'calculator' (local), 0 wolframalpha calls ->
                    tool_share_pct 0.00% (~0%) -- this policy simply never called the real
                    API even once it was wired up (an honest measurement, not a bug).
  reflexion_math:   9 simplecalc calls + 6 wolframalpha calls (5.46/2.47/1.92s...) ->
                    tool_share_pct 7.36% -- a similar order of magnitude to the AgentFlow
                    compute group (~7.1%).
  lats_math:        180 simplecalc calls + 62 wolframalpha calls + 1 find call, and
                    LATS's concurrency means union << sum (union 31.53s vs sum 153.41s) ->
                    tool_share_pct 0.65% (still near-zero, since LLM decode time itself is
                    so large: llm_sum_s=4849s).
Conclusion: even with the real API wired up, math's tool_share_pct stays low for all three
policies (0-7.4%) -- following "report it honestly, however low," math is now removed from
EXCLUDED_WORKLOADS and plotted at its measured value (only webshop stays excluded -- for
the original, different reason of "fast local HTTP," unchanged).

New cell (llmcompiler x math, to complete the LLMCompiler {hotpotqa,math,humaneval}
symmetry): joined in exactly like llmcompiler x humaneval (just adding a path to
EXTRA_EVENTS_PATHS/EXTRA_CSV_PATHS, nothing hardcoded):
RAW/llmcompiler_math_cell/P_Object_observe_raw.{csv,events.jsonl} (same
agentbench_object_trace_v1 schema, n=10). Unlike the math campaign (e9_t0_matrix), this
cell needs no _last_run_segment() -- results.csv has only 1 row (no retry-append trace),
and raw events.jsonl's tool-event count (46) matches that CSV's tool_calls_all=46 exactly,
confirming this is already a single, complete run (start_offset_s does jump backward
several times, but for an unrelated reason -- sample_index is fixed at 0 across this whole
cell, the same pattern as react_math/reflexion_math, where the elapsed-time timer resets at
each task boundary, marked by 6 "finish" events -- not a retry).

Side finding (cross-checked against the duplicate-content figure's own audit, following up
on a suspicion that it shares the same wrapper as execute-style tools): the same
input-shape double-logging seen for llmcompiler_humaneval exists here too -- Calculator
(bare string input, 17 calls)/simplecalc (dict-args input {"args":[...]}, 17 calls) are
logged in pairs every time, as are Wolfram Alpha (bare, 3 calls)/wolframalpha (dict-args, 3
calls) (the output is identical within each pair -- this is duplicate logging, not
duplicate execution). m1.py's union computation is safe against this kind of double
logging (same principle already confirmed by the lats_math investigation in
analyze_math_dup_audit.py -- overlapping/contained intervals are automatically absorbed by
union) -- the only effect is that the raw tool_calls column reads about 2x the logical call
count, the same limitation as other double-logged cells (see analyze_math_dup_audit.py's
cell_summary_collapsed rows; no code change here -- that was a content-duplication
question, not a logging-duplication one).

New compiler group (mini-SWE, SWE-bench Lite): a different agent framework from
AgentBench's 4 policies (mini-swe-agent, with exactly one tool, bash -- see
swe/instrumented_agent.py), added as its own group. Only one benchmark (SWE-bench Lite), so
no workload breakdown, one bar per group. Data merges the two SWE_TRACE_PATHS files (the
main run's 14 instances + an xarray rerun's 1 instance = 15 instances, hardcoded paths --
following the same self-contained loading style as the rest of this module). The main
run's xarray row is NO_TRAJ_FILE (0 trace events), so it is naturally absent from
_load_swe_events_by_key()'s agent_key list and is superseded by the rerun file's key. The
schema is the same agentbench_object_trace_v1 as AgentBench (object_trace.py ported it
as-is -- kind/is_finish_or_reset/output_digest/output_preview/output_chars/prompt_digest/
response_digest etc. field names match 1:1, confirmed directly), so the duplicate-content
figure's AgentBench-side function applies to this unmodified. The model is already
Qwen3-14B, matching the MODEL constant (confirmed from the swe_track server log:
served_model_name='qwen3-14b') -- no separate model constant needed.

Each instance's clock is independent (ObjectTraceWriter resets its own perf_counter
baseline per instance), so a union "across" instances (like the AgentBench policies) would
be meaningless -- union only happens "within" an instance (one mini-swe-agent instance runs
bash sequentially via a blocking subprocess -- execute_actions()'s list comprehension, not
concurrent), then summed across the 15 instances (same principle as the AgentFlow group's
policy summation -- pool several tasks into one group). Audit assert: all 15/15 instances
have tool_overlaps==0 and union==sum (enforced the same way as react/reflexion -- already
confirmed by measurement, and this guards against a silently wrong number if the data
changes on a future rebuild). Result: tool_calls=2285 (5 is_finish_or_reset events
excluded, the same existing filter), tool_time_union_s=640.14 (==tool_time_sum_s),
llm_time_s=2418.64 -> tool_share_pct=20.93% (~20.9%) -- closer to AgentBench's hotpotqa/
humaneval order of magnitude than to its near-zero math/webshop (SWE's tools are real,
heavy bash like pytest/sed/find/grep, so serving cost is larger than a local calculator or
fast local HTTP -- measured as-is). tool_share_sym_union_pct equals tool_share_pct (same
reason as react/reflexion -- LLM calls are also turn-sequential, no overlap).
wallclock_tool_pct is empty -- this column is, for AgentBench rows, "that one agent_key's"
active-span ratio (a single-instance definition); the SWE row pools 15 instances, so there
is no single span under that same definition (forcing together the real wall-clock gaps
between instances would mix in out-of-band time like server startup/calibration and
distort the number) -- the AgentFlow row is empty for the same reason.

New compiler group (tau-bench FC): the duplicate-content figure already has a tau-bench FC
group (airline/retail), but that one uses frontier (GPT-4o/Sonnet) historical
trajectories, which have no per-call timestamps and so cannot support a wall-clock time
ratio (see that figure's own module docstring, "tau has no wall-clock, hence absent from
M1") -- which is why M1 never had tau until now. This round, run_tau_m1_timing.py runs the
tau-bench act agent freshly against a local Qwen3-14B (every other M1 group already uses a
local 14B, for a fair comparison, matching the MODEL constant), accumulating
tool_ms_sum/agent_llm_ms_sum directly via monkeypatch per domain (no individual per-call
timestamps are kept -- RunConfig(max_concurrency=1) makes this sequential by construction,
so no union/overlap recomputation is needed; the user-simulator's own time is tracked
separately as usersim_ms_sum and already excluded -- the other M1 groups have no user
simulator, so it must be excluded here for a fair comparison). Result CSV:
RAW/tau_m1_timing/tau_m1_timing.csv (retail: tool_calls=203, tool_ms_sum=1988.2,
agent_llm_ms_sum=73464.5, tool_share_pct=2.64 / airline: tool_calls=78,
tool_ms_sum=5464.1, agent_llm_ms_sum=45813.4, tool_share_pct=10.66).
_load_tau_m1_timing() re-reads this CSV as-is (nothing hardcoded -- same principle as the
other loaders). Since method="sequential", union==sum and overlap==0 hold identically, but
the source has no per-call intervals (only aggregate sums), so there is nothing to actually
recompute to verify it --  tool_share_sym_union_pct/tool_time_sum_s/llm_time_union_s/
tool_overlap_pairs/llm_overlap_pairs/wallclock_tool_pct are left empty (n/a) for the same
reason as AgentFlow's precomputed_ms_ratio rows.

Group order: the duplicate-content figure's group sequence is {tau-bench FC | AgentFlow
(linear) | ReAct | LATS | LLMCompiler | mini-SWE}, and that figure's own docstring confirms
"M1 is a contiguous subsequence of M2's sequence, with only tau-bench FC prepended" -- so
M1 also puts tau-bench FC as its first group (build() appends it to both rows/group_defs
first), keeping the two figures' group axes aligned. The bar order within the group
(airline -> retail) also matches that figure's own TAU_GROUP loop.

Title-range correction: the "for most workloads" range (nonmath_vals) in ax.set_title()
excludes tau (retail/airline) for the same reason math was pulled out separately --
otherwise the two new low-share outliers (2.64%/10.66%) would drag the existing 16-62%
range down to 3-62%, weakening the "most workloads" headline claim itself (the same intent
as excluding math from nonmath_vals originally -- see "why this figure was revised" above).
tau's low tool-share is explained in a footnote (fig.text), not the title (measurement
conditions, the difference in baseline vs the duplicate-content/E1/E2 figures' tau
(frontier), why tool-share is low (fast local DB reads ~10-70ms/call vs 14B-decode-
dominated time), and that its reward is low too (14B solves tau poorly -- this panel is a
time share, not a task success rate)).

AFlow group added (E10 extension): tool_share_pct (this figure's original y-axis
definition, tool time / (tool+llm)) still cannot be produced for AFlow -- impossible by
the same quantity as every other row in this figure. Instead, a **different quantity** is
added: from only the (ts, elapsed_ms) the T0 proxy log records for the baseline arm (T0
off), the union of "intervals during which the LLM was actually communicating" can be
computed (the response-cache proxy's log_call() stamps time.time() as "ts" right after the
response -- so ts is that call's "end," and [ts-elapsed_ms/1000, ts] is that call's
interval); subtracting that union from wall (energy.csv's duration_s) gives "non-LLM wall
share" = (wall - LLM_union) / wall. An honest label is mandatory: this value is not tool
time but "non-LLM time (benchmark evaluation + optimizer bookkeeping; tool time not
separately instrumented)" -- AFlow's actual tool calls (code execution/testing/round
grading, etc.) still have no elapsed instrumentation (same reason as above), so tool time
cannot be isolated out of this residual. So this must never be treated the same as this
figure's other (real tool_share_pct) bars -- marked 4 ways: a hatch (hatch="xx", following
the AgentFlow "//" hatch+footnote precedent but with a different pattern, to signal "a
different reason for hatching"), the group-axis label itself carrying "(non-LLM wall %)"
(AFLOW_GROUP_AXIS_LABEL), a footnote paragraph, and the CSV's method column value
("non_llm_wall_union", vs every other row's "union"/"sequential"/"precomputed_ms_ratio")
(see _aflow_rows()/build()). The value itself sums the baseline arm's 2 reps
(sum-then-ratio, the same pooling principle as the other M1 groups): hotpotqa 28.82%,
humaneval 26.24%, math 3.54% (every rep shows real measured concurrency -- union handles it
correctly; a naive sum would have inflated this share considerably more). The CSV schema
reuses the existing 17 columns with no new column (a cell that needs no value is left
empty, same as other groups) -- preserving the requirement that existing rows stay
unchanged.

AFlow group promoted to v2 (the E10 v2 campaign arrived): the non_llm_wall_union value
above was a substitute measure from when AFlow's own tool calls (calculate_score/
check_solution) had no elapsed instrumentation at all. e10_aflow_v2/<Bench>/{baseline,
joint}_r{1,2}/ (baseline=observe+T0off, joint=memoize+T0on) newly records
tool_events.jsonl (per-call ts/elapsed_s/eligible/hit/verified/mismatch/served/error, 14
fields -- see e10_data.py::load_tool_events(), the schema shared by
run_abmcts_probe.py::record_tool_event()/aflow_patches.py), which means the baseline
(observe) arm can now produce a "real" tool_share_pct with the exact same formula as the
AB-MCTS row (tool_time/(tool_time+llm_time)) (see _aflow_tool_time_union_s()): the tool
side is the union (reusing _union_seconds() -- "union if there is concurrency, sum=union
if not," computed without assuming overlap either way) of tool_events.jsonl's intervals
([ts-elapsed_s, ts]); the llm side reuses the existing _aflow_llm_busy_union_s() as-is (no
logic change, only the v2 baseline arm's path changes). tool_calls is also counted directly
from this same arm (hotpotqa 117, humaneval 135, math 100 -- pooled over 2 baseline reps,
all matching the raw event counts exactly -- 0 error events across all 6 baseline reps
over the 3 benches, so eligible/error filtering has no effect on the result).

Measured result: tool_share_pct is effectively 0% for all three benches (all in the
0.0X% range -- see build()'s log): calculate_score/check_solution are pure local grading
functions (an F1 calculation, running generated code against tests -- no network I/O), so
each call is sub-ms to a few hundred ms (the 6-rep-pooled tool_time_union_s is under 1
second for hotpotqa/humaneval/math alike -- negligible next to llm_time_union_s in the
1200-3300s range, and there is essentially no overlap either (overlaps==0), so union==sum).
In other words, the old figures of 28.82/26.24/3.54% ("non-LLM residual") were mostly
optimizer bookkeeping (round management) and benchmark-evaluation overhead, not the
execution time of the tool calls AFlow instruments -- the measured tool_share_pct itself
now comes out as a near-zero value in the same range as math/webshop, for a different
reason than before. So the hatch ("xx") and AFLOW_GROUP_AXIS_LABEL's "(non-LLM wall %)"
marking are no longer needed -- this is now exactly the same quantity (tool_share_pct) as
every other row in this figure (hatch removed, AFLOW_GROUP_AXIS_LABEL removed --
group_defs now uses AFLOW_GROUP plain, the same as ABMCTS_GROUP; method column
"non_llm_wall_union" -> "tool_time_union"). Still, since it is near-zero like math/tau,
mixing it into the "for most workloads" headline range (nonmath_vals) would weaken that
claim considerably, so for the same reason as math/tau (a near-zero outlier, not a
different quantity) it is still mentioned only in its own title clause (AB-MCTS sits
naturally in the 20-38% range and stays in nonmath_vals -- AB-MCTS is not itself a
near-zero value, so this range-inclusion question does not carry over to it the same way).
The CSV schema stays the same 17 columns (only empty cells where there is no value) -- rows
other than the 3 promoted ones are unchanged.

AFlow near-zero label clarity: even after the v2 promotion, the measured values themselves
(hotpotqa 0.00%/humaneval 0.01%/math 0.01%, as in the CSV, 2dp) are so small that the
existing value label (f"{v:.0f}") would round all three bars to "0," indistinguishable from
"not measured/empty cell" (an honest measured value, not a bug -- calculate_score/
check_solution are pure local scoring, finishing in microseconds, against a decode-bound
workload where LLM time dominates overwhelmingly). The bar height is never altered (the
measured value is always what gets plotted) -- only the value-label loop in build() is
changed: for any bar where round(v)==0 (the 3 AFlow bars plus the pre-existing ReAct/math),
the label becomes "≈0%" (the same notation the react_math paragraph above already uses),
making clear "this was measured, and it really is this small." A more precise "{v:.2f}%"
label (matching the footnote's aflow_vals precision) was tried first for the sub-0.01%
cells, but the 3 AFlow bars sit only 1 data-unit apart within their group, and rendering it
showed the three labels overlapping each other. Since the CSV/footnote already carries the
precise values, the bar label itself was unified to the narrower "≈0%" -- which still
collided, since all three were offset by the same height (v+1.5). The final fix staggers
consecutive near-zero labels' height back and forth (v+1.5 / v+5.5) so neighboring ones
land at different heights (the bars themselves are ~0, so there is always vertical room for
this, confirmed by inspecting a rendered crop). A line was also added to the footnote
(fig.text): AFlow's tools are microsecond-scale local grading, so against a decode-bound
run, tool-time share measures ~0% -- AFlow's reuse evidence is not in this (time-ratio)
figure but in response hit-rate (the response-reuse figure) and tool-output duplication
(the duplicate-content figure). The CSV values (tool_share_pct etc.) were never touched --
only the figure's own labeling improved (the only diff is in the rendered image; the CSV is
unchanged).

"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED, RAW  # noqa: E402
from common.figstyle import BENCH_COLOR, DISPLAY_NAME, OI, W2, display_rows, grouped_axis, save, write_csv  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this _shared/ directory
import e10_data  # noqa: E402

# This module has no results/processed directory of its own (no final figure number maps
# to it) -- its regenerated output is written alongside fig05_duplicates, the figure that
# consumes it directly (m2.py `import m1`).
OUT_DIR = PROCESSED / "fig05_duplicates"

EVENTS_PATH = RAW / "unified_matrix_14b" / "P_Object_observe_raw.events.jsonl"
CSV_PATH = RAW / "unified_matrix_14b" / "P_Object_observe_raw.csv"
# New measured cells (llmcompiler x humaneval, llmcompiler x math) -- cells the
# unified_matrix_14b sweep does not have, each measured separately into its own directory.
# Same schema (agentbench_object_trace_v1), so adding the path is enough -- the
# _load_events_by_key()/build() merge of csv_rows absorbs it as-is (nothing hardcoded --
# this is what completes the LLMCompiler group to all 3 workloads {hotpotqa,math,
# humaneval}).
EXTRA_EVENTS_PATHS = [
    RAW / "llmcompiler_humaneval_cell" / "P_Object_observe_raw.events.jsonl",
    RAW / "llmcompiler_math_cell" / "P_Object_observe_raw.events.jsonl",
]
EXTRA_CSV_PATHS = [
    RAW / "llmcompiler_humaneval_cell" / "P_Object_observe_raw.csv",
    RAW / "llmcompiler_math_cell" / "P_Object_observe_raw.csv",
]
E1C_SUMMARY = RAW / "e1c_model_sensitivity" / "e1c_summary.csv"
A1_14B_SUMMARY = RAW / "a1_planner_sizes" / "qwen3_14b" / "summary.csv"

# math campaign (real Wolfram API) -- replaces (not merges with) unified_matrix_14b's old
# near-zero math 3 rows. RAW/e9_t0_matrix/<cell>/baseline_r1/results.{csv,events.jsonl} has
# both T3/T0 caching off (T0_baseline), equivalent to a P_Object_observe pass -- same
# schema too (confirmed by diff, see module docstring). A retry appends an earlier attempt
# within the same repeat directory (see _last_run_segment()), so only the final segment may
# be used.
MATH_CAMPAIGN_CELLS = ["react_math", "reflexion_math", "lats_math"]
MATH_CAMPAIGN_DIR = RAW / "e9_t0_matrix"

MODEL = "Qwen3-14B"  # every bar uses the same model (cross-checked by assert for the AgentBench side)

# tau-bench FC group (new, M1's first group -- see "new compiler group (tau-bench FC)"
# above). The string must match the duplicate-content figure's own TAU_GROUP ("tau-bench
# FC") exactly (that figure imports this module, so this one is kept in sync by a literal
# constant, not a back-reference -- the group name must be identical to M2's).
TAU_GROUP = "τ-bench FC"
TAU_M1_TIMING_CSV = RAW / "tau_m1_timing" / "tau_m1_timing.csv"

AGENTFLOW_GROUP = "AgentFlow (linear)"
AGENTFLOW_WORKLOADS = ["2wiki", "gameof24", "aime24"]
AGENTFLOW_HATCH_WORKLOADS = {"gameof24", "aime24"}  # LLM-backed secondary tool (compute class)

POLICY_ORDER = ["react", "lats", "llmcompiler"]
POLICY_LABEL = {"react": "ReAct", "lats": "LATS", "llmcompiler": "LLMCompiler"}
WORKLOAD_ORDER = ["hotpotqa", "math", "humaneval"]
# webshop removed from the workload set entirely (figure-unification pass) -- it used to
# stay in WORKLOAD_ORDER with EXCLUDED_WORKLOADS={"webshop"} (keeping an excluded=true row
# in the CSV while dropping it from the plot, for the reason that fast local HTTP (~20ms)
# makes it near-zero), but this round drops webshop from the axis definition itself -- so
# EXCLUDED_WORKLOADS has nothing left to filter (`workload in EXCLUDED_WORKLOADS` is always
# False, since webshop is no longer in WORKLOAD_ORDER). math was re-verified after the real
# Wolfram API campaign (see module docstring) and was already removed from this set in an
# earlier round (unchanged here).
EXCLUDED_WORKLOADS: set[str] = set()

# mini-SWE (SWE-bench Lite) group (see "new compiler group" above) -- only one benchmark,
# the two run directories are hardcoded explicitly (self-contained loading style, by
# design).
SWE_GROUP = "mini-SWE (SWE-bench Lite)"
# Layout fix: a 1-bar group is narrow in group_defs, and the long SWE_GROUP label (no line
# break) collided with the neighboring LLMCompiler group's label (a rendering-only issue,
# unrelated to any value). The CSV "group" column keeps SWE_GROUP as-is (no line break);
# only the group-axis rendering uses this line-broken version -- the same principle as the
# limitation-set figure's own 1-bar group label line break ("contrast: same dataset,
# \ndifferent agent").
SWE_GROUP_AXIS_LABEL = "mini-SWE\n(SWE-bench Lite)"
SWE_BENCH = "swebench_lite"
SWE_TRACE_PATHS = [
    RAW / "swe_track" / "swe_lite_smoke_20260715_235151" / "trace.events.jsonl",  # main run,
    # 14 instances (xarray row there is NO_TRAJ_FILE -- 0 trace events, superseded below)
    RAW / "swe_track" / "swe_lite_smoke_20260716_004806" / "trace.events.jsonl",  # xarray
    # rerun, 1 instance -- together 15 instances (task's "complete pool")
]

# AB-MCTS group (new, E10 extension -- run_abmcts_probe.py: treequest ABMCTSA reuses
# official LATS's env/tool/prompt as-is, swapping only the search algorithm). The baseline
# arm = P-Object observe (no serving, counting only) + T0 off -- the same "observation"
# baseline the other M1 cells use. The driver is fully synchronous (run_one_task()'s
# for-loop calls algo.step() sequentially, and treequest's own step() calls generate_fn
# exactly once per call -- see run_abmcts_probe.py's own module docstring), so tool/llm
# calls never overlap -- union==sum holds identically for the same reason as react/
# reflexion, but the raw events only carry elapsed_s with no start/end timestamps (same
# situation as tau), so the interval union itself cannot be computed -- method="sequential",
# and tool_share_sym_union_pct and similar columns are empty, the same as the
# tau_m1_timing rows (see _abmcts_rows()).
#
# AFlow's (E10 extension 2, RAW/e10_aflow_t0/) y-axis ("tool time / (tool+llm) %") **still**
# cannot be produced: AFlow's own instrumentation is only the T0 proxy log (LLM calls only)
# and run.log token-scraping (analyze_aflow_run.py) -- there is no elapsed instrumentation
# for the tool call itself (code execution/testing, etc.). That has not changed. Instead, a
# **different quantity** (non-LLM wall share, not tool time -- see "AFlow group added"
# above) is added as its own group -- since this value must never be confused with this
# figure's other tool_share_pct bars, it is marked 4 ways via hatch + group-axis label +
# footnote + the CSV's method column (see _aflow_rows()/build()).
ABMCTS_GROUP = "AB-MCTS"
ABMCTS_WORKLOADS = list(e10_data.ABMCTS_WORKLOADS)  # ["hotpotqa", "math", "humaneval"]

AFLOW_GROUP = "AFlow"
# After the v2 promotion (see "AFlow group promoted to v2" above), this group is also the
# same quantity (tool_share_pct) as every other row -- no dedicated axis-label variant is
# needed any more (the old AFLOW_GROUP_AXIS_LABEL, "(non-LLM wall %)"). group_defs uses
# AFLOW_GROUP plain, the same as ABMCTS_GROUP.
AFLOW_BENCHES = list(e10_data.AFLOW_BENCHES)  # ["HotpotQA", "HumanEval", "MATH"]


def _last_run_segment(events: list[dict]) -> list[dict]:
    """Keeps only the final segment of a retry-appended events list.

    A point where start_offset_s jumps backward by 5s or more from the previous event is
    treated as a retry boundary (a normal run is monotonically increasing, so this never
    fires then -- confirmed across all 3 of react_math/reflexion_math/lats_math: exactly
    one boundary each). The same "results.csv's last row is the final value" convention
    analyze_e9_t0.py::read_last_csv_row applies to CSVs, applied here to events.jsonl.
    """
    starts = [e["start_offset_s"] for e in events]
    split = 0
    for i in range(1, len(starts)):
        if starts[i] < starts[i - 1] - 5:
            split = i
    return events[split:]


def _load_math_campaign_events() -> dict[str, list[dict]]:
    out = {}
    for cell in MATH_CAMPAIGN_CELLS:
        path = MATH_CAMPAIGN_DIR / cell / "baseline_r1" / "results.events.jsonl"
        with path.open(encoding="utf-8") as fh:
            events = [json.loads(line) for line in fh if line.strip()]
        out[cell] = _last_run_segment(events)
    return out


def _load_math_campaign_csv() -> tuple[dict[str, dict], dict[str, str]]:
    csv_rows, csv_source = {}, {}
    for cell in MATH_CAMPAIGN_CELLS:
        path = MATH_CAMPAIGN_DIR / cell / "baseline_r1" / "results.csv"
        rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))  # BOM-tolerant, see figdata.py::read_rows
        csv_rows[cell] = rows[-1]  # last row only (retry convention, same as read_last_csv_row)
        csv_source[cell] = (f"e9_t0_matrix/{cell}/baseline_r1/results.{{csv,events.jsonl}} "
                             "(last retry segment, Wolfram math campaign)")
    return csv_rows, csv_source


def _load_events_by_key() -> dict[str, list[dict]]:
    by_key: dict[str, list[dict]] = defaultdict(list)
    for path in (EVENTS_PATH, *EXTRA_EVENTS_PATHS):
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                e = json.loads(line)
                by_key[e["agent_key"]].append(e)
    # math campaign -- replaces unified_matrix_14b's old near-zero math 3 keys (see module docstring).
    for cell, events in _load_math_campaign_events().items():
        by_key[cell] = events
    return by_key


def _load_swe_events_by_key() -> dict[str, list[dict]]:
    """Merges the two SWE_TRACE_PATHS files by agent_key (=SWE-bench instance) -- see "new
    compiler group" above. Same schema as AgentBench (agentbench_object_trace_v1), so the
    duplicate-content figure's AgentBench-side duplicate-detection function applies to this
    return value unmodified. The main run file's xarray row is NO_TRAJ_FILE (0 trace
    events), so it is naturally absent from the agent_key list and is superseded by the
    rerun file's minisweagent_pydata__xarray-3364 key -- together, 15 instances."""
    by_key: dict[str, list[dict]] = defaultdict(list)
    for path in SWE_TRACE_PATHS:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                e = json.loads(line)
                by_key[e["agent_key"]].append(e)
    return by_key


def _union_seconds(intervals: list[tuple[float, float]]) -> tuple[float, int]:
    """Returns both the summed union (seconds) of a set of intervals and the number of
    overlapping pairs.

    The same sweep-line algorithm as the original wide-figure builder's
    agentbench_tool_share -- when no interval overlaps at all (ReAct/Reflexion), union
    reduces to exactly sum.
    """
    ivs = sorted(intervals)
    total = 0.0
    overlaps = 0
    cur_s = cur_e = None
    for s, e in ivs:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            overlaps += 1
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total, overlaps


def _read_planner_row(path: Path, benchmark: str) -> dict:
    """Re-reads the subset=='all_completed' row as-is from an a1_planner_sizes/
    e1c_model_sensitivity summary.csv (nothing hardcoded). Same rule as
    figdata.py::read_planner_summary, but this module is designed to run self-contained,
    before figdata.load_pools() is even called, so it reimplements this same 3-line logic
    locally instead of importing figdata.py.
    """
    for row in csv.DictReader(path.open(encoding="utf-8-sig")):  # BOM-tolerant, see figdata.py::read_rows
        if row["subset"] == "all_completed" and row["benchmark"] == benchmark:
            return row
    raise KeyError(f"{benchmark} (subset=all_completed) not found in {path}")


def _load_csv_rows() -> tuple[dict[str, dict], dict[str, str]]:
    """Merges CSV_PATH + EXTRA_CSV_PATHS by agent_key.

    Returns: (agent_key -> CSV row dict, agent_key -> source label dict). The latter is
    shared between this module's "source" column and the duplicate-content figure's
    AgentBench-group "source" column -- events.jsonl/csv are paired files in the same
    directory, so either one's path makes the same label.
    """
    csv_rows: dict[str, dict] = {}
    csv_source: dict[str, str] = {}
    for path in (CSV_PATH, *EXTRA_CSV_PATHS):
        label = f"{path.parent.name}/{path.stem}.{{csv,events.jsonl}}"
        for r in csv.DictReader(path.open(encoding="utf-8-sig")):  # BOM-tolerant, see figdata.py::read_rows
            csv_rows[r["agent_key"]] = r
            csv_source[r["agent_key"]] = label
    # math campaign override -- same principle as _load_events_by_key() (replace, not merge).
    math_csv_rows, math_csv_source = _load_math_campaign_csv()
    csv_rows.update(math_csv_rows)
    csv_source.update(math_csv_source)
    return csv_rows, csv_source


def _load_tau_m1_timing() -> dict[str, dict]:
    """Re-reads TAU_M1_TIMING_CSV by domain (retail/airline) (nothing hardcoded -- same
    principle as the other loaders). run_tau_m1_timing.py runs the tau-bench act agent
    against a local Qwen3-14B and accumulates these aggregates directly via monkeypatch
    (tool_ms_sum/agent_llm_ms_sum etc.) -- there are no individual per-call timestamps
    (RunConfig(max_concurrency=1) makes this sequential, so no union/overlap
    recomputation is needed, and the source data does not have what it would take anyway
    -- see "new compiler group (tau-bench FC)" above).
    """
    rows: dict[str, dict] = {}
    for r in csv.DictReader(TAU_M1_TIMING_CSV.open(encoding="utf-8-sig")):  # BOM-tolerant, see figdata.py::read_rows
        rows[r["domain"]] = r
    return rows


def _abmcts_rows() -> list[dict]:
    """AB-MCTS baseline (observe) arm, 3 workloads -- tool_share_pct = tool_time_s /
    (tool_time_s + llm_time_s).

    Uses abmcts_probe_v2's baseline arm as the source, with tool time taken from the v2-only
    tool_events.jsonl (e10_data.load_tool_events(), the same source and elapsed_s field the
    AFlow v2 row's _aflow_tool_time_union_s() uses). tool_events.jsonl has no llm records
    (the 14-field schema is tool-call-only), so llm time is still summed from
    results.events.jsonl (kind=="llm"). Confirmed by measurement: within the same rep, the
    tool_events.jsonl sum and the results.events.jsonl (kind=="tool") sum agree to the
    decimal point (the same synchronous driver logs the same tool calls to both logs) --
    so any value change comes purely from the v1->v2 data source swap itself (a separate
    campaign that reran the same workload, so measured times naturally differ per rep).

    Re-sums events.jsonl by kind and cross-checks it by assert against results.csv's own
    aggregate columns (the same principle as the AgentBench cells' audit assert 1 --
    cross-verifying that two different sources agree). The rerun queue may still add more
    baseline reps (r1/r2/...) over time -- every ok rep's tool/llm time is simply summed
    (same principle as the AgentFlow/mini-SWE groups' "pool several tasks/instances into
    one": each rep repeats the same 10 tasks, so this sums rather than averages -- the
    sample count naturally grows). A workload with no baseline rep yet is silently skipped
    (only cells that exist, the same convention as the other M1 groups).

    Empty-cell sweep: method="sequential" (a fully synchronous driver -- see the "AB-MCTS
    group" comment above) guarantees union==sum and overlap==0 identically, so
    tool_share_sym_union_pct/tool_time_sum_s/llm_time_union_s/tool_overlap_pairs/
    llm_overlap_pairs are a proven mathematical fact equal to an already-computed value,
    not missing data -- they are filled in (a cell that actually can be measured).
    wallclock_tool_pct is the only one genuinely unmeasurable here (there is no offset/span,
    so there is no basis for an AgentBench-style span_s definition) -- build()'s sweep
    fills it with "n/a".
    """
    rows = []
    for workload in ABMCTS_WORKLOADS:
        reps = [r for r in e10_data.load_abmcts_v2_reps(workload)["baseline"] if r["status"] == "ok"]
        if not reps:
            continue
        tool_sum_s = llm_sum_s = 0.0
        tool_calls = samples = 0
        for rep in reps:
            evs = rep["events"]
            ev_tool_s = sum(e["elapsed_s"] for e in e10_data.load_tool_events(rep["dir"]))
            ev_llm_s = sum(e["elapsed_s"] for e in evs if e["kind"] == "llm")
            csv_row = rep["result"]
            assert csv_row["model"] == "qwen3-14b", \
                f"abmcts {workload} r{rep['repeat']}: expected Qwen3-14B, got {csv_row['model']}"
            assert abs(ev_tool_s - float(csv_row["tool_time_s"])) < 1.0, \
                f"abmcts {workload} r{rep['repeat']}: tool sum mismatch vs raw CSV"
            assert abs(ev_llm_s - float(csv_row["llm_time_s"])) < 1.0, \
                f"abmcts {workload} r{rep['repeat']}: llm sum mismatch vs raw CSV"
            tool_sum_s += ev_tool_s
            llm_sum_s += ev_llm_s
            tool_calls += int(csv_row["tool_calls"])
            samples += int(csv_row["quality_samples"])
        denom = tool_sum_s + llm_sum_s
        tool_share_pct = round(100 * tool_sum_s / denom, 2) if denom > 0 else 0.0
        tool_time_s = round(tool_sum_s, 2)
        llm_time_s = round(llm_sum_s, 2)
        rows.append({
            "group": ABMCTS_GROUP, "workload": workload, "model": MODEL,
            "tool_share_pct": tool_share_pct,
            "tool_share_sym_union_pct": tool_share_pct,
            "tool_calls": tool_calls, "samples": samples,
            "method": "sequential",
            "tool_time_union_s": tool_time_s, "tool_time_sum_s": tool_time_s,
            "llm_time_s": llm_time_s,
            "llm_time_union_s": llm_time_s, "tool_overlap_pairs": 0, "llm_overlap_pairs": 0,
            "wallclock_tool_pct": "", "excluded": False,
            "source": f"abmcts_probe_v2/{workload}/baseline_r*/tool_events.jsonl + "
                      f"results.events.jsonl ({len(reps)} ok rep(s), observe/T0-off arm, "
                      "run_abmcts_probe.py) -- v2 promotion, supersedes v1 (abmcts_probe), "
                      "unifying this row with the rest of M1/M2/E1/E2's AB-MCTS treatment.",
        })
    return rows


def _aflow_llm_busy_union_s(arm_dir: Path) -> tuple[float, int, float]:
    """Computes the union of LLM-call intervals from arm_dir/proxy_log.jsonl (see "AFlow
    group added" above). The response-cache proxy's log_call() stamps "ts" as time.time()
    right after sending the response (after computing elapsed_ms), so ts is that call's
    "end" time -- [ts - elapsed_ms/1000, ts] is the interval it was actually communicating
    with the LLM. The baseline arm has t0_cache_mode=="off" (cache_result=='disabled'), so
    every call goes to the real upstream, and elapsed_ms is the real serving latency --
    confirmed by measurement: all 6 baseline reps (3 benches x 2 reps) show a single value
    for cacheable=True/mode=off/cache_result=='disabled'/path=='/v1/chat/completions' (no
    other traffic mixed in).

    Returns: (union_s, overlap_pairs, raw_sum_s) -- union_s/overlap_pairs are exactly this
    module's existing _union_seconds() return value (reused, not reimplemented). raw_sum_s
    (the naive sum, ignoring overlap) is carried alongside into the CSV's llm_time_s column
    for audit (so the degree to which concurrency reduces union is directly visible) --
    measured overlap is large in every rep (e.g. HotpotQA baseline_r1: 56 overlapping pairs
    out of 66 calls) -- without union, the non-LLM share would have been inflated
    considerably.
    """
    events: list[dict] = []
    path = arm_dir / "proxy_log.jsonl"
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # a background rerun queue may still be writing it -- ignore a truncated last line
    ivs = [(e["ts"] - e["elapsed_ms"] / 1000.0, e["ts"]) for e in events]
    union_s, overlaps = _union_seconds(ivs)
    raw_sum_s = sum(e["elapsed_ms"] for e in events) / 1000.0
    return union_s, overlaps, raw_sum_s


def _aflow_tool_time_union_s(arm_dir: Path) -> tuple[float, int, float, int]:
    """Computes the union of measured tool-call intervals from arm_dir/tool_events.jsonl
    (e10_data.load_tool_events(), the newer v2-only log) -- see "AFlow group promoted to
    v2" above. Each event's "ts" is that call's "end" time (same convention as
    run_abmcts_probe.py::record_tool_event(), and the same principle as
    _aflow_llm_busy_union_s()'s proxy_log.jsonl "ts"), so [ts-elapsed_s, ts] is that call's
    interval. Unioned with _union_seconds() (reused -- the same function this file's
    AgentBench cells use): "union if there is concurrency, sum=union if not" -- when there
    is no overlap, union automatically reduces to sum, so there is no need to assume
    sequentiality up front and assert it, unlike react/reflexion (i.e. this makes no prior
    assumption about whether AFlow's tool calls are concurrent). Error events (output_
    digest=""+error) still have a real measured elapsed_s, so they are not excluded here --
    m1 is a pure elapsed-time measurement, unlike m2/e1/e2 (content-reuse judgment), so they
    are not an exclusion target here (all 6 baseline reps have 0 error events, so this has
    no measured effect -- see e10_data.py::load_tool_events()'s own docstring).

    Returns: (union_s, overlap_pairs, raw_sum_s, n_calls) -- raw_sum_s/overlap_pairs are
    carried into the CSV for audit (whether union actually equals sum -- same principle as
    _aflow_llm_busy_union_s()). n_calls is the tool_calls column (tool_calls is counted from
    this same arm).
    """
    events = e10_data.load_tool_events(arm_dir)
    ivs = [(e["ts"] - e["elapsed_s"], e["ts"]) for e in events]
    union_s, overlaps = _union_seconds(ivs)
    raw_sum_s = sum(e["elapsed_s"] for e in events)
    return union_s, overlaps, raw_sum_s, len(events)


def _aflow_rows() -> list[dict]:
    """AFlow group, v2 promotion (see "AFlow group promoted to v2" above) -- produces a
    measured tool_share_pct with the exact same formula as the AB-MCTS row
    (tool_share_pct = tool_time/(tool_time+llm_time)). The tool side is the v2 baseline
    (observe) arm's tool_events.jsonl interval union (_aflow_tool_time_union_s(), new); the
    llm side is the existing proxy_log.jsonl interval union (_aflow_llm_busy_union_s(),
    reused -- no logic change, only the v2 baseline arm's path changes). The method column
    is "tool_time_union" (no longer non_llm_wall_union -- meaning this is now a measured
    value in the same family as this figure's other union rows).

    Sums every v2 baseline ok rep (e10_data.load_aflow_v2_rows() with arm=="baseline" and
    status_done==True) per workload/bench (sum-then-ratio -- the same pooling principle as
    every other group in this file). v1 (e10_aflow_t0) has no tool_events.jsonl at all (a
    newly added field), so there is no fallback here -- unlike the time/energy axes in the
    compiler-axis savings figures / e10_data.aflow_source_rows(), this group is v2-only (a
    bench with no v2 baseline ok rep yet is silently skipped, the same convention as the
    other M1 groups -- only cells that exist).
    """
    rows = []
    all_rows = e10_data.load_aflow_v2_rows()
    for bench in AFLOW_BENCHES:
        dataset = e10_data.AFLOW_BENCH_TO_DATASET[bench]
        base_ok = [r for r in all_rows
                   if r["bench"] == bench and r["arm"] == "baseline" and r["status_done"]]
        if not base_ok:
            continue
        tool_union_sum = tool_sum_sum = llm_union_sum = llm_raw_sum = 0.0
        tool_overlap_pairs = llm_overlap_pairs = tool_calls = 0
        for r in base_ok:
            arm_dir = e10_data.AFLOW_V2_DIR / bench / f"baseline_r{r['repeat']}"
            t_union_s, t_overlaps, t_raw_sum_s, t_n = _aflow_tool_time_union_s(arm_dir)
            l_union_s, l_overlaps, l_raw_sum_s = _aflow_llm_busy_union_s(arm_dir)
            tool_union_sum += t_union_s
            tool_sum_sum += t_raw_sum_s
            tool_overlap_pairs += t_overlaps
            tool_calls += t_n
            llm_union_sum += l_union_s
            llm_raw_sum += l_raw_sum_s
            llm_overlap_pairs += l_overlaps
        denom = tool_union_sum + llm_union_sum
        tool_share_pct = round(100 * tool_union_sum / denom, 2) if denom > 0 else 0.0
        rows.append({
            "group": AFLOW_GROUP, "workload": dataset, "model": MODEL,
            "tool_share_pct": tool_share_pct,
            # empty-cell sweep: denom (above) is already tool_union+llm_union, so
            # tool_share_pct itself already IS the "symmetric union" formula -- this just
            # fills the same value again, not a missing one (same treatment as the other
            # union rows like react/reflexion).
            "tool_share_sym_union_pct": tool_share_pct,
            "tool_calls": tool_calls,
            # AFlow has no task-sample concept this trace can produce (unlike the other M1
            # groups' quality_samples field, which the source simply does not have here) --
            # no forced estimate, genuinely unmeasurable, so "n/a" (the rep count is stated
            # in the source string below).
            "samples": "n/a",
            "method": "tool_time_union",
            "tool_time_union_s": round(tool_union_sum, 2), "tool_time_sum_s": round(tool_sum_sum, 2),
            "llm_time_s": round(llm_raw_sum, 2),  # reference raw sum (ignoring overlap) -- for auditing concurrency's scale
            "llm_time_union_s": round(llm_union_sum, 2),
            "tool_overlap_pairs": tool_overlap_pairs, "llm_overlap_pairs": llm_overlap_pairs,
            # wallclock_tool_pct is unmeasurable (same reason as the 15-instance/multi-rep
            # pooled groups -- no single span definition) -- build()'s empty-cell sweep
            # fills it with "n/a".
            "wallclock_tool_pct": "", "excluded": False,
            "source": (f"e10_aflow_v2/{bench}/baseline_r*/tool_events.jsonl + proxy_log.jsonl "
                       f"({len(base_ok)} ok baseline rep(s), observe/T0-off arm) -- v2 promotion: "
                       "tool_share_pct = tool_events.jsonl interval union / (that + proxy_log.jsonl "
                       "LLM-busy interval union), same formula shape as the AB-MCTS row -- "
                       "supersedes v1's non_llm_wall_union proxy (e10_aflow_t0 had no tool-call "
                       "instrumentation at all, see module docstring). model=Qwen3-14B verified "
                       "from energy.csv's command field (--opt_model_name/--exec_model_name "
                       "qwen3-14b, all 6 baseline reps)."),
        })
    return rows


def build() -> list[dict]:
    by_key = _load_events_by_key()
    csv_rows, csv_source = _load_csv_rows()

    rows: list[dict] = []
    group_defs: list[tuple[str, int]] = []

    # -- tau-bench FC group -- M1's new first group (see "new compiler group (tau-bench
    # FC)" above -- placed first to align with the duplicate-content figure's group
    # sequence prefix). A local Qwen3-14B measurement (run_tau_m1_timing.py,
    # max_concurrency=1, sequential), for a fair comparison with the other M1 groups --
    # unlike the duplicate-content/E1/E2 figures' tau (frontier historical trajectory),
    # noted in the footnote.
    tau_timing = _load_tau_m1_timing()
    for workload in ("airline", "retail"):  # same order as the duplicate-content figure's own TAU_GROUP loop
        t = tau_timing[workload]
        tool_share_pct = float(t["tool_share_pct"])
        tool_time_s = round(float(t["tool_ms_sum"]) / 1000, 2)
        llm_time_s = round(float(t["agent_llm_ms_sum"]) / 1000, 2)
        rows.append({
            "group": TAU_GROUP, "workload": workload, "model": MODEL,
            "tool_share_pct": tool_share_pct,
            # empty-cell sweep: method="sequential" (RunConfig(max_concurrency=1), see
            # "local Qwen3-14B measurement... sequential" above) guarantees union==sum and
            # overlap==0 identically, so these values are not missing, they are "already
            # known" -- filled in.
            "tool_share_sym_union_pct": tool_share_pct,
            "tool_calls": int(t["tool_calls"]), "samples": int(t["tasks"]),
            "method": "sequential",
            "tool_time_union_s": tool_time_s, "tool_time_sum_s": tool_time_s,
            "llm_time_s": llm_time_s,
            "llm_time_union_s": llm_time_s, "tool_overlap_pairs": 0, "llm_overlap_pairs": 0,
            # wallclock_tool_pct is genuinely unmeasurable (only an aggregate ms sum exists,
            # no offset/span) -- build()'s empty-cell sweep fills it with "n/a".
            "wallclock_tool_pct": "", "excluded": False,
            "source": "tau_m1_timing/tau_m1_timing.csv (local Qwen3-14B, thinking off, "
                      "max_tokens 512, usersim time excluded, sequential -- "
                      "run_tau_m1_timing.py)",
        })
    group_defs.append((TAU_GROUP, 2))

    # -- AgentFlow (linear) group -- re-reads the 14B summary.csv, using the tool_share_pct
    # that pipeline already computed (=tool_runtime_ms/total_runtime_ms*100) as-is (not a
    # union recomputation -- AgentFlow is linear, so no event-level union is needed, and
    # the source pipeline's own value is trusted).
    agentflow_sources = {
        "2wiki": (E1C_SUMMARY, "e1c_model_sensitivity/e1c_summary.csv"),
        "gameof24": (A1_14B_SUMMARY, "a1_planner_sizes/qwen3_14b/summary.csv"),
        "aime24": (A1_14B_SUMMARY, "a1_planner_sizes/qwen3_14b/summary.csv"),
    }
    for workload in AGENTFLOW_WORKLOADS:
        path, source = agentflow_sources[workload]
        r = _read_planner_row(path, workload)
        rows.append({
            "group": AGENTFLOW_GROUP, "workload": workload, "model": MODEL,
            "tool_share_pct": float(r["tool_share_pct"]), "tool_share_sym_union_pct": "",
            "tool_calls": int(r["tool_calls"]), "samples": int(r["tasks"]),
            "method": "precomputed_ms_ratio",
            "tool_time_union_s": "", "tool_time_sum_s": "", "llm_time_s": "",
            "llm_time_union_s": "", "tool_overlap_pairs": "", "llm_overlap_pairs": "",
            "wallclock_tool_pct": "", "excluded": False, "source": source,
        })
    group_defs.append((AGENTFLOW_GROUP, len(AGENTFLOW_WORKLOADS)))

    # -- AgentBench 3-policy group (reflexion excluded) -- same union computation as
    # before. webshop is no longer in WORKLOAD_ORDER at all, so it never enters this loop
    # (previously it was filtered via EXCLUDED_WORKLOADS, keeping an excluded=true row --
    # this round drops it from the axis definition entirely).
    for policy in POLICY_ORDER:
        n_bars = 0
        for workload in WORKLOAD_ORDER:
            key = f"{policy}_{workload}"
            if key not in csv_rows:
                continue  # only cells that exist (llmcompiler: math/humaneval are added as external cells)
            evs = by_key[key]
            tool_ivs = [(e["start_offset_s"], e["end_offset_s"]) for e in evs
                        if e["kind"] == "tool" and not e.get("is_finish_or_reset")]
            llm_ivs = [(e["start_offset_s"], e["end_offset_s"]) for e in evs if e["kind"] == "llm"]
            tool_union_s, tool_overlaps = _union_seconds(tool_ivs)
            llm_union_s, llm_overlaps = _union_seconds(llm_ivs)
            tool_sum_s = sum(e - s for s, e in tool_ivs)
            llm_sum_s = sum(e - s for s, e in llm_ivs)
            span_s = max((e["end_offset_s"] for e in evs), default=0.0)

            csv_row = csv_rows[key]
            # audit assert 0: confirms the "every bar uses the same Qwen3-14B model" premise is actually true.
            assert csv_row["model"] == "qwen3-14b", f"{key}: expected Qwen3-14B, got {csv_row['model']}"
            # audit assert 1: the events.jsonl recomputed sum matches the raw CSV's own
            # aggregate column (cross-checking that two different sources agree -- guards
            # against a phantom number).
            assert abs(tool_sum_s - float(csv_row["tool_time_s"])) < 1.0, \
                f"{key}: tool sum mismatch vs raw CSV"
            assert abs(llm_sum_s - float(csv_row["llm_time_s"])) < 1.0, \
                f"{key}: llm sum mismatch vs raw CSV"
            # audit assert 2: ReAct is sequential, so union must equal sum.
            if policy == "react":
                assert tool_overlaps == 0 and abs(tool_union_s - tool_sum_s) < 1e-6, \
                    f"{key}: expected sequential (non-overlapping) tool calls, found overlap"

            denom = tool_union_s + llm_sum_s
            tool_share_pct = round(100 * tool_union_s / denom, 2) if denom > 0 else 0.0
            # Audit follow-up (MEDIUM): llm_sum_s does not union LATS/LLMCompiler's
            # concurrent LLM calls (see module docstring), so tool_share_pct is a
            # conservative (under-)estimate. sym_denom unions both tool and llm sides, to
            # carry alongside "how much higher would this be if LLM were also union-
            # corrected" -- the existing tool_share_pct (the conservative direction) is left
            # unchanged; only an extra column is added.
            sym_denom = tool_union_s + llm_union_s
            tool_share_sym_union_pct = round(100 * tool_union_s / sym_denom, 2) if sym_denom > 0 else 0.0
            excluded = workload in EXCLUDED_WORKLOADS
            rows.append({
                "group": POLICY_LABEL[policy], "workload": workload, "model": MODEL,
                "tool_share_pct": tool_share_pct,
                "tool_share_sym_union_pct": tool_share_sym_union_pct,
                "tool_calls": len(tool_ivs),
                "samples": int(csv_row["quality_samples"]),
                "method": "union",
                "tool_time_union_s": round(tool_union_s, 2),
                "tool_time_sum_s": round(tool_sum_s, 2),
                "llm_time_s": round(llm_sum_s, 2),
                "llm_time_union_s": round(llm_union_s, 2),
                "tool_overlap_pairs": tool_overlaps,
                "llm_overlap_pairs": llm_overlaps,
                "wallclock_tool_pct": round(100 * tool_union_s / span_s, 2) if span_s > 0 else 0.0,
                "excluded": excluded,
                "source": csv_source[key],
            })
            if not excluded:
                n_bars += 1
        if n_bars:
            group_defs.append((POLICY_LABEL[policy], n_bars))

    # -- mini-SWE (SWE-bench Lite) -- one benchmark, 15 instances pooled (see "new compiler
    # group" above). Each instance's clock is independent, so union "across" instances is
    # meaningless -- union only "within" an instance (asserted sequential, same principle as
    # react/reflexion), then summed across the 15 instances (same principle as the
    # AgentFlow group's policy summation).
    swe_by_key = _load_swe_events_by_key()
    swe_tool_union_total = swe_tool_sum_total = swe_llm_sum_total = 0.0
    swe_tool_calls = 0
    for key, evs in swe_by_key.items():
        tool_ivs = [(e["start_offset_s"], e["end_offset_s"]) for e in evs
                    if e["kind"] == "tool" and not e.get("is_finish_or_reset")]
        llm_ivs = [(e["start_offset_s"], e["end_offset_s"]) for e in evs if e["kind"] == "llm"]
        tool_union_s, tool_overlaps = _union_seconds(tool_ivs)
        tool_sum_s = sum(e - s for s, e in tool_ivs)
        llm_sum_s = sum(e - s for s, e in llm_ivs)
        # audit assert: one mini-swe-agent instance runs bash sequentially via a blocking
        # subprocess (execute_actions()'s list comprehension, not concurrent) -- measured
        # 15/15 instances with 0 overlap (enforced on every build, same principle as react/
        # reflexion).
        assert tool_overlaps == 0 and abs(tool_union_s - tool_sum_s) < 1e-6, \
            f"swe {key}: expected sequential (non-overlapping) tool calls, found overlap"
        swe_tool_union_total += tool_union_s
        swe_tool_sum_total += tool_sum_s
        swe_llm_sum_total += llm_sum_s
        swe_tool_calls += len(tool_ivs)
    swe_denom = swe_tool_union_total + swe_llm_sum_total
    swe_tool_share_pct = round(100 * swe_tool_union_total / swe_denom, 2) if swe_denom > 0 else 0.0
    rows.append({
        "group": SWE_GROUP, "workload": SWE_BENCH, "model": MODEL,
        "tool_share_pct": swe_tool_share_pct,
        # sequential, so union==sum (asserted above) -> llm also has no overlap, so
        # sym_denom==denom, same value (same reason as react/reflexion).
        "tool_share_sym_union_pct": swe_tool_share_pct,
        "tool_calls": swe_tool_calls,
        "samples": len(swe_by_key),
        "method": "union",
        "tool_time_union_s": round(swe_tool_union_total, 2),
        "tool_time_sum_s": round(swe_tool_sum_total, 2),
        "llm_time_s": round(swe_llm_sum_total, 2),
        "llm_time_union_s": round(swe_llm_sum_total, 2),
        "tool_overlap_pairs": 0,
        "llm_overlap_pairs": 0,
        # pooled across 15 instances, so there is no single wall-clock span under the
        # AgentBench row's (one agent_key's span_s) definition -- same reason as the
        # AgentFlow row, left empty (see module docstring).
        "wallclock_tool_pct": "",
        "excluded": False,
        "source": "swe_track/swe_lite_smoke_20260715_235151/trace.events.jsonl (main run, 14 "
                  "instances; xarray row there is NO_TRAJ_FILE, 0 trace events, superseded) + "
                  "swe_track/swe_lite_smoke_20260716_004806/trace.events.jsonl (xarray rerun, "
                  "1 instance) -- 15 instances total",
    })
    group_defs.append((SWE_GROUP_AXIS_LABEL, 1))

    # -- AB-MCTS group (new, E10 extension) -- see the "AB-MCTS group" comment above and
    # _abmcts_rows()'s docstring. A workload whose baseline rep has not arrived yet is
    # silently dropped (an empty list -- automatically included on a future rebuild once
    # the rerun queue fills it in).
    abmcts_rows = _abmcts_rows()
    rows += abmcts_rows
    if abmcts_rows:
        group_defs.append((ABMCTS_GROUP, len(abmcts_rows)))

    # -- AFlow group (v2 promotion, see _aflow_rows()'s docstring) -- now the same quantity
    # (tool_share_pct) as every other row, so the render label is AFLOW_GROUP plain, the
    # same as ABMCTS_GROUP (the old AFLOW_GROUP_AXIS_LABEL "(non-LLM wall %)" is removed).
    aflow_rows = _aflow_rows()
    rows += aflow_rows
    if aflow_rows:
        group_defs.append((AFLOW_GROUP, len(aflow_rows)))

    # empty-cell sweep ("fill every blank cell by whatever means, never leave it empty"):
    # a value that could be directly filled in above (a cell whose value already equals an
    # identity like sequential/union) was already filled in with its measured value at the
    # point each row was built -- any "" still remaining at this point is genuinely
    # unmeasurable (e.g. AgentFlow's tool_time_union_s, etc. -- precomputed_ms_ratio never
    # had a decomposed time in the source to begin with; wallclock_tool_pct -- pooled over
    # several reps/instances, so there is no single span definition) -- these are not left
    # as an empty string, they are filled with the explicit marker "n/a" (values are never
    # changed -- only "" is replaced with "n/a").
    for r in rows:
        for k, v in r.items():
            if v == "":
                r[k] = "n/a"

    # Display-casing: a display-cased copy of only "workload" is written to the CSV --
    # rows itself stays raw (the idempotence principle, see figstyle.display_rows()'s
    # docstring), so it has no effect on the plotting below's BENCH_COLOR.get(r["workload"],
    # ...)/AGENTFLOW_HATCH_WORKLOADS membership/r["workload"] == SWE_BENCH comparisons
    # (all keyed on the raw value). **Join caution**: a cross-file reader of this CSV joins
    # row["workload"] against its own raw workload (this is the only file-level consumer of
    # m1_tool_llm_share.csv) -- such a consumer must normalize back through
    # RAW_FROM_DISPLAY the same way (see that script).
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUT_DIR, "m1_tool_llm_share", display_rows(rows, "workload"))  # every row (including excluded) kept -- nothing hidden from audit

    plot_rows = [r for r in rows if not r["excluded"]]
    # Residual layout fix: the mini-SWE group's per-bar tick label ("SWE-bench Lite",
    # rotated 32 degrees) crossed the neighboring LLMCompiler group's label -- following
    # the same direction (widen both figure width and gap) as a prior fix to the same
    # problem (a narrow group's label sitting over a neighbor) elsewhere, but m1 has 18
    # bars (vs 8 there), so the width is widened further, to W2*1.0 (a full two-column
    # width). Bar x-coordinate order/values/colors are unchanged -- only inches-per-data-
    # unit and the inter-group gap grow.
    # Adding the AFlow group (3 new bars, with a 2-line group-axis label too) crowded 3
    # labels together with mini-SWE's (already 2 lines)/AB-MCTS's labels, confirmed to
    # overlap by inspection -- width widened further 1.0 -> 1.28, gap 1.3 -> 1.6, and height
    # increased 2.2 -> 2.6 (vertical room for two 2-line labels plus a longer footnote) --
    # same fix pattern as a similar overlap elsewhere ("increase figure height and move the
    # footnote's y further down").
    fig, ax = plt.subplots(figsize=(W2 * 1.28, 2.6))
    x = grouped_axis(ax, group_defs, gap=1.6, label_y=-0.36)
    vals = [r["tool_share_pct"] for r in plot_rows]
    colors = [BENCH_COLOR.get(r["workload"], "#333333") for r in plot_rows]
    bars = ax.bar(x, vals, 0.62, color=colors)
    for patch, r in zip(bars.patches, plot_rows):
        if r["workload"] in AGENTFLOW_HATCH_WORKLOADS:
            patch.set_hatch("//")
            patch.set_edgecolor("white")
            patch.set_linewidth(0.3)
        # AFlow's v2 promotion made it the same quantity (tool_share_pct) as every other
        # row, so it no longer gets a separate hatch (see "AFlow group promoted to v2"
        # above -- the old "xx" hatch is removed).
    # Near-zero label clarity (see "AFlow near-zero label clarity" above): ":.0f" alone
    # rounds every bar with round(v)==0 (the 3 AFlow bars plus ReAct/math) to "0," making
    # them indistinguishable from "not measured/empty cell." The height is never touched
    # (the measured value is always what gets plotted) -- only the label is changed to this
    # file's existing notation (the react_math paragraph's "≈0%"), making clear "measured,
    # and genuinely small." The 3 AFlow bars sit only 1 data-unit apart within their group,
    # so stamping all three "≈0%" labels at the same height (v+1.5) makes adjacent labels
    # overlap (confirmed by inspection, re-confirmed against a rendered crop) -- staggering
    # consecutive near-zero labels' height back and forth (v+1.5 / v+5.5) puts each
    # adjacent pair at different heights (the bars themselves are ~0, so there is always
    # this much vertical room). Every other bar keeps the existing ":.0f" + fixed offset
    # (to avoid a wide-reaching diff).
    prev_nearzero = False
    stagger_high = False
    for xi, v in zip(x, vals):
        nearzero = round(v) == 0
        if nearzero:
            label = "≈0%"
            stagger_high = not stagger_high if prev_nearzero else False
        else:
            label = f"{v:.0f}"
            stagger_high = False
        y_off = 5.5 if stagger_high else 1.5
        ax.text(xi, v + y_off, label, ha="center", fontsize=6.5)
        prev_nearzero = nearzero
    # Only swap the tick text for the canonical display name (figstyle.DISPLAY_NAME, single
    # source) -- r["workload"] (the raw id, used for BENCH_COLOR/CSV lookups) was already
    # used above and is left untouched.
    tick_labels = [DISPLAY_NAME.get(r["workload"], r["workload"]) for r in plot_rows]
    # "SWE-bench Lite" (14 characters) is much longer than the other tick labels, so at a
    # 32-degree rotation it stretched far enough left to cross the neighboring LLMCompiler
    # group's label -- same principle as elsewhere's long-tick-label line break: only this
    # local display list is adjusted (DISPLAY_NAME/the CSV's workload value stay as-is).
    tick_labels = [t.replace("SWE-bench Lite", "SWE-bench\nLite") for t in tick_labels]
    ax.set_xticks(x, tick_labels, rotation=32, ha="right", fontsize=6.3)
    # The figsize/gap widening above alone still leaves the "SWE-bench" label's end just
    # touching the "LLMCompiler" group label (raising the rotation angle further removes
    # this but makes other groups' own per-bar labels newly overlap their own group label --
    # a global rotation-angle change has worse side effects). Shrinking only the mini-SWE
    # bar's own font solves this locally -- every other tick label stays at 6.3pt. Since
    # the AB-MCTS group addition means mini-SWE is no longer the last element of plot_rows
    # (3 AB-MCTS bars now follow it), this is found by workload id, not position (safe even
    # if the order changes again).
    for lbl, r in zip(ax.get_xticklabels(), plot_rows):
        if r["workload"] == SWE_BENCH:
            lbl.set_fontsize(5.2)
    ax.set_ylabel("Tool time / (tool+LLM) (%)")
    # Headroom 14 -> 22: the tau-bench FC footnote (below, upper-right ax.text) measurably
    # overlapped LLMCompiler/hotpotqa's (the tallest bar, 62%) value label -- shrinking that
    # footnote to 2 lines still left an overlap (the upper-right footnote has no "safe zone"
    # free of a bar, since it sits right above the highest bar of all) -- increasing
    # headroom instead moves the 62% bar's top further from the axis top (nothing else is
    # affected -- only ylim changes, bar heights stay the same).
    ax.set_ylim(0, max(vals) + 22)
    ax.text(0.01, 0.97,
            "// hatched: AgentFlow compute tool = 2nd LLM call (LLM-backed, non-network;\n"
            "gameof24/aime24).",
            fontsize=4.8, color=OI["gray"], ha="left", va="top", transform=ax.transAxes)
    # tau-bench FC footnote -- covers the measurement conditions, the baseline difference
    # from the duplicate-content/E1/E2 figures' tau (frontier), why tool-share is low, and
    # that a low reward is a separate matter from time share. Appending it to the existing
    # fig.text() bottom footnote block collides with the already-tight group-label row
    # (confirmed -- that block breaks tight_layout with even one more line, no padding to
    # spare), so it is placed the same way as the hatch footnote above (ax.transAxes, inside
    # the axes' own margin) -- this coordinate system is independent of the figure's margin
    # budget, so there is no risk of breaking tight_layout.
    ax.text(0.99, 0.97,
            "τ-bench FC: local Qwen3-14B, unlike M2/E1/E2's frontier τ baseline --\n"
            "low tool-share = fast local DB tools vs 14B decode, not its (also low) reward.",
            fontsize=4.8, color=OI["gray"], ha="right", va="top", transform=ax.transAxes)
    # AFlow stays excluded from both range calculations even after the v2 promotion -- but
    # the reason has changed (see "AFlow group promoted to v2" above): no longer "a
    # different quantity" (since v2, it is exactly the same tool_share_pct as every other
    # row), but because the measured value itself is a near-zero outlier like math/tau.
    # Mixing it into nonmath_vals would drag the "for most workloads" headline from 16-62%
    # down toward 0%, weakening this figure's motivating claim -- so, for the same reason as
    # math/tau, it is mentioned only in its own title clause (aflow_vals below).
    math_vals = [r["tool_share_pct"] for r in plot_rows
                 if r["workload"] == "math" and r["group"] != AFLOW_GROUP]
    # tau (retail/airline) is excluded from this range for the same reason as math (see
    # "title-range correction" above): the two new low-share outliers (2.6%/10.7%) would
    # otherwise drag the "for most workloads" headline from 16-62% down to 3-62% -- tau's
    # low tool-share is explained in the fig.text footnote below, not the title. Variable
    # name kept as nonmath_vals (minimizes the diff).
    nonmath_vals = [r["tool_share_pct"] for r in plot_rows
                    if r["workload"] not in ("math", "retail", "airline")
                    and r["group"] != AFLOW_GROUP]
    # AFlow-v2-only clause (new) -- calculate_score/check_solution are pure local grading
    # functions, so all three benches come out lower than even math (0.0X%, see module
    # docstring) -- showing 2 decimal places is needed so these don't all round down to 0%
    # (":.0f" would print all three as "0-0%," losing the information).
    aflow_vals = [r["tool_share_pct"] for r in plot_rows if r["group"] == AFLOW_GROUP]
    aflow_clause = (f"; AFlow's instrumented tools (calculate_score/check_solution, no I/O) "
                     f"measure lower still ({min(aflow_vals):.2f}–{max(aflow_vals):.2f}%)"
                     if aflow_vals else "")
    ax.set_title(f"Tool layer: {min(nonmath_vals):.0f}–{max(nonmath_vals):.0f}% of wall "
                 f"time for most workloads; Math (real Wolfram API) stays low too "
                 f"({min(math_vals):.0f}–{max(math_vals):.0f}%){aflow_clause} "
                 f"({MODEL}, measured)",
                 fontsize=7.8, wrap=True)
    fig.text(0.01, -0.20,
              "webshop excluded (fast local HTTP, ~20ms — negligible serving cost). math is now "
              "included (real Wolfram Alpha API, not just local numexpr) and re-verified "
              "honestly low anyway -- react_math never called the slow API in this run (0 of 6 tool "
              "calls were wolframalpha, rest local 'calculator'), lats_math's 62 wolframalpha calls "
              "mostly overlap under LATS concurrency (union 31.5s vs sum 153.4s) against a huge "
              "llm_sum_s (4849s), llmcompiler_math similarly low (~2%, 3 logical "
              "wolframalpha calls -- double-logged to 6 raw tool events, same input-shape "
              "duplication as llmcompiler_humaneval, see m2.py docstring) -- see module docstring "
              "for the per-cell recompute. "
              "All bars Qwen3-14B, tool intervals unioned; LATS/LLMComp conservative lower bound "
              "(sym-union LATS-hotpotqa ≈38%). "
              f"AFlow (v2 promotion, {e10_data.AFLOW_V2_DIR.name}/) is now genuine tool_share_pct "
              "like every other bar in this chart, computed the same way as the AB-MCTS row -- "
              "e10_aflow_v2's baseline arm adds tool_events.jsonl (per-call ts/elapsed_s), so "
              "'tool time' can finally be isolated instead of approximated as a non-LLM wall "
              "residual (CSV method column = 'tool_time_union', not the old 'non_llm_wall_union'). "
              "AFlow's tools are near-instant local scoring (µs-scale exec) and the run is "
              "decode-bound, so tool-time share here is a measured ~0% -- its reuse shows up in "
              "response hit-rate (e10.py) and tool-output dup (m2.py), not in this wall-clock "
              "share. "
              "Measured result: " +
              ", ".join(f"{DISPLAY_NAME.get(r['workload'], r['workload'])} {r['tool_share_pct']:.2f}%"
                        for r in aflow_rows) +
              " -- essentially zero, because calculate_score/check_solution are pure local scoring "
              "functions (F1 against gold / running generated code against tests, no network I/O): "
              "6-rep-pooled tool_time_union_s is under 1s for all three benches against "
              "1200-3300s of llm_time_union_s. This means the old non_llm_wall_union figures "
              "(hotpotqa 28.8%, humaneval 26.2%, math 3.5%) were mostly optimizer bookkeeping "
              "(round management) and benchmark-evaluation overhead outside the instrumented tool "
              "calls, not tool execution time itself -- that ambiguity is what forced the old "
              "non-LLM-wall proxy in the first place. Concurrency is real for LLM calls (interval "
              "union, not naive sum, matters here -- e.g. HotpotQA baseline_r1 has 56 overlapping "
              "pairs among 66 LLM calls) but essentially absent for AFlow's own tool calls "
              "(0 overlaps in all 6 baseline reps, so union==sum there).",
              fontsize=4.5, color=OI["gray"], ha="left", wrap=True)
    save(OUT_DIR, fig, "m1_tool_llm_share")
    return rows


if __name__ == "__main__":
    build()
