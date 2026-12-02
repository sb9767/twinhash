#!/usr/bin/env python3
"""M2 -- duplicate content % -- same compiler-group axis as M1 (x-axis matched), plus a
tau-bench FC group.

Groups = {tau-bench FC | AgentFlow (linear) | ReAct | LATS | LLMCompiler} (the Reflexion
group was removed entirely in the figure-unification pass -- 7 agents fixed, Reflexion
fully excluded; m1.POLICY_ORDER is the single source for this, so this file follows
automatically with no code change). Follows M1's (m1.py) compiler-group axis exactly (by
design, to match the x-axis), with a tau-bench FC group (airline/retail) prepended. tau
is a historical trajectory with no timestamps, so it cannot support a wall-clock ratio
(cannot go into M1, the time figure), but duplicate-content % needs no timing, so it can
be shown here -- and at 88%/95% it is the strongest evidence of the four groups, so
leaving it out would be a real loss (a footnote states this asymmetry: "tau has no
wall-clock, hence absent from M1").

Cell composition (an x-axis that corresponds exactly to M1):
  tau-bench FC:    airline, retail             unchanged logic/values (pools_9, the same
                                              source/definition as before)
  AgentFlow:       2wiki, gameof24, aime24    only the same single 14B run M1 uses
                                              (pools_9/af_all_by pool several planner
                                              sizes together, like 7B+14B, so they are not
                                              used here -- that would conflict with M1's
                                              own "AgentFlow cells use only the 14B run"
                                              principle). 2wiki=the af14 trace
                                              (e1c_model_sensitivity), gameof24/aime24=the
                                              a1_planner_sizes/qwen3_14b trace (reusing
                                              figdata.py's load_agentflow loader).
  ReAct/LATS/LLMComp: hotpotqa/math(+humaneval) -- reuses m1.py's exact same event loader
                                              (m1._load_events_by_key, EVENTS_PATH +
                                              EXTRA_EVENTS_PATHS + the math-campaign
                                              override merge); each agent_key is already a
                                              single run, so the within-run principle is
                                              automatically satisfied. math was
                                              re-included by m1.py (see that module's
                                              docstring) -- this module only shares the
                                              loader, so it is picked up automatically, no
                                              code change here.

Duplicate definition (within a run only -- the same within-run principle as the earlier
m2/wide-fig2 figures, so pooling a different planner size or a different policy's rerun
never inflates this):
  - tau/AgentFlow: grouped by ToolEvent.share_domain, output_fp duplication (unchanged m2 logic).
  - AgentBench: the output_digest duplicate rate of kind=='tool' & not is_finish_or_reset
    events (same filter as m1.py) is counted directly over the whole agent_key (=already
    a single run).

0% is not missing data, it is a measured result ("no duplication was observed") --
whenever n>0, it is shown as 0 as-is (the measured-zero principle). Measured:
react_hotpotqa/react_humaneval/reflexion_humaneval/gameof24/aime24 are genuinely 0%
(see the verification log further below).

New cell (llmcompiler x humaneval): m1.py already joins in
RAW/llmcompiler_humaneval_cell/P_Object_observe_raw.events.jsonl via EXTRA_EVENTS_PATHS,
so this module picks up that key from events_by_key automatically with no code change --
new result (within-run output_digest duplication, the same AgentBench definition): 15 of
40 duplicate -> 37.5% (not 0%, not a measured-zero case).

decode-dup series added (T0/T3 shown side by side): this figure originally only showed the
T3 (tool memoization, tool_reuse_replay.py's terminology) axis -- as the paper grew to
cover T0 (decode response cache, e9_t0_response_cache's terminology) as well, "this figure
only shows tool outputs" became a gap. So a second series is added next to the existing
tool-output duplication bars:
  - repeated tool outputs (unchanged): the output_digest duplicate rate of kind=='tool' events.
  - repeated LLM requests (new, the T0 opportunity size, plotted): the prompt_digest
    duplicate rate of kind=='llm' events = (llm_calls - unique(prompt_digest)) / llm_calls,
    within a run only (agent_key is already a single run, so no further grouping is
    needed -- the same premise as _dup_pct_agentbench). prompt_digest is a fingerprint of
    only the prompt "content", excluding request_params (particularly seed -- confirmed
    directly in the raw event fields: seed lives in request_params and is not part of the
    prompt_digest computation), so a rerun that sends "the same prompt with a different
    seed" is still caught as a duplicate here -- which is exactly the reuse opportunity the
    T0 response cache targets.
  - response_digest duplicate rate (new, CSV-only, not plotted): computed the same way,
    carried in the llm_response_dup_pct column (plotting stays prompt_digest-only).

Scope as of this round (tau is restored further below, in "follow-up 2" -- the paragraph
below is a record of the state before that): only AgentBench's 4 policies (ReAct/
Reflexion/LATS/LLMCompiler, hotpotqa/humaneval) -- reusing m1.py's merged event loader as-
is, so the new llmcompiler_humaneval_cell is automatically included too. tau-bench FC/
AgentFlow (linear) were investigated and found to have no "live-instrumented" LLM prompt/
response fingerprint recorded at all -- rather than force a number, llm_prompt_dup_pct etc.
are left empty with an llm_note explaining the gap (distinct from measured-zero: "cannot
be measured," not "0%"):
  - tau-bench FC: historical_trajectories/*.json is GPT-4o/Sonnet's own raw chat log
    (role/content fields only, confirmed directly) -- there is no "instrumentation" of
    prompt/response digest at all (reconstructing a prompt after the fact from the raw log
    is a separate question, resolved in "follow-up 2").
  - AgentFlow (linear): calls.jsonl's event_type is only ever run_start/tool_call/run_end
    (confirmed directly, from e1c_model_sensitivity/raw/calls.jsonl) -- there is no LLM-call
    event in the trace at all (only tool_call is recorded). Confirmed unrecoverable here
    too, even in "follow-up 2".

E9 cross-check (sanity): lats_hotpotqa's prompt_digest duplicate opportunity is 67.5%
(544/806 llm events, computed by this module). RAW/e9_t0_response_cache/e9_summary.csv's
measured T0 proxy cache hit rate (same workload lats_hotpotqa n10, cache arm) is 28.51%
(262/919, e9_summary.md: "LATS seed-varied repeated calls") -- opportunity (67.5%) >=
actual hit (28.51%), the expected direction. The two numbers come from different runs
(separate campaigns -- even the llm call count differs, 806 vs 919), so they need not match
exactly; this is only an order-of-magnitude sanity check. Likely explanations for the gap:
(1) the E9 proxy does not coalesce in-flight requests (stated explicitly in e9_summary.md)
-- identical prompts fired concurrently both miss and both hit the upstream; LATS is a
concurrent-execution policy (see m1.py, lats_hotpotqa's llm_overlap_pairs=600/806 llm
events), so a good share of duplicates happen "concurrently" and a sequential cache cannot
catch them. (2) the two runs are not the identical trace, so some run-to-run variation is
expected.

Follow-up 2 (resolving the tau/AgentFlow decode-dup gap, using only existing records, no
new run):

tau-bench FC -- a prompt CAN be "reconstructed" from the historical_trajectories raw chat
log (the observe events aren't needed; the raw conversation log itself is already the full
prompt text, so this only needs reassembly, no new instrumentation). The method
reimplements run_e2_reuse_opportunity_audit.py::load_tau_bench()/build_t0()'s T0 dedup
logic as-is (that script needs an HF tokenizer and so cannot be imported directly -- this
repository's python3 does not have transformers installed, confirmed with `python3 -c
"import transformers"`. The tokenizer is only used for T1 (prefix-cache simulation) and
never enters the T0 dedup key (=sha256 of stable_json(history)) itself, so this has no
effect on the reimplementation -- see _tau_prompt_dup()):
  - each assistant turn's prompt = every message up to that point (system+user+tool, not
    including this turn itself) -> stable_json serialize -> sha256. Grouped by (model,
    hash) -- a different model means a different response even for the identical prompt,
    so the T0 cache cannot safely reuse across models (unlike tool-dup's output_fp-only key
    -- a tool's output is deterministic regardless of model, but an LLM response is not).
  - all 3 grains are computed and carried in the CSV:
    within_trial -- within one of E2's task_id (file + trial index, one individual run)
      only. Since history grows monotonically every turn, this should always be 0 -- also
      measured 0 for both airline/retail (reconfirmed by assert on every build()).
    task_group   -- between trials of the same task (domain::task_id, the same definition
      as tool_reuse_replay.load_tau's group_id -- same group even across different model
      source files, as long as it's the same task). airline 5.8% (413/7128), retail 5.0%
      (955/19188).
    domain_wide  -- the entire domain (every task_id, every trial, gpt-4o+sonnet combined)
      as one group -- exactly the same unit as the existing tool-dup's _dup_pct_by_run()'s
      share_domain grouping (that function also pools tau events into one domain). **This
      is consistent with the within-run principle, and is what m2 plots.** airline 5.8%
      (414/7128), retail 5.4% (1035/19188).
  - E2 cross-check: reproducing domain_wide over both domains combined gives
    (414+1035)/(7128+19188) = 1449/26316 = 5.506156% -- matches E2's own measured tau-wide
    T0 of 5.51% (RAW/e2_reuse_opportunity/t0_summary.csv, workload="tau-bench historical",
    outcome_group="all") to **6 decimal places** (not rounding coincidence -- it reproduces
    the identical 26316 calls / 1449 duplicates). Direct confirmation that this module's
    reimplementation gives a 100% identical result to the E2 original.
  - llm_response_dup_pct is not computed for tau (left empty) -- only prompt duplication
    was asked for, and adding response duplication on top would be an unrequested
    extension, held back under the no-forced-output principle.

AgentFlow (linear) -- a full survey of RAW/{e1c_model_sensitivity,e1c_small_planners/*,
a1_planner_sizes/*}/*/cache/ (8 directories: 1 for e1c_model_sensitivity + 3 sizes for
e1c_small_planners + 4 sizes for a1_planner_sizes). The directory skeleton exists down to
<bench>_observe/<task_index>/ (23 to 45 subdirectories each), but **not a single file
exists inside any of them** (`find ... -type f | wc -l` == 0, all 8 directories).
Checking launch_e1c_model_sensitivity.py:65-66,103 shows root_cache_dir exists but this
sweep only ever ran in observe mode (the jobs list has only "observe," no "memoize"/replay
job), so it only created the cache directories without ever writing an actual cache blob --
the same limitation as AgentBench P-Object's observe-vs-memoize structure. **Confirmed
unrecoverable from existing run records** -- resolved in "follow-up 3" below with a fresh
rerun.

Follow-up 3 (AgentFlow decode-dup gap, resolved with new rerun data): with approval,
AgentFlow was rerun with AGENTFLOW_PROBE_LLM_LOG=1 (run_agentflow_probe_memo.py lines
126-172 -- wraps AgentFlow's one LLM-engine construction point, create_llm_engine, adding
an event_type=="llm_call" row alongside the existing tool_call/run_start/run_end), landing
at RAW/agentflow_llm_digest/{wiki,compute}/raw/calls.jsonl. wiki=2wiki/bamboogle/hotpotqa/
musique, compute=gameof24/aime24 (both cover all 3 of this figure's target cells).

llm_call fields (confirmed directly from the file): benchmark, call_seq, llm_elapsed_ms,
mode, model_string, prompt_bytes, prompt_digest, response_bytes, response_digest, run_id,
task_index, state_epoch. **Caution**: the same file mixes two kinds of model_string --
"vllm-Qwen/Qwen3-14B" (the planner) and "vllm-Qwen/Qwen2.5-7B-Instruct" (the second LLM /
compute-tool executor; confirmed from run_agentflow_probe_memo.py's own comment: the
planner and the executor share the same create_llm_engine instrumentation point, so both
get logged together -- this is the exact same "compute tool = 2nd LLM call" that m1.py's
gameof24/aime24 hatched bars point at). M1/M2's AgentFlow cells are unified on the 14B
planner (the same principle as m1.py's MODEL constant), so _agentflow_llm_dup() only uses
rows where model_string==AGENTFLOW_LLM_MODEL (14B) -- the measured n (2wiki=60,
gameof24=71, aime24=18) is accordingly smaller than the all-rows total (212/304/92).

Measured result: 2wiki/gameof24/aime24 **all three show prompt_dup_pct=0.0%,
response_dup_pct=0.0%** (measured-zero -- not missing). Cross-check: the same file's 7B
side does show real duplication (gameof24 7B 14/233=6.0%, bamboogle 7B 6/145=4.1%, etc. --
without the 14B filter, 5 of 6 benchmarks across wiki/compute show duplication) -- i.e. the
digest mechanism itself works correctly, and "the 14B planner's prompts are all mutually
distinct within a cell" is a real measured-zero (a linear planner's context grows
monotonically per task/turn -- the same pattern as tau's within-trial 0% and AgentBench
ReAct's 0%).

**tool-dup and llm-dup come from different runs** (stated explicitly): tool-dup
(dup_pct/n) is unchanged from the existing af14/a1_planner_sizes/qwen3_14b traces, while
llm-dup comes only from this new rerun (agentflow_llm_digest/) -- to avoid reading the two
values as if they were two aspects of the same run, the source column carries both origins
joined with "+" and llm_note states "SEPARATE ... re-run" explicitly (the same convention
tau's source column already uses -- see "follow-up 2" above).

dup% double-check, done in 2 rounds:

Round 1 (contrasting M1's near-0 tool-time% against M2's high dup%, 3 math cells):
breaking tool-dup (dup_pct) down by the actual content behind each output_digest group
shows react_math is clean (its 1 duplicate is a genuine recomputation, "6*7"->"42" asked
again within the same task), lats_math is mostly clean too (94.6% of its dup is genuine
repeated computation -- e.g. "2.2/2.5" asked 19 times across different LATS tree-search
branches), but reflexion_math is distorted: all 13 of its 15 duplicates (86.7%) are one of 2
canned tool-failure strings ("Error while evaluating expression!"/"No good Wolfram Alpha
Result was found", a fixed string regardless of input) (all 9/9 simplecalc and 6/6
wolframalpha calls failed -- likely an argument-parsing bug, since the tool is handed a
corrupted expression with a "\nObserv..." tail mixed in every time).

Round 2 (extended to all 8 AgentBench hotpotqa/humaneval cells + llmcompiler_humaneval):
candidates were found with the uniq_inputs heuristic (how many different inputs a given
output came from -- see the KNOWN_TOOL_FAILURE_STRINGS block's comment below) and manually
verified by reading the raw text.
  - reflexion_hotpotqa: 24 of 32 duplicates (75.0%) are "No search results found." (24
    different questions converge on this one string -- uniq_inputs=24). The remaining 8
    (25.0%) are genuine repeated wiki snippets (the same question repeated, or a paraphrase
    converging on the same answer, e.g. the "Wannenburgh..." surname description appearing
    4 times -- uniq_inputs=4, but confirmed genuine content by reading it directly).
  - llmcompiler_hotpotqa: of 70 duplicates, 29 are "No Results" (20 different questions
    converge) + 4 are the structural exception
    "ValueError(\"Cannot lookup without a successful search first...\")" (the page list
    differs per input, so an exact string match can't catch it -- caught instead by
    _looks_like_tool_error()'s structural check) = 33 (47.1%). The remaining 37 (52.9%) are
    genuine wiki snippets (e.g. "Katherine Marie Abughazaleh..." 27 times, uniq_inputs=10 --
    confirmed as repeated paraphrased searches).
  - lats_humaneval: all 34 duplicates (100%) are clean -- "true" (a pass/fail binary value
    that naturally collides often, uniq_inputs=9 -- 9 different code attempts that all
    passed the tests) + regenerated generate_internal_tests strings (the same function
    regenerating the same assertion, uniq_inputs=1 dominant) + specific failure detail
    ("Tests failed: assert ...") -- all confirmed directly.
  - lats_hotpotqa: 172 of 173 are a blob (the whole env.step() dict logged at once, like
    LATS math) truncated at ~160 characters, so the real content (the actual search result,
    "obs") cannot be confirmed (no bare-string counterpart exists, unlike math -- see the
    double-logging investigation below). Splitting by the only signal left, uniq_inputs: 69
    of 98 duplicates (70.4%) have uniq_inputs==1 (the same question repeated -- likely
    genuine, unverified), 29 (29.6%) have uniq_inputs>=2 (several questions converging --
    possibly a "No search results found."-style string, but unconfirmed). **This cell's
    verdict is left open under the no-forced-output principle** and stays marked unverified
    in the CSV.
  - llmcompiler_humaneval: by content, mostly clean (14 of 15 duplicates are genuine pass/
    fail feedback, only 1 is the structural error `{"error": "TypeError: Invalid tool input
    type..."}`) -- but **all 15 duplicates turned out to be a separate double-logging
    artifact** (see below) -- genuine content duplication is actually 0.

Double-logging investigation (checking whether the same LATS-style double logging exists
in other cells -- all 11 AgentBench cells checked): besides lats_math's 1 case,
llmcompiler_humaneval turned out to have a new double-logging mechanism of its own -- every
call to the execute tool is logged twice, once as a bare string input (`"def f(...): ..."`)
and once as a dict-args input (`{"args": ["def f(...): ..."]}`) (identical output_digest,
adjacent event_id -- 30 of 40 events are such a pair, so the real logical call count is
25). Here it is the input side that is double-logged (lats_math's was the output side), and
all 15 duplicates come from this same pairing -- collapsing the pairs brings dup% to 0%.
lats_hotpotqa/lats_humaneval/llmcompiler_hotpotqa were confirmed to have no such pairs at
all (the negative result is recorded too -- see analyze_math_dup_audit.py).

The round-2-verified "success-output-only" recomputation was extended to all 11 AgentBench
cells -- see _dup_pct_agentbench_success_only()/_classify_tool_output(). The combination of
2 math strings + 2 hotpotqa strings (exact match) + the structural check
(_looks_like_tool_error(), catches an exception shape even when the content varies) forms
KNOWN_TOOL_FAILURE_STRINGS + _looks_like_tool_error() for filtering out failures -- but a
cell dominated by blobs+truncation, like lats_hotpotqa, is barely caught by this filter
(unverified is conservatively kept on the "success" side -- see the footnote). Double
logging (a logging artifact, not a content problem) is out of scope for the "success output
only" instruction, so the CSV itself is not adjusted for it -- it is only carried in
math_dup_audit.csv's cell_summary_collapsed rows (both lats_math and llmcompiler_humaneval
-- m1.py's time computation is already safe against this, since it uses interval union;
llmcompiler_humaneval has no time computation in M1 to begin with).

Round 3 (adding the new llmcompiler x math cell, to complete the LLMCompiler
{hotpotqa,math,humaneval} symmetry): m1.py already joins in
RAW/llmcompiler_math_cell/P_Object_observe_raw.events.jsonl via EXTRA_EVENTS_PATHS, so this
module picks up that key from events_by_key automatically with no code change (since
AGENTBENCH_WORKLOADS already has "math"). Checking first for the same double-logging
suspicion as llmcompiler_humaneval (since they share the execute-style wrapper) found the
same input-shape double logging, and more completely: all 40 (100%, vs humaneval's 30 of
40) are logged as a bare-string-input (Calculator/WolframAlpha) + dict-args-input
(simplecalc/wolframalpha) pair (auto-detected by analyze_math_dup_audit.py -- this filled
in an llmcompiler_math slot that already existed in ALL_CELLS but was empty until now, no
code change). The raw dup_pct is 55.0% (22/40), but collapsing the pairs (the
cell_summary_collapsed row) drops n 40->20 and dup_pct 55.0%->10.0% -- i.e. most of the raw
55% (82% of it) is logging duplication, and genuine content duplication is only 10% (one
case of the same division, "sqrt(0**2 + 3**2)", asked 3 times within one task).
_classify_tool_output() finds all 40 as normal_result (0 error_string) -- unlike
reflexion_math/reflexion_hotpotqa/llmcompiler_hotpotqa, this cell has no failure-string
contamination, it is a pure logging-duplication issue. dup_pct_success_only is therefore
55.0% (unchanged, nothing to filter out) -- the detail is recorded in math_dup_audit.csv.

CSV columns: cell, group, dup_pct, n, llm_prompt_dup_pct, llm_response_dup_pct, llm_n,
llm_prompt_dup_pct_task_group, llm_prompt_dup_pct_within_trial, llm_note,
dup_pct_success_only, n_success_only, dup_success_only_note, source
(dup_pct/n/source are the original spec as-is; the 6 llm_* columns + the 3
dup_*_success_only columns were added later -- llm_prompt_dup_pct_task_group/within_trial
are only filled for tau; dup_pct_success_only/n_success_only/dup_success_only_note are
filled for all 11 AgentBench cells starting round 2 (including round 3's
llmcompiler_math, automatically, no code change); tau/AgentFlow stay empty there -- those
two groups' tool-dup definition is different (ToolEvent.output_fp; the canned-failure-
string concept does not apply to either group), out of scope).

New compiler group (mini-SWE, SWE-bench Lite -- matching x-axis with m1.py): reuses
m1.py's merged loader (_load_swe_events_by_key(), the two SWE_TRACE_PATHS files, 15
instances) as-is -- cell composition automatically lines up with m1.py's new compiler
group, no code change. tool-dup applies
_dup_pct_agentbench()/_dup_pct_agentbench_success_only() as-is to the pooled tool-event
set across all 15 instances (is_finish_or_reset excluded, same filter as m1.py) -- the same
level of abstraction as AgentBench's one agent_key already being a pooled "run" of n=10
tasks (SWE has one agent_key per instance, so this group's equivalent "run" unit is pooled
across all 15 instances). llm-dup applies _llm_dup_pct() as-is to the pooled llm-event set
across all 15 instances -- same as the AgentBench columns, filling only
prompt_dup_pct (plotted) and response_dup_pct (CSV-only) with raw values ("llm-dup
success-only" is not a concept that exists anywhere in this codebase --
_classify_tool_output() is a TOOL-output-only classifier, and there is no failure-signature
classifier anywhere for LLM responses -- out of scope for "reuse the existing function"; none
is built new here). Measured: tool-dup raw n=2285 dup=2047 (89.6%), success-only n=2285
dup=2047 (89.6%, numerically identical to raw) -- SWE's tool (bash) output_preview is raw
text (object_trace.py::digest_summary(), no JSON encoding, unlike AgentBench's other tools
-- a different convention from the other tools, confirmed as a real risk the module's own
opening caution flagged). So _classify_tool_output()'s json.loads(preview) step fails for
essentially all of them, classifying all 2285/2285 as 'unverified' (0
error_string/normal_result/empty_degenerate), and under the no-forced-output principle
'unverified' stays conservatively on the success side, so success-only ends up numerically
identical to raw -- this does not mean "there are no failures," it means "this filter has
no signal to tell SWE's bash text apart." The single largest contributor to the raw 2047
duplicates is one output_digest (empty stdout+stderr, output_chars==0 -- a command like
sed -i/git apply that succeeds silently, involved in 1303 events total across all 15
instances, contributing 1302 of the duplicates).

Audit follow-up (a factual correction to an earlier version, which wrongly described this
duplication as "a coincidental collision across 15 unrelated instances/repos"): breaking it
down by agent_key shows nearly the opposite -- K=15 different instances are involved in this
digest, but of the 1302 duplicates, only 14 are genuinely caused by a "different instance"
(cross-instance, K-1=14); the remaining 1288 (within-instance, C-K where C=1303) are "the
same instance reproducing its own empty output again" -- not 15 repos coincidentally
overlapping, but overwhelmingly one instance repeatedly running a silent command (sed -i/
git apply, etc.) within its own episode (62.9% of all raw dup -- cross-instance contributes
only 0.7%; both are enforced by assert against a live recomputation that matches an
independent auditor's own recomputed numbers exactly). Neither case is genuinely
T3-cacheable content either way (a real cache keys on command+environment, not output bytes
alone) -- the same kind of distortion as reflexion_hotpotqa's "No search results found."
dominance pattern (more extreme here), carried in dup_success_only_note. Recommendation
applied: the dup_pct of the non-empty pool, with the empty-output group excluded entirely,
is still 75.9% (n=982, reusing the existing _dup_pct_agentbench, no new function) -- so the
89.6% is not purely an empty-output artifact (pooling scope is left as-is: switching to
per-instance gives 88.8%, not much different, confirming scope itself is not the source of
the distortion). Double-logging check (both the output-shape and input-shape
patterns): 0 across all 15 instances. A separate exact-duplicate-adjacent-pair check
(matching event_id adjacency + identical input_digest and output_digest) also found 0 --
mini-swe-agent monkeypatches env.execute exactly once per instance in
instrumented_agent.py, so one real bash call produces exactly one log_tool() call (no
dual-encoding dispatch structurally exists), consistent with the negative result -- this
kind of double logging cannot happen here by construction. llm-dup measured:
prompt_dup_pct=0.0%, response_dup_pct=0.0% (n=2272, measured-zero -- 15 different
repos/bugs means prompts had no reason to overlap in the first place, not missing data).

"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED, RAW, THIRD_PARTY  # noqa: E402
from common.figdata import load_agentflow, load_pools  # noqa: E402
from common.figstyle import BENCH_COLOR, DISPLAY_NAME, OI, W2, display_rows, grouped_axis, save, write_csv  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))  # experiments/01_characterization/_shared/
import e10_data  # noqa: E402
import m1  # noqa: E402

OUT_DIR = PROCESSED / "fig05_duplicates"
# Fig. 5 counts the first two completed repetitions of the AB-MCTS and AFlow cells. Their
# campaigns later collected more repetitions, which are not part of the drawn values.
PAPER_REPS = 2

TAU_GROUP = "τ-bench FC"
AGENTFLOW_GROUP = m1.AGENTFLOW_GROUP  # "AgentFlow (linear)" -- single source, kept in sync with M1
SWE_GROUP = m1.SWE_GROUP  # "mini-SWE (SWE-bench Lite)" -- single source, kept in sync with M1
# Group-axis-render-only line-broken version (same source as m1.py::SWE_GROUP_AXIS_LABEL)
# -- the CSV "group" column keeps SWE_GROUP (no line break) as-is; the layout fix only
# applies to the rendered figure (see m1.py's SWE_GROUP_AXIS_LABEL comment).
SWE_GROUP_AXIS_LABEL = m1.SWE_GROUP_AXIS_LABEL
SWE_BENCH = m1.SWE_BENCH  # "swebench_lite" -- cell/tick label, same as M1's workload label
AGENTBENCH_WORKLOADS = ["hotpotqa", "math", "humaneval"]  # same workloads M1 plots
# (only webshop excluded; math was re-included by m1.py via the Wolfram campaign, and this
# module reuses m1._load_events_by_key() as-is, so the math-campaign events are
# automatically joined in too -- the only code change for that was this one list)
A1_14B_TRACE = RAW / "a1_planner_sizes" / "qwen3_14b" / "raw" / "calls.jsonl"
TAU_HIST_DIR = THIRD_PARTY / "tau-bench" / "historical_trajectories"

# Follow-up 3: the AgentFlow LLM-digest rerun (run_agentflow_probe_memo.py,
# AGENTFLOW_PROBE_LLM_LOG=1 -- adds an event_type=="llm_call" row alongside tool_call/
# run_start/run_end). 2wiki comes from the wiki/ file, gameof24/aime24 from the compute/
# file. This trace is a different "rerun" from the tool-dup source (af14/a1 qwen3_14b, A1_14B_TRACE
# above), so it is never mixed into the tool-dup values (see build() below).
AGENTFLOW_LLM_DIGEST_DIR = RAW / "agentflow_llm_digest"
AGENTFLOW_LLM_DIGEST_FILES = {
    "2wiki": AGENTFLOW_LLM_DIGEST_DIR / "wiki" / "raw" / "calls.jsonl",
    "gameof24": AGENTFLOW_LLM_DIGEST_DIR / "compute" / "raw" / "calls.jsonl",
    "aime24": AGENTFLOW_LLM_DIGEST_DIR / "compute" / "raw" / "calls.jsonl",
}
# The same calls.jsonl mixes planner (14B) and "second LLM" (the compute-tool executor, 7B)
# calls (confirmed in run_agentflow_probe_memo.py: the planner and executor share one
# create_llm_engine instrumentation point). M1/M2's AgentFlow cells are unified on the 14B
# planner (same principle as m1.py's MODEL constant), so only planner calls are used here
# -- the 7B plays a different role (the same "2nd LLM call" m1.py's AGENTFLOW_HATCH_WORKLOADS
# hatch already points at), and mixing it in would distort the result.
AGENTFLOW_LLM_MODEL = "vllm-Qwen/Qwen3-14B"

# AB-MCTS/AFlow groups (new, E10 extension -- adding AB-MCTS's and AFlow's LLM-prompt-dup
# rows). Neither can fill in tool-output dup (dup_pct/n, the original first series):
# AB-MCTS's results.events.jsonl tool events have no output_digest at all (confirmed
# against run_abmcts_probe.py::record_event()'s schema -- the same event m1.py already
# references), and AFlow has no tool instrumentation at all (the same reason m1.py excludes
# AFlow from M1). Only llm_prompt_dup_pct (the second series) is filled, defined not from
# AgentBench's raw prompt_digest field but from the T0 proxy log's own dedup key (model+
# messages+temperature+top_p+max_tokens+stop) -- (cacheable-uniq)/cacheable. See
# _abmcts_llm_dup_rows()/_aflow_llm_dup_rows().
ABMCTS_GROUP = m1.ABMCTS_GROUP  # "AB-MCTS" -- single source, kept in sync with M1
AFLOW_GROUP = "AFlow"  # AFlow is absent from M1 (excluded there), so m1.py has no matching constant -- a new literal.


def _dup_pct_by_run(events: list) -> tuple[float, int]:
    """Same existing m2 within-run dedup logic (over a ToolEvent pool -- shared by tau/AgentFlow).

    Counts duplicates only within a run (share_domain), and only successful reads go into
    the denominator (same as the original wide-fig2).
    """
    ok = [e for e in events if e.is_read and e.success]
    if not ok:
        return 0.0, 0
    by_run = defaultdict(list)
    for e in ok:
        by_run[e.share_domain].append(e)
    dup = sum(len(g) - len({e.output_fp for e in g}) for g in by_run.values())
    return round(100.0 * dup / len(ok), 1), len(ok)


def _dup_pct_agentbench(events: list[dict]) -> tuple[float, int]:
    """The output_digest duplicate rate of AgentBench's raw events (kind=='tool', excluding
    is_finish_or_reset -- same filter as m1.py). agent_key is already a single run per
    cell, so no further grouping is needed."""
    evs = [e for e in events if e["kind"] == "tool" and not e.get("is_finish_or_reset")]
    if not evs:
        return 0.0, 0
    digests = [e.get("output_digest", "") for e in evs]
    dup = len(digests) - len(set(digests))
    return round(100.0 * dup / len(evs), 1), len(evs)


# dup% double-check, round 1 (3 math cells) + round 2 (extended to all 8 AgentBench
# hotpotqa/humaneval cells + llmcompiler_humaneval). Round 1: of reflexion_math's 15 output_digest
# duplicates, 13 (86.7% of all of them) were one of 2 canned tool-failure strings (a
# numexpr parse failure / "no Wolfram Alpha result found" -- a fixed phrase regardless of
# input). Round 2 confirmed the same pattern in hotpotqa too: reflexion_hotpotqa's "No
# search results found." (24 of 49 duplicates, 75.0%), llmcompiler_hotpotqa's "No Results"
# (29 of 70 + 4 ValueError = 47.1%). Counter-examples were also confirmed:
# llmcompiler_hotpotqa's remaining duplicates (repeated bio-snippet searches) /
# lats_humaneval ("true"/regenerated test strings) / the react-family are genuine content,
# unaffected. A "repeatedly broken tool call, the same way every time" (not "duplicate
# content") inflating dup% is handled by recomputing a "success output only" version
# alongside the existing dup_pct (the existing dup_pct is left unchanged -- the same
# principle as m1.py's tool_share_sym_union_pct addition: keep the existing column, add a
# corrected one next to it).
#
# Detection method (a heuristic plus manual verification, instead of hardcoding): candidates
# are found with the uniq_inputs heuristic (if an output_digest group's input_digest splits
# into several different values, that signals "different questions converging on the same
# canned response" -- e.g. "No search results found." is flagged by 24 different inputs,
# "No Results" by 20, whereas genuine reuse overwhelmingly has uniq_inputs==1) -- then the
# top groups' actual output_preview is read directly and manually judged "a generic failure
# phrase" vs "specific genuine content" (the full breakdown is in
# analyze_math_dup_audit.py). The final detection has two branches:
#   1) KNOWN_TOOL_FAILURE_STRINGS -- manually verified exact strings (short, so never
#      truncated, identical regardless of input).
#   2) _looks_like_tool_error() -- a structural check (works without knowing the content):
#      e.g. a `{"error": ...}`-shaped exception dump (confirmed in lats_hotpotqa's
#      ConnectionError, llmcompiler_humaneval's TypeError), or a string starting with
#      "XxxError(...)"/"Exception(...)" (confirmed in llmcompiler_hotpotqa's lookup
#      ValueError -- the page list differs every time, so an exact string match cannot
#      catch it, which is why a structural check was needed).
KNOWN_TOOL_FAILURE_STRINGS = {
    "Error while evaluating expression!",       # simplecalc (numexpr) parse failure -- input-independent
    "No good Wolfram Alpha Result was found",   # no WolframAlpha result -- input-independent
    "No search results found.",                 # hotpotqa search (reflexion) -- input-independent
    "No Results",                                # hotpotqa lookup (llmcompiler) -- input-independent
}
_EXCEPTION_PREFIX_RE = re.compile(r'^(?:[A-Za-z_][A-Za-z0-9_]*Error|Exception)\(')


def _looks_like_tool_error(preview: str) -> bool:
    """Catches an output that structurally looks like an exception/error even when it is
    not in the exact-string list (for a case whose content varies every time, so an exact
    match cannot catch it -- e.g. a ValueError whose page list differs every time). preview
    arrives JSON-escaped (e.g. '"ValueError(...' -- one leading double-quote), so only that
    leading quote is stripped before checking -- a truncated preview's prefix is always
    intact, so this works regardless of truncation."""
    if preview.startswith('{"error"'):
        return True
    body = preview[1:] if preview.startswith('"') else preview
    return bool(_EXCEPTION_PREFIX_RE.match(body))


def _classify_tool_output(preview: str, output_chars: int) -> str:
    """Classifies one output_preview as 'error_string' | 'normal_result' |
    'empty_degenerate' | 'unverified'. The structural checks (the two above) apply even to
    a truncated preview, as long as its prefix survives; the exact-string match and
    degenerate-value check only apply when it was not truncated (a short string, so it is
    almost never truncated anyway) -- if neither applies and truncation hides the real
    content, 'unverified' (no forced output -- same principle as
    analyze_math_dup_audit.py's handling of lats_hotpotqa)."""
    if _looks_like_tool_error(preview):
        return "error_string"
    if output_chars != len(preview):
        return "unverified"
    try:
        val = json.loads(preview)
    except Exception:
        return "unverified"
    if isinstance(val, str):
        if val in KNOWN_TOOL_FAILURE_STRINGS:
            return "error_string"
        if val.strip().lower() in {"", "nan", "null", "none", "inf", "-inf", "nil"}:
            return "empty_degenerate"
    return "normal_result"


def _dup_pct_agentbench_success_only(events: list[dict]) -> tuple[float, int]:
    """Same as _dup_pct_agentbench, but recomputed after excluding any call
    _classify_tool_output() judged 'error_string' from the population.

    'unverified' (a blob/truncated preview whose content could not be confirmed -- e.g. the
    LATS harness's env.step() dict blob) is not assumed to be a failure, it stays on the
    "success" side (conservative -- some unfiltered failures may remain, i.e. this column
    is not an upper bound on the real success rate, only a lower bound on the failure share
    this particular method can catch). Per-cell limitations are in
    analyze_math_dup_audit.py (e.g. lats_hotpotqa: 172 of 173 are blob+truncated, so this
    filter catches almost nothing there -- only a qualitative uniq_inputs-based estimate is
    possible).
    """
    evs = [e for e in events if e["kind"] == "tool" and not e.get("is_finish_or_reset")]
    success = [e for e in evs
               if _classify_tool_output(e.get("output_preview", ""), e.get("output_chars", -1)) != "error_string"]
    if not success:
        return 0.0, 0
    digests = [e.get("output_digest", "") for e in success]
    dup = len(digests) - len(set(digests))
    return round(100.0 * dup / len(success), 1), len(success)


def _llm_dup_pct(events: list[dict]) -> tuple[float, float, int]:
    """The within-run prompt_digest/response_digest duplicate rate of AgentBench's raw
    events (kind=='llm') -- the T0 (decode response cache) reuse opportunity. agent_key is
    already a single run per cell, so no further grouping is needed, same as
    _dup_pct_agentbench.

    Returns: (prompt_dup_pct, response_dup_pct, n). prompt_dup_pct is what gets plotted
    (see the module docstring's "decode-dup series added" section) -- seed lives in
    request_params and is not part of the prompt_digest computation, so a rerun of the
    identical prompt under a different seed is still caught as a duplicate here.
    """
    evs = [e for e in events if e["kind"] == "llm"]
    if not evs:
        return 0.0, 0.0, 0
    prompt_digests = [e.get("prompt_digest", "") for e in evs]
    response_digests = [e.get("response_digest", "") for e in evs]
    p_dup = len(prompt_digests) - len(set(prompt_digests))
    r_dup = len(response_digests) - len(set(response_digests))
    return round(100.0 * p_dup / len(evs), 1), round(100.0 * r_dup / len(evs), 1), len(evs)


def _agentflow_llm_dup(cell: str) -> tuple[float, float, int]:
    """The within-run prompt_digest/response_digest duplicate rate of
    AGENTFLOW_LLM_DIGEST_FILES[cell]'s event_type=='llm_call' & model_string==
    AGENTFLOW_LLM_MODEL (14B planner only) rows.

    "within-run" = the same unit as the existing tool-dup's _dup_pct_by_run()'s
    share_domain grouping (tool_reuse_replay.load_agentflow's share_domain=
    f"af::{bench}") -- one benchmark's entire n=10 task sweep counts as one group (not
    split further per task).

    Returns: (prompt_dup_pct, response_dup_pct, n). n=0 (the file has no row for this
    bench+model) returns (0.0, 0.0, 0) -- it is the caller's job to treat that case as
    missing (empty) in the CSV/figure rather than a real zero (currently all three of
    2wiki/gameof24/aime24 have n>0, so this never triggers in practice).
    """
    path = AGENTFLOW_LLM_DIGEST_FILES[cell]
    evs = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("event_type") == "llm_call" and row.get("benchmark") == cell \
                    and row.get("model_string") == AGENTFLOW_LLM_MODEL:
                evs.append(row)
    if not evs:
        return 0.0, 0.0, 0
    prompt_digests = [e.get("prompt_digest", "") for e in evs]
    response_digests = [e.get("response_digest", "") for e in evs]
    p_dup = len(prompt_digests) - len(set(prompt_digests))
    r_dup = len(response_digests) - len(set(response_digests))
    return round(100.0 * p_dup / len(evs), 1), round(100.0 * r_dup / len(evs), 1), len(evs)


def _normalize_assistant_response(msg: dict) -> dict:
    """Strip volatile per-call fields from an assistant turn before hashing it as a
    "response" -- tool_calls[*]["id"] is an API-assigned call id that's different on every
    request even when the function name+arguments are byte-identical (checked directly: no
    two historical_trajectories tool_calls entries ever share an id), so hashing the raw dict
    would make response_dup measure "did the API mint the same random id twice" instead of
    "did the model produce the same content twice". Same "exclude non-content fields"
    principle prompt_digest already applies to request_params.seed (module docstring) --
    applied here to the response side. Keeps role/content/tool_calls(type+function only)."""
    out = {"role": msg.get("role"), "content": msg.get("content")}
    tool_calls = msg.get("tool_calls")
    if tool_calls:
        out["tool_calls"] = [{"type": tc.get("type"), "function": tc.get("function")}
                              for tc in tool_calls]
    return out


def _stable_json(value) -> str:
    """Reimplements run_e2_reuse_opportunity_audit.py::stable_json (that script needs an
    HF tokenizer and so cannot be imported -- this repository's python3 does not have
    transformers installed). The value must match that function exactly for the T0 dedup
    key to reproduce: json.dumps(..., sort_keys=True) removes any message-dict ordering
    jitter via a canonical serialization."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _tau_prompt_dup() -> dict[str, dict]:
    """Reconstructs prompts from the historical_trajectories raw chat log to compute 3
    grains of per-domain T0 (decode cache) reuse opportunity -- reimplements
    run_e2_reuse_opportunity_audit.py::load_tau_bench()/build_t0()'s dedup logic (canonical
    serialize + sha256, grouped by (model, key)) as-is (see the module docstring's
    "follow-up 2" section; the tokenizer is T1-only and never enters the T0 key).

    Each assistant turn's prompt = every message up to that point (history, not including
    this turn itself). Must be grouped by (model, sha256(stable_json(history))) to be
    correct -- unlike a tool output, an LLM response differs per model, so a different
    model cannot safely reuse the T0 cache even for the identical prompt (unlike tool-dup's
    output_fp-only key).

    Returns: {"airline": {...}, "retail": {...}}, each value a dict:
      within_trial_pct -- within one of E2's task_id (file + trial index = one individual
        run) only. Since history grows monotonically every turn, this must always be 0 --
        enforced by assert below.
      task_group_pct   -- duplication between trials of the same task (domain::task_id,
        the same definition as tool_reuse_replay.load_tau's group_id).
      domain_wide_pct  -- the entire domain (every task_id, trial, gpt-4o+sonnet combined)
        as one group -- exactly the same unit as the existing tool-dup's _dup_pct_by_run()'s
        share_domain grouping, so it is consistent with the within-run principle (this is
        what m2 plots).
      response_domain_wide_pct -- the duplicate rate of the response (that same assistant
        turn itself, normalized by stripping volatile fields like tool_calls[*].id -- see
        _normalize_assistant_response()), grouped the same way as domain_wide (the whole
        domain, (model,digest) key). Unlike the prompt columns, there is no task_group/
        within_trial grain for this (the CSV has no response column for those grains --
        only the response figure matching the one prompt grain that gets plotted,
        domain_wide, is needed -- an empty-cell sweep addition).
      n                -- the domain_wide denominator (that domain's assistant-turn count).
    """
    by_domain: dict[str, list[dict]] = defaultdict(list)
    resp_by_domain: dict[str, list[tuple]] = defaultdict(list)
    for path in sorted(TAU_HIST_DIR.glob("*.json")):
        stem_lower = path.stem.lower()
        model = "gpt-4o" if stem_lower.startswith("gpt-4o") else "claude-sonnet-3.5-new"
        domain = "airline" if "airline" in stem_lower else "retail"
        records = json.loads(path.read_text(encoding="utf-8"))
        for traj_index, record in enumerate(records):
            trial_scope = f"{path.stem}::{traj_index}"           # E2's task_id grain
            task_group = f"{domain}::{record.get('task_id')}"    # tool_reuse_replay's group_id grain
            history: list = []
            for msg in record.get("traj") or []:
                if str(msg.get("role", "")) == "assistant":
                    digest = hashlib.sha256(_stable_json(history).encode("utf-8")).hexdigest()
                    by_domain[domain].append({"key": (model, digest), "trial": trial_scope,
                                               "task_group": task_group})
                    resp_digest = hashlib.sha256(_stable_json(
                        _normalize_assistant_response(msg)).encode("utf-8")).hexdigest()
                    resp_by_domain[domain].append((model, resp_digest))
                history.append(msg)

    def dup_count(items: list[dict], group_key: str) -> int:
        groups: dict[str, list] = defaultdict(list)
        for it in items:
            groups[it[group_key]].append(it["key"])
        return sum(len(g) - len(set(g)) for g in groups.values())

    out: dict[str, dict] = {}
    pooled_dup = pooled_n = 0
    for domain, items in by_domain.items():
        n = len(items)
        dup_trial = dup_count(items, "trial")
        dup_group = dup_count(items, "task_group")
        all_keys = [it["key"] for it in items]
        dup_domain = len(all_keys) - len(set(all_keys))
        # audit assert: history grows monotonically every assistant turn, so a prompt
        # cannot repeat within the same trial -- nonzero means the parsing logic is broken.
        assert dup_trial == 0, f"tau {domain}: expected 0 within-trial prompt dup, got {dup_trial}"
        resp_keys = resp_by_domain[domain]
        assert len(resp_keys) == n, f"tau {domain}: response/prompt turn count mismatch"
        dup_response = len(resp_keys) - len(set(resp_keys))
        out[domain] = {
            "within_trial_pct": round(100.0 * dup_trial / n, 1),
            "task_group_pct": round(100.0 * dup_group / n, 1),
            "domain_wide_pct": round(100.0 * dup_domain / n, 1),
            "response_domain_wide_pct": round(100.0 * dup_response / n, 1),
            "n": n,
        }
        pooled_dup += dup_domain
        pooled_n += n
    # E2 cross-check: combining the two domains' domain_wide duplicates reproduces exactly
    # the same scope E2 measured as WL_TAU_HIST (airline+retail, gpt-4o+sonnet combined) --
    # matching E2's own result (RAW/e2_reuse_opportunity/t0_summary.csv) to the decimal
    # point confirms this reimplementation is correct.
    e2_row = next(
        r for r in csv.DictReader((RAW / "e2_reuse_opportunity" / "t0_summary.csv").open(encoding="utf-8-sig"))
        if r["workload"].startswith("tau-bench historical") and r["outcome_group"] == "all"
    )
    pooled_pct = round(100.0 * pooled_dup / pooled_n, 6) if pooled_n else 0.0
    e2_pct = round(float(e2_row["exact_duplicate_pct"]), 6)
    assert pooled_dup == int(e2_row["exact_duplicate_calls"]) and pooled_n == int(e2_row["total_llm_calls"]), (
        f"tau prompt-dup reconstruction diverged from E2: got {pooled_dup}/{pooled_n} ({pooled_pct}%), "
        f"E2 has {e2_row['exact_duplicate_calls']}/{e2_row['total_llm_calls']} ({e2_pct}%)"
    )
    print(f"  tau prompt-dup vs E2 t0_summary.csv: {pooled_dup}/{pooled_n} = {pooled_pct}% "
          f"(E2: {e2_pct}%) -- exact match")
    return out


def _pooled_proxy_stats(reps: list[dict]) -> tuple[int, int]:
    """Sums several ok reps' T0 proxy statistics: (cacheable, unique_keys). Each rep's
    "proxy" field (from the e10_data loader, reusing analyze_aflow_run.py::proxy_stats,
    based on the T0 proxy's cacheable/cache_result) is simply summed across reps -- each
    rep starts a fresh proxy per arm (both run_abmcts_cells.sh/run_aflow_cells.sh restart
    the proxy per arm), so each rep's unique-key population is independent, and summing
    them is not double-counting.

    Investigated once (whether this has the same carryover issue e10.py's run-local replay
    fix addressed -- no code change, findings recorded only): the dup_pct this function
    feeds (=1-uniq/cacheable, see the call site below) never uses hits at all -- uniq
    (=proxy_unique_keys, the count of distinct keys seen in this log) only counts "how many
    different keys existed," independent of each key's own hit/miss outcome, so even with
    carryover (the STORE is process-resident, so a key's very first appearance can already
    be a hit) uniq itself comes out exactly the same as e10.py's own run_local_uniq by
    definition (cross-checked directly: AFlow humaneval's cacheable/uniq=518/140 matches
    e10.py's replay-derived run-local value exactly). So dup=cacheable-uniq always falls in
    [0, cacheable] (uniq<=cacheable always holds), so the kind of accident e10.py's F1 (a
    dup_pct exceeding 100%) cannot happen here in the first place -- there is no value here
    that a run-local recomputation would change (no code change here).
    """
    cacheable = sum(int(r["proxy"]["proxy_cacheable_calls"] or 0) for r in reps)
    uniq = sum(int(r["proxy"]["proxy_unique_keys"] or 0) for r in reps)
    return cacheable, uniq


def _tool_output_dup_pct(dirs: list) -> tuple:
    """The within-rep output_digest duplicate rate of tool_events.jsonl across several v2
    baseline (observe) arm rep directories -- new, feeding the "AB-MCTS/AFlow groups" tool
    output-content dup series (see the module-top comment "AB-MCTS/AFlow groups").

    Each rep is treated as an independent "run" (its cache/trace starts fresh per rep, same
    pooling principle as m1.py::_abmcts_rows()/e10.py::_pooled_proxy) -- dedup happens
    **only within** a rep, and (dup, n) is summed across reps afterward -- the same
    within-run principle as _dup_pct_by_run()/_dup_pct_agentbench()'s "count duplicates
    only within a run": deduping all reps concatenated together would count two unrelated
    runs that coincidentally produced the same output as "duplication" too, inflating the
    result (confirmed by measurement: concat-then-dedup gives 50.4% for AFlow hotpotqa,
    while dedup-per-rep-then-sum gives 30.8% -- a substantial difference).

    An event with output_digest=="" and an error set (the tool call itself failed, so there
    is no output) is excluded from both numerator and denominator (per spec) -- even if it
    is still eligible=True (the P-Object verdict was already decided *before* execution),
    there is no actual output content to compare for a reuse verdict (see
    e10_data.py::load_tool_events()'s docstring, run_abmcts_probe.py::record_tool_event()).

    Returns: (dup_pct, n) -- if n==0, dup_pct="" (missing, distinct from 0%).
    """
    dup_total = n_total = 0
    for d in dirs:
        evs = [e for e in e10_data.load_tool_events(d)
               if not (e.get("output_digest") == "" and e.get("error"))]
        digests = [e["output_digest"] for e in evs]
        dup_total += len(digests) - len(set(digests))
        n_total += len(digests)
    dup_pct = round(100.0 * dup_total / n_total, 1) if n_total else ""
    return dup_pct, n_total


def _abmcts_llm_dup_rows() -> list[dict]:
    """AB-MCTS group -- fills both LLM prompt dup (joint arm) and tool-output dup (baseline
    arm, new) (see the module-top comment "AB-MCTS/AFlow groups"). Note the two series come
    from **different arms**: joint arm (T0 on) proxy_log gives dup_pct =
    (cacheable-uniq)/cacheable*100 (per spec). tool-output dup (new, the dup_pct/n columns)
    is computed with _tool_output_dup_pct() from the baseline (observe) arm's v2
    tool_events.jsonl -- it must be baseline because: (1) the joint arm actually serves via
    T3 memoize, so its trace is not "a natural call pattern unaffected by serving" (the same
    reason other figures use a baseline-arm convention), (2) in the baseline arm, T0 is off
    (mode=="off"), so key_sha256 is always an empty string there, meaning
    llm_prompt_dup_pct itself cannot be produced from it (conversely, tool dup can be
    computed from baseline alone, independent of T0) -- so one row carries two series from
    two different arms side by side. A workload with no joint rep yet is skipped (only
    cells that exist, same convention as m1.py).
    """
    rows = []
    for workload in m1.ABMCTS_WORKLOADS:
        joint_reps = [r for r in e10_data.load_abmcts_reps(workload)["joint"] if r["status"] == "ok"][:PAPER_REPS]
        if not joint_reps:
            continue
        cacheable, uniq = _pooled_proxy_stats(joint_reps)
        # 2 decimal places -- this value (the joint/cache arm's T0 proxy cacheable/uniq) is
        # the same source and formula as e10.py's own dup_pct, so it matches that CSV's
        # existing 2-decimal convention (every other group in m2.py uses 1 decimal -- this
        # group is the exception, since it is directly cross-checked against e10).
        llm_dup_pct = round(100.0 * (cacheable - uniq) / cacheable, 2) if cacheable else ""

        base_reps = [r for r in e10_data.load_abmcts_v2_reps(workload)["baseline"] if r["status"] == "ok"][:PAPER_REPS]
        tool_dup_pct, tool_n = _tool_output_dup_pct([r["dir"] for r in base_reps])

        rows.append({
            "cell": workload, "group": ABMCTS_GROUP, "dup_pct": tool_dup_pct, "n": tool_n,
            "llm_prompt_dup_pct": llm_dup_pct, "llm_response_dup_pct": "", "llm_n": cacheable,
            "llm_prompt_dup_pct_task_group": "", "llm_prompt_dup_pct_within_trial": "",
            "llm_note": "dup_pct/n here is tool-OUTPUT dup (v2 tool_events.jsonl, baseline/"
                        f"observe arm, {len(base_reps)} ok rep(s), within-rep dedup summed across "
                        "reps, output_digest=''+error events excluded) -- a DIFFERENT arm than "
                        "llm_prompt_dup_pct below (joint arm, T0 on; see docstring for why). "
                        "llm_prompt_dup_pct is (cacheable-uniq)/cacheable over the T0 proxy log's "
                        "dedup key (model+messages+temperature+top_p+max_tokens+stop), NOT "
                        "AgentBench's raw prompt_digest field -- same concept, different layer "
                        f"(joint arm, T0 on, {len(joint_reps)} ok rep(s)).",
            "dup_pct_success_only": "", "n_success_only": "", "dup_success_only_note": "",
            "source": f"abmcts_probe_v2/{workload}/baseline_r*/tool_events.jsonl "
                      f"({len(base_reps)} ok rep(s)) + abmcts_probe/{workload}/joint_r*/"
                      f"proxy_log.jsonl ({len(joint_reps)} ok rep(s))",
        })
    return rows


def _aflow_llm_dup_rows() -> list[dict]:
    """AFlow group -- fills both LLM prompt dup (v1 cache arm, unchanged this round -- diff-0)
    and tool-output dup (v2 baseline arm, new) -- same principle as
    _abmcts_llm_dup_rows() (the two series come from different sources). cache arm (v1,
    T0 on) proxy_log gives dup_pct = (cacheable-uniq)/cacheable*100 (per spec), summed over
    each bench's completed (status_done) reps. tool-output dup (new) is computed with
    _tool_output_dup_pct() from the v2 baseline (observe) arm's tool_events.jsonl -- using
    the baseline arm for the same reason as AB-MCTS (see _abmcts_llm_dup_rows()'s
    docstring). A bench with no completed v1 cache rep yet is not hidden -- it is still kept
    as an n/a row in the CSV (filled in on a future rebuild -- same convention as e10.py's
    CSV) -- the v2 baseline tool dup is still filled into that pending row (if available),
    since the two series' completion status is independent.
    """
    rows_by_bench: dict[str, list[dict]] = defaultdict(list)
    for r in e10_data.load_aflow_rows():
        if r["arm"] == "cache" and r["status_done"]:
            rows_by_bench[r["bench"]].append(r)

    aflow_v2_base_by_bench: dict[str, list] = defaultdict(list)
    for r in e10_data.load_aflow_v2_rows():
        if r["arm"] == "baseline" and r["status_done"]:
            aflow_v2_base_by_bench[r["bench"]].append(r)

    rows = []
    for bench in e10_data.AFLOW_BENCHES:
        dataset = e10_data.AFLOW_BENCH_TO_DATASET[bench]
        reps = rows_by_bench.get(bench, [])
        base_v2_reps = aflow_v2_base_by_bench.get(bench, [])[:PAPER_REPS]
        tool_dup_pct, tool_n = _tool_output_dup_pct(
            [e10_data.AFLOW_V2_DIR / bench / f"baseline_r{r['repeat']}" for r in base_v2_reps])
        if not reps:
            rows.append({
                "cell": dataset, "group": AFLOW_GROUP, "dup_pct": tool_dup_pct, "n": tool_n,
                "llm_prompt_dup_pct": "", "llm_response_dup_pct": "", "llm_n": "",
                "llm_prompt_dup_pct_task_group": "", "llm_prompt_dup_pct_within_trial": "",
                "llm_note": f"pending: no completed {bench}/cache_r* run yet under "
                            "RAW/e10_aflow_t0/ (rerun queue in progress) -- "
                            "will populate on next rebuild once a repeat finishes. (dup_pct/n "
                            "above is the SEPARATE v2 tool-output dup series, already available: "
                            f"{len(base_v2_reps)} ok e10_aflow_v2 baseline rep(s).)",
                "dup_pct_success_only": "", "n_success_only": "", "dup_success_only_note": "",
                "source": f"e10_aflow_t0/{bench}/cache_r*/proxy_log.jsonl (0 completed reps) + "
                          f"e10_aflow_v2/{bench}/baseline_r*/tool_events.jsonl "
                          f"({len(base_v2_reps)} ok rep(s))",
            })
            continue
        cacheable = sum(int(r["proxy_cacheable_calls"] or 0) for r in reps)
        uniq = sum(int(r["proxy_unique_keys"] or 0) for r in reps)
        # 2 decimal places -- same reason as the AB-MCTS group above (matches e10.py's own convention).
        llm_dup_pct = round(100.0 * (cacheable - uniq) / cacheable, 2) if cacheable else ""
        rows.append({
            "cell": dataset, "group": AFLOW_GROUP, "dup_pct": tool_dup_pct, "n": tool_n,
            "llm_prompt_dup_pct": llm_dup_pct, "llm_response_dup_pct": "", "llm_n": cacheable,
            "llm_prompt_dup_pct_task_group": "", "llm_prompt_dup_pct_within_trial": "",
            "llm_note": "dup_pct/n here is tool-OUTPUT dup (v2 tool_events.jsonl, baseline/observe "
                        f"arm, {len(base_v2_reps)} ok rep(s), within-rep dedup summed across reps, "
                        "output_digest=''+error events excluded -- none found in AFlow's baseline "
                        "arms) -- a DIFFERENT run than llm_prompt_dup_pct below (v1 e10_aflow_t0 "
                        "cache arm, T0 on, unchanged from before this round). llm_prompt_dup_pct is "
                        "(cacheable-uniq)/cacheable over the T0 proxy log's dedup key "
                        f"(analyze_aflow_run.py::proxy_stats, cache arm, T0 on, {len(reps)} ok "
                        "rep(s)).",
            "dup_pct_success_only": "", "n_success_only": "", "dup_success_only_note": "",
            "source": f"e10_aflow_t0/{bench}/cache_r*/proxy_log.jsonl ({len(reps)} ok rep(s)) + "
                      f"e10_aflow_v2/{bench}/baseline_r*/tool_events.jsonl "
                      f"({len(base_v2_reps)} ok rep(s))",
        })
    return rows


def build(pools_9: dict, af14: list) -> list[dict]:
    rows: list[dict] = []
    group_defs: list[tuple[str, int]] = []

    # -- tau-bench FC -- unchanged logic/values (no wall-clock, so absent from M1, see
    # footnote). The decode (llm_prompt_dup_pct) series' gap is resolved here: prompts are
    # reconstructed from historical_trajectories' raw chat log (no new instrumentation) --
    # see _tau_prompt_dup(); build() asserts this reimplementation matches E2's own
    # measured 5.51% exactly.
    tau_llm = _tau_prompt_dup()
    for cell, label in (("airline", "τ-airline"), ("retail", "τ-retail")):
        pct, n = _dup_pct_by_run(pools_9[label])
        tl = tau_llm[cell]
        rows.append({"cell": cell, "group": TAU_GROUP, "dup_pct": pct, "n": n,
                     "llm_prompt_dup_pct": tl["domain_wide_pct"],
                     # empty-cell sweep: response content IS available in the same historical
                     # chat log (the assistant turn's own message, right there in record["traj"])
                     # -- filled now via _normalize_assistant_response()'s id-stripped hash
                     # (see _tau_prompt_dup() docstring), not left blank.
                     "llm_response_dup_pct": tl["response_domain_wide_pct"],
                     "llm_n": tl["n"],
                     "llm_prompt_dup_pct_task_group": tl["task_group_pct"],
                     "llm_prompt_dup_pct_within_trial": tl["within_trial_pct"],
                     "llm_note": "prompt reconstructed from historical chat log (canonical "
                                 "serialize+hash per assistant turn); domain-wide (model,prompt) "
                                 "dedup plotted, see task-group/within-trial columns + E2 cross-check. "
                                 "llm_response_dup_pct uses the same reconstruction on the "
                                 "assistant's own turn (tool_calls[*].id stripped before hashing, "
                                 "see _normalize_assistant_response()).",
                     "dup_pct_success_only": "", "n_success_only": "", "dup_success_only_note": "",
                     "source": "tau historical trajectories (pools_9, unchanged) + "
                               "third_party/tau-bench/historical_trajectories "
                               "(reconstructed prompts)"})
    group_defs.append((TAU_GROUP, 2))

    # -- AgentFlow (linear) -- only the same single-14B-run source as M1 (pools_9/af_all_by's
    # 7B+14B pooling is not used here).
    a1_14b = load_agentflow(A1_14B_TRACE, "a1_14b", None, None)
    agentflow_sources = {
        "2wiki": ([e for e in af14 if e.share_domain == "af::2wiki"],
                  "e1c_model_sensitivity/raw/calls.jsonl (af14, 14B)"),
        "gameof24": ([e for e in a1_14b if e.share_domain == "af::gameof24"],
                     "a1_planner_sizes/qwen3_14b/raw/calls.jsonl"),
        "aime24": ([e for e in a1_14b if e.share_domain == "af::aime24"],
                   "a1_planner_sizes/qwen3_14b/raw/calls.jsonl"),
    }
    # decode (llm_*) series: resolved via follow-up 3 -- the event_type=='llm_call' rows in
    # agentflow_llm_digest/{wiki,compute}/raw/calls.jsonl (the AGENTFLOW_PROBE_LLM_LOG=1
    # rerun, see _agentflow_llm_dup()). As specified, tool-dup (dup_pct/n, the af14/a1
    # qwen3_14b traces) and llm-dup (agentflow_llm_digest, a separate rerun) come from
    # different runs and are never mixed -- the tool-dup value is unchanged from
    # agentflow_sources above; only the llm columns are filled from the new source, and
    # llm_note states it is a "different run."
    for cell in ("2wiki", "gameof24", "aime24"):
        events, source = agentflow_sources[cell]
        pct, n = _dup_pct_by_run(events)
        p_dup, r_dup, llm_n = _agentflow_llm_dup(cell)
        rows.append({"cell": cell, "group": AGENTFLOW_GROUP, "dup_pct": pct, "n": n,
                     "llm_prompt_dup_pct": p_dup, "llm_response_dup_pct": r_dup, "llm_n": llm_n,
                     "llm_prompt_dup_pct_task_group": "", "llm_prompt_dup_pct_within_trial": "",
                     "llm_note": "llm_* measured on a SEPARATE 14B-planner re-run "
                                 "(agentflow_llm_digest/, AGENTFLOW_PROBE_LLM_LOG=1) -- not the same "
                                 "run as dup_pct/n (tool-dup, af14/a1 qwen3_14b traces); tool-dup "
                                 "values unchanged from before this re-run existed",
                     "dup_pct_success_only": "", "n_success_only": "", "dup_success_only_note": "",
                     "source": f"{source} + agentflow_llm_digest/.../raw/calls.jsonl "
                               "(llm_call, separate 14B re-run)"})
    group_defs.append((AGENTFLOW_GROUP, 3))

    # -- ReAct/LATS/LLMCompiler (reflexion excluded, m1.POLICY_ORDER is the single source) --
    # reuses m1.py's exact same event loader (the new cell joined via EXTRA_EVENTS_PATHS is
    # already in events_by_key too).
    events_by_key = m1._load_events_by_key()
    _, event_source = m1._load_csv_rows()
    for policy in m1.POLICY_ORDER:
        n_bars = 0
        for workload in AGENTBENCH_WORKLOADS:
            key = f"{policy}_{workload}"
            if key not in events_by_key:
                continue  # only cells that exist (same situation as m1.py -- llmcompiler is only missing math... wait, now has it too)
            pct, n = _dup_pct_agentbench(events_by_key[key])
            p_dup, r_dup, llm_n = _llm_dup_pct(events_by_key[key])
            # success-output-only recomputation (round 1: 3 math cells / round 2: extended
            # to all AgentBench cells). Round 1 left hotpotqa/humaneval empty (no verified
            # failure strings yet); round 2's audit (analyze_math_dup_audit.py) verified
            # KNOWN_TOOL_FAILURE_STRINGS/_looks_like_tool_error() for the 2 hotpotqa strings
            # too, so all 11 cells are now filled -- caution on interpretation: 'unverified'
            # (a blob/truncated output whose content could not be confirmed) is never
            # counted as a failure, so a cell that is almost all blob, like lats_hotpotqa,
            # comes out nearly identical to the raw dup_pct here (meaning little gets
            # filtered by this method, not that it is "clean" -- stated in
            # dup_success_only_note).
            succ_pct, succ_n = _dup_pct_agentbench_success_only(events_by_key[key])
            succ_note = (f"excludes tool calls whose output structurally/exactly matches a known "
                         f"failure signature (KNOWN_TOOL_FAILURE_STRINGS, {len(KNOWN_TOOL_FAILURE_STRINGS)} "
                         "curated strings, + _looks_like_tool_error() structural check — see "
                         "analyze_math_dup_audit.py for per-cell verification detail/confidence); "
                         f"n dropped {n}->{succ_n} after removing known failures "
                         "(truncated/blob content that can't be verified is conservatively kept as "
                         "'success' -- this is a lower bound on the failure-driven share, not an "
                         "upper bound on cleanliness)")
            rows.append({"cell": workload, "group": m1.POLICY_LABEL[policy], "dup_pct": pct, "n": n,
                         "llm_prompt_dup_pct": p_dup, "llm_response_dup_pct": r_dup, "llm_n": llm_n,
                         "llm_prompt_dup_pct_task_group": "", "llm_prompt_dup_pct_within_trial": "",
                         # empty-cell sweep: this group's tool-dup/llm-dup both come from the
                         # same events_by_key[key] source (unlike tau/AgentFlow, where the
                         # llm columns come from a separate rerun) -- stating this
                         # explicitly (so an empty string does not look like "missing").
                         "llm_note": "same run as dup_pct/n (tool-dup and llm-dup both "
                                     "computed from the same events_by_key[...] source -- "
                                     "no separate re-run, unlike tau/AgentFlow's llm_* columns)",
                         "dup_pct_success_only": succ_pct, "n_success_only": succ_n,
                         "dup_success_only_note": succ_note,
                         "source": event_source[key]})
            n_bars += 1
        if n_bars:
            group_defs.append((m1.POLICY_LABEL[policy], n_bars))

    # -- mini-SWE (SWE-bench Lite) -- reuses m1.py's merged event loader (matches the
    # x-axis, see module docstring's "new compiler group"). agent_key is one per instance
    # (AgentBench already pools n=10 into one agent_key), so this group's "run" unit is the
    # full 15-instance pool.
    swe_by_key = m1._load_swe_events_by_key()
    swe_tool_events: list[dict] = []
    swe_llm_events: list[dict] = []
    for evs in swe_by_key.values():
        swe_tool_events += [e for e in evs if e["kind"] == "tool" and not e.get("is_finish_or_reset")]
        swe_llm_events += [e for e in evs if e["kind"] == "llm"]
    pct, n = _dup_pct_agentbench(swe_tool_events)
    p_dup, r_dup, llm_n = _llm_dup_pct(swe_llm_events)
    succ_pct, succ_n = _dup_pct_agentbench_success_only(swe_tool_events)

    # Why success-only == raw (see module docstring) -- SWE's bash output_preview is raw
    # text, so _classify_tool_output()'s json.loads() fails for essentially all of them,
    # leaving every event 'unverified' (conservatively kept on the success side under the
    # no-forced-output principle). Cross-checked with a live recomputation (assert) +
    # breaking down where the raw dup comes from.
    swe_digest_groups: dict[str, list[dict]] = defaultdict(list)
    for e in swe_tool_events:
        swe_digest_groups[e.get("output_digest", "")].append(e)
    swe_dup_total = sum(len(g) - 1 for g in swe_digest_groups.values() if len(g) > 1)
    assert abs(pct - round(100.0 * swe_dup_total / n, 1)) < 0.05, \
        f"swe: recomputed dup_pct {round(100.0 * swe_dup_total / n, 1)} != _dup_pct_agentbench {pct}"

    # Audit follow-up (a factual correction): an earlier version described the empty-output
    # (output_chars==0) group's duplication as "a coincidental collision across 15 unrelated
    # instances" -- the causality was actually backwards. One digest group (C events total,
    # involving K different instances) splits its dup contribution (C-1) into two parts:
    #   within-instance = C-K (that same instance reappearing -- the same instance repeating a silent command)
    #   cross-instance   = K-1 (only counted once each time a "different" instance is the
    #                      first to land on a digest some earlier instance already used)
    # The identity within+cross == C-1 is enforced below by assert (true by definition, but
    # guards against an arithmetic slip).
    swe_empty_group = [e for e in swe_tool_events if e.get("output_chars") == 0]
    swe_empty_c = len(swe_empty_group)
    swe_empty_k = len({e["agent_key"] for e in swe_empty_group})
    swe_empty_within = swe_empty_c - swe_empty_k
    swe_empty_cross = swe_empty_k - 1
    assert swe_empty_within + swe_empty_cross == swe_empty_c - 1, (
        f"swe empty-output within/cross decomposition broken: within={swe_empty_within} "
        f"cross={swe_empty_cross} but C-1={swe_empty_c - 1}"
    )
    # Matches an independent auditor's own recomputation exactly (within=1288, cross=14) --
    # enforced so a future rebuild cannot silently produce a wrong number if the trace changes.
    assert (swe_empty_within, swe_empty_cross) == (1288, 14), (
        f"swe empty-output within/cross {swe_empty_within}/{swe_empty_cross} != audited "
        "1288/14 (independent recompute) -- trace data changed, update the audited numbers"
    )

    # Recommendation applied: the dup% of the "non-empty" pool with the empty-output group
    # excluded entirely (reusing the existing _dup_pct_agentbench, no new function) --
    # pooling scope is left as-is (per instruction: do not change it; per-instance would
    # give 88.8%, out of scope here -- used only as a side check confirming scope is not the
    # source of the distortion).
    swe_nonempty_events = [e for e in swe_tool_events if e.get("output_chars") != 0]
    swe_nonempty_pct, swe_nonempty_n = _dup_pct_agentbench(swe_nonempty_events)
    assert abs(swe_nonempty_pct - 75.9) < 0.15, (
        f"swe non-empty dup_pct {swe_nonempty_pct}% != audited 75.9% (independent recompute)"
    )
    swe_empty_within_pct_of_all = round(100.0 * swe_empty_within / swe_dup_total, 1)
    swe_empty_cross_pct_of_all = round(100.0 * swe_empty_cross / swe_dup_total, 1)

    swe_succ_note = (
        f"_classify_tool_output() cannot discriminate SWE's bash output_preview (raw text, "
        "not JSON-quoted like AgentBench's other tools -- object_trace.py::digest_summary() "
        f"applies no JSON encoding): all {n} events classify 'unverified' (0 "
        "error_string/normal_result/empty_degenerate), so success-only is numerically identical "
        f"to raw here (n unchanged {n}->{succ_n}) -- this means 'the filter has no signal for "
        "this format', not 'no failures exist'. Separately, double-logging check (reused "
        "analyze_math_dup_audit.py::_find_adjacent_pairs, both known shapes, + an exact-duplicate-"
        "adjacent-pair check) found 0 artifacts across all 15 instances -- structurally expected, "
        "since instrumented_agent.py monkeypatches env.execute exactly once per instance (one "
        "log_tool() per real bash call, no dual-encoding dispatch like llmcompiler's). The single "
        f"largest contributor is empty stdout+stderr (output_chars==0, {swe_empty_c} events across "
        f"all 15 instances, contributing {swe_empty_c - 1} of the {swe_dup_total} raw dup, e.g. "
        "silent successful sed -i/git apply). CORRECTION (an earlier version of this note had the "
        "causality backwards): decomposing those dup by which instance(agent_key) produced them -- "
        f"within-instance (the SAME instance re-hitting its own empty-output digest) = "
        f"{swe_empty_within} ({swe_empty_within_pct_of_all}% of ALL raw dup), cross-instance (a "
        "genuinely different instance's first empty-output event landing on a digest some other "
        f"instance already used) = only {swe_empty_cross} ({swe_empty_cross_pct_of_all}% of all raw "
        "dup). So this is overwhelmingly ONE instance repeatedly running silent commands (sed -i/"
        "git apply/etc. with no stdout) within its own episode, not 15 unrelated repos "
        "coincidentally colliding. Still not genuine T3-cacheable content either way (a real cache "
        "keys on command+environment, not output bytes alone); same distortion pattern as "
        "the canned-string dominance documented for AgentBench cells in math_dup_audit.csv "
        "(a single repeated failure/near-empty string masquerading as reuse), more extreme "
        "here. Excluding the "
        f"empty-output group entirely, the remaining pool's dup_pct is {swe_nonempty_pct}% "
        f"(n={swe_nonempty_n}) -- still substantial, so the 89.6% raw number isn't purely an "
        "empty-output artifact either (pooling scope unchanged: per-instance dedup would give "
        "88.8%, close enough that scope isn't the source of the inflation)."
    )
    rows.append({"cell": SWE_BENCH, "group": SWE_GROUP, "dup_pct": pct, "n": n,
                 "llm_prompt_dup_pct": p_dup, "llm_response_dup_pct": r_dup, "llm_n": llm_n,
                 "llm_prompt_dup_pct_task_group": "", "llm_prompt_dup_pct_within_trial": "",
                 # empty-cell sweep: tool-dup/llm-dup both come from the same swe_by_key
                 # (m1._load_swe_events_by_key()) source -- stating there is no gap here.
                 "llm_note": "same run as dup_pct/n (tool-dup and llm-dup both computed from "
                             "the same 15-instance swe_by_key pool -- no separate re-run)",
                 "dup_pct_success_only": succ_pct, "n_success_only": succ_n,
                 "dup_success_only_note": swe_succ_note,
                 "source": "swe_track/swe_lite_smoke_20260715_235151/trace.events.jsonl (main "
                           "run, 14 instances) + swe_track/swe_lite_smoke_20260716_004806/"
                           "trace.events.jsonl (xarray rerun, 1 instance) -- same merged trace "
                           "as M1, no separate re-run (unlike AgentFlow's llm_* columns)"})
    group_defs.append((SWE_GROUP_AXIS_LABEL, 1))

    # -- AB-MCTS / AFlow groups (new, E10 extension) -- see the module-top comment
    # "AB-MCTS/AFlow groups" + _abmcts_llm_dup_rows()/_aflow_llm_dup_rows()'s docstrings.
    # Only LLM prompt dup is filled (tool-output dup is unmeasurable for both systems), and
    # AFlow keeps an n/a row even for a bench that has not completed yet (automatically
    # updated on a future rebuild once the rerun queue fills it in).
    abmcts_rows = _abmcts_llm_dup_rows()
    rows += abmcts_rows
    if abmcts_rows:
        group_defs.append((ABMCTS_GROUP, len(abmcts_rows)))

    aflow_rows = _aflow_llm_dup_rows()
    rows += aflow_rows
    if aflow_rows:
        group_defs.append((AFLOW_GROUP, len(aflow_rows)))

    # empty-cell sweep ("fill every blank cell by whatever means, never leave it empty"):
    # llm_note was already filled in directly above (a case where a value exists but has a
    # caveat -- an explanatory sentence, not "n/a"). Any "" still remaining here is a case
    # where that group/column combination is genuinely unmeasurable --
    # llm_prompt_dup_pct_task_group/within_trial (only tau has this grain; no other group
    # has this concept at all), dup_pct_success_only/n_success_only/dup_success_only_note
    # (tau/AgentFlow/AB-MCTS/AFlow -- their raw sources have no output_preview/output_chars
    # field at all, which _dup_pct_agentbench_success_only() needs), llm_response_dup_pct
    # (tau was only asked for prompt duplication; AB-MCTS/AFlow's proxy_log.jsonl has no
    # response content/digest field at all -- key_sha256 is the request-side key, and
    # response_bytes is just a byte count, not a digest, confirmed directly). These are not
    # left as an empty string, they are filled with the explicit marker "n/a" (values are
    # never changed -- only "" is replaced with "n/a").
    for r in rows:
        for k, v in r.items():
            if v == "":
                r[k] = "n/a"

    # Display-casing: a display-cased copy of only "cell" is written to the CSV -- rows
    # itself stays raw (the idempotence principle, see figstyle.display_rows()'s docstring),
    # so it has no effect on the plotting below's BENCH_COLOR.get(r["cell"], ...) lookup.
    # **Join caution**: a cross-file reader of this CSV joins row["cell"]==the raw workload
    # (this is the only file-level consumer of m2_duplicate_content.csv) -- that script also
    # normalizes back through RAW_FROM_DISPLAY the same way (see that file).
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUT_DIR, "m2_duplicate_content", display_rows(rows, "cell"))

    # Two series: repeated tool outputs (existing, T3) / repeated LLM requests (new, the T0
    # opportunity size). Both keep the fixed benchmark color (BENCH_COLOR) and are
    # distinguished only by hatch -- so that "the same benchmark is always the same color
    # in every figure" (figstyle.py's own principle, matching M1's x-axis and colors) is not
    # broken between series within this figure either. So the legend is built from gray
    # Patch proxies that do not reference the real bar colors (only hatch presence matters)
    # -- unlike other figures' fixed 2-color legend, since here color=benchmark.
    w = 0.38
    # Residual layout fix (1/2): the mini-SWE group's per-bar tick label ("SWE-bench Lite",
    # rotated 32 degrees) crossed the neighboring LLMCompiler group's label -- same
    # diagnosis, same fix as m1.py (gap 1.0->1.3). Figure height is also increased
    # 2.2->3.0, to make room for the footnote fix below (2/2). Bar x-coordinate order/
    # values/colors are unchanged.
    # Width re-tuned (AB-MCTS/AFlow groups added -- cell count 19->25, +32%): leaving W2
    # as-is would compress every group evenly, including a measured regression where even
    # the first "tau-bench FC"/"AgentFlow (linear)" group labels start touching (not because
    # this change touched those groups, but because adding more groups at the end still
    # shrinks every slot's pixels globally if width is left unchanged -- the same pattern
    # m1.py/e1.py hit when their own new SWE group was added). W2*1.0 -> W2*1.32, scaled to
    # the cell-count increase.
    fig, ax = plt.subplots(figsize=(W2 * 1.32, 3.0))
    x = grouped_axis(ax, group_defs, gap=1.3)
    tool_vals = [r["dup_pct"] for r in rows]
    llm_vals = [r["llm_prompt_dup_pct"] for r in rows]
    colors = [BENCH_COLOR.get(r["cell"], "#333333") for r in rows]

    # A row with dup_pct == "" (the new AB-MCTS/AFlow rows -- tool-output dup itself cannot
    # be measured, see the module-top comment) is not drawn -- this is the first time this
    # series has had a missing row (the existing tau/AgentFlow/AgentBench/mini-SWE groups
    # always had tool_vals), so the same missing-value filter already used for llm_x/llm_y
    # below is newly added for tool_vals too.
    tool_x = [xi - w / 2 for xi, v in zip(x, tool_vals) if isinstance(v, (int, float))]
    tool_y = [v for v in tool_vals if isinstance(v, (int, float))]
    tool_colors = [c for c, v in zip(colors, tool_vals) if isinstance(v, (int, float))]
    ax.bar(tool_x, tool_y, w, color=tool_colors)
    # A row with llm_prompt_dup_pct == "" (tau/AgentFlow originally, + AFlow's not-yet-
    # completed benches) is not drawn -- drawing it as 0 would be a false "0% duplication"
    # signal (same missing-value-filtering principle used elsewhere in this package).
    llm_x = [xi + w / 2 for xi, v in zip(x, llm_vals) if isinstance(v, (int, float))]
    llm_y = [v for v in llm_vals if isinstance(v, (int, float))]
    llm_colors = [c for c, v in zip(colors, llm_vals) if isinstance(v, (int, float))]
    ax.bar(llm_x, llm_y, w, color=llm_colors, hatch="///", edgecolor="white", linewidth=0.3)

    for xi, tv in zip(tool_x, tool_y):
        ax.text(xi, tv + 1.5, f"{tv:.0f}", ha="center", fontsize=6.0)
    for xi, v in zip(llm_x, llm_y):
        ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=6.0)
    for xi, r in zip(x, rows):
        tv, lv = r["dup_pct"], r["llm_prompt_dup_pct"]
        numeric_vals = [v for v in (tv, lv) if isinstance(v, (int, float))]
        if not numeric_vals:
            continue  # both missing (e.g. an AFlow bench not completed yet) -- empty slot, draw nothing
        top = max(numeric_vals)
        if isinstance(tv, (int, float)) and isinstance(lv, (int, float)):
            n_label = f"n={r['n']}/{r['llm_n']}"
        elif isinstance(lv, (int, float)):
            n_label = f"n={r['llm_n']}"
        else:
            n_label = f"n={r['n']}"
        ax.text(xi, top + 8.0, n_label, ha="center", fontsize=4.6, color=OI["gray"])

    # Only swap the tick text for the canonical display name (figstyle.DISPLAY_NAME, single
    # source) -- r["cell"] (the raw id, used for BENCH_COLOR lookups and the CSV column) was
    # already used above and is left untouched. This also fixes a previously-missing tau-
    # prefix for "airline"/"retail" here (tau-airline/tau-retail -- unifying with the same
    # canonical spelling used elsewhere).
    tick_labels = [DISPLAY_NAME.get(r["cell"], r["cell"]) for r in rows]
    # "SWE-bench Lite" (14 characters) line break -- same reason and same fix as m1.py (only
    # this local display list is adjusted; the module docstring itself and the CSV "cell"
    # value stay as-is).
    tick_labels = [t.replace("SWE-bench Lite", "SWE-bench\nLite") for t in tick_labels]
    ax.set_xticks(x, tick_labels, rotation=32, ha="right", fontsize=6.3)
    ax.set_ylabel("Duplicate content\nwithin run (%)")
    ax.set_ylim(0, 114)
    ax.set_title("Tool outputs and LLM requests both repeat inside a run, across compilers "
                 "(x-axis matches M1)", fontsize=8.2)
    legend_handles = [
        Patch(facecolor=OI["gray"], edgecolor="none", label="repeated tool outputs"),
        Patch(facecolor=OI["gray"], edgecolor="white", hatch="///",
              label="repeated LLM requests (identical prompt)"),
    ]
    ax.legend(handles=legend_handles, frameon=False, loc="upper center", fontsize=5.6)
    # Residual layout fix (2/2): this footnote (13 lines) collided with the rotated tick
    # labels and group-label row -- moving y further down from -0.11 (figure height was
    # already increased 2.2->3.0 above, making room for this) removes the overlap. Text
    # content/order is unchanged.
    fig.text(0.01, -0.34,
              "τ has no wall-clock, hence absent from M1. Duplicate content, unlike "
              "tool-time share, needs no timestamps -- so τ (88%/95%, the strongest "
              "evidence of the four groups) is included here instead. τ's repeated-LLM-request "
              "bars are reconstructed from the raw historical chat log (domain-wide (model,prompt) "
              "dedup; cross-checked exactly against an independent audit, see CSV/docstring). "
              "AgentFlow's repeated-LLM-request bars (14B-planner calls only) come from a separate "
              "re-run (agentflow_llm_digest/) from its tool-dup bars (af14/a1 qwen3_14b traces) -- "
              "measured 0% (not omitted): the 14B planner's own prompts never repeat within a run, "
              "though its 7B compute-tool calls (same file) do. CAUTION -- some repeated-tool-output "
              "bars are inflated by non-reuse artifacts, not genuine cacheable duplication (see "
              "dup_pct_success_only in the CSV / math_dup_audit.csv for the corrected breakdown): "
              "llmcompiler_hotpotqa (47%) is substantially the same generic "
              "\"no result\" string across many different queries, and llmcompiler_humaneval's 37.5% "
              "/ llmcompiler_math's 55.0% are mostly a double-logging artifact (each call logged "
              "twice under two input encodings, bare string vs dict-args) -- 0% and 10% genuine "
              "content duplication respectively once the logged pairs are collapsed. mini-SWE "
              f"(SWE-bench Lite) is the most extreme case: {pct:.0f}% raw dup, mostly empty "
              "stdout+stderr (output_chars==0) -- but that's overwhelmingly WITHIN one instance "
              f"repeatedly running silent commands (sed -i/git apply/etc.), not cross-repo "
              f"coincidence (only {swe_empty_cross} of {swe_dup_total} raw dup is genuinely "
              "cross-instance; not double-logging either -- verified 0 artifacts, see "
              f"dup_success_only_note). Excluding the empty-output group, the remaining pool is "
              f"still {swe_nonempty_pct:.0f}% dup (n={swe_nonempty_n}); success-only stays at the "
              "raw value because this m2 filter has no signal for SWE's raw-text bash output (see "
              "docstring). "
              "AB-MCTS and AFlow's repeated-tool-output bars are new this round (v2 campaign's "
              "tool_events.jsonl, baseline/observe arm -- a DIFFERENT arm than their repeated-LLM-"
              "request bars, see docstring): " +
              ", ".join(f"{DISPLAY_NAME.get(r['cell'], r['cell'])} {r['dup_pct']}%"
                        for r in (abmcts_rows + aflow_rows) if isinstance(r["dup_pct"], (int, float))) +
              ". CAVEAT (user-flagged): several of these tools return a small verdict string (e.g. "
              "AFlow's check_solution / AB-MCTS's execute_internal_tests are pass/fail-shaped), so "
              "a high dup_pct there mostly reflects a small output alphabet, not large reusable "
              "payloads -- high dup% does not imply large bytes saved.",
              fontsize=4.8, color=OI["gray"], ha="left", wrap=True)
    save(OUT_DIR, fig, "m2_duplicate_content")
    return rows


if __name__ == "__main__":
    pools = load_pools()
    build(pools["pools_9"], pools["af14"])
