#!/usr/bin/env python3
"""Runtime monkeypatches for 2 defects confirmed by log forensics on the
AFlow main run. Not a single line of AFlow's source (third_party/AFlow/
scripts/...) is touched -- applied only by having a campaign launcher
import this module at the top of the run.py copy it makes per arm, which
wraps class methods.

Background (from the main run, rc=0, log forensics):

1) MATH: every round after round 1 has Score=None (both arms, reproduced
   on r1/r2). run.log pinpoints the root cause exactly:
     "Error code: 400 - {'message': \"The input (16484 tokens) is longer than
      the model's context length (8192 tokens).\"}"
   scripts/optimizer_utils/data_utils.py:DataUtils.load_log() pulls up to 3
   entries from the round log and JSON-dumps them as-is into the optimizer
   prompt ({log} in WORKFLOW_INPUT); each entry's "model_output" field is
   the local Qwen3-14B's full raw response (observed: 5,000-6,000
   chars/entry, measured 216KB/13 entries in round_1/log.json), so
   combining 3 of them comfortably exceeds the server's context (8192
   tokens -- a setting of a server we didn't start and can't change here).
   AFlow's original code assumed a GPT-4o-mini-class target model (terse
   responses + a large context), which is apparently why this cap was
   never a problem for it.
   The validate-data truncation (our VALIDATION_N=15) is not the cause --
   the problem isn't "how many problems run," it's "how many characters
   one log entry is," which is a property of the raw model_output text
   log_mismatch() stores, independent of how many validation items there
   are (round_1/log.json itself being 216KB for 13 entries makes this
   clear).
   Patch: truncates load_log()'s returned string to max_chars (default
   3500 -- a conservative estimate that accounts for the rest of the fixed
   overhead (graph/prompt/experience/operator_description etc.) plus
   headroom the response itself needs. Growing the server's context is the
   real fix, but that server is already running and outside our control --
   marked honestly as "not fully conclusive, best-effort").

2) HotpotQA: after baseline_r1 round 3=0.81, rounds 4,5,6,7 are all None
   (2 cases of one error type, 2 of a different type -- unrelated to
   MATH's cause):
     "Error occurred: unterminated string literal (detected at line 2) (prompt.py, line 2)"
     "Error occurred: invalid syntax (prompt.py, line 1)"
   Checked the actual files: round_4/prompt.py, round_6/prompt.py =
   "<prompt_custom.XXX>\n...\n</prompt_custom.XXX>" (a multi-line string
   with no closing quote); round_5/prompt.py, round_7/prompt.py =
   "<prompt_custom.XXX>content</prompt_custom.XXX>" (not a Python
   assignment at all). In other words, the local model copied the
   WORKFLOW_CUSTOM_USE example's own "prompt_custom.XXX_PROMPT" usage text
   verbatim into the <prompt> XML slot, wrapped in yet another tag
   mimicking that text.
   scripts/optimizer_utils/graph_utils.py:GraphUtils.write_graph_files()
   writes response["prompt"] into prompt.py as-is with no validation at
   all, and scripts/formatter.py:XmlFormatter's GraphOptimize has every
   field default="" (never None), which effectively defeats any "required"
   check, so this non-Python content sails through too. SyntaxError then
   fires when that round is loaded (__import__), and
   Optimizer._optimize_graph()'s try/except only catches FormatError, so
   this SyntaxError propagates all the way to Optimizer.optimize()'s
   outer catch-all, and the whole round is treated as None (an
   unrecoverable failure -- retrying reads the same content again, so it
   reproduces 100% of the time).
   Measurement turned up at least two distinct malformed shapes (both have
   a reproduction fixture in the test suite):
     Pattern A, a single "<TAG>content</TAG>" XML wrap (HotpotQA
       baseline_r1 round 4/5/6/7, 4 cases) -- strip the "prompt_custom."
       prefix from TAG and rewrite as `VARNAME = repr(content)`.
     Pattern B, only the assignment's first line is commented out: line 1
       is dead, commented out (#) from "VARNAME = " through the opening
       triple-quote, while the following body and the closing triple-quote
       on the last line are NOT commented and so stay live (HotpotQA
       cache_r1 round_2, cache_r2 round_3/round_4, 4 cases -- almost
       missed by an "unterminated string literal"-style grep at first: the
       exact message is "unterminated triple-quoted string literal," which
       a narrower pattern match didn't catch) -- stripping only line 1's
       "# " prefix (leaving the body untouched) turns it back into a valid
       assignment.
   Patch: validates prompt.py with ast.parse() right after
   write_graph_files(), and on failure tries pattern A then pattern B, in
   that order (the minimal intervention that best preserves the model's
   intent). If neither matches (broken some other way), leaves it alone
   and lets that round fail the way AFlow normally would -- no guessing at
   a repair beyond these two confirmed shapes.

3) (for reference, not patched here) A third, different kind of defect
   observed on HotpotQA: "ScEnsemble.__init__() missing 1 required
   positional argument: 'llm'" (baseline_r2 round 3/5/6, cache_r1 round
   4/5/6 -- 6 cases). This isn't in prompt.py -- it's a code bug in the
   optimizer-generated graph.py itself (e.g.
   `self.sc_ensemble = operator.ScEnsemble()` -- missing self.llm).
   Digging in, some rounds even stack multiple defects (e.g. never
   constructing self.custom in __init__ but using it in __call__, raising
   AttributeError), so a simple pattern substitution like "inject self.llm
   into an empty Operator() call" can't save that round -- fixing
   arbitrary defects in arbitrary generated code in general is well
   outside the scope of this patch (that would mean building a robust
   Python auto-repair tool from scratch). So this one is left alone:
   recorded only as another symptom of the same underlying limitation --
   AFlow never validates the local (weak) model's generated code before
   running it.

Each patch logs success/failure via logger.info (visible directly in
run.log -- needed later, during forensics, to tell "why did this round get
a real score instead of None / why is it still None").
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

DEFAULT_LOG_MAX_CHARS = 3500

_TAG_WRAPPED_RE = re.compile(r"^\s*<([A-Za-z_][A-Za-z0-9_.]*)>(.*)</\1>\s*$", re.DOTALL)

_APPLIED = False


_COMMENTED_ASSIGN_RE = re.compile(r'^#\s*([A-Za-z_][A-Za-z0-9_]*\s*=\s*(?:"""|\'\'\'))\s*$')


def _try_unwrap_xml_tag(raw: str) -> str | None:
    """Pattern A (observed on HotpotQA baseline_r1 round_4/round_6,
    round_5/round_7): the whole thing is wrapped in one
    "<TAG>content</TAG>" -- looks like the model copied the
    WORKFLOW_CUSTOM_USE example's own "prompt_custom.XXX_PROMPT" usage text
    and mimicked it as yet another XML tag."""
    m = _TAG_WRAPPED_RE.match(raw)
    if not m:
        return None
    tag, body = m.group(1), m.group(2)
    varname = tag.split(".")[-1]  # "prompt_custom.X" -> "X" (no prefix needed inside prompt.py)
    if not varname.isidentifier():
        return None
    candidate = f"{varname} = {body.strip()!r}\n"
    try:
        ast.parse(candidate)
    except SyntaxError:
        return None
    return candidate


def _try_uncomment_leading_assignment(raw: str) -> str | None:
    """Pattern B (observed on HotpotQA cache_r1/round_2,
    cache_r2/round_3,round_4 -- 4 cases): line 1 kills the start of the
    assignment by commenting it out, like "# VARNAME = \"\"\"", while the
    body that follows (plain, unindented text) and the closing
    triple-quote on the last line are not commented, producing
    "unterminated triple-quoted string literal". Stripping only line 1's
    "# " prefix (leaving the body untouched) turns it into exactly the
    valid assignment `VARNAME = \"\"\"...\"\"\"` -- all 4 measured cases
    reproduce this shape 100%."""
    lines = raw.split("\n")
    if len(lines) < 2:
        return None
    m = _COMMENTED_ASSIGN_RE.match(lines[0])
    if not m:
        return None
    candidate = m.group(1) + "\n" + "\n".join(lines[1:])
    try:
        ast.parse(candidate)
    except SyntaxError:
        return None
    return candidate


def _try_repair_prompt_source(raw: str) -> str | None:
    """Tries the two observed malformed shapes in order (pattern A: a
    single XML wrap, pattern B: only the assignment's first line commented
    out) to repair into valid Python. Returns None if neither matches, or
    the repair result is still a syntax error (in that case, leave it
    alone and let AFlow's original failure behavior stand)."""
    for attempt in (_try_unwrap_xml_tag, _try_uncomment_leading_assignment):
        repaired = attempt(raw)
        if repaired is not None:
            return repaired
    return None


def patch_write_graph_files() -> None:
    """Validates prompt.py's syntax right after
    GraphUtils.write_graph_files, and repairs it if it matches one of the
    observed malformed shapes. A patch to stop HotpotQA baseline_r1 round
    4/5/6/7 from being wiped out entirely."""
    from scripts.logs import logger
    from scripts.optimizer_utils.graph_utils import GraphUtils

    original = GraphUtils.write_graph_files

    def patched(self, directory: str, response: dict, round_number: int, dataset: str):
        original(self, directory, response, round_number, dataset)

        prompt_path = os.path.join(directory, "prompt.py")
        try:
            with open(prompt_path, "r", encoding="utf-8") as f:
                source = f.read()
        except OSError as e:
            logger.info(f"[aflow_patches] round {round_number}: could not read prompt.py ({e}) -- skipping")
            return

        try:
            ast.parse(source)
            return  # already valid Python -- leave it alone
        except SyntaxError as syntax_err:
            # An except-as binding disappears automatically once the block
            # exits (standard Python 3 behavior -- confirmed by
            # measurement: this surfaces as UnboundLocalError, caught as a
            # regression in the test suite), so pull the message out as a
            # plain string while still inside the block.
            syntax_err_msg = str(syntax_err)

        repaired = _try_repair_prompt_source(source)
        if repaired is not None:
            with open(prompt_path, "w", encoding="utf-8") as f:
                f.write(repaired)
            logger.info(
                f"[aflow_patches] round {round_number}: auto-repaired a prompt.py syntax error "
                f"({len(source)} chars XML-wrapped -> {len(repaired)} chars assignment). "
                f"Original SyntaxError: {syntax_err_msg}"
            )
        else:
            logger.info(
                f"[aflow_patches] round {round_number}: prompt.py has a syntax error that "
                f"doesn't match a known pattern -- auto-repair failed, this round fails "
                f"(None) the way AFlow normally would. SyntaxError: {syntax_err_msg}"
            )

    GraphUtils.write_graph_files = patched


def patch_load_log(max_chars: int = DEFAULT_LOG_MAX_CHARS) -> None:
    """Truncates the string DataUtils.load_log() returns to max_chars. A
    patch to stop MATH's "input longer than model's context length (8192)"
    400 error (which wipes out every round from round 2 on) -- the root
    cause is that round_N/log.json's model_output is the local model's
    raw, unedited text, which grows to 5-6 thousand characters per entry,
    so this truncates right before it gets embedded into the optimizer
    prompt (the log.json file itself is never touched -- our own raw
    material for later analysis stays intact).
    max_chars=3500 is a conservative estimate accounting for the measured
    log size (216KB/13 entries, 5-6 thousand chars of model_output per
    entry) plus the rest of the fixed overhead (graph/prompt/experience/
    operator_description etc.) plus the fact that, with no max_tokens set,
    the response itself needs context headroom too -- growing the
    server's context (8192, a setting we didn't start and can't touch) is
    the real fix, and whether this value is fully sufficient in every case
    can't be guaranteed without a GPU (stated honestly)."""
    from scripts.logs import logger
    from scripts.optimizer_utils.data_utils import DataUtils

    original = DataUtils.load_log

    def patched(self, cur_round: int, path=None, mode: str = "Graph") -> str:
        text = original(self, cur_round, path, mode)
        if len(text) > max_chars:
            logger.info(
                f"[aflow_patches] round {cur_round}: truncated load_log from {len(text)} to "
                f"{max_chars} chars (avoids a 400 error from the optimizer prompt exceeding "
                f"the server's context window)"
            )
            return text[:max_chars] + "\n...[truncated by aflow_patches.py: the original was long enough to risk exceeding the server's context]"
        return text

    DataUtils.load_log = patched


# ============================================================================
# OIT T3 tool-layer hooks (added for TwinHash's AFlow T3 extension).
#
# env AFLOW_P_OBJECT_MODE={off,observe,memoize} (default off). Wraps 5
# deterministic execution points:
#   - scripts.operators.Programmer.exec_code(code, timeout)                [async]
#   - scripts.operators.Test.exec_code(solution, entry_point)              [sync]
#   - benchmarks.humaneval.HumanEvalBenchmark.check_solution(solution, test, entry_point)  [sync]
#   - benchmarks.math.MATHBenchmark.calculate_score(expected_output, prediction)           [sync]
#   - benchmarks.hotpotqa.HotpotQABenchmark.calculate_score(ground_truth, prediction)      [sync]
#
# Investigation summary: the first 2 are code-execution operators, the
# other 3 are benchmark scorers. All of them are called inside a "single OS
# thread" that runs up to max_concurrent_tasks (default 50,
# benchmarks/benchmark.py:BaseBenchmark.evaluate_all_problems's
# asyncio.Semaphore + tqdm_asyncio.gather) validation problems concurrently
# over an asyncio event loop. Real OS-level parallelism only happens when
# Programmer.exec_code hands code to a child process via
# ProcessPoolExecutor(max_workers=1) (the child process only runs
# run_code() -- it never goes through this hook code again), and
# run_with_timeout inside HumanEvalBenchmark.check_solution does use a real
# threading.Thread, but that child thread only runs the candidate function
# and doesn't go through the hook code either (confirmed by grepping every
# use of asyncio.gather/create_task/ThreadPoolExecutor/ProcessPoolExecutor/
# threading.Thread across scripts/*.py and benchmarks/*.py -- nothing
# beyond what's listed above). There is also no nested call stack among the
# 5 points themselves (each __call__'s own retry loop is entirely
# sequential await too). So the only way two calls are genuinely
# "concurrent" is when different asyncio tasks (different validation
# problems, or one of Test's retries) happen to overlap on the same input.
#
# Why this doesn't just import runtime.py (oit/) as-is: that module imports
# torch at its very top and loads
# tools.run_sw_exact_runtime_extension_bench.load_extension() (a native
# C++ extension). AFlow's .venv (checked its requirements.txt) has no torch
# at all, and nothing in this task calls for installing torch/the native
# extension into the AFlow venv either -- rather than pulling a heavy
# cross-venv dependency, the exact same digest scheme that module uses
# (BLAKE2b, canonicalized arguments -- the same idea as AgentBench
# trace_utils.stable_serialize/semantic_tool_input) and the same
# eligible/hit/served semantics are reimplemented here using only the
# standard library (hashlib/json/threading). This is "the same design
# ported," not "the same module wrapped" -- flagged here as a deliberate
# deviation.
#
# No allowlist: PObjectRuntime.lookup()'s SAFE_TOOLS gating (a hardcoded
# per-task allowed-tool-name list) is not ported. Here, the 5 points
# themselves already act as the allowlist (they are, by construction,
# "only the points reviewed and judged safe enough to hook"), so any call
# that reaches a hook is eligible=True (barring the defensive exception
# case where computing the digital fingerprint itself fails).
# Nondeterministic generated code (using random/time etc.) is not blocked
# either -- instead, observe mode actually re-runs it on every hit and
# compares the fresh output_digest against the previous record, recording
# verified/mismatch honestly. That comparison is both the safety evidence
# for naive reuse (l1) and the reason observe, since it never serves, can
# never emit a wrong answer.
#
# No single-flight (pending-wait): p_object_runtime.PObjectRuntime.wait()'s
# threading.Event.wait() has a known precedent of working around a convoy
# deadlock (every follower blocking on the leader, all stuck together) in
# AgentBench LATS's "fixed-size OS thread pool" via
# P_OBJECT_NO_SINGLEFLIGHT (see that file's own wait() docstring for the
# math/WolframAlpha incident this fixed). AFlow is a worse case: concurrency
# here isn't a thread pool but "an asyncio event loop on a single OS
# thread," so one blocking wait() would freeze not just one caller but the
# entire event loop (= every one of that moment's up-to-50 concurrent
# validation problems) -- a much wider blast radius. So this hook simply
# never implements pending-wait at all (equivalent to always running with
# P_OBJECT_NO_SINGLEFLIGHT=1): if the same input arrives twice at once,
# both just run for real -- there may be some duplicated work, but never a
# deadlock, and never a wrong answer served (each one executes fn() and
# serves its own result).
# ============================================================================

_VALID_P_OBJECT_MODES = {"off", "observe", "memoize"}

_P_OBJECT_LOCK = threading.Lock()
_P_OBJECT_STORE: dict[str, tuple[object, str, int]] = {}  # input_digest -> (output, output_digest, output_bytes)
_P_OBJECT_MODE = "off"
_P_OBJECT_BENCH = "unknown"
_P_OBJECT_EVENTS_PATH: Path | None = None


def _p_object_canonical_json(value: object) -> str:
    """Self-contained canonical serialization. Reimplements the same idea
    as AgentBench trace_utils.stable_serialize (JSON with sorted keys,
    falling back to repr() for anything unserializable) using only the
    standard library -- see the module banner above for why this avoids a
    cross-venv import."""
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False, default=repr)
    except (TypeError, ValueError):
        return repr(value)


def _p_object_digest(value: object) -> tuple[str, int]:
    text = _p_object_canonical_json(value)
    raw = text.encode("utf-8", errors="replace")
    return hashlib.blake2b(raw, digest_size=16).hexdigest(), len(raw)


def _infer_bench_from_argv() -> str:
    """run.py is invoked with `--dataset <Bench>` (run.py:parse_args). A
    Programmer/Test operator instance has no idea which dataset it's
    running under (Operator has no dataset field), so this reads it once
    from sys.argv, relying on a campaign launcher's own invariant of
    running exactly one benchmark per process. (The
    benchmarks.*.calculate_score/check_solution hooks have self.name
    available, so they use that value directly instead of this function --
    more accurate.)"""
    argv = sys.argv
    for i, tok in enumerate(argv):
        if tok == "--dataset" and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith("--dataset="):
            return tok.split("=", 1)[1]
    return "unknown"


def _p_object_log_event(**fields: object) -> None:
    path = _P_OBJECT_EVENTS_PATH
    if path is None:
        return
    record = {"ts": time.time(), "mode": _P_OBJECT_MODE, **fields}
    line = json.dumps(record, ensure_ascii=False, default=str)
    with _P_OBJECT_LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def _p_object_call_sync(tool: str, bench: str, input_obj: object, fn):
    """Shared body for the T3 hook's 3 synchronous call sites
    (Test.exec_code, HumanEvalBenchmark.check_solution,
    {MATH,HotpotQA}Benchmark.calculate_score). A pure passthrough when off.
    Otherwise: memoize+hit -> served without calling fn() at all
    (served=True). Everything else (every miss, or every call under
    observe) always actually runs fn(), and if there was a prior record
    (hit), compares that output against it to mark verified/mismatch. If
    fn() raises, nothing is committed and the exception is re-raised as-is
    (so AFlow's own retry loop still runs normally)."""
    if _P_OBJECT_MODE == "off":
        return fn()
    start = time.perf_counter()
    try:
        input_digest, _ = _p_object_digest(input_obj)
    except Exception as exc:  # pragma: no cover - the repr() fallback makes this effectively unreachable; defensive only
        result = fn()
        _p_object_log_event(
            bench=bench, tool=tool, input_digest="", output_digest="", output_bytes=0,
            elapsed_s=time.perf_counter() - start, eligible=False, hit=False,
            verified=False, mismatch=False, served=False,
            error=f"digest_failed:{type(exc).__name__}:{exc}",
        )
        return result

    with _P_OBJECT_LOCK:
        prior = _P_OBJECT_STORE.get(input_digest)

    if prior is not None and _P_OBJECT_MODE == "memoize":
        output, output_digest, output_bytes = prior
        _p_object_log_event(
            bench=bench, tool=tool, input_digest=input_digest, output_digest=output_digest,
            output_bytes=output_bytes, elapsed_s=time.perf_counter() - start, eligible=True,
            hit=True, verified=False, mismatch=False, served=True, error="",
        )
        return output

    try:
        result = fn()
    except Exception as exc:
        _p_object_log_event(
            bench=bench, tool=tool, input_digest=input_digest, output_digest="", output_bytes=0,
            elapsed_s=time.perf_counter() - start, eligible=True, hit=prior is not None,
            verified=False, mismatch=False, served=False, error=f"{type(exc).__name__}: {exc}",
        )
        raise

    output_digest, output_bytes = _p_object_digest(result)
    hit = prior is not None
    verified = hit and output_digest == prior[1]
    mismatch = hit and not verified
    with _P_OBJECT_LOCK:
        _P_OBJECT_STORE[input_digest] = (result, output_digest, output_bytes)
    _p_object_log_event(
        bench=bench, tool=tool, input_digest=input_digest, output_digest=output_digest,
        output_bytes=output_bytes, elapsed_s=time.perf_counter() - start, eligible=True,
        hit=hit, verified=verified, mismatch=mismatch, served=False, error="",
    )
    return result


async def _p_object_call_async(tool: str, bench: str, input_obj: object, fn):
    """Same logic as _p_object_call_sync, dedicated to Programmer.exec_code
    (the one async hook point) -- kept separate because fn() is a coroutine
    factory that needs an await."""
    if _P_OBJECT_MODE == "off":
        return await fn()
    start = time.perf_counter()
    try:
        input_digest, _ = _p_object_digest(input_obj)
    except Exception as exc:  # pragma: no cover - the repr() fallback makes this effectively unreachable; defensive only
        result = await fn()
        _p_object_log_event(
            bench=bench, tool=tool, input_digest="", output_digest="", output_bytes=0,
            elapsed_s=time.perf_counter() - start, eligible=False, hit=False,
            verified=False, mismatch=False, served=False,
            error=f"digest_failed:{type(exc).__name__}:{exc}",
        )
        return result

    with _P_OBJECT_LOCK:
        prior = _P_OBJECT_STORE.get(input_digest)

    if prior is not None and _P_OBJECT_MODE == "memoize":
        output, output_digest, output_bytes = prior
        _p_object_log_event(
            bench=bench, tool=tool, input_digest=input_digest, output_digest=output_digest,
            output_bytes=output_bytes, elapsed_s=time.perf_counter() - start, eligible=True,
            hit=True, verified=False, mismatch=False, served=True, error="",
        )
        return output

    try:
        result = await fn()
    except Exception as exc:
        _p_object_log_event(
            bench=bench, tool=tool, input_digest=input_digest, output_digest="", output_bytes=0,
            elapsed_s=time.perf_counter() - start, eligible=True, hit=prior is not None,
            verified=False, mismatch=False, served=False, error=f"{type(exc).__name__}: {exc}",
        )
        raise

    output_digest, output_bytes = _p_object_digest(result)
    hit = prior is not None
    verified = hit and output_digest == prior[1]
    mismatch = hit and not verified
    with _P_OBJECT_LOCK:
        _P_OBJECT_STORE[input_digest] = (result, output_digest, output_bytes)
    _p_object_log_event(
        bench=bench, tool=tool, input_digest=input_digest, output_digest=output_digest,
        output_bytes=output_bytes, elapsed_s=time.perf_counter() - start, eligible=True,
        hit=hit, verified=verified, mismatch=mismatch, served=False, error="",
    )
    return result


def patch_programmer_exec_code() -> None:
    from scripts.logs import logger
    from scripts.operators import Programmer

    if getattr(Programmer.exec_code, "_p_object_wrapped", False):
        return
    original = Programmer.exec_code

    async def patched(self, code, timeout=30):
        return await _p_object_call_async(
            "Programmer", _P_OBJECT_BENCH, {"code": code, "timeout": timeout},
            lambda: original(self, code, timeout=timeout),
        )

    patched._p_object_wrapped = True
    Programmer.exec_code = patched
    logger.info("[aflow_patches] p_object hook installed: Programmer.exec_code")


def patch_test_exec_code() -> None:
    from scripts.logs import logger
    from scripts.operators import Test

    if getattr(Test.exec_code, "_p_object_wrapped", False):
        return
    original = Test.exec_code

    def patched(self, solution, entry_point):
        return _p_object_call_sync(
            "Test", _P_OBJECT_BENCH, {"solution": solution, "entry_point": entry_point},
            lambda: original(self, solution, entry_point),
        )

    patched._p_object_wrapped = True
    Test.exec_code = patched
    logger.info("[aflow_patches] p_object hook installed: Test.exec_code")


def patch_humaneval_check_solution() -> None:
    from scripts.logs import logger
    from benchmarks.humaneval import HumanEvalBenchmark

    if getattr(HumanEvalBenchmark.check_solution, "_p_object_wrapped", False):
        return
    original = HumanEvalBenchmark.check_solution

    def patched(self, solution, test, entry_point):
        return _p_object_call_sync(
            "check_solution", self.name, {"solution": solution, "test": test, "entry_point": entry_point},
            lambda: original(self, solution, test, entry_point),
        )

    patched._p_object_wrapped = True
    HumanEvalBenchmark.check_solution = patched
    logger.info("[aflow_patches] p_object hook installed: HumanEvalBenchmark.check_solution")


def patch_math_calculate_score() -> None:
    from scripts.logs import logger
    from benchmarks.math import MATHBenchmark

    if getattr(MATHBenchmark.calculate_score, "_p_object_wrapped", False):
        return
    original = MATHBenchmark.calculate_score

    def patched(self, expected_output, prediction):
        return _p_object_call_sync(
            "calculate_score", self.name, {"expected_output": expected_output, "prediction": prediction},
            lambda: original(self, expected_output, prediction),
        )

    patched._p_object_wrapped = True
    MATHBenchmark.calculate_score = patched
    logger.info("[aflow_patches] p_object hook installed: MATHBenchmark.calculate_score")


def patch_hotpotqa_calculate_score() -> None:
    from scripts.logs import logger
    from benchmarks.hotpotqa import HotpotQABenchmark

    if getattr(HotpotQABenchmark.calculate_score, "_p_object_wrapped", False):
        return
    original = HotpotQABenchmark.calculate_score

    def patched(self, ground_truth, prediction):
        return _p_object_call_sync(
            "calculate_score", self.name, {"ground_truth": ground_truth, "prediction": prediction},
            lambda: original(self, ground_truth, prediction),
        )

    patched._p_object_wrapped = True
    HotpotQABenchmark.calculate_score = patched
    logger.info("[aflow_patches] p_object hook installed: HotpotQABenchmark.calculate_score")


def patch_p_object_hooks() -> None:
    """Installs the T3 tool-layer hooks, gated by
    AFLOW_P_OBJECT_MODE={off,observe,memoize} (default off). When off,
    returns immediately without even importing scripts.operators/
    benchmarks.* -- guarantees 100% identical behavior to an existing
    campaign that never set AFLOW_P_OBJECT_MODE at all."""
    global _P_OBJECT_MODE, _P_OBJECT_BENCH, _P_OBJECT_EVENTS_PATH
    mode = os.environ.get("AFLOW_P_OBJECT_MODE", "off")
    if mode not in _VALID_P_OBJECT_MODES:
        raise ValueError(
            f"unsupported AFLOW_P_OBJECT_MODE: {mode!r} (expected one of {sorted(_VALID_P_OBJECT_MODES)})"
        )
    _P_OBJECT_MODE = mode
    if mode == "off":
        return
    _P_OBJECT_BENCH = os.environ.get("AFLOW_P_OBJECT_BENCH") or _infer_bench_from_argv()
    _P_OBJECT_EVENTS_PATH = Path(os.environ.get("AFLOW_P_OBJECT_EVENTS_PATH", "tool_events.jsonl"))
    patch_programmer_exec_code()
    patch_test_exec_code()
    patch_humaneval_check_solution()
    patch_math_calculate_score()
    patch_hotpotqa_calculate_score()
    from scripts.logs import logger

    logger.info(
        f"[aflow_patches] p_object mode={_P_OBJECT_MODE} bench={_P_OBJECT_BENCH} "
        f"events={_P_OBJECT_EVENTS_PATH}"
    )


def apply_all_patches() -> None:
    global _APPLIED
    if _APPLIED:
        return
    patch_write_graph_files()
    patch_load_log()
    patch_p_object_hooks()
    _APPLIED = True
    print(
        "[aflow_patches] applied: write_graph_files(prompt.py syntax repair) + load_log(length cap) + "
        f"p_object(T3 tool hooks, mode={_P_OBJECT_MODE})",
        flush=True,
    )


if __name__ == "__main__":
    # A self-check that runs with no server at all (see test_aflow_patches.py for the unit tests)
    apply_all_patches()
    print("OK")
