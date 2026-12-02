#!/usr/bin/env python3
"""aflow_patches.py unit tests -- no GPU/server needed.

_try_repair_prompt_source() is verified against fixtures that are,
verbatim, the two shapes actually observed in a real HotpotQA baseline_r1
round 4/5/6/7 prompt.py (multi-line XML-wrapped / single-line XML-wrapped)
-- measured reproduction, not a guess.

patch_write_graph_files()/patch_load_log() import AFlow's real
GraphUtils/DataUtils classes to verify the monkeypatch itself actually
takes, end to end (uses the base python3 instead of AFlow's own venv --
this file itself proves that numpy/pandas/pydantic_core/yaml are already
installed and so AFlow's scripts/optimizer_utils/{graph_utils,data_utils}.py
import as-is).
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

# test_aflow_patches.py -> parents[3] is the repo root. Computed locally
# (not imported from experiments/common/paths.py) because src/ code must
# not import from experiments/.
ROOT = Path(__file__).resolve().parents[3]
THIRD_PARTY = Path(os.environ.get("TWINHASH_THIRD_PARTY", ROOT / "third_party"))
AFLOW_ROOT = Path(os.environ.get("AFLOW_ROOT", str(THIRD_PARTY / "AFlow")))

sys.path.insert(0, str(AFLOW_ROOT))

from integration.aflow import patches as aflow_patches  # noqa: E402

# Measured fixture (verbatim from a real HotpotQA baseline_r1 round_4/prompt.py, round_5/prompt.py)
REAL_MULTILINE_WRAPPED = (
    "<prompt_custom.EXTRACT_SHAKESPEARE_CHARACTER_PROMPT>\n"
    "Identify the specific character in William Shakespeare's tragedy who is slain by the protagonist. "
    "Focus on the character's name and their relationship to the rival house. Provide only the character's "
    "name as the response.\n"
    "</prompt_custom.EXTRACT_SHAKESPEARE_CHARACTER_PROMPT>"
)
REAL_SINGLELINE_WRAPPED = (
    '<prompt_custom.FORMAT_ANSWER>Generate the answer in the format: "The answer is: [answer]".</prompt_custom.FORMAT_ANSWER>'
)
# Measured fixture (verbatim from a real HotpotQA cache_r1/workflows/round_2/prompt.py --
# pattern B: only the assignment's first line commented out with "# ")
REAL_COMMENTED_ASSIGN = (
    '# STRUCTURED_PROMPT = """\n'
    "Generate a step-by-step thought process to solve the problem, then provide the final answer "
    "in the format 'Answer: ...'.\n"
    '"""'
)


def test_repair_matches_real_multiline_observed_failure():
    import ast

    with pytest.raises(SyntaxError):
        ast.parse(REAL_MULTILINE_WRAPPED)  # must actually be broken before repair (regression check)

    repaired = aflow_patches._try_repair_prompt_source(REAL_MULTILINE_WRAPPED)
    assert repaired is not None
    ast.parse(repaired)  # must now be valid Python

    namespace: dict = {}
    exec(repaired, namespace)
    assert "EXTRACT_SHAKESPEARE_CHARACTER_PROMPT" in namespace
    assert "prompt_custom." not in namespace["EXTRACT_SHAKESPEARE_CHARACTER_PROMPT"]
    assert namespace["EXTRACT_SHAKESPEARE_CHARACTER_PROMPT"].startswith("Identify the specific character")


def test_repair_matches_real_singleline_observed_failure_with_embedded_quotes():
    import ast

    with pytest.raises(SyntaxError):
        ast.parse(REAL_SINGLELINE_WRAPPED)

    repaired = aflow_patches._try_repair_prompt_source(REAL_SINGLELINE_WRAPPED)
    assert repaired is not None
    ast.parse(repaired)

    namespace: dict = {}
    exec(repaired, namespace)
    assert namespace["FORMAT_ANSWER"] == 'Generate the answer in the format: "The answer is: [answer]".'


def test_repair_matches_real_commented_assignment_observed_failure():
    """The second malformed shape, measured on cache_r1/round_2,
    cache_r2/round_3, cache_r2/round_4 (4 cases) -- a
    grep -c "unterminated string literal" almost wrongly reported 0
    matches at first (the actual message is "unterminated triple-quoted
    string literal," which that narrower pattern misses -- this test
    catches that regression)."""
    import ast

    with pytest.raises(SyntaxError):
        ast.parse(REAL_COMMENTED_ASSIGN)

    repaired = aflow_patches._try_repair_prompt_source(REAL_COMMENTED_ASSIGN)
    assert repaired is not None
    ast.parse(repaired)

    namespace: dict = {}
    exec(repaired, namespace)
    # The newline right after the opening triple-quote is normally part of
    # the string's own content, so compare after stripping.
    assert namespace["STRUCTURED_PROMPT"].strip().startswith("Generate a step-by-step thought process")
    assert "#" not in namespace["STRUCTURED_PROMPT"].strip().splitlines()[0][:1]


def test_repair_returns_none_for_already_valid_python():
    valid = 'SOLVE_PROMPT = "Let\'s think step by step.\\n"'
    assert aflow_patches._try_repair_prompt_source(valid) is None  # nothing to fix


def test_repair_returns_none_for_unrecognized_garbage():
    garbage = "this is not xml-wrapped and not valid python either <<<"
    assert aflow_patches._try_repair_prompt_source(garbage) is None


def test_patch_write_graph_files_repairs_real_failure_end_to_end(tmp_path):
    """Monkeypatches AFlow's real GraphUtils.write_graph_files and confirms
    end-to-end that, given round 5's real observed case (FORMAT_ANSWER),
    the file gets auto-repaired and saved as valid Python."""
    from scripts.optimizer_utils.graph_utils import GraphUtils

    aflow_patches.patch_write_graph_files()

    gu = GraphUtils(str(tmp_path))
    directory = tmp_path / "workflows" / "round_5"
    directory.mkdir(parents=True)

    response = {
        "graph": "class Workflow:\n    pass",
        "prompt": REAL_SINGLELINE_WRAPPED,
        "modification": "test",
    }
    gu.write_graph_files(str(directory), response, 5, "HotpotQA")

    prompt_source = (directory / "prompt.py").read_text(encoding="utf-8")
    import ast

    ast.parse(prompt_source)  # the monkeypatch must have actually taken and repaired this
    namespace: dict = {}
    exec(prompt_source, namespace)
    assert namespace["FORMAT_ANSWER"] == 'Generate the answer in the format: "The answer is: [answer]".'


def test_patch_write_graph_files_unrepairable_syntax_error_does_not_crash(tmp_path):
    """The path where auto-repair isn't possible (a syntax error that
    doesn't match a known tag-wrapping pattern) -- a test to catch a real
    regression on this path, an UnboundLocalError ('syntax_err', an
    except-as binding, disappearing outside its block)."""
    from scripts.optimizer_utils.graph_utils import GraphUtils

    aflow_patches.patch_write_graph_files()

    gu = GraphUtils(str(tmp_path))
    directory = tmp_path / "workflows" / "round_9"
    directory.mkdir(parents=True)

    unrepairable = "this is <<not>> valid python and not tag-wrapped either"
    response = {"graph": "class Workflow:\n    pass", "prompt": unrepairable, "modification": "test"}
    gu.write_graph_files(str(directory), response, 9, "HotpotQA")  # must finish with no exception

    # must be left untouched (AFlow's original behavior -- this round fails when it's loaded)
    assert (directory / "prompt.py").read_text(encoding="utf-8") == unrepairable


def test_patch_write_graph_files_leaves_valid_prompt_untouched(tmp_path):
    from scripts.optimizer_utils.graph_utils import GraphUtils

    aflow_patches.patch_write_graph_files()

    gu = GraphUtils(str(tmp_path))
    directory = tmp_path / "workflows" / "round_2"
    directory.mkdir(parents=True)

    valid_prompt = 'SOLVE_PROMPT = "solve it.\\n"'
    response = {"graph": "class Workflow:\n    pass", "prompt": valid_prompt, "modification": "test"}
    gu.write_graph_files(str(directory), response, 2, "HotpotQA")

    assert (directory / "prompt.py").read_text(encoding="utf-8") == valid_prompt


def test_patch_load_log_caps_length_matching_math_overflow_shape(tmp_path):
    """Reproduces a scaled-down version of MATH round_1/log.json's measured
    shape (thousands of chars of model_output per entry) and confirms
    load_log() never exceeds max_chars."""
    from scripts.optimizer_utils.data_utils import DataUtils

    aflow_patches.patch_load_log(max_chars=500)  # a small value here, just for a fast check

    root = tmp_path / "HumanEval"
    round_dir = root / "workflows" / "round_1"
    round_dir.mkdir(parents=True)
    huge_entries = [
        {
            "question": "q" * 50,
            "right_answer": "a",
            "model_output": "x" * 6000,  # reproduces the measured MATH round_1 model_output size (5-6 thousand chars)
            "extracted_output": "a",
            "extract_answer_code": "code" * 100,
        }
        for _ in range(13)  # same entry count as measured
    ]
    (round_dir / "log.json").write_text(json.dumps(huge_entries), encoding="utf-8")

    du = DataUtils(str(root))
    text = du.load_log(1)
    assert len(text) <= 500 + len("\n...[truncated by aflow_patches.py: the original was long enough to risk exceeding the server's context]")
    assert "truncated by aflow_patches.py" in text


def test_apply_all_patches_is_idempotent():
    from scripts.optimizer_utils.data_utils import DataUtils
    from scripts.optimizer_utils.graph_utils import GraphUtils

    aflow_patches._APPLIED = False
    aflow_patches.apply_all_patches()
    once_write = GraphUtils.write_graph_files
    once_log = DataUtils.load_log
    aflow_patches.apply_all_patches()  # a second call must do nothing further
    assert GraphUtils.write_graph_files is once_write
    assert DataUtils.load_log is once_log


# ---------------------------------------------------------------------------
# OIT T3 tool-layer hook tests (see aflow_patches.py's "OIT T3 tool-layer
# hooks" section). Pokes the low-level _p_object_call_sync/
# _p_object_call_async directly with a synthetic fn to verify all four
# state transitions (hit/verified/mismatch/served/off), then monkeypatches
# the real Programmer/Test/HumanEvalBenchmark/MATHBenchmark/
# HotpotQABenchmark on top of that to confirm the wiring itself end to end.
#
# Note: the patch_*() functions (like write_graph_files/load_log) monkeypatch
# the real AFlow classes for the whole session, and have their own
# idempotency guard (the _p_object_wrapped marker), so a second call within
# the same session does nothing further -- this is fine because the
# wrapper re-reads the module globals (_P_OBJECT_MODE/_P_OBJECT_BENCH/
# _P_OBJECT_STORE/_P_OBJECT_EVENTS_PATH) at every call (it never captures
# their values at wrap time), so as long as each test resets just those
# globals via _reset_p_object_state(), it runs independently regardless of
# whether it actually re-wraps anything.
# ---------------------------------------------------------------------------

REQUIRED_TOOL_EVENT_FIELDS = {
    "ts", "bench", "tool", "input_digest", "output_digest", "output_bytes",
    "elapsed_s", "mode", "eligible", "hit", "verified", "mismatch", "served",
}


def _reset_p_object_state(tmp_path: Path, mode: str = "observe", bench: str = "TestBench") -> Path:
    aflow_patches._P_OBJECT_MODE = mode
    aflow_patches._P_OBJECT_BENCH = bench
    aflow_patches._P_OBJECT_STORE = {}
    events_path = tmp_path / "tool_events.jsonl"
    aflow_patches._P_OBJECT_EVENTS_PATH = events_path
    return events_path


def _read_events(events_path: Path) -> list[dict]:
    if not events_path.exists():
        return []
    with events_path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_p_object_event_schema_has_all_required_fields(tmp_path):
    events_path = _reset_p_object_state(tmp_path, mode="observe")
    aflow_patches._p_object_call_sync("dummy_tool", "DummyBench", {"x": 1}, lambda: "result")
    events = _read_events(events_path)
    assert len(events) == 1
    assert REQUIRED_TOOL_EVENT_FIELDS.issubset(events[0].keys())
    assert events[0]["bench"] == "DummyBench"
    assert events[0]["tool"] == "dummy_tool"
    assert events[0]["mode"] == "observe"


def test_p_object_call_sync_off_mode_is_pure_passthrough_no_events(tmp_path):
    events_path = _reset_p_object_state(tmp_path, mode="off")
    calls = []

    def fn():
        calls.append(1)
        return "value"

    assert aflow_patches._p_object_call_sync("t", "B", {"a": 1}, fn) == "value"
    assert aflow_patches._p_object_call_sync("t", "B", {"a": 1}, fn) == "value"
    assert len(calls) == 2  # off always runs for real -- no caching involved
    assert not events_path.exists()  # no log is written either
    assert aflow_patches._P_OBJECT_STORE == {}


def test_p_object_call_sync_observe_mode_never_serves_and_verifies_on_repeat(tmp_path):
    events_path = _reset_p_object_state(tmp_path, mode="observe")
    calls = []

    def fn():
        calls.append(1)
        return {"status": "Success", "output": "42"}

    r1 = aflow_patches._p_object_call_sync("Test", "HumanEval", {"solution": "x"}, fn)
    r2 = aflow_patches._p_object_call_sync("Test", "HumanEval", {"solution": "x"}, fn)
    assert r1 == r2 == {"status": "Success", "output": "42"}
    assert len(calls) == 2  # observe always actually re-runs even on a hit (never serves)

    events = _read_events(events_path)
    assert len(events) == 2
    assert events[0]["hit"] is False and events[0]["served"] is False
    assert events[1]["hit"] is True and events[1]["served"] is False
    assert events[1]["verified"] is True and events[1]["mismatch"] is False
    assert events[0]["input_digest"] == events[1]["input_digest"]
    assert events[0]["output_digest"] == events[1]["output_digest"]


def test_p_object_call_sync_observe_mode_detects_mismatch_on_nondeterministic_output(tmp_path):
    """If generated code is nondeterministic (random/time etc.), the same
    input can produce a different output -- observe catching this as a
    mismatch is the key evidence behind the naive-reuse safety verdict
    (l1)."""
    events_path = _reset_p_object_state(tmp_path, mode="observe")
    outputs = iter(["first-run-output", "second-run-output-DIFFERENT"])

    def fn():
        return next(outputs)

    r1 = aflow_patches._p_object_call_sync("Programmer", "HumanEval", {"code": "import random"}, fn)
    r2 = aflow_patches._p_object_call_sync("Programmer", "HumanEval", {"code": "import random"}, fn)
    assert r1 == "first-run-output"
    assert r2 == "second-run-output-DIFFERENT"  # observe never serves from the cache

    events = _read_events(events_path)
    assert events[1]["hit"] is True
    assert events[1]["verified"] is False
    assert events[1]["mismatch"] is True
    assert events[0]["output_digest"] != events[1]["output_digest"]


def test_p_object_call_sync_memoize_mode_serves_on_hit_without_recalling_fn(tmp_path):
    events_path = _reset_p_object_state(tmp_path, mode="memoize")
    calls = []

    def fn():
        calls.append(1)
        return {"status": "Success", "output": str(len(calls))}

    r1 = aflow_patches._p_object_call_sync("Test", "HumanEval", {"solution": "x"}, fn)
    r2 = aflow_patches._p_object_call_sync("Test", "HumanEval", {"solution": "x"}, fn)
    assert len(calls) == 1  # the second call never calls fn() again
    assert r1 == r2 == {"status": "Success", "output": "1"}  # the served value == the first result

    events = _read_events(events_path)
    assert events[0]["served"] is False and events[0]["hit"] is False
    assert events[1]["served"] is True and events[1]["hit"] is True
    # Since it never re-ran, verified/mismatch honestly stay "unknown" (False/False).
    assert events[1]["verified"] is False and events[1]["mismatch"] is False


def test_p_object_call_sync_error_path_does_not_commit_and_reraises(tmp_path):
    events_path = _reset_p_object_state(tmp_path, mode="observe")

    def failing():
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        aflow_patches._p_object_call_sync("Test", "HumanEval", {"solution": "bad"}, failing)

    assert aflow_patches._P_OBJECT_STORE == {}  # a failure is never committed
    events = _read_events(events_path)
    assert len(events) == 1
    assert events[0]["error"] != "" and "boom" in events[0]["error"]


def test_p_object_call_async_memoize_serves_on_hit(tmp_path):
    events_path = _reset_p_object_state(tmp_path, mode="memoize")
    calls = []

    async def fn():
        calls.append(1)
        return ("Success", str(len(calls)))

    async def run_twice():
        r1 = await aflow_patches._p_object_call_async(
            "Programmer", "HumanEval", {"code": "def solve(): return 1"}, fn
        )
        r2 = await aflow_patches._p_object_call_async(
            "Programmer", "HumanEval", {"code": "def solve(): return 1"}, fn
        )
        return r1, r2

    r1, r2 = asyncio.run(run_twice())
    assert len(calls) == 1
    assert r1 == r2 == ("Success", "1")
    events = _read_events(events_path)
    assert events[1]["served"] is True


def test_p_object_patch_functions_are_idempotent(tmp_path):
    from scripts.operators import Test

    _reset_p_object_state(tmp_path, mode="off")
    aflow_patches.patch_test_exec_code()
    once = Test.exec_code
    aflow_patches.patch_test_exec_code()  # a second call must not wrap it again
    assert Test.exec_code is once


def test_patch_p_object_hooks_off_by_default(monkeypatch):
    monkeypatch.delenv("AFLOW_P_OBJECT_MODE", raising=False)
    aflow_patches.patch_p_object_hooks()
    assert aflow_patches._P_OBJECT_MODE == "off"


def test_patch_p_object_hooks_rejects_invalid_mode(monkeypatch):
    monkeypatch.setenv("AFLOW_P_OBJECT_MODE", "bogus")
    with pytest.raises(ValueError, match="AFLOW_P_OBJECT_MODE"):
        aflow_patches.patch_p_object_hooks()


def test_patch_test_exec_code_end_to_end_wiring(tmp_path, monkeypatch):
    """Actually monkeypatches scripts.operators.Test.exec_code and confirms
    the hit/serve wiring. entry_point="add" is one of
    scripts/utils/code.py:extract_test_cases_from_jsonl's hardcoded
    HumanEval cases, so it returns test_cases="" immediately (touching
    neither any data/datasets/*.jsonl file nor the CWD), making exec_code
    deterministically return "no error" -- chosen to verify only the hook
    wiring, in isolation."""
    from scripts.operators import Test

    events_path = _reset_p_object_state(tmp_path, mode="memoize", bench="HumanEval")
    monkeypatch.chdir(tmp_path)  # defensive isolation (this input path doesn't actually touch a file)
    aflow_patches.patch_test_exec_code()

    t = Test(llm=None)
    r1 = t.exec_code("def add(a, b):\n    return a + b\n", "add")
    r2 = t.exec_code("def add(a, b):\n    return a + b\n", "add")
    assert r1 == r2 == "no error"

    events = _read_events(events_path)
    assert len(events) == 2
    assert events[0]["tool"] == "Test" and events[0]["bench"] == "HumanEval"
    assert events[0]["hit"] is False
    assert events[1]["hit"] is True and events[1]["served"] is True


def test_patch_programmer_exec_code_end_to_end_async(tmp_path):
    """Confirms the real monkeypatch of
    scripts.operators.Programmer.exec_code (the one async hook point),
    plus the real code-execution wiring through ProcessPoolExecutor."""
    from scripts.operators import Programmer

    events_path = _reset_p_object_state(tmp_path, mode="memoize", bench="HumanEval")
    aflow_patches.patch_programmer_exec_code()

    programmer = Programmer(llm=None)
    try:
        async def run_twice():
            r1 = await programmer.exec_code("def solve():\n    return 41 + 1\n")
            r2 = await programmer.exec_code("def solve():\n    return 41 + 1\n")
            return r1, r2

        r1, r2 = asyncio.run(run_twice())
        assert r1 == r2 == ("Success", "42")
    finally:
        programmer.process_pool.shutdown(wait=True)

    events = _read_events(events_path)
    assert len(events) == 2
    assert events[0]["tool"] == "Programmer"
    assert events[1]["served"] is True


def test_patch_humaneval_check_solution_end_to_end(tmp_path, monkeypatch):
    from benchmarks.humaneval import HumanEvalBenchmark

    events_path = _reset_p_object_state(tmp_path, mode="observe", bench="HumanEval")
    monkeypatch.chdir(tmp_path)  # on failure check_solution appends to ./error.log -- isolate it
    aflow_patches.patch_humaneval_check_solution()

    bench = HumanEvalBenchmark(name="HumanEval", file_path="", log_path=str(tmp_path))
    solution = "def add(a, b):\n    return a + b\n"
    test = "def check(candidate):\n    assert candidate(1, 2) == 3\n"
    r1 = bench.check_solution(solution, test, "add")
    r2 = bench.check_solution(solution, test, "add")
    assert r1 == r2 == (bench.PASS, "The solution passed all test cases.")

    events = _read_events(events_path)
    assert events[0]["bench"] == "HumanEval" and events[0]["tool"] == "check_solution"
    assert events[1]["hit"] is True and events[1]["verified"] is True


def test_patch_math_calculate_score_end_to_end_verified_on_repeat(tmp_path):
    from benchmarks.math import MATHBenchmark

    events_path = _reset_p_object_state(tmp_path, mode="observe")
    aflow_patches.patch_math_calculate_score()

    bench = MATHBenchmark(name="MATH", file_path="", log_path=str(tmp_path))
    r1 = bench.calculate_score(r"\boxed{4}", r"\boxed{4}")
    r2 = bench.calculate_score(r"\boxed{4}", r"\boxed{4}")
    assert r1 == r2 == (1, "4")

    events = _read_events(events_path)
    assert events[0]["bench"] == "MATH" and events[0]["tool"] == "calculate_score"
    assert events[1]["hit"] is True and events[1]["verified"] is True and events[1]["served"] is False


def test_patch_hotpotqa_calculate_score_end_to_end(tmp_path):
    from benchmarks.hotpotqa import HotpotQABenchmark

    events_path = _reset_p_object_state(tmp_path, mode="memoize", bench="HotpotQA")
    aflow_patches.patch_hotpotqa_calculate_score()

    bench = HotpotQABenchmark(name="HotpotQA", file_path="", log_path=str(tmp_path))
    r1 = bench.calculate_score("Paris", "The answer is Paris")
    r2 = bench.calculate_score("Paris", "The answer is Paris")
    assert r1 == r2

    events = _read_events(events_path)
    assert events[0]["bench"] == "HotpotQA" and events[0]["tool"] == "calculate_score"
    assert events[1]["served"] is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
