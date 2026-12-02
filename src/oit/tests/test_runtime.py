#!/usr/bin/env python3

from __future__ import annotations

import os
import random
import sys
import threading
import time
import unittest
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from langchain_core.tools import Tool

from oit.runtime import DEFAULT_AUDIT_P, OITRuntime, semantic_tool_input
from oit.trace_utils import stable_serialize
from oit.state_epoch import StateEpochs
from oit.tool_registry import REGISTRY, ToolSpec

# math/simplecalc and math/wolframalpha declare `impl`, so a lookup needs a
# real tool_obj of the exact class they cover -- AgentBench's own
# CalculatorTool/WolframAlphaTool, not a stand-in. Computed the same way
# agentbench_probe.py does (AGENTBENCH_ROOT env override, else THIRD_PARTY/
# AgentBench), reimplemented locally since src/ must not import experiments/.
THIRD_PARTY = Path(os.environ.get("TWINHASH_THIRD_PARTY", Path(__file__).resolve().parents[3] / "third_party"))
AGENTBENCH_ROOT = Path(os.environ.get("AGENTBENCH_ROOT", str(THIRD_PARTY / "AgentBench")))
if str(AGENTBENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENTBENCH_ROOT))

from src.tools.math_tools.math_tools import CalculatorTool, WolframAlphaTool


class FakeDirectory:
    def __init__(self) -> None:
        self.keys: set[tuple[int, int]] = set()

    def process(self, lo, hi, sequence, update, erase):
        key = (int(lo[0]), int(hi[0]))
        hit = key in self.keys
        self.keys.add(key)
        return {"hits": int(hit)}

    def erase(self, lo: int, hi: int) -> bool:
        key = (int(lo), int(hi))
        if key in self.keys:
            self.keys.discard(key)
            return True
        return False

    def size(self) -> int:
        return len(self.keys)


def make_runtime(
    mode: str,
    *,
    shared_capacity: int | None = None,
    audit_p: float = 0.0,
) -> OITRuntime:
    runtime = object.__new__(OITRuntime)
    runtime.mode = mode
    runtime.directory = FakeDirectory()
    runtime.outputs = {}
    runtime.pending = {}
    runtime.sequence = 0
    runtime._lock = threading.Lock()
    runtime.epochs = StateEpochs()
    runtime.shared_capacity = shared_capacity
    runtime._shared_lru = OrderedDict()
    runtime._task_keys = defaultdict(dict)
    runtime._ended_tasks = set()
    runtime.audit_p = audit_p
    runtime._audit_counts = {}
    runtime._excluded = set()
    runtime._audit_executor = (
        ThreadPoolExecutor(max_workers=2, thread_name_prefix="test_p_object_audit")
        if audit_p > 0.0
        else None
    )
    return runtime


class _RegistryOverrideMixin:
    """Temporarily add/replace tool_registry.REGISTRY entries for a test, and
    always restore the original dict contents afterward."""

    def override_registry(self, entries: dict[tuple[str, str], ToolSpec]) -> None:
        self._saved_registry = dict(REGISTRY)
        REGISTRY.update(entries)

    def restore_registry(self) -> None:
        REGISTRY.clear()
        REGISTRY.update(self._saved_registry)


class SemanticToolInputTest(unittest.TestCase):
    def test_runtime_callbacks_do_not_change_key(self) -> None:
        first = semantic_tool_input(
            ("Scott Derrickson",),
            {"callbacks": object(), "config": {"metadata": {"run": 1}}},
        )
        second = semantic_tool_input(
            ("Scott Derrickson",),
            {"callbacks": object(), "config": {"metadata": {"run": 2}}},
        )
        self.assertEqual(stable_serialize(first), stable_serialize(second))
        self.assertEqual(first, "Scott Derrickson")

    def test_langchain_run_identifiers_do_not_change_key(self) -> None:
        first = semantic_tool_input(
            ("same expression",),
            {"run_id": "run-a", "run_name": "tool-a", "tool_call_id": "call-a"},
        )
        second = semantic_tool_input(
            ("same expression",),
            {"run_id": "run-b", "run_name": "tool-b", "tool_call_id": "call-b"},
        )
        self.assertEqual(first, second)
        self.assertEqual(first, "same expression")

    def test_semantic_keyword_argument_is_retained(self) -> None:
        value = semantic_tool_input((), {"query": "Ed Wood", "callbacks": object()})
        self.assertEqual(value, {"args": [], "kwargs": {"query": "Ed Wood"}})

    def test_multiple_positional_arguments_are_retained(self) -> None:
        value = semantic_tool_input(("A", "B"), {"metadata": {"trace": 1}})
        self.assertEqual(value, {"args": ["A", "B"], "kwargs": {}})


class PObjectPendingTest(unittest.TestCase):
    """docstore_search/wolframalpha are scope="task" in REGISTRY (web/external
    sources are task-scoped, not shared), so every lookup() below needs a
    task_id to be eligible at all -- a single fixed task_id per test is
    enough since none of these test cross-task behavior (that's
    TaskScopeTest/EndTaskTest below)."""

    def test_identical_inflight_call_waits_for_first_output(self) -> None:
        runtime = make_runtime("memoize")
        owner = runtime.lookup("hotpotqa", "docstore_search", "same query", task_id="t1")
        follower = runtime.lookup("hotpotqa", "docstore_search", "same query", task_id="t1")

        self.assertFalse(owner.hit)
        self.assertFalse(owner.pending_match)
        self.assertTrue(follower.pending_match)

        result: list[bool] = []
        waiter = threading.Thread(target=lambda: result.append(runtime.wait(follower)))
        waiter.start()
        runtime.commit(owner, {"answer": "cached"})
        waiter.join(timeout=1.0)

        self.assertFalse(waiter.is_alive())
        self.assertEqual(result, [True])
        self.assertTrue(follower.reused)
        self.assertEqual(follower.output, {"answer": "cached"})

    def test_aborted_owner_releases_follower_without_reuse(self) -> None:
        runtime = make_runtime("memoize")
        owner = runtime.lookup("hotpotqa", "docstore_search", "same query", task_id="t1")
        follower = runtime.lookup("hotpotqa", "docstore_search", "same query", task_id="t1")

        runtime.abort(owner)
        self.assertFalse(runtime.wait(follower))
        self.assertFalse(follower.reused)

    def test_stuck_owner_does_not_hang_follower_forever(self) -> None:
        """Regression test: even if owner never calls commit() or abort() and
        hangs forever (e.g. a tool call stuck in an external API call with no
        timeout), follower's wait() must not block indefinitely -- it must
        return False after its timeout, so the caller can fall back to
        running it directly (agentbench_probe.py's run/arun wrappers already
        do this: if wait() is False, they run it themselves)."""
        runtime = make_runtime("memoize")
        wolf = WolframAlphaTool(name="WolframAlpha")
        owner = runtime.lookup("math", "wolframalpha", "same query", task_id="t1", tool_obj=wolf)
        follower = runtime.lookup("math", "wolframalpha", "same query", task_id="t1", tool_obj=wolf)
        self.assertTrue(follower.pending_match)

        # Never call commit/abort on owner -- simulates "an external call that never responds."
        start = time.perf_counter()
        result = runtime.wait(follower, timeout=0.2)
        elapsed = time.perf_counter() - start

        self.assertFalse(result)
        self.assertFalse(follower.reused)
        self.assertLess(elapsed, 1.0, "regression if this blocked far longer than the timeout")
        self.assertGreaterEqual(elapsed, 0.2)

    def test_state_epoch_prevents_stale_reuse(self) -> None:
        runtime = make_runtime("memoize")
        first = runtime.lookup(
            "hotpotqa", "docstore_search", "same query", state_epoch="snapshot-a", task_id="t1"
        )
        runtime.commit(first, "result-a")

        same_epoch = runtime.lookup(
            "hotpotqa", "docstore_search", "same query", state_epoch="snapshot-a", task_id="t1"
        )
        changed_epoch = runtime.lookup(
            "hotpotqa", "docstore_search", "same query", state_epoch="snapshot-b", task_id="t1"
        )

        self.assertTrue(same_epoch.hit)
        self.assertEqual(same_epoch.output, "result-a")
        self.assertFalse(changed_epoch.hit)


class VersionAndPureScopeTest(_RegistryOverrideMixin, unittest.TestCase):
    """version in the key (runtime.py): bumping a tool's version must
    invalidate its cached entries without a task_id (scope="pure")."""

    def setUp(self) -> None:
        self.override_registry({("testbench", "pure_tool"): ToolSpec(version="v1", scope="pure")})

    def tearDown(self) -> None:
        self.restore_registry()

    def test_version_change_invalidates_pure_entry(self) -> None:
        runtime = make_runtime("memoize")
        first = runtime.lookup("testbench", "pure_tool", "same input")
        self.assertTrue(first.eligible)
        runtime.commit(first, "out-v1")

        same_version = runtime.lookup("testbench", "pure_tool", "same input")
        self.assertTrue(same_version.hit)

        REGISTRY[("testbench", "pure_tool")] = ToolSpec(version="v2", scope="pure")
        bumped = runtime.lookup("testbench", "pure_tool", "same input")
        self.assertFalse(bumped.hit)


class TaskScopeTest(unittest.TestCase):
    """Task-scoped tools (docstore_search) are reused only within the task
    instance that fetched them."""

    def test_missing_task_id_is_not_eligible(self) -> None:
        runtime = make_runtime("memoize")
        lookup = runtime.lookup("hotpotqa", "docstore_search", "q")
        self.assertFalse(lookup.eligible)

    def test_same_task_hits_other_task_misses(self) -> None:
        runtime = make_runtime("memoize")
        first = runtime.lookup("hotpotqa", "docstore_search", "q", task_id="task-a")
        runtime.commit(first, "result-a")

        same_task = runtime.lookup("hotpotqa", "docstore_search", "q", task_id="task-a")
        other_task = runtime.lookup("hotpotqa", "docstore_search", "q", task_id="task-b")
        self.assertTrue(same_task.hit)
        self.assertFalse(other_task.hit)


class EndTaskTest(unittest.TestCase):
    def test_end_task_erases_only_that_tasks_keys(self) -> None:
        runtime = make_runtime("memoize")
        a = runtime.lookup("hotpotqa", "docstore_search", "qa", task_id="task-a")
        runtime.commit(a, "result-a")
        b = runtime.lookup("hotpotqa", "docstore_search", "qb", task_id="task-b")
        runtime.commit(b, "result-b")
        size_before = runtime.directory.size()

        runtime.end_task("task-a")
        self.assertEqual(runtime.directory.size(), size_before - 1)

        after_a = runtime.lookup("hotpotqa", "docstore_search", "qa", task_id="task-a")
        self.assertFalse(after_a.hit)
        still_b = runtime.lookup("hotpotqa", "docstore_search", "qb", task_id="task-b")
        self.assertTrue(still_b.hit)

    def test_end_task_releases_pending_followers(self) -> None:
        runtime = make_runtime("memoize")
        owner = runtime.lookup("hotpotqa", "docstore_search", "q", task_id="task-a")
        follower = runtime.lookup("hotpotqa", "docstore_search", "q", task_id="task-a")
        self.assertTrue(follower.pending_match)

        runtime.end_task("task-a")  # owner never commits/aborts -- task just ends
        self.assertFalse(runtime.wait(follower))
        self.assertFalse(follower.reused)

    def test_late_commit_after_end_task_does_not_leak(self) -> None:
        """A slow owner whose lookup() predates end_task, but whose commit()
        runs after, must not resurrect an orphan in self.outputs that
        end_task() can never reach again (that task_id won't be
        end_task()'d a second time)."""
        runtime = make_runtime("memoize")
        owner = runtime.lookup("hotpotqa", "docstore_search", "q", task_id="task-a")
        size_after_lookup = runtime.directory.size()

        runtime.end_task("task-a")  # task ends while the owner's tool call is still "running"
        self.assertEqual(runtime.directory.size(), size_after_lookup - 1)

        runtime.commit(owner, "late-result")  # straggler finally finishes
        self.assertNotIn(owner.key, runtime.outputs)
        self.assertEqual(runtime.directory.size(), size_after_lookup - 1)  # no resurrection

        # A brand new lookup under the SAME (now reusable) task_id must still
        # work normally -- end_task only affected the one erased key.
        fresh = runtime.lookup("hotpotqa", "docstore_search", "q", task_id="task-a")
        self.assertFalse(fresh.hit)


class SharedLRUTest(unittest.TestCase):
    """Cross-task (shared) keys can be LRU-bounded."""

    def test_eviction_and_refresh_on_hit(self) -> None:
        runtime = make_runtime("memoize", shared_capacity=2)
        calc = CalculatorTool(name="simplecalc")
        first = runtime.lookup("math", "simplecalc", "1+1", tool_obj=calc)
        runtime.commit(first, "2")
        second = runtime.lookup("math", "simplecalc", "2+2", tool_obj=calc)
        runtime.commit(second, "4")

        # Refresh "1+1" so "2+2" becomes the least recently used of the two.
        refreshed = runtime.lookup("math", "simplecalc", "1+1", tool_obj=calc)
        self.assertTrue(refreshed.hit)

        third = runtime.lookup("math", "simplecalc", "3+3", tool_obj=calc)
        runtime.commit(third, "6")  # over capacity -> evicts "2+2", not "1+1"

        still_first = runtime.lookup("math", "simplecalc", "1+1", tool_obj=calc)
        evicted_second = runtime.lookup("math", "simplecalc", "2+2", tool_obj=calc)
        still_third = runtime.lookup("math", "simplecalc", "3+3", tool_obj=calc)
        self.assertTrue(still_first.hit)
        self.assertFalse(evicted_second.hit)
        self.assertTrue(still_third.hit)

    def test_default_capacity_is_64k_entries(self) -> None:
        import inspect

        default = inspect.signature(OITRuntime.__init__).parameters["shared_capacity"].default
        self.assertEqual(default, 65536)

    def test_unbounded_when_capacity_is_none(self) -> None:
        runtime = make_runtime("memoize")  # shared_capacity=None (opt-out)
        calc = CalculatorTool(name="simplecalc")
        for i in range(5):
            lookup = runtime.lookup("math", "simplecalc", f"{i}+{i}", tool_obj=calc)
            runtime.commit(lookup, str(i * 2))
        self.assertEqual(runtime.directory.size(), 5)
        for i in range(5):
            self.assertTrue(runtime.lookup("math", "simplecalc", f"{i}+{i}", tool_obj=calc).hit)
        # _shared_lru is only maintained when shared_capacity is set --
        # unbounded mode tracks nothing extra at all.
        self.assertEqual(len(runtime._shared_lru), 0)


class ConcurrencyTest(unittest.TestCase):
    """Thread-safety of end_task()/commit() against genuinely concurrent
    callers, not just sequential re-ordering."""

    def test_end_task_unblocks_a_concurrently_waiting_follower(self) -> None:
        runtime = make_runtime("memoize")
        owner = runtime.lookup("hotpotqa", "docstore_search", "q", task_id="task-a")
        follower = runtime.lookup("hotpotqa", "docstore_search", "q", task_id="task-a")
        self.assertTrue(follower.pending_match)

        results: list[bool] = []
        started = threading.Event()

        def wait_follower() -> None:
            started.set()
            results.append(runtime.wait(follower, timeout=5.0))

        waiter = threading.Thread(target=wait_follower)
        waiter.start()
        self.assertTrue(started.wait(timeout=1.0))
        time.sleep(0.05)  # let the follower actually reach event.wait() below

        runtime.end_task("task-a")  # owner never commits/aborts -- task just ends
        waiter.join(timeout=2.0)

        self.assertFalse(waiter.is_alive(), "follower.wait() did not return promptly -- deadlock")
        self.assertEqual(results, [False])
        self.assertFalse(follower.reused)

    def test_concurrent_commits_and_lookups_under_shared_lru_eviction(self) -> None:
        capacity = 4
        runtime = make_runtime("memoize", shared_capacity=capacity)
        calc = CalculatorTool(name="simplecalc")  # shared read-only across workers; only type() is read
        errors: list[BaseException] = []
        keys = [f"{i}+{i}" for i in range(10)]  # more distinct keys than capacity

        def worker() -> None:
            try:
                for _ in range(50):
                    for key in keys:
                        lookup = runtime.lookup("math", "simplecalc", key, tool_obj=calc)
                        if not lookup.hit:
                            runtime.commit(lookup, f"out-{key}")
            except BaseException as exc:  # noqa: BLE001 -- surfaced via errors, not a bare except
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)

        self.assertTrue(all(not t.is_alive() for t in threads), "a worker thread hung")
        self.assertEqual(errors, [])
        # Consistency: the LRU never grew past capacity, and everything it
        # still references has a real, matching output.
        self.assertLessEqual(len(runtime._shared_lru), capacity)
        for key in runtime._shared_lru:
            self.assertIn(key, runtime.outputs)


class StateScopeTest(_RegistryOverrideMixin, unittest.TestCase):
    """Per-resource state epochs via state_epoch.py. No AgentBench tool uses
    scope="state" (see tool_registry.py), but the mechanism OITRuntime wires
    it through must work -- this is what the offline replay harnesses
    (experiments/05_validity_drift/sec6e_validity/*/st_*_replay.py) rely on."""

    def setUp(self) -> None:
        self.override_registry(
            {
                ("testbench", "db_read"): ToolSpec(
                    version="v1",
                    scope="state",
                    reads=lambda row: [f"db:shop/users/{row}"],
                    writes=lambda row: [f"db:shop/users/{row}"],
                ),
                ("testbench", "db_read_undeclared"): ToolSpec(version="v1", scope="state"),
            }
        )

    def tearDown(self) -> None:
        self.restore_registry()

    def test_write_to_same_row_invalidates(self) -> None:
        runtime = make_runtime("memoize")
        lookup = runtime.lookup("testbench", "db_read", "u1")
        runtime.commit(lookup, "row-u1-v1")
        self.assertTrue(runtime.lookup("testbench", "db_read", "u1").hit)

        runtime.record_write("testbench", "db_read", "u1")
        self.assertFalse(runtime.lookup("testbench", "db_read", "u1").hit)

    def test_write_to_unrelated_row_does_not_invalidate(self) -> None:
        runtime = make_runtime("memoize")
        lookup = runtime.lookup("testbench", "db_read", "u1")
        runtime.commit(lookup, "row-u1")

        runtime.record_write("testbench", "db_read", "u2")
        self.assertTrue(runtime.lookup("testbench", "db_read", "u1").hit)

    def test_table_wide_signal_change_invalidates_row(self) -> None:
        runtime = make_runtime("memoize")
        lookup = runtime.lookup("testbench", "db_read", "u1")
        runtime.commit(lookup, "row-u1")

        runtime.signal_change(["db:shop/users"])  # external change signal, table-wide
        self.assertFalse(runtime.lookup("testbench", "db_read", "u1").hit)

    def test_undeclared_scope_falls_back_to_global(self) -> None:
        runtime = make_runtime("memoize")
        lookup = runtime.lookup("testbench", "db_read_undeclared", "anything")
        runtime.commit(lookup, "out")

        runtime.signal_change(["totally:unrelated/scope"])
        self.assertFalse(runtime.lookup("testbench", "db_read_undeclared", "anything").hit)


class AuditTest(_RegistryOverrideMixin, unittest.TestCase):
    """Continuous audits, redesigned: no theta/minimum-10/Wilson bound,
    pure/state only (never task-scoped), one real mismatch excludes the
    exact (benchmark, tool, version) outright, and a race (hidden inputs or
    state epoch moved on since lookup()) discards instead of counting as a
    mismatch. audit_p=1.0 makes every served hit get audited so these tests
    are deterministic; random is also seeded, though with audit_p=1.0 the
    coin flip (random() < 1.0) can never fail since random() never returns
    exactly 1.0."""

    def setUp(self) -> None:
        random.seed(1234)
        self.override_registry(
            {
                ("testbench", "flaky_pure"): ToolSpec(version="v1", scope="pure"),
                ("testbench", "stable_pure"): ToolSpec(version="v1", scope="pure"),
                ("testbench", "task_tool"): ToolSpec(version="v1", scope="task"),
                ("testbench", "state_flaky"): ToolSpec(
                    version="v1",
                    scope="state",
                    reads=lambda row: [f"db:shop/users/{row}"],
                    writes=lambda row: [f"db:shop/users/{row}"],
                ),
                ("testbench", "hidden_pure"): ToolSpec(
                    version="v1", scope="pure", hidden_inputs=lambda tool_obj: tool_obj.get("hidden")
                ),
                ("testbench", "unsafe_pure"): ToolSpec(version="v1", scope="pure", audit_safe=False),
            }
        )

    def tearDown(self) -> None:
        self.restore_registry()

    def test_single_mismatch_excludes_until_version_change(self) -> None:
        runtime = make_runtime("memoize", audit_p=1.0)
        first = runtime.lookup("testbench", "flaky_pure", "input")
        runtime.commit(first, "served-output")

        hit = runtime.lookup("testbench", "flaky_pure", "input")
        self.assertTrue(hit.hit)
        future = runtime.audit(hit, lambda: "different-output")
        self.assertIsNotNone(future)
        future.result(timeout=2.0)  # wait for the audit executor

        stats = runtime.audit_stats()[("testbench", "flaky_pure")]
        self.assertEqual(stats["audits"], 1)
        self.assertEqual(stats["mismatches"], 1)
        self.assertEqual(stats["discarded"], 0)
        self.assertTrue(stats["excluded"])

        # Excluded outright now -- no scope demotion, just ineligible.
        excluded = runtime.lookup("testbench", "flaky_pure", "input")
        self.assertFalse(excluded.eligible)

        # Only a version bump brings it back (REGISTRY itself, not a
        # runtime-only override -- a human decided the tool changed).
        REGISTRY[("testbench", "flaky_pure")] = ToolSpec(version="v2", scope="pure")
        reinstated = runtime.lookup("testbench", "flaky_pure", "input")
        self.assertTrue(reinstated.eligible)
        self.assertFalse(reinstated.hit)

    def test_matching_recompute_never_excludes(self) -> None:
        runtime = make_runtime("memoize", audit_p=1.0)
        first = runtime.lookup("testbench", "stable_pure", "input")
        runtime.commit(first, "same-output")

        for _ in range(5):
            hit = runtime.lookup("testbench", "stable_pure", "input")
            future = runtime.audit(hit, lambda: "same-output")
            self.assertIsNotNone(future)
            future.result(timeout=2.0)

        stats = runtime.audit_stats()[("testbench", "stable_pure")]
        self.assertEqual(stats["audits"], 5)
        self.assertEqual(stats["mismatches"], 0)
        self.assertFalse(stats["excluded"])
        self.assertTrue(runtime.lookup("testbench", "stable_pure", "input").hit)

    def test_audit_is_noop_on_miss_and_when_disabled(self) -> None:
        runtime = make_runtime("memoize", audit_p=1.0)
        miss = runtime.lookup("testbench", "stable_pure", "unseen-input")
        self.assertIsNone(runtime.audit(miss, lambda: "anything"))  # not a served hit

        runtime_off = make_runtime("memoize", audit_p=0.0)
        first = runtime_off.lookup("testbench", "stable_pure", "input")
        runtime_off.commit(first, "out")
        hit = runtime_off.lookup("testbench", "stable_pure", "input")
        self.assertIsNone(runtime_off.audit(hit, lambda: "different"))  # audits off

    def test_task_scoped_tool_is_never_audited(self) -> None:
        runtime = make_runtime("memoize", audit_p=1.0)
        owner = runtime.lookup("testbench", "task_tool", "q", task_id="t1")
        runtime.commit(owner, "out")
        hit = runtime.lookup("testbench", "task_tool", "q", task_id="t1")
        self.assertTrue(hit.hit)
        # Even a guaranteed-mismatching recompute must never be scheduled --
        # task-scoped tools have nothing to audit.
        self.assertIsNone(runtime.audit(hit, lambda: "different-output"))
        self.assertEqual(runtime.audit_stats(), {})

    def test_state_scoped_tool_is_audited(self) -> None:
        runtime = make_runtime("memoize", audit_p=1.0)
        first = runtime.lookup("testbench", "state_flaky", "u1")
        runtime.commit(first, "served-output")
        hit = runtime.lookup("testbench", "state_flaky", "u1")
        self.assertTrue(hit.hit)
        future = runtime.audit(hit, lambda: "different-output")
        self.assertIsNotNone(future)
        future.result(timeout=2.0)

        stats = runtime.audit_stats()[("testbench", "state_flaky")]
        self.assertEqual(stats["mismatches"], 1)
        self.assertTrue(stats["excluded"])

    def test_audit_safe_false_tool_is_never_reexecuted(self) -> None:
        """A tool whose spec declares audit_safe=False (HumanEval's code
        executors, which share one module-globals namespace a background
        exec could corrupt) must never have its recompute scheduled at all
        -- not even a failed/discarded attempt, nothing counted."""
        runtime = make_runtime("memoize", audit_p=1.0)
        first = runtime.lookup("testbench", "unsafe_pure", "input")
        runtime.commit(first, "served-output")
        hit = runtime.lookup("testbench", "unsafe_pure", "input")
        self.assertTrue(hit.hit)

        recompute_calls: list[str] = []

        def recompute() -> str:
            recompute_calls.append("called")
            return "different-output"

        self.assertIsNone(runtime.audit(hit, recompute))
        self.assertEqual(recompute_calls, [])  # never scheduled, let alone run
        self.assertEqual(runtime.audit_stats(), {})  # nothing counted either

    def test_discard_on_hidden_input_change_is_not_a_mismatch(self) -> None:
        """Race: e.g. ExecutorTool.tests_i is reassigned when the next sample
        starts while this audit is still pending -- the serve was valid for
        the tests_i it actually had, so this must not count as (or lead to)
        a mismatch/exclusion."""
        runtime = make_runtime("memoize", audit_p=1.0)
        holder = {"hidden": "h1"}
        first = runtime.lookup("testbench", "hidden_pure", "input", tool_obj=holder)
        runtime.commit(first, "served-output")

        hit = runtime.lookup("testbench", "hidden_pure", "input", tool_obj=holder)
        self.assertTrue(hit.hit)
        holder["hidden"] = "h2"  # race: changes before the background audit runs
        future = runtime.audit(hit, lambda: "different-output")
        self.assertIsNotNone(future)
        future.result(timeout=2.0)

        stats = runtime.audit_stats()[("testbench", "hidden_pure")]
        self.assertEqual(stats["audits"], 0)
        self.assertEqual(stats["mismatches"], 0)
        self.assertEqual(stats["discarded"], 1)
        self.assertFalse(stats["excluded"])
        self.assertTrue(runtime.lookup("testbench", "hidden_pure", "input", tool_obj=holder).eligible)

    def test_discard_on_hidden_input_change_during_recompute_is_not_a_mismatch(self) -> None:
        """The race window is recompute() itself, not just the moment before
        it starts -- e.g. the real sync hooks' recompute
        (`lambda: original_run(self, ...)`) reads tool_obj's hidden state
        (ExecutorTool.tests_i) LIVE, so the next sample can reassign it WHILE
        recompute is running. The pre-recompute check alone (previous test)
        cannot catch this -- it already passed before recompute started --
        so audit() must re-check after recompute too."""
        runtime = make_runtime("memoize", audit_p=1.0)
        holder = {"hidden": "h1"}
        first = runtime.lookup("testbench", "hidden_pure", "input", tool_obj=holder)
        runtime.commit(first, "served-output")
        hit = runtime.lookup("testbench", "hidden_pure", "input", tool_obj=holder)
        self.assertTrue(hit.hit)

        def recompute_mutates_hidden_input_live() -> str:
            # Models recompute() itself reading tool_obj's hidden state live
            # and the next sample reassigning it mid-call -- the pre-check
            # above already passed (it read "h1") before this runs.
            holder["hidden"] = "h2"
            return "different-output"

        future = runtime.audit(hit, recompute_mutates_hidden_input_live)
        self.assertIsNotNone(future)
        future.result(timeout=2.0)

        stats = runtime.audit_stats()[("testbench", "hidden_pure")]
        self.assertEqual(stats["audits"], 0)
        self.assertEqual(stats["mismatches"], 0)
        self.assertEqual(stats["discarded"], 1)
        self.assertFalse(stats["excluded"])
        self.assertTrue(runtime.lookup("testbench", "hidden_pure", "input", tool_obj=holder).eligible)

    def test_discard_on_state_epoch_change_is_not_a_mismatch(self) -> None:
        runtime = make_runtime("memoize", audit_p=1.0)
        first = runtime.lookup("testbench", "state_flaky", "u1")
        runtime.commit(first, "served-output")
        hit = runtime.lookup("testbench", "state_flaky", "u1")
        self.assertTrue(hit.hit)

        runtime.record_write("testbench", "state_flaky", "u1")  # race: write lands first
        future = runtime.audit(hit, lambda: "different-output")
        self.assertIsNotNone(future)
        future.result(timeout=2.0)

        stats = runtime.audit_stats()[("testbench", "state_flaky")]
        self.assertEqual(stats["mismatches"], 0)
        self.assertEqual(stats["discarded"], 1)
        self.assertFalse(stats["excluded"])


@unittest.skipUnless(torch.cuda.is_available(), "the native extension needs CUDA")
class AuditDefaultPTest(unittest.TestCase):
    """Default sampling p = 0.05 (constructor default; env P_OBJECT_AUDIT_P
    overrides; 0 disables). Constructs OITRuntime for real (not
    make_runtime()'s __init__-bypassing helper) since this is exactly what
    the real __init__ signature resolves audit_p to."""

    def setUp(self) -> None:
        self._saved_env = os.environ.pop("P_OBJECT_AUDIT_P", None)

    def tearDown(self) -> None:
        if self._saved_env is not None:
            os.environ["P_OBJECT_AUDIT_P"] = self._saved_env
        else:
            os.environ.pop("P_OBJECT_AUDIT_P", None)

    def test_default_audit_p_constant_is_0_05(self) -> None:
        self.assertEqual(DEFAULT_AUDIT_P, 0.05)

    def test_default_audit_p_from_real_constructor(self) -> None:
        runtime = OITRuntime("observe")
        self.assertEqual(runtime.audit_p, 0.05)
        self.assertIsNotNone(runtime._audit_executor)

    def test_env_var_overrides_default(self) -> None:
        os.environ["P_OBJECT_AUDIT_P"] = "0.2"
        runtime = OITRuntime("observe")
        self.assertEqual(runtime.audit_p, 0.2)

    def test_env_var_zero_disables(self) -> None:
        os.environ["P_OBJECT_AUDIT_P"] = "0"
        runtime = OITRuntime("observe")
        self.assertEqual(runtime.audit_p, 0.0)
        self.assertIsNone(runtime._audit_executor)


class HiddenInputsTest(_RegistryOverrideMixin, unittest.TestCase):
    """execute/execute_internal_tests/evaluate_final_solution read part of
    their real input off their own tool object (the tests code runs
    against), not the call's args -- that part must join the memo key, or
    two calls with the same code but different hidden tests would wrongly
    collide. Exercised directly against the real tool_registry.REGISTRY
    entries (already version "v2"), not a synthetic override."""

    class _StubExecutorTool:
        """Stands in for coding_tools.py's ExecutorTool: tests_i is a plain
        instance attribute, exactly like the real pydantic BaseTool field."""

        def __init__(self, tests_i: str = "") -> None:
            self.tests_i = tests_i

    class _StubExecutor:
        def execute(self, impl: str, tests: list[str], timeout: int = 10) -> str:
            return f"ran against {tests}"

        def evaluate(self, entry_point: str, impl: str, test: str, timeout: int = 10) -> bool:
            return True

    @classmethod
    def _execute_internal_tests_tool(cls, tests: list[str]) -> Tool:
        """The exact construction LATS's src/agents/LATS/humaneval/task.py's
        execute_internal() uses: a real langchain_core.tools.Tool whose func
        is a lambda closing over `tests` -- a free variable in that lambda's
        closure, never an attribute of anything (task.py:170-179)."""
        executor = cls._StubExecutor()
        return Tool(
            name="execute_internal_tests",
            description="d",
            func=lambda impl: executor.execute(impl, list(tests), timeout=10),
        )

    @classmethod
    def _evaluate_final_solution_tool(cls, entry_point: str, test: str) -> Tool:
        """Same fresh-Tool-per-call pattern as above, for task.py's
        evaluate_final() (task.py:186-195): entry_point/test are free
        variables in func's closure, fixed per problem."""
        executor = cls._StubExecutor()
        return Tool(
            name="evaluate_final_solution",
            description="d",
            func=lambda impl: executor.evaluate(entry_point, impl, test, timeout=10),
        )

    def test_execute_different_tests_i_gives_different_keys(self) -> None:
        runtime = make_runtime("memoize")
        tool_a = self._StubExecutorTool(tests_i="assert f() == 1")
        tool_b = self._StubExecutorTool(tests_i="assert f() == 2")
        a = runtime.lookup("humaneval", "execute", "def f(): return 1", tool_obj=tool_a)
        self.assertTrue(a.eligible)
        runtime.commit(a, "out-a")
        b = runtime.lookup("humaneval", "execute", "def f(): return 1", tool_obj=tool_b)
        self.assertFalse(b.hit)

    def test_execute_same_tests_i_hits(self) -> None:
        runtime = make_runtime("memoize")
        tool_a = self._StubExecutorTool(tests_i="assert f() == 1")
        tool_b = self._StubExecutorTool(tests_i="assert f() == 1")
        a = runtime.lookup("humaneval", "execute", "def f(): return 1", tool_obj=tool_a)
        runtime.commit(a, "out-a")
        b = runtime.lookup("humaneval", "execute", "def f(): return 1", tool_obj=tool_b)
        self.assertTrue(b.hit)
        self.assertEqual(b.output, "out-a")

    def test_execute_unreadable_hidden_is_ineligible(self) -> None:
        runtime = make_runtime("memoize")
        missing_attr = object()  # no .tests_i at all
        lookup = runtime.lookup("humaneval", "execute", "def f(): return 1", tool_obj=missing_attr)
        self.assertFalse(lookup.eligible)
        no_tool_obj = runtime.lookup("humaneval", "execute", "def f(): return 1")
        self.assertFalse(no_tool_obj.eligible)

    def test_execute_internal_tests_closure_different_tests_different_keys(self) -> None:
        runtime = make_runtime("memoize")
        tool_a = self._execute_internal_tests_tool(["assert f() == 1"])
        tool_b = self._execute_internal_tests_tool(["assert f() == 2"])
        a = runtime.lookup("humaneval", "execute_internal_tests", "def f(): return 1", tool_obj=tool_a)
        self.assertTrue(a.eligible)
        runtime.commit(a, "out-a")
        b = runtime.lookup("humaneval", "execute_internal_tests", "def f(): return 1", tool_obj=tool_b)
        self.assertFalse(b.hit)

    def test_execute_internal_tests_closure_same_tests_hits(self) -> None:
        runtime = make_runtime("memoize")
        tool_a = self._execute_internal_tests_tool(["assert f() == 1"])
        tool_b = self._execute_internal_tests_tool(["assert f() == 1"])
        a = runtime.lookup("humaneval", "execute_internal_tests", "def f(): return 1", tool_obj=tool_a)
        runtime.commit(a, "out-a")
        b = runtime.lookup("humaneval", "execute_internal_tests", "def f(): return 1", tool_obj=tool_b)
        self.assertTrue(b.hit)

    def test_execute_internal_tests_unreadable_hidden_is_ineligible(self) -> None:
        runtime = make_runtime("memoize")
        not_a_closure = Tool(name="execute_internal_tests", description="d", func=lambda impl: impl)
        lookup = runtime.lookup(
            "humaneval", "execute_internal_tests", "def f(): return 1", tool_obj=not_a_closure
        )
        self.assertFalse(lookup.eligible)

    def test_evaluate_final_solution_closure_hidden_inputs(self) -> None:
        runtime = make_runtime("memoize")
        tool_a = self._evaluate_final_solution_tool("f", "assert f() == 1")
        tool_b = self._evaluate_final_solution_tool("f", "assert f() == 2")
        a = runtime.lookup("humaneval", "evaluate_final_solution", "def f(): return 1", tool_obj=tool_a)
        self.assertTrue(a.eligible)
        runtime.commit(a, "out-a")
        b = runtime.lookup("humaneval", "evaluate_final_solution", "def f(): return 1", tool_obj=tool_b)
        self.assertFalse(b.hit)
        same_entry_point_and_test = self._evaluate_final_solution_tool("f", "assert f() == 1")
        c = runtime.lookup(
            "humaneval", "evaluate_final_solution", "def f(): return 1", tool_obj=same_entry_point_and_test
        )
        self.assertTrue(c.hit)

    def test_version_bump_separates_hidden_input_entries(self) -> None:
        self.assertEqual(REGISTRY[("humaneval", "execute")].version, "v2")
        self.override_registry({("humaneval", "execute"): ToolSpec(version="v1", scope="pure")})
        try:
            runtime = make_runtime("memoize")
            tool = self._StubExecutorTool(tests_i="assert f() == 1")
            # The old v1 spec has no hidden_inputs reader at all -- it must
            # never match a v2 key (built with "hidden" folded in), and a v1
            # entry must never be served back once the tool is v2 again.
            old = runtime.lookup("humaneval", "execute", "code", tool_obj=tool)
            runtime.commit(old, "v1-out")
        finally:
            self.restore_registry()
        reinstated = runtime.lookup("humaneval", "execute", "code", tool_obj=tool)
        self.assertFalse(reinstated.hit)

    def test_real_humaneval_tools_are_not_audit_safe(self) -> None:
        """All three real HumanEval entries must declare audit_safe=False --
        they share one module-globals namespace (py_executor.py's
        exec(code, globals())) a background audit could corrupt; see
        AuditTest.test_audit_safe_false_tool_is_never_reexecuted for the
        mechanism this wires into."""
        for tool_name in ("execute", "execute_internal_tests", "evaluate_final_solution"):
            self.assertFalse(REGISTRY[("humaneval", tool_name)].audit_safe, tool_name)


class ImplIdentityTest(unittest.TestCase):
    """An identity names the implementation, not just the tool name. LATS
    math/search.py's _run_action_with_worker wraps every env step in a fresh
    langchain_core.tools.Tool literally named after the action
    ("simplecalc"/"wolframalpha") and called with the action argument only
    -- the exact same (benchmark, tool, input) the real
    CalculatorTool/WolframAlphaTool (invoked *inside* that same env step)
    use. `impl` restricts math/simplecalc and math/wolframalpha to their
    real classes, so the LATS runner -- a different object entirely, whose
    result also depends on environment state (problem/steps) the key
    doesn't cover -- is ineligible."""

    @staticmethod
    def _lats_math_runner(tool_name: str) -> Tool:
        """The exact shape AgentBench's src/agents/LATS/math/search.py's
        _run_action_with_worker builds (lines 399-403): a fresh
        langchain_core.tools.Tool named after the action, whose func is a
        closure that calls worker_env.step(...) and returns the env-step
        dict -- never the real CalculatorTool/WolframAlphaTool."""

        def run(text: str) -> dict[str, Any]:
            return {"obs": f"ran {text}", "reward": 0.0, "done": False, "info": {"steps": 1}}

        return Tool(name=tool_name, description=f"LATS math tool call: {tool_name}", func=run)

    def test_lats_runner_shape_is_ineligible(self) -> None:
        runtime = make_runtime("memoize")
        runner = self._lats_math_runner("simplecalc")
        lookup = runtime.lookup("math", "simplecalc", "1+1", tool_obj=runner)
        self.assertFalse(lookup.eligible)

    def test_real_calculator_tool_is_eligible_and_hits_on_repeat(self) -> None:
        runtime = make_runtime("memoize")
        calc = CalculatorTool(name="simplecalc")
        first = runtime.lookup("math", "simplecalc", "1+1", tool_obj=calc)
        self.assertTrue(first.eligible)
        runtime.commit(first, "2")
        second = runtime.lookup("math", "simplecalc", "1+1", tool_obj=calc)
        self.assertTrue(second.hit)
        self.assertEqual(second.output, "2")

    def test_real_wolframalpha_tool_is_eligible_and_hits_on_repeat(self) -> None:
        runtime = make_runtime("memoize")
        wolf = WolframAlphaTool(name="WolframAlpha")
        first = runtime.lookup("math", "wolframalpha", "2+2", task_id="t1", tool_obj=wolf)
        self.assertTrue(first.eligible)
        runtime.commit(first, "4")
        second = runtime.lookup("math", "wolframalpha", "2+2", task_id="t1", tool_obj=wolf)
        self.assertTrue(second.hit)

    def test_no_tool_obj_is_ineligible(self) -> None:
        runtime = make_runtime("memoize")
        self.assertFalse(runtime.lookup("math", "simplecalc", "1+1").eligible)
        self.assertFalse(runtime.lookup("math", "wolframalpha", "1+1", task_id="t1").eligible)

    def test_version_bump_separates_impl_restricted_entries(self) -> None:
        self.assertEqual(REGISTRY[("math", "simplecalc")].version, "v2")
        calc = CalculatorTool(name="simplecalc")
        runtime = make_runtime("memoize")
        first = runtime.lookup("math", "simplecalc", "1+1", tool_obj=calc)
        runtime.commit(first, "2")

        saved = REGISTRY[("math", "simplecalc")]
        try:
            # The old v1 spec (pre impl-identity fix) has no impl at all --
            # it must never match the v2 key, even for the exact same real
            # tool_obj.
            REGISTRY[("math", "simplecalc")] = ToolSpec(version="v1", scope="pure")
            old = runtime.lookup("math", "simplecalc", "1+1", tool_obj=calc)
            self.assertFalse(old.hit)
        finally:
            REGISTRY[("math", "simplecalc")] = saved

    def test_audits_never_touch_the_runner(self) -> None:
        """The runner is ineligible outright, so it can never be hit/reused
        in the first place -- audit() no-ops on its lookup (reused=False)
        without ever calling recompute, let alone re-running worker_env.step
        (a side effect) in the background."""
        runtime = make_runtime("memoize", audit_p=1.0)
        runner = self._lats_math_runner("simplecalc")
        lookup = runtime.lookup("math", "simplecalc", "1+1", tool_obj=runner)
        self.assertFalse(lookup.eligible)

        recompute_calls: list[str] = []

        def recompute() -> str:
            recompute_calls.append("called")
            return "anything"

        self.assertIsNone(runtime.audit(lookup, recompute))
        self.assertEqual(recompute_calls, [])


@unittest.skipUnless(torch.cuda.is_available(), "the native extension needs CUDA")
class NativeExtensionTest(unittest.TestCase):
    """C++ erase()/size()/monotonic next_slot_ (sw_exact_runtime.cpp). Builds
    the real extension (CPU-only calls below; no CUDA compute is invoked)."""

    def test_erase_size_and_monotonic_slots(self) -> None:
        from oit.native import load_extension

        ext = load_extension(verbose=False)
        state = ext.ExactRuntimeState(1024)

        hit0, slot0, _entries0 = state.process_one(1, 100, 1, False, False)
        self.assertFalse(hit0)
        hit1, slot1, entries1 = state.process_one(2, 200, 2, False, False)
        self.assertFalse(hit1)
        self.assertEqual(slot1, slot0 + 1)
        self.assertEqual(entries1, 2)
        self.assertEqual(state.size(), 2)

        self.assertTrue(state.erase(1, 100))
        self.assertEqual(state.size(), 1)
        self.assertFalse(state.erase(1, 100))  # already gone

        # Re-inserting the erased key must NOT reuse slot0 (next_slot_ is
        # monotonic, unlike directory_.size(), which just dropped to 1).
        hit0b, slot0b, _entries = state.process_one(1, 100, 3, False, False)
        self.assertFalse(hit0b)
        self.assertGreater(slot0b, slot1)

    def test_process_unchanged_without_erase(self) -> None:
        import torch
        from oit.native import load_extension

        ext = load_extension(verbose=False)
        state = ext.ExactRuntimeState(1024)

        first = state.process(
            torch.tensor([10, 20], dtype=torch.int64),
            torch.tensor([11, 21], dtype=torch.int64),
            torch.tensor([1, 2], dtype=torch.int64),
            False,
            False,
        )
        self.assertEqual(int(first["misses"]), 2)
        self.assertEqual(int(first["hits"]), 0)
        self.assertEqual(int(first["unique_entries"]), 2)

        second = state.process(
            torch.tensor([10], dtype=torch.int64),
            torch.tensor([11], dtype=torch.int64),
            torch.tensor([3], dtype=torch.int64),
            False,
            False,
        )
        self.assertEqual(int(second["hits"]), 1)
        self.assertEqual(int(second["misses"]), 0)
        self.assertEqual(int(second["unique_entries"]), 2)


if __name__ == "__main__":
    unittest.main()
