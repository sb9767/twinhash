#!/usr/bin/env python3
"""Task boundaries for non-LATS agents in agentbench_probe.py.

Before this fix, only LATS HotpotQA reached STATE.begin_sample (via
HotpotWikiEnv.reset); ReAct and LLMCompiler never did, so every one of their
tool calls got the same task_id ("0"), and task scoping silently degenerated
into the original runtime's global sharing for them.

This imports agentbench_probe.py as a real module -- its own sys.path setup
resolves trace_utils/canonical_prefix_runtime from AGENTBENCH_ROOT/scripts,
exactly as when the harness actually runs -- but never calls main() or
touches any GPU/network/LLM-serving code. SampleBoundaryPatchTest stubs
run_llmcompiler/run_react in sys.modules so it doesn't depend on
langchain/model-serving machinery either; it does exercise the real
HotpotWikiEnv.reset patch target (harmlessly, saved/restored per test) since
that import is cheap and side-effect-free.
"""
from __future__ import annotations

import asyncio
import sys
import types
import unittest

from integration import agentbench_probe


class CurrentTaskIdTest(unittest.TestCase):
    """No task_id ("0" or otherwise) before any sample boundary has been
    observed -- a task-scoped lookup must be ineligible, not silently
    shared under one constant id for the whole run."""

    def setUp(self) -> None:
        self._saved_index = agentbench_probe.STATE.current_sample_index
        self._saved_key = agentbench_probe.STATE.current_sample_key
        agentbench_probe.STATE.current_sample_index = 0
        agentbench_probe.STATE.current_sample_key = ""

    def tearDown(self) -> None:
        agentbench_probe.STATE.current_sample_index = self._saved_index
        agentbench_probe.STATE.current_sample_key = self._saved_key

    def test_none_before_any_sample_boundary(self) -> None:
        self.assertIsNone(agentbench_probe._current_task_id())

    def test_sample_digest_after_begin_sample(self) -> None:
        agentbench_probe.STATE.begin_sample("what is the capital of France?")
        task_id = agentbench_probe._current_task_id()
        self.assertIsNotNone(task_id)
        self.assertEqual(task_id, agentbench_probe.STATE.current_sample_key)
        self.assertNotEqual(task_id, "0")


class SampleBoundaryPatchTest(unittest.TestCase):
    """_install_sample_boundary_patches wraps run_llmcompiler.run_agent and
    run_react.run_agent so each calls STATE.begin_sample(question) before
    delegating to the original, without double-marking LATS (HotpotWikiEnv.
    reset keeps its own independent patch)."""

    def setUp(self) -> None:
        from src.agents.LATS.hotpotqa.environment import HotpotWikiEnv

        self._HotpotWikiEnv = HotpotWikiEnv
        self._saved_reset = HotpotWikiEnv.reset
        self._saved_index = agentbench_probe.STATE.current_sample_index
        self._saved_key = agentbench_probe.STATE.current_sample_key
        agentbench_probe.STATE.current_sample_index = 0
        agentbench_probe.STATE.current_sample_key = ""
        self._saved_modules = {
            name: sys.modules.get(name) for name in ("run_llmcompiler", "run_react")
        }

        self.llmc_calls: list[tuple] = []
        stub_llmcompiler = types.ModuleType("run_llmcompiler")

        async def llmcompiler_run_agent(args, agent, question, label=None, evaluator=None, finish=None):
            self.llmc_calls.append((args, agent, question, label, evaluator, finish))
            return {"output": "stub-llmc", "ispass": True}

        stub_llmcompiler.run_agent = llmcompiler_run_agent
        sys.modules["run_llmcompiler"] = stub_llmcompiler

        self.react_calls: list[tuple] = []
        stub_react = types.ModuleType("run_react")

        def react_run_agent(args, agent, messages, label=None, evaluator=None, query=None):
            self.react_calls.append((args, agent, messages, label, evaluator, query))
            return {"output": "stub-react", "ispass": True}

        stub_react.run_agent = react_run_agent
        sys.modules["run_react"] = stub_react

        agentbench_probe._install_sample_boundary_patches()

    def tearDown(self) -> None:
        self._HotpotWikiEnv.reset = self._saved_reset
        agentbench_probe.STATE.current_sample_index = self._saved_index
        agentbench_probe.STATE.current_sample_key = self._saved_key
        for name, module in self._saved_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module

    def test_llmcompiler_wrapper_begins_sample_before_delegating(self) -> None:
        index_before = agentbench_probe.STATE.current_sample_index
        result = asyncio.run(sys.modules["run_llmcompiler"].run_agent(None, None, "q-llmc"))
        self.assertEqual(result, {"output": "stub-llmc", "ispass": True})
        self.assertEqual(agentbench_probe.STATE.current_sample_index, index_before + 1)
        self.assertEqual(len(self.llmc_calls), 1)
        self.assertEqual(self.llmc_calls[0][2], "q-llmc")  # question forwarded unchanged
        task_id_after = agentbench_probe._current_task_id()
        self.assertIsNotNone(task_id_after)
        self.assertNotEqual(task_id_after, "0")

    def test_react_wrapper_begins_sample_with_query(self) -> None:
        result = sys.modules["run_react"].run_agent(
            None, None, [("system", "sys"), ("human", "q-react")], query="q-react"
        )
        self.assertEqual(result, {"output": "stub-react", "ispass": True})
        self.assertEqual(len(self.react_calls), 1)
        self.assertEqual(self.react_calls[0][5], "q-react")  # query forwarded unchanged
        self.assertEqual(
            agentbench_probe.STATE.current_sample_key,
            agentbench_probe.object_summary("q-react", "sample")["sample_digest"],
        )

    def test_react_wrapper_falls_back_to_last_human_message(self) -> None:
        messages = [("system", "sys"), ("human", "first"), ("ai", "reply"), ("human", "last one")]
        sys.modules["run_react"].run_agent(None, None, messages)  # no query kwarg
        self.assertEqual(
            agentbench_probe.STATE.current_sample_key,
            agentbench_probe.object_summary("last one", "sample")["sample_digest"],
        )


class T0SessionHeaderPatchTest(unittest.TestCase):
    """_install_t0_session_header_patch() adds the current sample/task as an
    X-TwinHash-Session header on every openai SDK
    Completions.create/AsyncCompletions.create call, so the T0
    response-cache proxy (oit/response_proxy.py) can enforce the paper's
    IV-D rule (an LLM-response hit must stay within its serving session).

    No network: Completions.create/AsyncCompletions.create are replaced with
    stubs that just record their kwargs *before* installing the real patch,
    so the patch's own `original_create`/`original_acreate` closures capture
    the stubs, never the real HTTP-calling implementations -- the opposite
    order (patch first, stub after) would overwrite the patch instead."""

    def setUp(self) -> None:
        from openai.resources.chat.completions.completions import AsyncCompletions, Completions

        self._Completions = Completions
        self._AsyncCompletions = AsyncCompletions
        self._saved_create = Completions.create
        self._saved_acreate = AsyncCompletions.create
        self.calls: list[tuple[str, dict]] = []

        def stub_create(self_, *args, **kwargs):
            self.calls.append(("sync", kwargs))
            return "sync-response"

        async def stub_acreate(self_, *args, **kwargs):
            self.calls.append(("async", kwargs))
            return "async-response"

        Completions.create = stub_create
        AsyncCompletions.create = stub_acreate

        self._saved_index = agentbench_probe.STATE.current_sample_index
        self._saved_key = agentbench_probe.STATE.current_sample_key
        agentbench_probe.STATE.current_sample_index = 0
        agentbench_probe.STATE.current_sample_key = ""

        agentbench_probe._install_t0_session_header_patch()

    def tearDown(self) -> None:
        self._Completions.create = self._saved_create
        self._AsyncCompletions.create = self._saved_acreate
        agentbench_probe.STATE.current_sample_index = self._saved_index
        agentbench_probe.STATE.current_sample_key = self._saved_key

    def test_no_header_before_first_sample_boundary(self) -> None:
        self._Completions.create(object(), model="m", messages=[])
        self.assertEqual(len(self.calls), 1)
        _kind, kwargs = self.calls[0]
        self.assertNotIn("extra_headers", kwargs)

    def test_header_set_to_current_task_id_after_sample_boundary(self) -> None:
        agentbench_probe.STATE.begin_sample("what is 2+2?")
        self._Completions.create(object(), model="m", messages=[])
        _kind, kwargs = self.calls[0]
        self.assertEqual(
            kwargs["extra_headers"]["X-TwinHash-Session"], agentbench_probe._current_task_id()
        )

    def test_async_path_gets_the_same_header(self) -> None:
        agentbench_probe.STATE.begin_sample("what is 2+2?")
        asyncio.run(self._AsyncCompletions.create(object(), model="m", messages=[]))
        _kind, kwargs = self.calls[0]
        self.assertEqual(
            kwargs["extra_headers"]["X-TwinHash-Session"], agentbench_probe._current_task_id()
        )

    def test_existing_extra_headers_are_preserved(self) -> None:
        agentbench_probe.STATE.begin_sample("q")
        self._Completions.create(object(), model="m", messages=[], extra_headers={"X-Other": "1"})
        _kind, kwargs = self.calls[0]
        self.assertEqual(kwargs["extra_headers"]["X-Other"], "1")
        self.assertIn("X-TwinHash-Session", kwargs["extra_headers"])

    def test_different_samples_get_different_sessions(self) -> None:
        agentbench_probe.STATE.begin_sample("question A")
        self._Completions.create(object(), model="m", messages=[])
        agentbench_probe.STATE.begin_sample("question B")
        self._Completions.create(object(), model="m", messages=[])
        session_a = self.calls[0][1]["extra_headers"]["X-TwinHash-Session"]
        session_b = self.calls[1][1]["extra_headers"]["X-TwinHash-Session"]
        self.assertNotEqual(session_a, session_b)


if __name__ == "__main__":
    unittest.main()
