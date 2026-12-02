#!/usr/bin/env python3
"""abmcts_probe.py's make_llm_call() adds the current task as an
X-TwinHash-Session header on every openai SDK chat-completions call, so the
T0 response-cache proxy (oit/response_proxy.py) can enforce the paper's
IV-D rule (an LLM-response hit must stay within its serving session).

Imports abmcts_probe.py as a real module but never calls
main()/run_one_task()/any network or GPU code. No network: the openai
client passed to make_llm_call() is a tiny stub whose
chat.completions.create just records its kwargs and returns a canned
response shape.
"""
from __future__ import annotations

import unittest
from types import SimpleNamespace

from integration import abmcts_probe as rap


class _StubCompletions:
    def __init__(self, calls: list[dict]) -> None:
        self._calls = calls

    def create(self, **kwargs):
        self._calls.append(kwargs)
        message = SimpleNamespace(content="stub reply")
        choice = SimpleNamespace(message=message)
        return SimpleNamespace(choices=[choice])


class _StubChat:
    def __init__(self, calls: list[dict]) -> None:
        self.completions = _StubCompletions(calls)


class _StubClient:
    def __init__(self, calls: list[dict]) -> None:
        self.chat = _StubChat(calls)


class MakeLlmCallSessionHeaderTest(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_workload = rap.CURRENT["workload"]
        self._saved_task_index = rap.CURRENT["task_index"]
        self._saved_events = list(rap.EVENTS)

    def tearDown(self) -> None:
        rap.CURRENT["workload"] = self._saved_workload
        rap.CURRENT["task_index"] = self._saved_task_index
        rap.EVENTS[:] = self._saved_events

    def test_no_header_when_task_index_is_the_initial_sentinel(self) -> None:
        rap.CURRENT["workload"] = ""
        rap.CURRENT["task_index"] = -1
        calls: list[dict] = []
        counters = rap.Counters()
        llm_call = rap.make_llm_call(_StubClient(calls), "qwen3-14b", 1.0, None, counters)
        llm_call([{"role": "user", "content": "hi"}])
        self.assertEqual(len(calls), 1)
        self.assertNotIn("extra_headers", calls[0])

    def test_header_set_to_workload_and_task_index(self) -> None:
        rap.CURRENT["workload"] = "math"
        rap.CURRENT["task_index"] = 3
        calls: list[dict] = []
        counters = rap.Counters()
        llm_call = rap.make_llm_call(_StubClient(calls), "qwen3-14b", 1.0, None, counters)
        llm_call([{"role": "user", "content": "hi"}])
        self.assertEqual(calls[0]["extra_headers"], {"X-TwinHash-Session": "math-task3"})

    def test_different_tasks_get_different_sessions(self) -> None:
        calls: list[dict] = []
        counters = rap.Counters()
        llm_call = rap.make_llm_call(_StubClient(calls), "qwen3-14b", 1.0, None, counters)

        rap.CURRENT["workload"] = "humaneval"
        rap.CURRENT["task_index"] = 0
        llm_call([{"role": "user", "content": "q0"}])
        rap.CURRENT["task_index"] = 1
        llm_call([{"role": "user", "content": "q1"}])

        session_0 = calls[0]["extra_headers"]["X-TwinHash-Session"]
        session_1 = calls[1]["extra_headers"]["X-TwinHash-Session"]
        self.assertNotEqual(session_0, session_1)

    def test_other_kwargs_still_forwarded_alongside_the_header(self) -> None:
        rap.CURRENT["workload"] = "math"
        rap.CURRENT["task_index"] = 7
        calls: list[dict] = []
        counters = rap.Counters()
        llm_call = rap.make_llm_call(_StubClient(calls), "qwen3-14b", 0.5, 256, counters)
        llm_call([{"role": "user", "content": "hi"}], stop=["\n"])
        self.assertEqual(calls[0]["model"], "qwen3-14b")
        self.assertEqual(calls[0]["temperature"], 0.5)
        self.assertEqual(calls[0]["max_tokens"], 256)
        self.assertEqual(calls[0]["stop"], ["\n"])
        self.assertIn("extra_headers", calls[0])


if __name__ == "__main__":
    unittest.main()
