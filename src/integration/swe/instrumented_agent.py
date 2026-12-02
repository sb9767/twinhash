#!/usr/bin/env python3
"""InstrumentedAgent -- mini-swe-agent DefaultAgent subclass that records every bash
tool call and every LLM turn as agentbench_object_trace_v1 JSONL events
(object_trace.py), so the same loader convention used to read AgentBench/tau/
AgentFlow traces can read SWE-bench tool-loop runs too.

Hook points (mini-swe-agent v2.4.5):

  - LLM calls: DefaultAgent.query() (src/minisweagent/agents/default.py) calls
    self.model.query(self.messages) and returns the parsed message. We override
    query(), time the super() call, and log on success. See the NOTE below for why
    format-error retries are not logged as llm events.

  - Tool calls: DefaultAgent.execute_actions() calls `self.env.execute(action)` inside
    a list comprehension (one call per parsed tool call in the turn -- SWE-bench runs
    with parallel_tool_calls: true, so a turn can contain more than one), so there is
    no per-call override point on the Agent itself. Instead we monkeypatch
    `env.execute` on the *instance* (self.env.execute = self._traced_execute), which
    every caller -- including the base class's list comprehension -- goes through
    transparently. This avoids re-implementing execute_actions()'s message-formatting
    logic and stays correct if upstream changes it.

  mini-swe-agent's SWE-bench config exposes exactly one tool ("bash", see
  minisweagent.models.utils.actions_toolcall.BASH_TOOL) -- file view/edit/test all
  happen *as* bash commands (cat/sed -i/pytest/...), so wrapping this one call site
  covers "bash/file view/edit/test" as asked: there is no separate call site for any
  of those in this agent design.

NOTE (scope decision, mirroring this codebase's "log completed calls only"
convention elsewhere): only *successful* query()/execute() outcomes are logged. A
FormatError never produces a parsed `message`, so there is nothing meaningful to
hash as a response. `Submitted` (the exception mini-swe-agent raises on the final
"write git diff and submit" action) is deliberately still logged -- tagged
is_finish_or_reset=True -- mirroring how AgentBench's "finish" tool is excluded via
is_finish_or_reset by the existing loaders.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from object_trace import ObjectTraceWriter  # noqa: E402

from minisweagent.agents.default import AgentConfig, DefaultAgent  # noqa: E402
from minisweagent.exceptions import Submitted  # noqa: E402


class InstrumentedAgentConfig(AgentConfig):
    trace_path: Path
    """JSONL file to append agentbench_object_trace_v1 events to (shared across a run
    -- the "stem" loading convention expects one file whose agent_key field
    distinguishes cells, not one file per instance)."""
    trace_agent_key: str
    """agent_key for this instance's events, e.g. 'minisweagent_<swebench_instance_id>'."""


class InstrumentedAgent(DefaultAgent):
    """DefaultAgent + agentbench_object_trace_v1 tracing. See module docstring."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, config_class=InstrumentedAgentConfig, **kwargs)
        self._tracer = ObjectTraceWriter(
            self.config.trace_path, self.config.trace_agent_key, backend="minisweagent"
        )
        # Instance-level shadow: every caller of self.env.execute (including the base
        # class's execute_actions() list comprehension) transparently goes through
        # _traced_execute from here on -- see module docstring.
        self._raw_env_execute = self.env.execute
        self.env.execute = self._traced_execute

    def _traced_execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict:
        t0 = time.perf_counter()
        try:
            output = self._raw_env_execute(action, cwd=cwd, timeout=timeout)
        except Submitted as done:
            elapsed = time.perf_counter() - t0
            submission = done.messages[0].get("content", "") if done.messages else ""
            self._tracer.log_tool(
                command=action.get("command", ""),
                output_text=submission,
                elapsed_s=elapsed,
                returncode=0,
                exception_info="",
                is_finish=True,
            )
            raise
        elapsed = time.perf_counter() - t0
        self._tracer.log_tool(
            command=action.get("command", ""),
            output_text=output.get("output", ""),
            elapsed_s=elapsed,
            returncode=output.get("returncode"),
            exception_info=output.get("exception_info", "") or "",
            is_finish=False,
        )
        return output

    def query(self) -> dict:
        prompt_snapshot = list(self.messages)  # the exact prompt sent, before super()
        t0 = time.perf_counter()  # appends the response onto self.messages
        message = super().query()  # raises FormatError/LimitsExceeded/TimeExceeded on
        elapsed = time.perf_counter() - t0  # failure -- not traced, see module docstring
        usage = message.get("extra", {}).get("response", {}).get("usage") or {}
        self._tracer.log_llm(
            prompt_messages=prompt_snapshot,
            response_message=message,
            elapsed_s=elapsed,
            usage=usage,
        )
        return message
