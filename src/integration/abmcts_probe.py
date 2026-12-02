#!/usr/bin/env python3
"""E10 extension: AB-MCTS (Sakana treequest, NeurIPS'25 "Wider or Deeper?") probe runner.

Goal: validate TwinHash's claim that "reuse gains hold even when only the
search policy changes, with the environment/tools/prompts left alone" by
letting treequest's adaptive AB-MCTS decide the expansion, instead of
official LATS's fixed-width loop. What is reused and what is newly built are
kept clearly separated.

Reused (official, untouched):
  - env/tool: imports HotpotWikiEnv / MathEnv from
    third_party/AgentBench/src/agents/LATS/{hotpotqa,math}/environment.py
    as-is and calls .step() on them (docstore search / wolframalpha /
    simplecalc tool execution lives inside env.step). humaneval has no
    environment.py in the official tree (LATS's HumanevalLATSRunner drives
    HumanevalTask's methods directly instead) -- see "Design deviations"
    below.
  - prompt: reuses each workload's search.py generate_prompt()/
    task.cot_prompt_wrap() logic as-is (hotpotqa/math). humaneval's
    task.generate_solution_simple/generate_solution_mcts build their own
    prompts internally, so those are called as-is too.
  - task index: imports src.utils.load_dataset/get_evaluation_function the
    same way the AgentBench cell does (agent_bench.py -> run_lats.py).
  - OIT hooking: imports oit.runtime as-is. The hooks themselves (the
    BaseTool.run monkeypatch, the DocstoreExplorer.search monkeypatch)
    reimplement the same pattern as agentbench_probe.py's
    _install_tool_patches/_install_object_source_patches inside this file
    (agentbench_probe.py itself is reused read-only and is not modified).

Newly built: the treequest-based search loop (generate_fn), and this driver
as a whole.

## Design deviations / scope decisions

1. humaneval has no official environment.py. LATS's HumanevalLATSRunner
   calls HumanevalTask.generate_solution_simple/mcts + execute_internal +
   evaluate_final directly. This driver does the same -- it calls
   HumanevalTask's methods directly rather than inventing a fake
   environment.py that pretends to wrap env.step() (there's no such file to
   reuse, so this tracks what the official code actually does instead).

2. OIT coverage: hotpotqa's HotpotWikiEnv._search() calls
   DocstoreExplorer.search() directly rather than going through a BaseTool
   (SAFE_TOOLS["hotpotqa"] also expects "docstore_search", not an action
   name like "search"/"lookup"), so the BaseTool.run patch alone leaves
   hotpotqa permanently 0-eligible. Both of agentbench_probe.py's hooks are
   therefore ported here (the general BaseTool.run patch, plus the
   hotpotqa-specific DocstoreExplorer.search patch). math
   (WolframAlphaTool/CalculatorTool) and humaneval
   (execute_internal_tests/evaluate_final_solution Tool) are real BaseTool
   subclasses, so the general patch alone covers them.

3. LATS's own reflection/self-critique mechanism (HotpotQATask/MathTask.
   generate_self_reflection, the pool of failed trajectories) is not
   ported -- that belongs to the "LATS search algorithm" layer, not the
   "environment/tools/prompts" layer, and it is exactly what AB-MCTS is
   meant to replace here. humaneval's task-local reflection
   (HumanevalTask.generate_self_reflection) is skipped for the same reason
   -- including it would make a single failed-node generate_fn call spend
   1-2 extra LLM calls, so budget (= the number of step()/generate_fn
   calls) accounting would differ across workloads, breaking exactly the
   "budget maps directly to the LLM-call budget" property that makes the
   workloads comparable. Exception: humaneval's internal-test generation
   (task.generate_internal_tests) is still called once per task (lazily,
   and cached) -- official LATS also calls this once at the root before its
   own loop starts, so this "free" extra LLM call on the first step matches
   official's own root cost exactly (hotpotqa/math's root is just
   env.reset(), with no LLM call at all).

4. score (the [0,1] value treequest expects): hotpotqa/math pass env.step()'s
   own reward through clip(0,1) as-is (reusing official's reward/EM logic
   untouched). humaneval follows official LATS's own humaneval reward
   combination (internal-test pass rate, plus the final test) -- 1.0 if the
   final test passes, otherwise the internal-test pass rate ([0,1]).
   treequest.algos.tree.Node.__post_init__ raises RuntimeError if a non-root
   node's score falls outside [0,1] (confirmed against the installed
   treequest 0.3.2 source), so clip is not decorative but required --
   math in particular returns a reward of -1.0 from the environment on an
   invalid action, which would crash without the clip.

## Usage
  Must run under the AgentBench venv's python (langchain_core/torch etc. all
  live there):
    third_party/AgentBench/.venv/bin/python \\
      src/integration/abmcts_probe.py --workload hotpotqa --dry-run

  A real run (needs an LLM server; GPU smoke runs are the experiments agent's job):
    third_party/AgentBench/.venv/bin/python \\
      src/integration/abmcts_probe.py --workload hotpotqa --budget 80 \\
      --api-base http://127.0.0.1:8020/v1 --p-object-mode memoize \\
      --output-csv /path/to/results.csv
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

# src/integration/abmcts_probe.py -> parents[2] is the repo root. Computed
# locally (not imported from experiments/common/paths.py) because src/ code
# must not import from experiments/.
ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY = Path(os.environ.get("TWINHASH_THIRD_PARTY", ROOT / "third_party"))
AB_ROOT_DEFAULT = THIRD_PARTY / "AgentBench"

# Mutable, module-level "current context" for the monkeypatched BaseTool.run /
# DocstoreExplorer.search closures below. Those closures have a signature
# fixed by langchain (run(self, *args, **kwargs)), so extra context can't be
# threaded through as a parameter -- agentbench_probe.py solves the same
# problem with module-level STATE/TRACE globals; we do the same, trimmed down.
CURRENT: dict[str, Any] = {"workload": "", "task_index": -1}
EVENTS: list[dict[str, Any]] = []


def record_event(kind: str, tool: str, elapsed_s: float, **extra: Any) -> None:
    EVENTS.append(
        {
            "task_index": CURRENT["task_index"],
            "kind": kind,
            "tool": tool,
            "elapsed_s": elapsed_s,
            **extra,
        }
    )


# ---------------------------------------------------------------------------
# tool_events.jsonl: a separate log for m3 (placement-trace simulation:
# bytes/digest/timestamp) and l1 (naive-unsafe verdict: fingerprint
# mismatch) to consume. The schema/behavior of EVENTS/record_event() above
# (the results.events.jsonl, kind="tool" rows) is never changed -- this
# block is a pure addition, and every record_tool_event() call below is
# added alongside an existing record_event() call, never in place of one.
#
# Follows the same 14-field schema (ts, mode, bench, tool, input_digest,
# output_digest, output_bytes, elapsed_s, eligible, hit, verified, mismatch,
# served, error) and verified/mismatch formula
# (_p_object_call_sync: verified = hit and output_digest == prior_digest,
# mismatch = hit and not verified) that aflow_patches.py's AFlow v2 smoke
# run established for this same tool_events.jsonl shape. eligible/hit are
# not re-derived here -- they carry through the value p_object_runtime's
# Lookup already computed (lookup.eligible/lookup.hit) as-is. The "prior
# stored value" is not a new separate store -- it is read directly out of
# OITRuntime's own storage (p_object.outputs[lookup.key]) before commit()
# overwrites that key.
# ---------------------------------------------------------------------------

TOOL_EVENTS: list[dict[str, Any]] = []


def _digest_value(value: Any) -> tuple[str, int]:
    """Applies the same digest scheme runtime.py uses for key normalization
    (trace_utils.stable_serialize -> UTF-8 bytes -> BLAKE2b digest_size=16)
    to an output value. stable_serialize always returns a str (its final
    fallback is json.dumps(..., default=str)), so no separate try/except is
    needed here."""
    from oit.trace_utils import stable_serialize

    text = stable_serialize(value)
    raw = text.encode("utf-8", errors="replace")
    return hashlib.blake2b(raw, digest_size=16).hexdigest(), len(raw)


def record_tool_event(
    *,
    bench: str,
    tool: str,
    mode: str,
    lookup: Any,
    prior_output: Any,
    output: Any,
    served: bool,
    error: Optional[str],
    elapsed_s: float,
) -> None:
    """One call -> one tool_events.jsonl row. served is taken as-is from
    whichever branch the call site actually took (the reuse variable --
    whether it served straight from the cache); it is not re-derived here.
    verified/mismatch are measured only as "was this actually recomputed
    just now (lookup.hit=True, served=False), and does that output's
    fingerprint differ from the previously stored value": a memoize-mode
    hit (served=True always, with no recompute at all) is by definition not
    something to verify, so verified/mismatch are always False for it (same
    convention as aflow_patches.py)."""
    if error is not None:
        output_digest, output_bytes = "", 0
        verified = False
        mismatch = False
    else:
        output_digest, output_bytes = _digest_value(output)
        if lookup.hit and not served:
            prior_digest, _prior_bytes = _digest_value(prior_output)
            verified = output_digest == prior_digest
            mismatch = not verified
        else:
            verified = False
            mismatch = False

    TOOL_EVENTS.append(
        {
            "ts": time.time(),
            "mode": mode,
            "bench": bench,
            "tool": tool,
            "input_digest": lookup.digest,
            "output_digest": output_digest,
            "output_bytes": output_bytes,
            "elapsed_s": elapsed_s,
            "eligible": lookup.eligible,
            "hit": lookup.hit,
            "verified": verified,
            "mismatch": mismatch,
            "served": served,
            "error": error or "",
        }
    )


class Counters:
    def __init__(self) -> None:
        self.llm_calls = 0
        self.llm_time_s = 0.0
        self.tool_calls = 0
        self.tool_time_s = 0.0
        self.steps_used = 0
        self.p_object_eligible = 0
        self.p_object_hits = 0
        self.p_object_reused = 0


def _bootstrap_agentbench_sys_path(agentbench_root: Path) -> None:
    """Reproduces, inside this Python process, a campaign launcher's own
    `(cd "$AB" && ...)` convention, so official LATS imports and the
    dataset's relative paths resolve correctly.

    - AB root: for `from src.agents.LATS...`, `from src.utils import ...`.
    """
    if str(agentbench_root) not in sys.path:
        sys.path.insert(0, str(agentbench_root))
    os.chdir(agentbench_root)


# ---------------------------------------------------------------------------
# OIT hooks. Ported from: agentbench_probe.py's run() inside
# _install_tool_patches(), and search() inside
# _install_object_source_patches(). Both of those functions are left
# untouched (read-only reuse) -- only the same lookup/commit/abort/finally
# control flow is reimplemented here, inside this driver. async
# (arun/asearch) is not ported -- this driver doesn't use asyncio
# (treequest's step() is sync too), and the only thing env.step() actually
# calls is always the sync .invoke()/.search(), so an async path would be
# dead code.
# ---------------------------------------------------------------------------


def install_p_object_hooks(p_object: Any, counters: Counters) -> None:
    from langchain_core.tools import BaseTool
    from oit.runtime import semantic_tool_input

    original_run = BaseTool.run

    def run(self: Any, *args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        name = getattr(self, "name", type(self).__name__)
        input_obj = semantic_tool_input(args, kwargs)
        lookup = p_object.lookup(
            CURRENT["workload"], name, input_obj, task_id=str(CURRENT["task_index"]), tool_obj=self
        )
        prior_output = p_object.outputs.get(lookup.key)
        output = None
        reuse = False
        error: Optional[str] = None
        try:
            reuse = lookup.eligible and p_object.mode == "memoize" and (
                lookup.hit or p_object.wait(lookup)
            )
            if reuse:
                output = lookup.output
                p_object.audit(lookup, lambda: original_run(self, *args, **kwargs))
            else:
                output = original_run(self, *args, **kwargs)
                if lookup.eligible:
                    p_object.commit(lookup, output)
            return output
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if lookup.eligible:
                p_object.abort(lookup)
            raise
        finally:
            elapsed = time.perf_counter() - start
            counters.tool_calls += 1
            counters.tool_time_s += elapsed
            if lookup.eligible:
                counters.p_object_eligible += 1
                counters.p_object_hits += int(lookup.hit)
                counters.p_object_reused += int(lookup.reused)
            record_event(
                "tool",
                name,
                elapsed,
                source="BaseTool.run",
                p_object_eligible=lookup.eligible,
                p_object_hit=lookup.hit,
                p_object_reused=lookup.reused,
                error=error,
            )
            record_tool_event(
                bench=CURRENT["workload"],
                tool=name,
                mode=p_object.mode,
                lookup=lookup,
                prior_output=prior_output,
                output=output,
                served=reuse,
                error=error,
                elapsed_s=elapsed,
            )

    BaseTool.run = run


def install_docstore_patch(p_object: Any, counters: Counters) -> None:
    """hotpotqa-only: DocstoreExplorer.search(), which HotpotWikiEnv._search()
    calls, is not a BaseTool, so install_p_object_hooks() alone can never
    catch it."""

    from src.tools.hotpotqa_tools.wikipedia import DocstoreExplorer

    original_search = DocstoreExplorer.search

    def search(explorer: Any, term: str) -> Any:
        input_obj = {
            "term": str(term),
            "char_limit": explorer.char_limit,
            "one_sentence": bool(explorer.one_sentence),
            "top_k_results": getattr(explorer.docstore, "top_k_results", None),
        }
        lookup = p_object.lookup(
            "hotpotqa", "docstore_search", input_obj, task_id=str(CURRENT["task_index"])
        )
        prior_output = p_object.outputs.get(lookup.key)
        start = time.perf_counter()
        output = None
        reuse = False
        error: Optional[str] = None
        try:
            reuse = lookup.eligible and p_object.mode == "memoize" and (
                lookup.hit or p_object.wait(lookup)
            )
            if reuse:
                explorer.document = copy.deepcopy(lookup.output.get("document"))
                output = lookup.output

                def recompute() -> Any:
                    # Shadow-copy so the audit's real re-fetch never mutates
                    # the live explorer (same reasoning as agentbench_probe.py).
                    shadow = copy.deepcopy(explorer)
                    result = original_search(shadow, term)
                    return {"result": result, "document": copy.deepcopy(shadow.document)}

                p_object.audit(lookup, recompute)
                return output.get("result")
            result = original_search(explorer, term)
            output = {"result": result, "document": copy.deepcopy(explorer.document)}
            if lookup.eligible:
                p_object.commit(lookup, output)
            return result
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if lookup.eligible:
                p_object.abort(lookup)
            raise
        finally:
            elapsed = time.perf_counter() - start
            counters.tool_calls += 1
            counters.tool_time_s += elapsed
            if lookup.eligible:
                counters.p_object_eligible += 1
                counters.p_object_hits += int(lookup.hit)
                counters.p_object_reused += int(lookup.reused)
            record_event(
                "tool",
                "docstore_search",
                elapsed,
                source="DocstoreExplorer.search",
                p_object_eligible=lookup.eligible,
                p_object_hit=lookup.hit,
                p_object_reused=lookup.reused,
                error=error,
            )
            record_tool_event(
                bench="hotpotqa",
                tool="docstore_search",
                mode=p_object.mode,
                lookup=lookup,
                prior_output=prior_output,
                output=output,
                served=reuse,
                error=error,
                elapsed_s=elapsed,
            )

    DocstoreExplorer.search = search


# ---------------------------------------------------------------------------
# LLM calls: unified through one openai client. hotpotqa/math use this
# llm_call directly (we build the prompt ourselves via
# task.cot_prompt_wrap()); humaneval reuses the same llm_call through a thin
# shim (_RawOpenAIChatShim) matching the
# `.chat(messages, n, stop, max_tokens, temperature) -> list[str]` shape
# HumanevalTask expects -- mimicking the same interface as LATS's official
# model_client.OpenAIChatClient, but using the openai package directly
# underneath instead of langchain_openai.ChatOpenAI.
# ---------------------------------------------------------------------------


def make_llm_call(
    client: Any, model: str, temperature: float, max_tokens: Optional[int], counters: Counters
) -> Callable[..., str]:
    def llm_call(messages: list[dict[str, str]], stop: Any = None) -> str:
        start = time.perf_counter()
        kwargs: dict[str, Any] = dict(model=model, messages=messages, temperature=temperature, n=1)
        if stop is not None:
            kwargs["stop"] = stop
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        # Scope the T0 response-cache proxy (oit/response_proxy.py) to the
        # current task -- the paper's IV-D rule is that an LLM-response hit
        # must stay within its serving session. CURRENT["task_index"] is
        # already set once per task by run_one_task(), before any
        # generate_fn (and so any llm_call) runs; the -1 sentinel (never
        # actually reached here) keeps old behavior.
        if CURRENT["task_index"] != -1:
            kwargs["extra_headers"] = {
                "X-TwinHash-Session": f"{CURRENT['workload']}-task{CURRENT['task_index']}"
            }
        try:
            resp = client.chat.completions.create(**kwargs)
            text = resp.choices[0].message.content or ""
            ok = True
        finally:
            elapsed = time.perf_counter() - start
            counters.llm_calls += 1
            counters.llm_time_s += elapsed
        record_event("llm", "", elapsed, ok=ok, stop=str(stop))
        return text

    return llm_call


class _RawOpenAIChatShim:
    """Thin adapter implementing only the OpenAIChatClient.chat() interface
    HumanevalTask/PyGenerator expect. Internally just runs make_llm_call()'s
    single-call primitive n times, matching the official
    OpenAIChatClient.chat()'s own for-loop-of-n."""

    def __init__(self, llm_call: Callable[..., str]) -> None:
        self._llm_call = llm_call

    def chat(
        self,
        messages: list[dict[str, str]],
        n: int = 1,
        stop: Any = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> list[str]:
        del max_tokens, temperature  # llm_call is fixed to the driver-level temperature/max_tokens
        return [self._llm_call(messages, stop=stop) for _ in range(n)]


def make_mock_llm_call(counters: Counters, canned_text: str) -> Callable[..., str]:
    def llm_call(messages: list[dict[str, str]], stop: Any = None) -> str:
        del messages, stop
        counters.llm_calls += 1
        record_event("llm", "", 0.0, ok=True, mock=True)
        return canned_text

    return llm_call


# ---------------------------------------------------------------------------
# Action parsing / env-action conversion -- ported from
# HotpotLATSRunner._extract_thought_and_action, MathLATSRunner.
# _extract_thought_and_action, ._to_env_action (the two runners' versions are
# effectively identical, so only the tool-name pattern/alias_map is
# parameterized here).
# ---------------------------------------------------------------------------

_THOUGHT_RE = re.compile(r"^Thought(?:\s*\d+)?\s*[:：]\s*(.*)$", re.IGNORECASE)
_ACTION_RE = re.compile(r"^Action(?:\s*\d+)?\s*[:：]?\s*(.*)$", re.IGNORECASE)

HOTPOTQA_TOOL_PATTERN = "search|lookup|finish|think"
MATH_TOOL_PATTERN = "wolframalpha|search|simplecalc|calculator|finish|think"
MATH_ALIAS_MAP = {"search": "wolframalpha", "calculator": "simplecalc", "calc": "simplecalc"}


def extract_thought_and_action(text: str, tool_pattern: str) -> tuple[str, Optional[str]]:
    thought_line = ""
    action_line: Optional[str] = None
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        m_thought = _THOUGHT_RE.match(line)
        if m_thought:
            thought_line = m_thought.group(1).strip()
            continue
        m_action = _ACTION_RE.match(line)
        if m_action:
            action_line = m_action.group(1).strip()
    if action_line:
        return thought_line, action_line
    tool_match = re.search(rf"({tool_pattern})\s*\[[^\]]+\]", text, re.IGNORECASE)
    if tool_match:
        return thought_line, tool_match.group(0).strip()
    return thought_line, None


def to_env_action(action_line: str, alias_map: dict[str, str]) -> str:
    if "[" in action_line and action_line.endswith("]"):
        action_type = action_line.split("[", 1)[0].strip().lower()
        action_param = action_line.split("[", 1)[1][:-1]
        action_type = alias_map.get(action_type, action_type)
        return f"{action_type}[{action_param}]"
    if "(" in action_line and action_line.endswith(")"):
        action_type = action_line.split("(", 1)[0].strip().lower()
        action_param = action_line.split("(", 1)[1][:-1]
        action_type = alias_map.get(action_type, action_type)
        return f"{action_type}[{action_param}]"
    return action_line


def clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


# ---------------------------------------------------------------------------
# generate_fn builders -- each corresponds to exactly one treequest step()
# call (treequest.algos.base.Algorithm.step()'s own docstring: "Generate one
# additional node"; confirmed from the installed ABMCTSA.step() source that
# generate_fn is called exactly once per call too). budget is "the maximum
# number of step()/generate_fn calls this task may use for this workload,"
# including the one root call (parent_state is None).
# ---------------------------------------------------------------------------


def build_hotpotqa_generate_fn(
    example: dict[str, Any],
    llm_call: Callable[..., str],
    run_state: dict[str, Any],
    budget_state: dict[str, Any],
) -> Callable[[Optional[dict]], tuple[dict, float]]:
    from src.agents.LATS.hotpotqa.environment import HotpotWikiEnv
    from src.agents.LATS.hotpotqa.task import HotpotQATask

    question = example["question"]
    answer_label = example["answer"]
    task = HotpotQATask(client=None, fewshot=1)

    def gen(parent_state: Optional[dict[str, Any]]) -> tuple[dict[str, Any], float]:
        if parent_state is None:
            env = HotpotWikiEnv()
            obs = env.reset(question=question, answer=answer_label)
            state = {
                "messages": [{"role": "user", "content": obs}],
                "env_state": env.clone_state(),
                "depth": 0,
                "done": False,
                "reward": 0.0,
                "answer": "",
            }
            return state, 0.0

        try:
            env = HotpotWikiEnv()
            env.restore_state(copy.deepcopy(parent_state["env_state"]))
            depth = parent_state["depth"] + 1
            prompt_messages = task.cot_prompt_wrap(parent_state["messages"])
            raw_text = llm_call(prompt_messages, stop="Observation")
            thought, action = extract_thought_and_action(raw_text, HOTPOTQA_TOOL_PATTERN)
            if not action:
                new_messages = parent_state["messages"] + [
                    {"role": "assistant", "content": raw_text},
                    {"role": "user", "content": f"Observation {depth}: No parsable action."},
                ]
                state = {
                    "messages": new_messages,
                    "env_state": parent_state["env_state"],
                    "depth": depth,
                    "done": False,
                    "reward": 0.0,
                    "answer": "",
                }
                return state, 0.0

            env_action = to_env_action(action, {})
            obs, reward, done, info = env.step(env_action)
            new_messages = parent_state["messages"] + [
                {"role": "assistant", "content": f"Thought {depth}: {thought}\nAction {depth}: {action}"},
                {"role": "user", "content": f"Observation {depth}: {obs}"},
            ]
            state = {
                "messages": new_messages,
                "env_state": env.clone_state(),
                "depth": depth,
                "done": bool(done),
                "reward": float(reward),
                "answer": str(info.get("answer", "")),
            }
            if done and reward >= 1:
                run_state["solved"] = True
            return state, clip01(reward)
        except Exception as exc:
            record_event("control", "generate_error", 0.0, error=f"{type(exc).__name__}: {exc}")
            state = {
                "messages": parent_state["messages"],
                "env_state": parent_state["env_state"],
                "depth": parent_state["depth"] + 1,
                "done": False,
                "reward": 0.0,
                "answer": "",
            }
            return state, 0.0

    return gen


def build_math_generate_fn(
    example: dict[str, Any],
    llm_call: Callable[..., str],
    run_state: dict[str, Any],
    budget_state: dict[str, Any],
) -> Callable[[Optional[dict]], tuple[dict, float]]:
    from src.agents.LATS.math.environment import MathEnv
    from src.agents.LATS.math.task import MathTask

    problem = example["problem"]
    answer_label = example["solution"]
    task = MathTask(client=None, fewshot=1)

    def gen(parent_state: Optional[dict[str, Any]]) -> tuple[dict[str, Any], float]:
        if parent_state is None:
            env = MathEnv()
            obs = env.reset(problem=problem, answer=answer_label)
            state = {
                "messages": [{"role": "user", "content": obs}],
                "env_state": env.clone_state(),
                "depth": 0,
                "done": False,
                "reward": 0.0,
                "answer": "",
            }
            return state, 0.0

        try:
            env = MathEnv()
            env.restore_state(copy.deepcopy(parent_state["env_state"]))
            depth = parent_state["depth"] + 1
            prompt_messages = task.cot_prompt_wrap(parent_state["messages"])
            raw_text = llm_call(prompt_messages, stop="Observation")
            thought, action = extract_thought_and_action(raw_text, MATH_TOOL_PATTERN)
            if not action:
                new_messages = parent_state["messages"] + [
                    {"role": "assistant", "content": raw_text},
                    {"role": "user", "content": f"Observation {depth}: No parsable action."},
                ]
                state = {
                    "messages": new_messages,
                    "env_state": parent_state["env_state"],
                    "depth": depth,
                    "done": False,
                    "reward": 0.0,
                    "answer": "",
                }
                return state, 0.0

            env_action = to_env_action(action, MATH_ALIAS_MAP)
            obs, reward, done, info = env.step(env_action)
            new_messages = parent_state["messages"] + [
                {"role": "assistant", "content": f"Thought {depth}: {thought}\nAction {depth}: {action}"},
                {"role": "user", "content": f"Observation {depth}: {obs}"},
            ]
            state = {
                "messages": new_messages,
                "env_state": env.clone_state(),
                "depth": depth,
                "done": bool(done),
                "reward": float(reward),
                "answer": str(info.get("answer", "")),
            }
            if done and reward >= 1:
                run_state["solved"] = True
            return state, clip01(reward)
        except Exception as exc:
            record_event("control", "generate_error", 0.0, error=f"{type(exc).__name__}: {exc}")
            state = {
                "messages": parent_state["messages"],
                "env_state": parent_state["env_state"],
                "depth": parent_state["depth"] + 1,
                "done": False,
                "reward": 0.0,
                "answer": "",
            }
            return state, 0.0

    return gen


def build_humaneval_generate_fn(
    example: dict[str, Any],
    llm_call: Callable[..., str],
    run_state: dict[str, Any],
    budget_state: dict[str, Any],
) -> tuple[Callable[[Optional[dict]], tuple[dict, float]], Any, str, str]:
    from src.agents.LATS.humaneval.task import HumanevalTask

    func_sig = example["prompt"]
    entry_point = example["entry_point"]
    final_test = example["test"]
    shim = _RawOpenAIChatShim(llm_call)
    task = HumanevalTask(client=shim, print_log=False, fewshot=1)

    test_cache: dict[str, list[str]] = {}

    def get_internal_tests() -> list[str]:
        if "tests" not in test_cache:
            # Only once per task (lazily generated). Official LATS also
            # calls this exactly once, at the root, before its iteration
            # loop -- but inside that loop it regenerates every iteration;
            # that regeneration is not ported here (keeps the budget
            # accounting from shifting between workloads, same scope
            # decision as above).
            test_cache["tests"] = task.generate_internal_tests(func_sig=func_sig, max_num_tests=1)
        return test_cache["tests"]

    def gen(parent_state: Optional[dict[str, Any]]) -> tuple[dict[str, Any], float]:
        try:
            tests_i = get_internal_tests()
            if parent_state is None:
                solution = task.generate_solution_simple(func_sig=func_sig)
                prev_solutions: list[str] = []
                acc_feedback: list[str] = []
                acc_reflection: list[str] = []
                depth = 0
            else:
                # generator_utils.generate_with_accumulated_context() hard-requires
                # len(prev_func_impl) == len(accumulated_feedback) == len(accumulated_reflection)
                # (raises ValueError otherwise). We don't generate real reflections
                # (scope decision 3: skip HumanevalTask.generate_self_reflection to
                # keep exactly 1 LLM call per non-root generate_fn, matching
                # hotpotqa/math) but still have to keep the three lists in lockstep,
                # so acc_reflection carries "" placeholders instead of being empty.
                solution = task.generate_solution_mcts(
                    func_sig=func_sig,
                    prev_solutions=parent_state["prev_solutions"],
                    acc_feedback=parent_state["acc_feedback"],
                    acc_reflection=parent_state["acc_reflection"],
                    sampling_temperature=1.0,
                )
                prev_solutions = parent_state["prev_solutions"]
                acc_feedback = parent_state["acc_feedback"]
                acc_reflection = parent_state["acc_reflection"]
                depth = parent_state["depth"] + 1

            is_passing_internal, feedback, rate = task.execute_internal(solution, tests_i)
            is_last_candidate = (budget_state["steps_used"] + 1) >= budget_state["budget"]
            final_pass: Optional[bool] = None
            solved = False
            if is_passing_internal or is_last_candidate:
                final_pass = bool(task.evaluate_final(entry_point, solution, final_test))
                solved = final_pass

            state = {
                "solution": solution,
                "prev_solutions": prev_solutions + [solution],
                "acc_feedback": acc_feedback + [feedback],
                "acc_reflection": acc_reflection + [""],
                "depth": depth,
                "is_terminal": bool(is_passing_internal),
                "solved": solved,
                "final_pass": final_pass,
            }
            if solved:
                run_state["solved"] = True
            score = 1.0 if solved else clip01(rate)
            return state, score
        except Exception as exc:
            record_event("control", "generate_error", 0.0, error=f"{type(exc).__name__}: {exc}")
            depth = 0 if parent_state is None else parent_state["depth"] + 1
            prev_solutions = [] if parent_state is None else parent_state["prev_solutions"]
            acc_feedback = [] if parent_state is None else parent_state["acc_feedback"]
            acc_reflection = [] if parent_state is None else parent_state["acc_reflection"]
            state = {
                "solution": "",
                "prev_solutions": prev_solutions,
                "acc_feedback": acc_feedback,
                "acc_reflection": acc_reflection,
                "depth": depth,
                "is_terminal": False,
                "solved": False,
                "final_pass": None,
            }
            return state, 0.0

    return gen, task, entry_point, final_test


# ---------------------------------------------------------------------------
# task index parsing -- supports "0-9" / "0,2,4" / "3"; the default matches
# AgentBench's own cell (10 tasks, see build_argparser's default="0-9"
# below).
# ---------------------------------------------------------------------------


def parse_task_indices(spec: str) -> list[int]:
    indices: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            indices.extend(range(int(lo), int(hi) + 1))
        else:
            indices.append(int(part))
    return indices


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AB-MCTS (treequest) probe over official LATS env/tools/prompts")
    p.add_argument("--workload", required=True, choices=["hotpotqa", "math", "humaneval"])
    p.add_argument(
        "--task-indices",
        default="0-9",
        help="Matches AgentBench's own cell (global.samples=10, shuffle=false): default is the same 10 tasks (0-9).",
    )
    p.add_argument("--budget", type=int, default=80, help="Max generate_fn (=step()) calls per task")
    p.add_argument("--api-base", default="http://127.0.0.1:8020/v1")
    p.add_argument("--api-key", default="EMPTY")
    p.add_argument("--model", default="qwen3-14b")
    p.add_argument("--temperature", type=float, default=1.0, help="Same sampling as LATS (sampling_temperature=1.0)")
    p.add_argument("--max-tokens", type=int, default=None, help="Matches LATS's own config (no explicit cap = None)")
    p.add_argument("--p-object-mode", required=True, choices=["observe", "memoize"])
    p.add_argument("--output-csv", default="")
    p.add_argument("--events-jsonl", default="", help="default: output-csv's own .events.jsonl")
    p.add_argument("--experiment-run", type=int, default=1)
    p.add_argument("--agentbench-root", default=str(AB_ROOT_DEFAULT))
    p.add_argument("--dry-run", action="store_true", help="Run only the offline self-test (no LLM/server) and exit")
    return p


# ---------------------------------------------------------------------------
# Run one task: fresh ABMCTSA tree, budget steps, early exit on solved,
# finalize.
# ---------------------------------------------------------------------------


def run_one_task(
    algo: Any,
    workload: str,
    example: dict[str, Any],
    llm_call: Callable[..., str],
    budget: int,
    task_index: int,
) -> dict[str, Any]:
    CURRENT["task_index"] = task_index
    run_state = {"solved": False}
    budget_state = {"steps_used": 0, "budget": budget}

    if workload == "hotpotqa":
        gen = build_hotpotqa_generate_fn(example, llm_call, run_state, budget_state)
    elif workload == "math":
        gen = build_math_generate_fn(example, llm_call, run_state, budget_state)
    else:
        gen, task, entry_point, final_test = build_humaneval_generate_fn(
            example, llm_call, run_state, budget_state
        )

    tree = algo.init_tree()
    steps_used = 0
    for step_i in range(budget):
        budget_state["steps_used"] = step_i  # 0-indexed; read by is_last_candidate inside gen()
        tree = algo.step(tree, {"expand": gen})
        steps_used = step_i + 1
        if run_state["solved"]:
            break

    pairs = algo.get_state_score_pairs(tree)
    if workload in ("hotpotqa", "math"):
        label = example["answer"] if workload == "hotpotqa" else example["solution"]
        if pairs:
            best_state, _best_score = max(pairs, key=lambda p: p[1])
            output = best_state.get("answer", "") or ""
        else:
            output = ""
        return {"output": output, "label": label, "steps_used": steps_used}

    # humaneval
    if pairs:
        best_state, _best_score = max(pairs, key=lambda p: p[1])
        final_pass = best_state.get("final_pass")
        if final_pass is None:
            final_pass = bool(task.evaluate_final(entry_point, best_state["solution"], final_test))
    else:
        final_pass = False
    return {"output": f"Answer: {bool(final_pass)}", "label": None, "steps_used": steps_used}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main(argv: Optional[list[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    agentbench_root = Path(args.agentbench_root)
    _bootstrap_agentbench_sys_path(agentbench_root)

    import treequest as tq
    from src.utils import get_evaluation_function, load_dataset
    from oit.runtime import OITRuntime

    CURRENT["workload"] = args.workload
    counters = Counters()

    p_object = OITRuntime(args.p_object_mode)
    install_p_object_hooks(p_object, counters)
    if args.workload == "hotpotqa":
        install_docstore_patch(p_object, counters)

    task_indices = parse_task_indices(args.task_indices)
    dataset = load_dataset(args.workload, shuffle=False)
    evaluator = get_evaluation_function(args.workload)

    if args.dry_run:
        ok = run_self_test(tq, args.workload, dataset, task_indices, p_object, counters)
        return 0 if ok else 1

    import openai

    client = openai.OpenAI(base_url=args.api_base, api_key=args.api_key)
    llm_call = make_llm_call(client, args.model, args.temperature, args.max_tokens, counters)

    algo = tq.ABMCTSA()

    quality_samples = 0
    quality_pass_count = 0
    status = "ok"
    error = ""
    t_start = time.perf_counter()
    try:
        for idx in task_indices:
            example = dataset[idx]
            try:
                result = run_one_task(algo, args.workload, example, llm_call, args.budget, idx)
            finally:
                # Erase this task's keys even if run_one_task raised, so a
                # failed task doesn't leak task-scoped entries forever.
                p_object.end_task(str(idx))
            quality_samples += 1
            ispass, _ = evaluator(result["output"], result["label"])
            if ispass:
                quality_pass_count += 1
            record_event(
                "control",
                "task_end",
                0.0,
                ispass=bool(ispass),
                steps_used=result["steps_used"],
                output_preview=str(result["output"])[:200],
            )
    except Exception as exc:
        status = "error"
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        elapsed = time.perf_counter() - t_start
        write_outputs(args, counters, elapsed, status, error, quality_samples, quality_pass_count)

    return 0 if status == "ok" else 1


def write_outputs(
    args: argparse.Namespace,
    counters: Counters,
    elapsed_s: float,
    status: str,
    error: str,
    quality_samples: int,
    quality_pass_count: int,
) -> None:
    if not args.output_csv:
        return
    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "algo": "abmcts",
        "workload": args.workload,
        "model": args.model,
        "p_object_mode": args.p_object_mode,
        "budget": args.budget,
        "experiment_run": args.experiment_run,
        "status": status,
        "elapsed_s": elapsed_s,
        "llm_calls": counters.llm_calls,
        "llm_time_s": counters.llm_time_s,
        "tool_calls": counters.tool_calls,
        "tool_time_s": counters.tool_time_s,
        "quality_samples": quality_samples,
        "quality_pass_count": quality_pass_count,
        "quality_accuracy": (quality_pass_count / quality_samples) if quality_samples else "",
        "p_object_eligible": counters.p_object_eligible,
        "p_object_hits": counters.p_object_hits,
        "p_object_reused": counters.p_object_reused,
        "error": error,
    }
    exists = output_path.exists()
    fieldnames = list(row.keys())
    if exists:
        with output_path.open(newline="", encoding="utf-8") as existing:
            fieldnames = next(csv.reader(existing), fieldnames)
    with output_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)

    events_path = Path(args.events_jsonl) if args.events_jsonl else output_path.with_suffix(".events.jsonl")
    events_path.parent.mkdir(parents=True, exist_ok=True)
    with events_path.open("a", encoding="utf-8") as f:
        for event in EVENTS:
            f.write(json.dumps({"workload": args.workload, **event}, ensure_ascii=False) + "\n")

    # tool_events.jsonl is always written next to --output-csv (no on/off
    # flag -- record_tool_event() already filled TOOL_EVENTS on every hook
    # call; this just flushes it once at the end).
    tool_events_path = output_path.parent / "tool_events.jsonl"
    with tool_events_path.open("a", encoding="utf-8") as f:
        for event in TOOL_EVENTS:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# --dry-run self-test. Without any LLM/server:
#   (a) construct a treequest algorithm object
#   (b) load + reset a LATS env (one matching the workload; covering all
#       three means running this three times)
#   (c) one generate/score cycle with a mock response -- uses a local-only
#       action like think[] so the real env.step()/treequest.step() runs
#       end to end with no network at all.
#   (d) OIT wrapping behavior (observe-mode counts) -- for math/humaneval,
#       actually drives the real patched BaseTool.run path through an
#       offline tool (calculator/code execution). hotpotqa's
#       DocstoreExplorer.search hits the real Wikipedia network, so instead
#       this calls OITRuntime.lookup/commit directly with a
#       "docstore_search" key to verify the same SAFE_TOOLS gating + hit
#       cache logic offline, and also confirms the monkeypatch itself took
#       (DocstoreExplorer.search is no longer the original).
# ---------------------------------------------------------------------------


def run_self_test(
    tq: Any,
    workload: str,
    dataset: list[Any],
    task_indices: list[int],
    p_object: Any,
    counters: Counters,
) -> bool:
    ok = True

    def check(label: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        mark = "PASS" if cond else "FAIL"
        print(f"[dry-run][{workload}] {mark} {label}" + (f" ({detail})" if detail else ""))
        if not cond:
            ok = False

    # (a) construct the algorithm object
    try:
        algo = tq.ABMCTSA()
        tree = algo.init_tree()
        check("(a) ABMCTSA().init_tree()", tree is not None)
    except Exception as exc:
        check("(a) ABMCTSA().init_tree()", False, f"{type(exc).__name__}: {exc}")
        return False

    # (b) load env + reset
    example = dataset[task_indices[0]] if task_indices else dataset[0]
    try:
        if workload == "hotpotqa":
            from src.agents.LATS.hotpotqa.environment import HotpotWikiEnv

            env = HotpotWikiEnv()
            obs = env.reset(question=example["question"], answer=example["answer"])
            check("(b) HotpotWikiEnv() load+reset", bool(obs), f"obs={obs[:60]!r}")
        elif workload == "math":
            from src.agents.LATS.math.environment import MathEnv

            env = MathEnv()
            obs = env.reset(problem=example["problem"], answer=example["solution"])
            check("(b) MathEnv() load+reset", bool(obs), f"obs={obs[:60]!r}")
        else:
            from src.agents.LATS.humaneval.task import HumanevalTask

            shim = _RawOpenAIChatShim(make_mock_llm_call(counters, "def f(): pass"))
            task = HumanevalTask(client=shim, print_log=False, fewshot=1)
            check("(b) HumanevalTask() construct", task is not None, f"entry keys ok, func_sig={example['prompt'][:40]!r}")
    except Exception as exc:
        check("(b) env/task load+reset", False, f"{type(exc).__name__}: {exc}")
        return False

    # (c) mock generate/score 1 cycle. Two parts:
    #   c1) call gen(None) then gen(root_state) DIRECTLY (not through algo.step()'s
    #       own node selection) so the LLM-calling, non-root branch (prompt build ->
    #       llm_call -> parse -> env.step -> score) is deterministically exercised
    #       regardless of what ABMCTSA's Thompson Sampling would have picked within
    #       a small step budget (GEN-at-root twice vs CONT-then-GEN is genuinely
    #       stochastic; asserting on it indirectly through step() would make this
    #       self-test flaky).
    #   c2) a short real algo.step() loop confirms the treequest INTEGRATION itself
    #       (tree bookkeeping, get_state_score_pairs) independent of c1.
    run_state = {"solved": False}
    budget_state = {"steps_used": 0, "budget": 4}
    try:
        if workload == "hotpotqa":
            mock = make_mock_llm_call(counters, "Thought 1: dry-run probe\nAction 1: think[dry-run]")
            gen = build_hotpotqa_generate_fn(example, mock, run_state, budget_state)
        elif workload == "math":
            mock = make_mock_llm_call(counters, "Thought 1: dry-run probe\nAction 1: think[dry-run]")
            gen = build_math_generate_fn(example, mock, run_state, budget_state)
        else:
            mock = make_mock_llm_call(counters, "```python\ndef f():\n    return None\n```")
            gen, task, entry_point, final_test = build_humaneval_generate_fn(
                example, mock, run_state, budget_state
            )

        root_state, root_score = gen(None)
        llm_calls_before = counters.llm_calls
        child_state, child_score = gen(root_state)
        llm_calls_after = counters.llm_calls
        direct_ok = (
            0.0 <= root_score <= 1.0
            and 0.0 <= child_score <= 1.0
            and llm_calls_after == llm_calls_before + 1
        )

        tree2 = algo.init_tree()
        for _ in range(3):
            tree2 = algo.step(tree2, {"expand": gen})
        pairs = algo.get_state_score_pairs(tree2)
        step_ok = len(pairs) >= 1 and all(0.0 <= s <= 1.0 for _s, s in pairs)

        check(
            "(c) generate/score cycle: direct root+expand call, and real algo.step() integration",
            direct_ok and step_ok,
            f"root_score={root_score:.3f} child_score={child_score:.3f} "
            f"llm_calls_used_by_expand={llm_calls_after - llm_calls_before} "
            f"step_nodes={len(pairs)} step_scores={[round(s, 3) for _s, s in pairs]}",
        )
    except Exception as exc:
        check("(c) generate/score cycle", False, f"{type(exc).__name__}: {exc}")

    # (d) OIT wrapping / observe-mode counts
    try:
        if workload == "math":
            from src.agents.LATS.math.environment import MathEnv

            before = counters.p_object_eligible
            env2 = MathEnv()
            env2.reset(problem="1+1=?", answer="2")
            env2.step("simplecalc[1+1]")
            env2.step("simplecalc[1+1]")  # same input again -> should be a p_object hit
            check(
                "(d) BaseTool.run patch fires for math (simplecalc)",
                counters.p_object_eligible >= before + 2 and counters.p_object_hits >= 1,
                f"eligible={counters.p_object_eligible} hits={counters.p_object_hits}",
            )
        elif workload == "humaneval":
            before = counters.p_object_eligible
            task.execute_internal("def f():\n    return 1\n", ["assert f() == 1"])
            task.execute_internal("def f():\n    return 1\n", ["assert f() == 1"])
            check(
                "(d) BaseTool.run patch fires for humaneval (execute_internal_tests)",
                counters.p_object_eligible >= before + 2 and counters.p_object_hits >= 1,
                f"eligible={counters.p_object_eligible} hits={counters.p_object_hits}",
            )
        else:  # hotpotqa: validate the runtime/SAFE_TOOLS plumbing offline, plus patch identity
            from src.tools.hotpotqa_tools.wikipedia import DocstoreExplorer

            install_docstore_patch(p_object, counters)
            patched = DocstoreExplorer.search.__name__ == "search" and DocstoreExplorer.search.__module__ == __name__
            # docstore_search is now scope="task" (tool_registry.REGISTRY), so a
            # task_id is required for eligibility -- any fixed id works here,
            # this self-test only checks same-task hit behavior.
            lookup1 = p_object.lookup("hotpotqa", "docstore_search", {"term": "__dry_run__"}, task_id="dry_run")
            p_object.commit(lookup1, {"result": "mock", "document": None})
            lookup2 = p_object.lookup("hotpotqa", "docstore_search", {"term": "__dry_run__"}, task_id="dry_run")
            check(
                "(d) DocstoreExplorer.search monkeypatched + p_object hit on repeat lookup",
                patched and lookup1.eligible and not lookup1.hit and lookup2.eligible and lookup2.hit,
                f"patched={patched} lookup1={lookup1.eligible}/{lookup1.hit} lookup2={lookup2.eligible}/{lookup2.hit}",
            )
    except Exception as exc:
        check("(d) p_object wrapping", False, f"{type(exc).__name__}: {exc}")

    return ok


if __name__ == "__main__":
    raise SystemExit(main())
