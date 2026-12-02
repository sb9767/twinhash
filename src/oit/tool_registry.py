#!/usr/bin/env python3
"""Per-(benchmark, tool) reuse-validity policy for OITRuntime.

Replaces a flat allowlist with an explicit classification per tool --

    "pure"  -- no external state; output depends only on (tool, version,
               input). Shared across tasks and sessions forever (calculator,
               local code execution).
    "task"  -- external state with no change signal (web search, external
               services). Reused only within the task instance that first
               fetched it, never shared across tasks.
    "state" -- external state WITH declared read/write scopes (see
               state_epoch.py's "kind:a/b/c" convention). The memoization key
               includes an epoch (from StateEpochs) over the scopes the call
               reads; writes/external change signals to those scopes
               invalidate cached reads. No AgentBench tool below needs this
               scope; it exists so OITRuntime uses the same mechanism as the
               offline replay harnesses (experiments/05_validity_drift/sec6e_validity/*/st_*_replay.py) do
               for tau-bench/SQL/SWE via state_epoch.py directly.

`reads`/`writes` are only meaningful for scope="state": callables
`(input_obj) -> Iterable[str]` returning the scope names a call reads/writes.
They are None for "pure"/"task" tools (which have no declared scopes).

`hidden_inputs` is for a tool whose output depends on something it reads off
its own tool object instead of its call arguments -- `(tool_obj) -> Any`,
called with whatever the call site passed as `OITRuntime.lookup(...,
tool_obj=...)`. Must return None when it can't be read (missing tool_obj,
missing attribute/closure cell): the memo key would otherwise silently miss
part of what the output depends on, so the spec makes the call ineligible
instead (see runtime.py's lookup()). None for every tool that has no such
hidden state (the great majority).

`audit_safe` is False if re-running the tool in a background thread
(OITRuntime.audit()'s `recompute`) could disturb a concurrent *foreground*
call to the same tool -- e.g. code executors that run candidate code via
`exec(code, globals())` into one shared module-globals namespace (HumanEval's
`py_executor.py`: `execute`/`execute_internal_tests`/
`evaluate_final_solution` all funnel through it, and its own timeout helper
runs `exec` on a plain thread, not a signal, so nothing serializes a
background audit's `exec` against a concurrent foreground one). Such tools
are checked by per-version profiling instead of runtime audits; `audit()`
skips them outright (no audit attempt is even counted). True (the default)
for everything else.

`impl`: **an identity names the implementation, not just the tool name.** A
(benchmark, tool) key is only as safe to share as the single object whose
output it caches -- but a tool *name* can be reused by more than one distinct
implementation on the exact same (benchmark, tool) pair. LATS MATH's
`_run_action_with_worker` (search.py) wraps every env step in a
`langchain_core.tools.Tool(name=tool_name, func=<closure calling
worker_env.step(...)>)`, named after the action ("simplecalc"/"wolframalpha")
and called with the action argument only -- the exact same key
`CalculatorTool`/`WolframAlphaTool` (invoked *inside* that same `step()`) use.
Two different objects then share one identity: the outer closure's result is
an env-step dict whose fields (`info.problem`/`info.steps`) depend on
environment state that is in neither the name nor the call argument, so it is
not safe to share with the inner tool's raw value (or with itself across
different environment states) under that key at all. `impl: Optional[
tuple[str, ...]] = None` names the fully qualified class(es)
(`f"{type(tool_obj).__module__}.{type(tool_obj).__qualname__}"`) a
(benchmark, tool) entry actually covers; when set, a call is eligible only if
`tool_obj`'s class is one of them (`tool_obj=None` -> ineligible, same as an
unreadable `hidden_inputs`). None (the default) for every tool whose name is
only ever used by one implementation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

Scope = str  # "pure" | "task" | "state"


@dataclass(frozen=True)
class ToolSpec:
    version: str
    scope: Scope
    reads: Optional[Callable[[Any], Iterable[str]]] = None
    writes: Optional[Callable[[Any], Iterable[str]]] = None
    hidden_inputs: Optional[Callable[[Any], Any]] = None
    audit_safe: bool = True
    impl: Optional[tuple[str, ...]] = None


def _closure_free_var(func: Any, name: str) -> Any:
    """Read one free variable's current value out of ``func``'s closure cell,
    by name. Returns None if ``func`` isn't a closure or has no such free
    variable -- the "unreadable" case ToolSpec.hidden_inputs callers must
    signal with None (see this module's docstring)."""
    code = getattr(func, "__code__", None)
    closure = getattr(func, "__closure__", None)
    if code is None or closure is None:
        return None
    try:
        index = code.co_freevars.index(name)
    except ValueError:
        return None
    return closure[index].cell_contents


def _executor_tool_hidden(tool_obj: Any) -> Any:
    """humaneval "execute" (coding_tools.py's ExecutorTool, lines 72-86):
    `_run` calls `self.exe.execute(func_impl, self.tests_i)` -- `tests_i` is a
    plain pydantic field on the BaseTool instance itself, set per sample by
    run_react.py/run_reflexion.py/run_llmcompiler.py. Reachable directly as
    `tool_obj.tests_i` wherever `tool_obj` IS that ExecutorTool instance (the
    sync `run`/`reflexion_run_tool` hooks); LLMCompiler wraps it in a Task
    whose `.tool` is `exe.ainvoke` (a bound method) -- the call site unwraps
    that to the instance (`.__self__`) before passing it here."""
    if tool_obj is None:
        return None
    return getattr(tool_obj, "tests_i", None)


def _execute_internal_tests_hidden(tool_obj: Any) -> Any:
    """humaneval "execute_internal_tests" (LATS's src/agents/LATS/humaneval/
    task.py:170-179): a fresh `langchain_core.tools.Tool` is built on every
    call, `func=lambda impl: self.executor.execute(impl, list(tests),
    timeout=10)` -- `tests` only exists as a free variable in that lambda's
    closure (LATS regenerates it every MCTS iteration), never as an attribute
    of anything. `tool_obj` here is that fresh Tool instance (the `self` the
    sync `run` hook receives, since `Tool.invoke` -> `BaseTool.run`)."""
    if tool_obj is None:
        return None
    return _closure_free_var(getattr(tool_obj, "func", None), "tests")


def _evaluate_final_solution_hidden(tool_obj: Any) -> Any:
    """humaneval "evaluate_final_solution" (task.py:186-195): same
    fresh-Tool-per-call pattern as execute_internal_tests; hidden inputs are
    `entry_point` and `test` (both fixed per problem, unlike `tests` above)."""
    if tool_obj is None:
        return None
    func = getattr(tool_obj, "func", None)
    entry_point = _closure_free_var(func, "entry_point")
    test = _closure_free_var(func, "test")
    if entry_point is None or test is None:
        return None
    return {"entry_point": entry_point, "test": test}


# version: short constant strings, bumped by hand (no package-version probing
# at import time -- these tools are our own wrapper code, not the library
# underneath it, so there's no single "package version" that would track the
# right thing anyway). Bumping a tool's version invalidates every cached entry
# for that tool, and only that tool.
REGISTRY: dict[tuple[str, str], ToolSpec] = {
    # bump when DocstoreExplorer's wrapping logic changes (char_limit,
    # truncation, sentence extraction) -- the Wikipedia content itself isn't
    # versioned here, that's exactly why this is "task" (no change signal).
    ("hotpotqa", "docstore_search"): ToolSpec(version="v1", scope="task"),
    # LLMCompiler's own DocstoreExplorer wrapper; same reuse-validity class.
    ("hotpotqa", "llmcompiler_docstore_search"): ToolSpec(version="v1", scope="task"),
    # bump when simplecalc's expression evaluator/rounding changes. v1 -> v2:
    # impl added -- LATS math/search.py's _run_action_with_worker wraps every
    # env step in a langchain_core.tools.Tool named after the action
    # ("simplecalc") and called with the action argument only, which collides
    # on this exact key with the real CalculatorTool invoked *inside* that
    # same env.step() (two different objects, one identity -- the outer
    # one's result also depends on environment state, info.problem/
    # info.steps, that's in neither the name nor the argument). impl
    # restricts this entry to the real CalculatorTool; the LATS runner's
    # langchain_core.tools.simple.Tool is not in the tuple, so it is
    # ineligible.
    ("math", "simplecalc"): ToolSpec(
        version="v2", scope="pure", impl=("src.tools.math_tools.math_tools.CalculatorTool",)
    ),
    # bump if the wolframalpha request/parsing wrapper changes; the external
    # service itself (no change signal) is why this is "task", not "pure".
    # v1 -> v2: impl added, same reason and same LATS runner collision as
    # simplecalc above, restricted to the real WolframAlphaTool.
    ("math", "wolframalpha"): ToolSpec(
        version="v2", scope="task", impl=("src.tools.math_tools.math_tools.WolframAlphaTool",)
    ),
    # bump when the sandboxed execution harness (timeouts, imports, result
    # comparison) changes. v1 -> v2: hidden_inputs added -- each of these
    # three reads part of its real input off its own tool object (the tests
    # it runs the code against) instead of the call's args, which must join
    # the memo key or two calls with the same code but different hidden
    # tests would wrongly collide. Old v1 entries must never match a v2 key,
    # hence the version bump alongside the key-shape change.
    # audit_safe=False: all three funnel through
    # src/tools/humaneval_tools/executors/py_executor.py, which runs
    # candidate code via exec(code, globals()) into that module's own shared
    # globals dict, on a plain thread (function_with_timeout has no signal-
    # based isolation) -- a background audit re-running one of these would
    # share that namespace with any concurrent foreground call and can
    # clobber its function definitions. Checked by per-version profiling
    # instead of runtime audits.
    ("humaneval", "execute"): ToolSpec(
        version="v2", scope="pure", hidden_inputs=_executor_tool_hidden, audit_safe=False
    ),
    ("humaneval", "execute_internal_tests"): ToolSpec(
        version="v2", scope="pure", hidden_inputs=_execute_internal_tests_hidden, audit_safe=False
    ),
    ("humaneval", "evaluate_final_solution"): ToolSpec(
        version="v2", scope="pure", hidden_inputs=_evaluate_final_solution_hidden, audit_safe=False
    ),
    # webshop: no tools registered here, same as the original flat allowlist
    # (no eligible webshop tools).
}


def safe_tools() -> dict[str, set[str]]:
    """(benchmark -> {tool names}) eligibility view of REGISTRY.

    Kept so the old SAFE_TOOLS name in runtime.py still works for any caller
    that only wants the eligible set, unchanged from the original allowlist.
    """
    out: dict[str, set[str]] = {"webshop": set()}  # fidelity with the original SAFE_TOOLS shape
    for benchmark, tool in REGISTRY:
        out.setdefault(benchmark, set()).add(tool)
    return out
